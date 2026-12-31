use crate::tools::floor_char_boundary;
use eyre::{Result, WrapErr};
use rig_core::ProviderError;
use rig_core::completion::message::{AssistantMessage, Origin, ToolCall, ToolChoice, ToolName};
use rig_core::completion::{AssistantContent, CompletionRequest, Message};
use rig_core::providers::{anthropic, gemini, openai};
use rig_reqwest::ReqwestClient;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::sync::{Semaphore, watch};
use tracing::field::Empty;
use tracing::{Instrument, debug, info_span, warn};

use crate::telemetry::{bounded, finish_reason_label};

const MAX_COMPLETION_ATTEMPTS: usize = 4;
const RATE_LIMIT_MAX_COMPLETION_ATTEMPTS: usize = 8;
const BASE_BACKOFF_MS: u64 = 250;
const MAX_BACKOFF_MS: u64 = 5_000;
const RATE_LIMIT_BASE_BACKOFF_MS: u64 = 5_000;
const RATE_LIMIT_MAX_BACKOFF_MS: u64 = 60_000;
// A transport failure with no provider reply (proxy down, connection reset) can last minutes;
// ~7 minutes of total backoff rides that out instead of killing a long agent run.
const TRANSPORT_MAX_COMPLETION_ATTEMPTS: usize = 10;
const ANTHROPIC_DEFAULT_MAX_TOKENS: u64 = 32_768;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Completion {
    pub model: String,
    pub prompt: Message,
    pub preamble: Option<String>,
    pub history: Vec<Message>,
    pub tools: Vec<rig_core::completion::ToolDefinition>,
    pub tool_choice: Option<ToolChoice>,
    pub max_tokens: Option<u64>,
    pub additional_params: Option<Value>,
    #[serde(default)]
    pub reasoning: Option<ReasoningEffort>,
    #[serde(default)]
    pub cache_breakpoints: CacheBreakpoints,
}

/// Which messages carry an explicit prompt-cache breakpoint. Only the OpenRouter client writes
/// them, as `cache_control` on the marked message's last text block: the form OpenRouter documents
/// for its Anthropic and Gemini upstreams. It is sent whatever the upstream; one that caches
/// prefixes by itself needs none. First-party Anthropic places its own breakpoints, and other
/// clients send no markers.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheBreakpoints {
    /// No per-message markers; `additional_params` alone decides.
    #[default]
    None,
    /// The system message: one-shot calls whose instructions repeat but whose input does not.
    System,
    /// The system message and the last message: an agent loop, whose next turn extends this
    /// one's prefix.
    SystemAndLast,
}

/// Per-model reasoning setting, mapped to Rig's portable `GenerationOptions::reasoning`. A wire or
/// model that cannot honour it fails the request rather than silently ignoring it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Minimal,
    Low,
    Medium,
    High,
    Xhigh,
    Max,
}

impl From<ReasoningEffort> for rig_core::completion::Reasoning {
    fn from(effort: ReasoningEffort) -> Self {
        use rig_core::completion::Effort;
        match effort {
            ReasoningEffort::Off => Self::Off,
            ReasoningEffort::Minimal => Self::Effort(Effort::Minimal),
            ReasoningEffort::Low => Self::Effort(Effort::Low),
            ReasoningEffort::Medium => Self::Effort(Effort::Medium),
            ReasoningEffort::High => Self::Effort(Effort::High),
            ReasoningEffort::Xhigh => Self::Effort(Effort::XHigh),
            ReasoningEffort::Max => Self::Effort(Effort::Max),
        }
    }
}

impl Completion {
    pub fn preamble(mut self, preamble: impl Into<String>) -> Self {
        self.preamble = Some(preamble.into());
        self
    }

    pub fn tools(mut self, tools: Vec<rig_core::completion::ToolDefinition>) -> Self {
        self.tools = tools;
        self
    }

    pub fn history(mut self, history: Vec<Message>) -> Self {
        self.history = history;
        self
    }

    pub fn max_tokens(mut self, max_tokens: u64) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    pub fn additional_params(mut self, additional_params: Value) -> Self {
        self.additional_params = Some(additional_params);
        self
    }

    pub fn cache_breakpoints(mut self, cache_breakpoints: CacheBreakpoints) -> Self {
        self.cache_breakpoints = cache_breakpoints;
        self
    }
}

impl From<Completion> for rig_core::completion::CompletionRequest {
    fn from(value: Completion) -> Self {
        let mut request = Self::new(value.prompt)
            .messages(value.history)
            .tools(value.tools);
        if let Some(preamble) = value.preamble {
            request = request.preamble(preamble);
        }
        request.max_tokens = value.max_tokens;
        request.additional_params = value.additional_params;
        request.tool_choice = value.tool_choice;
        request.options.reasoning = value.reasoning.map(Into::into);
        request
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub enum FinishReason {
    None,
    Stop,
    MaxTokens,
    ToolUse,
    Other(String),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionResponse {
    pub choice: Vec<AssistantContent>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<Origin>,
    pub finish_reason: FinishReason,
    pub usage: TokenUsage,
    pub selected_model: Option<String>,
}

#[derive(Debug, Clone, Copy, Default, Deserialize, Serialize)]
pub struct TokenUsage {
    /// Every prompt token the provider processed for this call, cache reads included.
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Always `input_tokens + output_tokens`.
    pub total_tokens: u64,
    /// A breakdown of `input_tokens`, not an additional charge. Passed through verbatim.
    #[serde(default)]
    pub cached_input_tokens: u64,
    /// The part of `input_tokens` written into the cache on this call.
    #[serde(default)]
    pub cache_creation_input_tokens: u64,
}

impl TokenUsage {
    pub(crate) fn add(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.total_tokens = self.total_tokens.saturating_add(other.total_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.cache_creation_input_tokens = self
            .cache_creation_input_tokens
            .saturating_add(other.cache_creation_input_tokens);
    }

    /// Rig already includes cache reads and writes in its normalized input count.
    pub fn from_provider(usage: &rig_core::completion::Usage) -> Self {
        let input_tokens = usage.input_tokens.unwrap_or_default();
        let output_tokens = usage.output_tokens.unwrap_or_default();
        Self {
            input_tokens,
            output_tokens,
            total_tokens: input_tokens.saturating_add(output_tokens),
            cached_input_tokens: usage.cached_input_tokens.unwrap_or_default(),
            cache_creation_input_tokens: usage.cache_creation_input_tokens.unwrap_or_default(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ConversationUsageWindow {
    compact_threshold: Option<u64>,
    usage: TokenUsage,
}

impl ConversationUsageWindow {
    pub fn new(compact_threshold: Option<u64>) -> Self {
        Self {
            compact_threshold,
            usage: TokenUsage::default(),
        }
    }

    pub fn should_compact(&self) -> bool {
        self.compact_threshold
            .map(|threshold| self.usage.total_tokens >= threshold)
            .unwrap_or(false)
    }

    pub fn usage(&self) -> TokenUsage {
        self.usage
    }

    pub fn record(&mut self, usage: TokenUsage) {
        // Each response reports the whole prompt it was sent, not the new tokens, so replace
        // rather than accumulate. Note this is the size of the *last* request: tool results
        // appended after it are not counted until the next response comes back.
        self.usage = usage;
    }

    pub fn reset(&mut self) {
        self.usage = TokenUsage::default();
    }
}

impl CompletionResponse {
    pub(crate) fn from_rig(
        response: rig_core::completion::CompletionResponse,
        model: String,
    ) -> Self {
        if let Some(request_id) = &response.provider_request_id {
            debug!(model, provider_request_id = %bounded(request_id), "provider response received");
        }
        Self {
            finish_reason: resolve_finish_reason(&response.choice, response.finish_reason()),
            origin: Some(response.origin),
            choice: response.choice,
            usage: TokenUsage::from_provider(&response.usage),
            selected_model: Some(model),
        }
    }

    pub fn message(&self) -> Message {
        Message::Assistant(
            AssistantMessage::new(self.choice.clone()).with_origin(self.origin.clone()),
        )
    }

    fn is_empty(&self) -> bool {
        self.tool_call_refs().next().is_none() && self.text().is_empty()
    }

    fn tool_call_refs(&self) -> impl Iterator<Item = &ToolCall> {
        let content = match self.finish_reason {
            FinishReason::ToolUse => self.choice.as_slice(),
            _ => &[],
        };
        content.iter().filter_map(AssistantContent::as_tool_call)
    }

    pub fn tool_calls(&self) -> Option<Vec<ToolCall>> {
        let calls = self.tool_call_refs().cloned().collect::<Vec<_>>();
        (!calls.is_empty()).then_some(calls)
    }

    pub fn text(&self) -> String {
        // join the raw text blocks first, then strip once: a think block that spans
        // (or a truncated one that runs to EOF) is judged against the whole text, and an
        // all-reasoning response collapses to "" so callers' is_empty() checks fire.
        let raw = self
            .choice
            .iter()
            .filter_map(|content| match content {
                AssistantContent::Text(text) => Some(text.text().to_string()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let (stripped, unclosed_body) = scan_think_blocks(&raw);
        // only an *unclosed* block can hide an answer; a closed one that leaves nothing behind is
        // genuinely all-reasoning and must read as empty so the retry fires.
        let Some(start) = unclosed_body else {
            return stripped;
        };
        // Recovery runs even with text before the block: that text only makes the loss silent,
        // since a non-empty response never retries.
        let recovered = self.recover_unterminated_think(&raw[start..]);
        match (stripped.is_empty(), recovered.is_empty()) {
            (_, true) => stripped,
            (true, false) => recovered,
            (false, false) => format!("{stripped}\n\n{recovered}"),
        }
    }

    /// Salvage an answer that an unterminated `<think>` block swallowed.
    ///
    /// Where the reasoning ends is only knowable because the provider also reports it structurally
    /// and the block repeats it verbatim before the answer, so it is subtracted, never guessed. An
    /// unmatched body returns empty: serving it would pass chain-of-thought off as the verdict.
    fn recover_unterminated_think(&self, body: &str) -> String {
        let Some(reasoning) = self.reasoning_text() else {
            return String::new();
        };
        let body = body.trim_start();
        let Some(answer) = body.strip_prefix(reasoning.trim()) else {
            return String::new();
        };
        // Word boundary, not whitespace: reasoning ending mid-word ("Ver" against "Verdict:") is a
        // coincidental prefix, but real replies do run straight on from the final punctuation.
        let cuts_mid_word = reasoning
            .trim()
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric)
            && answer.starts_with(char::is_alphanumeric);
        match cuts_mid_word {
            true => String::new(),
            false => answer.trim().to_string(),
        }
    }

    /// The response's structured reasoning, as reported beside the message content.
    fn reasoning_text(&self) -> Option<String> {
        let text = self
            .choice
            .iter()
            .filter_map(|content| match content {
                AssistantContent::Reasoning(reasoning) if !reasoning.redacted => {
                    Some(verbatim_reasoning(content, &reasoning.text))
                }
                _ => None,
            })
            .collect::<String>();
        match text.trim().is_empty() {
            true => None,
            false => Some(text),
        }
    }
}

fn verbatim_reasoning<'a>(item: &'a AssistantContent, text: &'a str) -> std::borrow::Cow<'a, str> {
    let Some(native) = item.native_item() else {
        return text.into();
    };
    if native.get("type").and_then(Value::as_str) == Some("reasoning") {
        return "".into();
    }
    if !text.is_empty() {
        return text.into();
    }
    native
        .get("reasoning_details")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|detail| detail.get("type").and_then(Value::as_str) == Some("reasoning.text"))
        .filter_map(|detail| detail.get("text").and_then(Value::as_str))
        .collect::<String>()
        .into()
}

// some providers (notably MiniMax/GLM/DeepSeek via OpenRouter) emit chain-of-thought
// inline as <think>...</think> in the message content rather than in a structured
// reasoning field rig can drop. A depth-tracking scanner (not a single regex, which can't
// match balanced nesting) keeps text only at nesting depth 0, so:
//   - `<think...>` / `</think...>` are matched case-insensitively, tolerating padded tags
//     like `<think >` (a regex whose open tag lacked `\s*` would leak their bodies)
//   - nested tags can't leak: inner reasoning stays inside depth > 0
//   - an unterminated block is dropped through end-of-text rather than leaking its body
//   - a stray closing tag at depth 0 is dropped
//   - outside a block, an opening tag counts only where its line holds nothing but whitespace and
//     other think tags before it: providers open reasoning at the start of a line, while prose that
//     mentions `<think>` mid-sentence must survive (it used to truncate the answer there)
/// The text outside think blocks, plus where the body of an unclosed block begins. An offset
/// rather than a flag so recovery never re-parses tags: with several blocks or a stray closer, the
/// first `<think>` is not the one that stayed open.
fn scan_think_blocks(text: &str) -> (String, Option<usize>) {
    // match `<think` (or `</think` when `close`) + optional whitespace + `>` at the start of
    // `s`, case-insensitively; return the matched byte length. `<thinking>` is not a tag (the
    // char after `think` must be whitespace or `>`).
    fn match_think_tag(s: &str, close: bool) -> Option<usize> {
        let prefix = if close { "</think" } else { "<think" };
        if !s.get(..prefix.len())?.eq_ignore_ascii_case(prefix) {
            return None;
        }
        let after = &s[prefix.len()..];
        let ws = after.len() - after.trim_start().len();
        after[ws..]
            .starts_with('>')
            .then_some(prefix.len() + ws + 1)
    }

    let mut out = String::with_capacity(text.len());
    let mut depth: usize = 0;
    let mut consumed = 0usize;
    let mut open_body_start = None;
    let mut line_clean = true;
    let mut rest = text;
    while !rest.is_empty() {
        if rest.starts_with('<') {
            if let Some(len) = match_think_tag(rest, false).filter(|_| depth > 0 || line_clean) {
                depth += 1;
                consumed += len;
                if depth == 1 {
                    open_body_start = Some(consumed);
                }
                rest = &rest[len..];
                continue;
            }
            if let Some(len) = match_think_tag(rest, true) {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    open_body_start = None;
                }
                consumed += len;
                rest = &rest[len..];
                continue;
            }
        }
        let ch = rest.chars().next().expect("rest is non-empty");
        line_clean = match (depth, ch) {
            (_, '\n') => true,
            (0, c) if !c.is_whitespace() => false,
            _ => line_clean,
        };
        if depth == 0 {
            out.push(ch);
        }
        consumed += ch.len_utf8();
        rest = &rest[ch.len_utf8()..];
    }
    let unclosed_body = match depth > 0 {
        true => open_body_start,
        false => None,
    };
    (out.trim().to_string(), unclosed_body)
}

pub trait LLMClient: Send + Sync {
    fn completion(
        &self,
        completion: Completion,
    ) -> impl Future<Output = Result<CompletionResponse>> + Send;

    fn into_arc(self) -> Arc<dyn LLMClientDyn>
    where
        Self: Sized + 'static,
    {
        Arc::new(self)
    }
}

pub trait LLMClientDyn: Send + Sync {
    fn completion(
        &self,
        completion: Completion,
    ) -> Pin<Box<dyn Future<Output = Result<CompletionResponse>> + Send + '_>>;

    /// Fork mutable routing state for an independently progressing agent while retaining shared
    /// provider clients and run-wide route availability. Stateless clients return `None` and may
    /// safely be shared by `Arc`.
    fn fork_for_agent(&self) -> Option<Arc<dyn LLMClientDyn>> {
        None
    }
}

/// Stamps a route's reasoning setting onto every request it serves, so agent turns, subagents,
/// compaction, and fallback/Alloy routing all carry the setting of the model actually called.
pub struct ReasoningClient {
    inner: Arc<dyn LLMClientDyn>,
    effort: ReasoningEffort,
}

impl ReasoningClient {
    pub fn wrap(
        inner: Arc<dyn LLMClientDyn>,
        effort: Option<ReasoningEffort>,
    ) -> Arc<dyn LLMClientDyn> {
        match effort {
            Some(effort) => Arc::new(Self { inner, effort }),
            None => inner,
        }
    }
}

impl LLMClientDyn for ReasoningClient {
    fn completion(
        &self,
        mut completion: Completion,
    ) -> Pin<Box<dyn Future<Output = Result<CompletionResponse>> + Send + '_>> {
        completion.reasoning = Some(self.effort);
        self.inner.completion(completion)
    }

    fn fork_for_agent(&self) -> Option<Arc<dyn LLMClientDyn>> {
        self.inner.fork_for_agent().map(|inner| {
            Arc::new(Self {
                inner,
                effort: self.effort,
            }) as Arc<dyn LLMClientDyn>
        })
    }
}

impl<T: LLMClient> LLMClientDyn for T {
    fn completion(
        &self,
        completion: Completion,
    ) -> Pin<Box<dyn Future<Output = Result<CompletionResponse>> + Send + '_>> {
        Box::pin(LLMClient::completion(self, completion))
    }
}

impl LLMClient for Box<dyn LLMClientDyn> {
    async fn completion(&self, completion: Completion) -> Result<CompletionResponse> {
        (**self).completion(completion).await
    }
}

/// What the provider said about a response carrying neither text nor a tool call. Without it an
/// exhausted output budget is indistinguishable from a model that had nothing to say.
fn empty_response_diagnosis(response: &CompletionResponse) -> String {
    let output_tokens = response.usage.output_tokens;
    match &response.finish_reason {
        FinishReason::MaxTokens => format!(
            "hit the output limit after {output_tokens} tokens without emitting content — \
             reasoning consumed the whole budget, so raise max_tokens in the reviewer block \
             (unset means 32768 on Anthropic-wire providers and the provider's own limit elsewhere)"
        ),
        other => format!("finish_reason {other:?}, {output_tokens} output tokens"),
    }
}

pub struct RetryingLLM<C> {
    inner: C,
}

pub trait WithRetryExt: Sized {
    fn with_retry(self) -> RetryingLLM<Self> {
        RetryingLLM { inner: self }
    }
}

impl<T: LLMClient> WithRetryExt for T {}

impl<C: LLMClient> LLMClient for RetryingLLM<C> {
    async fn completion(&self, completion: Completion) -> Result<CompletionResponse> {
        in_completion_session(self.retry(completion)).await
    }
}

impl<C: LLMClient> RetryingLLM<C> {
    async fn retry(&self, completion: Completion) -> Result<CompletionResponse> {
        let mut attempt = 0usize;
        loop {
            attempt += 1;
            // one span per provider round-trip: the failure CLASS is recorded, never the error text
            let span = info_span!(
                "llm.attempt",
                otel.status_code = Empty,
                "error.type" = Empty,
                gen_ai.request.model = %bounded(&completion.model),
                nitpicker.attempt = attempt as u64,
            );
            match self
                .inner
                .completion(completion.clone())
                .instrument(span.clone())
                .await
            {
                Ok(response) => {
                    if response.is_empty() {
                        span.record("otel.status_code", "ERROR");
                        span.record("error.type", ProviderFailureClass::EmptyResponse.as_str());
                        let diagnosis = empty_response_diagnosis(&response);
                        if attempt >= MAX_COMPLETION_ATTEMPTS {
                            eyre::bail!(
                                "model returned empty response after {attempt} attempts: {diagnosis}"
                            );
                        }
                        let backoff = jittered_backoff(attempt, BASE_BACKOFF_MS, MAX_BACKOFF_MS);
                        warn!(
                            model = %completion.model,
                            attempt,
                            max_attempts = MAX_COMPLETION_ATTEMPTS,
                            backoff_ms = backoff.as_millis(),
                            diagnosis,
                            "retrying after empty model response"
                        );
                        if !wait_for_retry(backoff).await {
                            eyre::bail!("shared quota exhausted after empty response: {diagnosis}");
                        }
                        continue;
                    }
                    return Ok(response);
                }
                Err(err) => {
                    let class = classify_provider_failure(&err);
                    span.record("otel.status_code", "ERROR");
                    span.record("error.type", class.as_str());
                    let policy = retry_policy_for(class);
                    if !policy.retry || attempt >= policy.max_attempts {
                        return Err(err);
                    }
                    let backoff =
                        jittered_backoff(attempt, policy.base_backoff_ms, policy.max_backoff_ms);
                    warn!(
                        model = %completion.model,
                        attempt,
                        max_attempts = policy.max_attempts,
                        backoff_ms = backoff.as_millis(),
                        error = %err,
                        "retrying model completion after error"
                    );
                    if !wait_for_retry(backoff).await {
                        return Err(err);
                    }
                }
            }
        }
    }
}

/// One model route in an alloy/fallback pool, carrying the settings that belong to it rather than
/// to the logical reviewer role. Inner clients must already be retry-wrapped.
#[derive(Clone)]
pub struct AlloySlot {
    pub client: Arc<dyn LLMClientDyn>,
    pub model: String,
    pub max_tokens: Option<u64>,
}

/// Run-local allowance shared by routes on the same subscription. Only an
/// explicit subscription limit can disable other routes.
#[derive(Clone, Default)]
pub struct SharedQuota(watch::Sender<bool>);

tokio::task_local! {
    // The same retry-wrapped client can serve different fallback slots.
    static RETRY_QUOTA: Option<SharedQuota>;
}

// Wake backoffs when a sibling exhausts the allowance. An in-flight request
// may still succeed, so only interrupt the wait between attempts.
async fn wait_for_retry(backoff: Duration) -> bool {
    let timer = tokio::time::sleep(backoff);
    let Ok(Some(quota)) = RETRY_QUOTA.try_with(Clone::clone) else {
        timer.await;
        return true;
    };
    let mut exhausted = quota.0.subscribe();
    tokio::select! {
        biased;
        _ = exhausted.wait_for(|&limited| limited) => false,
        () = timer => true,
    }
}

/// A fallback-capable route. Unlike the legacy public [`AlloySlot`] shape, clones share their
/// run-local availability and warning state so independent reviewer/aggregator clients stop
/// probing a quota-exhausted subscription and announce that one route failure only once.
#[derive(Clone)]
pub struct FallbackSlot {
    client: Arc<dyn LLMClientDyn>,
    model: String,
    max_tokens: Option<u64>,
    unavailable: Arc<AtomicBool>,
    quota: Option<SharedQuota>,
    failover_warning_emitted: Arc<AtomicBool>,
}

impl FallbackSlot {
    pub fn new(
        client: Arc<dyn LLMClientDyn>,
        model: impl Into<String>,
        max_tokens: Option<u64>,
    ) -> Self {
        Self {
            client,
            model: model.into(),
            max_tokens,
            unavailable: Arc::new(AtomicBool::new(false)),
            quota: None,
            failover_warning_emitted: Arc::new(AtomicBool::new(false)),
        }
    }

    pub fn with_shared_quota(mut self, quota: Option<SharedQuota>) -> Self {
        self.quota = quota;
        self
    }

    fn is_available(&self) -> bool {
        !self.unavailable.load(Ordering::Acquire)
            && self.quota.as_ref().is_none_or(|q| !*q.0.borrow())
    }

    fn mark_unavailable(&self, class: ProviderFailureClass) {
        if class == ProviderFailureClass::PermanentQuota(QuotaScope::Subscription)
            && let Some(quota) = &self.quota
        {
            quota.0.send_replace(true);
        }
        self.unavailable.store(true, Ordering::Release);
    }

    fn claim_failover_warning(&self) -> bool {
        !self.failover_warning_emitted.swap(true, Ordering::AcqRel)
    }

    pub fn client(&self) -> Arc<dyn LLMClientDyn> {
        Arc::clone(&self.client)
    }
}

impl From<AlloySlot> for FallbackSlot {
    fn from(slot: AlloySlot) -> Self {
        Self::new(slot.client, slot.model, slot.max_tokens)
    }
}

impl From<&FallbackSlot> for AlloySlot {
    fn from(slot: &FallbackSlot) -> Self {
        Self {
            client: Arc::clone(&slot.client),
            model: slot.model.clone(),
            max_tokens: slot.max_tokens,
        }
    }
}

/// Deterministic failover for one logical reviewer. The caller puts the configured primary first;
/// after an exhausted client retry policy, the remaining reviewer routes are tried in declaration
/// order, wrapping at the end. The same completion (including its full history) is replayed, so the
/// agent does not lose completed investigation work.
pub struct PriorityClient {
    slots: Vec<FallbackSlot>,
    active_idx: AtomicUsize,
}

impl PriorityClient {
    pub fn new(slots: Vec<FallbackSlot>) -> Result<Self> {
        if slots.is_empty() {
            eyre::bail!("PriorityClient requires at least one slot");
        }
        Ok(Self {
            slots,
            active_idx: AtomicUsize::new(0),
        })
    }
}

impl LLMClientDyn for PriorityClient {
    fn completion(
        &self,
        completion: Completion,
    ) -> Pin<Box<dyn Future<Output = Result<CompletionResponse>> + Send + '_>> {
        Box::pin(in_completion_session(complete_from_slots(
            &self.slots,
            self.active_idx.load(Ordering::Acquire),
            true,
            completion,
            Some(&self.active_idx),
        )))
    }

    fn fork_for_agent(&self) -> Option<Arc<dyn LLMClientDyn>> {
        Some(Arc::new(Self {
            slots: self.slots.clone(),
            active_idx: AtomicUsize::new(self.active_idx.load(Ordering::Acquire)),
        }))
    }
}

/// Randomly chooses the first model for every completion — see
/// https://xbow.com/blog/alloy-agents. With fallback enabled, a failed random pick falls through
/// the remaining configured reviewers in declaration order.
pub struct AlloyClient {
    slots: Vec<FallbackSlot>,
    fallback: bool,
}

impl AlloyClient {
    pub fn new(slots: Vec<AlloySlot>) -> Result<Self> {
        Self::build(slots.into_iter().map(FallbackSlot::from).collect(), false)
    }

    pub fn new_with_fallback_routes(slots: Vec<FallbackSlot>) -> Result<Self> {
        Self::build(slots, true)
    }

    fn build(slots: Vec<FallbackSlot>, fallback: bool) -> Result<Self> {
        if slots.is_empty() {
            eyre::bail!("AlloyClient requires at least one slot");
        }
        Ok(Self { slots, fallback })
    }

    fn available_indices(&self) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| slot.is_available().then_some(index))
            .collect()
    }

    fn pick_idx(&self) -> Option<usize> {
        use rand::RngExt;
        let available = self.available_indices();
        if available.is_empty() {
            return None;
        }
        Some(available[rand::rng().random_range(0..available.len())])
    }
}

impl LLMClientDyn for AlloyClient {
    fn completion(
        &self,
        completion: Completion,
    ) -> Pin<Box<dyn Future<Output = Result<CompletionResponse>> + Send + '_>> {
        match self.pick_idx() {
            Some(start_idx) => Box::pin(in_completion_session(complete_from_slots(
                &self.slots,
                start_idx,
                self.fallback,
                completion,
                None,
            ))),
            None => Box::pin(async {
                eyre::bail!("all configured model routes are unavailable for this run")
            }),
        }
    }
}

#[derive(Debug)]
enum ReplyError {
    Empty(String),
    ToolMismatch(String),
}

impl std::fmt::Display for ReplyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty(reason) | Self::ToolMismatch(reason) => f.write_str(reason),
        }
    }
}

impl std::error::Error for ReplyError {}

fn tool_protocol_error(
    choice: Option<&ToolChoice>,
    declared: impl Fn(&ToolName) -> bool,
    response: &CompletionResponse,
) -> Option<String> {
    if response.finish_reason == FinishReason::ToolUse {
        if matches!(choice, Some(ToolChoice::None)) {
            return Some("called a tool on a text-only turn".to_string());
        }
        let mut calls = response.tool_call_refs().peekable();
        if calls.peek().is_none() {
            return Some("reported tool use without returning a tool call".to_string());
        }
        for call in calls {
            let name = &call.function.name;
            if !declared(name) {
                return Some(format!("called undeclared tool '{name}'"));
            }
            if let Some(ToolChoice::Specific { function_names }) = choice
                && !function_names.contains(name)
            {
                return Some(format!(
                    "called tool '{name}' instead of the specifically requested tool"
                ));
            }
        }
    } else if matches!(
        choice,
        Some(ToolChoice::Required | ToolChoice::Specific { .. })
    ) {
        return Some("returned text instead of the required tool call".to_string());
    }
    None
}

async fn complete_from_slots(
    slots: &[FallbackSlot],
    start_idx: usize,
    fallback: bool,
    completion: Completion,
    sticky_index: Option<&AtomicUsize>,
) -> Result<CompletionResponse> {
    if !fallback {
        let slot = &slots[start_idx];
        let mut request = completion;
        request.model = slot.model.clone();
        request.max_tokens = slot.max_tokens;
        let mut response = slot.client.completion(request).await?;
        response.selected_model = Some(slot.model.clone());
        return Ok(response);
    }

    let attempts = slots.len();
    let mut last_err = None;
    let mut attempted_models = Vec::with_capacity(attempts);

    for offset in 0..attempts {
        let idx = (start_idx + offset) % slots.len();
        let slot = &slots[idx];
        if !slot.is_available() {
            continue;
        }
        let mut request = completion.clone();
        request.model = slot.model.clone();
        // A cap belongs to the selected model route, not the logical role whose turn this is.
        request.max_tokens = slot.max_tokens;
        attempted_models.push(slot.model.clone());
        let response = RETRY_QUOTA
            .scope(slot.quota.clone(), slot.client.completion(request))
            .await;
        let (err, sticky_failure) = match response {
            Ok(mut response) => {
                let protocol_error = match &response.finish_reason {
                    FinishReason::MaxTokens => Some(format!(
                        "model route '{}' reached its output token limit after {} tokens",
                        slot.model, response.usage.output_tokens
                    )),
                    _ => tool_protocol_error(
                        completion.tool_choice.as_ref(),
                        |name| completion.tools.iter().any(|tool| &tool.name == name),
                        &response,
                    )
                    .map(|reason| format!("model route '{}': {reason}", slot.model)),
                };
                if let Some(message) = protocol_error {
                    (eyre::eyre!(message), false)
                } else {
                    response.selected_model = Some(slot.model.clone());
                    if let Some(index) = sticky_index {
                        index.store(idx, Ordering::Release);
                    }
                    return Ok(response);
                }
            }
            Err(err) => {
                let class = classify_provider_failure(&err);
                if class.is_sticky() {
                    slot.mark_unavailable(class);
                }
                (err, class.is_sticky())
            }
        };
        if let Some(next_idx) = (1..attempts - offset)
            .map(|step| (idx + step) % slots.len())
            .find(|&candidate| slots[candidate].is_available())
        {
            if sticky_failure {
                if slot.claim_failover_warning() {
                    warn!(
                        failed_model = %slot.model,
                        next_model = %slots[next_idx].model,
                        "model unavailable; trying next configured reviewer"
                    );
                } else {
                    debug!(
                        failed_model = %slot.model,
                        next_model = %slots[next_idx].model,
                        error = ?err,
                        "duplicate unavailable-route failure; continuing with fallback"
                    );
                }
            } else {
                warn!(
                    failed_model = %slot.model,
                    next_model = %slots[next_idx].model,
                    error = %err,
                    "model failed; trying next configured reviewer"
                );
            }
        }
        last_err = Some(err);
    }

    match last_err {
        Some(err) => {
            let attempted = attempted_models.join(" -> ");
            Err(err.wrap_err(format!("all model routes failed ({attempted})")))
        }
        None => eyre::bail!("all configured model routes are unavailable for this run"),
    }
}

/// Run a single completion under a concurrency permit. The permit is held only for the duration of
/// this one call and released immediately after — never across a subagent spawn — so callers may
/// block on acquire without risking deadlock. This is the single chokepoint that bounds account-wide
/// in-flight LLM calls; route every concurrent completion (agent turns, compaction) through it.
pub async fn throttled_completion(
    semaphore: &Semaphore,
    client: &Arc<dyn LLMClientDyn>,
    completion: Completion,
) -> Result<CompletionResponse> {
    let queued = Instant::now();
    let _permit = semaphore.acquire().await.expect("llm semaphore closed");
    // the span starts after the permit so its duration is provider latency; the wait is an attribute
    let queue_wait_ms = queued.elapsed().as_millis() as u64;
    let requested_model = bounded(&completion.model).to_string();
    let span = info_span!(
        "chat",
        otel.name = %format!("chat {requested_model}"),
        otel.kind = "client",
        otel.status_code = Empty,
        gen_ai.operation.name = "chat",
        gen_ai.request.model = %requested_model,
        gen_ai.request.max_tokens = completion.max_tokens,
        gen_ai.response.model = Empty,
        gen_ai.response.finish_reasons = Empty,
        gen_ai.usage.input_tokens = Empty,
        gen_ai.usage.output_tokens = Empty,
        gen_ai.usage.cache_read.input_tokens = Empty,
        gen_ai.usage.cache_creation.input_tokens = Empty,
        nitpicker.queue_wait_ms = queue_wait_ms,
    );
    let result = client.completion(completion).instrument(span.clone()).await;
    match &result {
        Ok(response) => {
            let response_model = response
                .selected_model
                .as_deref()
                .map_or(requested_model.as_str(), bounded);
            span.record("gen_ai.response.model", response_model);
            span.record(
                "gen_ai.response.finish_reasons",
                finish_reason_label(&response.finish_reason),
            );
            span.record("gen_ai.usage.input_tokens", response.usage.input_tokens);
            span.record("gen_ai.usage.output_tokens", response.usage.output_tokens);
            span.record(
                "gen_ai.usage.cache_read.input_tokens",
                response.usage.cached_input_tokens,
            );
            span.record(
                "gen_ai.usage.cache_creation.input_tokens",
                response.usage.cache_creation_input_tokens,
            );
        }
        Err(_) => {
            span.record("otel.status_code", "ERROR");
        }
    }
    result
}

struct RetryPolicy {
    retry: bool,
    max_attempts: usize,
    base_backoff_ms: u64,
    max_backoff_ms: u64,
}

#[cfg(test)]
fn retry_policy(err: &eyre::Report) -> RetryPolicy {
    retry_policy_for(classify_provider_failure(err))
}

fn retry_policy_for(class: ProviderFailureClass) -> RetryPolicy {
    match class {
        // A rolling subscription allowance measured in hours cannot recover within this command.
        // Surface it immediately so fallback can move on instead of entering the 429 backoff loop.
        ProviderFailureClass::PermanentQuota(_) => RetryPolicy {
            retry: false,
            max_attempts: 0,
            base_backoff_ms: 0,
            max_backoff_ms: 0,
        },
        ProviderFailureClass::RateLimit => RetryPolicy {
            retry: true,
            max_attempts: RATE_LIMIT_MAX_COMPLETION_ATTEMPTS,
            base_backoff_ms: RATE_LIMIT_BASE_BACKOFF_MS,
            max_backoff_ms: RATE_LIMIT_MAX_BACKOFF_MS,
        },
        ProviderFailureClass::ContextLength | ProviderFailureClass::NonRetryableClient => {
            RetryPolicy {
                retry: false,
                max_attempts: 0,
                base_backoff_ms: 0,
                max_backoff_ms: 0,
            }
        }
        ProviderFailureClass::Transport => RetryPolicy {
            retry: true,
            max_attempts: TRANSPORT_MAX_COMPLETION_ATTEMPTS,
            base_backoff_ms: RATE_LIMIT_BASE_BACKOFF_MS,
            max_backoff_ms: RATE_LIMIT_MAX_BACKOFF_MS,
        },
        ProviderFailureClass::Server
        | ProviderFailureClass::EmptyResponse
        | ProviderFailureClass::Unknown => RetryPolicy {
            retry: true,
            max_attempts: MAX_COMPLETION_ATTEMPTS,
            base_backoff_ms: BASE_BACKOFF_MS,
            max_backoff_ms: MAX_BACKOFF_MS,
        },
    }
}

/// Exact provider error codes which describe a request that cannot succeed unchanged. These are
/// read from structured `error.code` / `error.type` / `error.status` / `error_type` fields, never
/// searched for in a rendered error string.
const NON_RETRYABLE_ERROR_CODES: &[&str] = &[
    "authentication_error",
    "invalid_api_key",
    "permission_error",
    "permission_denied",
    "invalid_request_error",
    "not_found_error",
];

/// Exact transient overload/throttling codes which warrant the longer rate-limit backoff policy.
const RATE_LIMIT_ERROR_CODES: &[&str] = &[
    "rate_limit_error",
    "rate_limit_exceeded",
    "overloaded_error",
];

/// Exact provider codes/types for allowance or billing exhaustion which cannot recover during
/// this command. Matched before message heuristics so providers with structured quota types do
/// not depend on English error wording.
const PERMANENT_QUOTA_ERROR_CODES: &[&str] = &[
    // OpenAI / Codex
    "insufficient_quota",
    "usage_limit_reached",
    "billing_hard_limit_reached",
    // Grok CLI
    "subscription:free-usage-exhausted",
    "subscription:usage-exhausted",
    // Kimi / Moonshot
    "exceeded_current_quota_error",
    "insufficient_balance_error",
    // Anthropic / OpenAI-compatible gateways
    "billing_error",
    "credit_balance_too_low",
    "insufficient_balance",
    "quota_exceeded",
    // Z.ai / Zhipu (GLM Coding Plan): 1113 = insufficient balance / no package,
    // 1308 / 1310 = rolling 5h / weekly / monthly usage limit reached
    "1113",
    "1308",
    "1310",
    // MiniMax (PAYG / M Plan): 1008 = insufficient balance, 2056 = usage/token-plan quota reached
    "1008",
    "2056",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum QuotaScope {
    Route,
    Subscription,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProviderFailureClass {
    Server,
    PermanentQuota(QuotaScope),
    RateLimit,
    Transport,
    ContextLength,
    NonRetryableClient,
    EmptyResponse,
    Unknown,
}

impl ProviderFailureClass {
    fn is_sticky(self) -> bool {
        matches!(self, Self::PermanentQuota(_) | Self::RateLimit)
    }

    /// Stable `error.type` vocabulary for the `llm.attempt` span.
    fn as_str(self) -> &'static str {
        match self {
            Self::Server => "server",
            Self::PermanentQuota(_) => "permanent_quota",
            Self::RateLimit => "rate_limit",
            Self::Transport => "transport",
            Self::ContextLength => "context_length",
            Self::NonRetryableClient => "non_retryable_client",
            Self::EmptyResponse => "empty_response",
            Self::Unknown => "unknown",
        }
    }
}

#[derive(Debug, Default)]
struct ProviderErrorFacts {
    status: Option<u16>,
    body_status: Option<u16>,
    body_code_status: Option<u16>,
    codes: Vec<String>,
    messages: Vec<String>,
}

impl ProviderErrorFacts {
    fn from_report(err: &eyre::Report) -> Option<Self> {
        let completion_error = err
            .chain()
            .find_map(|source| source.downcast_ref::<ProviderError>())?;
        let mut facts = Self {
            status: completion_error
                .provider_response_status()
                .map(|status| status.as_u16()),
            ..Self::default()
        };
        match completion_error.provider_response_json() {
            Ok(Some(body)) => {
                collect_provider_status_hints(&body, &mut facts);
                collect_provider_error_fields(&body, &mut facts);
            }
            Err(_) => {
                if let Some(body) = completion_error.provider_response_body() {
                    // Some compatible gateways return text/plain. This is the sole unstructured
                    // compatibility input: it is still the provider body, never the rendered
                    // eyre chain or surrounding diagnostic text.
                    facts.messages.push(body.to_string());
                }
            }
            Ok(None) => {}
        }
        Some(facts)
    }

    fn effective_status(&self) -> Option<u16> {
        match self.status {
            Some(status) if !(200..300).contains(&status) => Some(status),
            _ => self.body_status.or(self.body_code_status).or(self.status),
        }
    }

    fn has_code(&self, expected: &[&str]) -> bool {
        self.codes
            .iter()
            .any(|code| expected.contains(&code.as_str()))
    }
}

fn numeric_field(object: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<u16> {
    keys.iter().find_map(|key| {
        object
            .get(*key)
            .and_then(Value::as_u64)
            .and_then(|value| u16::try_from(value).ok())
    })
}

/// Rank body-carried status hints by their semantic position instead of whichever numeric field a
/// recursive traversal happens to encounter first. Top-level status fields describe an envelope;
/// a numeric provider `code` is only a fallback for 2xx/statusless error envelopes.
fn collect_provider_status_hints(value: &Value, facts: &mut ProviderErrorFacts) {
    let Some(root) = value.as_object() else {
        return;
    };
    facts.body_status = numeric_field(root, &["status", "statusCode", "status_code"]);
    facts.body_code_status = numeric_field(root, &["code"]);

    if let Some(error) = root.get("error").and_then(Value::as_object) {
        facts.body_status = facts
            .body_status
            .or_else(|| numeric_field(error, &["status", "statusCode", "status_code"]));
        facts.body_code_status = facts
            .body_code_status
            .or_else(|| numeric_field(error, &["code"]));
    }
}

/// Collect only semantically named scalar fields from a provider JSON error envelope. Recursing
/// covers gateway shapes such as `{ "upstream": { "error": ... } }`; the real outer HTTP status
/// is stored separately and always wins over nested provider facts.
fn collect_provider_error_fields(value: &Value, facts: &mut ProviderErrorFacts) {
    match value {
        Value::Object(object) => {
            for (key, value) in object {
                match (key.as_str(), value) {
                    ("code" | "type" | "status" | "error_type", Value::String(value)) => {
                        facts.codes.push(value.to_ascii_lowercase());
                    }
                    // Vendor-specific numeric business error codes (e.g. Z.ai 1113/1308, MiniMax
                    // 1008/2056) live above the HTTP status range; normalize them into `codes`
                    // so string and integer encodings match identically.
                    ("code" | "status_code", Value::Number(num))
                        if num.as_u64().is_some_and(|n| n >= 1000) =>
                    {
                        if let Some(n) = num.as_u64() {
                            facts.codes.push(n.to_string());
                        }
                    }
                    ("message", Value::String(value)) => facts.messages.push(value.clone()),
                    _ => collect_provider_error_fields(value, facts),
                }
            }
        }
        Value::Array(values) => {
            for value in values {
                collect_provider_error_fields(value, facts);
            }
        }
        _ => {}
    }
}

/// Keep Codex's stored provider error bounded without turning valid JSON into an unparseable
/// prefix. Large structured bodies are projected to the exact facts used by the classifier;
/// malformed/text bodies retain the old bounded-prefix behavior.
pub(crate) fn compact_provider_error_body(body: &str, compact_above_bytes: usize) -> String {
    if body.len() <= compact_above_bytes {
        return body.to_string();
    }
    let Ok(value) = serde_json::from_str::<Value>(body) else {
        return truncate_utf8(body, compact_above_bytes);
    };
    let mut facts = ProviderErrorFacts::default();
    collect_provider_status_hints(&value, &mut facts);
    collect_provider_error_fields(&value, &mut facts);
    let codes = facts
        .codes
        .into_iter()
        .take(16)
        .map(|code| serde_json::json!({ "code": truncate_utf8(&code, 128) }))
        .collect::<Vec<_>>();
    let messages = facts
        .messages
        .into_iter()
        .take(4)
        .map(|message| serde_json::json!({ "message": truncate_utf8(&message, 512) }))
        .collect::<Vec<_>>();
    serde_json::json!({
        "status": facts.body_status,
        "code": facts.body_code_status,
        "details": codes,
        "messages": messages,
    })
    .to_string()
}

fn truncate_utf8(value: &str, max_bytes: usize) -> String {
    if value.len() <= max_bytes {
        return value.to_string();
    }
    let end = floor_char_boundary(value, max_bytes);
    format!("{}…", &value[..end])
}

fn classify_provider_failure(err: &eyre::Report) -> ProviderFailureClass {
    if let Some(reply) = err.downcast_ref::<ReplyError>() {
        return match reply {
            ReplyError::Empty(_) => ProviderFailureClass::EmptyResponse,
            ReplyError::ToolMismatch(_) => ProviderFailureClass::NonRetryableClient,
        };
    }
    let provider_error = err
        .chain()
        .find_map(|source| source.downcast_ref::<ProviderError>());
    if let Some(
        error @ (ProviderError::Http(_) | ProviderError::Truncated | ProviderError::Stalled(_)),
    ) = provider_error
    {
        return match error.is_retryable() {
            true => ProviderFailureClass::Transport,
            false => ProviderFailureClass::NonRetryableClient,
        };
    }
    if matches!(provider_error, Some(ProviderError::UnsupportedOption(_))) {
        return ProviderFailureClass::NonRetryableClient;
    }
    let Some(facts) = ProviderErrorFacts::from_report(err) else {
        return ProviderFailureClass::Unknown;
    };
    let status = facts.effective_status();

    // Anthropic defines a captured HTTP 529 carrying `overloaded_error` as provider overload. It
    // follows the longer overload/throttling policy; an arbitrary gateway 5xx with a nested
    // overload payload must still retain normal server-error precedence.
    if facts.status == Some(529) && facts.has_code(&["overloaded_error"]) {
        return ProviderFailureClass::RateLimit;
    }
    // The captured HTTP status is otherwise the outer response. A gateway 5xx therefore remains
    // transient even when its JSON body embeds an upstream quota or client-error payload.
    if status.is_some_and(|status| (500..600).contains(&status)) {
        return ProviderFailureClass::Server;
    }
    // Go can also forward a model vendor's own quota errors. Only Go's allowance
    // error is evidence that the other models on that subscription are blocked.
    if facts.has_code(&["gousagelimiterror"]) {
        return ProviderFailureClass::PermanentQuota(QuotaScope::Subscription);
    }
    // Structured quota/billing signals take precedence over message heuristics and generic 4xx/429.
    // HTTP 402 (Payment Required) always indicates exhausted credits/balance (OpenRouter, etc.).
    if status == Some(402)
        || facts.has_code(PERMANENT_QUOTA_ERROR_CODES)
        || facts
            .messages
            .iter()
            .any(|message| is_long_window_quota_message(message))
    {
        return ProviderFailureClass::PermanentQuota(QuotaScope::Route);
    }
    if facts.has_code(RATE_LIMIT_ERROR_CODES) || status == Some(429) {
        return ProviderFailureClass::RateLimit;
    }
    if facts.has_code(&["context_length_exceeded"])
        || (facts.has_code(&["invalid_request_error"])
            && facts
                .messages
                .iter()
                .any(|message| message.to_ascii_lowercase().contains("prompt is too long")))
    {
        return ProviderFailureClass::ContextLength;
    }
    if facts.has_code(NON_RETRYABLE_ERROR_CODES)
        || status.is_some_and(|status| (400..=404).contains(&status))
    {
        return ProviderFailureClass::NonRetryableClient;
    }
    ProviderFailureClass::Unknown
}

pub(crate) fn provider_http_status(err: &eyre::Report) -> Option<u16> {
    ProviderErrorFacts::from_report(err).and_then(|facts| facts.effective_status())
}

pub(crate) fn provider_error_has_code(err: &eyre::Report, expected: &[&str]) -> bool {
    ProviderErrorFacts::from_report(err).is_some_and(|facts| facts.has_code(expected))
}

/// Whether an error chain reports a context-window overflow — the one synthesis failure
/// where "select fewer presets" is real remediation. Matches the OpenAI-style type token
/// (`context_length_exceeded`) and the Anthropic shape — an `invalid_request_error` whose
/// message says the prompt is too long; a generic `invalid_request_error` alone does NOT
/// qualify (those are malformed-request bugs, not size problems).
pub fn is_context_length_error(err: &eyre::Report) -> bool {
    classify_provider_failure(err) == ProviderFailureClass::ContextLength
}

#[cfg(test)]
fn is_non_retryable_client_error(err: &eyre::Report) -> bool {
    matches!(
        classify_provider_failure(err),
        ProviderFailureClass::ContextLength | ProviderFailureClass::NonRetryableClient
    )
}

#[cfg(test)]
fn is_rate_limit_error(err: &eyre::Report) -> bool {
    classify_provider_failure(err) == ProviderFailureClass::RateLimit
}

#[cfg(test)]
fn is_long_window_quota_error(err: &eyre::Report) -> bool {
    matches!(
        classify_provider_failure(err),
        ProviderFailureClass::PermanentQuota(_)
    )
}

/// Narrow fallback for providers that report quota/balance exhaustion under a generic error type
/// (e.g. Anthropic `400 invalid_request_error` with "credit balance is too low", Gemini `429
/// RESOURCE_EXHAUSTED` with "exceeded your current quota", or older Kimi `access_terminated_error`
/// 5h-window limits). Prefer adding structured `code`/`type` values to
/// [`PERMANENT_QUOTA_ERROR_CODES`] whenever a provider exposes one.
fn is_long_window_quota_message(msg: &str) -> bool {
    let msg = msg.to_ascii_lowercase();
    msg.contains("out of tokens")
        || msg.contains("hit your usage limit")
        || msg.contains("usage limit has been reached")
        || msg.contains("credit balance is too low")
        || msg.contains("insufficient balance")
        || msg.contains("exceeded your current quota")
        || ((msg.contains("usage limit") || msg.contains("token limit"))
            && (msg.contains("window")
                || msg.contains("reset")
                || msg.contains("refresh")
                || msg.contains("billing cycle")
                || msg.contains("next cycle")
                || msg.contains("5h")
                || msg.contains("5 h")
                || msg.contains("5 hour")))
}

/// Whether an error represents an operational provider limit that cannot recover during this run.
/// CLI layers use this to present a concise message while retaining the full report at debug level.
pub fn is_operational_limit_error(err: &eyre::Report) -> bool {
    is_sticky_fallback_error(err)
}

fn is_sticky_fallback_error(err: &eyre::Report) -> bool {
    classify_provider_failure(err).is_sticky()
}

fn jittered_backoff(attempt: usize, base_backoff_ms: u64, max_backoff_ms: u64) -> Duration {
    use rand::RngExt;
    let exp = 2u64.saturating_pow((attempt - 1) as u32);
    let base = (base_backoff_ms * exp).min(max_backoff_ms);
    let jittered = (base as f64 * rand::rng().random_range(0.5..1.5)).round() as u64;
    Duration::from_millis(jittered.max(1))
}

/// OpenRouter fails a Gemini turn over between upstreams (Vertex, AI Studio), and each rejects
/// a thought signature the other minted with a 400 that names it only in the gateway's `raw`
/// upstream text. History without signatures is accepted.
fn is_foreign_thought_signature_rejection(err: &ProviderError) -> bool {
    fn raw_mentions_signature(value: &Value) -> bool {
        match value {
            Value::Object(object) => {
                object
                    .iter()
                    .any(|(key, value)| match (key.as_str(), value) {
                        ("raw", Value::String(raw)) => {
                            raw.to_ascii_lowercase().contains("thought signature")
                        }
                        _ => raw_mentions_signature(value),
                    })
            }
            Value::Array(values) => values.iter().any(raw_mentions_signature),
            _ => false,
        }
    }
    let status = err.provider_response_status().map(|status| status.as_u16());
    match (status, err.provider_response_json()) {
        (Some(400), Ok(Some(body))) => raw_mentions_signature(&body),
        _ => false,
    }
}

/// The request with every reasoning block dropped from its history; an assistant message left
/// with no content is dropped whole. `None` when nothing but reasoning was sent.
fn without_reasoning(
    mut request: rig_core::completion::CompletionRequest,
) -> Option<rig_core::completion::CompletionRequest> {
    request
        .chat_history
        .retain_mut(|message| match Arc::make_mut(message) {
            Message::Assistant(turn) => {
                turn.content
                    .retain(|item| !matches!(item, AssistantContent::Reasoning(_)));
                !turn.content.is_empty()
            }
            _ => true,
        });
    (!request.chat_history.is_empty()).then_some(request)
}

fn is_local_base_url(base_url: Option<&str>) -> bool {
    base_url
        .map(|u| u.starts_with("http://localhost") || u.starts_with("http://127.0.0.1"))
        .unwrap_or(false)
}

/// Resolve the API key when its env var is unset: a local base_url needs no real key, otherwise it
/// is a hard error naming the missing var.
fn missing_or_local(key_env: &str, base_url: Option<&str>) -> Result<String> {
    if is_local_base_url(base_url) {
        Ok("local".to_string())
    } else {
        Err(eyre::eyre!("missing env var {key_env}"))
    }
}

pub enum LLMProvider {
    Anthropic {
        base_url: Option<String>,
        api_key_env: Option<String>,
    },
    Gemini {
        base_url: Option<String>,
        api_key_env: Option<String>,
    },
    OpenAi {
        base_url: Option<String>,
        api_key_env: Option<String>,
    },
    OpenRouter {
        api_key_env: String,
    },
    OpenCode {
        service: OpenCodeService,
        base_url: Option<String>,
        api_key_env: Option<String>,
    },
}

#[derive(Clone, Copy)]
pub enum OpenCodeService {
    Console,
    Go,
}

tokio::task_local! {
    pub(crate) static OPENCODE_SESSION: String;
}

// Synthesis, reflect and standalone library calls have no run_agent scope. The outermost
// routing or retry loop owns their session; inner loops and agent turns keep the existing ID.
async fn in_completion_session<T>(call: impl Future<Output = T>) -> T {
    match OPENCODE_SESSION.try_with(|_| ()) {
        Ok(()) => call.await,
        Err(_) => {
            OPENCODE_SESSION
                .scope(uuid::Uuid::new_v4().to_string(), call)
                .await
        }
    }
}

impl LLMProvider {
    pub fn client_from_env(&self) -> Result<Box<dyn LLMClientDyn>> {
        match self {
            LLMProvider::Anthropic {
                base_url,
                api_key_env,
            } => {
                // First-party Anthropic supports cache_control. An arbitrary compatible gateway
                // may reject that field, so custom base URLs keep the legacy request shape unless
                // they are constructed explicitly as an AnthropicPromptCachingClient.
                let enable_prompt_caching = base_url.is_none();
                let key_env = api_key_env.as_deref().unwrap_or("ANTHROPIC_API_KEY");
                let api_key = std::env::var(key_env)
                    .or_else(|_| missing_or_local(key_env, base_url.as_deref()))?;
                let config = anthropic::AnthropicConfig::new(api_key);
                let config = match base_url {
                    Some(url) => config.with_base_url(url),
                    None => config,
                };
                Ok(Box::new(RigClient::Anthropic(
                    config,
                    enable_prompt_caching,
                )))
            }
            LLMProvider::Gemini {
                base_url,
                api_key_env,
            } => {
                // An explicit api_key_env overrides the GEMINI_API_KEY → GOOGLE_AI_API_KEY default
                // chain; a local base_url needs no key (mirrors the Anthropic/OpenAi arms).
                let api_key = match api_key_env {
                    Some(key_env) => std::env::var(key_env)
                        .or_else(|_| missing_or_local(key_env, base_url.as_deref()))?,
                    None => std::env::var("GEMINI_API_KEY")
                        .or_else(|_| std::env::var("GOOGLE_AI_API_KEY"))
                        .or_else(|_| {
                            missing_or_local(
                                "GEMINI_API_KEY (or GOOGLE_AI_API_KEY)",
                                base_url.as_deref(),
                            )
                        })?,
                };
                let config = gemini::GeminiConfig::new(api_key);
                let config = match base_url {
                    Some(url) => config.with_base_url(url),
                    None => config,
                };
                Ok(Box::new(RigClient::Gemini(
                    config.connect(default_llm_http_client()),
                )))
            }
            LLMProvider::OpenAi {
                base_url,
                api_key_env,
            } => {
                let key_env = api_key_env.as_deref().unwrap_or("OPENAI_API_KEY");
                let api_key = std::env::var(key_env)
                    .or_else(|_| missing_or_local(key_env, base_url.as_deref()))?;
                Ok(Box::new(RigClient::openai(api_key, base_url.as_deref())))
            }
            LLMProvider::OpenRouter { api_key_env } => {
                let api_key = std::env::var(api_key_env)
                    .map_err(|_| eyre::eyre!("missing env var {api_key_env}"))?;
                Ok(Box::new(RigClient::openrouter(&api_key)?))
            }
            LLMProvider::OpenCode {
                service,
                base_url,
                api_key_env,
            } => {
                let key_env = api_key_env.as_deref().unwrap_or("OPENCODE_API_KEY");
                let key = std::env::var(key_env)
                    .or_else(|_| missing_or_local(key_env, base_url.as_deref()))?;
                let http = llm_http_client(
                    reqwest::Client::builder()
                        .user_agent(concat!("nitpicker-agent/", env!("CARGO_PKG_VERSION"))),
                )?;
                Ok(Box::new(OpenCodeClient {
                    service: *service,
                    key: key.into(),
                    base_url: match service {
                        OpenCodeService::Console => base_url.clone(),
                        OpenCodeService::Go => {
                            crate::opencode::go_base_url_override(base_url.as_deref())
                                .map(str::to_owned)
                        }
                    },
                    http,
                }))
            }
        }
    }
}

struct OpenCodeClient {
    service: OpenCodeService,
    key: rig_core::wire::Secret,
    base_url: Option<String>,
    http: ReqwestClient,
}

impl LLMClient for OpenCodeClient {
    async fn completion(&self, completion: Completion) -> Result<CompletionResponse> {
        use rig_core::{catalog::Catalog, providers::registry::ConnectOptions};
        let provider = match self.service {
            OpenCodeService::Console => "opencode",
            OpenCodeService::Go => "opencode-go",
        };
        let model_name = completion.model.clone();
        let reference = format!("{provider}/{model_name}");
        let mut options = ConnectOptions::new()
            .api_key(self.key.clone())
            .http(self.http.clone());
        if let Some(url) = &self.base_url {
            options = options.base_url(url);
        }
        let mut request = CompletionRequest::from(completion);
        let mut constraint = None;
        let model = match self.service {
            OpenCodeService::Console => {
                Catalog::builtin().connect_with(reference.as_str(), options)?
            }
            OpenCodeService::Go => {
                // Standalone clients have no agent or fallback loop to enforce
                // the caller's choice once the wire constraint is relaxed.
                constraint = request.tool_choice.clone().map(|choice| {
                    let names = request
                        .tools
                        .iter()
                        .map(|t| t.name.clone())
                        .collect::<Vec<_>>();
                    (choice, names)
                });
                crate::opencode::adapt_go_tools(&model_name, &mut request);
                let session = OPENCODE_SESSION
                    .try_with(String::clone)
                    .unwrap_or_else(|_| uuid::Uuid::new_v4().to_string());
                if crate::opencode::uses_generate_content(&model_name) {
                    crate::opencode::generate_content(
                        &model_name,
                        self.base_url.as_deref(),
                        &self.key,
                        &session,
                        self.http.clone(),
                    )
                    .await?
                } else {
                    request.options.cache_key = Some(session);
                    crate::opencode::GO_CATALOG.connect_with(reference.as_str(), options)?
                }
            }
        };
        let response = model
            .call(request)
            .await
            .map_err(eyre::Report::new)
            .wrap_err_with(|| format!("{provider} completion failed for model '{model_name}'"))?;
        use rig_core::completion::FinishReason as RigFinish;
        let truncated = matches!(
            response.finish_reason(),
            Some(RigFinish::Length | RigFinish::ContentFilter)
        );
        let response = CompletionResponse::from_rig(response, model_name);
        if !truncated
            && let Some((choice, names)) = constraint
            && let Some(reason) =
                tool_protocol_error(Some(&choice), |name| names.contains(name), &response)
        {
            // A missing reply can recover on retry, unlike a conflicting tool or text.
            if response.is_empty() {
                let diagnosis = empty_response_diagnosis(&response);
                eyre::bail!(ReplyError::Empty(format!(
                    "{reference} returned an empty response: {diagnosis}"
                )));
            }
            eyre::bail!(ReplyError::ToolMismatch(format!("{reference} {reason}")));
        }
        Ok(response)
    }
}

pub fn openrouter_headers() -> Result<reqwest::header::HeaderMap> {
    let mut headers = reqwest::header::HeaderMap::new();
    headers.insert(
        "HTTP-Referer",
        "https://github.com/arsenyinfo/nitpicker".parse()?,
    );
    headers.insert("X-OpenRouter-Title", "nitpicker".parse()?);
    headers.insert(
        "X-OpenRouter-Categories",
        "cli-agent,programming-app".parse()?,
    );
    Ok(headers)
}

pub(crate) enum RigClient {
    Anthropic(anthropic::AnthropicConfig, bool),
    Gemini(gemini::Gemini),
    OpenAi(openai::OpenAI),
    OpenRouter(openai::OpenAIConfig, ReqwestClient),
}

/// Give up establishing a connection to a model API after this long.
const LLM_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Abort a completion after this long without a byte from the model API. Completions are not
/// streamed, so the reply arrives in one piece when generation ends: this bounds a whole turn,
/// well above the longest healthy one. Neither rig's shared client nor `reqwest::Client::new()`
/// sets a timeout, so without it a request the server accepted but never answers holds its
/// reviewer until the review deadline. A timeout is a transient transport failure, which the
/// retry policy sends again.
const LLM_READ_TIMEOUT: Duration = Duration::from_secs(300);

/// A model API client built from `builder`, with the timeouts above.
fn llm_http_client(builder: reqwest::ClientBuilder) -> Result<ReqwestClient> {
    llm_http_client_with(builder, LLM_READ_TIMEOUT)
}

fn llm_http_client_with(
    builder: reqwest::ClientBuilder,
    read_timeout: Duration,
) -> Result<ReqwestClient> {
    let client = builder
        .connect_timeout(LLM_CONNECT_TIMEOUT)
        .read_timeout(read_timeout)
        .build()
        .wrap_err("building the model API HTTP client")?;
    Ok(ReqwestClient::from(client))
}

/// The shared timed client for providers that need no headers of their own. If reqwest cannot
/// build one, rig's shared client takes over and reports the build error on every send.
fn default_llm_http_client() -> ReqwestClient {
    static SHARED: std::sync::LazyLock<Option<ReqwestClient>> = std::sync::LazyLock::new(|| {
        llm_http_client(reqwest::Client::builder())
            .inspect_err(|error| warn!("model API client has no timeouts: {error:#}"))
            .ok()
    });
    SHARED.clone().unwrap_or_default()
}

impl RigClient {
    pub(crate) fn openai(key: impl Into<rig_core::wire::Secret>, base_url: Option<&str>) -> Self {
        let config = openai::OpenAIConfig::new(key).with_route(openai::wire::Route::Chat);
        let config = match base_url {
            Some(url) => config.with_base_url(url),
            None => config,
        };
        Self::OpenAi(config.connect(default_llm_http_client()))
    }

    pub(crate) fn openrouter(key: &str) -> Result<Self> {
        let config = openai::OpenAIConfig::with_key(&openai::wire::OPENROUTER, key);
        let http =
            llm_http_client(reqwest::Client::builder().default_headers(openrouter_headers()?))?;
        Ok(Self::OpenRouter(config, http))
    }
}

impl LLMClient for RigClient {
    async fn completion(&self, completion: Completion) -> Result<CompletionResponse> {
        let model_name = completion.model.clone();
        // Read before the conversion: rig's request has no slot for it.
        let breakpoints = completion.cache_breakpoints;
        let mut request = CompletionRequest::from(completion);
        let response = match self {
            Self::Anthropic(config, caching) => {
                request.max_tokens.get_or_insert(ANTHROPIC_DEFAULT_MAX_TOKENS);
                let wire = config.completion(&model_name);
                let wire = match caching {
                    true => {
                        request.options.cache = Some(rig_core::completion::CacheRetention::Short);
                        wire.with_prompt_caching()
                    }
                    false => wire.with_tool_input_streaming(anthropic::ToolInputStreaming::Off),
                };
                rig_core::Model::new(wire, default_llm_http_client()).call(request).await
            }
            Self::Gemini(client) => client.completion(&model_name).call(request).await,
            Self::OpenAi(client) => client.completion(&model_name).call(request).await,
            Self::OpenRouter(config, http) => {
                let wire = CacheMarkedChat {
                    chat: config.chat(&model_name),
                    breakpoints,
                };
                let model = rig_core::Model::new(wire, http.clone());
                match model.call(request.clone()).await {
            Err(err) if is_foreign_thought_signature_rejection(&err) => {
                match without_reasoning(request) {
                    Some(stripped) => {
                        warn!(
                            model = %model_name,
                            "upstream rejected a replayed thought signature; retrying without reasoning history"
                        );
                        model.call(stripped).await
                    }
                    None => Err(err),
                }
            }
            other => other,
                }
            }
        }
        .map_err(eyre::Report::new)
        .wrap_err_with(|| format!("completion failed for model '{model_name}'"))?;
        Ok(CompletionResponse::from_rig(response, model_name))
    }
}

/// OpenRouter's chat wire, with `cache_control` written onto the messages `breakpoints` names.
/// Rig's own OpenRouter cache option is the top-level marker, which Anthropic puts on the last
/// cacheable block; a per-message marker needs the encoded body, so this rewrites it after the
/// chat wire is done and leaves everything else to that wire.
#[derive(Clone)]
struct CacheMarkedChat {
    chat: openai::wire::Chat,
    breakpoints: CacheBreakpoints,
}

impl rig_core::wire::Wire for CacheMarkedChat {
    type Op = rig_core::operation::Completion;
    type Payload = rig_core::wire::Encoded;
    type Frame = rig_core::wire::WireFrame;

    fn describe(&self) -> rig_core::wire::Descriptor<'_> {
        self.chat.describe()
    }

    fn encode(
        &self,
        request: CompletionRequest,
        mode: rig_core::wire::Mode,
    ) -> std::result::Result<rig_core::wire::Encoded, rig_core::error::EncodeError> {
        let mut encoded = self.chat.encode(request, mode)?;
        if self.breakpoints == CacheBreakpoints::None {
            return Ok(encoded);
        }
        let rig_core::wire::Body::Bytes(bytes) = encoded.request.body() else {
            return Ok(encoded);
        };
        let mut body: Value =
            serde_json::from_slice(bytes).map_err(rig_core::error::EncodeError::request)?;
        if let Some(messages) = body.get_mut("messages").and_then(Value::as_array_mut) {
            mark_cache_breakpoints(messages, self.breakpoints);
        }
        *encoded.request.body_mut() = rig_core::wire::Body::Bytes(
            serde_json::to_vec(&body).map_err(rig_core::error::EncodeError::request)?,
        );
        Ok(encoded)
    }

    fn decoder(&self) -> rig_core::wire::Reader<Self::Op, Self::Frame> {
        self.chat.decoder()
    }
}

fn mark_cache_breakpoints(messages: &mut [Value], breakpoints: CacheBreakpoints) {
    let marks_last = match breakpoints {
        CacheBreakpoints::None => return,
        CacheBreakpoints::System => false,
        CacheBreakpoints::SystemAndLast => true,
    };
    if let Some(system) = messages
        .first_mut()
        .filter(|message| matches!(message["role"].as_str(), Some("system" | "developer")))
    {
        mark_message(system);
    }
    if marks_last && let Some(last) = messages.last_mut() {
        mark_message(last);
    }
}

/// Marks the message's last text block, turning plain string content into one block. A message
/// without text (an assistant turn of tool calls only) stays unmarked.
fn mark_message(message: &mut Value) {
    let marker = serde_json::json!({"type": "ephemeral"});
    match message.get_mut("content") {
        Some(Value::String(text)) if !text.is_empty() => {
            let text = std::mem::take(text);
            message["content"] =
                serde_json::json!([{"type": "text", "text": text, "cache_control": marker}]);
        }
        Some(Value::Array(parts)) => {
            if let Some(part) = parts.iter_mut().rev().find(|part| {
                part["type"] == "text" && part["text"].as_str().is_some_and(|t| !t.is_empty())
            }) {
                part["cache_control"] = marker;
            }
        }
        _ => {}
    }
}

/// Create a Gemini client that routes through the local OAuth proxy
#[cfg(feature = "antigravity")]
pub fn create_gemini_client_with_proxy(
    proxy_url: &str,
) -> Result<std::sync::Arc<dyn LLMClientDyn>> {
    // Build a Gemini client with the proxy URL as the base URL
    // The API key doesn't matter for OAuth proxy, but is required by the builder
    let api_key = std::env::var("GEMINI_API_KEY").unwrap_or_else(|_| "oauth-proxy".to_string());
    let client = RigClient::Gemini(
        gemini::GeminiConfig::new(api_key)
            .with_base_url(proxy_url)
            .connect(default_llm_http_client()),
    );
    Ok(client.with_retry().into_arc())
}

/// A structured tool call overrides a non-truncating wire reason: providers pair tool calls with
/// `stop`-like or missing reasons, and `CompletionResponse::tool_calls()` only surfaces calls
/// under `ToolUse`. A reply cut by the output limit or a content filter stays truncated, so its
/// possibly partial calls are never executed.
fn resolve_finish_reason(
    choice: &[AssistantContent],
    wire: Option<rig_core::completion::FinishReason>,
) -> FinishReason {
    use rig_core::completion::FinishReason as RigFinish;
    let has_tool_call = choice
        .iter()
        .any(|content| matches!(content, AssistantContent::ToolCall(_)));
    match (wire, has_tool_call) {
        (Some(RigFinish::Length), _) => FinishReason::MaxTokens,
        (Some(RigFinish::ContentFilter), _) => FinishReason::Other("content_filter".to_string()),
        (_, true) | (Some(RigFinish::ToolCalls), false) => FinishReason::ToolUse,
        (Some(RigFinish::Stop), false) => FinishReason::Stop,
        (Some(RigFinish::Other(reason)), false) => FinishReason::Other(reason),
        (Some(other), false) => FinishReason::Other(format!("{other:?}")),
        (None, false) => FinishReason::None,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use rig_core::ProviderError as CompletionError;
    use rig_core::completion::Usage;
    use rig_core::message::CallId;
    use serde_json::json;
    use std::sync::Mutex as StdMutex;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    fn response_with(choice: Vec<AssistantContent>) -> CompletionResponse {
        CompletionResponse {
            choice,
            origin: None,
            finish_reason: FinishReason::Stop,
            usage: TokenUsage::default(),
            selected_model: None,
        }
    }

    struct RecordingClient {
        fail: bool,
        calls: Arc<StdMutex<Vec<Completion>>>,
    }

    impl LLMClient for RecordingClient {
        async fn completion(&self, completion: Completion) -> Result<CompletionResponse> {
            self.calls.lock().unwrap().push(completion);
            if self.fail {
                eyre::bail!("route failed");
            }
            Ok(response_with(vec![AssistantContent::text("ok")]))
        }
    }

    fn recording_slot(
        model: &str,
        max_tokens: Option<u64>,
        fail: bool,
    ) -> (FallbackSlot, Arc<StdMutex<Vec<Completion>>>) {
        let calls = Arc::new(StdMutex::new(Vec::new()));
        let client = RecordingClient {
            fail,
            calls: Arc::clone(&calls),
        }
        .into_arc();
        (FallbackSlot::new(client, model, max_tokens), calls)
    }

    fn test_completion() -> Completion {
        Completion {
            model: "logical-primary".to_string(),
            prompt: Message::user("continue"),
            preamble: Some("system".to_string()),
            history: vec![Message::user("prior work")],
            tools: Vec::new(),
            tool_choice: None,
            max_tokens: Some(999),
            additional_params: None,
            reasoning: None,
            cache_breakpoints: Default::default(),
        }
    }

    async fn exchange_http(listener: &TcpListener, response_body: Value) -> (String, Value) {
        exchange_status(listener, "200 OK", response_body).await
    }

    async fn exchange_status(
        listener: &TcpListener,
        status: &str,
        response_body: Value,
    ) -> (String, Value) {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        let header_end = loop {
            let mut chunk = [0_u8; 4096];
            let read = socket.read(&mut chunk).await.unwrap();
            assert!(read > 0, "client closed before sending HTTP headers");
            request.extend_from_slice(&chunk[..read]);
            if let Some(index) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                break index + 4;
            }
        };
        let headers = String::from_utf8_lossy(&request[..header_end]);
        let content_length = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse::<usize>().unwrap())
            })
            .expect("request must carry content-length");
        while request.len() < header_end + content_length {
            let mut chunk = [0_u8; 4096];
            let read = socket.read(&mut chunk).await.unwrap();
            assert!(read > 0, "client closed before sending the request body");
            request.extend_from_slice(&chunk[..read]);
        }

        let response_body = response_body.to_string();
        let response = format!(
            "HTTP/1.1 {status}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{response_body}",
            response_body.len()
        );
        socket.write_all(response.as_bytes()).await.unwrap();
        (
            String::from_utf8(request[..header_end].to_vec()).unwrap(),
            serde_json::from_slice::<Value>(&request[header_end..header_end + content_length])
                .unwrap(),
        )
    }

    #[tokio::test]
    async fn an_unanswered_completion_times_out_as_a_retryable_transport_failure() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        // Accept the request and hold the connection open without ever answering.
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0u8; 8192];
            let _ = socket.read(&mut request).await;
            tokio::time::sleep(Duration::from_secs(60)).await;
            drop(socket);
        });

        let http =
            llm_http_client_with(reqwest::Client::builder(), Duration::from_millis(200)).unwrap();
        let client = RigClient::OpenAi(
            openai::OpenAIConfig::new("test-key")
                .with_route(openai::wire::Route::Chat)
                .with_base_url(format!("http://{address}"))
                .connect(http),
        );

        let started = Instant::now();
        let error = LLMClient::completion(&client, test_completion())
            .await
            .unwrap_err();
        assert!(
            started.elapsed() < Duration::from_secs(10),
            "the completion waited {:?} instead of timing out",
            started.elapsed()
        );
        assert_eq!(
            classify_provider_failure(&error),
            ProviderFailureClass::Transport
        );
        server.abort();
    }

    #[tokio::test]
    async fn anthropic_first_party_policy_emits_cache_control_on_the_wire() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            exchange_http(
                &listener,
                json!({
                    "content": [{ "type": "text", "text": "ok" }],
                    "id": "msg_test",
                    "model": "claude-test",
                    "role": "assistant",
                    "type": "message",
                    "stop_reason": "end_turn",
                    "stop_sequence": null,
                    "usage": {
                        "input_tokens": 52, "output_tokens": 8,
                        "cache_read_input_tokens": 3456, "cache_creation_input_tokens": 120
                    }
                }),
            )
            .await
            .1
        });

        let caching_client = RigClient::Anthropic(
            anthropic::AnthropicConfig::new("test-key").with_base_url(format!("http://{address}")),
            true,
        );
        let mut completion = test_completion();
        completion.model = "claude-test".to_string();
        completion.tools = vec![rig_core::completion::ToolDefinition::new(
            ToolName::new("read_file").unwrap(),
            "Read a file",
            json!({
                "type": "object",
                "properties": { "path": { "type": "string" } },
                "required": ["path"]
            }),
        )];

        let reply = LLMClient::completion(&caching_client, completion)
            .await
            .unwrap();
        assert_eq!(reply.usage.input_tokens, 3628);
        assert_eq!(reply.usage.cached_input_tokens, 3456);
        assert_eq!(reply.usage.cache_creation_input_tokens, 120);
        let body = server.await.unwrap();
        assert_eq!(body["cache_control"]["type"], "ephemeral");
        assert_eq!(body["system"][0]["cache_control"]["type"], "ephemeral");
        assert_eq!(
            body["tools"].as_array().unwrap().last().unwrap()["cache_control"]["type"],
            "ephemeral"
        );
    }

    /// What a turn sends after a cycle-break whose compaction failed: tool results, then the
    /// note, then one more user text (the final-turn wrap-up).
    pub(crate) fn texts_after_tool_result() -> Completion {
        use rig_core::completion::message::{ToolResultContent, UserContent};
        let AssistantContent::ToolCall(call) =
            crate::scripted::tool_call("call_sentinel", "read_file", json!({"path": "a.txt"}))
        else {
            unreachable!()
        };
        let result = call.result(vec![ToolResultContent::text("result-sentinel")]);
        Completion {
            prompt: Message::user("wrap-up-sentinel"),
            history: vec![
                Message::user("task-sentinel"),
                Message::Assistant(rig_core::completion::AssistantMessage::new(vec![
                    AssistantContent::ToolCall(call),
                ])),
                Message::User {
                    content: vec![UserContent::ToolResult(result)],
                },
                Message::user("note-sentinel"),
            ],
            // rig renders tool exchanges as plain text when a request declares no tools
            tools: crate::tools::tool_definitions(&crate::tools::all_tools()),
            ..test_completion()
        }
    }

    /// Every text reaches the wire once, in conversation order.
    pub(crate) fn assert_texts_follow_the_tool_result(conversation: &Value) {
        let wire = conversation.to_string();
        let positions = [
            "task-sentinel",
            "result-sentinel",
            "note-sentinel",
            "wrap-up-sentinel",
        ]
        .map(|sentinel| {
            assert_eq!(wire.matches(sentinel).count(), 1, "{sentinel} in {wire}");
            wire.find(sentinel).unwrap()
        });
        assert!(positions.is_sorted(), "{wire}");
    }

    #[tokio::test]
    async fn anthropic_accepts_texts_after_a_tool_result() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let reply = json!({
                "content": [{ "type": "text", "text": "ok" }],
                "id": "msg_test", "model": "claude-test", "role": "assistant", "type": "message",
                "stop_reason": "end_turn", "stop_sequence": null,
                "usage": { "input_tokens": 1, "output_tokens": 1 }
            });
            exchange_http(&listener, reply).await.1
        });
        let client = RigClient::Anthropic(
            anthropic::AnthropicConfig::new("test-key").with_base_url(format!("http://{address}")),
            false,
        );
        LLMClient::completion(&client, texts_after_tool_result())
            .await
            .unwrap();
        let body = server.await.unwrap();
        assert_texts_follow_the_tool_result(&body["messages"]);
        // Anthropic wants the result first in the user message right after the call
        let messages = body["messages"].as_array().unwrap();
        let call = messages
            .iter()
            .position(|message| message["role"] == "assistant")
            .unwrap();
        assert_eq!(messages[call + 1]["role"], "user");
        assert_eq!(messages[call + 1]["content"][0]["type"], "tool_result");
    }

    #[tokio::test]
    async fn openrouter_accepts_texts_after_a_tool_result() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { exchange_http(&listener, chat_reply()).await.1 });
        LLMClient::completion(&openrouter_at(&base_url), texts_after_tool_result())
            .await
            .unwrap();
        let body = server.await.unwrap();
        assert_texts_follow_the_tool_result(&body["messages"]);
        let messages = body["messages"].as_array().unwrap();
        let call = messages
            .iter()
            .position(|message| message["role"] == "assistant")
            .unwrap();
        assert_eq!(messages[call + 1]["role"], "tool");
        assert_eq!(
            messages[call + 1]["tool_call_id"],
            messages[call]["tool_calls"][0]["id"]
        );
    }

    #[test]
    fn gemini_accepts_texts_after_a_tool_result() {
        let body = gemini_wire_body(texts_after_tool_result()).unwrap();
        assert_texts_follow_the_tool_result(&body["contents"]);
        let contents = body["contents"].as_array().unwrap();
        let call = contents
            .iter()
            .position(|content| content["role"] == "model")
            .unwrap();
        assert!(contents[call + 1]["parts"][0]["functionResponse"].is_object());
    }

    fn openrouter_at(base_url: &str) -> RigClient {
        RigClient::OpenRouter(
            openai::OpenAIConfig::with_key(&openai::wire::OPENROUTER, "test-key")
                .with_base_url(base_url),
            default_llm_http_client(),
        )
    }

    fn chat_reply() -> Value {
        json!({
            "id": "chatcmpl_1", "created": 1, "object": "chat.completion", "model": "anthropic/test",
            "choices": [{
                "index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
        })
    }

    fn tool_call_reply() -> Value {
        json!({
            "id": "chatcmpl_tool", "created": 1, "object": "chat.completion", "model": "anthropic/test",
            "choices": [{
                "index": 0, "finish_reason": "tool_calls",
                "message": {"role": "assistant", "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{\"path\":\"fixture.txt\"}"}
                }]}
            }],
        })
    }

    fn marked_text(text: &str) -> Value {
        json!([{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}])
    }

    async fn openrouter_body(breakpoints: CacheBreakpoints) -> Value {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { exchange_http(&listener, chat_reply()).await.1 });
        let completion = test_completion().cache_breakpoints(breakpoints);
        LLMClient::completion(&openrouter_at(&base_url), completion)
            .await
            .unwrap();
        server.await.unwrap()
    }

    #[tokio::test]
    async fn openrouter_marks_the_system_message_only_when_asked() {
        for (breakpoints, system) in [
            (
                CacheBreakpoints::None,
                json!([{"type": "text", "text": "system"}]),
            ),
            (CacheBreakpoints::System, marked_text("system")),
        ] {
            let body = openrouter_body(breakpoints).await;
            assert_eq!(
                body["messages"],
                json!([
                    {"role": "system", "content": system},
                    {"role": "user", "content": [
                        {"type": "text", "text": "prior work"},
                        {"type": "text", "text": "continue"},
                    ]},
                ]),
                "{breakpoints:?}"
            );
            assert_eq!(body.get("cache_control"), None, "{breakpoints:?}");
        }
    }

    /// An agent turn whose prompt is a tool result: the result is the last message, so it and
    /// the system message carry the markers and the turn between them carries none.
    #[tokio::test]
    async fn openrouter_agent_loop_marks_the_system_and_the_last_message() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            exchange_http(&listener, tool_call_reply()).await;
            exchange_http(&listener, chat_reply()).await.1
        });
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("fixture.txt"), "cobalt").unwrap();
        let client = openrouter_at(&base_url).into_arc();
        let answer = crate::AgentBuilder::new("test", "anthropic/test", "system", client)
            .max_turns(3)
            .cache_breakpoints(CacheBreakpoints::SystemAndLast)
            .run("read the fixture", &crate::tools::all_tools(), dir.path())
            .await
            .unwrap();
        assert_eq!(answer.text, "ok");

        let body = server.await.unwrap();
        let messages = body["messages"].as_array().unwrap();
        let marked: Vec<_> = messages
            .iter()
            .map(|message| {
                message["content"].as_array().is_some_and(|parts| {
                    parts.iter().any(|part| part.get("cache_control").is_some())
                })
            })
            .collect();
        assert_eq!(marked, [true, false, false, true], "{body:#}");
        assert_eq!(messages[0]["role"], "system");
        assert_eq!(messages[3]["role"], "tool");
        assert_eq!(messages[3]["content"][0]["type"], "text");
        assert_eq!(
            messages[3]["content"][0]["cache_control"],
            json!({"type": "ephemeral"})
        );
    }

    fn go_at(listener: &TcpListener) -> Box<dyn LLMClientDyn> {
        LLMProvider::OpenCode {
            service: OpenCodeService::Go,
            base_url: Some(format!("http://{}", listener.local_addr().unwrap())),
            api_key_env: Some("NITPICKER_TEST_OPENCODE_LOOPBACK_KEY".to_string()),
        }
        .client_from_env()
        .unwrap()
    }

    fn go_session(headers: &str) -> uuid::Uuid {
        let session = headers
            .lines()
            .find_map(|h| h.strip_prefix("x-opencode-session: "))
            .unwrap();
        uuid::Uuid::parse_str(session).unwrap()
    }

    #[tokio::test]
    async fn standalone_go_retries_keep_a_session_only_for_that_completion() {
        let capture = crate::telemetry::capture::SpanCapture::default();
        let _active = capture.activate();
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = go_at(&listener).with_retry().into_arc();
        let server = tokio::spawn(async move {
            let failed = exchange_status(&listener, "503 Unavailable", json!({})).await;
            let mut empty = chat_reply();
            empty["choices"][0]["message"]["content"] = json!("<think>private-deliberation");
            let empty = exchange_http(&listener, empty).await;
            let retried = exchange_http(&listener, tool_call_reply()).await;
            let next = exchange_http(&listener, tool_call_reply()).await;
            [failed, empty, retried, next].map(|(headers, _)| go_session(&headers))
        });
        for _ in 0..2 {
            let response = client
                .completion(Completion {
                    model: "glm-5.3".into(),
                    tools: vec![tool_definition("read_file")],
                    tool_choice: Some(ToolChoice::Required),
                    ..test_completion()
                })
                .await
                .unwrap();
            assert_eq!(response.finish_reason, FinishReason::ToolUse);
        }
        let [failed, empty, retried, next] = server.await.unwrap();
        assert_eq!([failed, empty], [retried; 2]);
        assert_ne!(retried, next);
        let attempts = capture.named("llm.attempt");
        assert_eq!(attempts.len(), 4);
        assert_eq!(attempts[1].field("error.type"), Some("empty_response"));
        assert_eq!(attempts[1].field("otel.status_code"), Some("ERROR"));
        capture.assert_no_secret("private-deliberation");
    }

    #[tokio::test]
    async fn go_enforces_tool_constraints_without_fallback() {
        let specific = |name| ToolChoice::Specific {
            function_names: vec![ToolName::new(name).unwrap()],
        };
        let mut mixed = tool_call_reply();
        let calls = mixed["choices"][0]["message"]["tool_calls"]
            .as_array_mut()
            .unwrap();
        calls.push(json!({
            "id": "call_2", "type": "function",
            "function": {"name": "undeclared", "arguments": "{}"}
        }));
        for (choice, reply) in [
            (specific("read_file"), chat_reply()),
            (specific("grep"), tool_call_reply()),
            (ToolChoice::Required, chat_reply()),
            (ToolChoice::None, tool_call_reply()),
            (ToolChoice::Auto, mixed),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let client = go_at(&listener).with_retry().into_arc();
            let request = Completion {
                model: "glm-5.3".into(),
                tools: vec![tool_definition("read_file"), tool_definition("grep")],
                tool_choice: Some(choice),
                ..test_completion()
            };
            let (response, _) = tokio::time::timeout(Duration::from_secs(3), async {
                tokio::join!(client.completion(request), exchange_http(&listener, reply))
            })
            .await
            .unwrap();
            let err = response.unwrap_err();
            assert!(matches!(
                err.downcast_ref::<ReplyError>(),
                Some(ReplyError::ToolMismatch(_))
            ));
            assert!(is_non_retryable_client_error(&err));
        }
    }

    #[tokio::test]
    async fn go_fallback_adapts_the_wire_and_enforces_the_original_terminal_choice() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let go = go_at(&listener).with_retry().into_arc();
        let routes = ["glm-5.3", "kimi-k3", "deepseek-v4-pro"]
            .map(|model| FallbackSlot::new(go.clone(), model, None));
        let client = PriorityClient::new(routes.into()).unwrap();
        let server = tokio::spawn(async move {
            let auto = exchange_http(&listener, chat_reply()).await;
            let mut wrong = tool_call_reply();
            wrong["choices"][0]["message"]["tool_calls"][0]["function"]["name"] = json!("grep");
            let required = exchange_http(&listener, wrong).await;
            let named = exchange_http(&listener, tool_call_reply()).await;
            [auto, required, named]
        });
        let request = Completion {
            tools: vec![tool_definition("grep"), tool_definition("read_file")],
            tool_choice: Some(ToolChoice::Specific {
                function_names: vec![ToolName::new("read_file").unwrap()],
            }),
            ..test_completion()
        };
        let result = client.completion(request).await.unwrap();
        assert_eq!(result.selected_model.as_deref(), Some("deepseek-v4-pro"));
        let requests = server.await.unwrap();
        let sessions = requests.each_ref().map(|(headers, _)| go_session(headers));
        assert_eq!(sessions, [sessions[0]; 3]);
        let [auto, required, named] = requests.map(|(_, body)| body);
        assert!(auto.get("tool_choice").is_none());
        assert_eq!(required["tool_choice"], "required");
        assert_eq!(named["tool_choice"]["function"]["name"], "read_file");
        assert_eq!(named["tools"].as_array().unwrap().len(), 2);
        for body in [auto, required] {
            assert_eq!(body["tools"].as_array().unwrap().len(), 1);
            assert_eq!(body["tools"][0]["function"]["name"], "read_file");
        }
    }

    #[tokio::test]
    async fn go_text_only_turn_removes_tools_when_none_is_unsupported() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let go = go_at(&listener).into_arc();
        let routes =
            ["minimax-m4", "kimi-k3"].map(|model| FallbackSlot::new(go.clone(), model, None));
        let client = PriorityClient::new(routes.into()).unwrap();
        let server = tokio::spawn(async move {
            let first = exchange_http(&listener, tool_call_reply()).await;
            let second = exchange_http(&listener, chat_reply()).await;
            [first, second]
        });
        let result = client
            .completion(Completion {
                tools: vec![tool_definition("read_file")],
                tool_choice: Some(ToolChoice::None),
                ..test_completion()
            })
            .await
            .unwrap();
        assert_eq!(result.selected_model.as_deref(), Some("kimi-k3"));
        let [(_, auto), (_, none)] = server.await.unwrap();
        assert!(auto.get("tools").is_none());
        assert!(auto.get("tool_choice").is_none());
        assert_eq!(none["tool_choice"], "none");
        assert_eq!(none["tools"].as_array().unwrap().len(), 1);
    }

    #[tokio::test]
    async fn opencode_go_encodes_reasoning_on_each_api() {
        let responses = json!({
            "id": "resp_1", "object": "response", "model": "gpt-6-luna", "created_at": 1,
            "status": "completed", "output": [{
                "id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                "content": [{"type": "output_text", "text": "ok", "annotations": []}]
            }]
        });
        let messages = json!({
            "id": "msg_1", "type": "message", "role": "assistant", "model": "qwen3.8-flash",
            "content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 1, "output_tokens": 1}
        });
        for (model, effort, field, endpoint, reply) in [
            (
                "glm-5.3",
                ReasoningEffort::High,
                "/reasoning_effort",
                "/openai/v1/chat/completions",
                chat_reply(),
            ),
            (
                "gpt-6-luna",
                ReasoningEffort::High,
                "/reasoning/effort",
                "/openai/v1/responses",
                responses.clone(),
            ),
            (
                "subq-savant-1.4",
                ReasoningEffort::Low,
                "/reasoning/effort",
                "/openai/v1/responses",
                responses.clone(),
            ),
            (
                "subq-savant-1.5",
                ReasoningEffort::Max,
                "/reasoning/effort",
                "/openai/v1/responses",
                responses,
            ),
            (
                "kimi-k3.2-flash",
                ReasoningEffort::High,
                "/reasoning_effort",
                "/openai/v1/chat/completions",
                chat_reply(),
            ),
            (
                "qwen3.8-flash",
                ReasoningEffort::Low,
                "/output_config/effort",
                "/v1/messages",
                messages,
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let client = ReasoningClient::wrap(go_at(&listener).into_arc(), Some(effort));
            let server = tokio::spawn(async move { exchange_http(&listener, reply).await });
            let request = Completion {
                model: model.into(),
                ..test_completion()
            };
            assert_eq!(client.completion(request).await.unwrap().text(), "ok");
            let (headers, body) = server.await.unwrap();
            assert_eq!(headers.split_whitespace().nth(1), Some(endpoint), "{model}");
            assert_eq!(body.pointer(field), Some(&json!(effort)), "{model}");
            go_session(&headers);
        }
    }

    #[tokio::test]
    async fn go_generate_content_keeps_gateway_auth_and_session_across_retries() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = go_at(&listener).with_retry().into_arc();
        let server = tokio::spawn(async move {
            let failed = exchange_status(&listener, "503 Unavailable", json!({})).await;
            let reply = json!({
                "candidates": [{"content": {"role":"model","parts":[{"text":"ok"}]},
                    "finishReason":"STOP"}]
            });
            [failed, exchange_http(&listener, reply).await]
        });
        let answer = client
            .completion(Completion {
                model: "gemini-4-argon".into(),
                reasoning: Some(ReasoningEffort::Medium),
                ..test_completion()
            })
            .await
            .unwrap();
        assert_eq!(answer.text(), "ok");
        let sessions = server.await.unwrap().map(|(headers, body)| {
            let mut lines = headers.lines();
            assert_eq!(
                lines.next(),
                Some("POST /google/v1beta/models/gemini-4-argon:generateContent HTTP/1.1")
            );
            let fields: std::collections::HashMap<_, _> =
                lines.filter_map(|h| h.split_once(": ")).collect();
            assert_eq!(fields["authorization"], "Bearer local");
            assert!(!fields.contains_key("x-goog-api-key"));
            assert_eq!(
                body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
                "medium"
            );
            go_session(&headers)
        });
        assert_eq!(sessions[0], sessions[1]);
    }

    #[tokio::test]
    async fn opencode_go_routes_chat_and_keeps_its_session_across_turns() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let client = go_at(&listener);
        let server = tokio::spawn(async move {
            let first = exchange_http(&listener, tool_call_reply()).await;
            let second = exchange_http(&listener, chat_reply()).await;
            [first, second]
        });
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("fixture.txt"), "cobalt").unwrap();
        let answer = crate::AgentBuilder::new("test", "glm-5.3", "system", client.into_arc())
            .max_turns(3)
            .run("read the fixture", &crate::tools::all_tools(), dir.path())
            .await
            .unwrap();
        assert_eq!(answer.text, "ok");
        let requests = server.await.unwrap();
        let sessions = requests.each_ref().map(|(headers, body)| {
            let mut lines = headers.lines();
            assert_eq!(
                lines.next(),
                Some("POST /openai/v1/chat/completions HTTP/1.1")
            );
            let headers: std::collections::HashMap<_, _> =
                lines.filter_map(|line| line.split_once(": ")).collect();
            assert_eq!(
                headers.get("user-agent"),
                Some(&concat!("nitpicker-agent/", env!("CARGO_PKG_VERSION")))
            );
            assert_eq!(body["model"], "glm-5.3");
            uuid::Uuid::parse_str(headers["x-opencode-session"]).unwrap()
        });
        assert_eq!(sessions[0], sessions[1]);
        let tool_reply = requests[1].1["messages"]
            .as_array()
            .unwrap()
            .iter()
            .find(|message| message["role"] == "tool")
            .unwrap();
        assert_eq!(tool_reply["tool_call_id"], "call_1");
    }

    #[tokio::test]
    async fn reasoning_follows_the_route_that_serves_the_request() {
        let (first, first_calls) = recording_slot("first", None, true);
        let (second, second_calls) = recording_slot("second", None, false);
        let first = FallbackSlot::new(
            ReasoningClient::wrap(first.client(), Some(ReasoningEffort::Xhigh)),
            "first",
            None,
        );
        let second = FallbackSlot::new(
            ReasoningClient::wrap(second.client(), Some(ReasoningEffort::Off)),
            "second",
            None,
        );
        let client = PriorityClient::new(vec![first, second]).unwrap();

        client.completion(test_completion()).await.unwrap();

        assert_eq!(
            first_calls.lock().unwrap()[0].reasoning,
            Some(ReasoningEffort::Xhigh)
        );
        assert_eq!(
            second_calls.lock().unwrap()[0].reasoning,
            Some(ReasoningEffort::Off)
        );
    }

    #[test]
    fn unsupported_option_is_not_retried() {
        let err = eyre::Report::new(ProviderError::UnsupportedOption(
            rig_core::completion::UnsupportedOption::new("reasoning", "openai", "gpt-4o", "no"),
        ));
        assert!(is_non_retryable_client_error(&err));
    }

    #[tokio::test]
    async fn priority_client_uses_next_route_without_losing_the_completion() {
        let (first, first_calls) = recording_slot("first", Some(10), true);
        let (second, second_calls) = recording_slot("second", Some(20), false);
        let client = PriorityClient::new(vec![first, second]).unwrap();

        let response = client.completion(test_completion()).await.unwrap();

        assert_eq!(response.selected_model.as_deref(), Some("second"));
        {
            let first_guard = first_calls.lock().unwrap();
            let second_guard = second_calls.lock().unwrap();
            assert_eq!(first_guard.len(), 1);
            assert_eq!(second_guard.len(), 1);
            assert_eq!(first_guard[0].model, "first");
            assert_eq!(first_guard[0].max_tokens, Some(10));
            assert_eq!(second_guard[0].model, "second");
            assert_eq!(second_guard[0].max_tokens, Some(20));
            assert_eq!(second_guard[0].history.len(), 1);
            assert_eq!(second_guard[0].preamble.as_deref(), Some("system"));
        }

        // A successful failover becomes this logical agent's active route, so the next turn does
        // not probe the failed primary again.
        client.completion(test_completion()).await.unwrap();
        assert_eq!(first_calls.lock().unwrap().len(), 1);
        assert_eq!(second_calls.lock().unwrap().len(), 2);
    }

    #[test]
    fn fallback_slot_clones_share_one_failover_warning_claim() {
        let (slot, _) = recording_slot("shared-route", None, false);
        let clone = slot.clone();

        assert!(slot.claim_failover_warning());
        assert!(!clone.claim_failover_warning());

        // Dedupe follows a concrete route, not its model string: distinct credentials using the
        // same model must each retain their own warning claim.
        let (same_model_distinct_route, _) = recording_slot("shared-route", None, false);
        assert!(same_model_distinct_route.claim_failover_warning());
    }

    fn scripted_slot(
        model: &str,
        script: Vec<Result<CompletionResponse>>,
    ) -> (FallbackSlot, Arc<StdMutex<Vec<Completion>>>) {
        let (client, calls) = crate::scripted::script_client(script);
        (FallbackSlot::new(client, model, None), calls)
    }

    #[tokio::test]
    async fn agent_fork_inherits_but_cannot_overwrite_parent_stickiness() {
        let ok = || Ok(response_with(vec![AssistantContent::text("ok")]));
        let fail = || Err(eyre::eyre!("request-specific route failure"));
        let (first, first_calls) = scripted_slot("first", vec![fail(), ok()]);
        let (second, second_calls) = scripted_slot("second", vec![ok(), fail(), ok()]);
        let parent = PriorityClient::new(vec![first, second]).unwrap();

        // The parent fails over to `second`; the fork inherits that route, then independently
        // wraps back to `first` when its own request fails there.
        parent.completion(test_completion()).await.unwrap();
        let fork = parent.fork_for_agent().expect("priority clients can fork");
        fork.completion(test_completion()).await.unwrap();
        parent.completion(test_completion()).await.unwrap();

        // The parent's final turn still starts on `second`. A shared active index would have made
        // it start on `first`, while a fork reset to zero would have skipped `second` initially.
        assert_eq!(first_calls.lock().unwrap().len(), 2);
        assert_eq!(second_calls.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn priority_client_retries_truncated_response_on_the_next_route() {
        let mut partial = response_with(vec![AssistantContent::text("partial")]);
        partial.finish_reason = FinishReason::MaxTokens;
        let (truncated, truncated_calls) = scripted_slot("truncated", vec![Ok(partial)]);
        let (healthy, healthy_calls) = recording_slot("healthy", Some(20), false);
        let client = PriorityClient::new(vec![truncated, healthy]).unwrap();

        let response = client.completion(test_completion()).await.unwrap();

        assert_eq!(response.selected_model.as_deref(), Some("healthy"));
        assert_eq!(truncated_calls.lock().unwrap().len(), 1);
        assert_eq!(healthy_calls.lock().unwrap().len(), 1);
    }

    fn tool_slot(name: &str) -> (FallbackSlot, Arc<StdMutex<Vec<Completion>>>) {
        let reply = crate::scripted::turn(vec![tool_call_content(name)], 1);
        scripted_slot(name, vec![reply])
    }

    fn tool_definition(name: &str) -> rig_core::completion::ToolDefinition {
        rig_core::completion::ToolDefinition::new(
            ToolName::new(name).unwrap(),
            name,
            json!({"type": "object"}),
        )
    }

    #[tokio::test]
    async fn priority_client_accepts_tool_use_only_when_declared() {
        for declared in [false, true] {
            let (tool, tool_calls) = tool_slot("read_file");
            let (text, text_calls) = recording_slot("text", None, false);
            let client = PriorityClient::new(vec![tool, text]).unwrap();
            let mut request = test_completion();
            if declared {
                request.tools.push(tool_definition("read_file"));
            }
            let response = client.completion(request).await.unwrap();
            let (model, reason, fallbacks) = if declared {
                ("read_file", FinishReason::ToolUse, 0)
            } else {
                ("text", FinishReason::Stop, 1)
            };
            assert_eq!(response.selected_model.as_deref(), Some(model));
            assert_eq!(response.finish_reason, reason);
            assert_eq!(tool_calls.lock().unwrap().len(), 1);
            assert_eq!(text_calls.lock().unwrap().len(), fallbacks);
        }
    }

    #[tokio::test]
    async fn required_tool_falls_back_on_text_and_wrong_calls() {
        for choice in [
            ToolChoice::Required,
            ToolChoice::Specific {
                function_names: vec![ToolName::new("submit").unwrap()],
            },
        ] {
            let mut request = test_completion();
            request.tools.push(tool_definition("submit"));
            // read_file is either undeclared or declared but excluded by Specific.
            if matches!(choice, ToolChoice::Specific { .. }) {
                request.tools.push(tool_definition("read_file"));
            }
            request.tool_choice = Some(choice);
            let (text, text_calls) = recording_slot("text", None, false);
            let (wrong, wrong_calls) = tool_slot("read_file");
            let (submit, submit_calls) = tool_slot("submit");
            let client = PriorityClient::new(vec![text, wrong, submit]).unwrap();

            let response = client.completion(request).await.unwrap();
            assert_eq!(response.selected_model.as_deref(), Some("submit"));
            assert_eq!(text_calls.lock().unwrap().len(), 1);
            assert_eq!(wrong_calls.lock().unwrap().len(), 1);
            assert_eq!(submit_calls.lock().unwrap().len(), 1);
        }
    }

    #[tokio::test]
    async fn priority_client_reports_when_every_route_is_unavailable() {
        let (slot, calls) = recording_slot("unavailable", None, false);
        slot.mark_unavailable(ProviderFailureClass::RateLimit);
        let client = PriorityClient::new(vec![slot]).unwrap();

        let err = client.completion(test_completion()).await.unwrap_err();

        assert_eq!(
            format!("{err:#}"),
            "all configured model routes are unavailable for this run"
        );
        assert!(calls.lock().unwrap().is_empty());
    }

    #[tokio::test]
    async fn alloy_without_fallback_attempts_only_the_selected_route() {
        let (first, first_calls) = recording_slot("first", None, true);
        let (second, second_calls) = recording_slot("second", None, true);
        let client =
            AlloyClient::new(vec![AlloySlot::from(&first), AlloySlot::from(&second)]).unwrap();

        assert!(client.completion(test_completion()).await.is_err());
        assert_eq!(
            first_calls.lock().unwrap().len() + second_calls.lock().unwrap().len(),
            1
        );
    }

    #[tokio::test]
    async fn alloy_fallback_succeeds_from_every_random_start() {
        let (failed_a, _) = recording_slot("failed-a", None, true);
        let (healthy, _) = recording_slot("healthy", None, false);
        let (failed_b, _) = recording_slot("failed-b", None, true);
        let client =
            AlloyClient::new_with_fallback_routes(vec![failed_a, healthy, failed_b]).unwrap();

        // Whichever slot randomness selects first, walking the ring once must reach `healthy`.
        for _ in 0..32 {
            let response = client.completion(test_completion()).await.unwrap();
            assert_eq!(response.selected_model.as_deref(), Some("healthy"));
        }
    }

    #[test]
    fn alloy_random_start_excludes_unavailable_routes() {
        let (unavailable, _) = recording_slot("unavailable", None, false);
        unavailable.mark_unavailable(ProviderFailureClass::RateLimit);
        let (first, _) = recording_slot("first", None, false);
        let (second, _) = recording_slot("second", None, false);
        let client =
            AlloyClient::new_with_fallback_routes(vec![unavailable, first, second]).unwrap();

        assert_eq!(client.available_indices(), vec![1, 2]);
        for _ in 0..32 {
            assert!(matches!(client.pick_idx(), Some(1 | 2)));
        }
    }

    #[tokio::test]
    async fn quota_failure_is_shared_across_agent_forks_for_the_run() {
        let exhausted = provider_error(Some(429), r#"{"error":{"code":"usage_limit_reached"}}"#);
        let (quota, quota_calls) = scripted_slot("quota", vec![Err(exhausted)]);
        let (healthy, _) = recording_slot("healthy", None, false);
        let first = PriorityClient::new(vec![quota, healthy]).unwrap();
        let second = first.fork_for_agent().expect("priority clients can fork");

        first.completion(test_completion()).await.unwrap();
        second.completion(test_completion()).await.unwrap();

        assert_eq!(quota_calls.lock().unwrap().len(), 1);
    }

    #[tokio::test(start_paused = true)]
    async fn shared_quota_exhaustion_interrupts_retry_backoff() {
        let quota = SharedQuota::default();
        let calls = Arc::new(StdMutex::new(Vec::new()));
        let retrying = RecordingClient {
            fail: true,
            calls: calls.clone(),
        }
        .with_retry()
        .into_arc();
        let first =
            FallbackSlot::new(retrying, "first", None).with_shared_quota(Some(quota.clone()));
        let (healthy, _) = recording_slot("healthy", None, false);
        let client = PriorityClient::new(vec![first, healthy.clone()]).unwrap();
        let mut pending = client.completion(test_completion());
        assert!(futures::poll!(&mut pending).is_pending());
        assert_eq!(calls.lock().unwrap().len(), 1);

        let limit = provider_error(Some(429), r#"{"error":{"type":"GoUsageLimitError"}}"#);
        let (second, _) = scripted_slot("second", vec![Err(limit)]);
        let sibling =
            PriorityClient::new(vec![second.with_shared_quota(Some(quota)), healthy]).unwrap();
        sibling.completion(test_completion()).await.unwrap();

        let now = tokio::time::Instant::now();
        let result = pending.await.unwrap();
        assert_eq!(result.selected_model.as_deref(), Some("healthy"));
        assert_eq!(calls.lock().unwrap().len(), 1);
        assert_eq!(tokio::time::Instant::now(), now);
    }

    #[tokio::test]
    async fn only_exhausted_allowances_disable_other_models_sharing_the_quota() {
        for (status, detail, expected, available) in [
            (429, json!({"type":"GoUsageLimitError"}), "other", vec![2]),
            (429, json!({"type":"RateLimitError"}), "second", vec![1, 2]),
            (
                429,
                json!({"type":"rate_limit_error","code":"1308","message":"limit"}),
                "second",
                vec![1, 2],
            ),
            (
                503,
                json!({"type":"GoUsageLimitError"}),
                "second",
                vec![0, 1, 2],
            ),
        ] {
            let error = provider_error(Some(status), &json!({"error":detail}).to_string());
            let quota = SharedQuota::default();
            let (first, _) = scripted_slot("first", vec![Err(error)]);
            let (second, _) = recording_slot("second", None, false);
            let (other, _) = recording_slot("other", None, false);
            let routes = vec![
                first.with_shared_quota(Some(quota.clone())),
                second.with_shared_quota(Some(quota)),
                other.with_shared_quota(Some(SharedQuota::default())),
            ];
            let ordered = PriorityClient::new(routes.clone()).unwrap();
            let alloy = AlloyClient::new_with_fallback_routes(routes).unwrap();
            let result = ordered.completion(test_completion()).await.unwrap();
            assert_eq!(result.selected_model.as_deref(), Some(expected));
            assert_eq!(alloy.available_indices(), available);
        }
    }

    fn reasoning_item(text: &str) -> AssistantContent {
        AssistantContent::Reasoning(rig_core::completion::message::Reasoning::new(text))
    }

    #[test]
    fn unterminated_think_recovers_only_an_answer_after_the_reported_reasoning() {
        let cases: [(&[&str], &str, &str); 10] = [
            // The unclosed block hides the verdict; the structured copy is subtracted exactly.
            (
                &["Brief. Use `eyre`."],
                "<think>\nBrief. Use `eyre`.\n\n### Verdict\n**Agreed.**",
                "### Verdict\n**Agreed.**",
            ),
            // Leading text makes the reply read as successful, so the loss would be silent.
            (
                &["Weighing."],
                "My review.\n<think>\nWeighing.\n\nShip it.",
                "My review.\n\nShip it.",
            ),
            // OpenRouter splits reasoning mid-sentence, so fragments join without separators.
            (
                &["weighing", " carefully."],
                "<think>\nweighing carefully.\n\nShip it.",
                "Ship it.",
            ),
            // Without structured reasoning the body may be chain-of-thought: stay empty and retry.
            (&[], "<think>\nweighing it up\n\nShip it.", ""),
            // Unrelated reasoning must not split the body.
            (&["brief"], "<think>private chain", ""),
            // A prefix that cuts mid-word is a coincidence, not reasoning ("dict: ship it.").
            (&["Ver"], "<think>Verdict: ship it.", ""),
            // An earlier closed block must not be mistaken for the one that stayed open.
            (
                &["secret"],
                "<think>old</think>\n<think>secret\n\nFINAL",
                "FINAL",
            ),
            // Nor may a stray closing tag.
            (&["secret"], "</think><think>secret\n\nFINAL", "FINAL"),
            // Reasoning-only replies stay empty, unclosed or closed, so the empty retry fires.
            (&["still thinking"], "<think>\nstill thinking", ""),
            (&[], "<think>done deliberating</think>", ""),
        ];
        for (reasoning, body, expected) in cases {
            let mut choice: Vec<_> = reasoning.iter().map(|text| reasoning_item(text)).collect();
            choice.push(AssistantContent::text(body));
            assert_eq!(response_with(choice).text(), expected, "{body:?}");
        }
    }

    #[test]
    fn inline_think_recovery_uses_only_verbatim_native_reasoning() {
        let openrouter_reasoning = reasoning_item("").with_native(json!({
            "reasoning_details": [
                {"type": "reasoning.text", "text": "first"},
                {"type": "reasoning.text", "text": " second."},
                {"type": "reasoning.summary", "summary": "do not subtract"}
            ]
        }));
        let response = response_with(vec![
            openrouter_reasoning,
            AssistantContent::text("<think>first second. Verdict: ship it."),
        ]);
        assert_eq!(response.text(), "Verdict: ship it.");

        let summary = reasoning_item("first second.").with_native(json!({"type": "reasoning"}));
        let response = response_with(vec![
            summary,
            AssistantContent::text("<think>first second. Private continuation."),
        ]);
        assert!(response.text().is_empty());
    }

    #[test]
    fn scanner_strips_reasoning_blocks_and_preserves_surrounding_text() {
        for (raw, expected) in [
            ("<think></think>\n## Findings", "## Findings"),
            (
                "intro\n<think>\nstep 1\nstep 2\n</think>ok</think>",
                "intro\nok",
            ),
            (
                "Intro.\n  <think>hidden</think>\nAnswer.",
                "Intro.\n  \nAnswer.",
            ),
            ("<think>a</think><think>b</think>Answer.", "Answer."),
            (
                "<think>outer <think>inner</think> tail</think>answer",
                "answer",
            ),
            ("<think >hidden</think >visible", "visible"),
            ("answer first\n<think>unfinished\nstep 2", "answer first"),
            ("<think>round one</think>\n<think>round two", ""),
        ] {
            assert_eq!(scan_think_blocks(raw).0, expected, "input: {raw:?}");
        }
    }

    #[test]
    fn scanner_preserves_prose_and_similar_tags() {
        for raw in [
            "plain review text",
            "The parser leaves an unclosed `<think>` open.\nThe rest of the answer.",
            "<thinking>kept</thinking>",
        ] {
            assert_eq!(scan_think_blocks(raw).0, raw);
        }
    }

    #[test]
    fn provider_usage_is_metered_without_double_counting() {
        for (input, output, cached, written, provider_total) in [
            // Gemini's parts don't sum to its total, so the total can't say where cache reads belong.
            (40, 30, Some(8), None, Some(100)),
            // An OpenRouter total above prompt + completion must not inflate the prompt.
            (500, 10, Some(5), None, Some(515)),
            // A gateway that omits the total still meters the prompt it reported.
            (1200, 40, None, None, None),
            // Cache writes are already included in the prompt.
            (4190, 10, None, Some(4100), None),
            // More cache than prompt is passed through: fitting it would invent unbilled spend.
            (10, 5, Some(5000), Some(700), Some(15)),
        ] {
            let mut usage = Usage::new();
            usage.input_tokens = Some(input);
            usage.output_tokens = Some(output);
            usage.cached_input_tokens = cached;
            usage.cache_creation_input_tokens = written;
            usage.total_tokens = provider_total;
            usage.reasoning_tokens = Some(10);
            usage.tool_use_prompt_tokens = Some(12);
            let metered = TokenUsage::from_provider(&usage);
            assert_eq!(
                (
                    metered.input_tokens,
                    metered.total_tokens,
                    metered.cached_input_tokens,
                    metered.cache_creation_input_tokens,
                ),
                (
                    input,
                    input + output,
                    cached.unwrap_or(0),
                    written.unwrap_or(0)
                ),
                "{usage:?}"
            );
            let mut window = ConversationUsageWindow::new(Some(input + output));
            window.record(metered);
            assert!(window.should_compact(), "{usage:?}");
        }
    }

    /// The cache fields are `#[serde(default)]` so trajectories written before they existed
    /// still decode.
    #[test]
    fn usage_without_cache_fields_still_deserializes() {
        let usage: TokenUsage = serde_json::from_value(
            json!({"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}),
        )
        .expect("legacy usage payload must decode");
        assert_eq!(usage.input_tokens, 10);
        assert_eq!(usage.cached_input_tokens, 0);
    }

    fn provider_error(status: Option<u16>, body: &str) -> eyre::Report {
        let error = match status {
            Some(status) => CompletionError::from_http_response(
                reqwest::StatusCode::from_u16(status).unwrap(),
                body,
            ),
            None => CompletionError::from_provider_body(body),
        };
        eyre::Report::new(error).wrap_err("completion failed for model 'test'")
    }

    #[test]
    fn foreign_thought_signature_is_recognized_only_as_a_gateway_400() {
        let body = r#"{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"Upstream error: {\"error\":{\"code\":400,\"message\":\"Corrupted thought signature.\"}}","provider_name":"Google AI Studio"}}}"#;
        let status = |code: u16| {
            CompletionError::from_http_response(reqwest::StatusCode::from_u16(code).unwrap(), body)
        };
        assert!(is_foreign_thought_signature_rejection(&status(400)));
        assert!(!is_foreign_thought_signature_rejection(&status(502)));
        let other = CompletionError::from_http_response(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"Provider returned error","code":400,"metadata":{"raw":"invalid tool schema"}}}"#,
        );
        assert!(!is_foreign_thought_signature_rejection(&other));
    }

    #[test]
    fn without_reasoning_declines_a_reasoning_only_request() {
        let request: rig_core::completion::CompletionRequest = Completion {
            prompt: Message::Assistant(AssistantMessage::new(vec![reasoning_item("think")])),
            preamble: None,
            history: Vec::new(),
            ..test_completion()
        }
        .into();
        assert!(without_reasoning(request).is_none());
    }

    #[test]
    fn without_reasoning_drops_reasoning_and_reasoning_only_turns() {
        let request: rig_core::completion::CompletionRequest = Completion {
            prompt: Message::user("follow-up"),
            preamble: None,
            history: vec![
                Message::user("task"),
                Message::Assistant(AssistantMessage::new(vec![
                    reasoning_item("think"),
                    AssistantContent::text("answer"),
                ])),
                Message::Assistant(AssistantMessage::new(vec![reasoning_item("think")])),
            ],
            ..test_completion()
        }
        .into();
        let kept: Vec<Message> = without_reasoning(request)
            .unwrap()
            .chat_history
            .into_iter()
            .map(Arc::unwrap_or_clone)
            .collect();
        assert_eq!(
            kept,
            vec![
                Message::user("task"),
                Message::assistant("answer"),
                Message::user("follow-up"),
            ]
        );
    }

    fn gemini_wire_body(completion: Completion) -> Result<Value> {
        use rig_core::wire::{Body, Mode, Wire};
        let wire = gemini::completion::GenerateContent::new(
            gemini::GeminiConfig::new("unused"),
            &completion.model,
        );
        let encoded = wire.encode(completion.into(), Mode::Unary)?;
        let Body::Bytes(bytes) = encoded.request.into_body() else {
            panic!("expected JSON")
        };
        Ok(serde_json::from_slice(&bytes)?)
    }

    #[test]
    fn gemini_params_preserve_caller_config() {
        // A caller's safety settings and nested generation_config must survive the computed overlay.
        let params = gemini_wire_body(Completion {
            model: "gemini-3-pro".to_string(),
            max_tokens: Some(50),
            additional_params: Some(json!({
                "generationConfig": {"temperature": 0.2},
                "safetySettings": [{"category": "HARM", "threshold": "NONE"}]
            })),
            ..test_completion()
        })
        .unwrap();
        assert_eq!(
            params["generationConfig"],
            json!({"temperature": 0.2, "maxOutputTokens": 50})
        );
        assert_eq!(
            params["safetySettings"],
            json!([{"category": "HARM", "threshold": "NONE"}])
        );

        // agent turns send no extra params, so the cap must create the object itself
        let bare = Completion {
            max_tokens: Some(50),
            ..test_completion()
        };
        assert_eq!(
            gemini_wire_body(bare).unwrap()["generationConfig"],
            json!({"maxOutputTokens": 50})
        );
    }

    #[test]
    fn classifiers_use_captured_http_status() {
        let unauthorized = provider_error(Some(401), r#"{"message":"Unauthorized"}"#);
        assert!(!unauthorized.to_string().contains("401"));
        assert_eq!(provider_http_status(&unauthorized), Some(401));
        assert!(is_non_retryable_client_error(&unauthorized));

        let throttled = provider_error(Some(429), r#"{"message":"slow down"}"#);
        assert!(is_rate_limit_error(&throttled));
        assert_eq!(
            retry_policy(&throttled).max_attempts,
            RATE_LIMIT_MAX_COMPLETION_ATTEMPTS
        );

        let server = provider_error(Some(503), r#"{"message":"unavailable"}"#);
        assert_eq!(
            classify_provider_failure(&server),
            ProviderFailureClass::Server
        );
        assert_eq!(retry_policy(&server).max_attempts, MAX_COMPLETION_ATTEMPTS);

        let reset = eyre::Report::new(ProviderError::Http(
            rig_core::http_client::Error::transient(std::io::Error::other("conn reset")).into(),
        ))
        .wrap_err("Grok completion failed");
        assert_eq!(
            classify_provider_failure(&reset),
            ProviderFailureClass::Transport
        );
        assert_eq!(
            retry_policy(&reset).max_attempts,
            TRANSPORT_MAX_COMPLETION_ATTEMPTS
        );
        assert!(!is_sticky_fallback_error(&reset));

        let permanent = eyre::Report::new(ProviderError::Http(
            rig_core::http_client::Error::permanent(std::io::Error::other("bad request")).into(),
        ));
        assert_eq!(
            classify_provider_failure(&permanent),
            ProviderFailureClass::NonRetryableClient
        );

        let truncated = eyre::Report::new(ProviderError::Truncated);
        assert_eq!(
            classify_provider_failure(&truncated),
            ProviderFailureClass::Transport
        );
    }

    #[test]
    fn vendor_billing_and_quota_errors_skip_same_route_retries() {
        for (status, body) in [
            (429, r#"{"error":{"code":"insufficient_quota"}}"#),
            (429, r#"{"error":{"code":"usage_limit_reached"}}"#),
            (429, r#"{"error":{"code":"billing_hard_limit_reached"}}"#),
            (
                402,
                r#"{"error":{"code":402,"message":"Insufficient credits"}}"#,
            ),
            (
                429,
                r#"{"type":"error","error":{"type":"exceeded_current_quota_error","message":"limit"}}"#,
            ),
            (
                429,
                r#"{"code":"subscription:free-usage-exhausted","error":"You've used all the included free usage"}"#,
            ),
            (
                400,
                r#"{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API."}}"#,
            ),
            (
                429,
                r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"You exceeded your current quota, please check your plan and billing details."}}"#,
            ),
            (
                429,
                r#"{"type":"error","error":{"type":"rate_limit_error","code":"1113","message":"余额不足或无可用资源包"}}"#,
            ),
            (
                429,
                r#"{"type":"error","error":{"type":"rate_limit_error","code":"1308","message":"limit"}}"#,
            ),
            (
                429,
                r#"{"type":"error","error":{"type":"rate_limit_error","code":2056,"message":"quota"}}"#,
            ),
            (
                429,
                r#"{"base_resp":{"status_code":1008,"status_msg":"insufficient balance"}}"#,
            ),
        ] {
            let err = provider_error(Some(status), body);
            assert!(is_long_window_quota_error(&err), "{body}");
            assert!(!retry_policy(&err).retry, "{body}");
            assert!(is_sticky_fallback_error(&err), "{body}");
        }
    }

    #[test]
    fn transient_rate_limits_remain_retryable() {
        for body in [
            r#"{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Resource has been exhausted (e.g. check quota)."}}"#,
            r#"{"type":"error","error":{"type":"rate_limit_error","code":"1302","message":"Rate limit reached"}}"#,
            r#"{"type":"error","error":{"type":"rate_limit_error","code":1002,"message":"rate limit"}}"#,
        ] {
            let err = provider_error(Some(429), body);
            assert!(is_rate_limit_error(&err), "{body}");
            assert!(retry_policy(&err).retry, "{body}");
        }
    }

    #[test]
    fn structured_kimi_quota_messages_are_the_narrow_compatibility_fallback() {
        for (status, message) in [
            (429, "out of tokens per 5h window; reset in 2h"),
            (429, "You've hit your usage limit"),
            (
                403,
                "You've reached your usage limit for this billing cycle. Your quota will be refreshed in the next cycle.",
            ),
        ] {
            let body = json!({"error": {"type": "access_terminated_error", "message": message}});
            let err = provider_error(Some(status), &body.to_string());
            assert!(is_long_window_quota_error(&err), "{message}");
            assert!(!retry_policy(&err).retry, "{message}");
        }

        // Diagnostic text outside a structured provider body is deliberately ignored.
        let untyped = eyre::eyre!("insufficient_quota: out of tokens per 5h window");
        assert_eq!(
            classify_provider_failure(&untyped),
            ProviderFailureClass::Unknown
        );
        assert_eq!(retry_policy(&untyped).max_attempts, MAX_COMPLETION_ATTEMPTS);
    }

    #[test]
    fn real_5xx_status_precedes_nested_quota_and_rate_codes() {
        for status in [500, 503, 528, 530, 599] {
            for body in [
                r#"{"upstream":{"error":{"code":"insufficient_quota","message":"out of tokens per 5h window"}}}"#,
                r#"{"upstream":{"error":{"type":"overloaded_error"}}}"#,
            ] {
                let err = provider_error(Some(status), body);
                assert_eq!(
                    classify_provider_failure(&err),
                    ProviderFailureClass::Server
                );
                let policy = retry_policy(&err);
                assert!(policy.retry);
                assert_eq!(policy.max_attempts, MAX_COMPLETION_ATTEMPTS);
                assert!(!is_sticky_fallback_error(&err));
            }
        }
    }

    #[test]
    fn anthropic_529_overload_uses_the_long_overload_policy() {
        let err = provider_error(
            Some(529),
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
        );

        assert_eq!(
            classify_provider_failure(&err),
            ProviderFailureClass::RateLimit
        );
        let policy = retry_policy(&err);
        assert!(policy.retry);
        assert_eq!(policy.max_attempts, RATE_LIMIT_MAX_COMPLETION_ATTEMPTS);
        assert_eq!(policy.base_backoff_ms, RATE_LIMIT_BASE_BACKOFF_MS);
        assert!(is_sticky_fallback_error(&err));
    }

    #[test]
    fn exact_provider_codes_classify_without_http_status() {
        for code in [
            "authentication_error",
            "invalid_api_key",
            "permission_error",
        ] {
            let body = format!(r#"{{"error":{{"type":"{code}"}}}}"#);
            let err = provider_error(None, &body);
            assert!(is_non_retryable_client_error(&err), "{code}");
        }

        for code in [
            "rate_limit_error",
            "rate_limit_exceeded",
            "overloaded_error",
        ] {
            let body = format!(r#"{{"error":{{"code":"{code}"}}}}"#);
            let err = provider_error(None, &body);
            assert!(is_rate_limit_error(&err), "{code}");
        }
    }

    #[test]
    fn context_length_uses_exact_code_and_structured_message() {
        let openai = provider_error(Some(400), r#"{"error":{"code":"context_length_exceeded"}}"#);
        assert!(is_context_length_error(&openai));

        let anthropic = provider_error(
            Some(400),
            r#"{"error":{"type":"invalid_request_error","message":"prompt is too long"}}"#,
        );
        assert!(is_context_length_error(&anthropic));

        let malformed = provider_error(
            Some(400),
            r#"{"error":{"type":"invalid_request_error","message":"tools[0] is invalid"}}"#,
        );
        assert!(!is_context_length_error(&malformed));
        assert!(is_non_retryable_client_error(&malformed));
    }

    #[test]
    fn provider_json_status_hint_handles_success_error_envelopes() {
        let err = provider_error(
            Some(200),
            r#"{"error":{"code":429,"type":"rate_limit_error","message":"slow down"}}"#,
        );
        assert_eq!(provider_http_status(&err), Some(429));
        assert!(is_rate_limit_error(&err));
    }

    #[test]
    fn text_provider_body_only_uses_the_quota_message_fallback() {
        for status in [403, 429] {
            let err = provider_error(
                Some(status),
                "You've reached your usage limit for this billing cycle; refresh in the next cycle",
            );
            assert!(is_long_window_quota_error(&err));
            assert!(!retry_policy(&err).retry);
            assert!(is_sticky_fallback_error(&err));
        }

        let err = provider_error(Some(429), "insufficient_quota in a non-JSON response");
        // Arbitrary body text is not scanned for codes; the captured 429 still classifies.
        assert!(is_rate_limit_error(&err));

        let statusless = provider_error(None, "insufficient_quota in a non-JSON response");
        assert_eq!(
            classify_provider_failure(&statusless),
            ProviderFailureClass::Unknown
        );
        assert!(!is_sticky_fallback_error(&statusless));
    }

    #[test]
    fn top_level_status_hint_precedes_nested_numeric_codes() {
        let err = provider_error(
            Some(200),
            r#"{"statusCode":502,"upstream":{"error":{"code":403,"type":"insufficient_quota"}}}"#,
        );
        assert_eq!(provider_http_status(&err), Some(502));
        assert_eq!(
            classify_provider_failure(&err),
            ProviderFailureClass::Server
        );
        assert!(!is_sticky_fallback_error(&err));
    }

    #[test]
    fn compact_provider_error_body_keeps_large_json_classifiable() {
        let body = json!({
            "error": {
                "type": "usage_limit_reached",
                "message": "quota exhausted",
                "diagnostic": "x".repeat(4_000),
            }
        })
        .to_string();
        let compact = compact_provider_error_body(&body, 1_000);
        serde_json::from_str::<Value>(&compact).expect("compacted provider body stays valid JSON");
        let err = provider_error(Some(429), &compact);
        assert!(is_long_window_quota_error(&err));
    }

    #[test]
    fn provider_error_truncation_reuses_utf8_boundary_handling() {
        assert_eq!(truncate_utf8("aéz", 2), "a…");
    }

    fn tool_call_content(name: &str) -> AssistantContent {
        use rig_core::completion::message::ToolFunction;
        AssistantContent::ToolCall(ToolCall::new(
            CallId::from_wire("call-1"),
            ToolFunction::new(ToolName::new(name).unwrap(), json!({})),
        ))
    }

    /// Providers can pair tool calls with `stop`-like wire reasons; `tool_calls()` only
    /// surfaces calls under `ToolUse`, so the override losing would silently end the agent loop.
    #[test]
    fn a_structured_tool_call_overrides_a_non_truncating_wire_reason() {
        use rig_core::completion::FinishReason as RigFinish;
        let alone = vec![tool_call_content("read_file")];
        let beside_text = vec![
            AssistantContent::text("narration before the call"),
            tool_call_content("read_file"),
        ];
        for choice in [alone, beside_text] {
            for wire in [
                Some(RigFinish::Stop),
                Some(RigFinish::ToolCalls),
                None,
                Some(RigFinish::Other("end_turn".to_string())),
            ] {
                assert_eq!(resolve_finish_reason(&choice, wire), FinishReason::ToolUse);
            }
        }
    }

    /// A tool call in a reply cut by the output limit may carry partial arguments: the turn must
    /// surface as truncated so the agent bails or fails over instead of executing it.
    #[test]
    fn a_truncated_reply_never_surfaces_its_tool_calls() {
        use rig_core::completion::FinishReason as RigFinish;
        let choice = vec![tool_call_content("read_file")];
        let mut length = response_with(choice.clone());
        length.finish_reason = resolve_finish_reason(&choice, Some(RigFinish::Length));
        assert_eq!(length.finish_reason, FinishReason::MaxTokens);
        assert!(length.tool_calls().is_none());
        let filtered = resolve_finish_reason(&choice, Some(RigFinish::ContentFilter));
        assert_eq!(filtered, FinishReason::Other("content_filter".to_string()));
    }

    #[test]
    fn without_tool_calls_the_wire_finish_reason_stands() {
        use rig_core::completion::FinishReason as RigFinish;
        let choice = vec![AssistantContent::text("done")];
        for (wire, expected) in [
            (Some(RigFinish::Stop), FinishReason::Stop),
            (Some(RigFinish::Length), FinishReason::MaxTokens),
            (None, FinishReason::None),
            (
                Some(RigFinish::Other("refusal".to_string())),
                FinishReason::Other("refusal".to_string()),
            ),
        ] {
            assert_eq!(resolve_finish_reason(&choice, wire), expected);
        }
    }

    #[test]
    fn backoff_is_jittered_around_the_capped_exponential() {
        for (attempt, nominal_ms) in [(1, 1_000), (3, 4_000), (9, 5_000)] {
            let delays: Vec<Duration> = (0..200)
                .map(|_| jittered_backoff(attempt, 1_000, 5_000))
                .collect();
            let bounds =
                Duration::from_millis(nominal_ms / 2)..=Duration::from_millis(nominal_ms * 3 / 2);
            assert!(delays.iter().all(|delay| bounds.contains(delay)));
            // agents throttled together must not all wake together
            assert!(delays.iter().any(|delay| *delay != delays[0]));
        }
    }

    mod spans {
        use super::*;
        use crate::telemetry::capture::SpanCapture;

        struct UsageClient;

        impl LLMClient for UsageClient {
            async fn completion(&self, _completion: Completion) -> Result<CompletionResponse> {
                Ok(CompletionResponse {
                    choice: vec![AssistantContent::text("ok")],
                    origin: None,
                    finish_reason: FinishReason::Stop,
                    usage: TokenUsage {
                        input_tokens: 100,
                        output_tokens: 10,
                        total_tokens: 110,
                        cached_input_tokens: 80,
                        cache_creation_input_tokens: 20,
                    },
                    selected_model: Some("route-b".to_string()),
                })
            }
        }

        const SECRET: &str = "SENTINEL-4f2a";

        /// Fails the first `failures` calls with an error that quotes the request, like a
        /// provider echoing a rejected prompt would.
        struct EchoingFailClient {
            calls: Arc<AtomicUsize>,
            failures: usize,
        }

        impl LLMClient for EchoingFailClient {
            async fn completion(&self, completion: Completion) -> Result<CompletionResponse> {
                let call = self.calls.fetch_add(1, Ordering::Relaxed) + 1;
                if call <= self.failures {
                    eyre::bail!("upstream rejected {SECRET}: {:?}", completion.prompt)
                }
                Ok(response_with(vec![AssistantContent::text("ok")]))
            }
        }

        fn secret_completion() -> Completion {
            let mut completion = test_completion();
            completion.prompt = Message::user(format!("prompt {SECRET}"));
            completion.preamble = Some(format!("system {SECRET}"));
            completion
        }

        #[tokio::test]
        async fn throttled_completion_records_one_chat_span_with_usage() {
            let capture = SpanCapture::default();
            let _active = capture.activate();
            let semaphore = Semaphore::new(1);
            let client = UsageClient.into_arc();
            throttled_completion(&semaphore, &client, test_completion())
                .await
                .expect("completion succeeds");

            let chats = capture.named("chat");
            assert_eq!(chats.len(), 1);
            let chat = &chats[0];
            assert_eq!(chat.parent, None);
            assert_eq!(chat.field("otel.name"), Some("chat logical-primary"));
            assert_eq!(chat.field("otel.kind"), Some("client"));
            assert_eq!(chat.field("gen_ai.operation.name"), Some("chat"));
            assert_eq!(chat.field("gen_ai.request.model"), Some("logical-primary"));
            assert_eq!(chat.field("gen_ai.request.max_tokens"), Some("999"));
            assert_eq!(chat.field("gen_ai.response.model"), Some("route-b"));
            assert_eq!(chat.field("gen_ai.response.finish_reasons"), Some("stop"));
            assert_eq!(chat.field("gen_ai.usage.input_tokens"), Some("100"));
            assert_eq!(chat.field("gen_ai.usage.output_tokens"), Some("10"));
            assert_eq!(
                chat.field("gen_ai.usage.cache_read.input_tokens"),
                Some("80")
            );
            assert_eq!(
                chat.field("gen_ai.usage.cache_creation.input_tokens"),
                Some("20")
            );
            assert!(chat.field("nitpicker.queue_wait_ms").is_some());
            assert_eq!(chat.field("otel.status_code"), None);
        }

        #[tokio::test(start_paused = true)]
        async fn retries_become_attempt_spans_carrying_only_the_failure_class() {
            let capture = SpanCapture::default();
            let _active = capture.activate();
            let semaphore = Semaphore::new(1);
            let client = EchoingFailClient {
                calls: Arc::new(AtomicUsize::new(0)),
                failures: 1,
            }
            .with_retry()
            .into_arc();
            throttled_completion(&semaphore, &client, secret_completion())
                .await
                .expect("second attempt succeeds");

            let chat = &capture.named("chat")[0];
            assert_eq!(chat.field("otel.status_code"), None);
            let attempts = capture.named("llm.attempt");
            assert_eq!(attempts.len(), 2);
            for attempt in &attempts {
                assert_eq!(attempt.parent, Some(chat.id), "attempts nest under chat");
                assert_eq!(
                    attempt.field("gen_ai.request.model"),
                    Some("logical-primary")
                );
            }
            assert_eq!(attempts[0].field("nitpicker.attempt"), Some("1"));
            assert_eq!(attempts[0].field("otel.status_code"), Some("ERROR"));
            assert_eq!(attempts[0].field("error.type"), Some("unknown"));
            assert_eq!(attempts[1].field("nitpicker.attempt"), Some("2"));
            assert_eq!(attempts[1].field("otel.status_code"), None);
            assert_eq!(attempts[1].field("error.type"), None);
            capture.assert_no_secret(SECRET);
        }

        #[tokio::test(start_paused = true)]
        async fn exhausted_retries_mark_the_chat_span_as_error() {
            let capture = SpanCapture::default();
            let _active = capture.activate();
            let semaphore = Semaphore::new(1);
            let client = EchoingFailClient {
                calls: Arc::new(AtomicUsize::new(0)),
                failures: usize::MAX,
            }
            .with_retry()
            .into_arc();
            let err = throttled_completion(&semaphore, &client, secret_completion())
                .await
                .expect_err("every attempt fails");
            assert!(
                err.to_string().contains(SECRET),
                "the caller still sees the real error"
            );

            let chat = &capture.named("chat")[0];
            assert_eq!(chat.field("otel.status_code"), Some("ERROR"));
            assert_eq!(chat.field("gen_ai.response.model"), None);
            assert_eq!(capture.named("llm.attempt").len(), MAX_COMPLETION_ATTEMPTS);
            capture.assert_no_secret(SECRET);
        }

        #[tokio::test(start_paused = true)]
        async fn empty_responses_are_classified_without_quoting_them() {
            struct EmptyThenTextClient(Arc<AtomicUsize>);
            impl LLMClient for EmptyThenTextClient {
                async fn completion(&self, _c: Completion) -> Result<CompletionResponse> {
                    let call = self.0.fetch_add(1, Ordering::Relaxed);
                    let text = if call == 0 { "" } else { "ok" };
                    Ok(response_with(vec![AssistantContent::text(text)]))
                }
            }
            let capture = SpanCapture::default();
            let _active = capture.activate();
            let semaphore = Semaphore::new(1);
            let client = EmptyThenTextClient(Arc::new(AtomicUsize::new(0)))
                .with_retry()
                .into_arc();
            throttled_completion(&semaphore, &client, test_completion())
                .await
                .expect("retry succeeds");
            let attempts = capture.named("llm.attempt");
            assert_eq!(attempts.len(), 2);
            assert_eq!(attempts[0].field("error.type"), Some("empty_response"));
            assert_eq!(attempts[0].field("otel.status_code"), Some("ERROR"));
        }
    }
}
