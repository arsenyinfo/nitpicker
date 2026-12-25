//! Test-only scripted LLM client that records every request it serves.

use crate::llm::{
    Completion, CompletionResponse, FinishReason, LLMClient, LLMClientDyn, TokenUsage,
};
use eyre::Result;
use rig_core::completion::AssistantContent;
use rig_core::completion::message::{CallId, ToolCall, ToolFunction, ToolName};
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

/// Replays scripted completions in order; parent and subagent share the queue, and the
/// loop is sequential enough that the order is deterministic.
struct ScriptClient {
    script: Mutex<VecDeque<Result<CompletionResponse>>>,
    requests: Arc<Mutex<Vec<Completion>>>,
}

impl LLMClient for ScriptClient {
    async fn completion(&self, completion: Completion) -> Result<CompletionResponse> {
        self.requests.lock().unwrap().push(completion);
        self.script
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
            .expect("script exhausted")
    }
}

pub(crate) fn script_client(
    script: Vec<Result<CompletionResponse>>,
) -> (Arc<dyn LLMClientDyn>, Arc<Mutex<Vec<Completion>>>) {
    let requests = Arc::new(Mutex::new(Vec::new()));
    let client = ScriptClient {
        script: Mutex::new(script.into()),
        requests: Arc::clone(&requests),
    };
    (client.into_arc(), requests)
}

pub(crate) fn tool_call(id: &str, name: &str, args: Value) -> AssistantContent {
    AssistantContent::ToolCall(ToolCall::new(
        CallId::from_wire(id),
        ToolFunction::new(ToolName::new(name).unwrap(), args),
    ))
}

pub(crate) fn turn(
    contents: Vec<AssistantContent>,
    input_tokens: u64,
) -> Result<CompletionResponse> {
    let finish_reason = match contents
        .iter()
        .any(|c| matches!(c, AssistantContent::ToolCall(_)))
    {
        true => FinishReason::ToolUse,
        false => FinishReason::Stop,
    };
    Ok(CompletionResponse {
        choice: contents,
        origin: None,
        finish_reason,
        usage: TokenUsage {
            input_tokens,
            output_tokens: 1,
            total_tokens: input_tokens + 1,
            cached_input_tokens: 0,
            cache_creation_input_tokens: 0,
        },
        selected_model: None,
    })
}
