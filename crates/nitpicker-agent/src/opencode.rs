//! Go facts missing from Rig's catalog. Bundle them so reviews need
//! no discovery request, including when a custom gateway is configured.

use eyre::Result;
use rig_core::catalog::Catalog;
use rig_core::completion::CompletionRequest;
use rig_core::completion::message::ToolChoice;
use rig_core::driver::{HttpCredentialSource, StaticBearer};
use rig_core::http_client::{self, DynHttpClient, Exchange, HeaderMap, HttpMiddleware};
use rig_core::providers::{gemini, openai};
use rig_core::wasm_compat::WasmBoxedFuture;
use rig_core::wire::Secret;
use rig_reqwest::ReqwestClient;
use serde::Deserialize;
use std::collections::HashMap;
use std::sync::LazyLock;

#[derive(Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Choice {
    Auto,
    None,
    Required,
    Tool,
}

#[derive(Deserialize)]
struct GoModel {
    paid: bool,
    choices: Vec<Choice>,
    #[serde(default)]
    generate_content: bool,
}

static GO_MODELS: LazyLock<HashMap<&str, GoModel>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("opencode-go.json")).expect("invalid bundled Go catalog")
});

/// An explicit default gateway must keep Rig's per-API roots: Messages needs
/// the `/anthropic` prefix, whereas OpenAI adds its own `/openai` prefix.
pub fn go_base_url_override(base_url: Option<&str>) -> Option<&str> {
    base_url
        .map(|url| url.trim_end_matches('/'))
        .filter(|url| *url != openai::wire::OPENCODE_GO.base_url)
}

// Keep the regular OpenCode dialects, including Rig's effort validation, for
// models added since Rig's last models.dev sync.
pub(crate) static GO_CATALOG: LazyLock<Catalog> = LazyLock::new(|| {
    let (extra, skipped) = Catalog::from_models_dev(include_str!("opencode-go-rig.json"))
        .expect("invalid Go model supplement");
    assert!(skipped.is_empty(), "invalid Go models: {skipped:?}");
    Catalog::builtin().with_models_dev(&extra)
});

pub(crate) fn uses_generate_content(model: &str) -> bool {
    GO_MODELS.get(model).is_some_and(|m| m.generate_content)
}

// Rig's OpenCode dialects don't include Google's API. Use its GenerateContent
// wire on the Go gateway with the gateway's bearer token and session header.
struct GoHeaders(HeaderMap);

impl HttpMiddleware for GoHeaders {
    fn before_request_headers<'a>(
        &'a self,
        _: Exchange<'a>,
        headers: &'a mut HeaderMap,
    ) -> WasmBoxedFuture<'a, Result<(), http_client::Error>> {
        headers.remove("x-goog-api-key");
        headers.extend(self.0.clone());
        Box::pin(async { Ok(()) })
    }
}

pub(crate) async fn generate_content(
    model: &str,
    base_url: Option<&str>,
    key: &Secret,
    session: &str,
    http: ReqwestClient,
) -> Result<rig_core::DynModel<rig_core::operation::Completion>> {
    let root = base_url.unwrap_or(openai::wire::OPENCODE_GO.base_url);
    let mut headers = StaticBearer::new(key.expose()).auth_headers().await?;
    headers.insert("x-opencode-session", session.parse()?);
    let http = DynHttpClient::new(http).with_middleware(GoHeaders(headers));
    Ok(gemini::GeminiConfig::new("")
        .with_base_url(format!("{root}/google"))
        .connect(http)
        .completion(model)
        .erase())
}

/// Only known paid chat models draw on the subscriber's shared allowance.
pub fn shares_go_allowance(model: &str) -> bool {
    GO_MODELS.get(model).is_some_and(|entry| entry.paid)
}

/// Narrow the schemas only when the wire can't express the original constraint.
/// The agent allowlist and fallback validation still use the original tool choice.
pub(crate) fn adapt_go_tools(model: &str, request: &mut CompletionRequest) {
    let supports = |choice| {
        GO_MODELS
            .get(model)
            .is_some_and(|m| m.choices.contains(&choice))
    };
    request.tool_choice = match request.tool_choice.take() {
        Some(ToolChoice::None) if request.tools.is_empty() || !supports(Choice::None) => {
            request.tools.clear();
            None
        }
        Some(ToolChoice::Specific { function_names })
            if function_names.len() != 1 || !supports(Choice::Tool) =>
        {
            request
                .tools
                .retain(|tool| function_names.contains(&tool.name));
            supports(Choice::Required).then_some(ToolChoice::Required)
        }
        Some(ToolChoice::Required) if !supports(Choice::Required) => None,
        Some(ToolChoice::Auto) if !supports(Choice::Auto) => None,
        choice => choice,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn go_gateway_keeps_custom_prefixes_and_uses_dialect_defaults_for_the_public_root() {
        assert_eq!(go_base_url_override(None), None);
        assert_eq!(
            go_base_url_override(Some("https://opencode.ai/inference/go/")),
            None
        );
        assert_eq!(
            go_base_url_override(Some("https://example.test/gateway/go/")),
            Some("https://example.test/gateway/go")
        );
    }

    #[test]
    fn go_omits_explicit_auto_for_models_without_a_choice_field() {
        for model in ["kimi-k3.2-flash", "unlisted"] {
            let mut request = CompletionRequest::new("ask");
            request.tool_choice = Some(ToolChoice::Auto);
            adapt_go_tools(model, &mut request);
            assert_eq!(request.tool_choice, None);
        }
    }
}
