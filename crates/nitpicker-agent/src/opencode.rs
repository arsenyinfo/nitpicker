//! Go facts missing from Rig's catalog. Bundle the two fields we use so reviews need
//! no discovery request, including when a custom gateway is configured.

use rig_core::completion::CompletionRequest;
use rig_core::completion::message::ToolChoice;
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
}

static GO_MODELS: LazyLock<HashMap<&str, GoModel>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("opencode-go.json")).expect("invalid bundled Go catalog")
});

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
        choice => choice,
    };
}
