//! machine-readable output contract for the `pr` subcommand.
//!
//! when `--format json` is set, `nitpicker pr` emits exactly one [`PrReviewOutput`]
//! line on stdout and nothing else; all human output (logs, spinners, debate
//! chatter) is routed to stderr. see the "server / embedding" section of the README.

use eyre::Result;
use nitpicker_agent::llm::TokenUsage;
use serde::Serialize;
use std::io::{IsTerminal, Write};

/// Renders a markdown report on an interactive stdout; piped stdout gets it verbatim.
pub(crate) fn print_markdown(report: &str) {
    match std::io::stdout().is_terminal() && crate::progress::color_env_allows() {
        true => termimad::MadSkin::default().print_text(&flatten_links(report)),
        false => println!("{report}"),
    }
}

/// termimad has no link syntax and prints `[label](url)` verbatim; reduce each link to its
/// label, keeping the url only when it says something the label doesn't.
fn flatten_links(markdown: &str) -> String {
    let mut in_fence = false;
    markdown
        .lines()
        .map(|line| {
            let trimmed = line.trim_start();
            match trimmed.starts_with("```") || trimmed.starts_with("~~~") {
                true => {
                    in_fence = !in_fence;
                    line.to_string()
                }
                false if in_fence => line.to_string(),
                false => flatten_line_links(line),
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn flatten_line_links(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(ch) = rest.chars().next() {
        let consumed = match ch {
            '`' => code_span_len(rest),
            '[' if !out.ends_with('!') => match parse_link(rest) {
                Some((label, url, len)) => {
                    match label.trim_matches('`') == url {
                        true => out.push_str(label),
                        false => out.push_str(&format!("{label} ({url})")),
                    }
                    rest = &rest[len..];
                    continue;
                }
                None => 1,
            },
            _ => ch.len_utf8(),
        };
        out.push_str(&rest[..consumed]);
        rest = &rest[consumed..];
    }
    out
}

/// Length of the code span opening `s`, or of the bare backtick run when it never closes.
fn code_span_len(s: &str) -> usize {
    let ticks = s.len() - s.trim_start_matches('`').len();
    let body = &s[ticks..];
    let mut pos = 0;
    while let Some(found) = body[pos..].find('`') {
        let start = pos + found;
        let run = body[start..].len() - body[start..].trim_start_matches('`').len();
        match run == ticks {
            true => return ticks + start + run,
            false => pos = start + run,
        }
    }
    ticks
}

/// `[label](url)` at the start of `s` → (label, url, consumed bytes).
fn parse_link(s: &str) -> Option<(&str, &str, usize)> {
    let close = s.find("](")?;
    let label = &s[1..close];
    let url_start = close + 2;
    let mut depth = 0usize;
    let url_len = s[url_start..].find(|c| match c {
        '(' => {
            depth += 1;
            false
        }
        ')' if depth == 0 => true,
        ')' => {
            depth -= 1;
            false
        }
        _ => false,
    })?;
    let url = &s[url_start..url_start + url_len];
    match label.contains('[')
        || label.is_empty()
        || url.is_empty()
        || url.contains(char::is_whitespace)
    {
        true => None,
        false => Some((label, url, url_start + url_len + 1)),
    }
}

/// stdout shape for the `pr` subcommand. `Text` keeps the legacy human output.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum OutputFormat {
    #[default]
    Text,
    Json,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Ok,
    Error,
}

/// debate (actor/critic) vs. parallel aggregation.
#[derive(Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReviewMode {
    Debate,
    Parallel,
}

#[derive(Debug, Serialize)]
pub struct PrInfo {
    pub url: Option<String>,
    pub number: Option<u32>,
    pub title: String,
    pub head_sha: String,
}

#[derive(Debug, Serialize)]
pub struct Models {
    pub reviewers: Vec<String>,
    pub aggregator: String,
}

/// aggregate token + subagent usage for one review run.
///
/// best-effort metering: totals count tokens reported by *successful* LLM
/// completions only (reviewers/debate turns plus the aggregator/meta call). A
/// failed reviewer, subagent, or discarded retry contributes nothing, so this
/// is a lower bound on actual spend, not an exact meter.
#[derive(Debug, Clone, Default, Serialize)]
pub struct UsageReport {
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    /// a breakdown of `input_tokens`, not an extra charge; near zero when nothing hits cache
    pub cached_input_tokens: u64,
    /// the part of `input_tokens` written into a provider prompt cache.
    pub cache_creation_input_tokens: u64,
    pub subagents_spawned: usize,
}

impl UsageReport {
    /// fold another report's totals in (a debate lane's accumulated usage).
    pub fn merge(&mut self, other: &UsageReport) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.total_tokens = self.total_tokens.saturating_add(other.total_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(other.cached_input_tokens);
        self.cache_creation_input_tokens = self
            .cache_creation_input_tokens
            .saturating_add(other.cache_creation_input_tokens);
        self.subagents_spawned += other.subagents_spawned;
    }

    /// fold one completion's token usage (and any subagents it spawned) into the totals.
    pub fn add(&mut self, usage: TokenUsage, subagents_spawned: usize) {
        self.input_tokens = self.input_tokens.saturating_add(usage.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(usage.output_tokens);
        self.total_tokens = self.total_tokens.saturating_add(usage.total_tokens);
        self.cached_input_tokens = self
            .cached_input_tokens
            .saturating_add(usage.cached_input_tokens);
        self.cache_creation_input_tokens = self
            .cache_creation_input_tokens
            .saturating_add(usage.cache_creation_input_tokens);
        self.subagents_spawned += subagents_spawned;
    }
}

/// the single JSON object written to stdout in `--format json` mode.
///
/// `status: ok` means the review process ran to completion and produced a report;
/// partial failures surface as `degraded: true` plus per-preset `coverage` counts
/// (and as exit code 3 — preset-run failure stubs are excluded from the synthesis
/// input, so the report body alone cannot show them).
#[derive(Debug, Serialize)]
pub struct PrReviewOutput {
    pub schema_version: u32,
    pub status: Status,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pr: Option<PrInfo>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mode: Option<ReviewMode>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub models: Option<Models>,
    /// resolved ordered preset names; present iff `status: ok` (every error envelope
    /// omits it, including failures after resolution). additive schema-v1 field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub presets: Option<Vec<String>>,
    /// `true` when at least one review job / debate turn failed — the report was synthesized
    /// from partial evidence. present iff `status: ok`; mirrored as exit
    /// code 3. additive schema-v1 field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degraded: Option<bool>,
    /// per-preset job/lane counts in resolution order. Entries with `succeeded > 0`
    /// identify the angles that produced evidence; the counts preserve partial coverage
    /// such as 1 of N jobs. Envelope-only by design: execution counts are never fed to the
    /// synthesis prompt. present iff `status: ok`. additive schema-v1 field.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coverage: Option<Vec<PresetCoverage>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub report_markdown: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<UsageReport>,
    pub comment_posted: bool,
    pub duration_ms: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

pub const SCHEMA_VERSION: u32 = 1;

impl PrReviewOutput {
    pub fn error(message: String, duration_ms: u64) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            status: Status::Error,
            pr: None,
            mode: None,
            models: None,
            presets: None,
            degraded: None,
            coverage: None,
            report_markdown: None,
            usage: None,
            comment_posted: false,
            duration_ms,
            error: Some(message),
        }
    }
}

/// One preset's planned-vs-surviving job (or lane) count for the envelope's `coverage` key.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PresetCoverage {
    pub preset: String,
    pub attempted: usize,
    pub succeeded: usize,
}

/// Prepend a one-line partial-review caveat to a degraded preset report. The synthesis text
/// is left untouched: an aggregator told to output exactly the no-findings line says so even
/// when an angle never ran, and `pr` posts the report verbatim, so the caveat comes from the
/// harness, which knows exactly what failed. `failed == 0` returns the report unchanged.
pub(crate) fn with_partial_review_note(
    report: String,
    failed: usize,
    total: usize,
    unit: &str,
    coverage: &[PresetCoverage],
) -> String {
    match failed {
        0 => report,
        _ => {
            let not_reviewed: Vec<&str> = coverage
                .iter()
                .filter(|c| c.succeeded == 0)
                .map(|c| c.preset.as_str())
                .collect();
            let gaps = match not_reviewed.is_empty() {
                true => String::new(),
                false => format!(" Not reviewed: {}.", not_reviewed.join(", ")),
            };
            format!("> ⚠️ Partial review: {failed} of {total} {unit} failed.{gaps}\n\n{report}")
        }
    }
}

/// serialize `value` as one line on stdout, flushed before returning so the envelope has
/// landed whatever exit path follows.
pub fn emit_json<T: Serialize>(value: &T) -> Result<()> {
    write_json(&mut std::io::stdout().lock(), value)
}

/// `emit_json` against an arbitrary writer: one line, flushed.
pub fn write_json<T: Serialize>(out: &mut impl Write, value: &T) -> Result<()> {
    let line = serde_json::to_string(value)?;
    writeln!(out, "{line}")?;
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn flatten_links_drops_redundant_urls_and_keeps_informative_ones() {
        assert_eq!(
            flatten_links("| 1 | [`src/pr.rs`](src/pr.rs) | 54 KiB |"),
            "| 1 | `src/pr.rs` | 54 KiB |"
        );
        assert_eq!(
            flatten_links("see [the docs](https://x.dev/a) now"),
            "see the docs (https://x.dev/a) now"
        );
        assert_eq!(
            flatten_links("[Pando](https://w.org/Pando_(tree)), [x](x)"),
            "Pando (https://w.org/Pando_(tree)), x"
        );
    }

    #[test]
    fn flatten_links_leaves_code_images_and_non_links_alone() {
        let untouched = "`[a](b)` ![img](p.png) [not a link] arr[0](x y)\n```\n[a](a)\n```";
        assert_eq!(flatten_links(untouched), untouched);
    }

    #[test]
    fn code_span_closes_only_on_a_run_of_equal_length() {
        assert_eq!(flatten_links("``a``` [l](u) `"), "``a``` l (u) `");
        assert_eq!(flatten_links("``a`[x](y)`` [l](u)"), "``a`[x](y)`` l (u)");
    }

    use super::*;

    fn coverage(preset: &str, attempted: usize, succeeded: usize) -> PresetCoverage {
        PresetCoverage {
            preset: preset.to_string(),
            attempted,
            succeeded,
        }
    }

    #[test]
    fn partial_review_note_is_absent_when_nothing_failed() {
        let report = "No findings. Great job! 🎉".to_string();
        assert_eq!(
            with_partial_review_note(
                report.clone(),
                0,
                4,
                "review jobs",
                &[coverage("security", 1, 1)]
            ),
            report
        );
    }

    #[test]
    fn partial_review_note_names_unreviewed_presets_only() {
        let report = "No findings. Great job! 🎉".to_string();
        let cov = [
            coverage("correctness", 2, 1),
            coverage("security", 1, 0),
            coverage("tone", 1, 0),
        ];
        assert_eq!(
            with_partial_review_note(report.clone(), 3, 4, "review jobs", &cov),
            "> ⚠️ Partial review: 3 of 4 review jobs failed. Not reviewed: security, tone.\n\n\
             No findings. Great job! 🎉"
        );
        assert_eq!(
            with_partial_review_note(
                report,
                1,
                4,
                "debate lanes",
                &[coverage("correctness", 2, 1)]
            ),
            "> ⚠️ Partial review: 1 of 4 debate lanes failed.\n\nNo findings. Great job! 🎉"
        );
    }

    fn usage_of(input: u64, output: u64, cached: u64, cache_creation: u64) -> TokenUsage {
        TokenUsage {
            input_tokens: input,
            output_tokens: output,
            total_tokens: input + output,
            cached_input_tokens: cached,
            cache_creation_input_tokens: cache_creation,
        }
    }

    #[test]
    fn usage_add_folds_tokens_and_subagents() {
        let mut report = UsageReport::default();
        report.add(usage_of(100, 30, 80, 20), 2);
        report.add(usage_of(10, 5, 4, 0), 1);
        assert_eq!(report.input_tokens, 110);
        assert_eq!(report.output_tokens, 35);
        assert_eq!(report.total_tokens, 145);
        assert_eq!(report.cached_input_tokens, 84);
        assert_eq!(report.cache_creation_input_tokens, 20);
        assert_eq!(report.subagents_spawned, 3);
    }

    #[test]
    fn usage_add_saturates_token_overflow() {
        let mut usage = UsageReport {
            input_tokens: u64::MAX,
            ..Default::default()
        };
        usage.add(usage_of(5, 0, 0, 0), 0);
        assert_eq!(usage.input_tokens, u64::MAX);
    }

    #[test]
    fn ok_envelope_serializes_usage_block() {
        let mut report = UsageReport::default();
        report.add(usage_of(120_000, 8_000, 96_000, 12_000), 6);
        let envelope = PrReviewOutput {
            schema_version: SCHEMA_VERSION,
            status: Status::Ok,
            pr: None,
            mode: None,
            models: None,
            presets: None,
            degraded: None,
            coverage: None,
            report_markdown: None,
            usage: Some(report),
            comment_posted: false,
            duration_ms: 1,
            error: None,
        };
        let json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&envelope).unwrap()).unwrap();
        assert_eq!(json["usage"]["input_tokens"], 120000);
        assert_eq!(json["usage"]["output_tokens"], 8000);
        // schema v1 consumers may rely on this identity; the cache keys are additive
        assert_eq!(json["usage"]["total_tokens"], 128000);
        assert_eq!(json["usage"]["cached_input_tokens"], 96000);
        assert_eq!(json["usage"]["cache_creation_input_tokens"], 12000);
        assert_eq!(json["usage"]["subagents_spawned"], 6);
    }

    #[test]
    fn error_envelope_omits_usage() {
        let envelope = PrReviewOutput::error("boom".to_string(), 1);
        let json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&envelope).unwrap()).unwrap();
        assert!(
            json.get("usage").is_none(),
            "usage must be omitted on error"
        );
    }

    /// `presets` is present iff the run succeeded: every error envelope omits the key
    /// entirely (not `null`), including failures after resolution.
    #[test]
    fn presets_key_is_success_only() {
        let error_json: serde_json::Value = serde_json::from_str(
            &serde_json::to_string(&PrReviewOutput::error("boom".to_string(), 1)).unwrap(),
        )
        .unwrap();
        assert!(error_json.get("presets").is_none());
        assert!(error_json.get("degraded").is_none());
        assert!(error_json.get("coverage").is_none());

        let mut ok = PrReviewOutput::error("unused".to_string(), 1);
        ok.status = Status::Ok;
        ok.error = None;
        ok.presets = Some(vec!["security".to_string(), "tone".to_string()]);
        ok.degraded = Some(true);
        ok.coverage = Some(vec![
            PresetCoverage {
                preset: "security".to_string(),
                attempted: 2,
                succeeded: 1,
            },
            PresetCoverage {
                preset: "tone".to_string(),
                attempted: 2,
                succeeded: 0,
            },
        ]);
        let ok_json: serde_json::Value =
            serde_json::from_str(&serde_json::to_string(&ok).unwrap()).unwrap();
        assert_eq!(ok_json["presets"], serde_json::json!(["security", "tone"]));
        assert_eq!(ok_json["degraded"], serde_json::json!(true));
        assert_eq!(
            ok_json["coverage"],
            serde_json::json!([
                {"preset": "security", "attempted": 2, "succeeded": 1},
                {"preset": "tone", "attempted": 2, "succeeded": 0},
            ])
        );
    }
}
