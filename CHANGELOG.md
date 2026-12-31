# Changelog

Notable user-visible changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.12.1] - 2026-12-31

`nitpicker-agent` 0.9.0

### Added

- `nitpicker init` detects OpenCode Go via its usage endpoint. Pay-as-you-go Console
  remains opt-in.
- OpenCode Go supports Gemini 4 Argon via GenerateContent and both SubQ Savant
  models via Responses, plus reasoning efforts for Kimi K3.2 Flash.

### Changed

- Go requests use the model's supported tool choices. The client enforces explicit
  choices locally, including for standalone calls. With `--fallback`, exhausting a
  Go allowance skips other paid models sharing the same credential source and gateway.
- Rig 0.48.0-rc.5 adds support for `reasoning` on OpenCode Console and Go models with
  listed effort levels. Custom `nitpicker-agent` tools can use `ToolDefinition::new`
  to supply defaults for Rig's new `strict` and `provenance` fields.
- The warning that alloy has no effect also appears when debate is off in the config, not only with
  `--no-debate`; `pr` reports a missing second reviewer with the same error as the other commands.

### Fixed

- `cargo install --locked` uses `serde` 1.0.230 and `pin-project-lite` 0.2.19
  to avoid the yanked versions in the previous lockfile.
- Standalone OpenCode Go calls, including synthesis and `reflect`, keep their session ID
  across retries and fallback attempts.
- `init` excludes providers missing a required key from active routes, treats blank keys
  as unset, and keeps multiline model names inside commented examples. With usable
  remote credentials, detected local reviewers stay commented out. Only selected
  reviewers affect the debate default, so OpenRouter free reviews stay parallel
  even when Go is also available.
- `nitpicker pr` compares against the PR's own base commit instead of the repository's default
  branch, so stacked and release-branch PRs are no longer reviewed together with their parent's
  commits. The commit is fetched from the PR's repository when it is not local; if that fails, the
  command stops instead of reviewing another diff.
- A finished report is no longer discarded when saving `aggregation.json` or the `--verbose`
  debate transcript fails; the failure is logged as a warning.
- `nitpicker-agent`: retry backoff is actually jittered on macOS. Its clock has microsecond
  resolution, so every delay used to be exactly half the nominal one and parallel agents retried
  in lockstep.
- `nitpicker-agent`: when compaction fails while breaking a tool-call loop, that turn's tool results
  are kept instead of being overwritten by the loop warning.
- `nitpicker-agent`: a second compaction correction replays the exchange in order.
- `nitpicker-agent`: trajectory records of a disabled tool or a spawn without a task carry the error
  text, so `reflect` shows why they failed.
- `nitpicker-agent`: usage includes the replies rejected on the way to a successful compaction, so
  reported tokens can be slightly higher.

### Security

- Updated `serde_json` to 1.0.158 in `Cargo.lock` for RUSTSEC-2026-0649,
  RUSTSEC-2026-0650 and RUSTSEC-2026-0659.

## [0.12.0] - 2026-12-18

`nitpicker-agent` 0.8.1

### Changed

- The `security` preset rubric asks the reviewer to verify that the change's security controls
  still hold on each trust boundary, instead of framing the task as adversarial vulnerability
  discovery. Some reviewer models refused the old wording outright, leaving the lane unreviewed.
  The precision rules (concrete path, real trust boundary, no equivalent-authority findings) are
  unchanged.
- `nitpicker-agent`: a disallowed `git` subcommand error now lists the allowed subcommands and
  names the substitute for `tag`/`branch` (`for-each-ref`) and `git grep` (the `grep` tool).

### Fixed

- `nitpicker-agent`: `grep`'s `file_glob` accepts `{a,b}` alternation and `[...]` classes, and
  treats every other character literally. A brace glob such as `*.{ts,tsx}` used to fail as an
  invalid regex.

## [0.11.6] - 2026-12-17

`nitpicker-agent` 0.8.0

### Added

- `nitpicker-agent`: `CacheBreakpoints::{None, System, SystemAndLast}` on `Completion` and
  `AgentConfig` (`AgentBuilder::cache_breakpoints`) puts explicit `cache_control` markers on the
  system message and/or the last message of OpenRouter requests, so one-shot callers can cache
  their stable instructions instead of a unique input. Default `None` keeps today's request
  body; compaction never marks. Breaking for struct literals.

## [0.11.5] - 2026-12-04

### Added

- `--base <REF>` on default diff review compares against an explicit Git commit ref instead of
  the auto-detected default branch (e.g. stacked branches `--base origin/feat/foo`, top commit
  `--base HEAD~1`, uncommitted-only `--base HEAD`, or commit-message selectors `:/pattern`).
  Works on detached HEAD, conflicts with `--analyze`, and fails fast before provider discovery.

### Fixed

- Silenced `rig_core::driver` `WARN skipping unmodeled wire payload` log spam in the default
  `EnvFilter` (keeping `ERROR` logs and full `RUST_LOG` override intact).
- A model request the server accepted but never answered held its reviewer until the review
  deadline. Model API clients now give up after 30 s connecting and 300 s without a response,
  and the retry policy sends the request again.

## [0.11.4] - 2026-12-03

`nitpicker-agent` 0.7.0

### Added

- `reasoning = "off" | "minimal" | "low" | "medium" | "high" | "xhigh" | "max"` on `[[reviewer]]`
  and `[aggregator]` sets the model's reasoning effort. A model that can't honor it fails the
  request (not retried; fallback moves to the next route).
- `nitpicker-agent`: `Completion` gains a `reasoning: Option<ReasoningEffort>` field (breaking for
  struct literals); `ReasoningClient::wrap` stamps a route's setting onto its requests.

### Changed

- The final report of review, `ask`, `pr`, and `reflect` renders as markdown on an interactive
  terminal (`NO_COLOR` or piped stdout keeps raw markdown); links show as their label.

### Fixed

- Debate progress rows showed raw `�[96m` escape codes instead of colored role names.

## [0.11.3] - 2026-12-01

`nitpicker-agent` 0.6.3

### Changed

- `build`: a live progress row with the running tool call, terminal title, and a final
  ✓/✗ line with compact usage; the report renders as markdown on a terminal.
- `build` refuses a dirty working tree unless `--allow-dirty`, and prints the commits it made
  and leftover uncommitted files to stderr, also when it fails or is interrupted.
- `build` accepts `--context-file`; Ctrl-C and finished commands kill the bash process group,
  so background jobs no longer hold a call open until its timeout.
- Review-only root flags placed before a subcommand (`nitpicker --alloy ask …`) are now an
  error instead of being silently ignored.
- Errors print the message and its cause chain without eyre's source location; set
  `RUST_BACKTRACE=1` for the full debug report.
- `nitpicker-agent`: rig 0.47. Grok sets `store: false` through rig's `Responses::with_store`,
  and the OpenAI `max_completion_tokens` rename is left to rig's dialect.

### Fixed

- A reply cut off at the output limit (or by a content filter) no longer executes its possibly
  partial tool calls; it surfaces as truncated, so the agent bails or fails over.
- Permanent transport errors are no longer retried; truncated replies get the transport retry
  policy.

## [0.11.2] - 2026-11-30

`nitpicker-agent` 0.6.2

### Added

- Experimental `nitpicker build "<task>"`: a configured reviewer model implements a task with an
  unsandboxed `bash` tool (env allowlist, timeout, head+tail output clipping) plus the read-only
  file tools. `--coder` picks the reviewer, `--trajectory-dir` logs bash calls and token usage.
- `Tool::exclusive()` in `nitpicker-agent`: a turn containing an exclusive tool runs its calls
  sequentially in provider order.

### Fixed

- `auth = "codex"`: the system prompt is sent as a developer message so the ChatGPT backend caches
  it; prompt cache hits rose from ~35–60% to ~90%+ of input tokens.
- `auth = "grok"`: the per-read timeout is 600s instead of 120s; reasoning-heavy turns longer than
  two minutes failed on every retry and surfaced as provider outages.
- Retryable transport failures (e.g. a reset connection) now get 10 attempts with 5–60s backoff
  instead of failing within seconds, without marking the fallback route unavailable.
- A final answer that mentions a `<think>` tag mid-sentence is no longer truncated at the tag.
- `auth = "agy-keyring"`: the proxy sends the `agy` 1.5.20 User-Agent; the old one got a reduced
  model catalog (18 vs 41 models) and 404s for newer models such as `gemini-4-neon-medium`.
- The Gemini proxy (and its keyring read) starts only when a model the run uses needs it:
  `build` checks just the coder, debate just actor/critic/aggregator unless Alloy or fallback
  pools all reviewers. Previously any `agy-keyring` entry in the config triggered it.

## [0.11.1] - 2026-11-25

`nitpicker-agent` 0.6.1

### Added

- Grok CLI subscription auth (`auth = "grok"` with `provider = "openai"`), reusing
  `~/.grok/auth.json` (read-only) with automatic OIDC discovery/refresh and `nitpicker init`
  detection (`grok-4.7`).
- Immediate fail-fast / `--fallback` rotation on Grok subscription quota exhaustion
  (`subscription:free-usage-exhausted`, `subscription:usage-exhausted`) without retry backoff.

## [0.11.0] - 2026-11-18

`nitpicker-agent` 0.6.0

### Added

- OpenCode Console and Go as opt-in providers via `OPENCODE_API_KEY`.
- `reflect --dump <dir>` exports session dossiers without making model calls.

### Changed

- Migrated to Rig 0.46 and raised the minimum Rust version to 1.97.1.
  Codex subscription completions now use Rig's native Responses adapter.

### Fixed

- A degraded preset review (a job or debate lane failed, no surviving findings) no longer
  synthesizes and posts a clean `No findings. Great job! 🎉` comment. The synthesizer is told
  which presets lost jobs or lanes, and the report starts with a one-line
  `⚠️ Partial review` note naming the angles that were not reviewed. The synthesis text itself,
  `aggregation.json`, and `ask` runs are unchanged.

### Security

- Updated the OpenSSL, TLS, certificate, and QUIC dependencies to resolve 21 RustSec vulnerabilities.

## [0.10.1] - 2026-09-05

`nitpicker-agent` 0.5.4

### Security

- Updated the TLS and HTTP dependency stack reached through `reqwest` to clear ten RUSTSEC
  advisories (`aws-lc-sys`, `rustls-webpki`, `h2`, `quinn-proto`, `crossbeam-epoch`), plus
  reported unsoundness in `anyhow` and `event-listener`. Lockfile only — no manifest changes,
  so this matters for `cargo install --locked`; an ordinary install already resolved the fixed
  versions.

## [0.10.0] - 2026-09-05

`nitpicker-agent` 0.5.4

### Added

- Optional OpenTelemetry trace export behind the new `otel` cargo feature (off by default):
  set `OTEL_EXPORTER_OTLP_ENDPOINT` and each run ships one OTLP/HTTP-protobuf trace covering the
  run, review jobs / debate lanes and turns, agents and subagents, LLM calls (usage, answering
  model, retries and failovers), tool calls and compaction, with GenAI semantic-convention
  attributes. Configured only through the standard `OTEL_*` environment variables; prompts, tool
  arguments, tool output and provider error text are never exported. Without the feature a set
  endpoint logs one warning and the run proceeds unchanged.
- `nitpicker-agent`: the agent loop and LLM boundary now emit `tracing` spans (`invoke_agent`,
  `chat`, `llm.attempt`, `execute_tool`, `compact`) that any subscriber can consume; new
  `telemetry` module documents the attribute contract, and `SessionLogger::id` names the session.

### Changed

- `main` no longer calls `process::exit`: the outcome is mapped to the unchanged 0/1/3 contract
  after the runtime is torn down and telemetry is flushed. Stderr log lines keep their shape.

## [0.9.5] - 2026-09-03

`nitpicker-agent` 0.5.3

### Added

- Record the nitpicker version, build revision, and compiled protocol-prompt fingerprint in each
  logged session (`attribution.json`) so `reflect` experiments can compare attributable cohorts.

### Changed

- Review debates: every Reviewer verdict ends with a mandatory Coverage block; the Validator
  checks it against the review snapshot and rejects only gaps that could change the finding set
  (wording or grouping differences are not grounds), and rejecting every submitted finding is
  now `agree=false` with the critique instead of an agreeing empty verdict.
- Reviewer follow-up turns must verify technical premises newly entering the verdict against the
  repository, resolve any first-turn uncertainty, and keep one smallest correction per finding.
- Follow-up debate rounds carry a "respond only to disputed points" instruction in both review and
  `ask` mode.
- `spawn_subagent` tells the parent that the subagent starts from an empty conversation and must be
  given revision ids, paths, and claims verbatim; subagents are told to do the task themselves
  rather than re-delegating.
- Diff review base selection prefers `origin/<branch>` when the local branch is behind it (newer
  merge-base with HEAD), with a warning.

### Fixed

- The git tool rejects shell operators (`|`, `&&`, `>`, …) with a message naming the working
  alternative instead of passing them to git as literal arguments.
- `read_file` swaps an inverted `start_line`/`end_line` pair (with a note in the output) instead of
  silently clamping to one line.
- Git tool failures (rejected or non-zero-exit commands) are tool errors rather than successful
  `Error: …` text, so session trajectories record them with error status and message and
  `reflect` no longer counts them as successes.

## [0.9.4] - 2026-08-20

`nitpicker-agent` 0.5.1

### Changed

- Enable prompt caching for first-party Anthropic and Azure Foundry routes, and give Codex
  requests a stable cache-routing key derived from their reusable prefix.
- Keep terminal tool schemas stable when provider-side tool choice can safely constrain execution;
  fall back to the terminal-only subset when multiple terminal tools require structural isolation.

### Fixed

- Prevent non-terminal tool calls from consuming the final turn when multiple terminal tools are
  configured, and report the sorted executable-tool allowlist when the harness rejects a call.

## [0.9.3] - 2026-08-13

`nitpicker-agent` 0.5.0

### Added

- Show an animated repository activity indicator in supported terminal tab/window titles during
  interactive review runs, without changing redirected or `pr --json` output.
- Persist staged reviewer and debate verdicts in session aggregation records so reflection can
  compare execution trajectories with their intermediate and final outcomes.

### Changed

- Calibrate `reflect` with deterministic trace metrics, evidence-counted cross-session claims,
  explicit confidence/tradeoffs, critic-model synthesis, omission of rejected hypotheses from the
  final report, and no shared temp dump.
- Separate debate responsibilities across review and `ask`: Actor/Reviewer owns discovery and
  recall, while Critic/Validator consolidates evidence-based objections to the submitted set and
  does not hunt for new findings/options or manufacture disagreement.
- Give discovery roles an early disjoint delegation default for multi-surface work while limiting
  validation-role subagents to targeted verification of submitted claims.
- Inject one deterministic, commit-pinned review snapshot before fan-out, including base/HEAD,
  merge base, exact comparison semantics, working-tree state, and committed/uncommitted file maps.
- **Breaking (`nitpicker-agent`)**: `AggregationRecord` adds the required
  `verdicts: Vec<VerdictRecord>` field; pre-change aggregation records are not accepted by
  `reflect`.

### Fixed

- Keep diff reviews available when the detected base and HEAD have no merge base by falling back
  to a direct tree comparison, and bound frozen snapshot file maps by rendered bytes.
- Reject token-limit-truncated agent answers instead of publishing partial reports as complete.
- Preserve final per-lane verdicts and both early and late tool evidence within independently
  bounded `reflect` sections.
- Count identical same-turn tool calls as distinct reflection invocations while still collapsing
  a failed subagent spawn's started/error lifecycle pair.
- Persist debate verdict success from the turn outcome rather than inferring it from display text.
- Restore `auth = "agy-keyring"`: the proxy's `loadCodeAssist` request now sends a
  `User-Agent`, without which Google's backend classified the client as the deprecated
  "Gemini Code Assist for individuals" tier and returned no project, 503-ing every request.

## [0.9.2] - 2026-08-10

`nitpicker-agent` 0.4.0

### Added

- Add opt-in ordered reviewer fallback with `fallback = true` or `--fallback`, including
  fallback-capable Alloy routing and aggregator synthesis.

### Changed

- Enable fallback in generated configs whenever `init` can provide at least two reviewer routes.
- **Breaking (`nitpicker-agent`)**: `DefaultsConfig` adds `fallback: Option<bool>`; downstream
  struct literals must set `fallback: None` when fallback is not configured.

### Fixed

- Improve fallback reliability across provider limits, unavailable routes, concurrent review jobs,
  debate lanes, and subagents.
- Require debate agents to submit structured verdicts before accepting a turn as successful.
- Resolve `--repo` through Git so linked worktrees and paths inside a worktree are supported.

## [0.9.1] - 2026-08-09

### Changed

- Debate progress uses one live TTY row per lens, and final findings identify their lens.
- Review prompts reject premature convergence and focus follow-up rounds on unresolved work.
- Security and simplicity checks better distinguish real authority gains, dead code, and live
  compatibility contracts.

### Fixed

- Reject comma-containing custom preset names, which are ambiguous in lens lists.

## [0.9.0] - 2026-08-09

`nitpicker-agent` 0.3.0

- **Review presets**: four universal defaults (`correctness`, `security`, `performance`,
  `simplicity`), opt-in domain angles (`ai-systems`, `ml-rigor`, `tone`), standalone `general`,
  and project-defined `[presets.<name>]` tables. Parallel mode fans out reviewers × presets;
  debate mode runs one concurrent Reviewer/Validator lane per preset with a global meta-review.
- `pr --json` adds resolved `presets`, `degraded`, and per-preset `coverage`; session and
  transcript artifacts identify their jobs and lanes.
- `pr` reads repository policy from the trusted PR base branch rather than the contributor's
  working tree, with explicit remote-host and object-id checks.
- Synthesis failures persist their job/lane outcomes for `reflect`; trajectories record the
  selected model per turn in alloy runs.
- Review and debate jobs share one 16-call provider concurrency limit. Preset selection and
  context-window failures now fail early with targeted diagnostics.
- Review/debate prompts drop withdrawn findings and chronology; cleanly converged lanes expose
  only their self-contained final round to synthesis.

## [0.8.5] - 2026-08-05

`nitpicker-agent` 0.2.1

- Session recorder fixes: unique per-agent record identities, failed subagent spawns logged,
  1-based `compact` turn numbers, and flushed appends.
- `reflect` no longer renders successful spawns or blocked cycles as failures.

## [0.8.4] - 2026-08-05

- Added repeatable `--context-file <PATH>` injection for review, `ask`, and `pr`, restricted to
  regular files and capped at 256 KiB including wrappers.
- `--repo`, `--config`, and `--verbose` are global flags accepted before or after subcommands.

## [0.8.3] - 2026-08-05

`nitpicker-agent` 0.2.0

- Stable, name-sorted tool definitions improve provider prompt-cache hits.
- Cache-aware token metering and JSON usage fields normalize provider cache shapes.
- Removed fixed agent output caps; added per-reviewer `max_tokens` and a 16,384-token aggregator
  default.
- Improved empty-response diagnostics and recovery from malformed `<think>` blocks.
- Made compaction best-effort and isolated output caps per model in alloy pools.
- Bumped `rig-core` to 0.41.
- **Breaking (`nitpicker-agent`)**: `AgentResult` now carries `usage: TokenUsage`, and
  `AlloyClient::new` accepts `Vec<AlloySlot>`.

## [0.8.2] - 2026-07-14

`nitpicker-agent` 0.1.2

- Prevented debate subagents from inheriting `submit_verdict`.
- Added dedicated compaction prompts and context-only project-instruction wrappers.
- Added `ReviewScope` and `--analyze` static-analysis mode.

## [0.8.1] - 2026-07-03

- Bumped `rig-core` to 0.39 and simplified Codex assistant-text normalization.

## [0.8.0] - 2026-06-16

- Extracted the reusable agent loop into the published `nitpicker-agent` crate.
- Added subagent-system-prompt customization.

## [0.7.1] - 2026-06-14

- Added exit code 3 for degraded verdicts and refined interactive progress.
- Hardened git sandboxing, provider error classification, and PR checkout safety.

## [0.7.0] - 2026-06-07

- Added experimental Codex subscription authentication.
- Fixed Codex multi-turn reasoning and gated keyring authentication under `antigravity`.

## [0.6.3] - 2026-06-06

- Restricted additional git plumbing, made detached-HEAD restoration panic-safe, and hardened
  retry classification.

## [0.6.2] - 2026-06-05

- Added machine-readable `nitpicker pr --json` output.
- Fixed macOS symlink workspace canonicalization under `pr --clone`.

## [0.6.1] - 2026-06-05

- Made subagent waves concurrent under a global semaphore.

## [0.6.0] - 2026-06-02

- Added Entra ID authentication for OpenAI and Anthropic providers behind `azure`.

## [0.5.1] - 2026-05-25

- Improved PR checkout safety and added partial-clone `--clone` behavior.

## [0.5.0] - 2026-05-24

- Added Gemini keyring authentication and removed the legacy browser OAuth flow.

## [0.4.0] - 2026-05-17

- Added Alloy mode for randomized reviewer-model pools.

## [0.3.0–0.3.3] - 2026-05-06–2026-05-11

- Added OpenRouter free-model selection, trajectory logging, and `reflect`.

## [0.1.2–0.2.3] - 2026-03-15–2026-05-01

- Added PR review, debate synthesis, proactive compaction, bounded subagents, and atomic locks.
