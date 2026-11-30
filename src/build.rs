use eyre::{Result, WrapErr};
use indicatif::{ProgressBar, ProgressStyle};
use nitpicker_agent::AgentBuilder;
use nitpicker_agent::agent::{AgentProgress, AgentResult};
use nitpicker_agent::config::{Config, ReviewerConfig};
use nitpicker_agent::provider::build_reviewer_client;
use nitpicker_agent::session::now_unix_ms;
use nitpicker_agent::tools::{GlobTool, GrepTool, ReadFileTool, Tool};
use rig_core::completion::ToolDefinition;
use rig_core::message::ToolName;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::process::Stdio;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};

const CODER_SYSTEM_PROMPT: &str = include_str!("../prompts/build/coder.md");
pub(crate) const DEFAULT_MAX_TURNS: usize = 200;
const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_TIMEOUT: Duration = Duration::from_secs(600);
const MAX_STREAM_BYTES: usize = 20_000;
/// Share of a clipped stream kept from its start; the rest comes from the end.
const HEAD_STREAM_BYTES: usize = 8_000;
// credentials stay out of the child: whatever a command prints goes to the model provider
const ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USER",
    "LOGNAME",
    "SHELL",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "CARGO_HOME",
    "RUSTUP_HOME",
];

const MAX_SUMMARY_LINES: usize = 20;

pub(crate) struct BuildArgs<'a> {
    pub(crate) repo: &'a Path,
    pub(crate) task: &'a str,
    pub(crate) coder: Option<&'a str>,
    pub(crate) max_turns: usize,
    pub(crate) trajectory_dir: Option<&'a Path>,
    pub(crate) allow_dirty: bool,
    pub(crate) verbose: bool,
}

#[derive(Serialize)]
struct Usage {
    model: String,
    turns: usize,
    tool_calls: usize,
    input_tokens: u64,
    cached_input_tokens: u64,
    output_tokens: u64,
}

impl Usage {
    fn new(model: &str, result: &AgentResult) -> Self {
        Self {
            model: model.to_string(),
            turns: result.turns,
            tool_calls: result.tool_calls,
            input_tokens: result.usage.input_tokens,
            cached_input_tokens: result.usage.cached_input_tokens,
            output_tokens: result.usage.output_tokens,
        }
    }
}

pub(crate) async fn run_build(config: &Config, args: BuildArgs<'_>) -> Result<String> {
    let coder = select_reviewer(config, args.coder)?;
    let start = match args.allow_dirty {
        true => git_head(args.repo).await?,
        false => clean_head(args.repo).await?,
    };
    if let Some(dir) = args.trajectory_dir {
        std::fs::create_dir_all(dir)
            .wrap_err_with(|| format!("failed to create {}", dir.display()))?;
    }
    let gemini_proxy = crate::proxy::GeminiProxy::start_for([coder], None).await;
    let context = crate::context::build_context(args.repo).await;
    eprintln!("coder: {} ({})", coder.name, coder.model);

    let _terminal_title =
        crate::progress::start_terminal_title(args.repo, crate::output::OutputFormat::Text);
    let (mp, progress_guard) = crate::run::progress_display(args.verbose);
    let row = mp.add(ProgressBar::new_spinner());
    row.set_style(
        ProgressStyle::with_template("{spinner:.cyan} {prefix:<12} {msg}")
            .unwrap()
            .tick_strings(&["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏", ""]),
    );
    row.set_prefix(coder.name.clone());
    row.set_message(crate::progress::bar_message("working…"));
    row.enable_steady_tick(Duration::from_millis(80));
    let activity = mp.insert_after(&row, ProgressBar::new_spinner());
    activity.set_style(ProgressStyle::with_template("{msg}").unwrap());

    let progress_row = row.clone();
    let mut builder = agent(
        config,
        coder,
        gemini_proxy.url().as_deref(),
        &context,
        args.max_turns,
    )?;
    if !args.verbose {
        builder = builder.progress(Arc::new(move |progress: AgentProgress| {
            progress_row.set_message(crate::progress::bar_message(format!(
                "working… ({} turns, {} tool calls)",
                progress.turns, progress.tool_calls
            )));
        }));
    }
    let bash_log = args
        .trajectory_dir
        .map(|dir| Arc::new(dir.join("bash.jsonl")));
    let tools = coder_tools(bash_log, activity.clone());
    let started = Instant::now();
    // the bash children live in their own process groups, so a terminal Ctrl-C would kill only
    // nitpicker and orphan them; catching it drops the run, whose guards kill each group
    let result = tokio::select! {
        result = builder.run(args.task, &tools, args.repo) => result,
        signal = tokio::signal::ctrl_c() => match signal {
            Ok(()) => Err(eyre::eyre!("interrupted")),
            Err(err) => Err(eyre::Report::from(err).wrap_err("failed to listen for Ctrl-C")),
        },
    };
    let elapsed = started.elapsed().as_secs();
    activity.finish_and_clear();
    row.set_style(ProgressStyle::with_template("  {prefix:<12} {msg}").unwrap());
    let done = match &result {
        Ok(r) => format!(
            "✓ done ({elapsed}s, {} turns, {} tool calls, {}, {} out)",
            r.turns,
            r.tool_calls,
            crate::progress::input_with_cache_share(
                r.usage.input_tokens,
                r.usage.cached_input_tokens
            ),
            crate::progress::compact_tokens(r.usage.output_tokens)
        ),
        Err(e) => format!("✗ failed after {elapsed}s: {e}"),
    };
    row.finish_with_message(crate::progress::bar_message(&done));
    match progress_guard.is_some() {
        // indicatif leaves the cursor at the end of the last drawn row
        true => eprintln!(),
        false => eprintln!("{}: {done}", coder.name),
    }
    drop(progress_guard);
    eprint!("{}", change_summary(args.repo, start.as_ref()).await);

    let result = result?;
    if let Some(dir) = args.trajectory_dir {
        let written = serde_json::to_vec_pretty(&Usage::new(&coder.model, &result))
            .map_err(eyre::Report::from)
            .and_then(|json| Ok(std::fs::write(dir.join("usage.json"), json)?));
        if let Err(err) = written {
            tracing::warn!(error = %err, "failed to write usage.json");
        }
    }
    Ok(result.text)
}

/// Renders the coder's markdown report on an interactive stdout; piped stdout gets it verbatim.
pub(crate) fn print_report(report: &str) {
    use std::io::IsTerminal;
    match std::io::stdout().is_terminal() && crate::progress::color_env_allows() {
        true => termimad::MadSkin::default().print_text(report),
        false => println!("{report}"),
    }
}

async fn git(repo: &Path, args: &[&str]) -> Result<std::process::Output> {
    tokio::process::Command::new("git")
        .args(args)
        .current_dir(repo)
        .env("GIT_OPTIONAL_LOCKS", "0")
        .stdin(Stdio::null())
        .output()
        .await
        .wrap_err_with(|| format!("failed to run git {}", args.join(" ")))
}

/// `None` in a repository with no commits yet.
async fn git_head(repo: &Path) -> Result<Option<String>> {
    let output = git(repo, &["rev-parse", "--verify", "--quiet", "HEAD"]).await?;
    Ok(output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_string()))
}

async fn clean_head(repo: &Path) -> Result<Option<String>> {
    let status = git(repo, &["status", "--porcelain", "--untracked-files=normal"]).await?;
    eyre::ensure!(
        status.status.success(),
        "git status failed in {}",
        repo.display()
    );
    let dirty = String::from_utf8_lossy(&status.stdout);
    match dirty.trim_end() {
        "" => git_head(repo).await,
        listing => eyre::bail!(
            "working tree has uncommitted changes, which the coder would sweep into its commit:\n{}\ncommit or stash them, use a disposable checkout, or pass --allow-dirty",
            bounded_lines(listing)
        ),
    }
}

/// What the run left behind, on stderr: the coder works on the user's tree, so the outcome
/// matters as much after a failure as after a clean finish.
async fn change_summary(repo: &Path, start: Option<&String>) -> String {
    let end = git_head(repo).await.ok().flatten();
    let commits = match (start, &end) {
        (_, None) => Some(String::new()),
        (Some(start), Some(_)) => {
            git_lines(repo, &["log", "--oneline", &format!("{start}..HEAD")]).await
        }
        (None, Some(_)) => git_lines(repo, &["log", "--oneline", "HEAD"]).await,
    };
    let moved_back = match (start, &end) {
        (Some(start), Some(end)) if start != end => {
            !git_succeeds(repo, &["merge-base", "--is-ancestor", start, end]).await
        }
        _ => false,
    };
    let uncommitted = git_lines(repo, &["status", "--short", "--untracked-files=normal"]).await;
    let mut out = String::new();
    if let (true, Some(start), Some(end)) = (moved_back, start, &end) {
        out.push_str(&format!(
            "HEAD moved off the starting commit: {} -> {}\n",
            short(start),
            short(end)
        ));
    }
    match (commits.as_deref(), uncommitted.as_deref()) {
        (Some(""), Some("")) if !moved_back => out.push_str("no changes in the working tree\n"),
        (commits, uncommitted) => {
            for (title, section) in [("new commits", commits), ("uncommitted", uncommitted)] {
                match section {
                    Some("") => {}
                    Some(lines) => out.push_str(&format!("{title}:\n{}\n", bounded_lines(lines))),
                    None => out.push_str(&format!("{title}: unavailable (git failed)\n")),
                }
            }
        }
    }
    out
}

fn short(sha: &str) -> &str {
    &sha[..sha.len().min(12)]
}

async fn git_succeeds(repo: &Path, args: &[&str]) -> bool {
    matches!(git(repo, args).await, Ok(output) if output.status.success())
}

async fn git_lines(repo: &Path, args: &[&str]) -> Option<String> {
    let output = git(repo, args).await.ok()?;
    output.status.success().then(|| {
        String::from_utf8_lossy(&output.stdout)
            .trim_end()
            .to_string()
    })
}

fn bounded_lines(lines: &str) -> String {
    let all: Vec<&str> = lines.lines().collect();
    let shown = all
        .iter()
        .take(MAX_SUMMARY_LINES)
        .map(|line| format!("  {}", crate::progress::sanitize_line(line)))
        .collect::<Vec<_>>()
        .join("\n");
    match all.len().saturating_sub(MAX_SUMMARY_LINES) {
        0 => shown,
        more => format!("{shown}\n  … {more} more"),
    }
}

fn agent(
    config: &Config,
    reviewer: &ReviewerConfig,
    proxy_url: Option<&str>,
    context: &str,
    max_turns: usize,
) -> Result<AgentBuilder> {
    let client = build_reviewer_client(reviewer, proxy_url)?;
    let mut builder = AgentBuilder::new("coder", &reviewer.model, CODER_SYSTEM_PROMPT, client)
        .max_turns(max_turns);
    if let Some(threshold) = config.reviewer_compact_threshold(reviewer) {
        builder = builder.compact_threshold(threshold);
    }
    if let Some(max_tokens) = reviewer.max_tokens.and_then(NonZeroU64::new) {
        builder = builder.max_tokens(max_tokens);
    }
    if !context.is_empty() {
        builder = builder.project_context(context);
    }
    Ok(builder)
}

fn select_reviewer<'a>(config: &'a Config, name: Option<&str>) -> Result<&'a ReviewerConfig> {
    match name {
        None => config
            .reviewer
            .first()
            .ok_or_else(|| eyre::eyre!("config must have at least one reviewer")),
        Some(name) => config
            .reviewer
            .iter()
            .find(|reviewer| reviewer.name == name)
            .ok_or_else(|| {
                let known: Vec<&str> = config.reviewer.iter().map(|r| r.name.as_str()).collect();
                eyre::eyre!(
                    "no reviewer named '{name}'; configured: {}",
                    known.join(", ")
                )
            }),
    }
}

fn coder_tools(
    bash_log: Option<Arc<PathBuf>>,
    activity: ProgressBar,
) -> HashMap<String, Arc<dyn Tool>> {
    let tools: [Arc<dyn Tool>; 4] = [
        Arc::new(BashTool { log: bash_log }),
        Arc::new(ReadFileTool),
        Arc::new(GlobTool),
        Arc::new(GrepTool),
    ];
    tools
        .into_iter()
        .map(|inner| {
            let tool: Arc<dyn Tool> = Arc::new(Shown {
                inner,
                activity: activity.clone(),
            });
            (tool.name(), tool)
        })
        .collect()
}

/// Shows a tool call on the row under the coder's spinner while it runs.
struct Shown {
    inner: Arc<dyn Tool>,
    activity: ProgressBar,
}

impl Tool for Shown {
    fn name(&self) -> String {
        self.inner.name()
    }

    fn definition(&self) -> ToolDefinition {
        self.inner.definition()
    }

    fn call(
        &self,
        args: Value,
        work_dir: PathBuf,
    ) -> Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>> {
        let activity = self.activity.clone();
        let shown =
            crate::progress::detail_message("    ", Some(&describe_call(&self.name(), &args)));
        let call = self.inner.call(args, work_dir);
        Box::pin(async move {
            activity.set_message(shown.clone());
            let result = call.await;
            // concurrent read-only calls share the row; only the latest one clears it
            if activity.message() == shown {
                activity.set_message("");
            }
            result
        })
    }

    fn exclusive(&self) -> bool {
        self.inner.exclusive()
    }
}

/// `$ <first line> (+N lines)` for bash, so a heredoc reads as the command that writes it;
/// `name key=value …` for the rest.
fn describe_call(name: &str, args: &Value) -> String {
    match (name, args.get("command").and_then(Value::as_str)) {
        ("bash", Some(command)) => {
            let mut lines = command.trim().lines();
            let first = lines.next().unwrap_or_default();
            match lines.count() {
                0 => format!("$ {first}"),
                more => format!("$ {first} (+{more} lines)"),
            }
        }
        _ => match args.as_object() {
            Some(fields) => {
                fields
                    .iter()
                    .fold(name.to_string(), |out, (key, value)| match value.as_str() {
                        Some(text) => format!("{out} {key}={text}"),
                        None => format!("{out} {key}={value}"),
                    })
            }
            None => name.to_string(),
        },
    }
}

struct BashTool {
    log: Option<Arc<PathBuf>>,
}

impl Tool for BashTool {
    fn name(&self) -> String {
        "bash".to_string()
    }

    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: ToolName::new("bash").unwrap(),
            annotations: Default::default(),
            description: "Run a bash command in the repository root. Returns the exit code, stdout, and stderr (each clipped to 20,000 bytes: the first 8,000 and the last 12,000, with a marker in between). No stdin; killed on timeout.".to_string(),
            parameters: json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Command passed to `bash -c`"},
                    "timeout_secs": {"type": "integer", "minimum": 1, "maximum": MAX_TIMEOUT.as_secs(), "description": "Default 120"}
                },
                "required": ["command"],
                "additionalProperties": false
            }),
        }
    }

    fn call(
        &self,
        args: Value,
        work_dir: PathBuf,
    ) -> Pin<Box<dyn std::future::Future<Output = Result<String>> + Send>> {
        let log = self.log.clone();
        Box::pin(async move {
            let command = args
                .get("command")
                .and_then(Value::as_str)
                .ok_or_else(|| eyre::eyre!("missing command"))?
                .to_string();
            let timeout = match args.get("timeout_secs").and_then(Value::as_u64) {
                Some(secs) => Duration::from_secs(secs).min(MAX_TIMEOUT),
                None => DEFAULT_TIMEOUT,
            };
            let result = run_bash(&command, &work_dir, timeout).await;
            if let Some(log) = log {
                append_bash_log(&log, &command, &result).await;
            }
            result
        })
    }

    fn exclusive(&self) -> bool {
        true
    }
}

async fn append_bash_log(log: &Path, command: &str, result: &Result<String>) {
    let entry = match result {
        Ok(output) => json!({"ts_unix_ms": now_unix_ms(), "command": command, "output": output}),
        Err(err) => {
            json!({"ts_unix_ms": now_unix_ms(), "command": command, "error": format!("{err:#}")})
        }
    };
    let mut line = entry.to_string();
    line.push('\n');
    let written = async {
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(log)
            .await?;
        file.write_all(line.as_bytes()).await?;
        file.flush().await
    };
    if let Err(err) = written.await {
        tracing::warn!(error = %err, "failed to write bash log");
    }
}

async fn run_bash(command: &str, work_dir: &Path, timeout: Duration) -> Result<String> {
    let mut cmd = tokio::process::Command::new("bash");
    cmd.arg("-c")
        .arg(command)
        .current_dir(work_dir)
        .env_clear()
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);
    for key in ENV_ALLOWLIST {
        if let Ok(value) = std::env::var(key) {
            cmd.env(key, value);
        }
    }
    #[cfg(unix)]
    cmd.process_group(0);
    let mut child = cmd.spawn().wrap_err("failed to spawn bash")?;
    // kills the group on every exit: timeout, a dropped run (Ctrl-C), and leftover background
    // jobs of a command that already finished
    let group = GroupKill(child.id());
    let stdout = child.stdout.take().expect("stdout is piped");
    let stderr = child.stderr.take().expect("stderr is piped");
    // drain both pipes while the command runs, keeping only the clipped head and tail, so a
    // runaway command can't exhaust memory before the timeout fires
    let finished = async {
        // a background job still holds the pipes after bash exits; killing the group closes them
        let exited = async {
            let status = child.wait().await;
            group.kill();
            status
        };
        let (stdout, stderr, status) = tokio::join!(drain(stdout), drain(stderr), exited);
        Ok::<_, std::io::Error>((stdout?, stderr?, status?))
    };
    match tokio::time::timeout(timeout, finished).await {
        Ok(output) => {
            let (stdout, stderr, status) = output.wrap_err("failed to wait for bash")?;
            let code = match status.code() {
                Some(code) => code.to_string(),
                None => "killed by signal".to_string(),
            };
            Ok(format!(
                "exit code: {code}\n--- stdout ---\n{}\n--- stderr ---\n{}",
                stdout.render(),
                stderr.render()
            ))
        }
        Err(_) => {
            eyre::bail!(
                "command timed out after {}s and was killed",
                timeout.as_secs()
            )
        }
    }
}

struct GroupKill(Option<u32>);

impl GroupKill {
    fn kill(&self) {
        #[cfg(unix)]
        if let Some(pid) = self.0.and_then(|pid| i32::try_from(pid).ok()) {
            // SAFETY: plain syscall on the process group the spawned bash leads
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
        }
        #[cfg(not(unix))]
        let _ = self.0;
    }
}

impl Drop for GroupKill {
    fn drop(&mut self) {
        self.kill();
    }
}

async fn drain(mut reader: impl AsyncRead + Unpin) -> std::io::Result<Clipped> {
    let mut clipped = Clipped::default();
    let mut buf = [0u8; 8192];
    loop {
        match reader.read(&mut buf).await? {
            0 => return Ok(clipped),
            n => clipped.push(&buf[..n]),
        }
    }
}

/// A stream's first and last bytes, plus how many there were. Each side keeps a few bytes of
/// slack so a char straddling the cut is still whole when rendering trims to a boundary.
#[derive(Default)]
struct Clipped {
    head: Vec<u8>,
    tail: VecDeque<u8>,
    total: usize,
}

const TAIL_STREAM_BYTES: usize = MAX_STREAM_BYTES - HEAD_STREAM_BYTES;
const UTF8_SLACK: usize = 3;

impl Clipped {
    fn push(&mut self, mut bytes: &[u8]) {
        self.total += bytes.len();
        let room = (HEAD_STREAM_BYTES + UTF8_SLACK).saturating_sub(self.head.len());
        let (head, rest) = bytes.split_at(room.min(bytes.len()));
        self.head.extend_from_slice(head);
        bytes = rest;
        self.tail.extend(bytes);
        let excess = self
            .tail
            .len()
            .saturating_sub(TAIL_STREAM_BYTES + UTF8_SLACK);
        self.tail.drain(..excess);
    }

    fn render(&self) -> String {
        if self.total <= MAX_STREAM_BYTES {
            let mut bytes = self.head.clone();
            bytes.extend(&self.tail);
            return String::from_utf8_lossy(&bytes).into_owned();
        }
        let head = String::from_utf8_lossy(&self.head);
        let head = &head[..head.floor_char_boundary(HEAD_STREAM_BYTES)];
        let tail =
            String::from_utf8_lossy(&self.tail.iter().copied().collect::<Vec<u8>>()).into_owned();
        let tail = &tail[tail.ceil_char_boundary(tail.len().saturating_sub(TAIL_STREAM_BYTES))..];
        format!(
            "{head}\n... {} bytes omitted ...\n{tail}",
            self.total - head.len() - tail.len()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn bash_reports_nonzero_exit_as_output() {
        let dir = tempfile::tempdir().unwrap();
        let out = run_bash(
            "echo hi; echo oops >&2; exit 3",
            dir.path(),
            DEFAULT_TIMEOUT,
        )
        .await
        .unwrap();
        assert_eq!(
            out,
            "exit code: 3\n--- stdout ---\nhi\n\n--- stderr ---\noops\n"
        );
    }

    #[tokio::test]
    async fn bash_timeout_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let started = std::time::Instant::now();
        let err = run_bash("sleep 30", dir.path(), Duration::from_millis(200)).await;
        assert!(err.is_err());
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[tokio::test]
    async fn bash_log_records_command_and_output() {
        let dir = tempfile::tempdir().unwrap();
        let log = Arc::new(dir.path().join("bash.jsonl"));
        let tool = BashTool {
            log: Some(Arc::clone(&log)),
        };
        tool.call(json!({"command": "echo hi"}), dir.path().to_path_buf())
            .await
            .unwrap();
        let line: Value =
            serde_json::from_str(std::fs::read_to_string(log.as_ref()).unwrap().trim()).unwrap();
        assert_eq!(line["command"], "echo hi");
        assert_eq!(
            line["output"],
            "exit code: 0\n--- stdout ---\nhi\n\n--- stderr ---\n"
        );
    }

    fn repo_with_commit() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for args in [
            &["init", "--quiet"][..],
            &[
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "--quiet",
                "--allow-empty",
                "-m",
                "base",
            ],
        ] {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(dir.path())
                .status()
                .unwrap();
            assert!(status.success());
        }
        dir
    }

    #[tokio::test]
    async fn dirty_tree_is_refused_with_the_listing() {
        let dir = repo_with_commit();
        assert!(clean_head(dir.path()).await.unwrap().is_some());
        std::fs::write(dir.path().join("wip.txt"), "x").unwrap();
        let err = clean_head(dir.path()).await.unwrap_err().to_string();
        assert!(err.contains("?? wip.txt"), "{err}");
    }

    #[tokio::test]
    async fn change_summary_lists_new_commits_and_leftovers() {
        let dir = repo_with_commit();
        let start = git_head(dir.path()).await.unwrap();
        assert_eq!(
            change_summary(dir.path(), start.as_ref()).await,
            "no changes in the working tree\n"
        );
        let status = std::process::Command::new("git")
            .args([
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "--quiet",
                "--allow-empty",
                "-m",
                "coder change",
            ])
            .current_dir(dir.path())
            .status()
            .unwrap();
        assert!(status.success());
        std::fs::write(dir.path().join("left.txt"), "x").unwrap();
        let summary = change_summary(dir.path(), start.as_ref()).await;
        let lines: Vec<&str> = summary.lines().collect();
        assert_eq!(lines[0], "new commits:");
        assert!(lines[1].ends_with(" coder change"), "{summary}");
        assert_eq!(&lines[2..], ["uncommitted:", "  ?? left.txt"]);
    }

    #[tokio::test]
    async fn change_summary_handles_unborn_and_rewound_heads() {
        let unborn = tempfile::tempdir().unwrap();
        let status = std::process::Command::new("git")
            .args(["init", "--quiet"])
            .current_dir(unborn.path())
            .status()
            .unwrap();
        assert!(status.success());
        assert_eq!(
            change_summary(unborn.path(), None).await,
            "no changes in the working tree\n"
        );

        let dir = repo_with_commit();
        let base = git_head(dir.path()).await.unwrap().unwrap();
        let git = |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(["-c", "user.name=t", "-c", "user.email=t@t"])
                .args(args)
                .current_dir(dir.path())
                .status()
                .unwrap();
            assert!(status.success());
        };
        git(&["commit", "--quiet", "--allow-empty", "-m", "second"]);
        let start = git_head(dir.path()).await.unwrap();
        git(&["reset", "--quiet", "--hard", &base]);
        assert_eq!(
            change_summary(dir.path(), start.as_ref()).await,
            format!(
                "HEAD moved off the starting commit: {} -> {}\n",
                short(start.as_deref().unwrap()),
                short(&base)
            )
        );
    }

    #[test]
    fn bounded_lines_reports_the_overflow() {
        let lines = (0..MAX_SUMMARY_LINES + 3)
            .map(|i| i.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        let out = bounded_lines(&lines);
        assert_eq!(out.lines().count(), MAX_SUMMARY_LINES + 1);
        assert_eq!(out.lines().last(), Some("  … 3 more"));
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn bash_group_is_killed_when_the_call_returns() {
        let dir = tempfile::tempdir().unwrap();
        let started = std::time::Instant::now();
        let out = run_bash("sleep 30 & echo $!", dir.path(), DEFAULT_TIMEOUT)
            .await
            .unwrap();
        assert!(started.elapsed() < Duration::from_secs(5));
        let pid: i32 = out.lines().nth(2).unwrap().trim().parse().unwrap();
        std::thread::sleep(Duration::from_millis(100));
        // SAFETY: signal 0 only probes for existence
        assert_eq!(unsafe { libc::kill(pid, 0) }, -1, "background job survived");
    }

    #[test]
    fn calls_are_described_by_their_arguments() {
        assert_eq!(
            describe_call(
                "bash",
                &json!({"command": "cat > a.py <<'EOF'\nx = 1\nEOF\n"})
            ),
            "$ cat > a.py <<'EOF' (+2 lines)"
        );
        assert_eq!(
            describe_call(
                "bash",
                &json!({"command": "cargo test", "timeout_secs": 300})
            ),
            "$ cargo test"
        );
        assert_eq!(
            describe_call("read_file", &json!({"path": "src/x.rs", "start_line": 10})),
            "read_file path=src/x.rs start_line=10"
        );
    }

    fn clip(bytes: &[u8]) -> String {
        let mut clipped = Clipped::default();
        for chunk in bytes.chunks(7) {
            clipped.push(chunk);
        }
        clipped.render()
    }

    #[test]
    fn clip_keeps_head_and_tail_on_char_boundaries() {
        let head = format!("{}é", "a".repeat(HEAD_STREAM_BYTES - 1));
        let tail_len = MAX_STREAM_BYTES - HEAD_STREAM_BYTES;
        let tail = format!("é{}", "c".repeat(tail_len - 1));
        let text = format!("{head}{}{tail}", "b".repeat(1000));
        let out = clip(text.as_bytes());
        let omitted = text.len() - (HEAD_STREAM_BYTES - 1) - (tail_len - 1);
        assert_eq!(
            out,
            format!(
                "{}\n... {omitted} bytes omitted ...\n{}",
                "a".repeat(HEAD_STREAM_BYTES - 1),
                "c".repeat(tail_len - 1)
            )
        );
    }

    #[tokio::test]
    async fn bash_clips_large_output_while_streaming() {
        let dir = tempfile::tempdir().unwrap();
        let out = run_bash("yes | head -c 5000000", dir.path(), DEFAULT_TIMEOUT)
            .await
            .unwrap();
        assert!(out.len() < MAX_STREAM_BYTES + 200);
        assert!(out.contains(&format!(
            "... {} bytes omitted ...",
            5_000_000 - MAX_STREAM_BYTES
        )));
    }

    #[test]
    fn clip_leaves_short_output_untouched() {
        let text = "x".repeat(MAX_STREAM_BYTES);
        assert_eq!(clip(text.as_bytes()), text);
    }
}
