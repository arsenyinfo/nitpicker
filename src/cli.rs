use crate::pr;
use clap::{Args as ClapArgs, Parser, Subcommand};
use std::path::PathBuf;

// Flags shared across the default review mode and the subcommands. Declared once here and
// marked `global`, so they are accepted before or after a subcommand and always land in
// `Args.common` — per-subcommand copies would be independent namespaces, and a flag parsed
// into the copy an arm doesn't read would be silently dropped.
#[derive(Debug, ClapArgs)]
pub(crate) struct CommonArgs {
    #[arg(long, global = true, default_value = ".")]
    pub(crate) repo: PathBuf,

    #[arg(long, global = true)]
    pub(crate) config: Option<PathBuf>,

    #[arg(long, short, global = true)]
    pub(crate) verbose: bool,

    /// Try the next configured reviewer when the selected model fails
    #[arg(long, global = true)]
    pub(crate) fallback: bool,
}

// `--context-file`, kept out of the global `CommonArgs` deliberately: clap propagates a global
// arg by keeping one winning occurrence list (the subcommand's), so a repeatable flag split
// around the subcommand would silently drop the root's values. Instead this struct is flattened
// at the root and into `ask`/`pr`, and the two vectors are concatenated root-first (= the
// command-line order) at each use site.
#[derive(Debug, ClapArgs)]
pub(crate) struct ContextFileArgs {
    /// Read a file into the prompt verbatim; repeatable. Unlike the agents' own tools, this is not
    /// confined to the repo, so it can carry design notes or working docs that live outside it.
    #[arg(long = "context-file", value_name = "PATH")]
    pub(crate) context_file: Vec<PathBuf>,
}

pub(crate) fn merged_context_files(root: &ContextFileArgs, sub: &ContextFileArgs) -> Vec<PathBuf> {
    root.context_file
        .iter()
        .chain(&sub.context_file)
        .cloned()
        .collect()
}

// `--preset`, shaped exactly like `ContextFileArgs` and for the same reason: a repeatable
// flag must not be `global` (clap would keep only the subcommand's occurrence list), so it
// is flattened at the root and into `pr`, and merged root-first at each use site.
#[derive(Debug, ClapArgs)]
pub(crate) struct PresetArgs {
    /// Review preset(s) to run — repeatable and comma-separated (e.g. --preset security,ml-rigor).
    /// Replaces the configured `[defaults].presets` list for this run.
    #[arg(long = "preset", value_name = "NAME", value_delimiter = ',')]
    pub(crate) preset: Vec<String>,
}

pub(crate) fn merged_presets(root: &PresetArgs, sub: &PresetArgs) -> Vec<String> {
    root.preset.iter().chain(&sub.preset).cloned().collect()
}

#[derive(Debug, Parser)]
#[command(name = "nitpicker")]
pub(crate) struct Args {
    #[command(subcommand)]
    pub(crate) command: Option<Command>,

    #[command(flatten)]
    pub(crate) common: CommonArgs,

    #[command(flatten)]
    pub(crate) context: ContextFileArgs,

    #[command(flatten)]
    pub(crate) presets: PresetArgs,

    #[arg(
        long,
        help = "Additional review instructions appended to the diff context (use `ask` for fully custom prompts)"
    )]
    pub(crate) prompt: Option<String>,

    /// Git ref to diff against instead of the auto-detected default branch
    /// (e.g. HEAD~1, origin/feat/foo, or HEAD for uncommitted changes only)
    #[arg(long, value_name = "REF", conflicts_with = "analyze")]
    pub(crate) base: Option<String>,

    /// Analyze existing code instead of reviewing changes
    #[arg(long, value_name = "PATH", num_args = 0..=1, default_missing_value = "")]
    pub(crate) analyze: Option<PathBuf>,

    /// Disable actor-critic debate and use parallel aggregation instead
    #[arg(long)]
    pub(crate) no_debate: bool,

    /// Mix all reviewer models into a shared pool; each LLM call picks one at random
    #[arg(long)]
    pub(crate) alloy: bool,

    /// Maximum debate rounds (default 5)
    #[arg(long)]
    pub(crate) rounds: Option<usize>,

    /// Maximum tool-use turns per agent or debate turn
    #[arg(long, value_parser = parse_positive_usize)]
    pub(crate) max_turns: Option<usize>,
}

pub(crate) const DEFAULT_ROUNDS: usize = 5;

/// Root flags that `command` would silently discard: they configure the default review mode,
/// and subcommands either have their own copy after the subcommand name or no such knob.
pub(crate) fn ignored_root_flags(args: &Args) -> Vec<&'static str> {
    let honors_max_turns = matches!(args.command, Some(Command::Build { .. }));
    let honors_context_files = matches!(
        args.command,
        Some(Command::Ask { .. } | Command::Pr(_) | Command::Build { .. })
    );
    match args.command {
        None => Vec::new(),
        Some(_) => [
            ("--prompt", args.prompt.is_some()),
            ("--base", args.base.is_some()),
            ("--analyze", args.analyze.is_some()),
            ("--no-debate", args.no_debate),
            ("--alloy", args.alloy),
            ("--rounds", args.rounds.is_some()),
            ("--max-turns", args.max_turns.is_some() && !honors_max_turns),
            (
                "--context-file",
                !args.context.context_file.is_empty() && !honors_context_files,
            ),
        ]
        .into_iter()
        .filter_map(|(flag, set)| set.then_some(flag))
        .collect(),
    }
}

#[derive(Debug, Subcommand)]
pub(crate) enum Command {
    /// Generate a nitpicker config template
    Init {
        /// Write to ~/.nitpicker/config.toml instead of <repo>/nitpicker.toml
        #[arg(long)]
        global: bool,

        /// Prefer OpenRouter experimental free models in the generated config
        #[arg(long)]
        free: bool,
    },
    /// Ask multiple LLM agents a free-form question about the codebase
    Ask {
        #[command(flatten)]
        context: ContextFileArgs,
        /// Question or topic to discuss
        topic: String,
        /// Disable actor-critic debate and use parallel aggregation instead
        #[arg(long)]
        no_debate: bool,
        /// Mix all reviewer models into a shared pool; each LLM call picks one at random
        #[arg(long)]
        alloy: bool,
        /// Maximum debate rounds
        #[arg(long, default_value = "5")]
        rounds: usize,
        /// Maximum tool-use turns per agent or debate turn
        #[arg(long, value_parser = parse_positive_usize)]
        max_turns: Option<usize>,
    },
    /// Experimental: let the first (or named) reviewer model implement a task with a bash tool.
    /// No sandbox: commands run as you, in --repo; use a disposable checkout
    #[command(
        after_help = "Examples:\n  nitpicker --repo /tmp/scratch build \"add a --base flag to the diff command\"\n  nitpicker build --coder grok --context-file ../design.md \"implement the design\""
    )]
    Build {
        #[command(flatten)]
        context: ContextFileArgs,
        /// What to implement
        task: String,
        /// Start even when the working tree has uncommitted changes (the coder commits with
        /// `git add -A`, so they would land in its commit)
        #[arg(long)]
        allow_dirty: bool,
        /// Reviewer name from the config to use as the coder (default: the first reviewer)
        #[arg(long)]
        coder: Option<String>,
        /// Write a bash command/output log and token usage to this directory
        #[arg(long, value_name = "DIR")]
        trajectory_dir: Option<PathBuf>,
        /// Maximum tool-use turns (default 200)
        #[arg(long, value_parser = parse_positive_usize)]
        max_turns: Option<usize>,
    },
    /// Review a GitHub PR (current branch's PR or a remote PR by URL)
    Pr(pr::PrArgs),
    /// Reflect on past nitpicker sessions to identify patterns and friction points
    Reflect {
        /// Directory containing sessions (default: ~/.nitpicker/sessions)
        #[arg(long)]
        sessions_dir: Option<PathBuf>,
        /// Number of most recent sessions to analyze
        #[arg(long, default_value = "20")]
        n: usize,
        /// Write formatted session dossiers to this directory and print their paths, skipping
        /// the LLM stages (no config needed)
        #[arg(long, value_name = "DIR")]
        dump: Option<PathBuf>,
    },
}

impl Command {
    pub(crate) fn name(&self) -> &'static str {
        match self {
            Command::Init { .. } => "init",
            Command::Ask { .. } => "ask",
            Command::Pr(_) => "pr",
            Command::Reflect { .. } => "reflect",
            Command::Build { .. } => "build",
        }
    }
}

pub(crate) fn parse_positive_usize(value: &str) -> Result<usize, String> {
    let parsed = value
        .parse::<usize>()
        .map_err(|_| format!("invalid positive integer: {value}"))?;

    if parsed == 0 {
        return Err("value must be greater than 0".to_string());
    }

    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::CommandFactory;

    #[test]
    fn cli_definition_is_valid() {
        Args::command().debug_assert();
    }

    fn try_parse(argv: &str) -> Result<Args, clap::Error> {
        Args::try_parse_from(argv.split_whitespace())
    }

    fn parse(argv: &str) -> Args {
        try_parse(argv).expect("argv parses")
    }

    #[test]
    fn context_files_merge_in_cli_order_for_ask_pr_and_build() {
        for command in ["ask topic", "pr", "build topic"] {
            let args = parse(&format!(
                "nitpicker --context-file /a {command} --context-file /b"
            ));
            let context = match args.command.as_ref().unwrap() {
                Command::Ask { context, .. } | Command::Build { context, .. } => context,
                Command::Pr(pr) => &pr.context,
                other => panic!("unexpected command: {other:?}"),
            };
            assert_eq!(
                merged_context_files(&args.context, context),
                [PathBuf::from("/a"), PathBuf::from("/b")],
                "{command}"
            );
        }
    }

    #[test]
    fn global_scalars_land_in_common_from_either_side_of_the_subcommand() {
        for argv in [
            "nitpicker -v --repo /x ask topic",
            "nitpicker ask topic --repo /x -v",
        ] {
            let args = parse(argv);
            assert!(args.common.verbose, "{argv}");
            assert_eq!(args.common.repo, PathBuf::from("/x"), "{argv}");
        }

        let args = parse("nitpicker pr --repo /x --config /c.toml");
        assert!(!args.common.verbose);
        assert_eq!(args.common.repo, PathBuf::from("/x"));
        assert_eq!(args.common.config, Some(PathBuf::from("/c.toml")));

        assert!(parse("nitpicker --fallback ask topic").common.fallback);
        assert!(parse("nitpicker pr --fallback").common.fallback);
    }

    #[test]
    fn subcommands_reject_context_files_and_presets_they_do_not_use() {
        for argv in [
            "nitpicker reflect --context-file /a",
            "nitpicker init --context-file /a",
            "nitpicker ask topic --preset security",
            "nitpicker reflect --preset security",
            "nitpicker init --preset security",
        ] {
            assert!(try_parse(argv).is_err(), "{argv}");
        }
    }

    /// Repeated flags append, commas split within one occurrence, and values split around
    /// the subcommand merge root-first (= command-line order) — same contract as
    /// `--context-file`, and the reason `--preset` is not a clap `global`.
    #[test]
    fn presets_split_around_the_subcommand_merge_in_cli_order_with_commas_expanded() {
        let args =
            parse("nitpicker --preset security,ml-rigor --preset performance pr --preset tone");
        let Some(Command::Pr(pr)) = args.command else {
            panic!("expected pr subcommand");
        };
        assert_eq!(
            merged_presets(&args.presets, &pr.presets),
            ["security", "ml-rigor", "performance", "tone"]
        );
    }

    #[test]
    fn root_review_flags_before_a_subcommand_are_reported_not_dropped() {
        let cases: [(&str, &[&str]); 5] = [
            (
                "nitpicker --alloy --rounds 3 build x",
                &["--alloy", "--rounds"],
            ),
            ("nitpicker --max-turns 4 --context-file a build x", &[]),
            (
                "nitpicker --max-turns 4 --prompt p ask x",
                &["--prompt", "--max-turns"],
            ),
            ("nitpicker --context-file a reflect", &["--context-file"]),
            (
                "nitpicker --alloy --no-debate --rounds 2 --max-turns 3",
                &[],
            ),
        ];
        for (argv, ignored) in cases {
            assert_eq!(ignored_root_flags(&parse(argv)), ignored, "{argv}");
        }
    }

    #[test]
    fn execution_flags_keep_root_and_subcommand_namespaces() {
        let flags = |command| match command {
            Command::Ask {
                no_debate,
                alloy,
                rounds,
                max_turns,
                ..
            } => (no_debate, alloy, rounds, max_turns),
            Command::Pr(pr) => (pr.no_debate, pr.alloy, pr.rounds, pr.max_turns),
            _ => unreachable!(),
        };
        for subcommand in ["ask topic", "pr"] {
            let args = parse(&format!(
                "nitpicker --no-debate --alloy --rounds 9 --max-turns 7 {subcommand}"
            ));
            assert!(args.no_debate && args.alloy);
            assert_eq!((args.rounds, args.max_turns), (Some(9), Some(7)));
            let (no_debate, alloy, rounds, turns) = flags(args.command.unwrap());
            assert_eq!((no_debate, alloy, rounds, turns), (false, false, 5, None));

            let args = parse(&format!(
                "nitpicker {subcommand} --no-debate --alloy --rounds 3 --max-turns 2"
            ));
            assert_eq!(
                (args.no_debate, args.alloy, args.rounds, args.max_turns),
                (false, false, None, None)
            );
            let values = flags(args.command.unwrap());
            assert_eq!(values, (true, true, 3, Some(2)));
        }
        for prefix in ["nitpicker", "nitpicker ask topic", "nitpicker pr"] {
            for value in ["0", "-1", "bad"] {
                let argv = format!("{prefix} --max-turns {value}");
                assert!(try_parse(&argv).is_err(), "{argv}");
            }
        }
    }

    #[test]
    fn base_flag_applies_to_default_review_only() {
        let args = parse("nitpicker --base HEAD~1 --prompt check");
        assert_eq!(args.base.as_deref(), Some("HEAD~1"));
        assert!(ignored_root_flags(&args).is_empty());

        assert!(try_parse("nitpicker --base main --analyze").is_err());
        for argv in ["nitpicker --base main ask x", "nitpicker --base main pr"] {
            assert_eq!(ignored_root_flags(&parse(argv)), ["--base"], "{argv}");
        }
    }
}
