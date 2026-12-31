use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use tempfile::TempDir;

struct Fixture {
    _temp: TempDir,
    home: PathBuf,
    repo: PathBuf,
    explicit: PathBuf,
    global: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let repo = temp.path().join("repo");
        let explicit = temp.path().join("explicit.toml");
        let global = home.join(".nitpicker/config.toml");
        fs::create_dir_all(global.parent().unwrap()).unwrap();
        fs::create_dir(&repo).unwrap();
        let fixture = Self {
            _temp: temp,
            home,
            repo,
            explicit,
            global,
        };
        let output = fixture
            .command("git")
            .args(["init", "--quiet"])
            .output()
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        fixture
    }

    fn command(&self, program: &str) -> Command {
        let mut command = Command::new(program);
        command
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", &self.home)
            .env("USERPROFILE", &self.home)
            .env("XDG_CONFIG_HOME", &self.home)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .current_dir(&self.repo);
        command
    }

    fn error(&self, explicit: Option<&Path>) -> String {
        let mut command = self.command(env!("CARGO_BIN_EXE_nitpicker"));
        command.arg("--repo").arg(&self.repo);
        if let Some(path) = explicit {
            command.arg("--config").arg(path);
        }
        let output = command.output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        String::from_utf8(output.stderr).unwrap()
    }
}

// Unknown presets identify the selected file after structural validation, before credentials
// or any provider request. Every route requires a synthetic key absent from the child environment.
fn config(source: &str) -> String {
    format!(
        r#"[defaults]
presets = ["source-{source}"]
[aggregator]
provider = "openai"
model = "unused"
api_key_env = "NITPICKER_CONFIG_TEST_KEY"
[[reviewer]]
name = "unused"
provider = "openai"
model = "unused"
api_key_env = "NITPICKER_CONFIG_TEST_KEY"
"#
    )
}

#[test]
fn config_precedence_is_explicit_then_repo_then_global_without_credentials() {
    let fixture = Fixture::new();
    let repo_config = fixture.repo.join("nitpicker.toml");
    fs::write(&fixture.explicit, config("explicit")).unwrap();
    fs::write(&repo_config, config("repo")).unwrap();
    fs::write(&fixture.global, config("global")).unwrap();

    for (explicit, source) in [
        (Some(fixture.explicit.as_path()), "explicit"),
        (None, "repo"),
    ] {
        let error = fixture.error(explicit);
        assert!(
            error.contains(&format!("unknown preset \"source-{source}\"")),
            "{error}"
        );
        assert!(!error.contains("NITPICKER_CONFIG_TEST_KEY"), "{error}");
    }
    fs::remove_file(repo_config).unwrap();
    let error = fixture.error(None);
    assert!(
        error.contains("unknown preset \"source-global\""),
        "{error}"
    );
}

#[test]
fn missing_explicit_config_does_not_fall_back() {
    let fixture = Fixture::new();
    fs::write(fixture.repo.join("nitpicker.toml"), config("repo")).unwrap();
    fs::write(&fixture.global, config("global")).unwrap();

    let error = fixture.error(Some(&fixture.explicit));
    assert!(error.contains("failed to read config"), "{error}");
    assert!(error.contains("explicit.toml"), "{error}");
}

#[test]
fn broken_config_at_any_source_fails_before_fallback_presets_and_credentials() {
    let fixture = Fixture::new();
    let repo_config = fixture.repo.join("nitpicker.toml");
    let invalid = format!("{}max_tokens = 0\n", config("invalid-structure"));
    let sources = [&fixture.explicit, &repo_config, &fixture.global];
    for path in sources {
        fs::write(path, config("valid")).unwrap();
    }
    // Sources are in precedence order: while one is broken, every later one is still valid.
    for path in sources {
        let explicit = (path == &fixture.explicit).then_some(path.as_path());
        for (content, expected) in [
            ("[malformed", "invalid config"),
            (invalid.as_str(), "max_tokens"),
        ] {
            fs::write(path, content).unwrap();
            let error = fixture.error(explicit);
            assert!(error.contains(expected), "{path:?}: {error}");
            for later_stage in [
                "no config found",
                "unknown preset",
                "NITPICKER_CONFIG_TEST_KEY",
            ] {
                assert!(!error.contains(later_stage), "{path:?}: {error}");
            }
        }
        fs::remove_file(path).unwrap();
    }
    let error = fixture.error(None);
    assert!(error.contains("no config found"), "{error}");
}

#[test]
fn commands_reject_inapplicable_flags_before_loading_config() {
    let fixture = Fixture::new();
    fs::write(fixture.repo.join("nitpicker.toml"), "[malformed").unwrap();
    let cases: &[(&[&str], &str)] = &[
        (
            &["--preset", "security", "ask", "topic"],
            "--preset applies to review modes only",
        ),
        (
            &["--preset", "security", "init"],
            "--preset applies to review modes only",
        ),
        (
            &["--preset", "security", "reflect"],
            "--preset applies to review modes only",
        ),
        (
            &["init", "--fallback"],
            "--fallback applies to review and ask modes only",
        ),
        (
            &["reflect", "--fallback"],
            "--fallback applies to review and ask modes only",
        ),
        (
            &["init", "--config", "missing.toml"],
            "--config has no effect on init",
        ),
    ];
    for (args, expected) in cases {
        let output = fixture
            .command(env!("CARGO_BIN_EXE_nitpicker"))
            .args(*args)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1), "{args:?}: {output:?}");
        assert!(output.stdout.is_empty(), "{args:?}: {output:?}");
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(error.contains(expected), "{args:?}: {error}");
    }
}

#[test]
fn init_selects_only_usable_credentials_and_ignores_blank_free_keys() {
    let fixture = Fixture::new();
    let applications = fixture.home.join(".local/share/applications");
    fs::create_dir_all(&applications).unwrap();
    fs::write(
        applications.join("lm-studio.desktop"),
        "[Desktop Entry]\nName=LM Studio\n",
    )
    .unwrap();
    let opencode = fixture.home.join("opencode");
    fs::create_dir(&opencode).unwrap();
    fs::write(
        opencode.join("auth.json"),
        r#"{
            "opencode-go": {"type":"api","key":"synthetic-saved-key"},
            "openrouter": {"type":"api","key":"synthetic-saved-key"}
        }"#,
    )
    .unwrap();
    let output = fixture
        .command(env!("CARGO_BIN_EXE_nitpicker"))
        .args(["init", "--free"])
        .env("XDG_DATA_HOME", &fixture.home)
        .env("GEMINI_API_KEY", "")
        .env("GOOGLE_AI_API_KEY", "synthetic-env-key")
        .env("OPENROUTER_API_KEY", "  ")
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let exports = stdout
        .lines()
        .filter_map(|line| {
            let mut words = line.split_whitespace();
            match words.next()? {
                "export" => words.next()?.split_once('=').map(|(key, _)| key),
                _ => None,
            }
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(
        exports,
        BTreeSet::from(["OPENCODE_API_KEY", "OPENROUTER_API_KEY"])
    );
    let generated = fs::read_to_string(fixture.repo.join("nitpicker.toml")).unwrap();
    let config: nitpicker_agent::config::Config = toml::from_str(&generated).unwrap();
    assert_eq!(
        config.aggregator.api_key_env.as_deref(),
        Some("GOOGLE_AI_API_KEY")
    );
    assert!(!config.default_debate());
    assert!(!config.default_fallback());
    assert_eq!(config.reviewer.len(), 1);
    assert!(matches!(
        config.reviewer[0].provider,
        nitpicker_agent::config::ProviderType::Gemini
    ));
}

#[test]
fn init_uses_the_repo_flag_before_or_after_the_subcommand() {
    let fixture = Fixture::new();
    fs::write(fixture.repo.join("nitpicker.toml"), "existing config").unwrap();
    for before in [true, false] {
        let mut command = fixture.command(env!("CARGO_BIN_EXE_nitpicker"));
        command.current_dir(&fixture.home);
        if before {
            command.arg("--repo").arg(&fixture.repo).arg("init");
        } else {
            command.arg("init").arg("--repo").arg(&fixture.repo);
        }
        let output = command.output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        let error = String::from_utf8(output.stderr).unwrap();
        assert!(
            error.contains(&format!(
                "{} already exists",
                fixture.repo.join("nitpicker.toml").display()
            )),
            "{error}"
        );
        assert!(!fixture.home.join("nitpicker.toml").exists());
    }
}
