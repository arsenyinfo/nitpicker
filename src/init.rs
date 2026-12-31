use crate::detect;
use eyre::Result;
use nitpicker_agent::config;
use std::path::{Path, PathBuf};

pub(crate) async fn run_init(path: PathBuf, prefer_free: bool) -> eyre::Result<()> {
    println!("Detecting available providers...\n");
    let detected = detect::detect_all().await;
    let prioritized = prioritize_init_detected(&detected, prefer_free);

    if prioritized.is_empty() {
        print_init_hints(&detected);
        eyre::bail!(
            "no usable providers detected — set at least one of: \
             ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY, \
             OPENCODE_API_KEY (Go), OPENROUTER_API_KEY, KIMI_API_KEY, ZAI_API_KEY, MINIMAX_API_KEY, MISTRAL_API_KEY, \
             DATABRICKS_TOKEN (with DATABRICKS_HOST or ~/.databrickscfg)"
        );
    }

    println!("Detected providers:");
    for d in &prioritized {
        let key_info = match d.api_key_env {
            Some(env) => env.to_string(),
            None => d.auth.unwrap_or("api_key").to_string(),
        };
        println!("  ✓ {} ({}) via {}", d.name, key_info, d.source);
    }

    let use_openrouter_free = prefer_free && prioritized[0].name == "openrouter";
    if prefer_free && !use_openrouter_free {
        println!(
            "\nWarning: `--free` prefers OpenRouter free models, but OPENROUTER_API_KEY is not set; using the normal provider order."
        );
    }

    let config = build_init_config(&prioritized, use_openrouter_free);
    let mut toml_str = toml::to_string_pretty(&config)
        .map_err(|e| eyre::eyre!("failed to serialize config: {e}"))?;

    let active_names: std::collections::HashSet<&str> = config
        .reviewer
        .iter()
        .map(|r| r.name.as_str())
        .chain(std::iter::once(prioritized[0].name))
        .collect();
    let extras: Vec<&detect::Detected> = detected
        .iter()
        .filter(|d| !active_names.contains(d.name))
        .collect();
    if !extras.is_empty() {
        toml_str.push_str("\n# Other detected providers — uncomment to add as a reviewer:\n");
        for d in extras {
            toml_str.push('\n');
            toml_str.push_str(&format_commented_reviewer(d)?);
            toml_str.push('\n');
        }
    }

    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(&path, &toml_str)?;
    println!("\nCreated {}", path.display());

    print_init_hints(&detected);
    Ok(())
}

fn format_commented_reviewer(d: &detect::Detected) -> Result<String> {
    // Local servers supply arbitrary model names. TOML can render a value on several
    // physical lines, each of which must stay inert until explicitly uncommented.
    let mut comment = String::from("# [[reviewer]]");
    let mut key_end = None;
    for line in toml::to_string(&make_reviewer(d, false))?.lines() {
        comment.push_str("\n# ");
        comment.push_str(line);
        // The real key follows the model, which may itself contain a key-looking line.
        if line.starts_with("api_key_env = ") {
            key_end = Some(comment.len());
        }
    }
    if d.local_server
        && d.api_key_env.is_some()
        && let Some(end) = key_end
    {
        comment.insert_str(end, "  # set to any non-empty value");
    }
    Ok(comment)
}

fn build_init_config(
    detected: &[&detect::Detected],
    prefer_openrouter_free: bool,
) -> config::Config {
    // aggregator: highest priority (list is already sorted)
    let agg = detected[0];
    let aggregator = config::AggregatorConfig {
        model: init_model_for_detected(agg, prefer_openrouter_free),
        provider: agg.provider,
        base_url: agg.base_url.clone(),
        api_key_env: agg.api_key_env.map(str::to_string),
        max_tokens: None,
        auth: agg.auth.map(str::to_string),
        azure_scope: None,
        azure_credentials: None,
        reasoning: None,
    };

    // Two free routes enable fallback, but still use a single provider.
    let reviewers = pick_reviewers(detected, 2, prefer_openrouter_free);
    let fallback = reviewers.len() >= 2;
    let debate = matches!(reviewers.as_slice(), [a, b]
        if !a.local_server && !b.local_server && a.name != b.name);

    config::Config {
        defaults: Some(config::DefaultsConfig {
            debate: Some(debate),
            alloy: None,
            fallback: Some(fallback),
            max_turns: Some(config::DEFAULT_MAX_TURNS),
            compact_threshold: Some(100_000),
            log_trajectories: Some(false),
            presets: None,
        }),
        aggregator,
        reviewer: reviewers
            .into_iter()
            .map(|d| make_reviewer(d, prefer_openrouter_free))
            .collect(),
        presets: None,
    }
}

fn pick_reviewers<'a>(
    detected: &[&'a detect::Detected],
    count: usize,
    prefer_openrouter_free: bool,
) -> Vec<&'a detect::Detected> {
    if prefer_openrouter_free {
        return detected
            .first()
            .copied()
            .into_iter()
            .cycle()
            .take(count)
            .collect();
    }

    let mut seen_names = std::collections::HashSet::new();
    detected
        .iter()
        .copied()
        .filter(|d| seen_names.insert(d.name))
        .take(count)
        .collect()
}

fn make_reviewer(d: &detect::Detected, prefer_openrouter_free: bool) -> config::ReviewerConfig {
    config::ReviewerConfig {
        name: d.name.to_string(),
        model: init_model_for_detected(d, prefer_openrouter_free),
        provider: d.provider,
        base_url: d.base_url.clone(),
        api_key_env: d.api_key_env.map(str::to_string),
        max_tokens: None,
        compact_threshold: None,
        auth: d.auth.map(str::to_string),
        azure_scope: None,
        azure_credentials: None,
        reasoning: None,
    }
}

fn prioritize_init_detected(
    detected: &[detect::Detected],
    prefer_openrouter_free: bool,
) -> Vec<&detect::Detected> {
    let mut prioritized: Vec<_> = detected
        .iter()
        .filter(|d| d.missing_key().is_none())
        .collect();
    // Local discovery does not authenticate the listener. Never fill a spare
    // reviewer slot with it when a remote provider is usable.
    if prioritized.iter().any(|d| !d.local_server) {
        prioritized.retain(|d| !d.local_server);
    }
    if prefer_openrouter_free {
        prioritized.sort_by_key(|d| if d.name == "openrouter" { 0 } else { 1 });
    }
    prioritized
}

fn init_model_for_detected(d: &detect::Detected, prefer_openrouter_free: bool) -> String {
    if prefer_openrouter_free && d.name == "openrouter" {
        return "free".to_string();
    }

    d.model.clone()
}

fn print_init_hints(detected: &[detect::Detected]) {
    let unset: Vec<_> = detected
        .iter()
        .filter_map(|d| d.missing_key().map(|env| (env, d.source)))
        .collect();

    if !unset.is_empty() {
        println!("\nProviders detected but env vars not yet set:");
        for (env, source) in unset {
            println!("  export {env}=...  # found via {source}");
        }
    }
}

pub(crate) fn init_config_path(global: bool, repo: &Path) -> Result<PathBuf> {
    if global {
        let home =
            dirs::home_dir().ok_or_else(|| eyre::eyre!("failed to resolve home directory"))?;
        Ok(home.join(".nitpicker").join("config.toml"))
    } else {
        // --repo is a global flag, so `init --repo <dir>` must target that repo's root
        // rather than silently writing into the cwd
        Ok(repo.join("nitpicker.toml"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use config::ProviderType;

    fn detected_provider(name: &'static str, provider: ProviderType) -> detect::Detected {
        detect::Detected {
            name,
            provider,
            model: format!("{name}-model"),
            base_url: None,
            api_key_env: None,
            auth: None,
            source: "test",
            local_server: false,
        }
    }

    #[test]
    fn init_selection_preserves_order_and_deduplicates_names() {
        let mut local = detected_provider("local", ProviderType::OpenAi);
        local.local_server = true;
        let remote = detected_provider("remote", ProviderType::Anthropic);
        let mut duplicate = detected_provider("remote", ProviderType::Gemini);
        duplicate.model = "ignored-duplicate".into();
        for count in [1, 2] {
            let reviewers = pick_reviewers(&[&local, &remote, &duplicate], count, false);
            let names: Vec<_> = reviewers.iter().map(|r| r.name).collect();
            assert_eq!(names, ["local", "remote"][..count]);
            if reviewers.len() == 2 {
                assert_eq!(reviewers[1].model, "remote-model");
            }
        }
        let reviewers = pick_reviewers(&[&remote, &duplicate], 2, false);
        assert_eq!(reviewers.len(), 1);
        assert_eq!(reviewers[0].model, "remote-model");
        let detected = [local, remote];
        let config = build_init_config(&prioritize_init_detected(&detected, false), false);
        assert!(!config.default_debate());
        assert!(!config.default_fallback());
        assert_eq!(config.aggregator.model, "remote-model");
        assert_eq!(config.reviewer.len(), 1);
        assert_eq!(config.reviewer[0].model, "remote-model");
    }

    #[test]
    fn init_preserves_local_only_setups() {
        let mut local = detected_provider("ollama", ProviderType::OpenAi);
        local.local_server = true;
        local.api_key_env = Some("OLLAMA_API_KEY");
        let detected = [local];
        let prioritized = prioritize_init_detected(&detected, false);
        let config = build_init_config(&prioritized, false);
        assert_eq!(config.reviewer[0].name, "ollama");
        assert_eq!(config.aggregator.model, config.reviewer[0].model);
    }

    #[test]
    fn init_debate_depends_on_selected_providers() {
        let detected = [
            detected_provider("openrouter", ProviderType::OpenRouter),
            detected_provider("opencode-go", ProviderType::OpenCodeGo),
        ];
        let build = |free| build_init_config(&prioritize_init_detected(&detected, free), free);
        let normal = build(false);
        assert!(normal.default_debate());
        assert!(normal.default_fallback());
        assert!(matches!(
            normal.reviewer[1].provider,
            ProviderType::OpenCodeGo
        ));
        let free = build(true);
        assert!(!free.default_debate());
        assert!(free.default_fallback());
        assert!(
            free.reviewer
                .iter()
                .all(|r| matches!(r.provider, ProviderType::OpenRouter))
        );
    }

    #[test]
    fn init_free_prioritization_is_stable_and_only_changes_openrouter_models() {
        let detected = [
            detected_provider("first", ProviderType::Anthropic),
            detected_provider("openrouter", ProviderType::OpenRouter),
            detected_provider("last", ProviderType::Gemini),
        ];
        let names =
            |items: Vec<&detect::Detected>| items.iter().map(|d| d.name).collect::<Vec<_>>();
        assert_eq!(
            names(prioritize_init_detected(&detected, false)),
            ["first", "openrouter", "last"]
        );
        let prioritized = prioritize_init_detected(&detected, true);
        assert_eq!(names(prioritized.clone()), ["openrouter", "first", "last"]);
        let config = build_init_config(&prioritized, true);
        assert_eq!(config.aggregator.model, "free");
        assert_eq!(config.reviewer.len(), 2);
        assert!(
            config
                .reviewer
                .iter()
                .all(|r| r.name == "openrouter" && r.model == "free")
        );
        assert!(config.default_fallback());
        assert_eq!(init_model_for_detected(&detected[0], true), "first-model");
        // free selection yields two distinct routes from OpenRouter's one credential
        let single = build_init_config(&[&detected[1]], true);
        assert_eq!(single.reviewer.len(), 2);
        assert!(!single.default_debate());
        assert!(single.default_fallback());
    }

    #[test]
    fn commented_reviewer_keeps_multiline_values_inert_and_round_trips() {
        let mut provider = detected_provider("local", ProviderType::OpenAi);
        provider.local_server = true;
        provider.api_key_env = Some("LOCAL_KEY");
        provider.model = "first line\napi_key_env = \"EXTRA\"\n# last line".into();
        provider.base_url = Some("https://example.test/\"quoted\"".into());
        let comment = format_commented_reviewer(&provider).unwrap();
        assert!(toml::from_str::<toml::Table>(&comment).unwrap().is_empty());
        let enabled = comment
            .lines()
            .map(|line| line.strip_prefix("# ").unwrap())
            .collect::<Vec<_>>()
            .join("\n");
        let parsed: toml::Table = toml::from_str(&enabled).unwrap();
        let reviewer = &parsed["reviewer"][0];
        assert_eq!(reviewer["model"].as_str(), Some(provider.model.as_str()));
        assert_eq!(reviewer["base_url"].as_str(), provider.base_url.as_deref());
    }

    #[test]
    fn init_template_and_commented_provider_bytes_are_stable() {
        let mut provider = detected_provider("local", ProviderType::OpenAi);
        provider.local_server = true;
        provider.base_url = Some("http://localhost:1234/v1".into());
        provider.api_key_env = Some("LOCAL_KEY");
        provider.auth = Some("example-auth");
        let rendered = toml::to_string_pretty(&build_init_config(&[&provider], false)).unwrap();
        assert_eq!(rendered, include_str!("../tests/fixtures/init-config.toml"));
        assert_eq!(
            format_commented_reviewer(&provider).unwrap(),
            include_str!("../tests/fixtures/init-comment.txt").trim_end_matches('\n')
        );
        provider.base_url = None;
        provider.api_key_env = None;
        provider.auth = None;
        assert_eq!(
            format_commented_reviewer(&provider).unwrap(),
            "# [[reviewer]]\n# name = \"local\"\n# model = \"local-model\"\n# provider = \"openai\""
        );
    }
}
