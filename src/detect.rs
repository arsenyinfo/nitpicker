use nitpicker_agent::config::ProviderType;
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;

#[cfg(feature = "antigravity")]
const AGY_KEYRING_AUTH: &str = "agy-keyring";

pub struct Detected {
    pub name: &'static str,
    pub provider: ProviderType,
    pub model: String,
    pub base_url: Option<String>,
    pub api_key_env: Option<&'static str>,
    pub auth: Option<&'static str>,
    pub source: &'static str,
    /// true for local servers that accept any non-empty API key value
    pub local_server: bool,
}

struct ProviderDef {
    name: &'static str,
    provider: ProviderType,
    model: &'static str,
    base_url: Option<&'static str>,
    api_key_env: &'static str,
}

// ordered highest to lowest priority
const PROVIDER_ORDER: &[&str] = &[
    "databricks",
    "openrouter",
    "anthropic",
    "gemini",
    "openai",
    "kimi",
    "mistral",
    "zai",
    "minimax",
    "opencode-go",
    // research-only subscription paths: rank above local servers (a real model beats a local one
    // for the primary slot) but below every paid API key, so they never displace a paid provider.
    "codex",
    "grok",
    "ollama",
    "lmstudio",
];

fn priority_index(name: &str) -> usize {
    PROVIDER_ORDER
        .iter()
        .position(|&n| n == name)
        .unwrap_or(usize::MAX)
}

static ANTHROPIC: ProviderDef = ProviderDef {
    name: "anthropic",
    provider: ProviderType::Anthropic,
    model: "claude-sonnet-5-5",
    base_url: None,
    api_key_env: "ANTHROPIC_API_KEY",
};
static OPENAI: ProviderDef = ProviderDef {
    name: "openai",
    provider: ProviderType::OpenAi,
    // Balanced default; cheaper tiers: gpt-6.1-terra, gpt-6-luna
    model: "gpt-6.1-sol",
    base_url: None,
    api_key_env: "OPENAI_API_KEY",
};
static GEMINI_API: ProviderDef = ProviderDef {
    name: "gemini",
    provider: ProviderType::Gemini,
    model: "gemini-3.8-flash",
    base_url: None,
    api_key_env: "GEMINI_API_KEY",
};
static MISTRAL: ProviderDef = ProviderDef {
    name: "mistral",
    provider: ProviderType::OpenAi,
    model: "mistral-large-4",
    base_url: Some("https://api.mistral.ai/v1"),
    api_key_env: "MISTRAL_API_KEY",
};
static OPENROUTER: ProviderDef = ProviderDef {
    name: "openrouter",
    provider: ProviderType::OpenRouter,
    model: "deepseek/deepseek-v4.1-flash-1017",
    base_url: None,
    api_key_env: "OPENROUTER_API_KEY",
};
static KIMI: ProviderDef = ProviderDef {
    name: "kimi",
    provider: ProviderType::Anthropic,
    model: "kimi-for-coding",
    base_url: Some("https://api.kimi.com/coding/"),
    api_key_env: "KIMI_API_KEY",
};
static ZAI: ProviderDef = ProviderDef {
    name: "zai",
    provider: ProviderType::Anthropic,
    model: "glm-5.3",
    base_url: Some("https://api.z.ai/api/anthropic"),
    api_key_env: "ZAI_API_KEY",
};
static MINIMAX: ProviderDef = ProviderDef {
    name: "minimax",
    provider: ProviderType::Anthropic,
    model: "MiniMax-M3.1-Flash",
    base_url: Some("https://api.minimax.io/anthropic"),
    api_key_env: "MINIMAX_API_KEY",
};

static OPENCODE_GO: ProviderDef = ProviderDef {
    name: "opencode-go",
    provider: ProviderType::OpenCodeGo,
    model: "glm-5.3",
    base_url: None,
    api_key_env: "OPENCODE_API_KEY",
};

static ENV_PROVIDERS: &[&ProviderDef] = &[
    &ANTHROPIC,
    &OPENAI,
    &GEMINI_API,
    &MISTRAL,
    &OPENROUTER,
    &KIMI,
    &ZAI,
    &MINIMAX,
];

fn opencode_name_to_provider(name: &str) -> Option<&'static ProviderDef> {
    match name {
        "anthropic" => Some(&ANTHROPIC),
        "openai" => Some(&OPENAI),
        "minimax" => Some(&MINIMAX),
        "kimi-for-coding" | "moonshotai" | "kimi" => Some(&KIMI),
        "zai-coding-plan" | "zai" => Some(&ZAI),
        "mistral" => Some(&MISTRAL),
        "openrouter" => Some(&OPENROUTER),
        "opencode-go" => Some(&OPENCODE_GO),
        _ => None,
    }
}

fn from_def(def: &'static ProviderDef, source: &'static str) -> Detected {
    Detected {
        name: def.name,
        provider: def.provider,
        model: def.model.to_string(),
        base_url: def.base_url.map(str::to_string),
        api_key_env: Some(def.api_key_env),
        auth: None,
        source,
        local_server: false,
    }
}

#[derive(Deserialize)]
struct OpencodeEntry {
    #[serde(rename = "type")]
    auth_type: String,
    key: Option<String>,
}

// Console and Go take the same key. Only the Go usage endpoint confirms entitlement;
// an exhausted meter still identifies a subscription. Never infer pay-as-you-go consent.
async fn detect_go(url: &str, key: &str) -> eyre::Result<Detected> {
    let response = reqwest::Client::builder()
        .user_agent(concat!("nitpicker/", env!("CARGO_PKG_VERSION")))
        .timeout(std::time::Duration::from_secs(3))
        .redirect(reqwest::redirect::Policy::none())
        .build()?
        .get(url)
        .bearer_auth(key)
        .send()
        .await?;
    match response.status() {
        reqwest::StatusCode::OK => {}
        reqwest::StatusCode::UNAUTHORIZED => eyre::bail!("OPENCODE_API_KEY was rejected"),
        reqwest::StatusCode::FORBIDDEN => eyre::bail!("no Go subscription covers OPENCODE_API_KEY"),
        status => eyre::bail!("Go usage endpoint returned {status}"),
    }
    let body: serde_json::Value = response.json().await?;
    let mut source = "Go subscription";
    for window in ["rolling", "weekly", "monthly"] {
        match body["usage"][window]["status"].as_str() {
            Some("ok") => {}
            Some("rate-limited") => {
                source = "Go subscription (limit reached; check Use balance in Console)"
            }
            _ => eyre::bail!("invalid {window} meter in Go usage response"),
        }
    }
    Ok(from_def(&OPENCODE_GO, source))
}

pub async fn detect_all() -> Vec<Detected> {
    let mut detected: Vec<Detected> = Vec::new();

    // env vars for known providers (dedup by provider name)
    for &def in ENV_PROVIDERS {
        if std::env::var(def.api_key_env).is_ok() && !detected.iter().any(|d| d.name == def.name) {
            detected.push(from_def(def, "env var"));
        }
    }

    let go_key = std::env::var(OPENCODE_GO.api_key_env)
        .ok()
        .filter(|key| !key.trim().is_empty());
    if let Some(key) = &go_key {
        match detect_go("https://opencode.ai/inference/go/v1/usage", key).await {
            Ok(go) => detected.push(go),
            Err(error) => tracing::warn!(
                "Skipping OpenCode Go: {error}. Set provider = \"opencode-go\" manually for Go or \"opencode\" for pay-as-you-go Console."
            ),
        }
    }

    // GOOGLE_AI_API_KEY as alias for GEMINI_API_KEY
    if std::env::var("GOOGLE_AI_API_KEY").is_ok() && !detected.iter().any(|d| d.name == "gemini") {
        detected.push(Detected {
            name: "gemini",
            provider: ProviderType::Gemini,
            model: GEMINI_API.model.to_string(),
            base_url: None,
            // intentionally no api_key_env: the rig gemini client reads GEMINI_API_KEY;
            // we note in init output that the user should alias it
            api_key_env: None,
            auth: None,
            source: "env var (GOOGLE_AI_API_KEY — alias GEMINI_API_KEY)",
            local_server: false,
        });
    }

    // agy keyring token (Antigravity CLI) — research-only path, see README warning.
    // Gated behind the `antigravity` feature (off by default), like the auth path itself.
    #[cfg(feature = "antigravity")]
    if !detected.iter().any(|d| d.name == "gemini")
        && let Some(d) = detect_agy_keyring()
    {
        detected.push(d);
    }

    // opencode api-key providers not already found via env vars
    for d in detect_opencode() {
        // A saved Go login is only a setup hint. A rejected env key takes precedence.
        if matches!(d.provider, ProviderType::OpenCodeGo) && go_key.is_some() {
            continue;
        }
        let already = detected
            .iter()
            .any(|e| e.api_key_env == d.api_key_env || e.name == d.name);
        if !already {
            detected.push(d);
        }
    }

    // ChatGPT/Codex subscription token (Codex CLI) — research-only path, see README warning.
    // Only surface it when no paid OpenAI key already covers the OpenAI family, to avoid a
    // redundant second OpenAI-flavored reviewer.
    if !detected.iter().any(|d| d.name == "openai")
        && let Some(d) = detect_codex()
    {
        detected.push(d);
    }

    // Grok CLI subscription token — research-only path, see README warning.
    if let Some(d) = detect_grok() {
        detected.push(d);
    }

    // local servers
    if let Some(d) = detect_ollama().await
        && !detected.iter().any(|e| e.name == "ollama")
    {
        detected.push(d);
    }
    if let Some(d) = detect_lmstudio().await
        && !detected.iter().any(|e| e.name == "lmstudio")
    {
        detected.push(d);
    }

    if let Some(d) = detect_databricks()
        && !detected.iter().any(|e| e.name == "databricks")
    {
        detected.push(d);
    }

    detected.sort_by_key(|d| priority_index(d.name));
    detected
}

#[cfg(feature = "antigravity")]
fn detect_agy_keyring() -> Option<Detected> {
    let entry = keyring::Entry::new("gemini", "antigravity").ok()?;
    match entry.get_password() {
        Ok(_) => Some(Detected {
            name: "gemini",
            provider: ProviderType::Gemini,
            model: "gemini-3.8-flash-tiered".to_string(),
            base_url: None,
            api_key_env: None,
            auth: Some(AGY_KEYRING_AUTH),
            source: "antigravity keyring (research only — see README)",
            local_server: false,
        }),
        Err(_) => None,
    }
}

fn detect_codex() -> Option<Detected> {
    nitpicker_agent::codex::auth_available().then(|| Detected {
        name: "codex",
        provider: ProviderType::OpenAi,
        model: "gpt-6.1-sol".to_string(),
        base_url: None,
        api_key_env: None,
        auth: Some("codex"),
        source: "codex CLI (research only — see README)",
        local_server: false,
    })
}

fn detect_grok() -> Option<Detected> {
    nitpicker_agent::grok::auth_available().then(|| Detected {
        name: "grok",
        provider: ProviderType::OpenAi,
        model: "grok-4.7".to_string(),
        base_url: None,
        api_key_env: None,
        auth: Some("grok"),
        source: "grok CLI (research only — see README)",
        local_server: false,
    })
}

fn opencode_auth_path() -> Option<PathBuf> {
    let base = std::env::var("XDG_DATA_HOME")
        .ok()
        .map(PathBuf::from)
        .or_else(|| dirs::home_dir().map(|h| h.join(".local/share")))?;
    let path = base.join("opencode/auth.json");
    path.exists().then_some(path)
}

fn detect_opencode() -> Vec<Detected> {
    let Some(path) = opencode_auth_path() else {
        return Vec::new();
    };
    let Ok(content) = std::fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(auth) = serde_json::from_str::<HashMap<String, OpencodeEntry>>(&content) else {
        return Vec::new();
    };

    let mut results = Vec::new();
    for (name, entry) in &auth {
        if entry.auth_type != "api" {
            continue;
        }
        let key = entry.key.as_deref().unwrap_or("");
        if key.len() < 10 {
            continue;
        }
        if let Some(def) = opencode_name_to_provider(name) {
            results.push(from_def(def, "opencode"));
        }
    }
    results
}

async fn detect_ollama() -> Option<Detected> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(1))
        .build()
        .ok()?;

    if let Ok(resp) = client.get("http://localhost:11434/api/tags").send().await
        && resp.status().is_success()
        && let Ok(json) = resp.json::<serde_json::Value>().await
        && let Some(model) = json["models"]
            .as_array()
            .and_then(|m| m.first())
            .and_then(|m| m["name"].as_str())
    {
        return Some(ollama_detected(model.to_string(), "ollama (running)"));
    }

    // installed but not running
    let binary_found = std::process::Command::new("which")
        .arg("ollama")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    if binary_found {
        let model = find_ollama_installed_model().unwrap_or_else(|| "qwen3.5:4b".to_string());
        return Some(ollama_detected(model, "ollama (installed, not running)"));
    }

    None
}

fn ollama_detected(model: String, source: &'static str) -> Detected {
    Detected {
        name: "ollama",
        provider: ProviderType::OpenAi,
        model,
        base_url: Some("http://localhost:11434/v1".to_string()),
        api_key_env: Some("OLLAMA_API_KEY"),
        auth: None,
        source,
        local_server: true,
    }
}

fn find_ollama_installed_model() -> Option<String> {
    let manifests = dirs::home_dir()?.join(".ollama/models/manifests/registry.ollama.ai/library");
    std::fs::read_dir(manifests)
        .ok()?
        .flatten()
        .find(|e| e.file_type().ok().map(|t| t.is_dir()).unwrap_or(false))
        .map(|e| e.file_name().to_string_lossy().into_owned())
}

async fn detect_lmstudio() -> Option<Detected> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(1))
        .build()
        .ok()?;

    if let Ok(resp) = client.get("http://localhost:1234/v1/models").send().await
        && resp.status().is_success()
        && let Ok(json) = resp.json::<serde_json::Value>().await
        && let Some(model) = json["data"]
            .as_array()
            .and_then(|m| m.first())
            .and_then(|m| m["id"].as_str())
    {
        return Some(lmstudio_detected(model.to_string(), "lmstudio (running)"));
    }

    if lmstudio_app_exists() {
        return Some(lmstudio_detected(
            "local-model".to_string(),
            "lmstudio (installed, not running — update model name after loading one)",
        ));
    }

    None
}

fn lmstudio_detected(model: String, source: &'static str) -> Detected {
    Detected {
        name: "lmstudio",
        provider: ProviderType::OpenAi,
        model,
        base_url: Some("http://localhost:1234/v1".to_string()),
        api_key_env: Some("LMSTUDIO_API_KEY"),
        auth: None,
        source,
        local_server: true,
    }
}

fn lmstudio_app_exists() -> bool {
    std::path::Path::new("/Applications/LM Studio.app").exists()
        || dirs::home_dir()
            .map(|h| {
                h.join(".local/share/applications/lm-studio.desktop")
                    .exists()
            })
            .unwrap_or(false)
}

fn detect_databricks() -> Option<Detected> {
    let has_token = std::env::var("DATABRICKS_TOKEN").is_ok();
    let has_cli = std::process::Command::new("which")
        .arg("databricks")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    if !has_token && !has_cli {
        return None;
    }

    let host = std::env::var("DATABRICKS_HOST")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(read_databricks_host_from_cfg)?;

    let base_url = format!("{}/serving-endpoints", host.trim_end_matches('/'));
    let source = if has_token {
        "env var"
    } else {
        "databricks CLI"
    };

    Some(Detected {
        name: "databricks",
        provider: ProviderType::OpenAi,
        model: "databricks-claude-sonnet-5-5".to_string(),
        base_url: Some(base_url),
        api_key_env: Some("DATABRICKS_TOKEN"),
        auth: None,
        source,
        local_server: false,
    })
}

fn read_databricks_host_from_cfg() -> Option<String> {
    let path = dirs::home_dir()?.join(".databrickscfg");
    let content = std::fs::read_to_string(path).ok()?;
    let mut in_default = false;
    for line in content.lines() {
        let line = line.trim();
        if line == "[DEFAULT]" {
            in_default = true;
            continue;
        }
        if line.starts_with('[') {
            in_default = false;
            continue;
        }
        if in_default && let Some(rest) = line.strip_prefix("host") {
            let val = rest.trim_start_matches([' ', '=']).trim();
            if !val.is_empty() {
                return Some(val.to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    use tokio::net::TcpListener;

    #[tokio::test]
    async fn go_detection_requires_entitlement_even_when_the_key_works_for_console() {
        let usage = r#"{"usage":{"rolling":{"status":"ok"},"weekly":{"status":"rate-limited"},"monthly":{"status":"ok"}}}"#;
        for (status, body) in [
            ("200 OK", usage),
            ("200 OK", "{}"),
            ("401 Unauthorized", "{}"),
            ("403 Forbidden", "{}"),
            ("503 Unavailable", "{}"),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}/v1/usage", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let mut stream = BufReader::new(listener.accept().await.unwrap().0);
                let mut headers = Vec::new();
                loop {
                    let mut line = String::new();
                    assert_ne!(stream.read_line(&mut line).await.unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    headers.push(line.trim_end().to_owned());
                }
                assert_eq!(headers[0], "GET /v1/usage HTTP/1.1");
                assert!(
                    headers
                        .iter()
                        .any(|h| h == "authorization: Bearer test-key")
                );
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-length: {}\r\n\r\n{body}",
                    body.len()
                );
                stream.write_all(response.as_bytes()).await.unwrap();
            });
            let go = detect_go(&url, "test-key").await;
            server.await.unwrap();
            assert_eq!(go.is_ok(), body == usage, "{status}");
            if let Ok(go) = go {
                assert!(matches!(go.provider, ProviderType::OpenCodeGo));
                assert_eq!(go.api_key_env, Some("OPENCODE_API_KEY"));
                assert_eq!(go.model, "glm-5.3");
            }
        }
    }
}
