use anyhow::Result;
use llm_agent::{AgentLoop, HookContext, HookDecision, ToolHook};
use llm_sdk::tools::ToolSet;
use llm_sdk::{Output, TokenUsage};
#[cfg(not(test))]
use rmcp::ServiceExt;
use rmcp::handler::server::router::tool::ToolRouter;
use rmcp::handler::server::wrapper::Parameters;
use rmcp::model::{ServerCapabilities, ServerInfo};
#[cfg(not(test))]
use rmcp::transport::stdio;
use rmcp::{ServerHandler, tool, tool_handler, tool_router};
use schemars::JsonSchema;
use serde::Deserialize;
#[cfg(not(test))]
use serde::Serialize;
use std::path::PathBuf;

// --- Config ---

#[derive(Debug, Deserialize)]
struct Config {
    #[serde(default = "default_backend")]
    backend: String,
    #[serde(default = "default_model")]
    model: String,
    #[serde(default)]
    system_prompt: Option<String>,
    #[serde(default = "default_max_turns")]
    max_turns: u32,
}

fn default_backend() -> String {
    "codex".into()
}
fn default_model() -> String {
    "gpt-5.4".into()
}
fn default_max_turns() -> u32 {
    40
}

impl Default for Config {
    fn default() -> Self {
        Self {
            backend: default_backend(),
            model: default_model(),
            system_prompt: None,
            max_turns: default_max_turns(),
        }
    }
}

impl Config {
    fn load() -> Self {
        let path = config_path();
        match std::fs::read_to_string(&path) {
            Ok(contents) => toml::from_str(&contents).unwrap_or_else(|e| {
                eprintln!("llm-mcp: bad config {}: {e}", path.display());
                Config::default()
            }),
            Err(_) => Config::default(),
        }
    }
}

fn config_path() -> PathBuf {
    dirs::config_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("llm-mcp")
        .join("config.toml")
}

// --- MCP server ---

#[derive(Clone)]
struct LlmMcp {
    tool_router: ToolRouter<Self>,
}

impl LlmMcp {
    fn new() -> Self {
        Self {
            tool_router: Self::tool_router(),
        }
    }
}

#[derive(Debug, Deserialize, JsonSchema)]
struct CompleteParams {
    /// The prompt to send to the model
    prompt: String,
    /// Backend override: "codex", "openrouter", or "openai"
    backend: Option<String>,
    /// Model name override
    model: Option<String>,
    /// System prompt override
    system_prompt: Option<String>,
}

// --- BashHook: shells out to claude-bash-hook ---

struct BashHook;

#[cfg(not(test))]
#[derive(Serialize)]
struct HookInput {
    tool_name: String,
    tool_input: HookToolInput,
}

#[cfg(not(test))]
#[derive(Serialize)]
struct HookToolInput {
    command: Option<String>,
}

#[derive(Deserialize)]
struct HookOutput {
    #[serde(rename = "hookSpecificOutput")]
    hook_output: HookSpecificOutput,
}

#[derive(Deserialize)]
struct HookSpecificOutput {
    #[serde(rename = "permissionDecision")]
    decision: String,
    #[serde(rename = "permissionDecisionReason")]
    reason: String,
}

impl BashHook {
    #[cfg(not(test))]
    async fn call_hook(command: &str) -> Result<HookOutput> {
        use tokio::io::AsyncWriteExt;

        let input = HookInput {
            tool_name: "Bash".into(),
            tool_input: HookToolInput {
                command: Some(command.into()),
            },
        };
        let json = serde_json::to_string(&input)?;
        let mut child = tokio::process::Command::new("claude-bash-hook")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()?;

        if let Some(mut stdin) = child.stdin.take() {
            stdin.write_all(json.as_bytes()).await?;
            stdin.shutdown().await?;
        }

        let output = child.wait_with_output().await?;
        let stdout = String::from_utf8_lossy(&output.stdout);
        Ok(serde_json::from_str(&stdout)?)
    }

    #[cfg(test)]
    async fn call_hook(_command: &str) -> Result<HookOutput> {
        anyhow::bail!("claude-bash-hook is not executed in unit tests")
    }
}

#[async_trait::async_trait]
impl ToolHook for BashHook {
    async fn pre_execute(
        &self,
        ctx: &HookContext<'_>,
    ) -> Result<HookDecision, Box<dyn std::error::Error + Send + Sync>> {
        if ctx.tool_name != "Bash" {
            return Ok(HookDecision::Allow);
        }
        let command = match extract_command(ctx.arguments) {
            Some(c) => c,
            None => return Ok(HookDecision::Allow),
        };
        Ok(hook_output_to_decision(Self::call_hook(&command).await))
    }
}

fn hook_output_to_decision(output: Result<HookOutput>) -> HookDecision {
    match output {
        Ok(output) => match output.hook_output.decision.as_str() {
            "allow" => HookDecision::Allow,
            "deny" | "block" => HookDecision::Block(output.hook_output.reason),
            "ask" => HookDecision::Block(format!(
                "Requires confirmation: {}",
                output.hook_output.reason
            )),
            _ => HookDecision::Allow,
        },
        Err(_) => HookDecision::Allow,
    }
}

fn extract_command(arguments: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(arguments)
        .ok()
        .and_then(|v| v.get("command").and_then(|c| c.as_str()).map(String::from))
}

// --- ToolSet executor adapter ---

struct ToolSetExecutor<'a> {
    tool_set: &'a ToolSet,
}

#[async_trait::async_trait]
impl llm_agent::ToolExecutor for ToolSetExecutor<'_> {
    async fn execute(&self, name: &str, arguments: &str) -> String {
        let call = llm_sdk::tools::ToolCall {
            id: String::new(),
            name: name.to_string(),
            arguments: arguments.to_string(),
        };
        self.tool_set.execute(&call).await
    }
}

// --- Completion logic ---

fn tools_json(tool_set: &ToolSet) -> serde_json::Value {
    let defs: Vec<serde_json::Value> = tool_set
        .definitions()
        .into_iter()
        .map(|t| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                }
            })
        })
        .collect();
    serde_json::Value::Array(defs)
}

fn to_output(output: llm_agent::AgentOutput) -> Output {
    Output {
        text: output.text(),
        usage: Some(TokenUsage {
            input_tokens: output.usage.input_tokens,
            output_tokens: output.usage.output_tokens,
            ..Default::default()
        }),
        session_id: None,
        cost_usd: None,
    }
}

async fn run_with_client<C: llm_agent::ChatClient>(
    client: &C,
    prompt: &str,
    system_prompt: Option<&str>,
    max_turns: u32,
) -> Result<Output> {
    let tool_set = ToolSet::standard();
    let tj = tools_json(&tool_set);
    let executor = ToolSetExecutor {
        tool_set: &tool_set,
    };

    let mut agent = AgentLoop::new(client, executor)
        .with_hook(BashHook)
        .max_turns(max_turns)
        .tools_json(tj);

    if let Some(sp) = system_prompt {
        agent = agent.system_prompt(sp);
    }

    let output = agent
        .run(prompt)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;

    Ok(to_output(output))
}

async fn run_completion(params: &CompleteParams) -> Result<Output> {
    let config = Config::load();
    let backend = params.backend.as_deref().unwrap_or(&config.backend);
    let model = params
        .model
        .as_deref()
        .filter(|m| !matches!(*m, "codex" | "openrouter" | "openai"))
        .unwrap_or(&config.model);
    let system_prompt = params
        .system_prompt
        .as_deref()
        .or(config.system_prompt.as_deref());

    match backend {
        "openrouter" => {
            let client =
                llm_sdk::openrouter::OpenRouter::new(model).api_key_env("OPENROUTER_API_KEY");
            run_with_client(&client, &params.prompt, system_prompt, config.max_turns).await
        }
        "openai" => {
            let client = llm_sdk::openai::OpenAI::new(model).api_key_env("OPENAI_API_KEY");
            run_with_client(&client, &params.prompt, system_prompt, config.max_turns).await
        }
        "codex" => {
            let client = llm_sdk::codex::Codex::new(model);
            run_with_client(&client, &params.prompt, system_prompt, config.max_turns).await
        }
        other => anyhow::bail!("unknown backend: {other}"),
    }
}

fn format_output(output: Output) -> String {
    let mut result = output.text;
    if let Some(usage) = &output.usage {
        result.push_str(&format!(
            "\n\n[tokens: {} in / {} out]",
            usage.input_tokens, usage.output_tokens
        ));
    }
    if let Some(cost) = output.cost_usd {
        result.push_str(&format!(" [${cost:.4}]"));
    }
    result
}

// --- MCP tool ---

#[tool_router]
impl LlmMcp {
    #[tool(
        description = "Send a prompt to an LLM backend (Codex, OpenRouter, OpenAI). The model can use Bash, Read, Write, Glob, Grep tools. Bash commands are validated by claude-bash-hook. Defaults to Codex gpt-5.4."
    )]
    async fn complete(&self, Parameters(params): Parameters<CompleteParams>) -> String {
        match run_completion(&params).await {
            Ok(output) => format_output(output),
            Err(e) => format!("Error: {e}"),
        }
    }
}

#[tool_handler(router = self.tool_router)]
impl ServerHandler for LlmMcp {
    fn get_info(&self) -> ServerInfo {
        ServerInfo {
            instructions: Some(
                "LLM MCP server — delegate subtasks to other models (Codex/ChatGPT Pro, OpenRouter, OpenAI). \
                 Call complete with a prompt. Defaults to Codex (gpt-5.4) using ChatGPT subscription. \
                 Config at ~/.config/llm-mcp/config.toml, overridable per-call."
                    .into(),
            ),
            capabilities: ServerCapabilities::builder().enable_tools().build(),
            ..Default::default()
        }
    }
}

#[cfg(not(test))]
#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();

    if args.len() > 1 && args[1] != "mcp-server" {
        let prompt = args[1..].join(" ");
        return run_cli(&prompt).await;
    }

    let service = LlmMcp::new();
    let server = service.serve(stdio()).await?;
    server.waiting().await?;
    Ok(())
}

#[cfg(not(test))]
async fn run_cli(prompt: &str) -> Result<()> {
    let params = CompleteParams {
        prompt: prompt.to_string(),
        backend: None,
        model: None,
        system_prompt: None,
    };
    match run_completion(&params).await {
        Ok(output) => print!("{}", format_output(output)),
        Err(e) => eprintln!("Error: {e}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use llm_agent::{AgentOutput, ChatMessage, Part, Response, ToolExecutor, Usage};
    use std::sync::{Arc, Mutex, OnceLock};

    static ENV_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

    struct XdgGuard {
        previous: Option<String>,
    }

    impl Drop for XdgGuard {
        fn drop(&mut self) {
            unsafe {
                if let Some(previous) = &self.previous {
                    std::env::set_var("XDG_CONFIG_HOME", previous);
                } else {
                    std::env::remove_var("XDG_CONFIG_HOME");
                }
            }
        }
    }

    fn with_config_home(test: impl FnOnce(&std::path::Path)) {
        let _lock = ENV_LOCK
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let path = std::env::temp_dir().join(format!(
            "llm-mcp-test-{}",
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(path.join("llm-mcp")).unwrap();
        let guard = XdgGuard {
            previous: std::env::var("XDG_CONFIG_HOME").ok(),
        };
        unsafe {
            std::env::set_var("XDG_CONFIG_HOME", &path);
        }

        test(&path);

        drop(guard);
        std::fs::remove_dir_all(path).ok();
    }

    #[test]
    fn default_config_values_are_stable() {
        let config = Config::default();

        assert_eq!(config.backend, "codex");
        assert_eq!(config.model, "gpt-5.4");
        assert_eq!(config.system_prompt, None);
        assert_eq!(config.max_turns, 40);
    }

    #[test]
    fn config_loads_valid_toml_and_falls_back_on_errors() {
        with_config_home(|root| {
            let path = root.join("llm-mcp/config.toml");
            std::fs::write(
                &path,
                r#"
                    backend = "openai"
                    model = "gpt-5.5"
                    system_prompt = "Be direct."
                    max_turns = 7
                "#,
            )
            .unwrap();

            let loaded = Config::load();
            assert_eq!(config_path(), path);
            assert_eq!(loaded.backend, "openai");
            assert_eq!(loaded.model, "gpt-5.5");
            assert_eq!(loaded.system_prompt.as_deref(), Some("Be direct."));
            assert_eq!(loaded.max_turns, 7);

            std::fs::write(config_path(), "not = [valid").unwrap();
            let fallback = Config::load();
            assert_eq!(fallback.backend, "codex");
            assert_eq!(fallback.model, "gpt-5.4");
        });
    }

    #[test]
    fn config_load_uses_defaults_when_file_is_missing() {
        with_config_home(|_| {
            let loaded = Config::load();

            assert_eq!(loaded.backend, "codex");
            assert_eq!(loaded.model, "gpt-5.4");
            assert_eq!(loaded.max_turns, 40);
        });
    }

    #[test]
    fn extract_command_reads_only_json_command_fields() {
        assert_eq!(
            extract_command(r#"{"command":"cargo test","other":true}"#),
            Some("cargo test".to_string())
        );
        assert_eq!(extract_command(r#"{"command":42}"#), None);
        assert_eq!(extract_command("not-json"), None);
    }

    #[test]
    fn hook_output_maps_decisions_and_failures() {
        assert!(matches!(
            hook_output_to_decision(Ok(hook_output("allow", "ok"))),
            HookDecision::Allow
        ));
        assert!(matches!(
            hook_output_to_decision(Ok(hook_output("unknown", "ok"))),
            HookDecision::Allow
        ));
        assert!(matches!(
            hook_output_to_decision(Err(anyhow::anyhow!("missing hook"))),
            HookDecision::Allow
        ));

        match hook_output_to_decision(Ok(hook_output("deny", "blocked"))) {
            HookDecision::Block(reason) => assert_eq!(reason, "blocked"),
            _ => panic!("deny should block"),
        }
        match hook_output_to_decision(Ok(hook_output("ask", "needs approval"))) {
            HookDecision::Block(reason) => {
                assert_eq!(reason, "Requires confirmation: needs approval");
            }
            _ => panic!("ask should block without a confirmation handler"),
        }
    }

    fn hook_output(decision: &str, reason: &str) -> HookOutput {
        HookOutput {
            hook_output: HookSpecificOutput {
                decision: decision.to_string(),
                reason: reason.to_string(),
            },
        }
    }

    #[tokio::test]
    async fn bash_hook_allows_non_bash_or_missing_commands_without_shelling_out() {
        let hook = BashHook;
        let read_ctx = HookContext {
            tool_name: "Read",
            arguments: r#"{"file_path":"Cargo.toml"}"#,
            turn: 1,
        };
        let malformed_bash_ctx = HookContext {
            tool_name: "Bash",
            arguments: r#"{"description":"missing command"}"#,
            turn: 1,
        };

        assert!(matches!(
            hook.pre_execute(&read_ctx).await.unwrap(),
            HookDecision::Allow
        ));
        assert!(matches!(
            hook.pre_execute(&malformed_bash_ctx).await.unwrap(),
            HookDecision::Allow
        ));
    }

    #[tokio::test]
    async fn bash_hook_allows_hook_failures_for_bash_commands() {
        let hook = BashHook;
        let ctx = HookContext {
            tool_name: "Bash",
            arguments: r#"{"command":"cargo test"}"#,
            turn: 1,
        };

        assert!(matches!(
            hook.pre_execute(&ctx).await.unwrap(),
            HookDecision::Allow
        ));
    }

    #[test]
    fn tools_json_wraps_tool_definitions_as_function_tools() {
        let tool_set = ToolSet::standard();
        let json = tools_json(&tool_set);
        let tools = json.as_array().expect("tools json should be an array");

        assert!(!tools.is_empty());
        assert!(tools.iter().all(|tool| tool["type"] == "function"));
        assert!(
            tools
                .iter()
                .any(|tool| tool["function"]["name"].as_str() == Some("Bash"))
        );
    }

    #[tokio::test]
    async fn tool_set_executor_delegates_to_standard_tools() {
        let tool_set = ToolSet::standard();
        let executor = ToolSetExecutor {
            tool_set: &tool_set,
        };
        let args = serde_json::json!({
            "file_path": std::env::current_dir().unwrap().join("Cargo.toml"),
            "offset": 1,
            "limit": 1
        });

        let output = executor.execute("Read", &args.to_string()).await;

        assert!(output.contains("[package]"));
    }

    #[test]
    fn to_output_preserves_final_text_and_usage() {
        let output = to_output(AgentOutput {
            parts: vec![
                Part::Text("hello".to_string()),
                Part::Text(" world".to_string()),
            ],
            usage: Usage {
                input_tokens: 11,
                output_tokens: 13,
                reasoning_tokens: 17,
            },
        });

        assert_eq!(output.text, "hello world");
        let usage = output.usage.unwrap();
        assert_eq!(usage.input_tokens, 11);
        assert_eq!(usage.output_tokens, 13);
        assert_eq!(output.session_id, None);
        assert_eq!(output.cost_usd, None);
    }

    #[test]
    fn format_output_includes_usage_and_cost_when_present() {
        let formatted = format_output(Output {
            text: "done".to_string(),
            usage: Some(TokenUsage {
                input_tokens: 10,
                output_tokens: 20,
                cache_read_input_tokens: 0,
                cache_creation_input_tokens: 0,
            }),
            session_id: Some("session-1".to_string()),
            cost_usd: Some(0.12345),
        });

        assert!(formatted.contains("done"));
        assert!(formatted.contains("[tokens: 10 in / 20 out]"));
        assert!(formatted.contains("[$0.1235]"));

        assert_eq!(
            format_output(Output {
                text: "plain".to_string(),
                usage: None,
                session_id: None,
                cost_usd: None,
            }),
            "plain"
        );
    }

    #[tokio::test]
    async fn run_with_client_sends_prompt_tools_and_system_prompt() {
        let client = MockChatClient::default();

        let output = run_with_client(&client, "hello", Some("system"), 3)
            .await
            .unwrap();

        assert_eq!(output.text, "mocked");
        let usage = output.usage.unwrap();
        assert_eq!(usage.input_tokens, 2);
        assert_eq!(usage.output_tokens, 3);

        let calls = client.calls.lock().unwrap();
        assert_eq!(calls.len(), 1);
        assert!(calls[0].messages.iter().any(|message| {
            message.role == "system" && message.content.as_deref() == Some("system")
        }));
        assert!(calls[0].messages.iter().any(|message| {
            message.role == "user" && message.content.as_deref() == Some("hello")
        }));
        assert!(calls[0].tools_present);
    }

    #[tokio::test]
    async fn complete_reports_invalid_backend_without_calling_a_provider() {
        let server = LlmMcp::new();
        let result = server
            .complete(Parameters(CompleteParams {
                prompt: "hello".to_string(),
                backend: Some("missing".to_string()),
                model: None,
                system_prompt: None,
            }))
            .await;

        assert_eq!(result, "Error: unknown backend: missing");
    }

    #[test]
    fn server_info_advertises_tools_and_instructions() {
        let info = LlmMcp::new().get_info();

        assert!(
            info.instructions
                .as_deref()
                .unwrap_or_default()
                .contains("LLM MCP server")
        );
        assert!(info.capabilities.tools.is_some());
    }

    #[derive(Clone, Default)]
    struct MockChatClient {
        calls: Arc<Mutex<Vec<MockCall>>>,
    }

    struct MockCall {
        messages: Vec<ChatMessage>,
        tools_present: bool,
    }

    #[async_trait::async_trait]
    impl llm_agent::ChatClient for MockChatClient {
        async fn chat(
            &self,
            messages: &[ChatMessage],
            tools: Option<&serde_json::Value>,
        ) -> std::result::Result<(Response, Usage), Box<dyn std::error::Error + Send + Sync>>
        {
            self.calls.lock().unwrap().push(MockCall {
                messages: messages.to_vec(),
                tools_present: tools.is_some(),
            });
            Ok((
                Response {
                    parts: vec![Part::Text("mocked".to_string())],
                    finish_reason: "stop".to_string(),
                },
                Usage {
                    input_tokens: 2,
                    output_tokens: 3,
                    reasoning_tokens: 5,
                },
            ))
        }
    }
}
