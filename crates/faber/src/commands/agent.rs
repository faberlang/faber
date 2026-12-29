//! `faber agent` (spike): run the generated `native/agent` loop with
//! compiler services answered in-process.
//!
//! Thin adapter only: build the same `radix_mcp::Server` config as
//! `faber mcp serve`, install `faber-compiler-host` as the sermo
//! host dispatch (it delegates non-compiler routes to the Norma
//! leaves), then enter the generated agent entry. All agent logic
//! lives in `native/agent` (Faber); this module owns process
//! wiring, matching the CLI tool-orchestration boundary.
//!
//! Default upstream resolution (flags always win over config):
//! `model` from project `faber.toml` `[agent]` over user
//! `~/.faber/config.toml` `[agent]`; `gateway` and credential
//! sources from user config only (project config is
//! repo-controlled and must not redirect credentials), over the
//! loop's env/default handling. Credential source is
//! `api_key_env` (name of an environment variable) or
//! `api_key_file` (path whose first line is the key; `~` expands
//! to the user home).

use clap::Args;
use faber_cli::exit_status;
#[cfg(feature = "agent")]
use std::path::Path;
use std::path::PathBuf;

#[cfg(all(test, feature = "agent"))]
#[path = "agent_test.rs"]
mod agent_test;

/// CLI arguments for `faber agent`.
#[derive(Args, Debug, Default)]
pub struct AgentArgs {
    /// Allowed workspace root directory for compiler file tools
    /// (repeatable; defaults to cwd).
    #[arg(long, value_name = "DIR")]
    pub root: Vec<PathBuf>,
    /// Override the locale pack used to render diagnostic messages.
    #[arg(long, value_name = "LOCALE")]
    pub diagnostics_locale: Option<String>,
    /// Agent argv, passed through verbatim (e.g.
    /// `faber agent --model <model> "prompt"`). Missing
    /// `--gateway`/`--model`/`--api-key` fall back to the
    /// `[agent]` config section (project over user).
    #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
    pub argv: Vec<String>,
}

/// One `[agent]` config section (all fields optional).
#[cfg(feature = "agent")]
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AgentSection {
    gateway: Option<String>,
    model: Option<String>,
    api_key_env: Option<String>,
    api_key_file: Option<String>,
}

#[cfg(feature = "agent")]
fn parse_agent_section(text: &str) -> AgentSection {
    let mut section = AgentSection::default();
    let doc = match toml::from_str::<toml::Value>(text) {
        Ok(doc) => doc,
        Err(err) => {
            eprintln!("warning: ignoring malformed config file: {err}");
            return section;
        }
    };
    let Some(agent) = doc.get("agent") else {
        return section;
    };
    let field = |name: &str| {
        agent
            .get(name)
            .and_then(toml::Value::as_str)
            .map(|value| value.trim().to_owned())
            .filter(|value| !value.is_empty())
    };
    section.gateway = field("gateway");
    section.model = field("model");
    section.api_key_env = field("api_key_env");
    section.api_key_file = field("api_key_file");
    section
}

#[cfg(feature = "agent")]
fn read_section_file(path: &Path) -> AgentSection {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_agent_section(&text),
        Err(_) => AgentSection::default(),
    }
}

#[cfg(feature = "agent")]
fn user_config_path(home: &Path) -> PathBuf {
    home.join(".faber").join("config.toml")
}

#[cfg(feature = "agent")]
fn find_project_manifest(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        let candidate = ancestor.join("faber.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

#[cfg(feature = "agent")]
fn choose(project: &Option<String>, user: &Option<String>) -> Option<String> {
    project.clone().or_else(|| user.clone())
}

#[cfg(feature = "agent")]
fn expand_user_path(raw: &str, home: &Path) -> PathBuf {
    if raw == "~" {
        return home.to_path_buf();
    }
    match raw.strip_prefix("~/") {
        Some(rest) => home.join(rest),
        None => PathBuf::from(raw),
    }
}

#[cfg(feature = "agent")]
fn resolve_key(section: &AgentSection, home: &Path) -> Option<String> {
    if let Some(name) = &section.api_key_env {
        if let Ok(value) = std::env::var(name) {
            let trimmed = value.trim().to_owned();
            if !trimmed.is_empty() {
                return Some(trimmed);
            }
        }
    }
    let file = section.api_key_file.as_ref()?;
    let path = expand_user_path(file, home);
    let text = std::fs::read_to_string(path).ok()?;
    let first = text.lines().next()?.trim().to_owned();
    if first.is_empty() { None } else { Some(first) }
}

#[cfg(feature = "agent")]
fn resolve_effective(
    user: &AgentSection,
    project: &AgentSection,
    home: &Path,
) -> (AgentSection, Option<String>) {
    // Project config is repo-controlled: it may select the model,
    // but never the gateway or credential source — otherwise
    // cloning an untrusted repo and running `faber agent` could
    // redirect the user's API key to an attacker endpoint.
    let merged = AgentSection {
        gateway: user.gateway.clone(),
        model: choose(&project.model, &user.model),
        api_key_env: user.api_key_env.clone(),
        api_key_file: user.api_key_file.clone(),
    };
    let key = resolve_key(&merged, home);
    (merged, key)
}

#[cfg(feature = "agent")]
fn argv_has(argv: &[String], flags: &[&str]) -> bool {
    argv.iter().any(|arg| {
        flags.contains(&arg.as_str())
            || flags.iter().any(|flag| {
                arg.strip_prefix(flag)
                    .is_some_and(|rest| rest.starts_with('='))
            })
    })
}

#[cfg(feature = "agent")]
fn with_defaults(argv: Vec<String>, section: &AgentSection, api_key: Option<&str>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    if !argv_has(&argv, &["--gateway", "--base-url"]) {
        if let Some(gateway) = &section.gateway {
            out.push("--gateway".to_owned());
            out.push(gateway.clone());
        }
    }
    if !argv_has(&argv, &["--model", "-m"]) {
        if let Some(model) = &section.model {
            out.push("--model".to_owned());
            out.push(model.clone());
        }
    }
    if !argv_has(&argv, &["--api-key"]) {
        if let Some(key) = api_key {
            out.push("--api-key".to_owned());
            out.push(key.to_owned());
        }
    }
    out.extend(argv);
    out
}

#[cfg(feature = "agent")]
const AGENT_VALUE_FLAGS: &[&str] = &[
    "--gateway",
    "--base-url",
    "--model",
    "-m",
    "--api-key",
    "--system",
    "-s",
    "--system-file",
    "--prompt",
    "-p",
    "--prompt-file",
    "--events-file",
    "--messages-file",
    "--max-steps",
    "--max-tokens",
    "--max-tool-output",
    "--context-budget-chars",
];

#[cfg(feature = "agent")]
fn argv_has_flag(argv: &[String], flag: &str) -> bool {
    let mut index = 0;
    while index < argv.len() {
        let arg = argv[index].as_str();
        if arg == "--" {
            break;
        }
        if arg == flag {
            return true;
        }
        if AGENT_VALUE_FLAGS.contains(&arg) {
            index += 2;
            continue;
        }
        index += 1;
    }
    false
}

#[cfg(feature = "agent")]
fn argv_flag_value(argv: &[String], flags: &[&str]) -> Option<String> {
    let mut index = 0;
    while index < argv.len() {
        let arg = argv[index].as_str();
        if arg == "--" {
            break;
        }
        if flags.contains(&arg) {
            return argv.get(index + 1).cloned();
        }
        for flag in flags {
            if let Some(rest) = arg.strip_prefix(flag).and_then(|s| s.strip_prefix('=')) {
                return Some(rest.to_owned());
            }
        }
        if AGENT_VALUE_FLAGS.contains(&arg) {
            index += 2;
            continue;
        }
        index += 1;
    }
    None
}

/// Dispatch `faber agent`.
pub fn cmd_agent(args: &AgentArgs) {
    #[cfg(not(feature = "agent"))]
    {
        let _ = args;
        eprintln!("error: `faber agent` requires the `agent` feature (spike build)");
        exit_status::exit_usage();
    }
    #[cfg(feature = "agent")]
    {
        let serve_args = super::mcp::McpServeArgs {
            root: args.root.clone(),
            diagnostics_locale: args.diagnostics_locale.clone(),
        };
        let config = match super::mcp::build_server_config(&serve_args) {
            Ok(config) => config,
            Err(err) => {
                eprintln!("error: faber agent failed to initialize: {err}");
                std::process::exit(1);
            }
        };
        let home = faber_cli::library::user_home_dir().unwrap_or_default();
        let user_section = match faber_cli::library::user_home_dir() {
            Some(home) => read_section_file(&user_config_path(&home)),
            None => AgentSection::default(),
        };
        let cwd = std::env::current_dir().unwrap_or_default();
        let project_section = find_project_manifest(&cwd)
            .map(|path| read_section_file(&path))
            .unwrap_or_default();
        let (section, key) = resolve_effective(&user_section, &project_section, &home);

        let argv = with_defaults(args.argv.clone(), &section, key.as_deref());
        let workspace_roots = config.roots.clone();
        let read_only = argv_has_flag(&args.argv, "--read-only");
        let dispatch = faber_compiler_host::CliDispatch::with_options(
            radix_mcp::Server::new(config),
            read_only,
        );
        let mut workspace_tools = faber_compiler_host::WorkspaceToolConfig::new(workspace_roots);
        if let Some(env_name) = &section.api_key_env {
            workspace_tools.scrub_env_var(env_name.clone());
        }
        faber_compiler_host::register_workspace_tools(&dispatch, workspace_tools);
        faber_compiler_host::register_task_tools(&dispatch);
        let mut subagent_cfg =
            faber_compiler_host::SubagentConfig::new(std::sync::Arc::new(|child_argv| {
                faber_compiler_host::block_on(faber_gen_agent::run_from_argv(child_argv))
            }));
        subagent_cfg.gateway = argv_flag_value(&argv, &["--gateway", "--base-url"]);
        subagent_cfg.model = argv_flag_value(&argv, &["--model", "-m"]);
        subagent_cfg.api_key = argv_flag_value(&argv, &["--api-key"]);
        faber_compiler_host::register_subagent_tool(&dispatch, subagent_cfg);

        let tasks = dispatch.tasks().clone();
        if let Err(err) = dispatch.install() {
            eprintln!("error: faber agent dispatch install failed: {err}");
            std::process::exit(1);
        }
        if !faber_gen_agent::is_available() {
            eprintln!(
                "note: agent library was built without generated sources; \
                 run `faber emit -t rust --library native/agent` into \
                 target/generated-agent/ and rebuild"
            );
        }
        let code = faber_compiler_host::block_on(faber_gen_agent::run_from_argv(argv));
        tasks.cancel_all();
        std::process::exit(i32::try_from(code).unwrap_or(1));
    }
}
