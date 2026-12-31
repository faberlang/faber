//! Prepare the agent and its workspace tools for a caller-owned host.
//!
//! Preparation resolves product configuration but does not install a process-global host.

use std::path::{Path, PathBuf};

pub mod hosted;

/// Inputs for preparing an agent session.
#[derive(Debug, Default)]
pub struct AgentOptions {
    /// Allowed workspace roots; an empty list selects the current directory.
    pub roots: Vec<PathBuf>,
    /// Explicit library home for this host’s compiler services.
    pub library_home: Option<PathBuf>,
    /// Diagnostic message locale.
    pub diagnostics_locale: Option<String>,
    /// Arguments passed to the generated agent.
    pub argv: Vec<String>,
}

/// A prepared session. Register additional tools on its dispatch before calling `run`.
pub struct PreparedAgent {
    dispatch: faber_compiler_host::CliDispatch,
    network: faber_compiler_host::NetworkHandle,
    argv: Vec<String>,
    roots: radix_mcp::WorkspaceRoots,
    library_home: Option<PathBuf>,
    diagnostics_locale: Option<String>,
    api_key_env: Option<String>,
    hosted: bool,
}

impl PreparedAgent {
    /// The shared registry and dispatch used by this session.
    pub fn dispatch(&self) -> &faber_compiler_host::CliDispatch {
        &self.dispatch
    }

    /// Register the workspace-confined `faber_test` tool using `faber_bin`
    /// (typically `std::env::current_exe()` in the `faber` CLI).
    pub fn register_test_tool(&self, faber_bin: PathBuf) {
        faber_compiler_host::register_test_tool(&self.dispatch, self.cli_config(faber_bin));
    }

    /// Register device-aware execution of workspace files and packages.
    pub fn register_run_tool(&self, faber_bin: PathBuf) {
        faber_compiler_host::register_run_tool(&self.dispatch, self.cli_config(faber_bin));
    }

    fn cli_config(&self, faber_bin: PathBuf) -> faber_compiler_host::CliToolConfig {
        let mut cfg = faber_compiler_host::CliToolConfig::new(faber_bin, self.roots.clone());
        cfg.library_home = self.library_home.clone();
        cfg.diagnostics_locale = self.diagnostics_locale.clone();
        if let Some(env_name) = &self.api_key_env {
            cfg.scrub_env_var(env_name.clone());
        }
        if self.hosted {
            cfg.scrub_env_var("LEGATUS_API_KEY");
            cfg.scrub_env_var("OPENAI_API_KEY");
        }
        cfg
    }

    /// Install the composed host once. Returns an error if one is already installed.
    pub fn install(self) -> Result<InstalledAgent, String> {
        let tasks = self.dispatch.tasks().clone();
        self.dispatch.install().map_err(|error| error.to_string())?;
        Ok(InstalledAgent {
            argv: self.argv,
            tasks,
            network: self.network,
        })
    }

    /// Install the host and return the agent's completion status.
    pub fn run(self) -> Result<i32, String> {
        Ok(self.install()?.run())
    }
}

/// A session whose host has been installed in this process.
pub struct InstalledAgent {
    argv: Vec<String>,
    tasks: faber_compiler_host::TaskSupervisor,
    network: faber_compiler_host::NetworkHandle,
}

impl InstalledAgent {
    /// Run the generated agent and return its completion status.
    pub fn run(self) -> i32 {
        let code = faber_compiler_host::block_on(faber_gen_agent::run_from_argv(self.argv));
        self.tasks.cancel_all();
        self.network.shutdown_all();
        i32::try_from(code).unwrap_or(1)
    }
}

/// Prepare compiler and workspace tools without installing a process-global host.
///
/// Project configuration can choose a model, but gateway and credentials come only from
/// user configuration. The host enforces `--read-only` and workspace root restrictions.
/// Returns an error if the roots or diagnostic locale cannot be resolved.
pub fn prepare(options: AgentOptions) -> Result<PreparedAgent, String> {
    prepare_internal(options, true)
}

fn prepare_internal(options: AgentOptions, legacy_spawn: bool) -> Result<PreparedAgent, String> {
    let diagnostics_locale = options.diagnostics_locale.clone();
    let config = crate::mcp_service::build_server_config(crate::mcp_service::ServiceOptions {
        roots: options.roots,
        diagnostics_locale: options.diagnostics_locale,
        library_home: options.library_home,
    })?;
    let roots = config.roots.clone();
    let library_home = config.compiler_config.library_home.clone();
    let home = crate::library::user_home_dir().unwrap_or_default();
    let user_section = crate::library::user_home_dir()
        .map(|home| read_section_file(&user_config_path(&home)))
        .unwrap_or_default();
    let cwd = std::env::current_dir().unwrap_or_default();
    let project_section = find_project_manifest(&cwd)
        .map(|path| read_section_file(&path))
        .unwrap_or_default();
    let (section, key) = resolve_effective(&user_section, &project_section, &home);
    let argv = with_defaults(options.argv.clone(), &section, key.as_deref());
    let read_only = argv_has_flag(&options.argv, "--read-only");
    let mut workspace_tools = faber_compiler_host::WorkspaceToolConfig::new(roots.clone());
    if let Some(env_name) = &section.api_key_env {
        workspace_tools.scrub_env_var(env_name.clone());
    }
    if !legacy_spawn {
        workspace_tools.scrub_env_var("LEGATUS_API_KEY");
        workspace_tools.scrub_env_var("OPENAI_API_KEY");
    }
    let dispatch =
        faber_compiler_host::CliDispatch::with_options(radix_mcp::Server::new(config), read_only);
    faber_compiler_host::register_workspace_tools(&dispatch, workspace_tools);
    faber_compiler_host::register_task_tools(&dispatch);
    let network = faber_compiler_host::register_network_tools(
        &dispatch,
        faber_compiler_host::NetworkConfig::default(),
    );
    if legacy_spawn {
        let mut subagent_cfg =
            faber_compiler_host::SubagentConfig::new(std::sync::Arc::new(|child_argv| {
                faber_compiler_host::block_on(faber_gen_agent::run_from_argv(child_argv))
            }));
        subagent_cfg.gateway = argv_flag_value(&argv, &["--gateway", "--base-url"]);
        subagent_cfg.model = argv_flag_value(&argv, &["--model", "-m"]);
        subagent_cfg.api_key = argv_flag_value(&argv, &["--api-key"]);
        faber_compiler_host::register_subagent_tool(&dispatch, subagent_cfg);
    }
    Ok(PreparedAgent {
        dispatch,
        network,
        argv,
        roots,
        library_home,
        diagnostics_locale,
        api_key_env: section.api_key_env,
        hosted: !legacy_spawn,
    })
}

/// One `[agent]` config section (all fields optional).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct AgentSection {
    gateway: Option<String>,
    model: Option<String>,
    api_key_env: Option<String>,
    api_key_file: Option<String>,
}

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

fn read_section_file(path: &Path) -> AgentSection {
    match std::fs::read_to_string(path) {
        Ok(text) => parse_agent_section(&text),
        Err(_) => AgentSection::default(),
    }
}

fn user_config_path(home: &Path) -> PathBuf {
    home.join(".faber").join("config.toml")
}

fn find_project_manifest(start: &Path) -> Option<PathBuf> {
    for ancestor in start.ancestors() {
        let candidate = ancestor.join("faber.toml");
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn choose(project: &Option<String>, user: &Option<String>) -> Option<String> {
    project.clone().or_else(|| user.clone())
}

fn expand_user_path(raw: &str, home: &Path) -> PathBuf {
    if raw == "~" {
        return home.to_path_buf();
    }
    match raw.strip_prefix("~/") {
        Some(rest) => home.join(rest),
        None => PathBuf::from(raw),
    }
}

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

fn argv_has(argv: &[String], flags: &[&str]) -> bool {
    argv.iter().any(|arg| {
        flags.contains(&arg.as_str())
            || flags.iter().any(|flag| {
                arg.strip_prefix(flag)
                    .is_some_and(|rest| rest.starts_with('='))
            })
    })
}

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

#[cfg(test)]
#[path = "agent_test.rs"]
mod agent_test;
