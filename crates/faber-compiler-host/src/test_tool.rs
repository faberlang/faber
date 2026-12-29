//! Workspace-confined `faber_test` [`AgentTool`] plugin.
//!
//! Runs `faber test --json` on a single `.fab` / `.proba` file, a package
//! directory, or a list of files/directories concurrently in parallel,
//! confining every path to [`WorkspaceRoots`], scrubbing sensitive env vars,
//! and enforcing a bounded wall-clock timeout per target invocation.

use crate::workspace_tools::{
    DEFAULT_SCRUB_ENV_VARS, drain_bounded, primary_root, resolve_existing_path,
};
use crate::{AgentTool, CliDispatch, ToolCtx};
use radix_mcp::WorkspaceRoots;
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(test)]
#[path = "test_tool_test.rs"]
mod test_tool_test;

/// Default wall-clock timeout per target `faber test` invocation (120 seconds).
pub const DEFAULT_TEST_TIMEOUT: Duration = Duration::from_secs(120);

/// Maximum number of targets executed concurrently in one multi-path `faber_test` call.
const MAX_PARALLEL_TARGETS: usize = 4;

/// Poll interval while waiting for a bounded `faber test` child to exit.
const POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Configuration for the [`register_test_tool`] `faber_test` plugin.
#[derive(Clone, Debug)]
pub struct TestToolConfig {
    /// Path to the `faber` executable invoked for `faber test --json`.
    pub faber_bin: PathBuf,
    /// Allowed canonicalized workspace root directories.
    pub roots: WorkspaceRoots,
    /// Optional `--library-home` directory forwarded to `faber test`.
    pub library_home: Option<PathBuf>,
    /// Optional `--diagnostics-locale` forwarded to `faber test`.
    pub diagnostics_locale: Option<String>,
    /// Wall-clock timeout enforced per target invocation.
    pub timeout: Duration,
    /// Environment variable names stripped from child `faber test` processes.
    pub scrub_env_vars: Vec<String>,
}

impl TestToolConfig {
    /// Create a test tool configuration bound to `faber_bin` and `roots`.
    #[must_use]
    pub fn new(faber_bin: PathBuf, roots: WorkspaceRoots) -> Self {
        Self {
            faber_bin,
            roots,
            library_home: None,
            diagnostics_locale: None,
            timeout: DEFAULT_TEST_TIMEOUT,
            scrub_env_vars: DEFAULT_SCRUB_ENV_VARS
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
        }
    }

    /// Add an extra environment variable name to strip from `faber test` children.
    pub fn scrub_env_var(&mut self, name: impl Into<String>) {
        let name = name.into();
        if !name.is_empty() && !self.scrub_env_vars.contains(&name) {
            self.scrub_env_vars.push(name);
        }
    }
}

/// Register the `faber_test` plugin on `dispatch`.
pub fn register_test_tool(dispatch: &CliDispatch, config: TestToolConfig) {
    dispatch.register_tool(Arc::new(FaberTestTool {
        config: Arc::new(config),
    }));
}

struct FaberTestTool {
    config: Arc<TestToolConfig>,
}

struct TestQuery {
    targets: Vec<(String, PathBuf)>,
    multi: bool,
    filter: Option<String>,
    suite: Option<String>,
    name: Option<String>,
    tag: Option<String>,
    fail_fast: bool,
    list: bool,
    jobs: Option<u64>,
    timeout_secs: Option<u64>,
}

fn optional_nonempty_str(args: &Value, key: &str) -> Result<Option<String>, String> {
    let Some(value) = args.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let text = value
        .as_str()
        .ok_or_else(|| format!("argument '{key}' must be a string"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_owned()))
    }
}

fn optional_bool(args: &Value, key: &str) -> Result<bool, String> {
    let Some(value) = args.get(key) else {
        return Ok(false);
    };
    if value.is_null() {
        return Ok(false);
    }
    value
        .as_bool()
        .ok_or_else(|| format!("argument '{key}' must be a boolean"))
}

fn optional_pos_u64(args: &Value, key: &str) -> Result<Option<u64>, String> {
    let Some(value) = args.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    let Some(raw) = value.as_i64() else {
        return Err(format!("argument '{key}' must be an integer"));
    };
    if raw < 1 {
        return Err(format!("argument '{key}' must be >= 1"));
    }
    u64::try_from(raw)
        .map(Some)
        .map_err(|_| format!("argument '{key}' out of range"))
}

fn parse_targets(
    roots: &WorkspaceRoots,
    args: &Value,
) -> Result<(Vec<(String, PathBuf)>, bool), String> {
    let single = optional_nonempty_str(args, "path")?;
    let multi_val = args.get("paths").filter(|v| !v.is_null());
    if single.is_some() && multi_val.is_some() {
        return Err("pass either 'path' or 'paths', not both".to_owned());
    }
    if let Some(paths_val) = multi_val {
        let Some(items) = paths_val.as_array() else {
            return Err("argument 'paths' must be an array of strings".to_owned());
        };
        if items.is_empty() {
            return Err("argument 'paths' must not be empty".to_owned());
        }
        let mut resolved = Vec::with_capacity(items.len());
        for item in items {
            let Some(raw) = item.as_str().map(str::trim).filter(|s| !s.is_empty()) else {
                return Err("every entry in 'paths' must be a non-empty string".to_owned());
            };
            let canonical = resolve_existing_path(roots, raw)?;
            let label = roots.display_relative(&canonical);
            resolved.push((label, canonical));
        }
        return Ok((resolved, true));
    }
    let raw = single.as_deref().unwrap_or(".");
    let canonical = resolve_existing_path(roots, raw)?;
    let label = roots.display_relative(&canonical);
    Ok((vec![(label, canonical)], false))
}

fn parse_query(roots: &WorkspaceRoots, args: &Value) -> Result<TestQuery, String> {
    let (targets, multi) = parse_targets(roots, args)?;
    Ok(TestQuery {
        targets,
        multi,
        filter: optional_nonempty_str(args, "filter")?,
        suite: optional_nonempty_str(args, "suite")?,
        name: optional_nonempty_str(args, "name")?,
        tag: optional_nonempty_str(args, "tag")?,
        fail_fast: optional_bool(args, "fail_fast")?,
        list: optional_bool(args, "list")?,
        jobs: optional_pos_u64(args, "jobs")?,
        timeout_secs: optional_pos_u64(args, "timeout_secs")?,
    })
}

fn build_test_args(config: &TestToolConfig, query: &TestQuery, target: &Path) -> Vec<String> {
    let mut argv = vec!["test".to_owned(), "--json".to_owned()];
    if let Some(home) = &config.library_home {
        argv.push("--library-home".to_owned());
        argv.push(home.display().to_string());
    }
    if let Some(locale) = &config.diagnostics_locale {
        argv.push("--diagnostics-locale".to_owned());
        argv.push(locale.clone());
    }
    if let Some(filter) = &query.filter {
        argv.push("--filter".to_owned());
        argv.push(filter.clone());
    }
    if let Some(suite) = &query.suite {
        argv.push("--suite".to_owned());
        argv.push(suite.clone());
    }
    if let Some(name) = &query.name {
        argv.push("--name".to_owned());
        argv.push(name.clone());
    }
    if let Some(tag) = &query.tag {
        argv.push("--tag".to_owned());
        argv.push(tag.clone());
    }
    if query.fail_fast {
        argv.push("--fail-fast".to_owned());
    }
    if query.list {
        argv.push("--list".to_owned());
    }
    if let Some(jobs) = query.jobs {
        argv.push("--jobs".to_owned());
        argv.push(jobs.to_string());
    }
    if let Some(secs) = query.timeout_secs {
        argv.push("--test-timeout".to_owned());
        argv.push(secs.to_string());
    }
    argv.push(target.display().to_string());
    argv
}

fn run_one_target(config: &TestToolConfig, query: &TestQuery, label: &str, target: &Path) -> Value {
    let cwd = match primary_root(&config.roots) {
        Ok(root) => root,
        Err(err) => {
            return json!({
                "target": label,
                "success": false,
                "error": err,
            });
        }
    };
    let argv = build_test_args(config, query, target);
    let mut cmd = Command::new(&config.faber_bin);
    cmd.args(&argv)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for var in &config.scrub_env_vars {
        cmd.env_remove(var);
    }
    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            return json!({
                "target": label,
                "success": false,
                "error": format!("failed to spawn faber test: {err}"),
            });
        }
    };
    let stdout_handle = child.stdout.take().map(drain_bounded);
    let stderr_handle = child.stderr.take().map(drain_bounded);

    let deadline = Instant::now() + config.timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    drop(child.kill());
                    drop(child.wait());
                    break None;
                }
                thread::sleep(POLL_INTERVAL);
            }
            Err(err) => {
                drop(child.kill());
                drop(child.wait());
                return json!({
                    "target": label,
                    "success": false,
                    "error": format!("failed waiting on faber test: {err}"),
                });
            }
        }
    };

    let stdout = stdout_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    let Some(exit_status) = status else {
        return json!({
            "target": label,
            "success": false,
            "error": format!("faber test timed out after {}ms", config.timeout.as_millis()),
            "stderr": stderr.trim(),
        });
    };
    let exit_code = exit_status.code().unwrap_or(-1);

    if let Ok(Value::Object(mut report)) = serde_json::from_str::<Value>(stdout.trim()) {
        report.insert("target".to_owned(), Value::String(label.to_owned()));
        if !stderr.trim().is_empty() {
            report.insert("stderr".to_owned(), Value::String(stderr.trim().to_owned()));
        }
        return Value::Object(report);
    }

    let mut diag = Map::new();
    diag.insert("target".to_owned(), Value::String(label.to_owned()));
    diag.insert("success".to_owned(), Value::Bool(false));
    diag.insert("exit_code".to_owned(), Value::from(exit_code));
    let message = if !stderr.trim().is_empty() {
        stderr.trim().to_owned()
    } else if !stdout.trim().is_empty() {
        stdout.trim().to_owned()
    } else {
        format!("faber test exited with status {exit_code} without JSON output")
    };
    diag.insert("diagnostics".to_owned(), Value::String(message));
    Value::Object(diag)
}

fn aggregate_reports(reports: Vec<Value>) -> Value {
    let mut passed = 0u64;
    let mut failed = 0u64;
    let mut blocked = 0u64;
    let mut skipped = 0u64;
    let mut all_ok = true;
    for report in &reports {
        passed = passed.saturating_add(report.get("passed").and_then(Value::as_u64).unwrap_or(0));
        failed = failed.saturating_add(report.get("failed").and_then(Value::as_u64).unwrap_or(0));
        blocked =
            blocked.saturating_add(report.get("blocked").and_then(Value::as_u64).unwrap_or(0));
        skipped =
            skipped.saturating_add(report.get("skipped").and_then(Value::as_u64).unwrap_or(0));
        if report.get("success").and_then(Value::as_bool) != Some(true) {
            all_ok = false;
        }
    }
    json!({
        "success": all_ok,
        "passed": passed,
        "failed": failed,
        "blocked": blocked,
        "skipped": skipped,
        "targets": reports,
    })
}

impl AgentTool for FaberTestTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "faber_test".to_owned(),
            description: "Run Faber `+++ faber test` or `.proba` test cases for a single file, package directory, or multiple files in parallel via `faber test --json`."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-confined .fab/.proba file or package directory (mutually exclusive with 'paths'; defaults to '.')"
                    },
                    "paths": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Multiple workspace-confined files or directories to test concurrently in parallel (mutually exclusive with 'path')"
                    },
                    "filter": {
                        "type": "string",
                        "description": "Substring filter on suite/name or test title"
                    },
                    "suite": {
                        "type": "string",
                        "description": "Exact slash-joined suite path to select"
                    },
                    "name": {
                        "type": "string",
                        "description": "Exact test case name to select"
                    },
                    "tag": {
                        "type": "string",
                        "description": "Exact test tag modifier to select"
                    },
                    "fail_fast": {
                        "type": "boolean",
                        "description": "Stop after the first failed or blocked test case"
                    },
                    "list": {
                        "type": "boolean",
                        "description": "List matching test cases without executing them"
                    },
                    "jobs": {
                        "type": "integer",
                        "description": "Maximum concurrent forked test cases per target (>= 1)"
                    },
                    "timeout_secs": {
                        "type": "integer",
                        "description": "Per-test wall-clock timeout in seconds (>= 1)"
                    }
                },
                "required": []
            }),
            annotations: ToolAnnotations {
                title: Some("Run Faber Tests".to_owned()),
                read_only_hint: Some(false),
                destructive_hint: Some(false),
                idempotent_hint: Some(true),
                open_world_hint: Some(false),
            },
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let query = parse_query(&self.config.roots, arguments)?;
        let out = if !query.multi {
            let (label, path) = &query.targets[0];
            run_one_target(&self.config, &query, label, path)
        } else {
            let workers = query.targets.len().min(MAX_PARALLEL_TARGETS).max(1);
            let next = AtomicUsize::new(0);
            let mut indexed: Vec<(usize, Value)> = Vec::with_capacity(query.targets.len());
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(workers);
                for _ in 0..workers {
                    let config = &self.config;
                    let query = &query;
                    let next = &next;
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        loop {
                            let idx = next.fetch_add(1, Ordering::Relaxed);
                            let Some((label, path)) = query.targets.get(idx) else {
                                break;
                            };
                            local.push((idx, run_one_target(config, query, label, path)));
                        }
                        local
                    }));
                }
                for handle in handles {
                    if let Ok(batch) = handle.join() {
                        indexed.extend(batch);
                    }
                }
            });
            indexed.sort_by_key(|(idx, _)| *idx);
            let ordered: Vec<Value> = indexed.into_iter().map(|(_, report)| report).collect();
            aggregate_reports(ordered)
        };
        serde_json::to_string_pretty(&out).map_err(|err| err.to_string())
    }
}
