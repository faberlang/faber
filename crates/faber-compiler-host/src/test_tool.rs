//! Workspace-confined `faber_test` [`AgentTool`] plugin.
//!
//! Runs `faber test --json` on a single `.fab` / `.proba` file, a package
//! directory, or a list of files/directories concurrently in parallel,
//! confining every path to [`WorkspaceRoots`], scrubbing sensitive env vars,
//! and enforcing a bounded wall-clock timeout per target invocation.

pub use crate::cli_tool::{
    CliToolConfig as TestToolConfig, DEFAULT_TIMEOUT as DEFAULT_TEST_TIMEOUT,
};
use crate::workspace_tools::resolve_existing_path;
use crate::{AgentTool, CliDispatch, ToolCtx};
use radix_mcp::WorkspaceRoots;
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

#[cfg(test)]
#[path = "test_tool_test.rs"]
mod test_tool_test;

/// Maximum number of targets executed concurrently in one multi-path `faber_test` call.
const MAX_PARALLEL_TARGETS: usize = 4;

/// Maximum number of targets accepted in one multi-path `faber_test` call.
const MAX_TEST_PATHS: usize = 64;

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
        if items.len() > MAX_TEST_PATHS {
            return Err(format!(
                "argument 'paths' accepts at most {MAX_TEST_PATHS} entries (got {})",
                items.len()
            ));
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
        filter: optional_nonempty_str(args, "name_filter")?,
        suite: optional_nonempty_str(args, "suite")?,
        name: optional_nonempty_str(args, "test_name")?,
        tag: optional_nonempty_str(args, "tag")?,
        fail_fast: optional_bool(args, "fail_fast")?,
        list: optional_bool(args, "list_only")?,
        jobs: optional_pos_u64(args, "jobs_per_target")?,
        timeout_secs: optional_pos_u64(args, "test_timeout_secs")?,
    })
}

fn build_test_args(config: &TestToolConfig, query: &TestQuery, target: &Path) -> Vec<String> {
    let mut argv = vec!["--json".to_owned()];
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

fn run_one_target(
    config: &TestToolConfig,
    query: &TestQuery,
    label: &str,
    target: &Path,
    control: Option<&crate::TaskControl>,
    processes: &crate::cli_tool::ProcessTracking,
) -> Value {
    let mut cmd = match config.command("test") {
        Ok(cmd) => cmd,
        Err(err) => return json!({"target":label,"success":false,"error":err.to_string()}),
    };
    cmd.args(build_test_args(config, query, target));
    let result = match config.execute(cmd, control, processes) {
        Ok(result) => result,
        Err(err) => return json!({"target":label,"success":false,"error":err.to_string()}),
    };
    let stderr = result.stderr.text;
    let Some(status) = result.status else {
        return json!({"target":label,"success":false,"error":format!("faber test timed out after {}ms",config.timeout.as_millis()),"stderr":stderr.trim()});
    };
    if result.stdout.truncated {
        return json!({"target":label,"success":false,"error":"incomplete or oversized faber test report","stderr":stderr.trim()});
    }
    let stdout = result.stdout.text;
    let exit_code = status.code().unwrap_or(-1);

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
            description: "Run tests in a file or package, or across parallel paths. Omit both to test the current directory.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "paths": { "type": "array", "items": { "type": "string" }, "minItems": 1, "maxItems": MAX_TEST_PATHS },
                    "name_filter": { "type": "string" },
                    "suite": { "type": "string" },
                    "test_name": { "type": "string" },
                    "tag": { "type": "string" },
                    "fail_fast": { "type": "boolean" },
                    "list_only": { "type": "boolean" },
                    "jobs_per_target": { "type": "integer", "minimum": 1 },
                    "test_timeout_secs": { "type": "integer", "minimum": 1 }
                }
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

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        self.call_controlled(ctx, arguments, &crate::ToolInvocation::default())
    }

    fn call_controlled(
        &self,
        _ctx: &ToolCtx,
        arguments: &Value,
        invocation: &crate::ToolInvocation,
    ) -> Result<String, String> {
        let query = parse_query(&self.config.roots, arguments)?;
        let out = if !query.multi {
            let (label, path) = &query.targets[0];
            run_one_target(
                &self.config,
                &query,
                label,
                path,
                invocation.control.as_ref(),
                &invocation.processes,
            )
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
                            local.push((
                                idx,
                                run_one_target(
                                    config,
                                    query,
                                    label,
                                    path,
                                    invocation.control.as_ref(),
                                    &invocation.processes,
                                ),
                            ));
                        }
                        local
                    }));
                }
                for handle in handles {
                    match handle.join() {
                        Ok(batch) => indexed.extend(batch),
                        Err(_) => invocation
                            .processes
                            .unconfirmed("test worker did not settle".into()),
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
