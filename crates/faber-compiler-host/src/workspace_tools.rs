//! Workspace filesystem and bounded shell [`AgentTool`] plugins.
//!
//! All filesystem tools confine paths to the host's canonicalized
//! [`WorkspaceRoots`] (rejecting `..` escapes and symlinks pointing
//! outside the allowed roots), and every tool declares MCP
//! [`ToolAnnotations`] so [`CliDispatch`] enforces `--read-only` at
//! both `tools_list` advertisement and `tools_call` dispatch.

use crate::{AgentTool, CliDispatch, ToolCtx};
use radix_mcp::WorkspaceRoots;
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use std::thread;
use std::time::{Duration, Instant};

#[cfg(test)]
#[path = "workspace_tools_test.rs"]
mod workspace_tools_test;

/// Default wall-clock timeout for `shell` invocations (120 seconds).
pub const DEFAULT_SHELL_TIMEOUT: Duration = Duration::from_secs(120);

/// Default sensitive environment variables stripped from spawned children.
pub(crate) const DEFAULT_SCRUB_ENV_VARS: &[&str] = &[
    "OPENAI_API_KEY",
    "LEGATUS_API_KEY",
    "AIRMADA_MANAGED_LLM_TOKEN",
    "AIRMADA_SKILLS_TOKEN",
];

/// Maximum recursive directory depth for `grep`.
const GREP_MAX_DEPTH: usize = 8;

/// Maximum matching lines returned by `grep`.
const GREP_MAX_HITS: usize = 200;

/// Maximum bytes drained per stream (stdout / stderr) from a `shell` child.
const MAX_SHELL_STREAM_BYTES: usize = 2 * 1024 * 1024;

/// Poll interval while waiting for a bounded `shell` child to exit.
const SHELL_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Configuration shared across the workspace [`AgentTool`] plugins.
#[derive(Clone, Debug)]
pub struct WorkspaceToolConfig {
    /// Allowed canonicalized workspace root directories.
    pub roots: WorkspaceRoots,
    /// Wall-clock timeout enforced on each `shell` invocation.
    pub shell_timeout: Duration,
    /// Environment variable names removed from `shell` child processes.
    pub scrub_env_vars: Vec<String>,
}

impl WorkspaceToolConfig {
    /// Create a workspace tool configuration bound to `roots` with default
    /// shell timeout and secret environment scrubbing.
    #[must_use]
    pub fn new(roots: WorkspaceRoots) -> Self {
        Self {
            roots,
            shell_timeout: DEFAULT_SHELL_TIMEOUT,
            scrub_env_vars: DEFAULT_SCRUB_ENV_VARS
                .iter()
                .map(|name| (*name).to_owned())
                .collect(),
        }
    }

    /// Add an extra environment variable name to strip from `shell` children
    /// (for example a user-configured `api_key_env`).
    pub fn scrub_env_var(&mut self, name: impl Into<String>) {
        let name = name.into();
        if !name.is_empty() && !self.scrub_env_vars.contains(&name) {
            self.scrub_env_vars.push(name);
        }
    }
}

/// Register the six workspace tools (`read_file`, `list_dir`, `grep`,
/// `write_file`, `edit_file`, `shell`) on `dispatch`.
pub fn register_workspace_tools(dispatch: &CliDispatch, config: WorkspaceToolConfig) {
    let shared = Arc::new(config);
    dispatch.register_tool(Arc::new(ReadFileTool {
        config: Arc::clone(&shared),
    }));
    dispatch.register_tool(Arc::new(ListDirTool {
        config: Arc::clone(&shared),
    }));
    dispatch.register_tool(Arc::new(GrepTool {
        config: Arc::clone(&shared),
    }));
    dispatch.register_tool(Arc::new(WriteFileTool {
        config: Arc::clone(&shared),
    }));
    dispatch.register_tool(Arc::new(EditFileTool {
        config: Arc::clone(&shared),
    }));
    dispatch.register_tool(Arc::new(ShellTool { config: shared }));
}

fn writable_annotations(title: &str, idempotent: bool, open_world: bool) -> ToolAnnotations {
    ToolAnnotations {
        title: Some(title.to_owned()),
        read_only_hint: Some(false),
        destructive_hint: Some(true),
        idempotent_hint: Some(idempotent),
        open_world_hint: Some(open_world),
    }
}

pub(crate) fn primary_root(roots: &WorkspaceRoots) -> Result<&Path, String> {
    roots
        .roots()
        .first()
        .map(PathBuf::as_path)
        .ok_or_else(|| "no workspace roots are configured".to_owned())
}

fn contains_canonical(roots: &WorkspaceRoots, canonical: &Path) -> bool {
    roots.roots().iter().any(|root| canonical.starts_with(root))
}

fn resolve_candidate(roots: &WorkspaceRoots, requested: &str) -> Result<PathBuf, String> {
    let primary = primary_root(roots)?;
    let trimmed = requested.trim();
    if trimmed.is_empty() {
        return Err("path must not be empty".to_owned());
    }
    let raw = Path::new(trimmed);
    if raw.is_absolute() {
        Ok(raw.to_path_buf())
    } else {
        Ok(primary.join(raw))
    }
}

pub(crate) fn resolve_existing_path(
    roots: &WorkspaceRoots,
    requested: &str,
) -> Result<PathBuf, String> {
    let candidate = resolve_candidate(roots, requested)?;
    let canonical = fs::canonicalize(&candidate)
        .map_err(|err| format!("unable to resolve path '{requested}': {err}"))?;
    if !contains_canonical(roots, &canonical) {
        return Err(format!(
            "path '{requested}' resolves outside allowed workspace roots"
        ));
    }
    Ok(canonical)
}

fn resolve_existing_dir(roots: &WorkspaceRoots, requested: &str) -> Result<PathBuf, String> {
    let canonical = resolve_existing_path(roots, requested)?;
    if !canonical.is_dir() {
        return Err(format!("path '{requested}' is not a directory"));
    }
    Ok(canonical)
}

fn resolve_writable_file(roots: &WorkspaceRoots, requested: &str) -> Result<PathBuf, String> {
    let candidate = resolve_candidate(roots, requested)?;
    if let Ok(meta) = fs::symlink_metadata(&candidate) {
        if meta.file_type().is_symlink() {
            let target = fs::canonicalize(&candidate).map_err(|_| {
                format!("path '{requested}' is a dangling symlink and cannot be written")
            })?;
            if !contains_canonical(roots, &target) {
                return Err(format!(
                    "path '{requested}' resolves outside allowed workspace roots"
                ));
            }
            if target.is_dir() {
                return Err(format!("path '{requested}' is a directory"));
            }
            return Ok(target);
        }
        let canonical = fs::canonicalize(&candidate)
            .map_err(|err| format!("unable to resolve path '{requested}': {err}"))?;
        if !contains_canonical(roots, &canonical) {
            return Err(format!(
                "path '{requested}' resolves outside allowed workspace roots"
            ));
        }
        if canonical.is_dir() {
            return Err(format!("path '{requested}' is a directory"));
        }
        return Ok(canonical);
    }

    // Target does not exist yet: canonicalize its nearest existing ancestor
    // and ensure no `..` component exists in the trailing suffix.
    let mut existing = candidate.as_path();
    let mut suffix: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            return Err(format!(
                "path '{requested}' has no existing ancestor directory"
            ));
        };
        suffix.push(name.to_os_string());
        let Some(parent) = existing.parent() else {
            return Err(format!(
                "path '{requested}' has no existing ancestor directory"
            ));
        };
        existing = parent;
    }
    for component in candidate.components() {
        if matches!(component, Component::ParentDir) {
            // Re-validate after lexical normalization via the existing ancestor:
            // disallow `..` in uncreated paths so non-existent traversal cannot pass.
            let ancestor_depth = existing.components().count();
            let trailing_has_parent = candidate
                .components()
                .skip(ancestor_depth)
                .any(|part| matches!(part, Component::ParentDir));
            if trailing_has_parent {
                return Err(format!("path '{requested}' escapes workspace"));
            }
            break;
        }
    }
    let canonical_ancestor = fs::canonicalize(existing)
        .map_err(|err| format!("unable to resolve ancestor of '{requested}': {err}"))?;
    if !contains_canonical(roots, &canonical_ancestor) {
        return Err(format!(
            "path '{requested}' resolves outside allowed workspace roots"
        ));
    }
    let mut resolved = canonical_ancestor;
    for part in suffix.into_iter().rev() {
        resolved.push(part);
    }
    Ok(resolved)
}

// Shared across dispatches, while weak entries avoid retaining idle path locks.
static MUTATION_LOCKS: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();

struct MutationLock {
    path: PathBuf,
    lock: Arc<Mutex<()>>,
}

impl MutationLock {
    fn for_path(path: PathBuf) -> Self {
        let registry = MUTATION_LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut entries = registry.lock().unwrap_or_else(|err| err.into_inner());
        let lock = entries
            .get(&path)
            .and_then(Weak::upgrade)
            .unwrap_or_else(|| {
                let lock = Arc::new(Mutex::new(()));
                entries.insert(path.clone(), Arc::downgrade(&lock));
                lock
            });
        Self { path, lock }
    }
}

impl Drop for MutationLock {
    fn drop(&mut self) {
        let registry = MUTATION_LOCKS.get_or_init(|| Mutex::new(HashMap::new()));
        let mut entries = registry.lock().unwrap_or_else(|err| err.into_inner());
        if Arc::strong_count(&self.lock) == 1 {
            entries.remove(&self.path);
        }
    }
}

fn with_mutation_lock<T>(
    roots: &WorkspaceRoots,
    requested: &str,
    operation: impl FnOnce(&Path) -> Result<T, String>,
) -> Result<T, String> {
    loop {
        let target = resolve_writable_file(roots, requested)?;
        let entry = MutationLock::for_path(target.clone());
        let _guard = entry.lock.lock().unwrap_or_else(|err| err.into_inner());
        // Resolution can change while waiting (for example, a file was created).
        // Revalidate the root and retry under the lock for the new destination.
        if resolve_writable_file(roots, requested)? != target {
            continue;
        }
        return operation(&target);
    }
}

fn require_str<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    let Some(value) = args.get(key) else {
        return Err(format!("missing required argument: {key}"));
    };
    value
        .as_str()
        .ok_or_else(|| format!("argument '{key}' must be a string"))
}

fn optional_str<'a>(args: &'a Value, key: &str, default: &'a str) -> Result<&'a str, String> {
    let Some(value) = args.get(key) else {
        return Ok(default);
    };
    if value.is_null() {
        return Ok(default);
    }
    let text = value
        .as_str()
        .ok_or_else(|| format!("argument '{key}' must be a string"))?;
    if text.is_empty() {
        Ok(default)
    } else {
        Ok(text)
    }
}

fn optional_i64(args: &Value, key: &str) -> Result<Option<i64>, String> {
    let Some(value) = args.get(key) else {
        return Ok(None);
    };
    if value.is_null() {
        return Ok(None);
    }
    value
        .as_i64()
        .map(Some)
        .ok_or_else(|| format!("argument '{key}' must be an integer"))
}

fn slice_lines(content: &str, lo: usize, hi: Option<usize>) -> String {
    if content.is_empty() {
        return String::new();
    }
    let trailing_nl = content.ends_with('\n');
    let raw: Vec<&str> = content.split('\n').collect();
    let total = if trailing_nl {
        raw.len().saturating_sub(1)
    } else {
        raw.len()
    };
    if lo > total {
        return String::new();
    }
    let eff_hi = match hi {
        Some(end) if end > 0 && end < total => end,
        _ => total,
    };
    let mut joined = raw[lo - 1..eff_hi].join("\n");
    if eff_hi < total || trailing_nl {
        joined.push('\n');
    }
    joined
}

struct ReadFileTool {
    config: Arc<WorkspaceToolConfig>,
}

impl AgentTool for ReadFileTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "read_file".to_owned(),
            description: "Read UTF-8 text with optional inclusive line bounds.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "start_line": { "type": "integer", "minimum": 1, "default": 1 },
                    "end_line": { "type": "integer", "minimum": 1 }
                },
                "required": ["path"]
            }),
            annotations: ToolAnnotations::read_only("Read File"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let raw_path = require_str(arguments, "path")?;
        let start_line = optional_i64(arguments, "start_line")?;
        let end_line = optional_i64(arguments, "end_line")?;
        let (_, content) = self.config.roots.read_utf8_file(raw_path)?;
        if start_line.is_none() && end_line.is_none() {
            return Ok(content);
        }
        let lo_raw = start_line.unwrap_or(1);
        if lo_raw < 1 {
            return Err("start_line must be >= 1".to_owned());
        }
        let lo = usize::try_from(lo_raw).map_err(|_| "start_line out of range".to_owned())?;
        let hi = match end_line {
            Some(hi_raw) => {
                if hi_raw < lo_raw {
                    return Err("end_line must be >= start_line".to_owned());
                }
                Some(usize::try_from(hi_raw).map_err(|_| "end_line out of range".to_owned())?)
            }
            None => None,
        };
        Ok(slice_lines(&content, lo, hi))
    }
}

struct ListDirTool {
    config: Arc<WorkspaceToolConfig>,
}

impl AgentTool for ListDirTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "list_dir".to_owned(),
            description: "List directory entries.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "default": "." }
                }
            }),
            annotations: ToolAnnotations::read_only("List Directory"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let raw_path = optional_str(arguments, "path", ".")?;
        let dir = resolve_existing_dir(&self.config.roots, raw_path)?;
        let reader = fs::read_dir(&dir).map_err(|err| format!("list_dir failed: {err}"))?;
        let mut names = Vec::new();
        for entry in reader {
            let entry = entry.map_err(|err| format!("list_dir failed: {err}"))?;
            names.push(entry.file_name().to_string_lossy().into_owned());
        }
        names.sort();
        if names.is_empty() {
            return Ok(String::new());
        }
        Ok(format!("{}\n", names.join("\n")))
    }
}

struct GrepTool {
    config: Arc<WorkspaceToolConfig>,
}

impl AgentTool for GrepTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "grep".to_owned(),
            description: "Find literal text in files and return matching lines.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "pattern": { "type": "string", "minLength": 1 },
                    "path": { "type": "string", "default": "." }
                },
                "required": ["pattern"]
            }),
            annotations: ToolAnnotations::read_only("Search Files"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let pattern = require_str(arguments, "pattern")?;
        if pattern.is_empty() {
            return Err("grep failed: pattern must not be empty".to_owned());
        }
        let raw_path = optional_str(arguments, "path", ".")?;
        let start = resolve_existing_path(&self.config.roots, raw_path)?;
        let mut hits = Vec::new();
        grep_walk(&self.config.roots, &start, pattern, 0, &mut hits);
        if hits.is_empty() {
            return Ok("(no matches)".to_owned());
        }
        Ok(hits.join("\n"))
    }
}

fn grep_file(roots: &WorkspaceRoots, path: &Path, pattern: &str, hits: &mut Vec<String>) {
    let Ok(metadata) = fs::metadata(path) else {
        return;
    };
    if !metadata.is_file() || metadata.len() > radix_mcp::roots::MAX_SOURCE_FILE_BYTES {
        return;
    }
    let Ok(content) = fs::read_to_string(path) else {
        return;
    };
    let display = roots.display_relative(path);
    for (idx, line) in content.split('\n').enumerate() {
        if hits.len() >= GREP_MAX_HITS {
            return;
        }
        if line.contains(pattern) {
            hits.push(format!("{display}:{}:{line}", idx + 1));
        }
    }
}

fn grep_walk(
    roots: &WorkspaceRoots,
    path: &Path,
    pattern: &str,
    depth: usize,
    hits: &mut Vec<String>,
) {
    if hits.len() >= GREP_MAX_HITS || depth > GREP_MAX_DEPTH {
        return;
    }
    let Ok(canonical) = fs::canonicalize(path) else {
        return;
    };
    if !contains_canonical(roots, &canonical) {
        return;
    }
    if !canonical.is_dir() {
        grep_file(roots, &canonical, pattern, hits);
        return;
    }
    let Ok(reader) = fs::read_dir(&canonical) else {
        return;
    };
    let mut entries: Vec<(String, PathBuf)> = reader
        .filter_map(Result::ok)
        .map(|entry| {
            (
                entry.file_name().to_string_lossy().into_owned(),
                entry.path(),
            )
        })
        .collect();
    entries.sort_by(|left, right| left.0.cmp(&right.0));
    for (name, child_path) in entries {
        if hits.len() >= GREP_MAX_HITS {
            return;
        }
        if name.starts_with('.') || name == "target" {
            continue;
        }
        grep_walk(roots, &child_path, pattern, depth + 1, hits);
    }
}

struct WriteFileTool {
    config: Arc<WorkspaceToolConfig>,
}

impl AgentTool for WriteFileTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "write_file".to_owned(),
            description: "Create or overwrite a UTF-8 workspace file.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "content": { "type": "string" }
                },
                "required": ["path", "content"]
            }),
            annotations: writable_annotations("Write File", true, false),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let raw_path = require_str(arguments, "path")?;
        let content = require_str(arguments, "content")?;
        with_mutation_lock(&self.config.roots, raw_path, |target| {
            fs::write(target, content).map_err(|err| format!("write_file failed: {err}"))?;
            let display = self.config.roots.display_relative(target);
            Ok(format!("wrote {} bytes to {display}", content.len()))
        })
    }
}

struct EditFileTool {
    config: Arc<WorkspaceToolConfig>,
}

impl AgentTool for EditFileTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "edit_file".to_owned(),
            description: "Replace exactly one occurrence of old_text in a UTF-8 file.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string" },
                    "old_text": { "type": "string", "minLength": 1 },
                    "new_text": { "type": "string" }
                },
                "required": ["path", "old_text", "new_text"]
            }),
            annotations: writable_annotations("Edit File", false, false),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let raw_path = require_str(arguments, "path")?;
        let old_text = require_str(arguments, "old_text")?;
        let new_text = require_str(arguments, "new_text")?;
        if old_text.is_empty() {
            return Err("edit_file failed: old_text must not be empty".to_owned());
        }
        with_mutation_lock(&self.config.roots, raw_path, |target| {
            let (resolved, content) = self.config.roots.read_utf8_file(raw_path)?;
            if resolved != target {
                return Err("edit_file failed: destination changed during resolution".to_owned());
            }
            let matches = content.matches(old_text).count();
            let display = self.config.roots.display_relative(&target);
            if matches == 0 {
                return Err(format!(
                    "edit_file failed: old_text not found in '{display}'"
                ));
            }
            if matches > 1 {
                return Err(format!(
                    "edit_file failed: old_text matched {matches} times in '{display}'; include more surrounding context"
                ));
            }
            let updated = content.replacen(old_text, new_text, 1);
            fs::write(target, updated).map_err(|err| format!("edit_file failed: {err}"))?;
            Ok(format!(
                "edited {display} (replaced {} chars with {} chars)",
                old_text.chars().count(),
                new_text.chars().count()
            ))
        })
    }
}

struct ShellTool {
    config: Arc<WorkspaceToolConfig>,
}

impl AgentTool for ShellTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "shell".to_owned(),
            description: "Run a shell command and return status, stdout and stderr.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string" }
                },
                "required": ["command"]
            }),
            annotations: writable_annotations("Shell", false, true),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let command = require_str(arguments, "command")?;
        let cwd = primary_root(&self.config.roots)?;
        run_bounded_shell(
            command,
            cwd,
            self.config.shell_timeout,
            &self.config.scrub_env_vars,
        )
    }
}

pub(crate) fn drain_bounded<R: Read + Send + 'static>(reader: R) -> thread::JoinHandle<String> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        let mut limited = reader.take((MAX_SHELL_STREAM_BYTES + 1) as u64);
        drop(limited.read_to_end(&mut buf));
        let truncated = buf.len() > MAX_SHELL_STREAM_BYTES;
        if truncated {
            buf.truncate(MAX_SHELL_STREAM_BYTES);
        }
        let mut text = String::from_utf8_lossy(&buf).into_owned();
        if truncated {
            text.push_str("\n... [stream output truncated]");
        }
        text
    })
}

fn run_bounded_shell(
    command: &str,
    cwd: &Path,
    timeout: Duration,
    scrub_env_vars: &[String],
) -> Result<String, String> {
    let mut cmd = Command::new("sh");
    cmd.args(["-c", command])
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for var in scrub_env_vars {
        cmd.env_remove(var);
    }
    let mut child = cmd.spawn().map_err(|err| format!("shell failed: {err}"))?;
    let stdout_handle = child.stdout.take().map(drain_bounded);
    let stderr_handle = child.stderr.take().map(drain_bounded);

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break Some(status),
            Ok(None) => {
                if Instant::now() >= deadline {
                    drop(child.kill());
                    drop(child.wait());
                    break None;
                }
                thread::sleep(SHELL_POLL_INTERVAL);
            }
            Err(err) => {
                drop(child.kill());
                drop(child.wait());
                return Err(format!("shell failed: {err}"));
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
        return Err(format!(
            "shell failed: command timed out after {}ms\nstdout:\n{stdout}\nstderr:\n{stderr}",
            timeout.as_millis()
        ));
    };
    let code = exit_status.code().unwrap_or(-1);
    Ok(format!(
        "exit: {code}\nstdout:\n{stdout}\nstderr:\n{stderr}"
    ))
}
