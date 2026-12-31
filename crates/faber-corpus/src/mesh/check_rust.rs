//! Persistent FCH1 Rust (`rustc --edition 2021 --emit=metadata`) check worker.
//!
//! Probes `rustc --version` once at construction, optionally loads or lazily builds
//! precompiled `faber` / `faber_gen_norma` `.rlib` artifacts in a caller-supplied
//! cache directory, and checks emitted `.rs` packages via `faber-leaf::process_pool`
//! without spawning Cargo per case.

#[cfg(test)]
#[path = "check_rust_test.rs"]
mod check_rust_test;

#[path = "check_rust_cache.rs"]
mod check_rust_cache;
#[path = "check_rust_support.rs"]
mod check_rust_support;

use super::protocol::{
    MAX_WIRE_PAYLOAD_BYTES, TargetCapability, TargetJobRequest, TargetJobResponse, Tier,
};
use super::target_worker::{TargetChecker, error_response, ok_response, timeout_response};
use super::target_worker_pool::elapsed_ms;
pub(super) use check_rust_cache::ensure_cached_runtime;
#[cfg(test)]
use check_rust_cache::runtime_cache_key;
use check_rust_support::{RunOutcome, compact_diagnostics, probe_rustc, run_rustc};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Prebuilt runtime `.rlib` paths passed to `rustc` via `-L dependency=` and `--extern`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RuntimeLibs {
    pub(crate) deps_dir: PathBuf,
    pub(crate) faber_rlib: PathBuf,
    #[serde(default)]
    pub(crate) norma_rlib: Option<PathBuf>,
    #[serde(default)]
    pub(crate) linked_paths: Vec<String>,
    #[serde(default)]
    pub(crate) linked_libs: Vec<String>,
}

impl RuntimeLibs {
    pub(super) fn is_valid(&self, need_norma: bool) -> bool {
        self.deps_dir.is_dir()
            && self.faber_rlib.is_file()
            && (!need_norma || self.norma_rlib.as_ref().is_some_and(|p| p.is_file()))
    }
}

/// Caller-supplied inputs for lazy one-time caching of runtime `.rlib` artifacts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RuntimeCacheSpec {
    pub(crate) cache_dir: PathBuf,
    pub(crate) runtime_crate_dir: PathBuf,
    pub(crate) norma_crate_dir: Option<PathBuf>,
    pub(crate) features: Vec<String>,
}

enum RuntimeSource {
    Standalone,
    Prebuilt(RuntimeLibs),
    Cache(RuntimeCacheSpec),
}

/// Check-tier worker invoking `rustc --edition 2021 --emit=metadata` directly.
pub(crate) struct RustChecker {
    rustc_bin: String,
    toolchain_id: Option<String>,
    version_sig: Option<String>,
    runtime: RuntimeSource,
    /// Caches runtime resolution (including the first build error) so subsequent jobs fail fast.
    cached_runtime: Mutex<Option<Result<RuntimeLibs, String>>>,
}

impl RustChecker {
    /// Construct a checker probing `rustc` from `PATH`. Pass `None` for standalone std-only mode.
    #[must_use]
    pub(crate) fn new(runtime_libs: Option<RuntimeLibs>) -> Self {
        Self::with_rustc_bin("rustc", runtime_libs)
    }

    /// Construct a checker that lazily loads or builds runtime `.rlib`s once into `spec.cache_dir`.
    #[must_use]
    pub(crate) fn with_runtime_cache(spec: RuntimeCacheSpec) -> Self {
        let (toolchain_id, version_sig) = probe_rustc("rustc");
        Self {
            rustc_bin: "rustc".to_owned(),
            toolchain_id,
            version_sig,
            runtime: RuntimeSource::Cache(spec),
            cached_runtime: Mutex::new(None),
        }
    }

    pub(super) fn with_rustc_bin(rustc_bin: &str, runtime_libs: Option<RuntimeLibs>) -> Self {
        let (toolchain_id, version_sig) = probe_rustc(rustc_bin);
        let runtime = runtime_libs.map_or(RuntimeSource::Standalone, RuntimeSource::Prebuilt);
        Self {
            rustc_bin: rustc_bin.to_owned(),
            toolchain_id,
            version_sig,
            runtime,
            cached_runtime: Mutex::new(None),
        }
    }

    fn resolve_runtime(&self, need_norma: bool) -> Result<Option<RuntimeLibs>, String> {
        match &self.runtime {
            RuntimeSource::Standalone => Ok(None),
            RuntimeSource::Prebuilt(libs) => {
                if libs.is_valid(need_norma) {
                    Ok(Some(libs.clone()))
                } else {
                    Err("configured runtime `.rlib` artifacts are missing".to_owned())
                }
            }
            RuntimeSource::Cache(spec) => {
                let mut guard = self
                    .cached_runtime
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let build_norma = spec.norma_crate_dir.is_some();
                match guard.as_ref() {
                    Some(Ok(libs)) if libs.is_valid(need_norma) => {
                        return Ok(Some(libs.clone()));
                    }
                    Some(Ok(libs)) if !build_norma && libs.is_valid(false) => {
                        return Err("cached runtime `.rlib` artifacts are incomplete".to_owned());
                    }
                    Some(Err(err)) => return Err(err.clone()),
                    _ => {}
                }
                let sig = self.version_sig.as_deref().unwrap_or("");
                let libs = match ensure_cached_runtime(spec, sig, build_norma) {
                    Ok(libs) => libs,
                    Err(err) => {
                        *guard = Some(Err(err.clone()));
                        return Err(err);
                    }
                };
                if !libs.is_valid(need_norma) {
                    let err = "cached runtime `.rlib` artifacts are incomplete".to_owned();
                    if libs.is_valid(false) {
                        *guard = Some(Ok(libs));
                    } else {
                        *guard = Some(Err(err.clone()));
                    }
                    return Err(err);
                }
                *guard = Some(Ok(libs.clone()));
                Ok(Some(libs))
            }
        }
    }
}

impl TargetChecker for RustChecker {
    fn capabilities(&self) -> Vec<TargetCapability> {
        let Some(toolchain_id) = &self.toolchain_id else {
            return Vec::new();
        };
        vec![TargetCapability {
            target: "rust".to_owned(),
            tiers: vec![Tier::Check],
            toolchain_id: toolchain_id.clone(),
            max_payload_bytes: u64::try_from(MAX_WIRE_PAYLOAD_BYTES).unwrap_or(u64::MAX),
        }]
    }

    fn check(&self, request: &TargetJobRequest) -> TargetJobResponse {
        let started = Instant::now();
        if self.toolchain_id.is_none() {
            return error_response(
                &request.job_id,
                "check",
                "rustc toolchain unavailable",
                elapsed_ms(started),
            );
        }
        let staging = match tempfile::tempdir() {
            Ok(dir) => dir,
            Err(err) => {
                return error_response(
                    &request.job_id,
                    "check",
                    format!("failed to create scratch directory: {err}"),
                    elapsed_ms(started),
                );
            }
        };
        let staged = match stage_request_files(staging.path(), request) {
            Ok(v) => v,
            Err(msg) => return error_response(&request.job_id, "check", msg, elapsed_ms(started)),
        };
        let runtime_libs = if staged.uses_faber || staged.uses_norma {
            match self.resolve_runtime(staged.uses_norma) {
                Ok(libs) => libs,
                Err(msg) => {
                    return error_response(&request.job_id, "check", msg, elapsed_ms(started));
                }
            }
        } else {
            None
        };
        let crate_type = select_crate_type(request, &staged.entry_source);
        let raw_name = if request.case_id.is_empty() {
            &request.job_id
        } else {
            &request.case_id
        };
        let crate_name = sanitize_crate_name(raw_name, runtime_libs.is_some());
        let out_rmeta = staging.path().join("out.rmeta");
        let args = build_rustc_args(
            &staged.entry_path,
            &out_rmeta,
            crate_type,
            &crate_name,
            runtime_libs.as_ref(),
            staged.uses_faber,
            staged.uses_norma,
        );
        let deadline = (request.timeout_ms > 0)
            .then(|| started.checked_add(Duration::from_millis(request.timeout_ms)))
            .flatten();
        let outcome = run_rustc(
            &self.rustc_bin,
            &args,
            staging.path(),
            deadline,
            request.timeout_ms,
        );
        drop(staging);
        let elapsed = elapsed_ms(started);
        match outcome {
            RunOutcome::Exited { code, stderr } if code == Some(0) => {
                let mut resp = ok_response(&request.job_id, "check", elapsed);
                resp.stderr = stderr;
                resp
            }
            RunOutcome::Exited { code, stderr } => {
                let text = String::from_utf8_lossy(&stderr);
                let mut resp = error_response(
                    &request.job_id,
                    "check",
                    compact_diagnostics(&text),
                    elapsed,
                );
                resp.exit_code = code;
                resp.stderr = stderr;
                resp
            }
            RunOutcome::TimedOut => timeout_response(&request.job_id, request.timeout_ms, elapsed),
            RunOutcome::Failed(msg) => error_response(&request.job_id, "check", msg, elapsed),
        }
    }
}

struct StagedCase {
    entry_path: PathBuf,
    entry_source: String,
    uses_faber: bool,
    uses_norma: bool,
}

fn stage_request_files(root: &Path, req: &TargetJobRequest) -> Result<StagedCase, String> {
    if req.files.is_empty() {
        return Err("request contains no files".to_owned());
    }
    let mut first_rs: Option<(PathBuf, String)> = None;
    let mut entry_match: Option<(PathBuf, String)> = None;
    let (mut uses_faber, mut uses_norma) = (false, false);
    for file in &req.files {
        let rel = safe_join_relative(root, &file.path)?;
        if let Some(parent) = rel.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create dir `{}`: {e}", parent.display()))?;
        }
        fs::write(&rel, file.content.as_bytes())
            .map_err(|e| format!("failed to write `{}`: {e}", rel.display()))?;
        if rel.extension().is_some_and(|ext| ext == "rs") {
            let text = String::from_utf8_lossy(file.content.as_bytes()).into_owned();
            uses_faber |= source_references_crate(&text, "faber");
            uses_norma |= source_references_crate(&text, "faber_gen_norma");
            if first_rs.is_none() {
                first_rs = Some((rel.clone(), text.clone()));
            }
            if !req.entry.is_empty() && file.path == req.entry {
                entry_match = Some((rel, text));
            }
        }
    }
    let Some((entry_path, entry_source)) = entry_match.or(first_rs) else {
        return Err("request contains no `.rs` source files".to_owned());
    };
    Ok(StagedCase {
        entry_path,
        entry_source,
        uses_faber,
        uses_norma,
    })
}

pub(super) fn safe_join_relative(root: &Path, raw: &str) -> Result<PathBuf, String> {
    let rel = Path::new(raw);
    if raw.is_empty() || rel.is_absolute() {
        return Err(format!("invalid relative path `{raw}`"));
    }
    let mut out = root.to_path_buf();
    let mut pushed = false;
    for comp in rel.components() {
        match comp {
            Component::Normal(part) => {
                out.push(part);
                pushed = true;
            }
            Component::CurDir => {}
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                return Err(format!("path escapes scratch directory: `{raw}`"));
            }
        }
    }
    pushed
        .then_some(out)
        .ok_or_else(|| format!("invalid relative path `{raw}`"))
}

pub(super) fn select_crate_type(req: &TargetJobRequest, entry_source: &str) -> &'static str {
    let explicit_lib = req.args.iter().any(|a| {
        matches!(
            a.as_str(),
            "check_only" | "--check-only" | "--crate-type=lib"
        )
    }) || req.entry == "lib.rs"
        || req.entry.ends_with("/lib.rs");
    if explicit_lib || !has_fn_main(entry_source) {
        "lib"
    } else {
        "bin"
    }
}

pub(super) fn has_fn_main(source: &str) -> bool {
    let stripped = strip_rust_comments(source);
    let bytes = stripped.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"fn")
            && (i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
            && i + 2 < bytes.len()
            && bytes[i + 2].is_ascii_whitespace()
        {
            let mut j = i + 2;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if bytes[j..].starts_with(b"main") {
                let mut k = j + 4;
                while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                    k += 1;
                }
                if k < bytes.len() && bytes[k] == b'(' {
                    return true;
                }
            }
        }
        i += 1;
    }
    false
}

fn strip_rust_comments(source: &str) -> String {
    let bytes = source.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let (mut i, mut depth) = (0usize, 0usize);
    while i < bytes.len() {
        if depth > 0 {
            if bytes[i..].starts_with(b"/*") {
                depth += 1;
                i += 2;
            } else if bytes[i..].starts_with(b"*/") {
                depth -= 1;
                out.push(b' ');
                i += 2;
            } else {
                i += 1;
            }
        } else if bytes[i..].starts_with(b"//") {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
        } else if bytes[i..].starts_with(b"/*") {
            depth = 1;
            i += 2;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub(super) fn source_references_crate(source: &str, crate_ident: &str) -> bool {
    let (p, u, e) = (
        format!("{crate_ident}::"),
        format!("use {crate_ident};"),
        format!("extern crate {crate_ident};"),
    );
    source.lines().any(|line| {
        let t = line.trim_start();
        !t.starts_with("//") && (t.contains(&p) || t.contains(&u) || t.contains(&e))
    })
}

pub(super) fn build_rustc_args(
    entry_path: &Path,
    out_rmeta: &Path,
    crate_type: &str,
    crate_name: &str,
    runtime_libs: Option<&RuntimeLibs>,
    uses_faber: bool,
    uses_norma: bool,
) -> Vec<String> {
    let mut args = vec![
        "--edition".to_owned(),
        "2021".to_owned(),
        "--crate-type".to_owned(),
        crate_type.to_owned(),
        "--crate-name".to_owned(),
        crate_name.to_owned(),
        "--emit=metadata".to_owned(),
        "-o".to_owned(),
        out_rmeta.display().to_string(),
    ];
    if let Some(libs) = runtime_libs
        && (uses_faber || uses_norma)
    {
        args.extend([
            "-L".to_owned(),
            format!("dependency={}", libs.deps_dir.display()),
            "--extern".to_owned(),
            format!("faber={}", libs.faber_rlib.display()),
        ]);
        if uses_norma && let Some(norma) = &libs.norma_rlib {
            args.extend([
                "--extern".to_owned(),
                format!("faber_gen_norma={}", norma.display()),
            ]);
        }
        for path in &libs.linked_paths {
            args.extend(["-L".to_owned(), path.clone()]);
        }
        for lib in &libs.linked_libs {
            args.extend(["-l".to_owned(), lib.clone()]);
        }
    }
    args.push(entry_path.display().to_string());
    args
}

fn sanitize_crate_name(raw: &str, avoid_runtime_collision: bool) -> String {
    let name: String = raw
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '_' {
                ch.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let trimmed = name.trim_matches('_');
    let cleaned = if trimmed.is_empty() {
        "faber_check".to_owned()
    } else if trimmed.as_bytes().first().is_some_and(u8::is_ascii_digit) {
        format!("c_{trimmed}")
    } else {
        trimmed.to_owned()
    };
    if avoid_runtime_collision && matches!(cleaned.as_str(), "faber" | "faber_gen_norma") {
        "faber_check".to_owned()
    } else {
        cleaned
    }
}
