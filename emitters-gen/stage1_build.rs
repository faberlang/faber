//! Shared Stage-1 generation for `emitters-gen/*` and
//! `crates/faber-gen-norma` build scripts.
//!
//! Generation runs at build time through the Stage-1 `faber-thin`
//! binary — never by linking the Rust emitter into build scripts.
//! The pipeline builds `faber-thin` before `faber-full`
//! (`scripta/build-faber-full`, `scripta/locked-release-build`);
//! this helper only locates that binary (`FABER_THIN_BIN` override,
//! else `<target-dir>/{release,debug}/faber-thin`). When no thin
//! binary exists but `FABER_GENERATED_EMITTERS_DIR` points at a
//! pre-generated cache (locked-release reuse), the cached raw
//! output is used instead. Otherwise the build fails closed.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::{env, fs};

/// Locate the Stage-1 `faber-thin` binary.
///
/// `FABER_THIN_BIN` set-and-empty disables the search (returns
/// `None` immediately — the locked-release pre-generated flow);
/// set-but-missing panics rather than silently falling through to
/// an unrelated binary.
pub fn find_thin(root: &Path) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=FABER_THIN_BIN");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    match env::var("FABER_THIN_BIN") {
        Ok(value) if value.is_empty() => return None,
        Ok(value) => {
            let candidate = PathBuf::from(&value);
            if candidate.is_file() {
                return Some(candidate);
            }
            panic!("FABER_THIN_BIN is set but not found: {value}");
        }
        Err(env::VarError::NotUnicode(_)) => {
            panic!("FABER_THIN_BIN is not valid UTF-8");
        }
        Err(env::VarError::NotPresent) => {}
    }
    let target_dir = env::var_os("CARGO_TARGET_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let exe = if cfg!(windows) { ".exe" } else { "" };
    let mut newest: Option<(std::time::SystemTime, PathBuf)> = None;
    for profile in ["release", "debug"] {
        let candidate = target_dir.join(profile).join(format!("faber-thin{exe}"));
        println!("cargo:rerun-if-changed={}", candidate.display());
        if candidate.is_file() {
            let modified = candidate
                .metadata()
                .and_then(|meta| meta.modified())
                .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
            if newest.as_ref().is_none_or(|(at, _)| modified > *at) {
                newest = Some((modified, candidate));
            }
        }
    }
    newest.map(|(_, path)| path)
}

/// Whether `thin` was built from the current checkout's generation
/// inputs (the Stage-1 binary self-checks its embedded fingerprint
/// digest against the tree via `--print-norma-fingerprint`).
pub fn thin_is_current(thin: &Path, root: &Path) -> bool {
    let output = Command::new(thin)
        .args(["--print-norma-fingerprint"])
        .arg(root)
        .output();
    match output {
        Ok(out) => out.status.success(),
        Err(_) => false,
    }
}

/// Print `rerun-if-changed` for every `.fab` source and manifest in
/// `pkg_dir` (recursively) plus the thin binary itself.
pub fn rerun_for_package(pkg_dir: &Path, thin: &Path) {
    println!("cargo:rerun-if-changed={}", thin.display());
    let mut stack = vec![pkg_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                let name = entry.file_name();
                if name != "target" {
                    stack.push(path);
                }
            } else if path.extension().is_some_and(|ext| ext == "fab")
                || path
                    .file_name()
                    .is_some_and(|name| name == "faber.toml" || name == "cista.toml")
            {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
    }
}

/// Emit one package to a Rust library through `faber-thin` and
/// return the raw stdout. Panics with the emitter's stderr tail on
/// failure — generation problems must be loud, never stubbed. A
/// thin whose generation inputs are stale is refused up front so
/// old-compiler output can never be stamped as current.
pub fn emit_library(thin: &Path, root: &Path, pkg_dir: &Path, external_norma: bool) -> String {
    if !thin_is_current(thin, root) {
        panic!(
            "Stage-1 thin {} is stale relative to this checkout's generation inputs; rebuild it (`cargo build -p faber-bundle --bin faber-thin --no-default-features --features emit-rust`)",
            thin.display()
        );
    }
    let mut command = Command::new(thin);
    command.args(["emit", "--target", "rust", "--library"]);
    command.arg(pkg_dir);
    if external_norma {
        command.env("FABER_STAGE1_EXTERNAL_NORMA", "1");
    } else {
        command.env_remove("FABER_STAGE1_EXTERNAL_NORMA");
    }
    let output = command
        .output()
        .unwrap_or_else(|err| panic!("failed to run {}: {err}", thin.display()));
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let stdout = String::from_utf8_lossy(&output.stdout);
        let source = if stderr.trim().is_empty() {
            &stdout
        } else {
            &stderr
        };
        let tail: Vec<&str> = source
            .lines()
            .rev()
            .take(15)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        panic!(
            "Stage-1 emit failed for {} (status {}):\n{}",
            pkg_dir.display(),
            output.status,
            tail.join("\n")
        );
    }
    String::from_utf8(output.stdout).unwrap_or_else(|err| {
        panic!(
            "Stage-1 emit for {} produced invalid UTF-8: {err}",
            pkg_dir.display()
        )
    })
}

/// Strip inner `#![allow(...)]` lines and assert library shape.
pub fn prepare_library(raw: &str, label: &Path) -> String {
    let mut out = String::with_capacity(raw.len());
    for line in raw.lines() {
        if line.trim_start().starts_with("#![allow(") {
            continue;
        }
        assert!(
            line != "fn main() {",
            "generated library {} unexpectedly contained `fn main() {{`; emit with `--library`",
            label.display()
        );
        out.push_str(line);
        out.push('\n');
    }
    out
}

/// The pre-generated cache directory: explicit env override, else
/// `<target-dir>/generated-emitters` (the historical shared path
/// `faber-emit-rust` embeds Norma from).
pub fn cache_dir(root: &Path) -> PathBuf {
    println!("cargo:rerun-if-env-changed=FABER_GENERATED_EMITTERS_DIR");
    if let Some(explicit) =
        env::var_os("FABER_GENERATED_EMITTERS_DIR").filter(|value| !value.is_empty())
    {
        return PathBuf::from(explicit);
    }
    env::var_os("CARGO_TARGET_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"))
        .join("generated-emitters")
}

/// Read raw pre-generated output for `target` from the cache dir.
pub fn read_cached(root: &Path, target: &str) -> Option<String> {
    let path = cache_dir(root).join(format!("{target}.rs"));
    if path.is_file() {
        println!("cargo:rerun-if-changed={}", path.display());
        fs::read_to_string(&path).ok()
    } else {
        None
    }
}

/// Refresh the cache entry for `target` with fresh raw output.
/// Write-if-changed keeps downstream fingerprints stable.
pub fn write_cached(root: &Path, target: &str, raw: &str) {
    let dir = cache_dir(root);
    if let Err(err) = fs::create_dir_all(&dir) {
        println!(
            "cargo:warning=failed to create generated cache {}: {err}",
            dir.display()
        );
        return;
    }
    let dest = dir.join(format!("{target}.rs"));
    if fs::read_to_string(&dest).ok().as_deref() != Some(raw) {
        // Atomic replace: several wrapper build scripts may refresh
        // the same cache entry (norma) concurrently.
        let tmp = dir.join(format!("{target}.rs.tmp-{}", std::process::id()));
        if let Err(err) = fs::write(&tmp, raw) {
            println!(
                "cargo:warning=failed to write generated cache {}: {err}",
                tmp.display()
            );
            return;
        }
        if let Err(err) = fs::rename(&tmp, &dest) {
            println!(
                "cargo:warning=failed to install generated cache {}: {err}",
                dest.display()
            );
            let _ = fs::remove_file(&tmp);
        }
    }
}

/// Write `generated.rs` into OUT_DIR, preserving mtime when unchanged.
pub fn write_generated(out_dir: &Path, content: &str) {
    let dest = out_dir.join("generated.rs");
    if fs::read_to_string(&dest).ok().as_deref() != Some(content) {
        fs::write(&dest, content).expect("write generated.rs");
    }
}

/// Fail-closed message when neither thin nor cache is available.
pub fn missing_thin_message() -> String {
    "no Stage-1 `faber-thin` binary found and no pre-generated cache configured.\n\
     Build it first: `cargo build -p faber-bundle --bin faber-thin \
     --no-default-features --features emit-rust`, or set FABER_THIN_BIN / \
     FABER_GENERATED_EMITTERS_DIR (see scripta/generate-fab-emitters)"
        .to_owned()
}
