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
pub fn find_thin(root: &Path) -> Option<PathBuf> {
    println!("cargo:rerun-if-env-changed=FABER_THIN_BIN");
    println!("cargo:rerun-if-env-changed=CARGO_TARGET_DIR");
    if let Some(explicit) = env::var_os("FABER_THIN_BIN").filter(|value| !value.is_empty()) {
        let candidate = PathBuf::from(explicit);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    let target_dir = env::var_os("CARGO_TARGET_DIR")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| root.join("target"));
    let exe = if cfg!(windows) { ".exe" } else { "" };
    for profile in ["release", "debug"] {
        let candidate = target_dir.join(profile).join(format!("faber-thin{exe}"));
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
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
/// failure — generation problems must be loud, never stubbed.
pub fn emit_library(thin: &Path, pkg_dir: &Path, external_norma: bool) -> String {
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
        let tail: Vec<&str> = stderr.lines().rev().take(15).collect();
        let mut tail: Vec<&str> = tail.into_iter().rev().collect();
        tail.reverse();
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
    if fs::create_dir_all(&dir).is_err() {
        return;
    }
    let dest = dir.join(format!("{target}.rs"));
    if fs::read_to_string(&dest).ok().as_deref() != Some(raw) {
        // Atomic replace: several wrapper build scripts may refresh
        // the same cache entry (norma) concurrently.
        let tmp = dir.join(format!("{target}.rs.tmp-{}", std::process::id()));
        if fs::write(&tmp, raw).is_ok() {
            let _ = fs::rename(&tmp, &dest);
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
