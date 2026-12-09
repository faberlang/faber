//! Compile embedded TypeScript runtime sources and install copies into Node projects.
//!
//! `embedded_runtime` supplies a repository-shaped, digest-named source root. This module runs
//! `tsc` against its `runtime/typescript/tsconfig.json` to produce a neighboring compiled cache.
//! Project `[target.ts]` overrides do not affect this compile. Installation copies the resulting
//! tree under `node_modules/@faber/runtime`, with a synthesized manifest exposing JavaScript and
//! declaration files, so Node need not strip TypeScript or follow a cache symlink.
//!
//! A cache is reusable only when its completion marker is a file. Compilation uses per-call
//! staging, writes the marker last, and publishes by rename; a completed concurrent winner can
//! be reused. Marker presence is trusted: reuse does not rehash files, inspect emitted modules,
//! or check the installed `tsc` version. An unmarked destination is not repaired in place, and
//! no fsync-based crash-durability guarantee is made. The source root and cache parent must be
//! trusted: staging uses PID/counter names and best-effort removal, not exclusive reservation or
//! symlink confinement. Installation is a separate destructive, non-atomic copy and requires a
//! trusted complete source tree disjoint from its destination.
//!
//! Compile/copy failures return `PKG001` with `package_ts_runtime_failed`; missing `tsc` retains
//! `ts_recipe`'s `package_ts_tool_missing` issue. Only runtime compilation launches a process;
//! project compilation, launcher writing, diagnostic rendering, and execution belong to
//! `ts_build`. Neither cache publication nor installation runs the generated program.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use radix::module::diagnostics::Diagnostic;

use super::ts_recipe::require_tool;

/// Marker file written last in a finished Node runtime compile. Its presence is the only
/// evidence that a cache directory may be used.
const COMPLETE_MARKER: &str = ".faber-ts-runtime-complete";
/// Marker file written last in a finished browser runtime compile.
const BROWSER_COMPLETE_MARKER: &str = ".faber-ts-browser-runtime-complete";

/// Runtime compile profile distinguishing the full Node package from the
/// browser-safe package (which excludes Node-only leaves and `node:*` imports).
#[derive(Clone, Copy)]
enum RuntimeProfile {
    /// Full Node runtime (`tsconfig.json`, `node.js` default entry).
    Node,
    /// Browser-safe runtime (`tsconfig.browser.json`, `index.js` entry).
    Browser,
}

impl RuntimeProfile {
    const fn cache_prefix(self) -> &'static str {
        match self {
            Self::Node => "faber-ts-runtime",
            Self::Browser => "faber-ts-browser-runtime",
        }
    }

    const fn complete_marker(self) -> &'static str {
        match self {
            Self::Node => COMPLETE_MARKER,
            Self::Browser => BROWSER_COMPLETE_MARKER,
        }
    }

    const fn tsconfig_name(self) -> &'static str {
        match self {
            Self::Node => "tsconfig.json",
            Self::Browser => "tsconfig.browser.json",
        }
    }
}

/// The TypeScript runtime sources inside a repository-shaped embedded root:
/// `<root>/runtime/typescript`, holding `recipe.toml`, `tsconfig.json`, the
/// `.ts` sources, and the source `package.json` the compiled manifest reads.
/// This is lexical path construction: no existence checks, materialization, or I/O occurs.
pub(crate) fn sources_dir(runtime_root: &Path) -> PathBuf {
    runtime_root.join("runtime").join("typescript")
}

/// A runtime failure as a package diagnostic carrying a stable issue fact,
/// so tests assert identity instead of prose.
fn runtime_error(message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message).with_arg("issue", "package_ts_runtime_failed")
}

/// The compiled runtime for the embedded sources at `runtime_root` (a
/// repository-shaped embedded root), compiling it on first use.
///
/// The cache lives beside `runtime_root`, named after it with
/// `faber-runtime` replaced by `faber-ts-runtime`, so every embedded-runtime
/// digest compiles into its own directory. A later call that finds the
/// completion marker returns without spawning `tsc` again. The caller must supply the
/// digest-named root produced by `embedded_runtime` to get distinct source/compiled trees; an
/// arbitrary root name without `faber-runtime` would map back to that same directory. The root
/// must also be absolute so the runtime tsconfig remains addressable after `tsc` changes its
/// working directory to the sources. Normal embedded-runtime selection supplies such a root
/// when its cache parent is absolute.
///
/// Compilation captures stdout/stderr and removes failed staging output best-effort. A marker
/// is the only reuse check: success does not independently validate emitted JavaScript or
/// declarations. Cache entries persist after the call and are not keyed by compiler version.
/// The caller must keep this tree unmodified while it is being compiled or installed. A cache
/// hit performs no tool lookup, so an installed `tsc` is required only on a miss. Compilation has
/// no timeout; publication can race with another caller, but no cross-process lock is held.
///
/// # Errors
///
/// Returns the tool lookup diagnostic when `tsc` is missing; runtime diagnostics cover
/// process launch/nonzero status, manifest/marker writes, and failure to publish the directory.
/// A rename failure is accepted only if a completed destination is already present.
pub(crate) fn compiled_runtime(runtime_root: &Path) -> Result<PathBuf, Diagnostic> {
    compiled_runtime_for_profile(runtime_root, RuntimeProfile::Node)
}

/// The compiled browser-safe runtime for the embedded sources at `runtime_root`,
/// compiling `tsconfig.browser.json` on first use into a sibling cache.
///
/// Excludes Node-only leaves (`fs`, `process`, `tcp`, `http`, `websocket`) so
/// every emitted `.js` module is safe to load directly in a browser without
/// Node built-in modules.
///
/// # Errors
///
/// Returns the tool lookup diagnostic when `tsc` is missing, or runtime
/// diagnostics on compilation, manifest/marker write, or publication failure.
pub(crate) fn compiled_browser_runtime(runtime_root: &Path) -> Result<PathBuf, Diagnostic> {
    compiled_runtime_for_profile(runtime_root, RuntimeProfile::Browser)
}

/// Shared digest-keyed cache coordinator for Node and browser TS runtime compiles.
fn compiled_runtime_for_profile(
    runtime_root: &Path,
    profile: RuntimeProfile,
) -> Result<PathBuf, Diagnostic> {
    // Unique per call within the process: concurrent callers (parallel tests, threads) must
    // not write into or discard one another's staging. Relaxed ordering suffices because this
    // counter allocates names only; the marker and rename publish filesystem contents.
    static STAGING_SEQ: AtomicU64 = AtomicU64::new(0);

    let name = runtime_root
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("faber-runtime");
    let parent = runtime_root.parent().unwrap_or(runtime_root);
    let prefix = profile.cache_prefix();
    let marker = profile.complete_marker();
    let compiled = parent.join(name.replacen("faber-runtime", prefix, 1));
    if compiled.join(marker).is_file() {
        return Ok(compiled);
    }
    let staging = parent.join(format!(
        ".{}.{}.{}.tmp",
        compiled
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(prefix),
        std::process::id(),
        STAGING_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    // Distinguish calls by spelling without reserving filesystem objects. This cleanup may remove
    // stale content from a previous process with a reused PID, so the cache parent must be trusted.
    fs::remove_dir_all(&staging).ok();
    let result =
        compile_profile_into(&sources_dir(runtime_root), &staging, profile).and_then(|()| {
            // Written last: the marker is what makes the directory usable, so a
            // failed or interrupted compile never leaves a seemingly complete cache.
            fs::write(staging.join(marker), "")
                .map_err(|err| runtime_error(format!("cannot mark the compiled runtime: {err}")))
        });
    if let Err(error) = result {
        fs::remove_dir_all(&staging).ok();
        return Err(error);
    }
    // A rename failure alone does not prove a race. Reuse only a marked destination;
    // otherwise report publication failure rather than exposing partial or stale output.
    if fs::rename(&staging, &compiled).is_err() {
        fs::remove_dir_all(&staging).ok();
        if !compiled.join(marker).is_file() {
            return Err(runtime_error(format!(
                "cannot place the compiled TypeScript runtime at '{}'",
                compiled.display()
            )));
        }
    }
    Ok(compiled)
}

/// Compile the browser-safe runtime from `sources` directly into `destination`
/// without creating a sibling cache directory (used for live checkout trees).
///
/// # Errors
///
/// Returns `package_ts_tool_missing` when `tsc` is absent, or
/// `package_ts_runtime_failed` on compile or manifest-write failure.
pub(crate) fn compile_browser_runtime_into(
    sources: &Path,
    destination: &Path,
) -> Result<(), Diagnostic> {
    compile_profile_into(sources, destination, RuntimeProfile::Browser)
}

/// Compile runtime TypeScript sources for `profile` into `staging` and write its
/// synthesized `package.json`.
fn compile_profile_into(
    sources: &Path,
    staging: &Path,
    profile: RuntimeProfile,
) -> Result<(), Diagnostic> {
    let tsc = require_tool(&["tsc".to_owned()])?;
    let output = Command::new(&tsc)
        .arg("-p")
        .arg(sources.join(profile.tsconfig_name()))
        .arg("--outDir")
        .arg(staging)
        .current_dir(sources)
        .output()
        .map_err(|err| runtime_error(format!("failed to execute `tsc`: {err}")))?;
    if !output.status.success() {
        return Err(runtime_error(format!(
            "`tsc` failed to compile the embedded TypeScript runtime:\n{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        )));
    }
    // `tsc` emits only what it compiles: the source `package.json` is not
    // copied, so the package manifest is synthesized here. Name and version
    // come from the source manifest when readable (defaults otherwise), and
    // the exports map exposes compiled `.js` modules and their `.d.ts` twins.
    let source_manifest: serde_json::Value = fs::read_to_string(sources.join("package.json"))
        .ok()
        .and_then(|text| serde_json::from_str(&text).ok())
        .unwrap_or_default();
    let manifest = match profile {
        RuntimeProfile::Node => serde_json::json!({
            "name": source_manifest["name"].as_str().unwrap_or("@faber/runtime"),
            "version": source_manifest["version"].as_str().unwrap_or("0.0.0"),
            "private": true,
            "type": "module",
            "main": "node.js",
            "types": "index.d.ts",
            "exports": {
                ".": { "browser": "./index.js", "types": "./index.d.ts", "default": "./node.js" },
                "./*": { "types": "./*.d.ts", "default": "./*.js" }
            }
        }),
        RuntimeProfile::Browser => serde_json::json!({
            "name": source_manifest["name"].as_str().unwrap_or("@faber/runtime"),
            "version": source_manifest["version"].as_str().unwrap_or("0.0.0"),
            "private": true,
            "type": "module",
            "main": "index.js",
            "types": "index.d.ts",
            "exports": {
                ".": { "types": "./index.d.ts", "default": "./index.js" },
                "./*": { "types": "./*.d.ts", "default": "./*.js" }
            }
        }),
    };
    let text = serde_json::to_string_pretty(&manifest)
        .map_err(|err| runtime_error(format!("cannot render the runtime package.json: {err}")))?;
    fs::write(staging.join("package.json"), format!("{text}\n"))
        .map_err(|err| runtime_error(format!("cannot write the runtime package.json: {err}")))
}

/// Copy only compiled `.js` runtime modules from `compiled` into `destination`,
/// keeping subdirectory structure (such as `leaf/`) and omitting declaration
/// files, manifests, and cache markers.
///
/// # Errors
///
/// Returns a runtime diagnostic if the destination cannot be created or any
/// module cannot be copied.
pub(crate) fn copy_runtime_js_modules(
    compiled: &Path,
    destination: &Path,
) -> Result<(), Diagnostic> {
    copy_js_tree(compiled, destination).map_err(|err| {
        runtime_error(format!(
            "cannot copy browser runtime modules into '{}': {err}",
            destination.display()
        ))
    })
}

/// Recursively copy `.js` files from `from` into `to`.
fn copy_js_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == COMPLETE_MARKER || name == BROWSER_COMPLETE_MARKER {
            continue;
        }
        let path = entry.path();
        let target = to.join(&name);
        if entry.file_type()?.is_dir() {
            copy_js_tree(&path, &target)?;
        } else if path.extension().is_some_and(|ext| ext == "js") {
            fs::copy(&path, &target)?;
        }
    }
    Ok(())
}

/// Copy the compiled runtime into `<project>/node_modules/@faber/runtime`,
/// replacing any earlier copy. The copy is plain files (never a symlink into
/// a cache), so the built project stands on its own with no `faber`-owned
/// path in it. The caller must provide a complete compiled tree; this function does not
/// check its marker, file set, or contents. Returns the installed package directory. All files
/// except the completion marker are copied, not just `.js` and `.d.ts`; the compiler's source
/// tsconfig determines which runtime modules appear. `compiled` must remain readable throughout
/// the copy and must not overlap the destination: replacement removes the old destination before
/// reading the source. The returned path is lexical and may be relative when `project` is relative.
///
/// # Errors
///
/// A package diagnostic when the earlier copy cannot be removed or the tree
/// cannot be copied. Replacement is destructive and not atomic; failure can leave a partial
/// destination and does not restore the previous runtime.
pub(crate) fn install_runtime(compiled: &Path, project: &Path) -> Result<PathBuf, Diagnostic> {
    let destination = project.join("node_modules/@faber/runtime");
    if destination.exists() {
        fs::remove_dir_all(&destination).map_err(|err| {
            runtime_error(format!("cannot replace '{}': {err}", destination.display()))
        })?;
    }
    copy_tree(compiled, &destination).map_err(|err| {
        runtime_error(format!(
            "cannot copy the TypeScript runtime into '{}': {err}",
            destination.display()
        ))
    })?;
    Ok(destination)
}

/// Recursively copy `from` to `to`, skipping the completion marker: it is
/// cache state, not part of the package a project receives.
///
/// Assumes a trusted acyclic runtime tree. Files are copied rather than linked, and file copies
/// may follow source symlinks; this is not a symlink or containment validator. Stops at the first
/// I/O error, leaving prior copies in place.
fn copy_tree(from: &Path, to: &Path) -> std::io::Result<()> {
    fs::create_dir_all(to)?;
    for entry in fs::read_dir(from)? {
        let entry = entry?;
        let name = entry.file_name();
        if name == COMPLETE_MARKER || name == BROWSER_COMPLETE_MARKER {
            continue;
        }
        let target = to.join(&name);
        if entry.file_type()?.is_dir() {
            copy_tree(&entry.path(), &target)?;
        } else {
            fs::copy(entry.path(), target)?;
        }
    }
    Ok(())
}
