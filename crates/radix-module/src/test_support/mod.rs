//! Fixture paths, compiler assertions, and Cargo-managed temporary storage for tests.
//!
//! Available to this crate's tests and to consumers enabling `test-support`. Source-backed helpers
//! call the production driver and return its output/diagnostics; synthetic HIR construction lives
//! in `loose_parts`. Assertions compare stable diagnostic facts rather than localized prose.
//!
//! Corpus/runtime paths derive from this crate's manifest directory, with explicit environment
//! overrides where documented. Path constructors do not establish fixture validity. Runtime lookup
//! and temp helpers inspect the filesystem; temp helpers create directories and may remove old
//! matching directories. They panic on required setup failures and never silently use system temp.
//! Compilation may read locale/import support but these helpers do not themselves execute emitted
//! programs or launch their host compilers. Use `crate::driver` for the pipeline contract.

/// Minimal analyzed-carrier construction for hand-built HIR emission and rejection fixtures.
pub mod loose_parts;
/// Convenience re-export of the synthetic-HIR seam; its contract lives in `loose_parts`.
pub use loose_parts::generate_from_loose_parts;

use crate::CompileResult;
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticArg};
use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::lexer::Span;
use std::path::{Path, PathBuf};

/// Return the checkout language-corpus root, `../../corpus` relative to this crate's manifest.
///
/// The path is not canonicalized and existence is not checked. This locates source fixtures, not a
/// package manifest or installed support directory.
#[must_use]
pub fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

/// Join a fixture path onto [`corpus_dir`] without reading or checking it.
///
/// Callers should pass a corpus-relative path. Ordinary `Path::join` rules apply: an absolute path
/// replaces the root, and parent components are not rejected, so this is not a containment check.
pub fn corpus_file(rel: impl AsRef<Path>) -> PathBuf {
    corpus_dir().join(rel)
}

/// Locate `runtime/<name>` under an explicit support root or the checkout.
///
/// `FABER_SUPPORT_PATH_OVERRIDE` takes precedence only when its `runtime/<name>` is a directory;
/// otherwise the checkout's runtime directory is used. `name` is a trusted relative runtime name,
/// not a validated path component. Filesystem lookup is performed, but no directory is created.
/// Returns a canonical path when canonicalization succeeds, or the selected path unchanged
/// otherwise.
///
/// # Panics
///
/// Panics with the selected path when neither the override nor the checkout provides a directory.
#[must_use]
pub fn runtime_dir(name: &str) -> PathBuf {
    let overridden = std::env::var_os("FABER_SUPPORT_PATH_OVERRIDE")
        .map(|root| PathBuf::from(root).join("runtime").join(name))
        .filter(|runtime| runtime.is_dir());
    let runtime = overridden.unwrap_or_else(|| {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../runtime")
            .join(name)
    });
    assert!(runtime.is_dir(), "runtime/{name} not found at {}", runtime.display());
    runtime.canonicalize().unwrap_or(runtime)
}

/// Environment variable opting emitted-Rust smoke tests into a runtime path dependency.
///
/// The value is a crate-root path, not a support root containing `runtime/`. The resolver checks
/// only for `Cargo.toml`, not that the manifest names the intended runtime package.
pub const FABER_RUNTIME_CRATE_ENV: &str = "FABER_RUST_RUNTIME_CRATE";

/// Resolve the opt-in runtime crate root used by generated-Rust Cargo smoke tests.
///
/// Reads [`FABER_RUNTIME_CRATE_ENV`] and checks for a `Cargo.toml` file beneath it. Returns `None`
/// when unset or when that file is absent; callers use this to skip optional smoke checks rather
/// than fail setup. A present manifest is not parsed or checked for package identity. Returns a
/// canonical path when possible, otherwise the supplied path. Does not invoke Cargo.
#[must_use]
pub fn faber_runtime_crate_path() -> Option<PathBuf> {
    let raw = std::env::var_os(FABER_RUNTIME_CRATE_ENV)?;
    let path = PathBuf::from(raw);
    if !path.join("Cargo.toml").is_file() {
        return None;
    }
    Some(path.canonicalize().unwrap_or(path))
}

/// Return the default zero-width byte span at offset zero for synthetic IR.
///
/// No source file or source identity is attached; use [`test_span_between`] when locations matter.
#[must_use]
pub fn test_span() -> Span {
    Span::default()
}

/// Construct a half-open byte span `start..end` for a hand-built fixture.
///
/// Offsets are bytes, not line/column positions. Callers must keep `start <= end` and ensure the
/// range belongs to the fixture's source; this helper only forwards to `Span::new`.
///
/// # Panics
///
/// Panics when `start > end` if debug assertions are enabled.
#[must_use]
pub fn test_span_between(start: u32, end: u32) -> Span {
    Span::new(start, end)
}

/// Create a fresh driver session for `target`, using default policy and checkout locale discovery.
///
/// This does not prove that the target's feature is enabled. Source frontmatter can select a reader
/// pack from the discovered locale root; use [`test_session_la`] for Latin source without explicit
/// frontmatter. No source is compiled by creating the session.
#[must_use]
pub fn test_session(target: Target) -> Session {
    Session::new(Config::default().with_target(target).with_dev_locale_root())
}

/// Create [`test_session`]'s configuration with a Latin (`la`) default reader pack.
///
/// Latin setup may read the checkout pack and falls back to the built-in pack when resolution
/// fails. The selection is not explicit: a source's frontmatter may still override it. Target
/// availability is not checked and no source is compiled here.
#[must_use]
pub fn test_session_la(target: Target) -> Session {
    Session::new(
        Config::default()
            .with_target(target)
            .with_dev_locale_root()
            .with_latin_locale(),
    )
}

/// Create and return a reusable Cargo-associated temporary root for test data.
///
/// Uses `CARGO_TARGET_TMPDIR` verbatim when set; the caller/environment must keep that value under
/// the Cargo target tree. Otherwise derives `<target-dir>/tmp` from a binary directly under
/// `<target-dir>/<profile>/deps`, `examples`, or `benches`. Paths are not canonicalized. The root
/// is shared across calls and is not removed here; [`test_temp_dir`] supplies owned child
/// directories.
///
/// # Panics
///
/// Panics if no environment override is set and the executable path cannot be resolved or has an
/// unrecognized layout, or if creating the root fails. There is no system-temp fallback: orphaned
/// test data must remain reachable by `cargo clean`.
#[must_use]
pub fn cargo_managed_temp_root() -> PathBuf {
    let root = if let Some(dir) = std::env::var_os("CARGO_TARGET_TMPDIR") {
        PathBuf::from(dir)
    } else if let Ok(exe) = std::env::current_exe() {
        // <target-dir>/<profile>/deps/<crate>-<hash> → <target-dir>/tmp
        let under_deps_dir = exe
            .parent()
            .and_then(Path::file_name)
            .and_then(|name| name.to_str())
            .is_some_and(|name| matches!(name, "deps" | "examples" | "benches"));
        if under_deps_dir {
            if let Some(target) = exe.parent().and_then(Path::parent).and_then(Path::parent) {
                target.join("tmp")
            } else {
                panic!(
                    "cargo_managed_temp_root: cannot walk up to the target dir from {}",
                    exe.display()
                );
            }
        } else {
            panic!(
                "cargo_managed_temp_root: test binary {} is not running from \
                 target/<profile>/deps|examples|benches",
                exe.display()
            );
        }
    } else {
        panic!("cargo_managed_temp_root: cannot resolve the test binary path");
    };
    std::fs::create_dir_all(&root)
        .unwrap_or_else(|err| panic!("cargo_managed_temp_root: create {}: {err}", root.display()));
    root
}

/// Best-effort cleanup of old directories whose names start with `prefix` under the managed root.
///
/// Attempts a sweep once per exact prefix per process, including after a failed read or removal.
/// Only entries with readable modification times older than 24 hours are selected; metadata, scan,
/// and removal errors are ignored. This is not a liveness check: callers must choose a narrow owned
/// prefix and not rely on a matching directory surviving longer than that age. An empty prefix
/// matches every name. Calls sharing a prefix do not wait for a previously started sweep to finish.
///
/// # Panics
///
/// Panics if the process-local sweep mutex is poisoned or [`cargo_managed_temp_root`] cannot
/// resolve or create its root.
pub fn sweep_managed_temp(prefix: &str) {
    static SWEPT: std::sync::Mutex<Vec<String>> = std::sync::Mutex::new(Vec::new());
    let mut swept = SWEPT.lock().expect("sweep lock");
    if swept.iter().any(|p| p == prefix) {
        return;
    }
    swept.push(prefix.to_owned());
    drop(swept); // do filesystem work outside the lock

    let Ok(entries) = std::fs::read_dir(cargo_managed_temp_root()) else {
        return;
    };
    let max_age = std::time::Duration::from_hours(24);
    for entry in entries.flatten() {
        let Some(name) = entry.file_name().to_str().map(str::to_owned) else {
            continue;
        };
        if !name.starts_with(prefix) {
            continue;
        }
        let stale = entry
            .metadata()
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|modified| modified.elapsed().ok())
            .is_some_and(|age| age > max_age);
        if stale {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

/// Create an owned, randomly suffixed test directory under [`cargo_managed_temp_root`].
///
/// Uses the prefix `radix-test-dir-<label>-<process-id>-` plus a random suffix. Supply a trusted
/// short label without path separators. First attempts [`sweep_managed_temp`] for the shared
/// fixture prefix. The returned `tempfile::TempDir` attempts removal on drop; crash or cleanup
/// failures can leave directories for the stale sweep or `cargo clean` to reclaim.
///
/// # Panics
///
/// Panics if root resolution, the sweep lock, or directory creation fails. Never falls back to the
/// system temporary directory.
#[must_use]
pub fn test_temp_dir(label: &str) -> tempfile::TempDir {
    sweep_managed_temp("radix-test-dir-");
    let prefix = format!("radix-test-dir-{label}-{}-", std::process::id());
    tempfile::Builder::new()
        .prefix(&prefix)
        .rand_bytes(8)
        .tempdir_in(cargo_managed_temp_root())
        .expect("create temp dir under the cargo-managed temp root")
}

/// Return one compact assertion label per diagnostic, preserving order and duplicates.
///
/// Formats `code:issue` when both exist, the code or issue alone when only one exists, and debug
/// severity when neither exists. Empty input yields an empty vector. Labels are failure-message
/// summaries, not replacements for checking severity, named arguments, or spans.
#[must_use]
pub fn diagnostic_facts(diagnostics: &[Diagnostic]) -> Vec<String> {
    diagnostics
        .iter()
        .map(|diag| match (diag.code, diag.issue()) {
            (Some(code), Some(issue)) => format!("{code}:{issue}"),
            (Some(code), None) => code.to_string(),
            (None, Some(issue)) => issue.to_string(),
            (None, None) => format!("{:?}", diag.severity),
        })
        .collect()
}

/// Return whether any named argument on `diag` exactly matches both `name` and `value`.
///
/// Returns false for no match, including an empty argument list. Extra arguments and duplicate
/// names do not prevent a match; use [`assert_diagnostic_args_eq`] for full ordered equality.
#[must_use]
pub fn diagnostic_arg_eq(diag: &Diagnostic, name: &str, value: &str) -> bool {
    diag.args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

/// Assert that at least one argument exactly matches `name` and `value`; allow other arguments.
///
/// # Panics
///
/// Panics with the actual argument list when [`diagnostic_arg_eq`] finds no match.
pub fn assert_diagnostic_arg(diag: &Diagnostic, name: &str, value: &str) {
    assert!(
        diagnostic_arg_eq(diag, name, value),
        "expected diagnostic arg {name}={value:?}, got {:?}",
        diag.args
    );
}

/// Assert exact equality of the diagnostic's complete ordered named-argument list.
///
/// Order, duplicates, and extra entries matter; an empty expected slice requires no arguments.
/// This does not check severity, code, issue separately, message text, or source spans.
///
/// # Panics
///
/// Panics when the actual and expected lists differ.
pub fn assert_diagnostic_args_eq(diag: &Diagnostic, args: &[DiagnosticArg]) {
    assert_eq!(diag.args, args);
}

/// Return true when no argument is named `legacy_message`, regardless of its value.
///
/// An empty slice passes. This checks only that prose-attachment key, not argument completeness.
#[must_use]
pub fn args_have_no_legacy_message(args: &[DiagnosticArg]) -> bool {
    !args.iter().any(|arg| arg.name == "legacy_message")
}

/// Apply [`args_have_no_legacy_message`] to a diagnostic's argument list.
///
/// A diagnostic with no arguments passes; localized rendered message text is not inspected.
#[must_use]
pub fn diagnostic_has_no_legacy_message(diag: &Diagnostic) -> bool {
    args_have_no_legacy_message(&diag.args)
}

/// Assert that structured arguments contain no `legacy_message` prose attachment.
///
/// `context` labels the failure message only. Empty argument lists pass.
///
/// # Panics
///
/// Panics when any argument has that name, even if its value is empty.
pub fn assert_args_have_no_legacy_message(args: &[DiagnosticArg], context: &str) {
    assert!(
        args_have_no_legacy_message(args),
        "{context}: args must not carry legacy_message"
    );
}

/// Require at least one error diagnostic with exactly the supplied stable code and issue slug.
///
/// Other diagnostics are allowed and ordering is irrelevant. Does not match localized message text.
///
/// # Panics
///
/// Panics with compact diagnostic facts when no matching error exists, including on empty input.
pub fn assert_has_error_issue(diagnostics: &[Diagnostic], code: &str, issue: &str) {
    assert!(
        diagnostics
            .iter()
            .any(|diag| { diag.is_error() && diag.code == Some(code) && diag.issue() == Some(issue) }),
        "expected error {code} with issue {issue:?}, got {:?}",
        diagnostic_facts(diagnostics)
    );
}

/// Assert that no diagnostic, of any severity, has the supplied issue slug.
///
/// An empty diagnostic list passes. Codes and localized prose do not participate in the check.
///
/// # Panics
///
/// Panics with compact diagnostic facts when any diagnostic carries `issue`.
pub fn assert_no_issue(diagnostics: &[Diagnostic], issue: &str) {
    assert!(
        !diagnostics.iter().any(|diag| diag.issue() == Some(issue)),
        "expected no diagnostic with issue {issue:?}, got {:?}",
        diagnostic_facts(diagnostics)
    );
}

/// Compile supplied source through the production driver and require `CompileResult::success`.
///
/// Uses the session's target/locale policy and a default `ModuleCompileRequest`. `name` supplies
/// the diagnostic/source context; `source` is the text to compile. Compilation can read
/// support/import files but this helper does not write or execute its output. Returns the full
/// result unchanged; warnings are allowed if output exists and no error diagnostic remains.
///
/// # Panics
///
/// Panics with compact diagnostic facts if output is absent or any diagnostic is an error.
#[must_use]
pub fn compile_ok(session: &Session, name: &str, source: &str) -> CompileResult {
    let result = compile(session, name, source, ModuleCompileRequest::default());
    assert!(
        result.success(),
        "expected compile success for {name}, got {:?}",
        diagnostic_facts(&result.diagnostics)
    );
    result
}

/// Compile supplied source through the production driver and require unsuccessful compilation.
///
/// Uses a default `ModuleCompileRequest` with the supplied session and returns the result
/// unchanged. Failure means output is absent or an error diagnostic exists; it does not by itself
/// require a particular diagnostic, phase, or issue. Driver support/import reads may occur; output
/// is neither written nor executed by this helper.
///
/// # Panics
///
/// Panics when `CompileResult::success` is true, including warning-only success.
#[must_use]
pub fn compile_fail(session: &Session, name: &str, source: &str) -> CompileResult {
    let result = compile(session, name, source, ModuleCompileRequest::default());
    assert!(
        !result.success(),
        "expected compile failure for {name}, got {:?}",
        diagnostic_facts(&result.diagnostics)
    );
    result
}

/// Require failed compilation and at least one error diagnostic with the supplied issue slug.
///
/// Uses [`compile_fail`] and ignores code, argument order, extra diagnostics, and localized prose.
/// Compilation inherits that helper's driver configuration and support/import reads.
///
/// # Panics
///
/// Panics if compilation succeeds or if no error carries `issue`.
pub fn assert_compile_fails_with_issue(session: &Session, name: &str, source: &str, issue: &str) {
    let result = compile_fail(session, name, source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.issue() == Some(issue)),
        "expected diagnostic issue '{issue}', got {:?}",
        diagnostic_facts(&result.diagnostics)
    );
}

/// Require failed compilation and a diagnostic with exactly the supplied ordered argument list.
///
/// Uses [`compile_fail`]. Unlike [`assert_compile_fails_with_issue`], the matching diagnostic need
/// not be an error; severity and code are not checked. Extra arguments on that diagnostic fail the
/// match, while other diagnostics are allowed. Empty `args` matches any argument-free diagnostic.
/// Compilation inherits the helper's driver configuration and support/import reads.
///
/// # Panics
///
/// Panics if compilation succeeds or no diagnostic's complete argument list equals `args`.
pub fn assert_compile_fails_with_args(session: &Session, name: &str, source: &str, args: &[DiagnosticArg]) {
    let result = compile_fail(session, name, source);
    assert!(
        result.diagnostics.iter().any(|diag| diag.args == args),
        "expected diagnostic with args {args:?}, got {:?}",
        result.diagnostics
    );
}
