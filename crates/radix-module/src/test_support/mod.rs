//! Fixture construction and assertions for module-driver and emitter tests.
//!
//! Available in test builds or through the `test-support` feature. Source helpers use the real
//! driver and return its diagnostics/output; `loose_parts` supplies deliberately synthetic HIR
//! without promising analyzed-state completeness. Span factories carry byte coordinates but no
//! source identity. Assertions compare stable diagnostic facts rather than localized rendering.
//!
//! Path helpers use this crate's checkout layout and explicit environment overrides. Merely
//! constructing corpus paths does not check existence. Runtime lookup and temporary-directory
//! helpers perform filesystem I/O; temporary fixtures stay under a Cargo-managed root with RAII
//! cleanup and best-effort stale-directory sweeping. Compile helpers may load locale/build-time
//! input files and emit in-memory artifacts, but do not build or execute emitted programs.
//! Contract violations and setup failures panic where documented, so tests fail at the relevant
//! boundary.
//!
//! Source compilation here supplies the driver's default empty import request; an existing source
//! name alone does not run the program layer's import discovery. Tests requiring discovered
//! providers should enter through `crate::program` or explicitly construct a driver request.

/// Minimal-carrier construction for synthetic HIR codegen fixtures; see its analysis limitations.
pub mod loose_parts;
/// Synthetic fixture entry point owned by [`loose_parts`], not a replacement for source analysis.
pub use loose_parts::generate_from_loose_parts;

/// Thread-local library-home override for tests in `radix-module` and `radix-services`.
#[doc(hidden)]
pub use crate::import_resolve::in_tree_library_home;
#[doc(hidden)]
pub mod library_home_test_support {
    use std::cell::RefCell;
    use std::path::PathBuf;

    thread_local! {
        static OVERRIDE: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
    }

    pub fn get_thread_library_home() -> Option<PathBuf> {
        OVERRIDE.with(|cell| cell.borrow().clone())
    }

    pub fn set_thread_library_home(path: Option<PathBuf>) -> Option<PathBuf> {
        OVERRIDE.with(|cell| cell.replace(path))
    }
}

use crate::CompileResult;
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticId};
use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::lexer::Span;
use std::path::{Path, PathBuf};

/// The stdout a source file expects from its own `+++ text stdout` section, in the form a program
/// prints it: normalized with the section whitespace rule (CRLF to LF, no trailing spaces, no edge
/// blank lines) and ended by one newline, or empty for a blank section.
///
/// # Panics
///
/// Panics when the source does not split or carries no stdout section.
#[must_use]
pub fn expected_stdout(source: &str) -> String {
    crate::driver::stream_section_text(source, crate::driver::SectionStream::Stdout)
        .expect("the source carries a +++ stdout section")
}

/// Assert that `actual` stdout equals the stdout section `source` carries, under the section
/// whitespace rule applied to both sides.
///
/// # Panics
///
/// Panics on a mismatch, or when the source has no stdout section.
#[track_caller]
pub fn assert_stdout_section(actual: &str, source: &str) {
    assert_eq!(
        crate::driver::normalize_section_text(actual),
        crate::driver::normalize_section_text(&expected_stdout(source)),
        "stdout differs from the file's +++ stdout section"
    );
}

/// Return the checkout's language-corpus root, derived from this crate's manifest directory.
///
/// The path is `<repo>/corpus`; it is not canonicalized or checked for existence. This helper
/// assumes the source-tree layout rather than locating corpus data beside an installed binary.
#[must_use]
pub fn corpus_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus")
}

/// Join a fixture path onto [`corpus_dir`] without reading or validating it.
///
/// Callers intending an in-corpus fixture must supply a relative path without parent traversal.
/// Absolute paths replace the root under normal `Path::join` semantics; no confinement is enforced.
pub fn corpus_file(rel: impl AsRef<Path>) -> PathBuf {
    corpus_dir().join(rel)
}

/// Find a runtime support directory by name, probing an override before the checkout.
///
/// `FABER_SUPPORT_PATH_OVERRIDE`, when set, names a root containing `runtime/<name>`; an existing
/// override directory wins. Otherwise uses `<repo>/runtime/<name>` relative to this manifest.
/// Names such as `rust`, `go`, or `typescript` are conventions, not an enforced whitelist: callers
/// must supply a trusted relative name. Returns a canonical path when possible, or the selected
/// path unchanged if canonicalization fails. No runtime contents or toolchain are validated.
///
/// # Panics
///
/// Panics with the selected path if neither the override nor the checkout provides a directory.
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

/// Environment variable opting emitted-Rust Cargo smoke tests into an external runtime crate.
///
/// The value is a crate-root path, conventionally `runtime/rust`. This is separate from
/// `FABER_SUPPORT_PATH_OVERRIDE`, which names a root containing runtime directories.
pub const FABER_RUNTIME_CRATE_ENV: &str = "FABER_RUST_RUNTIME_CRATE";

/// Resolve the opt-in runtime path used by emitted-Rust smoke-test path dependencies.
///
/// Returns `None` if [`FABER_RUNTIME_CRATE_ENV`] is unset or `<value>/Cargo.toml` is not a file;
/// callers use that result to skip optional smoke checks. A present manifest is not parsed, so
/// package identity and buildability are not verified. Returns a canonical path when possible,
/// otherwise the supplied path. This lookup probes the filesystem but never invokes Cargo.
#[must_use]
pub fn faber_runtime_crate_path() -> Option<PathBuf> {
    let raw = std::env::var_os(FABER_RUNTIME_CRATE_ENV)?;
    let path = PathBuf::from(raw);
    if !path.join("Cargo.toml").is_file() {
        return None;
    }
    Some(path.canonicalize().unwrap_or(path))
}

/// Return the synthetic fixture span `0..0`, with no file identity.
///
/// This is also a valid empty span at the start of a real source; it is not an absence marker.
#[must_use]
pub fn test_span() -> Span {
    Span::default()
}

/// Construct the half-open byte span `start..end` for a hand-built fixture.
///
/// Callers must keep offsets ordered and relative to the fixture's source buffer. Source bounds
/// and UTF-8 boundaries are not checked.
///
/// # Panics
///
/// Panics when `start > end` with debug assertions enabled, as `Span::new` does.
#[must_use]
pub fn test_span_between(start: u32, end: u32) -> Span {
    Span::new(start, end)
}

/// Create a fresh driver session for the requested target with development locale discovery.
///
/// Uses default configuration plus the target and checkout reader-pack root when discoverable.
/// Does not explicitly install the Latin reader pack: fixtures needing that fallback should use
/// [`test_session_la`], while frontmatter locales require a resolvable pack. Target selection here
/// does not check feature availability or compile any source.
#[must_use]
pub fn test_session(target: Target) -> Session {
    Session::new(Config::default().with_target(target).with_dev_locale_root())
}

/// Create [`test_session`]'s target/development policy with Latin as the default reader pack.
///
/// Resolves the shipped Latin pack through the driver's locale lookup, falling back to the built-in
/// pack on load failure. This can read locale data while constructing the config. The pack is a
/// default rather than an explicit override, so source frontmatter still wins. Use this for Latin
/// snippets without relying on the default English reader; it does not analyze source or check
/// backend availability.
#[must_use]
pub fn test_session_la(target: Target) -> Session {
    Session::new(
        Config::default()
            .with_target(target)
            .with_dev_locale_root()
            .with_latin_locale(),
    )
}

/// Check a raw emitter's refusal after adding lane metadata to a supported carried fold.
///
/// # Panics
///
/// Panics if the plain fixture does not analyze and emit, or its threaded variant
/// does not fail with the requested issue.
#[track_caller]
pub fn assert_threaded_carried_lockstep_refused(
    target: Target,
    issue: &str,
    emit: impl Fn(&crate::driver::AnalyzedModule) -> Result<(), crate::codegen::CodegenError>,
) {
    use radix_hir::visit::{HirVisitorMut, walk_expr_mut};
    use radix_hir::{HirExpression, HirExpressionKind as E, HirFilum, HirFilumMode};

    struct ThreadFold(usize);
    impl HirVisitorMut for ThreadFold {
        fn visit_expr_mut(&mut self, expr: &mut HirExpression) {
            if let E::CarriedReduce { nest, .. } = &mut expr.kind
                && let E::ForLockstep { thread, .. } = &mut nest.kind
            {
                *thread = Some(HirFilum { mode: HirFilumMode::Lane, domain: 7 });
                self.0 += 1;
            }
            walk_expr_mut(self, expr);
        }
    }

    let source = "\
+++
locale = \"en\"
+++
fn bound(signed n) → signed { return n }
fn fold() → signed {
    return reduce exclusive bound(9) step 2 with exclusive bound(2) carry 1 as acc let i with j {
        return (10 * acc + i + j) / (i - i)
    }
}
main { let signed ? ← fold() }";
    let mut analyzed =
        crate::driver::analyze_source(&test_session(target), "aligned-fold.fab", source, Default::default())
            .expect("analyze the plain carried fold");
    emit(&analyzed).expect("the plain carried fold must emit");

    let mut inject = ThreadFold(0);
    inject.visit_program_mut(&mut analyzed.hir);
    assert_eq!(inject.0, 1, "fixture must have one aligned carried fold");
    let error = emit(&analyzed).expect_err("thread directive must not become a sequential fold");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue),
        "{error:?}"
    );
}

/// Resolve and create the shared Cargo test temporary root.
///
/// Prefers `CARGO_TARGET_TMPDIR` verbatim, trusting Cargo/the caller to supply a managed location.
/// Otherwise derives `<target-dir>/tmp` from the running executable shaped as
/// `<target-dir>/<profile>/{deps,examples,benches}/<binary>`. Does not canonicalize the result or
/// prove that an environment override lies in a Cargo tree. No system-temp fallback is used, so
/// normal fixture cleanup and `cargo clean` can share ownership of test data.
///
/// # Panics
///
/// Panics if no override exists and the executable cannot be resolved or does not have the expected
/// layout, or if creating the root fails.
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

/// Best-effort removal of stale fixture directories, attempted once per process per prefix.
///
/// Only UTF-8 names starting with `prefix` and modification times older than 24 hours qualify.
/// Callers must choose a fixture-specific prefix: no ownership or active-use check protects
/// an old matching directory. Regular files are not removed by `remove_dir_all`. Directory listing,
/// metadata, clock, and removal failures are ignored. The prefix is recorded before I/O, so failed
/// attempts are not retried; concurrent callers do not wait for the sweep to finish. Modification
/// age is a cleanup heuristic, not a lease: a long-running fixture can still match the stale rule.
///
/// # Panics
///
/// Panics if the sweep mutex is poisoned or [`cargo_managed_temp_root`] cannot resolve/create its
/// root. Filesystem failures after root creation are otherwise best effort.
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

/// Create an owned temporary fixture directory under [`cargo_managed_temp_root`].
///
/// First attempts the shared stale sweep for `radix-test-dir-`, then creates a unique directory
/// whose prefix contains `label` and the process ID. Supply a filename-safe label; it is not
/// sanitized. `TempDir` removes the directory on drop on a best-effort basis; crash leftovers stay
/// under the managed root for [`sweep_managed_temp`] or `cargo clean`.
///
/// # Panics
///
/// Panics on managed-root/sweep setup failure or when the temporary directory cannot be created.
/// Never silently falls back to the system temporary directory.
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

/// Collect compact labels for assertion messages, preserving diagnostic order and duplicates.
///
/// Each label is `code:issue` when both exist, the single available fact otherwise, or debug-form
/// severity when neither exists. Empty input yields an empty vector. These labels omit spans,
/// arguments, and localized prose; they are explanatory text, not a diagnostic identity key.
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

/// Return whether any named argument exactly matches both `name` and `value`.
///
/// Other arguments, ordering, and duplicate names are ignored; empty arguments return false.
#[must_use]
pub fn diagnostic_arg_eq(diag: &Diagnostic, name: &str, value: &str) -> bool {
    diag.args
        .iter()
        .any(|arg| arg.name == name && arg.value == value)
}

/// Require at least one exact `name`/`value` argument pair on a diagnostic.
///
/// Other arguments and duplicate names are allowed; no severity or code requirement is imposed.
///
/// # Panics
///
/// Panics with the actual arguments when no pair matches.
pub fn assert_diagnostic_arg(diag: &Diagnostic, name: &str, value: &str) {
    assert!(
        diagnostic_arg_eq(diag, name, value),
        "expected diagnostic arg {name}={value:?}, got {:?}",
        diag.args
    );
}

/// Require the entire diagnostic argument vector to equal `args`, including order and duplicates.
///
/// An empty expected slice requires no arguments. Severity, code, issue, and source span are not
/// independently constrained beyond any facts explicitly encoded in the arguments.
///
/// # Panics
///
/// Panics when the vectors differ.
pub fn assert_diagnostic_args_eq(diag: &Diagnostic, args: &[DiagnosticArg]) {
    assert_eq!(diag.args, args);
}

/// Return whether no argument is named `legacy_message`, regardless of its value.
///
/// Empty arguments pass. This checks one prohibited prose-attachment key, not the validity or
/// localization independence of every other argument.
#[must_use]
pub fn args_have_no_legacy_message(args: &[DiagnosticArg]) -> bool {
    !args.iter().any(|arg| arg.name == "legacy_message")
}

/// Apply [`args_have_no_legacy_message`] to a diagnostic's structured arguments.
///
/// Does not inspect rendered text, severity, or any fields outside the argument vector.
#[must_use]
pub fn diagnostic_has_no_legacy_message(diag: &Diagnostic) -> bool {
    args_have_no_legacy_message(&diag.args)
}

/// Require arguments to omit the `legacy_message` prose-attachment key.
///
/// `context` labels the assertion failure only; empty arguments satisfy the check.
///
/// # Panics
///
/// Panics with the supplied context if any argument uses that name, even with an empty value.
pub fn assert_args_have_no_legacy_message(args: &[DiagnosticArg], context: &str) {
    assert!(
        args_have_no_legacy_message(args),
        "{context}: args must not carry legacy_message"
    );
}

/// Return whether `diag` carries the central-registry [`DiagnosticId`].
#[must_use]
pub fn has_id(diag: &Diagnostic, id: DiagnosticId) -> bool {
    diag.diagnostic_id == Some(id)
}

/// Require an error-severity diagnostic carrying `id`.
pub fn assert_has_error_id(diagnostics: &[Diagnostic], id: DiagnosticId) {
    assert!(
        diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected error {id:?} ({}), got {:?}",
        id.code(),
        diagnostic_facts(diagnostics)
    );
}

/// Require that no diagnostic carries `id`, regardless of severity.
pub fn assert_no_id(diagnostics: &[Diagnostic], id: DiagnosticId) {
    assert!(
        !diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(id)),
        "expected no diagnostic {id:?} ({}), got {:?}",
        id.code(),
        diagnostic_facts(diagnostics)
    );
}

/// Require unsuccessful compilation and an error diagnostic carrying `id`.
pub fn assert_compile_fails_with_id(session: &Session, name: &str, source: &str, id: DiagnosticId) {
    let result = compile_fail(session, name, source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?} ({}), got {:?}",
        id.code(),
        diagnostic_facts(&result.diagnostics)
    );
}

/// Require unsuccessful compilation and a diagnostic carrying `id` whose non-`issue` args equal `args`.
pub fn assert_compile_fails_with_id_and_args(
    session: &Session,
    name: &str,
    source: &str,
    id: DiagnosticId,
    args: &[DiagnosticArg],
) {
    let result = compile_fail(session, name, source);
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(id)
                && diag
                    .args
                    .iter()
                    .filter(|arg| arg.name != "issue")
                    .eq(args.iter())
        }),
        "expected diagnostic {id:?} ({}) with args {args:?}, got {:?}",
        id.code(),
        result.diagnostics
    );
}

/// Compile supplied source with the session policy and require `CompileResult::success`.
///
/// Uses `ModuleCompileRequest::default()` and returns the complete result unchanged. Success
/// requires output and no error diagnostics; warnings may remain. `name` supplies diagnostic/source
/// context and does not cause this wrapper to read the root text instead of `source`. The default
/// request supplies no discovered import/provider contract, even when `name` is an existing path.
/// The driver can load locale data and build-time embedded files and applies the session's warning
/// policy; this helper does not build or run emitted artifacts.
///
/// # Panics
///
/// Panics with diagnostic facts if output is absent or any error diagnostic remains.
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

/// Compile supplied source with a default request and require unsuccessful compilation.
///
/// Returns the full result for more precise rejection assertions. Failure means
/// `CompileResult::success` is false: output is absent or an error exists. It does not itself
/// require an error diagnostic or prove that output is absent. Uses the session's target/locale
/// policy and performs the same driver work as [`compile_ok`], without running emitted code.
///
/// # Panics
///
/// Panics with diagnostic facts if compilation instead succeeds.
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

/// Raw emitter fixture: analyze an ordinary aligned walk, then set its directive
/// directly so semantic admission cannot hide a silent drop in an emitter.
///
/// # Panics
/// The plain fixture must analyze and produce exactly one lockstep statement.
pub fn raw_threaded_lockstep(
    target: Target,
) -> (crate::driver::AnalyzedModule, radix_hir::HirStatement, radix_hir::HirStatement) {
    use radix_hir::{
        DefId, HirBlock, HirCatch, HirExpression, HirExpressionKind as E, HirFilum, HirFilumMode, HirId, HirStatement,
        HirStatementKind as S,
    };
    let source = "+++\nlocale = \"en\"\n+++\nmain { for from [1, 2] with [3, 4] let a with b { pass } }";
    let mut unit = crate::driver::analyze_source(&test_session(target), "aligned-walk.fab", source, Default::default())
        .expect("analyze the unthreaded walk");
    let mut stmt = unit.hir.entry.as_ref().unwrap().statements[0].clone();
    let S::Expr(walk) = &mut stmt.kind else {
        panic!("expected loop statement");
    };
    let E::ForLockstep { thread, .. } = &mut walk.kind else {
        panic!("expected lockstep");
    };
    *thread = Some(HirFilum { mode: HirFilumMode::Lane, domain: 7 });
    let span = walk.span;
    let ty = walk.ty;
    let binding_name = unit.interner.intern("failure");
    let handled = HirStatement {
        id: HirId(1000),
        kind: S::Expr(HirExpression {
            id: HirId(1001),
            ty,
            span,
            kind: E::Handled {
                body: HirBlock::simple(vec![stmt.clone()], None, span),
                catch: Box::new(HirCatch {
                    binding_def_id: DefId(1000),
                    binding_name,
                    binding_ty: None,
                    body: HirBlock::simple(Vec::new(), None, span),
                    span,
                }),
            },
        }),
        span,
    };
    (unit, stmt, handled)
}
