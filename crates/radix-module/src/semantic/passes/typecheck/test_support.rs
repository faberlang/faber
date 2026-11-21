//! Shared assertions for driver-backed typecheck integration tests.
//!
//! Compile helpers call `Compiler::compile_str` and require target output for
//! acceptance; analysis helpers call `driver::analyze_source` without emission.
//! Analysis includes the driver's admission and post-typecheck work, not just
//! the typechecker. Returned diagnostics flatten success and failure arms;
//! `analyze_ok` instead preserves the analyzed module and its coherent arenas.
//!
//! Sources use the default reader policy unless an `_la` helper installs a
//! Latin session default. Source frontmatter can still override that default;
//! `_la` is not an explicit reader override. All use `test.fab` as diagnostic
//! identity, not an input file to load, and supply no discovered import contract
//! even if a file with that name exists. Configuration may still load locale
//! data. No helper executes emitted programs or invokes a host target compiler,
//! so compile acceptance is not an execution proof. Assertions panic on unmet
//! expectations and match structured issue arguments rather than localized prose;
//! non-error diagnostics are
//! accepted unless a helper explicitly asks for an issue.
//!
//! Some helpers are unused in individual test builds; the dead-code allowance
//! keeps this common assertion vocabulary available across the hosted suites.

#![allow(dead_code)]

use crate::codegen::Target;
use crate::diagnostics::Diagnostic;
use crate::driver::{self, AnalyzeRequest, AnalyzedModule};
use crate::hir::HirStatementKind;
use crate::semantic::{SemanticError, TypeId};
use crate::{CompileResult, Compiler, Config};

/// File name used for diagnostic identity in compile/analyse calls.
const TEST_NAME: &str = "test.fab";

/// Select a target while retaining the default reader and diagnostic policy.
fn config_for(target: Target) -> Config {
    Config::default().with_target(target)
}

/// Select Latin as the fallback reader; source frontmatter can still select another pack.
fn latin_config_for(target: Target) -> Config {
    Config::default().with_target(target).with_latin_locale()
}

// ---------------------------------------------------------------------------
// Compile path (driver analysis and target emission; no host build or execution)
// ---------------------------------------------------------------------------

/// Keep the fixture name stable while running analysis and requested target emission.
fn compile_with_config(config: Config, source: &str) -> CompileResult {
    // The production driver retires the Metal text lane; the tests of the old
    // emitter read its text through the lane's test-support helper.
    #[cfg(feature = "mir-metal")]
    if config.target == Target::MirMetal {
        let session = driver::Session::new(config);
        return driver::metal_text_probe::compile_metal_text_probe(&session, TEST_NAME, source);
    }
    Compiler::new(config).compile_str(TEST_NAME, source)
}

/// Compile in memory for the Rust target under the default reader policy.
///
/// Returns output and all diagnostics without asserting success. An unavailable
/// target or front-end/emission failure is represented in `CompileResult`.
#[must_use]
pub fn compile_and_get_result(source: &str) -> CompileResult {
    compile_with_config(config_for(Target::HirRust), source)
}

/// Compile for Rust with a Latin default reader; otherwise use
/// `compile_and_get_result`'s result and failure contract.
#[must_use]
pub fn compile_and_get_result_la(source: &str) -> CompileResult {
    compile_with_config(latin_config_for(Target::HirRust), source)
}

/// Compile in memory for `target`, returning output and diagnostics even on failure.
///
/// Uses the default reader policy and performs no assertion of target availability
/// or compilation success. No generated program is built or run.
#[must_use]
pub fn compile_for_target_and_get_result(source: &str, target: Target) -> CompileResult {
    compile_with_config(config_for(target), source)
}

/// Compile for `target` with a Latin default reader, returning the same result
/// carrier as `compile_for_target_and_get_result` without asserting success.
#[must_use]
pub fn compile_for_target_and_get_result_la(source: &str, target: Target) -> CompileResult {
    compile_with_config(latin_config_for(target), source)
}

/// Compile for Rust and return only diagnostics, discarding any generated output.
///
/// An empty list alone is not an assertion that target output was produced.
#[must_use]
pub fn compile_and_get_diagnostics(source: &str) -> Vec<Diagnostic> {
    compile_and_get_result(source).diagnostics
}

/// Return Rust compile diagnostics under a Latin default reader, discarding output.
#[must_use]
pub fn compile_and_get_diagnostics_la(source: &str) -> Vec<Diagnostic> {
    compile_and_get_result_la(source).diagnostics
}

// ---------------------------------------------------------------------------
// Analysis path (full driver analysis and admission; no codegen)
// ---------------------------------------------------------------------------

/// Flatten both driver result arms so diagnostic assertions need not unpack a module.
fn analyze_with_config(config: Config, source: &str) -> Vec<Diagnostic> {
    let session = driver::Session::new(config);
    match driver::analyze_source(&session, TEST_NAME, source, AnalyzeRequest::default()) {
        Ok(unit) => unit.diagnostics,
        Err(diagnostics) => diagnostics,
    }
}

/// Run driver analysis, including post-typecheck admission, without code generation.
///
/// Diagnostics are collected from both the `Ok(AnalyzedModule.diagnostics)` and
/// `Err(Vec<Diagnostic>)` arms so callers always receive a flat list. Uses the
/// Rust target's analysis policy; warnings are retained and HIR is discarded.
#[must_use]
pub fn analyze_and_get_diagnostics(source: &str) -> Vec<Diagnostic> {
    analyze_with_config(config_for(Target::HirRust), source)
}

/// Return analysis diagnostics under the Rust policy and a Latin default reader;
/// both success and failure arms are flattened as in `analyze_and_get_diagnostics`.
#[must_use]
pub fn analyze_and_get_diagnostics_la(source: &str) -> Vec<Diagnostic> {
    analyze_with_config(latin_config_for(Target::HirRust), source)
}

/// Require the driver to return a coherent module and no remaining error diagnostics.
fn analyze_ok_with_config(config: Config, source: &str) -> AnalyzedModule {
    let session = driver::Session::new(config);
    let unit = driver::analyze_source(&session, TEST_NAME, source, AnalyzeRequest::default()).expect("analyze");
    assert!(
        !unit.diagnostics.iter().any(Diagnostic::is_error),
        "diagnostics: {:?}",
        unit.diagnostics
    );
    unit
}

/// Analyze under the Rust policy and return HIR with its matching arenas and facts.
///
/// Warnings are permitted; no code is generated.
///
/// # Panics
///
/// Panics if analysis fails or the returned module carries any error diagnostic.
pub fn analyze_ok(source: &str) -> AnalyzedModule {
    analyze_ok_with_config(config_for(Target::HirRust), source)
}

/// Return an analyzed module under a Latin default reader, allowing warnings.
///
/// # Panics
///
/// Panics on failed analysis or any error diagnostic, as in `analyze_ok`.
pub fn analyze_ok_la(source: &str) -> AnalyzedModule {
    analyze_ok_with_config(latin_config_for(Target::HirRust), source)
}

/// Return present type IDs of immediate entry-block local statements in order.
///
/// Untyped locals and non-local statements are skipped; nested blocks are not
/// traversed. IDs refer to `unit.types`, not a new or portable type namespace.
/// An empty list means no typed immediate locals, not necessarily no locals.
/// Repeated types retain repeated IDs; the helper neither deduplicates nor
/// resolves them, so tests can assert declaration order as well as type identity.
///
/// # Panics
///
/// Panics if the module has no entry block.
pub fn entry_local_tys(unit: &AnalyzedModule) -> Vec<TypeId> {
    let entry = unit.hir.entry.as_ref().expect("incipit");
    entry
        .statements
        .iter()
        .filter_map(|stmt| match &stmt.kind {
            HirStatementKind::Local(local) => local.ty,
            _ => None,
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Compile-path assertions
// ---------------------------------------------------------------------------

/// Require both emitted output and no error diagnostics; warnings alone are allowed.
fn assert_result_accepts(result: &CompileResult) {
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
}

/// Require Rust compilation to produce output without error diagnostics.
///
/// # Panics
///
/// Panics when `CompileResult::success` is false; warnings alone are allowed.
pub fn assert_accepts(source: &str) {
    assert_result_accepts(&compile_and_get_result(source));
}

/// Require Rust compile acceptance with a Latin default reader.
///
/// # Panics
///
/// Panics if compilation produces no output or any error diagnostic.
pub fn assert_accepts_la(source: &str) {
    assert_result_accepts(&compile_and_get_result_la(source));
}

/// Require compilation for `target` to produce output without error diagnostics.
///
/// # Panics
///
/// Panics if compilation fails, including when the target is unavailable.
pub fn assert_accepts_for_target(source: &str, target: Target) {
    assert_result_accepts(&compile_for_target_and_get_result(source, target));
}

/// Require compile acceptance for `target` with a Latin default reader.
///
/// # Panics
///
/// Panics on missing output or any error diagnostic, including target refusal.
pub fn assert_accepts_for_target_la(source: &str, target: Target) {
    assert_result_accepts(&compile_for_target_and_get_result_la(source, target));
}

/// Check failure independently of issue matching, so a warning cannot prove rejection.
fn assert_rejects_result_with_issue(result: &CompileResult, issue: &str) {
    assert!(!result.success(), "expected failure, got: {:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.issue() == Some(issue)),
        "expected diagnostic issue {issue:?}, got: {:?}",
        result.diagnostics
    );
}

/// Compile for the Rust target, assert failure, and assert at least
/// one ERROR-level diagnostic carries the given issue tag.
///
/// Does **not** match warnings — only diagnostics where `is_error()` is true.
/// Uses the default reader policy and matches the issue tag exactly.
///
/// # Panics
///
/// Panics if compilation succeeds or no error carries `issue`.
pub fn assert_rejects_with_issue(source: &str, issue: &str) {
    assert_rejects_result_with_issue(&compile_and_get_result(source), issue);
}

/// Require Rust compile rejection with an error carrying `issue`, using a Latin reader default.
///
/// # Panics
///
/// Panics on successful compilation or absence of the expected error issue.
pub fn assert_rejects_with_issue_la(source: &str, issue: &str) {
    assert_rejects_result_with_issue(&compile_and_get_result_la(source), issue);
}

/// Compile for a specific target, assert failure, and assert an ERROR
/// diagnostic carries the given issue tag.
///
/// # Panics
///
/// Panics on successful compilation or absence of an error carrying `issue`.
pub fn assert_rejects_with_issue_for_target(source: &str, target: Target, issue: &str) {
    assert_rejects_result_with_issue(&compile_for_target_and_get_result(source, target), issue);
}

/// Require rejection for `target` with an error carrying `issue`, using a Latin reader default.
///
/// # Panics
///
/// Panics on successful compilation or absence of the expected error issue.
pub fn assert_rejects_with_issue_for_target_la(source: &str, target: Target, issue: &str) {
    assert_rejects_result_with_issue(&compile_for_target_and_get_result_la(source, target), issue);
}

/// Match any non-error severity; this deliberately does not require compile success.
fn assert_warns_result_with_issue(result: &CompileResult, issue: &str) {
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| !diag.is_error() && diag.issue() == Some(issue)),
        "expected warning with issue {issue:?}, got: {:?}",
        result.diagnostics
    );
}

/// Compile for Rust and require a non-error diagnostic carrying `issue`.
///
/// Despite the helper's name, any non-error severity matches, and unrelated
/// errors or missing output do not fail this assertion.
///
/// # Panics
///
/// Panics if no non-error diagnostic carries the expected issue.
pub fn assert_warns_with_issue(source: &str, issue: &str) {
    assert_warns_result_with_issue(&compile_and_get_result(source), issue);
}

/// Require a non-error compile diagnostic carrying `issue`, using a Latin reader default.
///
/// Does not require compile success or exclude unrelated errors.
///
/// # Panics
///
/// Panics if no non-error diagnostic carries the expected issue.
pub fn assert_warns_with_issue_la(source: &str, issue: &str) {
    assert_warns_result_with_issue(&compile_and_get_result_la(source), issue);
}

// ---------------------------------------------------------------------------
// Analysis-path assertions
// ---------------------------------------------------------------------------

/// Check severity only; these assertions do not inspect HIR or target output.
fn assert_diagnostics_accept(diagnostics: &[Diagnostic]) {
    assert!(!diagnostics.iter().any(Diagnostic::is_error), "diagnostics: {diagnostics:?}");
}

/// Require analysis diagnostics to contain no errors; warnings and an empty list pass.
///
/// # Panics
///
/// Panics if any returned diagnostic is an error.
pub fn assert_analysis_accepts(source: &str) {
    assert_diagnostics_accept(&analyze_and_get_diagnostics(source));
}

/// Require no analysis error diagnostics with a Latin default reader.
///
/// # Panics
///
/// Panics if any returned diagnostic is an error.
pub fn assert_analysis_accepts_la(source: &str) {
    assert_diagnostics_accept(&analyze_and_get_diagnostics_la(source));
}

/// Require the named issue on an error rather than merely any matching diagnostic.
fn assert_diagnostics_reject_with_issue(diagnostics: &[Diagnostic], issue: &str) {
    assert!(
        diagnostics.iter().any(Diagnostic::is_error),
        "expected failure, got: {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.issue() == Some(issue)),
        "expected diagnostic issue {issue:?}, got: {diagnostics:?}",
    );
}

/// Run analysis-only, assert at least one error diagnostic, and assert an
/// error diagnostic carries the given issue tag.
///
/// # Panics
///
/// Panics if there are no errors or no error carries `issue`.
pub fn assert_analysis_rejects_with_issue(source: &str, issue: &str) {
    assert_diagnostics_reject_with_issue(&analyze_and_get_diagnostics(source), issue);
}

/// Require an analysis error carrying `issue`, using a Latin default reader.
///
/// # Panics
///
/// Panics if there are no errors or no error carries the expected issue.
pub fn assert_analysis_rejects_with_issue_la(source: &str, issue: &str) {
    assert_diagnostics_reject_with_issue(&analyze_and_get_diagnostics_la(source), issue);
}

// ---------------------------------------------------------------------------
// SemanticError helpers (before conversion to normalized driver diagnostics)
// ---------------------------------------------------------------------------

/// Return whether `err` has no `legacy_message` argument and at least one `issue` argument
/// whose value equals `issue`. Other arguments, including additional `issue` arguments, are
/// unrestricted; this does not assert or render the error. It does not check severity or an
/// enclosing compilation result.
#[must_use]
pub fn semantic_error_has_issue(err: &SemanticError, issue: &str) -> bool {
    crate::test_support::args_have_no_legacy_message(&err.args)
        && err
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue)
}
