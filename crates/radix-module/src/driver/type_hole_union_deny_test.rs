//! THU-U-06 — deny promotion smoke for WARN016/WARN017.
//!
//! The WARN016/WARN017 catalog codes (U-03) now fire at finalize (U-05). This
//! unit proves the **pre-existing** deny machinery promotes them: deny-all
//! fails a WARN016/017 source, per-code deny promotes only the named code, and
//! `is_known_diagnostic_code` still rejects unknown codes. No product code is
//! touched — this unit proves the driver seam, it does not fix it.
//!
//! Closeout filter: `cargo test -p radix --lib type_hole_union_deny`.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::{DiagnosticId, is_known_diagnostic_code};
use crate::driver::{AnalyzeRequest, Config, DiagnosticPolicy, ModuleCompileRequest, Session, analyze_source};
use crate::{CompileResult, Diagnostic};

/// Emits both shape warnings: `_` solved to a multi-member union (WARN016) and
/// `∪` solved to a single type (WARN017).
const WARN016_WARN017_SOURCE: &str = r"
typus Valor = signatus ∪ textus
incipit {
    sit _ v ← 1 ∷ Valor
    sit ∪ only ← 1
    nota v
    nota only
}
";

fn compile_with_policy(policy: DiagnosticPolicy) -> CompileResult {
    let config = Config::default()
        .with_target(Target::HirRust)
        .with_diagnostic_policy(policy)
        .with_latin_locale();
    let session = Session::new(config);
    compile(&session, "test.fab", WARN016_WARN017_SOURCE, ModuleCompileRequest::default())
}

fn has_id_promoted(result: &CompileResult, id: DiagnosticId) -> bool {
    result
        .diagnostics
        .iter()
        .any(|diag| diag.diagnostic_id == Some(id) && diag.is_error())
}

fn has_id_as_warning(result: &CompileResult, id: DiagnosticId) -> bool {
    result
        .diagnostics
        .iter()
        .any(|diag| diag.diagnostic_id == Some(id) && !diag.is_error())
}

#[test]
fn baseline_source_emits_both_hole_warnings() {
    // Sanity on the analysis path (stops before codegen): the fixture really
    // carries WARN016 + WARN017 as warnings, which the deny tests promote.
    let session = Session::new(
        Config::default()
            .with_target(Target::HirRust)
            .with_latin_locale(),
    );
    let diagnostics = match analyze_source(&session, "test.fab", WARN016_WARN017_SOURCE, AnalyzeRequest::default()) {
        Ok(unit) => unit.diagnostics,
        Err(diags) => diags,
    };
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnMonomorphicHoleSolvedToUnion016) && !d.is_error()),
        "fixture must emit WarnMonomorphicHoleSolvedToUnion016 as a warning: {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::WarnUnionHoleSolvedMonomorphically017) && !d.is_error()),
        "fixture must emit WarnUnionHoleSolvedMonomorphically017 as a warning: {diagnostics:?}"
    );
    assert!(
        !diagnostics.iter().any(Diagnostic::is_error),
        "fixture must not hard-error: {diagnostics:?}"
    );
}

#[test]
fn deny_all_warnings_fails_warn016_warn017_source() {
    let result = compile_with_policy(DiagnosticPolicy::deny_warnings());
    assert!(
        !result.success(),
        "deny-all-warnings must fail the build: {:?}",
        result.diagnostics
    );
    assert!(
        has_id_promoted(&result, DiagnosticId::WarnMonomorphicHoleSolvedToUnion016),
        "WarnMonomorphicHoleSolvedToUnion016 must be promoted to error under deny-all: {:?}",
        result.diagnostics
    );
    assert!(
        has_id_promoted(&result, DiagnosticId::WarnUnionHoleSolvedMonomorphically017),
        "WarnUnionHoleSolvedMonomorphically017 must be promoted to error under deny-all: {:?}",
        result.diagnostics
    );
}

#[test]
fn deny_warn016_promotes_only_warn016() {
    let result = compile_with_policy(
        DiagnosticPolicy::default().with_deny(DiagnosticId::WarnMonomorphicHoleSolvedToUnion016.code()),
    );
    assert!(
        !result.success(),
        "denied WarnMonomorphicHoleSolvedToUnion016 must fail the build: {:?}",
        result.diagnostics
    );
    assert!(
        has_id_promoted(&result, DiagnosticId::WarnMonomorphicHoleSolvedToUnion016),
        "WarnMonomorphicHoleSolvedToUnion016 must be promoted: {:?}",
        result.diagnostics
    );
    assert!(
        has_id_as_warning(&result, DiagnosticId::WarnUnionHoleSolvedMonomorphically017),
        "WarnUnionHoleSolvedMonomorphically017 must stay a warning when only WarnMonomorphicHoleSolvedToUnion016 is denied: {:?}",
        result.diagnostics
    );
}

#[test]
fn deny_warn017_promotes_only_warn017() {
    let result = compile_with_policy(
        DiagnosticPolicy::default().with_deny(DiagnosticId::WarnUnionHoleSolvedMonomorphically017.code()),
    );
    assert!(
        !result.success(),
        "denied WarnUnionHoleSolvedMonomorphically017 must fail the build: {:?}",
        result.diagnostics
    );
    assert!(
        has_id_promoted(&result, DiagnosticId::WarnUnionHoleSolvedMonomorphically017),
        "WarnUnionHoleSolvedMonomorphically017 must be promoted: {:?}",
        result.diagnostics
    );
    assert!(
        has_id_as_warning(&result, DiagnosticId::WarnMonomorphicHoleSolvedToUnion016),
        "WarnMonomorphicHoleSolvedToUnion016 must stay a warning when only WarnUnionHoleSolvedMonomorphically017 is denied: {:?}",
        result.diagnostics
    );
}

#[test]
fn is_known_diagnostic_code_still_rejects_unknown_codes() {
    assert!(
        is_known_diagnostic_code(DiagnosticId::WarnMonomorphicHoleSolvedToUnion016.code()),
        "WarnMonomorphicHoleSolvedToUnion016 is a catalog code"
    );
    assert!(
        is_known_diagnostic_code(DiagnosticId::WarnUnionHoleSolvedMonomorphically017.code()),
        "WarnUnionHoleSolvedMonomorphically017 is a catalog code"
    );
    assert!(!is_known_diagnostic_code("WARN099"), "unknown code must be rejected");
    assert!(!is_known_diagnostic_code("NOTACODE"), "garbage code must be rejected");
}
