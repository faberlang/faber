// The shader contract is a WGSL-target contract: every case compiles to WGSL.
#![cfg(feature = "mir-wgsl")]

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{AnalyzeRequest, ModuleCompileRequest, analyze_source, compile};
use crate::test_support::test_session_la;

fn compile_source(source: &str) -> crate::CompileResult {
    compile(
        &test_session_la(Target::MirWgsl),
        "shader_contract.fab",
        source,
        ModuleCompileRequest::default(),
    )
}

const VERTEX_LAYOUT_FN: &str = r#"
@ shader_contract "vertex_layout"
functio vertex_layout_matches(
numerus geo, numerus index, textus source_name,
numerus location, numerus format_code, numerus offset_bytes,
numerus stride_bytes, numerus step_mode_code, numerus role_code
) → bivalens {
redde verum
}
"#;

#[test]
fn contract_unknown_role_is_structured_diagnostic() {
    let source = r#"
@ shader_contract "banana"
functio contract_fn() → bivalens {
redde verum
}
"#;
    let result = compile_source(source);
    assert!(!result.success(), "unknown contract role must fail closed");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractRoleUnknown))
    );
}

#[test]
fn contract_non_constant_fact_argument_is_structured_diagnostic() {
    let source = format!(
        r#"
{VERTEX_LAYOUT_FN}
incipit {{
sit numerus location ← 0
adfirma vertex_layout_matches(0, 0, "position", location, 3, 0, 12, 1, 1) mori "position layout"
}}
"#
    );
    let result = compile_source(&source);
    assert!(!result.success(), "non-constant contract argument must fail closed");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractArgNonConstant))
    );
}

#[test]
fn contract_duplicate_fact_is_rejected_not_merged() {
    let source = format!(
        r#"
{VERTEX_LAYOUT_FN}
incipit {{
adfirma vertex_layout_matches(0, 0, "position", 0, 3, 0, 12, 1, 1) mori "position layout"
adfirma vertex_layout_matches(0, 0, "position", 0, 4, 0, 16, 1, 1) mori "conflicting position layout"
}}
"#
    );
    let result = compile_source(&source);
    assert!(!result.success(), "duplicate/conflicting facts must be rejected");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractFactConflict))
    );
}

#[test]
fn contract_unknown_code_fails_closed() {
    let source = format!(
        r#"
{VERTEX_LAYOUT_FN}
incipit {{
adfirma vertex_layout_matches(0, 0, "position", 0, 99, 0, 12, 1, 1) mori "bogus format code"
}}
"#
    );
    let result = compile_source(&source);
    assert!(!result.success(), "unknown format code must fail closed");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractCodeUnsupported)),
        "rejected code must report the unsupported-code identity: {:?}",
        result.diagnostics
    );
}

#[test]
fn contract_malformed_arity_is_distinct_diagnostic() {
    // The arity guard is reachable for a contract call whose argument
    // count still type-checks (optional `sponte` parameter omitted), so
    // the driver must report the malformed-call identity — never the
    // duplicate/conflict identity.
    let source = r#"
@ shader_contract "vertex_layout"
functio vertex_layout_matches(
numerus geo, numerus index, textus source_name,
numerus location, numerus format_code, numerus offset_bytes,
numerus stride_bytes, numerus step_mode_code sponte
) → bivalens {
redde verum
}

incipit {
adfirma vertex_layout_matches(0, 0, "position", 0, 3, 0, 12) mori "missing step mode code"
}
"#;
    let result = compile_source(source);
    assert!(!result.success(), "wrong-argument-count contract call must fail closed");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractArgCount)),
        "arity mismatch must report the arity identity, not the conflict identity: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .all(|diag| diag.diagnostic_id != Some(DiagnosticId::ShaderContractFactConflict)),
        "arity mismatch must not be reported as a duplicate/conflict"
    );
}

const BOUND_RESOURCE_BINDING_FN: &str = r#"
@ shader_contract "bound_resource_binding"
functio bound_resource_binding_matches(
numerus group, numerus binding, textus source_name
) → bivalens {
redde verum
}
"#;

const RESOURCE_BINDING_FN: &str = r#"
@ shader_contract "resource_binding"
functio resource_binding_matches(
numerus group, numerus binding, numerus kind_code, numerus role_code,
numerus access_code, numerus element_count, numerus layout_code,
textus source_name, numerus stage_io_role_code
) → bivalens {
redde verum
}
"#;

#[test]
fn contract_bound_resource_binding_yields_one_fact() {
    let source = format!(
        r#"
{BOUND_RESOURCE_BINDING_FN}
incipit {{
adfirma bound_resource_binding_matches(1, 2, "tex") mori "tex binding"
}}
"#
    );
    let analysis = analyze_source(
        &test_session_la(Target::MirWgsl),
        "shader_contract.fab",
        &source,
        AnalyzeRequest::default(),
    )
    .unwrap_or_else(|diagnostics| panic!("analysis failed: {diagnostics:?}"));
    let mut diagnostics = Vec::new();
    let facts = super::collect_shader_contract_facts(
        &analysis.hir,
        &analysis.types,
        &analysis.interner,
        &analysis.resolver,
        "shader_contract.fab",
        &mut diagnostics,
    );
    assert!(diagnostics.is_empty(), "unexpected diagnostics: {diagnostics:?}");
    assert_eq!(facts.bound_resource_bindings.len(), 1);
    let fact = &facts.bound_resource_bindings[0];
    assert_eq!(fact.group, 1);
    assert_eq!(fact.binding, 2);
    assert_eq!(fact.source_name, "tex");
    assert!(fact.provenance.source.is_some());
    assert!(facts.resource_bindings.is_empty());
}

#[test]
fn contract_bound_and_plain_resource_binding_share_conflict_key() {
    let source = format!(
        r#"
{RESOURCE_BINDING_FN}
{BOUND_RESOURCE_BINDING_FN}
incipit {{
adfirma resource_binding_matches(0, 1, 1, 1, 1, 64, 1, "transform", 3) mori "transform buffer"
adfirma bound_resource_binding_matches(0, 1, "tex") mori "tex binding on the same slot"
}}
"#
    );
    let result = compile_source(&source);
    assert!(!result.success(), "same (group, binding) across roles must be rejected");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractFactConflict)),
        "shared (group, binding) must report the conflict identity: {:?}",
        result.diagnostics
    );
}

#[test]
fn contract_bound_resource_binding_non_constant_argument_is_diagnostic() {
    let source = format!(
        r#"
{BOUND_RESOURCE_BINDING_FN}
incipit {{
sit numerus binding ← 2
adfirma bound_resource_binding_matches(1, binding, "tex") mori "tex binding"
}}
"#
    );
    let result = compile_source(&source);
    assert!(!result.success(), "non-constant bound binding argument must fail closed");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractArgNonConstant))
    );
}

#[test]
fn contract_bound_resource_binding_wrong_arity_is_diagnostic() {
    let source = r#"
@ shader_contract "bound_resource_binding"
functio bound_resource_binding_matches(
numerus group, numerus binding, textus source_name sponte
) → bivalens {
redde verum
}

incipit {
adfirma bound_resource_binding_matches(1, 2) mori "missing source name"
}
"#;
    let result = compile_source(source);
    assert!(!result.success(), "wrong-argument-count bound binding call must fail closed");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ShaderContractArgCount)),
        "arity mismatch must report the arity identity: {:?}",
        result.diagnostics
    );
}
