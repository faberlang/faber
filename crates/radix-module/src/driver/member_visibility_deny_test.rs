//! D5.5 interim — redundant member `@ publica` (WARN028) is a warning by
//! default and an error under deny-all-warnings.

use super::compile;
use crate::CompileResult;
use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, DiagnosticPolicy, ModuleCompileRequest, Session};

const MEMBER_PUBLICA_SOURCE: &str = r#"
genus Demo {
    @ publica
    varia textus nomen
}
incipit {
    nota "salve"
}
"#;

fn compile_with_policy(policy: DiagnosticPolicy) -> CompileResult {
    let config = Config::default()
        .with_target(Target::HirRust)
        .with_diagnostic_policy(policy)
        .with_latin_locale();
    compile(
        &Session::new(config),
        "test.fab",
        MEMBER_PUBLICA_SOURCE,
        ModuleCompileRequest::default(),
    )
}

#[cfg(feature = "hir-rust")]
#[test]
fn member_public_is_a_warning_by_default() {
    let result = compile_with_policy(DiagnosticPolicy::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::RedundantMemberPublic) && !diag.is_error()),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn member_public_is_an_error_under_deny_all_warnings() {
    let result = compile_with_policy(DiagnosticPolicy::deny_warnings());
    assert!(!result.success(), "{:?}", result.diagnostics);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::RedundantMemberPublic) && diag.is_error()),
        "{:?}",
        result.diagnostics
    );
}
