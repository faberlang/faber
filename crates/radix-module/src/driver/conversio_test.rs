//! Type-conversion (conversion) codegen tests. Each compiles a small Faber program
//! to Rust and asserts the emitted conversion pattern.

use super::compile;
use crate::codegen::Target;
use crate::driver::ModuleCompileRequest;
use crate::test_support::test_session_la;

// ── conversion glyph form ──

// ── text / bytes conversion ──

// ── scalar conversion ──

// ── value conversion codegen ──

#[test]
fn instant_fine_to_coarse_assignment_rejects_without_conversion() {
    let session = test_session_la(Target::HirRust);
    crate::test_support::assert_compile_fails_with_id(
        &session,
        "test.fab",
        "functio borrow(instans<ns> fine) → vacuum {\n  sit instans coarse ← fine\n}",
        crate::diagnostics::DiagnosticId::ExpressionTypeMismatch,
    );
}

// ── collection conversion ──

fn assert_list_to_tensor_conversion_rust_emit(source: &str, must_contain: &[&str], must_not_contain: &[&str]) {
    let session = test_session_la(Target::HirRust);
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let code = super::rust_output(result).code;
    for needle in must_contain {
        assert!(code.contains(needle), "expected `{needle}` in:\n{code}");
    }
    for needle in must_not_contain {
        assert!(!code.contains(needle), "did not expect `{needle}` in:\n{code}");
    }
}

// ── tensor element width lattice ──

// ── static ascription ──

// ── roundtrip through faber codegen ──

#[test]
#[cfg(feature = "hir-faber")]
fn conversion_glyph_form_roundtrips_through_faber_codegen() {
    let source = r#"incipit {
  sit _ n ← "22" ↦ signatus
  nota n
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(output.code.contains("↦ signatus"));
}

#[test]
#[cfg(feature = "hir-faber")]
fn conversion_with_recovery_roundtrips_through_faber_codegen() {
    let source = r#"incipit {
  sit _ n ← "bad" ↦ signatus ⊥ 0
  nota n
}"#;
    let result = super::faber_emit("test.fab", source);

    assert!(result.success());
    let Some(output) = result.output else {
        panic!("expected faber output");
    };
    assert!(output.code.contains("↦ signatus ⊥ 0"));
}
