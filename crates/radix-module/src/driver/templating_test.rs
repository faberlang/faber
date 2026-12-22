//! Template/scriptum, block strings, ASCII literals, bytes literals, value
//! assignment policy, and related literal-emission tests.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::{DiagnosticArg, DiagnosticId};
use crate::driver::ModuleCompileRequest;
use crate::test_support::{assert_compile_fails_with_id, assert_compile_fails_with_id_and_args, test_session_la};

// ── template / forma / scriptum ──

// ── block strings (guillemets) ──

#[test]
fn block_string_opener_glyphs_are_rejected() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ quote ← ❝he said \"salve\"❞\n  nota quote\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(!result.success());
    // `❝` is an unexpected character, not a block-string token.
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.diagnostic_id == Some(DiagnosticId::UnexpectedCharacter))
    );
}

// ── ASCII literals ──

#[ignore = "slow: spawns external toolchain smoke (cargo/go/tsc); run with --ignored"]
#[test]
fn ascii_literal_compiles_to_faber_ascii() {
    let session = test_session_la(Target::HirRust);
    let source = "incipit {\n  sit _ route ← 'pg:query'\n  nota route\n}";
    let result = compile(&session, "test.fab", source, ModuleCompileRequest::default());

    assert!(result.success());
    let output = super::rust_output(result);
    assert!(output.code.contains("faber::Ascii::new(\"pg:query\")"));
    crate::backend_smoke::assert_hir_emitted_smoke(Target::HirRust, &output.code, "ascii-literal");
}

#[test]
fn ascii_literal_rejects_non_ascii_content() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id_and_args(
        &session,
        "test.fab",
        "incipit {\n  sit _ bad ← 'café'\n  nota bad\n}",
        DiagnosticId::AsciiLiteralNotAsciiScalar,
        &[DiagnosticArg::new("character", "é")],
    );
}

#[test]
fn ascii_literal_rejects_template_application() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id_and_args(
        &session,
        "test.fab",
        "incipit {\n  sit _ id ← 1\n  sit _ bad ← 'route'(id)\n  nota bad\n}",
        DiagnosticId::AsciiLiteralTemplateApplication,
        &[],
    );
}

// ── bytes literal ──

#[test]
fn bytes_literal_rejects_odd_hex_digit_count() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id_and_args(
        &session,
        "test.fab",
        "incipit {\n  sit lista<b8> bad ← |abc|\n  nota bad\n}",
        DiagnosticId::BytesLiteralOddDigitCount,
        &[],
    );
}

#[test]
fn bytes_literal_rejects_invalid_hex_character() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id_and_args(
        &session,
        "test.fab",
        "incipit {\n  sit lista<b8> bad ← |de ad g0|\n  nota bad\n}",
        DiagnosticId::BytesLiteralInvalidCharacter,
        &[DiagnosticArg::new("character", "g")],
    );
}

#[test]
fn bytes_literal_rejects_template_application() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id_and_args(
        &session,
        "test.fab",
        "incipit {\n  sit _ id ← 1\n  sit _ bad ← |00|(id)\n  nota bad\n}",
        DiagnosticId::BytesLiteralTemplateApplication,
        &[],
    );
}

// ── byte list with a `u8` return ──
//
// The element of `lista<b8>` is the raw-bits `b8`; a number is spelled `u8`,
// and the two convert explicitly (`↦ u8`).

// ── value unification ──

#[test]
fn bare_assignment_rejects_value_to_concrete_targets() {
    let session = test_session_la(Target::HirRust);
    for (name, source) in [
        ("valor-to-numerus.fab", "incipit {\n  sit signatus n ← { \"a\": 1 }\n}"),
        ("valor-to-textus.fab", "incipit {\n  sit textus s ← { \"a\": 1 }\n}"),
        ("valor-to-bivalens.fab", "incipit {\n  sit bivalens b ← { \"a\": 1 }\n}"),
        ("valor-to-fractus.fab", "incipit {\n  sit fractus f ← { \"a\": 1 }\n}"),
        ("valor-to-lista.fab", "incipit {\n  sit lista<signatus> xs ← { \"a\": 1 }\n}"),
    ] {
        assert_compile_fails_with_id(&session, name, source, DiagnosticId::ExpressionTypeMismatch);
    }
}

#[test]
fn bare_assignment_rejects_scalar_narrowing() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "fractus-to-numerus.fab",
        "incipit {\n  sit signatus n ← 1.5\n}",
        DiagnosticId::ExpressionTypeMismatch,
    );
    assert_compile_fails_with_id(
        &session,
        "textus-to-ascii.fab",
        "incipit {\n  sit ascii a ← \"uber\"\n}",
        DiagnosticId::ExpressionTypeMismatch,
    );
}

#[test]
fn bare_assignment_rejects_json_map_shape_mismatches() {
    let session = test_session_la(Target::HirRust);
    for (name, source, id) in [
        (
            "f8-null-to-numerus.fab",
            "incipit {\n  sit tabula<textus, numerus> x ← { \"a\": null }\n}",
            DiagnosticId::JsonValueTypeMismatch,
        ),
        (
            "f9-textus-to-numerus.fab",
            "incipit {\n  sit tabula<textus, numerus> x ← { \"a\": \"95\" }\n}",
            DiagnosticId::JsonValueTypeMismatch,
        ),
        (
            "f10-array-to-numerus.fab",
            "incipit {\n  sit tabula<textus, numerus> x ← { \"a\": [1, 2] }\n}",
            DiagnosticId::JsonNestedValueRequiresValor,
        ),
        (
            "f11-wrong-key-type.fab",
            "incipit {\n  sit tabula<signatus, numerus> x ← { \"a\": 1 }\n}",
            DiagnosticId::JsonMapKeyMustBeString,
        ),
    ] {
        assert_compile_fails_with_id(&session, name, source, id);
    }
}

#[test]
fn explicit_assignment_rejects_numeric_narrowing() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "explicit-fractus-to-numerus.fab",
        "incipit {\n  varia signatus n ← 1\n  n ← n + 1.5\n}",
        DiagnosticId::AssignmentTypeMismatch,
    );
}

#[test]
fn bare_json_literal_does_not_implicitly_assign_to_value() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "json-direct-valor.fab",
        "incipit {\n  sit valor v ← { \"a\": 1 }\n}",
        DiagnosticId::InitializerAnnotationMismatch,
    );
}
