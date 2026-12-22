//! JSON value literal semantic validation and tabula-ascription tests.
//! See design topic: inline-json-value

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::{DiagnosticArg, DiagnosticId};
use crate::driver::ModuleCompileRequest;
use crate::test_support::{assert_compile_fails_with_id, assert_compile_fails_with_id_and_args, test_session_la};

// ── JSON value literal typecheck ──

#[test]
fn json_value_literal_empty_object_without_cell_is_named_error() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "empty.fab",
        "incipit {\n    sit _ e ← {}\n    nota e\n}",
        DiagnosticId::InferredConstructorNoExpectedType,
    );
}

#[test]
fn json_value_literal_rejects_duplicate_keys_at_top_level() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id_and_args(
        &session,
        "dup.fab",
        "incipit {\n    sit _ d ← { \"a\": 1, \"b\": 2, \"a\": 3 }\n    nota d\n}",
        DiagnosticId::JsonDuplicateKey,
        &[DiagnosticArg::new("key", "a")],
    );
}

#[test]
fn json_value_literal_rejects_duplicate_keys_in_nested_object() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id_and_args(
        &session,
        "dup2.fab",
        "incipit {\n    sit _ d ← { \"outer\": { \"x\": 1, \"x\": 2 } }\n    nota d\n}",
        DiagnosticId::JsonDuplicateKey,
        &[DiagnosticArg::new("key", "x")],
    );
}

#[test]
#[cfg(feature = "hir-faber")]
fn json_value_literal_round_trips_through_faber_codegen() {
    let source = "incipit {\n    sit _ d ← { \"a\": 1, \"b\": true }\n    nota d\n}";
    let first = super::faber_emit("rt1.fab", source);
    assert!(first.success(), "first compile failed: {:?}", first.diagnostics);
    let Some(out) = first.output else {
        panic!("expected faber output")
    };
    assert!(out.code.contains("{ \"a\": 1"), "expected JSON round-trip, got:\n{}", out.code);
    assert!(out.code.contains("true"), "expected JSON true wire token, got:\n{}", out.code);
}

// ── JSON value → tabula<K,V> ascribe ──

#[test]
fn json_value_ascribed_to_map_rejects_value_type_mismatch() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "mismatch.fab",
        "incipit {\n    sit tabula<textus, textus> bad ← { \"a\": 1 }\n    nota bad\n}",
        DiagnosticId::JsonValueTypeMismatch,
    );
}

#[test]
fn json_value_ascribed_to_map_rejects_null_for_non_value_value_type() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "null-mismatch.fab",
        "incipit {\n    sit tabula<textus, numerus> bad ← { \"a\": null }\n    nota bad\n}",
        DiagnosticId::JsonValueTypeMismatch,
    );
}

#[test]
fn json_value_ascribed_to_map_rejects_non_text_key_type() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "key-mismatch.fab",
        "incipit {\n    sit tabula<signatus, numerus> bad ← { \"a\": 1 }\n    nota bad\n}",
        DiagnosticId::JsonMapKeyMustBeString,
    );
}

#[test]
fn json_value_ascribed_to_map_rejects_nested_value_when_v_is_not_value() {
    let session = test_session_la(Target::HirRust);
    assert_compile_fails_with_id(
        &session,
        "nested.fab",
        "incipit {\n    sit tabula<textus, numerus> bad ← { \"a\": { \"x\": 1 } }\n    nota bad\n}",
        DiagnosticId::JsonNestedValueRequiresValor,
    );
}
