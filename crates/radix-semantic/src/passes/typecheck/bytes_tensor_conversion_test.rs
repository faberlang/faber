//! Typecheck pins for `octeti ↦ tensor<E, [shape]> via be|le`: a faithful
//! bit reinterpretation of the bytes. Assertions are on code, issue, and
//! args; never on message text.

use crate::test_support::{analyze_source_la, assert_accepts_la, assert_rejects_with_id_la};
use crate::{SemanticError, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;

const UNSPECIFIED: DiagnosticId = DiagnosticId::ListB8ToTensorUnspecified;
const LENGTH: DiagnosticId = DiagnosticId::ListB8ToTensorLengthMismatch;

fn arg<'a>(err: &'a SemanticError, name: &str) -> Option<&'a str> {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn error_with_id(source: &str, id: DiagnosticId) -> SemanticError {
    let result = analyze_source_la(source);
    result
        .diagnostics
        .iter()
        .find(|err| err.is_error() && err.diagnostic_id == Some(id))
        .unwrap_or_else(|| panic!("expected {id:?}, got {:?}", result.diagnostics))
        .clone()
}

fn assert_no_id(source: &str, unexpected: DiagnosticId) {
    let result = analyze_source_la(source);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|err| err.diagnostic_id == Some(unexpected)),
        "unexpected diagnostic {unexpected:?}: {:?}",
        result.diagnostics
    );
}

fn read(element: &str, shape: &str, hint: &str) -> String {
    format!("incipit {{ sit _ t ← |00 01 02 03| ↦ tensor<{element}, {shape}> via {hint} }}")
}

// --- accepted -------------------------------------------------------------

#[test]
fn every_element_width_is_accepted_with_a_matching_literal() {
    let eight = "00 01 02 03 04 05 06 07";
    for (element, count) in [
        ("u8", 8),
        ("i8", 8),
        ("i16", 4),
        ("u16", 4),
        ("i32", 2),
        ("u32", 2),
        ("i64", 1),
        ("u64", 1),
        ("f32", 2),
        ("f64", 1),
    ] {
        if matches!(element, "u8" | "i8") {
            // An 8-bit element has no byte order and takes no clause (B6).
            assert_accepts_la(&format!(
                "incipit {{ sit _ t ← |{eight}| ↦ tensor<{element}, [{count}]> }}"
            ));
            continue;
        }
        for hint in ["le", "be"] {
            assert_accepts_la(&format!(
                "incipit {{ sit _ t ← |{eight}| ↦ tensor<{element}, [{count}]> via {hint} }}"
            ));
        }
    }
}

#[test]
fn runtime_length_source_is_accepted_without_a_static_check() {
    assert_accepts_la("incipit { sit _ t ← |00 01 02 03|[0‥4] ↦ tensor<f32, [1]> via le }");
    assert_no_id(
        "functio w(lista<b8> b) → tensor<f32, [4]> ⇥ textus { redde b ↦ tensor<f32, [4]> via le }",
        LENGTH,
    );
}

#[test]
fn non_literal_extents_are_not_rejected_here() {
    assert_no_id(
        "functio w(lista<b8> b, magnitudo N) → tensor<f32, [N]> ⇥ textus { redde b ↦ tensor<f32, [N]> via le }",
        UNSPECIFIED,
    );
    assert_no_id(
        "functio w(lista<b8> b, magnitudo N) → tensor<f32, [N]> ⇥ textus { redde b ↦ tensor<f32, [N]> via le }",
        LENGTH,
    );
}

#[test]
fn handlers_cover_the_failable_conversion() {
    assert_accepts_la(concat!(
        "functio w(lista<b8> b) → signatus {\n",
        "    fac {\n        sit _ t ← b ↦ tensor<f32, [2]> via le\n        redde 1\n",
        "    } cape err {\n        redde 0\n    }\n",
        "}\n",
    ));
    assert_accepts_la(
        "functio w(lista<b8> b) → tensor<f32, [2]> ⇥ textus {\n    redde b ↦ tensor<f32, [2]> via le\n}\n",
    );
    assert_accepts_la(
        "functio w(lista<b8> b, tensor<f32, [2]> d) → tensor<f32, [2]> {\n    redde b ↦ tensor<f32, [2]> via le ⊥ d\n}\n",
    );
}

// --- rejected: hint -------------------------------------------------------

#[test]
fn missing_hint_is_unspecified() {
    let err = error_with_id(
        "incipit { sit _ t ← |00 01 02 03| ↦ tensor<f32, [1]> }",
        UNSPECIFIED,
    );
    assert_eq!(err.kind, SemanticErrorKind::ConversionInvalid);
}

#[test]
fn one_byte_elements_take_an_optional_byte_order_clause() {
    assert_accepts_la("incipit { sit _ t ← |00 01| ↦ tensor<u8, [2]> }");
    for hint in ["le", "be"] {
        assert_accepts_la(&format!(
            "incipit {{ sit _ t ← |00 01| ↦ tensor<u8, [2]> via {hint} }}"
        ));
    }
}

#[test]
fn hex_hint_is_unspecified() {
    for hint in ["hex"] {
        assert_rejects_with_id_la(
            &read("f32", "[1]", hint),
            radix_diagnostics::DiagnosticId::ListB8ToTensorUnspecified,
        );
    }
}

#[test]
fn code_hint_is_rejected_by_the_character_code_gate() {
    // `code` is claimed first by the littera row check, which names every
    // non-code-point pair `code_hint_pair_mismatch`.
    assert_rejects_with_id_la(
        &read("f32", "[1]", "code"),
        radix_diagnostics::DiagnosticId::CodeHintPairMismatch,
    );
}

#[test]
fn misspelled_endian_hint_is_rejected_as_an_unknown_hint() {
    // The lowering hint gate names it before typecheck sees the pair, as for
    // every other conversion row; the checker never admits the pair.
    assert_rejects_with_id_la(
        &read("f32", "[1]", "LE"),
        radix_diagnostics::DiagnosticId::ConversionViaUnknownHint,
    );
}

// --- rejected: element ----------------------------------------------------

#[test]
fn half_float_elements_are_two_byte_rows() {
    // Ruled: a half-float element reads its two bytes in the hinted order
    // (four bytes fill `tensor<f16, [2]>`), and the refusals stay by name.
    for element in ["f16", "bf16"] {
        for hint in ["le", "be"] {
            assert_accepts_la(&read(element, "[2]", hint));
            error_with_id(&read(element, "[3]", hint), LENGTH);
        }
        assert_rejects_with_id_la(
            &format!("incipit {{ sit _ t ← |00 01 02 03| ↦ tensor<{element}, [2]> }}"),
            radix_diagnostics::DiagnosticId::ListB8ToTensorUnspecified,
        );
    }
}

// --- rejected: static length ----------------------------------------------

#[test]
fn static_literal_length_mismatch_carries_expected_and_actual() {
    let err = error_with_id(&read("f32", "[2]", "le"), LENGTH);
    assert_eq!(err.kind, SemanticErrorKind::ConversionInvalid);
    assert_eq!(arg(&err, "expected"), Some("8"));
    assert_eq!(arg(&err, "actual"), Some("4"));
}

#[test]
fn static_length_mismatch_multiplies_every_extent() {
    let err = error_with_id(&read("i16", "[2, 3]", "be"), LENGTH);
    assert_eq!(arg(&err, "expected"), Some("12"));
    assert_eq!(arg(&err, "actual"), Some("4"));
}

#[test]
fn static_window_length_mismatch_is_rejected() {
    let err = error_with_id(
        "incipit { sit _ t ← |00 01 02 03 04 05 06 07|[0‥8] ↦ tensor<f32, [1]> via le }",
        LENGTH,
    );
    assert_eq!(arg(&err, "expected"), Some("4"));
    assert_eq!(arg(&err, "actual"), Some("8"));
}

// --- rejected: handler ----------------------------------------------------

// --- the lowering hint gate ------------------------------------------------

#[test]
fn tensor_target_takes_a_via_hint() {
    assert_no_id(
        "functio w(lista<b8> b) → tensor<f32, [2]> ⇥ textus { redde b ↦ tensor<f32, [2]> via le }",
        DiagnosticId::ConversionViaTargetTakesNoHint,
    );
}

// --- inverse: tensor ↦ bytes via be|le -----------------------------------

const TENSOR_UNSPECIFIED: DiagnosticId = DiagnosticId::TensorToListB8Unspecified;
const TENSOR_ELEMENT: DiagnosticId = DiagnosticId::TensorToListB8ElementUnsupported;

#[test]
fn tensor_to_bytes_is_accepted_for_every_element_and_order_and_is_infallible() {
    for element in [
        "u8", "i8", "i16", "u16", "i32", "u32", "i64", "u64", "f32", "f64",
    ] {
        if matches!(element, "u8" | "i8") {
            // An 8-bit element has no byte order and takes no clause (B6).
            assert_accepts_la(&format!(
                "functio w(tensor<{element}, [2, 2]> t) → lista<b8> {{ redde t ↦ lista<b8> }}"
            ));
            continue;
        }
        for hint in ["le", "be"] {
            // No `⇥` and no handler: the row cannot fail.
            assert_accepts_la(&format!(
                "functio w(tensor<{element}, [2, 2]> t) → lista<b8> {{ redde t ↦ lista<b8> via {hint} }}"
            ));
        }
    }
}

#[test]
fn tensor_to_bounded_bytes_checks_recovery_and_hint() {
    for element in ["cf32", "cf64"] {
        assert_accepts_la(&format!(
            "functio w(tensor<{element}, [1]> t, lista<b8, [4]> fallback) → lista<b8, [4]> {{ redde t ↦ lista<b8, [4]> via le ⊥ fallback }}"
        ));
    }
    error_with_id(
        "functio w(tensor<cf32, [1]> t, lista<b8, [4]> fallback) → lista<b8, [4]> { redde t ↦ lista<b8, [4]> ⊥ fallback }",
        DiagnosticId::ComplexEndianHintRequired,
    );
}

#[test]
fn tensor_to_bytes_takes_an_optional_byte_order_clause_on_one_byte_elements() {
    for element in ["u8", "i8"] {
        for hint in ["le", "be"] {
            assert_accepts_la(&format!(
                "functio w(tensor<{element}, [2]> t) → lista<b8> {{ redde t ↦ lista<b8> via {hint} }}"
            ));
        }
    }
}

#[test]
fn tensor_to_bytes_without_a_hint_is_unspecified_even_for_one_byte_elements() {
    // B6: an 8-bit element takes no clause, so it is no longer unspecified
    // without one; every wider element still is.
    assert_accepts_la("functio w(tensor<u8, [2]> t) → lista<b8> { redde t ↦ lista<b8> }");
    for element in ["i16", "u32", "f32", "f64"] {
        let err = error_with_id(
            &format!("functio w(tensor<{element}, [2]> t) → lista<b8> {{ redde t ↦ lista<b8> }}"),
            TENSOR_UNSPECIFIED,
        );
        assert_eq!(err.kind, SemanticErrorKind::ConversionInvalid);
    }
}

#[test]
fn tensor_to_bytes_with_an_unsupported_element_is_declined_by_name() {
    // A half-float element is a ruled two-byte row (both orders); an unsized
    // number has no exact byte layout and is still declined by name.
    for element in ["f16", "bf16"] {
        for hint in ["le", "be"] {
            assert_accepts_la(&format!(
                "functio w(tensor<{element}, [2]> t) → lista<b8> {{ redde t ↦ lista<b8> via {hint} }}"
            ));
        }
    }
    let err = error_with_id(
        "functio w(tensor<signatus, [2]> t) → lista<b8> { redde t ↦ lista<b8> via le }",
        TENSOR_ELEMENT,
    );
    assert_eq!(err.kind, SemanticErrorKind::ConversionInvalid);
}

// --- record (fixed-layout genus) elements -------------------

/// A neutral fixed-layout record: one `f16` and a 32-slot `i8` array. The
/// checker never reads the layout; the run-time conversion resolves it.
const RECORD: &str = "genus Tabula {\n    varia f16 a\n    varia lista<i8, magnitudo 32> b\n}\n";

fn record_read(shape: &str, hint: &str) -> String {
    format!(
        "{RECORD}functio w(lista<b8> b) → signatus ⇥ textus {{ sit _ t ← b ↦ tensor<Tabula, {shape}> via {hint}\n redde 1 }}"
    )
}

#[test]
fn record_element_is_accepted_with_literal_extents() {
    // A run-time extent rides the same row; the runner tests cover its shape
    // operand.
    for shape in ["[4]", "[2, 3]"] {
        assert_accepts_la(&record_read(shape, "le"));
    }
}

#[test]
fn record_element_gets_no_static_length_check() {
    // The record width lives in the layout law, not in the checker, so a
    // static byte window of any length reaches the run-time check.
    assert_accepts_la(&format!(
        "{RECORD}incipit {{ sit _ t ← |00 01 02 03|[0‥4] ↦ tensor<Tabula, [4]> via le }}"
    ));
}

#[test]
fn record_element_requires_the_little_endian_clause() {
    assert_rejects_with_id_la(
        &format!("{RECORD}incipit {{ sit _ t ← |00 01 02 03| ↦ tensor<Tabula, [1]> }}"),
        radix_diagnostics::DiagnosticId::ListB8ToTensorUnspecified,
    );
    assert_rejects_with_id_la(
        &record_read("[4]", "be"),
        radix_diagnostics::DiagnosticId::ListB8ToTensorRecordBigEndian,
    );
}
