//! design note: a `tabula` key or `copia` element must be hashable — no `fractus`
//! (any width), no mutable collections; `iuncta`, `genus` and `discretio`
//! keys are hashable when every part is. Rejected at the declaring type.
//!
//! Assertions are structured (`code` + `DiagnosticId`), never rendered prose.

use radix_diagnostics::DiagnosticId;

use crate::test_support;

fn assert_rejects(source: &str, expected: DiagnosticId) {
    let result = test_support::analyze_source_la(source);
    let err = result
        .diagnostics
        .iter()
        .find(|err| err.is_error() && err.diagnostic_id == Some(expected))
        .unwrap_or_else(|| panic!("missing {expected:?} in {:?}", result.diagnostics));
    assert_eq!(crate::semantic_spec(err.kind).code, "SEM010");
}

#[test]
fn float_map_key_rejects() {
    assert_rejects(
        r"
incipit {
    varia tabula<f64, signatus> m ← vacua
    nota m.longitudo()
}",
        DiagnosticId::MapKeyNotHashable,
    );
}

#[test]
fn unsized_float_map_key_rejects_in_parameter() {
    assert_rejects(
        r"
functio probe(tabula<fractus, signatus> m) → signatus {
    redde m.longitudo()
}",
        DiagnosticId::MapKeyNotHashable,
    );
}

#[test]
fn list_map_key_rejects() {
    assert_rejects(
        r"
functio probe(tabula<lista<signatus>, signatus> m) → signatus {
    redde m.longitudo()
}",
        DiagnosticId::MapKeyNotHashable,
    );
}

#[test]
fn float_set_element_rejects() {
    assert_rejects(
        r"
functio probe(copia<f32> s) → signatus {
    redde s.longitudo()
}",
        DiagnosticId::CopiaElementNotHashable,
    );
}

#[test]
fn tuple_key_with_float_part_rejects() {
    assert_rejects(
        r"
functio probe(tabula<iuncta<textus, f64>, signatus> m) → signatus {
    redde m.longitudo()
}",
        DiagnosticId::MapKeyNotHashable,
    );
}

#[test]
fn record_key_with_float_field_rejects() {
    assert_rejects(
        r"
genus Punctum {
    sit f64 x
}

functio probe(tabula<Punctum, signatus> m) → signatus {
    redde m.longitudo()
}",
        DiagnosticId::MapKeyNotHashable,
    );
}

#[test]
fn nested_map_in_record_field_type_rejects() {
    assert_rejects(
        r"
genus Index {
    sit tabula<f64, textus> by_weight
}
",
        DiagnosticId::MapKeyNotHashable,
    );
}
