//! Regression coverage for the tensor type-directed construction and reshape clean break.
//!
//! These tests lock the typecheck behaviour for `tensor.creata()`, `tensor.structa()`,
//! `tensor.formata()`, and receiver-based alternatives (`crea`, `forma`, `formata`).
//! They also verify that stale API shapes produce structured diagnostics.

use radix_diagnostics::DiagnosticId;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn accepts(source: &str) {
    let result = compile(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_with_id(source: &str, id: DiagnosticId) {
    crate::test_support::assert_rejects_with_id_la(source, id);
}

const IMPORT: &str = r#"importa ex "norma:tensor" tensor
"#;

#[test]
fn static_tensor_create_and_construct_accept_complete_type_args() {
    accepts(
        &(IMPORT.to_owned()
            + r"incipit {
  sit tf32[2, 2] grid ← tensor.creata<tf32[2, 2]>(0.0)
  sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  sit tf32[2, 3] data ← tensor.structa<tf32[2, 3]>(flat)
  nota grid.longitudo()
  nota data.longitudo()
}"),
    );
}

#[test]
fn rejects_old_tensor_create_with_runtime_shape() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata(0.0, [2, 2])
}"),
        DiagnosticId::TensorCreataCompleteTypeArgRequired,
    );
}

#[test]
fn rejects_old_tensor_create_element_type_arg_with_runtime_shape() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata<numerus>(0, [2, 2])
}"),
        DiagnosticId::TensorTypeArgIncomplete,
    );
}

#[test]
fn rejects_element_only_tensor_create_type_arg() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata<f32>(0.0)
}"),
        DiagnosticId::TensorTypeArgIncomplete,
    );
}

#[test]
fn rejects_tensor_construct_shape() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
  sit _ grid ← tensor.structa_forma(flat, [2, 3])
}"),
        DiagnosticId::TensorStructaShapeRemoved,
    );
}

#[test]
fn rejects_tensor_create_without_complete_type_arg() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"incipit {
  sit _ grid ← tensor.creata(0.0)
}"),
        DiagnosticId::TensorCreataCompleteTypeArgRequired,
    );
}

#[test]
fn rejects_tensor_create_element_type_mismatch_at_assignment() {
    rejects_with_id(
        &(IMPORT.to_owned()
            + r#"incipit {
  sit _ grid ← tensor.creata<tf32[2, 2]>("bad")
}"#),
        DiagnosticId::SemanticArgumentTypeMismatch,
    );
}

#[test]
fn tensor_type_directed_count_terms_normalize_and_refuse_unknowns() {
    use crate::index::IndexExpr;
    use crate::tensor_type_directed::{CountTerm, count_term};
    use radix_lexer::Symbol;
    let mut types = crate::TypeTable::new();
    let h = types.intern_index(IndexExpr::Param(Symbol(2)));
    let d = types.intern_index(IndexExpr::Param(Symbol(1)));
    let one = types.intern_index(IndexExpr::Literal(1));
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![h, one, two, d, three, h]));
    assert_eq!(
        count_term(shape, &types),
        Some(CountTerm {
            coefficient: 6,
            factors: vec![Symbol(1), Symbol(2), Symbol(2)]
        })
    );
    let empty = types.intern_index(IndexExpr::Tuple(vec![]));
    assert_eq!(
        count_term(empty, &types),
        Some(CountTerm {
            coefficient: 1,
            factors: vec![]
        })
    );
    let huge = types.intern_index(IndexExpr::Literal(u64::MAX));
    let overflow = types.intern_index(IndexExpr::Tuple(vec![huge, two]));
    assert_eq!(count_term(overflow, &types), None);
    let zero = types.intern_index(IndexExpr::Literal(0));
    let zero_shape = types.intern_index(IndexExpr::Tuple(vec![huge, two, zero, h]));
    assert_eq!(
        count_term(zero_shape, &types),
        Some(CountTerm {
            coefficient: 0,
            factors: vec![]
        })
    );
    let unknown = types.intern_index(IndexExpr::Unspecified);
    let invalid = types.intern_index(IndexExpr::Tuple(vec![zero, unknown]));
    assert_eq!(count_term(invalid, &types), None);
}

#[test]
fn tensor_type_directed_symbolic_formata_requires_matching_counts() {
    accepts(
        r"
functio reshape_one<magnitudo D>(tf32[D] data) → tensor<f32, [1, D]> {
    redde data.formata<tensor<f32, [1, D]>>()
}
",
    );
    rejects_with_id(
        r"
functio bad<magnitudo D, magnitudo E>(tf32[D] data) → tf32[E] {
    redde data.formata<tf32[E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) → tf32[4] {
    redde data.formata<tf32[4]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D, magnitudo E>(tf32[0, D] data) → tf32[0, E] {
    redde data.formata<tf32[0, E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) → tensor<numerus, [1, D]> {
    redde data.formata<tensor<numerus, [1, D]>>()
}
",
        DiagnosticId::TensorFormataElementTypeMismatch,
    );
}

#[test]
fn tensor_type_directed_formata_hole_uses_expected_tensor() {
    accepts(
        r"
functio reshape<magnitudo D>(tf32[D] data) → tf32[1, D] {
    redde data.formata<_>()
}
",
    );
    accepts(
        r"
functio consume(tf32[1, 4] data) { nota data.longitudo() }
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    sit tf32[4] data ← flat ↦ tf32[4]
    sit tf32[1, 4] view ← data.formata<_>()
    consume(data.formata<_>())
}
",
    );
    rejects_with_id(
        r"
incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    sit tf32[4] data ← flat ↦ tf32[4]
    sit numerus wrong ← data.formata<_>()
}
",
        DiagnosticId::TensorFormataHoleRequiresExpectedType,
    );
    rejects_with_id(
        &(IMPORT.to_owned()
            + r"
incipit {
    sit tf32[4] data ← tensor.creata<_>(0.0)
}
"),
        DiagnosticId::TensorTypeArgIncomplete,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) {
    sit _ result ← data.formata<_>()
}
",
        DiagnosticId::TensorFormataHoleRequiresExpectedType,
    );
    rejects_with_id(
        r"
functio bad<magnitudo D>(tf32[D] data) → tf32[2, D] {
    redde data.formata<_>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
}

#[test]
fn tensor_type_directed_symbolic_formata_proves_count_with_facts() {
    // A dominating `adfirma` product equality proves the split reshape.
    accepts(
        r"
functio reshape<magnitudo H, magnitudo DH, magnitudo QD>(tf32[H, DH] data) → tf32[QD] {
    adfirma H * DH ≡ QD
    redde data.formata<tf32[QD]>()
}
",
    );
    // The same proof on a `si` guard's taken edge.
    accepts(
        r"
functio reshape_guard<magnitudo H, magnitudo DH, magnitudo QD>(tf32[H, DH] data, bivalens flag) {
    si H * DH ≡ QD {
        sit tf32[QD] out ← data.formata<tf32[QD]>()
    }
    si H * DH ≢ QD {
        nota flag
    } secus {
        sit tf32[QD] out ← data.formata<tf32[QD]>()
    }
}
",
    );
    // A fact naming other parameters does not prove the needed equality.
    rejects_with_id(
        r"
functio bad<magnitudo H, magnitudo DH, magnitudo QD, magnitudo E>(tf32[H, DH] data) → tf32[E] {
    adfirma H * DH ≡ QD
    redde data.formata<tf32[E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    // A branch-local assertion is unwound with its frame; the join drops it.
    rejects_with_id(
        r"
functio bad<magnitudo H, magnitudo DH, magnitudo QD>(tf32[H, DH] data, bivalens flag) → tf32[QD] {
    si flag ergo {
        adfirma H * DH ≡ QD
    }
    redde data.formata<tf32[QD]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
    // Zero products stay refused even when an assertion is present.
    rejects_with_id(
        r"
functio bad<magnitudo D, magnitudo E>(tf32[0, D] data) → tf32[0, E] {
    adfirma D ≡ E
    redde data.formata<tf32[0, E]>()
}
",
        DiagnosticId::TensorFormataUnprovenSymbolicReshape,
    );
}
