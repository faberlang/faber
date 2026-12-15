#![cfg(feature = "private-tests")]
//! Tests for rectangular list-to-tensor shape resolution.
//!
//! These tests prove that rectangular list literals resolve to tensor shapes
//! and that irregular or type-mismatched lists produce the expected
//! `ListaToTensorError` diagnostics.

use super::lista_tensor_conversio::{
    ListaToTensorError, ListaToTensorShape, RectangularListaLiteralError,
    analyze_rectangular_lista_literal, ensure_lista_numerus_type, padded_literal_facts,
    resolve_bounded_lista_padded_shape, resolve_lista_to_tensor_shape,
    validate_lista_to_tensor_source,
};
use crate::{IndexExpr, Primitive, Type, TypeId, TypeTable};
use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_lexer::Span;

#[test]
fn list_tensor_conversion_resolves_literal_rank_one_shape() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let target = types.intern(Type::Tensor(number, shape));

    assert_eq!(
        resolve_lista_to_tensor_shape(target, &types),
        Some(ListaToTensorShape::Literal(vec![3]))
    );
}

#[test]
fn list_tensor_conversion_resolves_literal_rank_two_shape() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, crate::NumericWidth::F32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let three = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, three]));
    let target = types.intern(Type::Tensor(f32, shape));

    assert_eq!(
        resolve_lista_to_tensor_shape(target, &types),
        Some(ListaToTensorShape::Literal(vec![2, 3]))
    );
}

#[test]
fn list_tensor_conversion_uses_infer_one_d_for_non_literal_shape() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let shape = types.fresh_index_infer_var();
    let shape = types.intern_index(IndexExpr::Infer(shape));
    let target = types.intern(Type::Tensor(number, shape));

    assert_eq!(
        resolve_lista_to_tensor_shape(target, &types),
        Some(ListaToTensorShape::InferOneD)
    );
}

#[test]
fn list_tensor_conversion_validates_flat_source() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor = types.intern(Type::Tensor(number, shape));

    assert_eq!(
        validate_lista_to_tensor_source(list, tensor, &types),
        Ok(())
    );
}

#[test]
fn list_tensor_conversion_rejects_nested_source() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let inner = types.array(number);
    let nested = types.array(inner);
    let shape = types.intern_index(IndexExpr::Literal(3));
    let tensor = types.intern(Type::Tensor(number, shape));

    assert_eq!(
        validate_lista_to_tensor_source(nested, tensor, &types),
        Err(ListaToTensorError::NestedList)
    );
}

#[test]
fn list_tensor_conversion_ensures_shape_list_type() {
    let mut types = TypeTable::new();
    let shape_ty = ensure_lista_numerus_type(&mut types);

    assert!(matches!(
        types.get(shape_ty),
        Type::Array(elem) if types.equals(*elem, types.primitive(Primitive::Int))
    ));
}

#[test]
fn rectangular_list_literal_analyzer_flattens_rank_two_literal() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let target = tensor_type(&mut types, number, &[2, 2]);
    let expr = nested_int_literal(&mut types, number, &[&[1, 2], &[3, 4]]);

    let analyzed =
        analyze_rectangular_lista_literal(&expr, target, &types).expect("rectangular literal");

    assert_eq!(analyzed.leaf_elem, number);
    assert_eq!(analyzed.dims, vec![2, 2]);
    assert_eq!(analyzed.flat_leaves.len(), 4);
}

#[test]
fn rectangular_list_literal_analyzer_rejects_ragged_rows() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let target = tensor_type(&mut types, number, &[2, 2]);
    let expr = nested_int_literal(&mut types, number, &[&[1, 2], &[3]]);

    assert!(matches!(
        analyze_rectangular_lista_literal(&expr, target, &types),
        Err(RectangularListaLiteralError::RowLengthMismatch)
    ));
}

#[test]
fn rectangular_list_literal_analyzer_rejects_shape_mismatch() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let target = tensor_type(&mut types, number, &[3, 3]);
    let expr = nested_int_literal(&mut types, number, &[&[1, 2], &[3, 4]]);

    assert!(matches!(
        analyze_rectangular_lista_literal(&expr, target, &types),
        Err(RectangularListaLiteralError::ShapeMismatch)
    ));
}

#[test]
fn rectangular_list_literal_analyzer_sizes_from_walked_leaves_not_declared_dims() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    // The declared col is a valid i64 dim, so it passes `dim_to_usize`; sizing
    // the buffer from it aborts before the per-row mismatch is ever reported.
    let target = tensor_type(&mut types, number, &[1, 9_223_372_036_854_775_800]);
    let expr = nested_int_literal(&mut types, number, &[&[1]]);

    assert!(matches!(
        analyze_rectangular_lista_literal(&expr, target, &types),
        Err(RectangularListaLiteralError::RowLengthMismatch)
    ));
}

fn tensor_type(types: &mut TypeTable, elem: crate::TypeId, dims: &[u64]) -> crate::TypeId {
    let mut dim_ids = Vec::with_capacity(dims.len());
    for dim in dims {
        dim_ids.push(types.intern_index(IndexExpr::Literal(*dim)));
    }
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    types.intern(Type::Tensor(elem, shape))
}

fn nested_int_literal(
    types: &mut TypeTable,
    elem: crate::TypeId,
    rows: &[&[u64]],
) -> HirExpression {
    let row_ty = types.array(elem);
    let outer_ty = types.array(row_ty);
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(
            rows.iter()
                .enumerate()
                .map(|(row_index, row)| {
                    HirArrayElement::Expr(HirExpression {
                        id: HirId(u32::try_from(row_index + 1).expect("fixture index fits u32")),
                        kind: HirExpressionKind::Array(
                            row.iter()
                                .enumerate()
                                .map(|(col_index, value)| {
                                    HirArrayElement::Expr(HirExpression {
                                        id: HirId(
                                            u32::try_from(10 + row_index * 10 + col_index)
                                                .expect("fixture index fits u32"),
                                        ),
                                        kind: HirExpressionKind::Literal(HirLiteral::Int(*value)),
                                        ty: Some(elem),
                                        span: Span::default(),
                                    })
                                })
                                .collect(),
                        ),
                        ty: Some(row_ty),
                        span: Span::default(),
                    })
                })
                .collect(),
        ),
        ty: Some(outer_ty),
        span: Span::default(),
    }
}

fn bounded_list(types: &mut TypeTable, elem: TypeId, n: u64) -> TypeId {
    let capacity = types.intern_index(IndexExpr::Literal(n));
    types.intern(Type::BoundedArray {
        element: elem,
        capacity,
    })
}

#[test]
fn list_tensor_conversion_admits_bounded_numeric_source() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, crate::NumericWidth::F32);
    let list = bounded_list(&mut types, f32, 8);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.intern(Type::Tensor(f32, shape));

    assert_eq!(
        validate_lista_to_tensor_source(list, tensor, &types),
        Ok(())
    );
    assert_eq!(
        resolve_bounded_lista_padded_shape(list, tensor, &types),
        Some((f32, 8))
    );
}

#[test]
fn list_tensor_conversion_rejects_bounded_non_numeric_source() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let list = bounded_list(&mut types, text, 8);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.intern(Type::Tensor(text, shape));

    assert_eq!(
        validate_lista_to_tensor_source(list, tensor, &types),
        Err(ListaToTensorError::NonNumericElement)
    );
    assert_eq!(
        resolve_bounded_lista_padded_shape(list, tensor, &types),
        None
    );
}

#[test]
fn list_tensor_conversion_rejects_capacity_dim_mismatch() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, crate::NumericWidth::F32);
    let list = bounded_list(&mut types, f32, 8);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.intern(Type::Tensor(f32, shape));

    assert_eq!(
        validate_lista_to_tensor_source(list, tensor, &types),
        Err(ListaToTensorError::CapacityMismatch)
    );
    assert_eq!(
        resolve_bounded_lista_padded_shape(list, tensor, &types),
        None
    );
}

#[test]
fn list_tensor_conversion_keeps_unbounded_source_on_flat_path() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, crate::NumericWidth::F32);
    let list = types.array(f32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.intern(Type::Tensor(f32, shape));

    assert_eq!(
        validate_lista_to_tensor_source(list, tensor, &types),
        Ok(())
    );
    assert_eq!(
        resolve_bounded_lista_padded_shape(list, tensor, &types),
        None
    );
}

// Check-level coverage for the conversion target's `_` extents: the target
// type is authoritative, so one hole infers from the flat element count.

#[test]
fn list_tensor_conversion_padded_shape_requires_matching_target_element() {
    // The padded snapshot fills dead slots with source-element values, so a
    // target tensor of a different element type is not a padded snapshot.
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let text = types.primitive(Primitive::String);
    let list = bounded_list(&mut types, number, 8);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.intern(Type::Tensor(text, shape));

    assert_eq!(
        validate_lista_to_tensor_source(list, tensor, &types),
        Err(ListaToTensorError::ElementMismatch)
    );
    assert_eq!(
        resolve_bounded_lista_padded_shape(list, tensor, &types),
        None
    );
}

#[test]
fn list_tensor_conversion_rejects_literal_list_for_text_tensor() {
    // A literal adopts the tensor element by store rules, so a numeric
    // literal cannot be stored into a `textus` element.
    let result = crate::test_support::analyze_source_la(
        r"incipit {
  sit tensor<textus, [3]> t ← [1, 2, 3] ↦ tensor<textus, [3]>
  nota t.longitudo()
}",
    );
    assert!(!result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

#[test]
fn list_tensor_conversion_rejects_rank_two_target_whose_leading_dim_matches_capacity() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, crate::NumericWidth::F32);
    let list = bounded_list(&mut types, f32, 8);
    // `tensor<f32, [8, 3]>`: the leading dim equals the capacity, but the
    // padded snapshot only fills a rank-1 `[N]` tensor.
    let tensor = tensor_type(&mut types, f32, &[8, 3]);

    assert_eq!(
        validate_lista_to_tensor_source(list, tensor, &types),
        Err(ListaToTensorError::CapacityMismatch)
    );
    assert_eq!(
        resolve_bounded_lista_padded_shape(list, tensor, &types),
        None
    );
    assert_eq!(padded_literal_facts(list, tensor, &types), None);
}

// The corpus ascription fixture keeps its list and tensor on one `fractus`
// element carrier, and the earlier `lista<f32>` source stays refused by the
// same element check.
#[test]
fn list_tensor_conversion_unresolved_source_ascription_keeps_the_element_carrier() {
    let corpus = include_str!(
        "../../../corpus/behavior/lista-tensor-conversio/unresolved-source-ascription-to-tensor-typechecks/main.fab"
    );
    let source = corpus
        .split("+++ faber\n")
        .nth(1)
        .expect("source section")
        .split("\n+++ text")
        .next()
        .expect("source");
    let accepted = crate::test_support::analyze_source_la(source);
    assert!(accepted.is_ok(), "{:?}", accepted.diagnostics);

    let mismatched = source.replace("sit lista<fractus> flat", "sit lista<f32> flat");
    assert_ne!(mismatched, source);
    let refused = crate::test_support::analyze_source_la(&mismatched);
    assert!(
        refused.diagnostics.iter().any(|d| d.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::ListToTensorElementMismatch)),
        "{:?}",
        refused.diagnostics
    );
}

/// Extract the `+++ faber` block of a committed corpus case so a crate test
/// drives the same authored `la` body the corpus lane runs.
fn committed_la_body(case: &str) -> String {
    let body = case
        .split_once("+++ faber\n")
        .expect("corpus case carries a faber block")
        .1;
    body.split_once("\n+++ ")
        .map_or(body, |(source, _)| source)
        .to_owned()
}

/// The committed tensor-lift `la` body analyzes clean at `Target::MirClif`:
/// both rank-two tensors are plain float literals, so the rectangular
/// classifier admits them and reports no SEM016 conversion refusal.
#[test]
fn rectangular_rank_two_literal_accepts_the_committed_la_tensor_lift_body() {
    let source = committed_la_body(include_str!(
        "../../../corpus/behavior/tensor-lift/a-wide-scalar-rounds-to-the-element-width-before-the-operation/main.fab"
    ));
    let fixture =
        crate::test_support::analyze_source_for_target_la(&source, radix_target::Target::MirClif);
    assert!(
        fixture.result.success(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

/// Signed float literals use the same rectangular tensor route as unsigned cells.
#[test]
fn rectangular_rank_two_literal_accepts_a_negated_float_at_mir_clif() {
    let source = "incipit {
    sit tensor<f32, [2, 2]> highs ← [[0.0, -1.0], [1.5, 1.0]] ↦ tensor<f32, [2, 2]>
    nota highs.flatten()
}
";
    let fixture =
        crate::test_support::analyze_source_for_target_la(source, radix_target::Target::MirClif);
    assert!(
        fixture.result.success(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

/// Negating a variable is not a signed literal and remains refused.
#[test]
fn rectangular_rank_two_literal_rejects_a_negated_variable_at_mir_clif() {
    let source = "incipit {
    sit f32 x ← 1.0
    sit tensor<f32, [2, 2]> highs ← [[0.0, -x], [1.5, 1.0]] ↦ tensor<f32, [2, 2]>
    nota highs.flatten()
}
";
    let fixture =
        crate::test_support::analyze_source_for_target_la(source, radix_target::Target::MirClif);
    assert!(
        fixture.result.diagnostics.iter().any(|err| err.is_error()
            && err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::RectangularListLiteralLeaf)),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn rectangular_rank_two_signed_float_corpus_analyzes_at_mir_clif() {
    let source = committed_la_body(include_str!(
        "../../../corpus/behavior/tensor-rectangular-signed-float/main.fab"
    ));
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let fixture = crate::test_support::analyze_source_with_config(&source, config);
    assert!(
        fixture.result.success(),
        "diagnostics: {:?}",
        fixture.result.diagnostics
    );
}
