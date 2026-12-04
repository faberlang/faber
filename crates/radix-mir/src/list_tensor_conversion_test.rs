use super::*;
use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_lexer::Span;
use radix_types::{IndexExpr, NumericWidth};

fn bounded_list(types: &mut TypeTable, elem: TypeId, n: u64) -> TypeId {
    let capacity = types.intern_index(IndexExpr::Literal(n));
    types.intern(Type::BoundedArray {
        element: elem,
        capacity,
    })
}

#[test]
fn bounded_numeric_source_admits_padded_snapshot() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list = bounded_list(&mut types, f32, 8);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.intern(Type::Tensor(f32, shape));

    assert_eq!(validate_list_to_tensor_source(list, tensor, &types), Ok(()));
    assert_eq!(
        resolve_bounded_list_padded_shape(list, tensor, &types),
        Some((f32, 8))
    );
}

#[test]
fn bounded_non_numeric_source_rejects() {
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let list = bounded_list(&mut types, text, 8);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.intern(Type::Tensor(text, shape));

    assert_eq!(
        validate_list_to_tensor_source(list, tensor, &types),
        Err(ListToTensorError::NonNumericElement)
    );
}

#[test]
fn bounded_capacity_mismatch_rejects() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list = bounded_list(&mut types, f32, 8);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.intern(Type::Tensor(f32, shape));

    assert_eq!(
        validate_list_to_tensor_source(list, tensor, &types),
        Err(ListToTensorError::CapacityMismatch)
    );
}

#[test]
fn unbounded_source_stays_on_flat_path() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list = types.array(f32);
    let shape = types.intern_index(IndexExpr::Literal(8));
    let tensor = types.intern(Type::Tensor(f32, shape));

    assert_eq!(validate_list_to_tensor_source(list, tensor, &types), Ok(()));
    assert_eq!(
        resolve_bounded_list_padded_shape(list, tensor, &types),
        None
    );
}

#[test]
fn rectangular_literal_analysis_sizes_from_walked_leaves_not_declared_dims() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    // The declared col is a valid i64 dim, so it passes `dim_to_usize`; sizing
    // the buffer from it aborts before the per-row mismatch is ever reported.
    let target = tensor_type(&mut types, number, &[1, 9_223_372_036_854_775_800]);
    let expr = nested_int_literal(&mut types, number, &[&[1]]);

    assert!(matches!(
        analyze_rectangular_list_literal(&expr, target, &types),
        Err(RectangularListLiteralError::RowLengthMismatch)
    ));
}

fn tensor_type(types: &mut TypeTable, elem: TypeId, dims: &[u64]) -> TypeId {
    let mut dim_ids = Vec::with_capacity(dims.len());
    for dim in dims {
        dim_ids.push(types.intern_index(IndexExpr::Literal(*dim)));
    }
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    types.intern(Type::Tensor(elem, shape))
}

fn nested_int_literal(types: &mut TypeTable, elem: TypeId, rows: &[&[u64]]) -> HirExpression {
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

#[test]
fn bounded_source_rejects_rank_two_target_whose_leading_dim_matches_capacity() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let list = bounded_list(&mut types, f32, 8);
    // `tensor<f32, [8, 3]>`: the leading dim equals the capacity, but the
    // padded snapshot only fills a rank-1 `[N]` tensor.
    let tensor = tensor_type(&mut types, f32, &[8, 3]);

    assert_eq!(
        validate_list_to_tensor_source(list, tensor, &types),
        Err(ListToTensorError::CapacityMismatch)
    );
    assert_eq!(
        resolve_bounded_list_padded_shape(list, tensor, &types),
        None
    );
}

#[test]
fn rectangular_signed_float_leaf_admission() {
    let mut types = TypeTable::new();
    let f32 = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let target = tensor_type(&mut types, f32, &[1, 1]);
    let mut expr = nested_int_literal(&mut types, f32, &[&[1]]);
    let HirExpressionKind::Array(rows) = &mut expr.kind else {
        panic!()
    };
    let HirArrayElement::Expr(row) = &mut rows[0] else {
        panic!()
    };
    let HirExpressionKind::Array(cells) = &mut row.kind else {
        panic!()
    };
    let HirArrayElement::Expr(leaf) = &mut cells[0] else {
        panic!()
    };
    let mut inner = leaf.clone();
    inner.kind = HirExpressionKind::Literal(HirLiteral::Float(1.5));
    leaf.kind = HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, Box::new(inner));
    assert!(analyze_rectangular_list_literal(&expr, target, &types).is_ok());
    let HirExpressionKind::Array(rows) = &mut expr.kind else {
        panic!()
    };
    let HirArrayElement::Expr(row) = &mut rows[0] else {
        panic!()
    };
    let HirExpressionKind::Array(cells) = &mut row.kind else {
        panic!()
    };
    let HirArrayElement::Expr(leaf) = &mut cells[0] else {
        panic!()
    };
    let HirExpressionKind::Unary(op, _) = &mut leaf.kind else {
        panic!()
    };
    *op = radix_hir::HirUnOp::Not;
    assert!(matches!(
        analyze_rectangular_list_literal(&expr, target, &types),
        Err(RectangularListLiteralError::NonLiteralLeaf)
    ));
}
