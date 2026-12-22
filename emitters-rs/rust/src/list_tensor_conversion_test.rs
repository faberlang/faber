use super::*;
use radix_hir::{HirArrayElement, HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_lexer::Span;
use radix_types::IndexExpr;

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

fn flat_int_literal(types: &mut TypeTable, elem: TypeId, values: &[u64]) -> HirExpression {
    let outer_ty = types.array(elem);
    HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Array(
            values
                .iter()
                .enumerate()
                .map(|(index, value)| {
                    HirArrayElement::Expr(HirExpression {
                        id: HirId(u32::try_from(index + 1).expect("fixture index fits u32")),
                        kind: HirExpressionKind::Literal(HirLiteral::Int(*value)),
                        ty: Some(elem),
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

fn rank_two_tensor_type(types: &mut TypeTable, elem: TypeId, rows: u64, cols: u64) -> TypeId {
    tensor_type(types, elem, &[rows, cols])
}

#[test]
fn flat_literal_analysis_reads_rank_two_literal_target() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let target = rank_two_tensor_type(&mut types, number, 2, 2);
    let expr = flat_int_literal(&mut types, number, &[1, 2, 3, 4]);

    let Some(flat) = analyze_flat_list_literal(&expr, target, &types) else {
        panic!("flat four-leaf literal at a [2, 2] target must analyze");
    };
    assert_eq!(flat.dims, vec![2, 2]);
    assert_eq!(flat.leaves.len(), 4);
    assert_eq!(flat.leaf_elem, number);
}

#[test]
fn flat_literal_analysis_keeps_leaf_count_to_runtime_contract() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let target = rank_two_tensor_type(&mut types, number, 2, 2);
    // The count is not an admission precondition: the constructor's runtime
    // count contract traps a short flat literal like a named list would.
    let expr = flat_int_literal(&mut types, number, &[1, 2, 3]);

    let Some(flat) = analyze_flat_list_literal(&expr, target, &types) else {
        panic!("short flat literal must still analyze; the constructor traps");
    };
    assert_eq!(flat.leaves.len(), 3);
}

#[test]
fn flat_literal_analysis_rejects_nested_rows_and_odd_targets() {
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let rank_two = rank_two_tensor_type(&mut types, number, 2, 2);

    // Nested rows belong to the rectangular structural route.
    let nested = nested_int_literal(&mut types, number, &[&[1, 2], &[3, 4]]);
    assert!(analyze_flat_list_literal(&nested, rank_two, &types).is_none());

    // A non-literal target shape keeps the caller's fallthrough.
    let hole = types.intern_index(IndexExpr::Infer(radix_types::IndexVar(0)));
    let inferred = types.intern(Type::Tensor(number, hole));
    let flat = flat_int_literal(&mut types, number, &[1, 2]);
    assert!(analyze_flat_list_literal(&flat, inferred, &types).is_none());

    // An empty literal would leave an untyped `vec![]` temp; it falls through.
    let empty = flat_int_literal(&mut types, number, &[]);
    assert!(analyze_flat_list_literal(&empty, rank_two, &types).is_none());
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
