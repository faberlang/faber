//! Matrix ascription keeps a register aggregate, including synthesized typed zeros.
use super::*;
use radix_hir::HirId;

#[test]
fn matrix_verte_constructs_flat_register_cells_instead_of_retyping_nested_arrays() {
    let mut types = TypeTable::new();
    let float = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![two, two]));
    let matrix = types.intern(Type::Matrix(float, shape));
    let row_ty = types.array(float);
    let rows_ty = types.array(row_ty);
    let span = Span::default();
    let cell = |id| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Float(0.0)),
        ty: Some(float),
        span,
    };
    let row = |id| {
        HirArrayElement::Expr(HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Array(vec![
                HirArrayElement::Expr(cell(id + 1)),
                HirArrayElement::Expr(cell(id + 2)),
            ]),
            ty: Some(row_ty),
            span,
        })
    };
    let source =
        HirExpression { id: HirId(1), kind: HirExpressionKind::Array(vec![row(2), row(5)]), ty: Some(rows_ty), span };
    let expr = HirExpression {
        id: HirId(8),
        kind: HirExpressionKind::Verte { source: Box::new(source.clone()), target: matrix, entries: None },
        ty: Some(matrix),
        span,
    };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    builder
        .lower_verte(&source, matrix, None, &expr)
        .expect("typed matrix zero lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let statements = &builder.blocks[usize::try_from(entry.0).expect("block")].statements;
    let MirStatementKind::Construct { aggregate, .. } = &statements.last().expect("construct").kind else {
        panic!("matrix constructor")
    };
    assert_eq!(aggregate.kind, MirAggregateKind::Matrix);
    let MirAggregateFields::Ordered(cells) = &aggregate.fields else {
        panic!("ordered cells")
    };
    assert_eq!(cells.len(), 4);
}
