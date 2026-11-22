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

#[test]
fn record_copy_with_changes_projects_unchanged_collection_fields_from_the_source() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let list_ty = types.array(int_ty);
    let scalar = Symbol(1);
    let xs = Symbol(2);
    let record_ty = types.record([(scalar, int_ty), (xs, list_ty)]);
    let span = Span::default();
    let source_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let source_local = builder.add_test_binding(source_def, MirType::semantic(record_ty), false);
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(source_def), ty: Some(record_ty), span };
    let override_value =
        HirExpression { id: HirId(2), kind: HirExpressionKind::Literal(HirLiteral::Int(9)), ty: Some(int_ty), span };
    let entries = vec![
        HirObjectField { key: HirObjectKey::Ident(scalar), value: Some(override_value) },
        HirObjectField { key: HirObjectKey::Spread(source.clone()), value: None },
    ];
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Verte {
            source: Box::new(source.clone()),
            target: record_ty,
            entries: Some(entries.clone()),
        },
        ty: Some(record_ty),
        span,
    };
    builder
        .lower_verte(&source, record_ty, Some(&entries), &expr)
        .expect("record copy lowers");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);

    let aggregate = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { aggregate, .. } if aggregate.kind == MirAggregateKind::Record => {
                Some(aggregate)
            }
            _ => None,
        })
        .expect("record construct");
    let MirAggregateFields::Named(items) = &aggregate.fields else {
        panic!("named record fields")
    };
    let inherited = items
        .iter()
        .find(|item| item.name == xs)
        .expect("unchanged list field");
    let MirOperand::Place(place) = &inherited.value else {
        panic!("unchanged list field must be a direct place, got {:?}", inherited.value);
    };
    assert_eq!(place.base, MirPlaceBase::Local(source_local));
    assert_eq!(place.projections, vec![MirProjection::Field(xs)]);

    let copied = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if call.intrinsic == MirIntrinsic::Duplicate
            )
        });
    assert!(!copied, "record copy must not duplicate an unchanged collection field");
}
