use super::*;

#[test]
fn joined_range_lowering_refuses_mismatched_lengths_before_emitting_sources() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let range = |end| HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(int_literal(end, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    for (primary, first, second) in [(3, 2, 3), (3, 3, 2), (0, 1, 0), (1, 1, 0)] {
        let source = range(primary);
        let extras = [
            HirReductionLockstep { source: range(first), binding: (DefId(9), Symbol(11)), raw_binding: None },
            HirReductionLockstep { source: range(second), binding: (DefId(10), Symbol(12)), raw_binding: None },
        ];
        let expr =
            HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        assert!(
            builder
                .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                    op: radix_hir::HirReductionOp::Sum,
                    source: &source,
                    lockstep: &extras,
                    coordinates: &[],
                    group: None,
                    filum: None,
                    binding: None,
                    filter: None,
                    body: None,
                    identity: None,
                    conversion: None,
                    expr: &expr
                })
                .is_none()
        );
        assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    }
}

#[test]
fn joined_range_lowering_refuses_mismatched_tensor_before_reading_it() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let interval = types.intervallum(integer);
    let dim = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor = types.tensor_with_shape(integer, shape);
    let source = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_literal(0, integer, HirId(1))),
            end: Box::new(int_literal(3, integer, HirId(2))),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let extras = [HirReductionLockstep {
        source: HirExpression {
            id: HirId(5),
            kind: HirExpressionKind::Path(DefId(20)),
            ty: Some(tensor),
            span: Span::default(),
        },
        binding: (DefId(9), Symbol(11)),
        raw_binding: None,
    }];
    let expr = HirExpression { id: HirId(4), kind: HirExpressionKind::Empty, ty: Some(integer), span: Span::default() };
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    assert!(
        builder
            .lower_reduction_expr(crate::lower::control::reduction::ReductionExpr {
                op: radix_hir::HirReductionOp::Sum,
                source: &source,
                lockstep: &extras,
                coordinates: &[],
                group: None,
                filum: None,
                binding: None,
                filter: None,
                body: None,
                identity: None,
                conversion: None,
                expr: &expr
            })
            .is_none()
    );
    assert_eq!(builder.errors[0].issue, "reducta_lockstep_unsupported");
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
}
