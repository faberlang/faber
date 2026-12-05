//! Reduction planning, scoped walk restoration, and result finalization.

use super::*;
use crate::lower::*;

#[test]
fn tensor_walk_restores_shadowed_binding_and_enclosing_fold_on_success_and_failure() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let ty = MirType::semantic(integer);
    let span = Span::default();
    let id = DefId(7);
    let name = Symbol(7);
    for valid in [false, true] {
        let mut builder = FunctionBuilder::new(&types);
        builder.add_param(id, name, integer, HirParamMode::Owned, span);
        let original = builder.bindings[&id].local;
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let bucket = ReductionBucket {
            accumulator: builder.push_temp(ty, span),
            score: builder.push_temp(ty, span),
            seen: builder.push_temp(ty, span),
            coordinates: Vec::new(),
        };
        builder.scopes.return_target = ReturnTarget::ReductionFold(Box::new(ReductionFoldContext {
            op: radix_hir::HirReductionOp::First,
            term_ty: ty,
            accumulator_ty: ty,
            buckets: vec![bucket],
            coordinates: Vec::new(),
            coordinate_ty: ty,
            group: None,
            group_dims: Vec::new(),
            error_tensor: None,
            dynamic_output: None,
            element: Some(original),
        }));
        let after = builder.fresh_block(span);
        let source = MirPlace::local(original);
        let binding = (id, name);
        let coordinates = [(DefId(8), Symbol(8)), (DefId(9), Symbol(9))];
        let bounds = [
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(1)),
        ];
        let body = HirBlock::simple(Vec::new(), None, span);
        // Zero rank rejects after installing the nested binding and fold; a matrix walk completes.
        let result = builder.emit_tensor_reduction_walk(TensorReductionWalk {
            op: radix_hir::HirReductionOp::Sum,
            source_place: &source,
            bounds: if valid { &bounds } else { &[] },
            coordinates: if valid { &coordinates } else { &[] },
            binding: Some(&binding),
            conversion: None,
            filter: None,
            body: Some(&body),
            group: None,
            buckets: &[],
            group_dims: &[],
            error_tensor: None,
            dynamic_output: None,
            grouped_arg_axis: None,
            term_ty: ty,
            accumulator_ty: ty,
            integer: ty,
            element: integer,
            matrix: valid,
            dimensions: if valid { Some(&[1, 1]) } else { None },
            rank: if valid { 2 } else { 0 },
            after,
            span,
        });
        assert_eq!(result.is_some(), valid);
        assert_eq!(builder.errors.len(), usize::from(!valid));
        assert_eq!(builder.bindings[&id].local, original);
        assert!(!builder.bindings.contains_key(&DefId(8)));
        assert!(!builder.bindings.contains_key(&DefId(9)));
        assert_eq!(
            builder
                .scopes
                .return_target
                .reduction_fold()
                .unwrap()
                .element,
            Some(original)
        );
    }
}

#[test]
fn tensor_first_finalizes_optional_for_empty_and_matrix_sources() {
    for case in [
        include_str!("../../../../../corpus/behavior/first-reduction/first-zero-extent-tensor-yields-none/main.fab"),
        include_str!(
            "../../../../../corpus/behavior/first-reduction/first-over-a-matrix-selects-in-row-major-order/main.fab"
        ),
    ] {
        let source = case
            .split_once("+++ faber\n")
            .unwrap()
            .1
            .split_once("+++ text stdout")
            .unwrap()
            .0;
        crate::lower::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
            source,
            "la",
            false,
            false,
            |validated, _| {
                let blocks = || {
                    validated
                        .program()
                        .functions
                        .iter()
                        .flat_map(|function| &function.blocks)
                };
                assert!(blocks().any(|block| matches!(block.terminator.kind, MirTerminatorKind::Branch { .. })));
                assert!(
                    blocks()
                        .flat_map(|block| &block.statements)
                        .any(|statement| matches!(
                            &statement.kind,
                            MirStatementKind::Assign {
                                value: radix_mir::MirValue { kind: MirValueKind::Option(MirOptionOp::Some(_)), .. },
                                ..
                            }
                        )),
                    "first must wrap a nonempty result"
                );
                assert!(
                    blocks()
                        .flat_map(|block| &block.statements)
                        .any(|statement| matches!(
                            &statement.kind,
                            MirStatementKind::Assign {
                                value: radix_mir::MirValue {
                                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                                    ..
                                },
                                ..
                            }
                        )),
                    "first must produce nil for an empty result"
                );
            },
        );
    }
}

#[test]
fn dynamic_group_rejects_invalid_keys_before_source_emission() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let size = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size]));
    let tensor = types.tensor_with_shape(integer, shape);
    let dynamic = types.intern_index(IndexExpr::Param(Symbol(9)));
    let dynamic_shape = types.intern_index(IndexExpr::Tuple(vec![dynamic]));
    let result = types.tensor_with_shape(integer, dynamic_shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(result), span };
    for (kind, expected) in [
        (
            HirExpressionKind::Literal(HirLiteral::Int(0)),
            "dynamic_reduction_key_must_be_a_coordinate",
        ),
        (
            HirExpressionKind::Path(DefId(99)),
            "dynamic_reduction_key_is_not_a_source_coordinate",
        ),
        (
            HirExpressionKind::Path(DefId(22)),
            "dynamic_reduction_key_is_not_a_source_coordinate",
        ),
    ] {
        let group = HirExpression { id: HirId(3), kind, ty: Some(integer), span };
        let mut builder = FunctionBuilder::new(&types);
        builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let result = builder.lower_reduction_expr(ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &[],
            coordinates: &[(DefId(21), Symbol(21)), (DefId(22), Symbol(22))],
            group: Some(&group),
            filum: false,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            conversion: None,
            expr: &expr,
        });
        assert!(result.is_none());
        assert_eq!(builder.errors.len(), 1);
        assert!(builder.errors[0].issue.contains(expected), "{:?}", builder.errors);
        assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    }
}

#[test]
fn grouped_extrema_finalize_filled_buckets_through_tensor_construction() {
    let case = include_str!(
        "../../../../../corpus/behavior/reduction/grouped-reduction-identity-fills-the-empty-bucket/main.fab"
    );
    let source = case
        .split_once("+++ faber\n")
        .unwrap()
        .1
        .split_once("\nmain {")
        .unwrap()
        .0;
    crate::lower::range_lockstep_pipeline_test::with_lowered_case_mode_and_interner(
        source,
        "en",
        false,
        false,
        |validated, _| {
            let calls = validated
                .program()
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .flat_map(|block| &block.statements)
                .filter(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::RuntimeCall { call, .. }
                            if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)
                    )
                })
                .count();
            assert!(calls >= 3, "each grouped extremum must construct a tensor: {calls}");
            let fills = validated
                .program()
                .functions
                .iter()
                .flat_map(|function| &function.blocks)
                .flat_map(|block| &block.statements)
                .filter(|statement| {
                    matches!(
                        &statement.kind,
                        MirStatementKind::Assign { value: radix_mir::MirValue {
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(value))), ..
                        }, .. } if *value == 0.5
                    )
                })
                .count();
            assert!(fills >= 3, "each grouped extremum must retain its empty-bucket fill: {fills}");
        },
    );
}

#[test]
fn dynamic_group_accepts_a_coordinate_within_source_rank() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.array(integer);
    types.option(integer);
    let size = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size]));
    let tensor = types.tensor_with_shape(integer, shape);
    let dynamic = types.intern_index(IndexExpr::Param(Symbol(9)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dynamic]));
    let result_ty = types.tensor_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let key = HirExpression { id: HirId(2), kind: HirExpressionKind::Path(DefId(21)), ty: Some(integer), span };
    let expr = HirExpression { id: HirId(3), kind: HirExpressionKind::Empty, ty: Some(result_ty), span };
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let result = builder.lower_reduction_expr(ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[(DefId(21), Symbol(21))],
        group: Some(&key),
        filum: false,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &expr,
    });
    assert!(result.is_some(), "valid coordinate must lower: {:?}", builder.errors);
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
}

#[test]
fn zero_rank_tensor_walk_rejects_before_emitting_source() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let shape = types.intern_index(IndexExpr::Tuple(Vec::new()));
    let tensor = types.tensor_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(integer), span };
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let result = builder.lower_reduction_expr(ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: false,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &expr,
    });
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert!(
        builder.errors[0]
            .issue
            .contains(REDUCTION_RANK_ZERO_UNSUPPORTED)
    );
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    assert!(builder.temps.is_empty());
}

#[test]
fn matrix_walk_refuses_unavailable_dimensions_before_source_emission() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let extent = types.intern_index(IndexExpr::Param(Symbol(9)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![extent, extent]));
    let matrix = types.matrix_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(matrix), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(integer), span };
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(1), Symbol(1), matrix, HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let result = builder.lower_reduction_expr(ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: false,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &expr,
    });
    assert!(result.is_none());
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    assert!(builder.temps.is_empty());
}

#[test]
fn tensor_walk_missing_index_type_is_rejected_before_source_emission() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.option(integer);
    let size = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size]));
    let tensor = types.tensor_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(integer), span };
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let result = builder.lower_reduction_expr(ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: false,
        binding: None,
        filter: None,
        body: None,
        identity: None,
        conversion: None,
        expr: &expr,
    });
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert!(builder.blocks[entry.0 as usize].statements.is_empty());
    assert!(builder.temps.is_empty());
}
