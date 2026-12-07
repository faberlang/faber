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
            ordered: None,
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
            ordered: None,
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
            filum: None,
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
        filum: None,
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
        filum: None,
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
        filum: None,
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
        filum: None,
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

#[test]
fn tensor_walk_records_walk_closed_diagnostic_when_prelude_closes_the_block() {
    use radix_hir::{HirId, HirLiteral};
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let ty = MirType::semantic(integer);
    let span = Span::default();
    let id = DefId(7);
    let name = Symbol(7);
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
        ordered: None,
        op: radix_hir::HirReductionOp::Sum,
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
    // An enclosing breakable gives the prelude's term yield a continuation edge, so the
    // `redde` prelude statement closes the block mid-walk.
    let perge = builder.fresh_block(span);
    let after = builder.fresh_block(span);
    builder.scopes.breakables.push(BreakableContext {
        perge_target: Some(perge),
        rumpe_target: after,
        rumpe_used: false,
        resource_depth: builder.scopes.resource_scopes.len(),
        hir_id: None,
    });
    let coordinates = [(DefId(8), Symbol(8)), (DefId(9), Symbol(9))];
    let bounds = [
        MirOperand::Constant(MirConstant::Int(1)),
        MirOperand::Constant(MirConstant::Int(1)),
    ];
    let redde = HirStatement {
        id: HirId(30),
        kind: HirStatementKind::Return(Some(HirExpression {
            id: HirId(31),
            kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            ty: Some(integer),
            span,
        })),
        span,
    };
    let body = HirBlock::simple(Vec::new(), None, span);
    let source = MirPlace::local(original);
    let binding = (id, name);
    // The 2x2 matrix leaf assigns the element without the host TensorGet call; the prelude
    // then closes the block and the walk must refuse with its named diagnostic.
    let result = builder.emit_tensor_reduction_walk(TensorReductionWalk {
        ordered: None,
        op: radix_hir::HirReductionOp::Sum,
        source_place: &source,
        bounds: &bounds,
        coordinates: &coordinates,
        binding: Some(&binding),
        conversion: Some((std::slice::from_ref(&redde), None)),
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
        matrix: true,
        dimensions: Some(&[1, 1]),
        rank: 2,
        after,
        span,
    });
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert!(
        builder.errors[0]
            .issue
            .contains(REDUCTION_BLOCK_CLOSED_UNSUPPORTED)
    );
    // The scoped frames still restore: the shadowed binder is gone and the fold target survives.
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

#[test]
fn reduction_identity_failure_rolls_back_source_emission_and_success_commits() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.array(integer);
    types.option(integer);
    let size = types.intern_index(IndexExpr::Param(Symbol(90)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size]));
    let tensor = types.tensor_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(integer), span };
    for valid in [false, true] {
        let identity = HirExpression {
            id: HirId(3),
            kind: if valid {
                HirExpressionKind::Literal(HirLiteral::Int(0))
            } else {
                HirExpressionKind::Path(DefId(99))
            },
            ty: Some(integer),
            span,
        };
        let mut builder = FunctionBuilder::new(&types);
        builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let reduction = ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: Some(&identity),
            conversion: None,
            expr: &expr,
        };
        if valid {
            // General tensor syntax has no explicit scalar initializer, but
            // lowerers also consume typed HIR carrying that field.
            let explicit = HirExpression { kind: HirExpressionKind::Literal(HirLiteral::Int(7)), ..identity };
            for op in [radix_hir::HirReductionOp::Sum, radix_hir::HirReductionOp::Product] {
                let mut ordered = builder.reduction_snapshot();
                let result = ordered.lower_reduction_expr(ReductionExpr {
                    op,
                    filum: Some(radix_hir::HirFilumDirective::Ordered),
                    identity: Some(&explicit),
                    ..reduction
                });
                assert!(result.is_none());
                assert_eq!(
                    ordered.errors[0].issue,
                    "unsupported_mir_lowering_ordered_thread_reduction_with_an_explicit_identity_not_yet"
                );
                assert!(ordered.blocks[0].statements.is_empty());
            }
        }
        if !valid {
            let mut unprotected = builder.reduction_snapshot();
            assert!(unprotected.lower_reduction_expr_staged(reduction).is_none());
            assert!(
                !unprotected.temps.is_empty() || !unprotected.blocks[0].statements.is_empty(),
                "{:?}",
                unprotected.errors
            );
        }
        let result = builder.lower_reduction_expr(reduction);
        assert_eq!(result.is_some(), valid, "{:?}", builder.errors);
        if valid {
            assert!(builder.blocks.len() > 1);
        } else {
            assert!(!builder.errors.is_empty());
            assert_eq!(builder.blocks.len(), 1);
            assert!(builder.blocks[0].statements.is_empty());
            assert!(builder.blocks[0].terminator.is_none());
            assert!(builder.temps.is_empty());
            assert_eq!(builder.storage.frontier.current(), Some(entry));
        }
    }
}

#[test]
fn reduction_transaction_publishes_queues_only_with_its_cfg() {
    let types = TypeTable::new();
    let span = Span::default();
    for outer_ok in [false, true] {
        for inner_ok in [false, true] {
            let mut builder = FunctionBuilder::new(&types);
            let entry = builder.fresh_block(span);
            builder.switch_to(entry);
            let result = builder.with_reduction_transaction(span, |outer| {
                outer.fresh_block(span);
                let inner = outer.with_reduction_transaction(span, |inner| {
                    inner.fresh_block(span);
                    inner
                        .context
                        .tensor_edges
                        .pending_sort_directions
                        .lock()
                        .unwrap()
                        .push(PendingSortDirection {
                            function: MirFunctionId(0),
                            destination: MirTempId(0),
                            policy_param: Symbol(1),
                            policy_map: Vec::new(),
                            span,
                        });
                    inner
                        .context
                        .tensor_edges
                        .pending_limes
                        .lock()
                        .unwrap()
                        .push(PendingTensorLimes {
                            function: MirFunctionId(0),
                            destination: MirTempId(0),
                            dispatch: PendingTensorLimesDispatch::Deferred {
                                policy_type: types.primitive(Primitive::Int),
                            },
                            span,
                        });
                    inner
                        .context
                        .tensor_edges
                        .pending_tensor_policies
                        .lock()
                        .unwrap()
                        .push(PendingTensorPolicy {
                            function: MirFunctionId(0),
                            destination: MirTensorPolicyDestination::Temp(MirTempId(0)),
                            policy_param: Symbol(1),
                            policy_map: Vec::new(),
                            op: MirTensorPolicyOp::RopeLayout,
                            span,
                        });
                    if inner_ok { Some(()) } else { None }
                });
                assert_eq!(inner.is_some(), inner_ok);
                if outer_ok { Some(()) } else { None }
            });
            let committed = outer_ok && inner_ok;
            assert_eq!(result.is_some(), committed);
            assert_eq!(builder.blocks.len(), 1 + 2 * usize::from(committed));
            assert_eq!(
                builder
                    .context
                    .tensor_edges
                    .pending_sort_directions
                    .lock()
                    .unwrap()
                    .len(),
                usize::from(committed)
            );
            assert_eq!(
                builder
                    .context
                    .tensor_edges
                    .pending_limes
                    .lock()
                    .unwrap()
                    .len(),
                usize::from(committed)
            );
            assert_eq!(
                builder
                    .context
                    .tensor_edges
                    .pending_tensor_policies
                    .lock()
                    .unwrap()
                    .len(),
                usize::from(committed)
            );
            assert_eq!(builder.storage.frontier.current(), Some(entry));
        }
    }
}

#[test]
fn reduction_walk_failure_discards_emitted_loop_and_restores_enclosing_scope() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.array(integer);
    types.option(integer);
    let size = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size]));
    let tensor = types.tensor_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(integer), span };
    let value =
        HirExpression { id: HirId(3), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(integer), span };
    let term = HirStatement { id: HirId(4), kind: HirStatementKind::Return(Some(value)), span };
    let prelude = [term.clone()];
    let body = HirBlock::simple(vec![term], None, span);
    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let after = builder.fresh_block(span);
    builder.scopes.push_breakable(Some(after), after, None);
    let result = builder.lower_reduction_expr(ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: Some(&(DefId(1), Symbol(1))),
        filter: None,
        body: Some(&body),
        identity: None,
        conversion: Some((&prelude, None)),
        expr: &expr,
    });
    assert!(result.is_none());
    assert!(
        builder
            .errors
            .iter()
            .any(|error| error.issue.contains(REDUCTION_BLOCK_CLOSED_UNSUPPORTED)),
        "{:?}",
        builder.errors
    );
    assert_eq!(builder.blocks.len(), 2);
    assert!(builder.blocks[0].statements.is_empty());
    assert!(builder.blocks[0].terminator.is_none());
    assert!(builder.temps.is_empty());
    assert_eq!(builder.storage.frontier.current(), Some(entry));
    assert_eq!(builder.scopes.breakables.len(), 1);
    assert_eq!(builder.scopes.breakables[0].perge_target, Some(after));
    assert_eq!(builder.bindings.len(), 1);
}

#[test]
fn reduction_distinguishes_internal_edges_from_outward_transfers() {
    let types = TypeTable::new();
    let span = Span::default();
    for mode in 0..4 {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(span);
        let external = builder.fresh_block(span);
        builder.switch_to(entry);
        builder
            .scopes
            .push_breakable(Some(external), external, None);
        let result = builder.with_reduction_transaction(span, |staged| {
            let internal = staged.fresh_block(span);
            let terminator = match mode {
                0 => MirTerminatorKind::Goto(internal),
                1 => MirTerminatorKind::Branch {
                    condition: MirOperand::Constant(MirConstant::Bool(true)),
                    then_block: internal,
                    else_block: external,
                },
                2 => MirTerminatorKind::Goto(external),
                3 => MirTerminatorKind::Return(None),
                _ => unreachable!(),
            };
            staged.terminate_current(terminator, span);
            None::<()>
        });
        assert!(result.is_none());
        if mode < 2 {
            assert_eq!(builder.blocks.len(), 2);
            assert!(builder.blocks[entry.0 as usize].terminator.is_none());
            assert_eq!(builder.storage.frontier.current(), Some(entry));
        } else {
            assert_eq!(builder.blocks.len(), 3);
            assert!(builder.blocks[entry.0 as usize].terminator.is_some());
            assert!(builder.storage.frontier.current().is_none());
        }
    }
}

#[test]
fn reduction_identity_preserves_throw_and_panic_divergence() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    types.array(integer);
    types.option(integer);
    let size = types.intern_index(IndexExpr::Param(Symbol(90)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size]));
    let tensor = types.tensor_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(integer), span };
    for is_throw in [false, true] {
        let payload = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
            ty: Some(integer),
            span,
        };
        let identity = HirExpression {
            id: HirId(4),
            kind: if is_throw {
                HirExpressionKind::Throw(Box::new(payload))
            } else {
                HirExpressionKind::Panic(Box::new(payload))
            },
            ty: Some(integer),
            span,
        };
        let mut builder = FunctionBuilder::new(&types);
        builder.signature.error_ty = Some(MirType::semantic(integer));
        builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let result = builder.lower_reduction_expr(ReductionExpr {
            op: radix_hir::HirReductionOp::Sum,
            source: &source,
            lockstep: &[],
            coordinates: &[],
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: None,
            identity: Some(&identity),
            conversion: None,
            expr: &expr,
        });
        assert!(result.is_none());
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        assert!(builder.storage.frontier.current().is_none());
        let terminator = &builder.blocks[entry.0 as usize]
            .terminator
            .as_ref()
            .unwrap()
            .kind;
        if is_throw {
            assert!(matches!(terminator, MirTerminatorKind::ReturnError(_)));
        } else {
            assert!(matches!(terminator, MirTerminatorKind::Unreachable));
        }
    }
}

#[test]
fn reduction_rejects_silent_failure_after_one_conditional_arm_diverges() {
    use radix_hir::HirId;
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    types.array(integer);
    types.option(integer);
    let size = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![size]));
    let tensor = types.tensor_with_shape(integer, shape);
    let span = Span::default();
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Path(DefId(1)), ty: Some(tensor), span };
    let expr = HirExpression { id: HirId(2), kind: HirExpressionKind::Empty, ty: Some(integer), span };
    let literal =
        HirExpression { id: HirId(3), kind: HirExpressionKind::Literal(HirLiteral::Int(1)), ty: Some(integer), span };
    let throw = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Throw(Box::new(literal.clone())),
        ty: Some(integer),
        span,
    };
    let condition = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
        ty: Some(boolean),
        span,
    };
    let identity = HirExpression {
        id: HirId(6),
        kind: HirExpressionKind::If {
            cond: Box::new(condition),
            then_block: HirBlock::simple(vec![], Some(Box::new(throw)), span),
            then_catch: None,
            else_block: Some(HirBlock::simple(vec![], Some(Box::new(literal)), span)),
        },
        ty: Some(integer),
        span,
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.signature.error_ty = Some(MirType::semantic(integer));
    builder.add_param(DefId(1), Symbol(1), tensor, HirParamMode::Owned, span);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let reduction = ReductionExpr {
        op: radix_hir::HirReductionOp::Sum,
        source: &source,
        lockstep: &[],
        coordinates: &[],
        group: None,
        filum: None,
        binding: None,
        filter: None,
        body: None,
        identity: Some(&identity),
        conversion: None,
        expr: &expr,
    };
    let mut partial = builder.reduction_snapshot();
    assert!(partial.lower_reduction_expr_staged(reduction).is_none());
    assert!(partial.errors.is_empty());
    assert!(partial.blocks.len() > 1);
    assert!(partial.storage.frontier.current().is_none());
    assert!(builder.lower_reduction_expr(reduction).is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "invalid_mir_reduction_lowering_failed_without_a_diagnostic"
    );
    assert_eq!(builder.blocks.len(), 1);
    assert!(builder.blocks[0].terminator.is_none());
    assert_eq!(builder.storage.frontier.current(), Some(entry));
}

#[test]
fn reduction_transaction_publishes_frozen_authored_exit_and_refuses_post_exit_drift() {
    let types = TypeTable::new();
    let span = Span::default();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    // An authored outward exit with nothing after it publishes its terminating CFG.
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    let external = builder.fresh_block(span);
    builder.switch_to(entry);
    builder
        .scopes
        .push_breakable(Some(external), external, None);
    let result = builder.with_reduction_transaction(span, |staged| {
        staged.terminate_current(MirTerminatorKind::Return(None), span);
        None::<()>
    });
    assert!(result.is_none());
    assert_eq!(builder.blocks.len(), 2);
    assert!(builder.blocks[entry.0 as usize].terminator.is_some());
    assert!(builder.storage.frontier.current().is_none());
    // The same exit followed by post-exit allocation is a silent failure, not divergence:
    // the staged frame is discarded and the silence is diagnosed.
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    let external = builder.fresh_block(span);
    builder.switch_to(entry);
    builder
        .scopes
        .push_breakable(Some(external), external, None);
    let result = builder.with_reduction_transaction(span, |staged| {
        staged.terminate_current(MirTerminatorKind::Return(None), span);
        staged.push_temp(ty, span);
        staged.fresh_block(span);
        None::<()>
    });
    assert!(result.is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "invalid_mir_reduction_lowering_failed_without_a_diagnostic"
    );
    assert_eq!(builder.blocks.len(), 2);
    assert!(builder.blocks[entry.0 as usize].terminator.is_none());
    assert!(builder.temps.is_empty());
    assert_eq!(builder.storage.frontier.current(), Some(entry));
}

#[test]
fn reduction_transaction_refuses_each_post_exit_queue_append() {
    let types = TypeTable::new();
    let span = Span::default();
    for queue in 0..3 {
        let mut builder = FunctionBuilder::new(&types);
        let entry = builder.fresh_block(span);
        builder.switch_to(entry);
        let result = builder.with_reduction_transaction(span, |staged| {
            staged.terminate_current(MirTerminatorKind::Return(None), span);
            match queue {
                0 => staged
                    .context
                    .tensor_edges
                    .pending_limes
                    .lock()
                    .unwrap()
                    .push(PendingTensorLimes {
                        function: MirFunctionId(0),
                        destination: MirTempId(0),
                        dispatch: PendingTensorLimesDispatch::Deferred { policy_type: types.primitive(Primitive::Int) },
                        span,
                    }),
                1 => staged
                    .context
                    .tensor_edges
                    .pending_sort_directions
                    .lock()
                    .unwrap()
                    .push(PendingSortDirection {
                        function: MirFunctionId(0),
                        destination: MirTempId(0),
                        policy_param: Symbol(1),
                        policy_map: Vec::new(),
                        span,
                    }),
                2 => staged
                    .context
                    .tensor_edges
                    .pending_tensor_policies
                    .lock()
                    .unwrap()
                    .push(PendingTensorPolicy {
                        function: MirFunctionId(0),
                        destination: MirTensorPolicyDestination::Temp(MirTempId(0)),
                        policy_param: Symbol(1),
                        policy_map: Vec::new(),
                        op: MirTensorPolicyOp::RopeLayout,
                        span,
                    }),
                _ => unreachable!(),
            }
            None::<()>
        });
        assert!(result.is_none());
        assert_eq!(builder.errors.len(), 1);
        assert_eq!(
            builder.errors[0].issue,
            "invalid_mir_reduction_lowering_failed_without_a_diagnostic"
        );
        assert!(builder.blocks[entry.0 as usize].terminator.is_none());
        assert_eq!(builder.storage.frontier.current(), Some(entry));
        assert!(
            builder
                .context
                .tensor_edges
                .pending_limes
                .lock()
                .unwrap()
                .is_empty()
        );
        assert!(
            builder
                .context
                .tensor_edges
                .pending_sort_directions
                .lock()
                .unwrap()
                .is_empty()
        );
        assert!(
            builder
                .context
                .tensor_edges
                .pending_tensor_policies
                .lock()
                .unwrap()
                .is_empty()
        );
    }
}

#[test]
fn poisoned_deferred_queue_rejects_publication_without_partial_commit() {
    let types = TypeTable::new();
    let span = Span::default();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);
    let poisoned = builder.context.tensor_edges.pending_tensor_policies.clone();
    let _ = std::panic::catch_unwind(|| {
        let _guard = poisoned.lock().unwrap();
        panic!("poison queue");
    });
    let result = builder.with_reduction_transaction(span, |staged| {
        staged.fresh_block(span);
        staged
            .context
            .tensor_edges
            .pending_sort_directions
            .lock()
            .unwrap()
            .push(PendingSortDirection {
                function: MirFunctionId(0),
                destination: MirTempId(0),
                policy_param: Symbol(1),
                policy_map: Vec::new(),
                span,
            });
        Some(())
    });
    assert!(result.is_none());
    assert_eq!(builder.blocks.len(), 1);
    assert_eq!(builder.storage.frontier.current(), Some(entry));
    assert!(
        builder
            .context
            .tensor_edges
            .pending_sort_directions
            .lock()
            .unwrap()
            .is_empty()
    );
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        "invalid_mir_reduction_deferred_policy_queue_was_poisoned"
    );
}
