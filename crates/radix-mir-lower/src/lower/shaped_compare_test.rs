//! HIR -> MIR lowering proofs for internal `HirExpressionKind::ShapedCompare`.
//!
//! Verifies that an internally constructed `HirExpressionKind::ShapedCompare`:
//! - lowers to a single `MirIntrinsic::ShapedCompare` returning scalar `bool`,
//! - preserves predicate, family, broadcast direction, element type, and shape,
//! - evaluates `left` before `right` strictly once in source order (even for `ScalarShape`),
//! - allocates zero boolean mask temporaries or locals, and
//! - passes `radix_mir::validate_program`.

use super::*;
use radix_mir::{MirShapedCompare, MirValidationContext, validate_program};
use radix_types::shaped_compare::{
    ShapedCompare, ShapedCompareBroadcast, ShapedCompareOp, ShapedCompareOperands, ShapedCompareType, ShapedFamily,
};

fn finalize_builder(mut builder: FunctionBuilder<'_>, return_ty: MirType, span: Span) -> MirFunction {
    let blocks = builder.finish_blocks();
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: builder.storage.params,
        locals: builder.storage.locals,
        temps: builder.temps,
        blocks,
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

fn build_and_lower(
    types: &TypeTable,
    op: ShapedCompareOp,
    family: ShapedFamily,
    broadcast: ShapedCompareBroadcast,
    elem_ty: TypeId,
    shape: IndexId,
    left_ty: TypeId,
    right_ty: TypeId,
) -> MirProgram {
    let bool_ty = types.primitive(Primitive::Bool);
    let left_def = DefId(10);
    let right_def = DefId(11);
    let span = Span::default();

    let mut builder = FunctionBuilder::new(types);
    for (id, def, sym, ty) in [
        (MirLocalId(0), left_def, Symbol(1), MirType::semantic(left_ty)),
        (MirLocalId(1), right_def, Symbol(2), MirType::semantic(right_ty)),
    ] {
        builder
            .storage
            .params
            .push(MirParam { local: id, name: Some(sym), ty, mode: MirParamMode::Owned, span });
        builder
            .storage
            .locals
            .push(MirLocalDecl { id, name: Some(sym), ty, mutable: false, span });
        builder.bindings.insert(def, LocalBinding { local: id, ty });
    }
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let left_expr =
        Box::new(HirExpression { id: HirId(1), kind: HirExpressionKind::Path(left_def), ty: Some(left_ty), span });
    let right_expr =
        Box::new(HirExpression { id: HirId(2), kind: HirExpressionKind::Path(right_def), ty: Some(right_ty), span });
    let operands = match broadcast {
        ShapedCompareBroadcast::Shapes => ShapedCompareOperands::Shapes { left: left_expr, right: right_expr },
        ShapedCompareBroadcast::ShapeScalar => {
            ShapedCompareOperands::ShapeScalar { left: left_expr, right: right_expr }
        }
        ShapedCompareBroadcast::ScalarShape => {
            ShapedCompareOperands::ScalarShape { left: left_expr, right: right_expr }
        }
    };
    let expr = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::ShapedCompare(ShapedCompare {
            op,
            ty: ShapedCompareType { family, element: elem_ty, shape },
            operands,
        }),
        ty: Some(bool_ty),
        span,
    };
    let result = builder
        .lower_expr_value(&expr)
        .expect("shaped compare lowers");
    assert!(builder.errors.is_empty(), "errors: {:?}", builder.errors);
    builder.terminate_current(MirTerminatorKind::Return(Some(result)), span);
    let function = finalize_builder(builder, MirType::semantic(bool_ty), span);
    MirProgram { functions: vec![function], ..MirProgram::default() }
}

#[test]
fn hir_shaped_compare_lowers_to_single_fused_mir_intrinsic_without_mask() {
    let mut types = TypeTable::new();
    let f32_id = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let n4 = types.intern_index(IndexExpr::Literal(4));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let mat_shape = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let tensor_ty = types.tensor_with_shape(f32_id, n4);
    let vector_ty = types.vector_with_width(f32_id, n4);
    let matrix_ty = types.matrix_with_shape(f32_id, mat_shape);

    for (family, shaped_ty, shape) in [
        (ShapedFamily::Tensor, tensor_ty, n4),
        (ShapedFamily::Vector, vector_ty, n4),
        (ShapedFamily::Matrix, matrix_ty, mat_shape),
    ] {
        for op in [
            ShapedCompareOp::Below,
            ShapedCompareOp::BelowEq,
            ShapedCompareOp::Above,
            ShapedCompareOp::AboveEq,
        ] {
            for (broadcast, left_ty, right_ty) in [
                (ShapedCompareBroadcast::Shapes, shaped_ty, shaped_ty),
                (ShapedCompareBroadcast::ShapeScalar, shaped_ty, f32_id),
                (ShapedCompareBroadcast::ScalarShape, f32_id, shaped_ty),
            ] {
                let program = build_and_lower(&types, op, family, broadcast, f32_id, shape, left_ty, right_ty);
                let ctx = MirValidationContext::new(&types);
                validate_program(&program, &ctx).unwrap_or_else(|e| panic!("{family:?} {op:?} {broadcast:?}: {e:?}"));

                let func = &program.functions[0];
                // Prove zero boolean mask temps or locals were allocated.
                for temp in &func.temps {
                    let kind = types.get(temp.ty.semantic_id());
                    assert!(
                        !matches!(
                            kind,
                            Type::Tensor(e, _) | Type::Vector(e, _) | Type::Matrix(e, _)
                                if matches!(types.get(*e), Type::Primitive(Primitive::Bool))
                        ),
                        "found forbidden boolean mask temp: {kind:?}"
                    );
                }

                // Prove exactly one MirIntrinsic::ShapedCompare call with preserved metadata and arg order.
                let calls: Vec<_> = func.blocks[0]
                    .statements
                    .iter()
                    .filter_map(|stmt| match &stmt.kind {
                        MirStatementKind::RuntimeCall { call, .. } => Some(call),
                        _ => None,
                    })
                    .collect();
                assert_eq!(calls.len(), 1);
                assert_eq!(
                    calls[0].intrinsic,
                    MirIntrinsic::ShapedCompare(MirShapedCompare {
                        op,
                        family,
                        broadcast,
                        element: MirType::semantic(f32_id),
                        shape,
                    })
                );
                assert_eq!(
                    calls[0].args,
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(0))),
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                    ]
                );
            }
        }
    }
}

#[test]
fn hir_shaped_compare_evaluates_left_before_right_even_for_scalar_shape() {
    let mut types = TypeTable::new();
    let i64_id = types.primitive(Primitive::Int);
    let bool_ty = types.primitive(Primitive::Bool);
    let n2 = types.intern_index(IndexExpr::Literal(2));
    let tensor_ty = types.tensor_with_shape(i64_id, n2);
    let span = Span::default();

    let trace_def = DefId(100);
    let right_def = DefId(101);
    let mut builder = FunctionBuilder::new(&types);
    let trace_local = MirLocalId(0);
    builder.storage.locals.push(MirLocalDecl {
        id: trace_local,
        name: Some(Symbol(1)),
        ty: MirType::semantic(i64_id),
        mutable: true,
        span,
    });
    builder
        .bindings
        .insert(trace_def, LocalBinding { local: trace_local, ty: MirType::semantic(i64_id) });
    let right_local = MirLocalId(1);
    builder.storage.params.push(MirParam {
        local: right_local,
        name: Some(Symbol(2)),
        ty: MirType::semantic(tensor_ty),
        mode: MirParamMode::Owned,
        span,
    });
    builder.storage.locals.push(MirLocalDecl {
        id: right_local,
        name: Some(Symbol(2)),
        ty: MirType::semantic(tensor_ty),
        mutable: false,
        span,
    });
    builder
        .bindings
        .insert(right_def, LocalBinding { local: right_local, ty: MirType::semantic(tensor_ty) });
    let entry = builder.fresh_block(span);
    builder.switch_to(entry);

    let left_block = Box::new(HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Block(HirBlock::simple(
            vec![HirStatement {
                id: HirId(11),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(12),
                    kind: HirExpressionKind::Assign(
                        Box::new(HirExpression {
                            id: HirId(13),
                            kind: HirExpressionKind::Path(trace_def),
                            ty: Some(i64_id),
                            span,
                        }),
                        Box::new(HirExpression {
                            id: HirId(14),
                            kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                            ty: Some(i64_id),
                            span,
                        }),
                    ),
                    ty: Some(i64_id),
                    span,
                }),
                span,
            }],
            Some(Box::new(HirExpression {
                id: HirId(15),
                kind: HirExpressionKind::Literal(HirLiteral::Int(10)),
                ty: Some(i64_id),
                span,
            })),
            span,
        )),
        ty: Some(i64_id),
        span,
    });

    let right_block = Box::new(HirExpression {
        id: HirId(20),
        kind: HirExpressionKind::Block(HirBlock::simple(
            vec![HirStatement {
                id: HirId(21),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(22),
                    kind: HirExpressionKind::Assign(
                        Box::new(HirExpression {
                            id: HirId(23),
                            kind: HirExpressionKind::Path(trace_def),
                            ty: Some(i64_id),
                            span,
                        }),
                        Box::new(HirExpression {
                            id: HirId(24),
                            kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                            ty: Some(i64_id),
                            span,
                        }),
                    ),
                    ty: Some(i64_id),
                    span,
                }),
                span,
            }],
            Some(Box::new(HirExpression {
                id: HirId(25),
                kind: HirExpressionKind::Path(right_def),
                ty: Some(tensor_ty),
                span,
            })),
            span,
        )),
        ty: Some(tensor_ty),
        span,
    });

    let expr = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::ShapedCompare(ShapedCompare {
            op: ShapedCompareOp::BelowEq,
            ty: ShapedCompareType { family: ShapedFamily::Tensor, element: i64_id, shape: n2 },
            operands: ShapedCompareOperands::ScalarShape { left: left_block, right: right_block },
        }),
        ty: Some(bool_ty),
        span,
    };
    let result = builder
        .lower_expr_value(&expr)
        .expect("ScalarShape with side-effecting blocks lowers");
    builder.terminate_current(MirTerminatorKind::Return(Some(result)), span);
    let func = finalize_builder(builder, MirType::semantic(bool_ty), span);

    let mut events = Vec::new();
    for stmt in &func.blocks[0].statements {
        match &stmt.kind {
            MirStatementKind::Assign { place, value }
                if place.base == MirPlaceBase::Local(trace_local) && place.projections.is_empty() =>
            {
                if let MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(n))) = value.kind {
                    events.push(format!("trace={n}"));
                }
            }
            MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::ShapedCompare(_)) => {
                events.push("shaped_compare".to_owned());
            }
            _ => {}
        }
    }
    assert_eq!(events, vec!["trace=1", "trace=2", "shaped_compare"]);
}
