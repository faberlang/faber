//! Staged `forward_saved` + `backward(..., Saves, upstream)` AIR transform tests:
//! minimal live saved set, `wrt` pruning of dead intermediates, and no forward replay
//! inside `backward`.

use crate::reverse_ad::{
    CalleeCompanionInfo, CalleeSavesInfo, SavedCompanionSpec, transform_reverse_ad,
    transform_reverse_ad_saved_selected_ordered,
    transform_reverse_ad_saved_with_combines_and_record,
};
use crate::{
    AirBinding, AirBlock, AirExpr, AirFieldKey, AirFunction, AirFunctionId, AirNameAllocator,
    AirOriginRole, AirParam, AirProgram, AirTensorOp, AirValueId,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};

const X: DefId = DefId(11);
const Y: DefId = DefId(12);
const COMP_BWD: DefId = DefId(0x8000_0001);
const COMP_FWD: DefId = DefId(0x8000_0002);
const SAVES_DEF: DefId = DefId(0x8000_0003);

fn span() -> radix_lexer::Span {
    crate::test_support::make_span()
}

fn tensor_ty(types: &mut TypeTable, dim: u64) -> TypeId {
    let float = types.primitive(Primitive::Float);
    let dim = types.intern_index(IndexExpr::Literal(dim));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    types.intern(Type::Tensor(float, shape))
}

#[test]
fn saved_pair_emits_forward_saved_and_backward_without_replaying_forward_exp() {
    let mut types = TypeTable::new();
    let t_ty = tensor_ty(&mut types, 4);
    let saves_ty = types.intern(Type::Struct(SAVES_DEF));
    types.tuple(vec![t_ty, saves_ty]);
    types.tuple(vec![t_ty, t_ty]);
    types.unit();

    let exp_x_span = Span::new(10, 20);
    let exp_y_span = Span::new(30, 40);
    let add_span = Span::new(50, 60);

    // f(x, y) = (exp(x) + exp(y))
    let primal = AirFunction {
        id: AirFunctionId(7),
        source: DefId(1),
        name: Symbol(1),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: X,
                name: Some(Symbol(2)),
                ty: t_ty,
                mode: HirParamMode::Owned,
                span: span(),
            },
            AirParam {
                value: AirValueId(1),
                source: Y,
                name: Some(Symbol(3)),
                ty: t_ty,
                mode: HirParamMode::Owned,
                span: span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Exp,
                        args: vec![AirValueId(0)],
                    },
                    ty: t_ty,
                    span: exp_x_span,
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Exp,
                        args: vec![AirValueId(1)],
                    },
                    ty: t_ty,
                    span: exp_y_span,
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(2), AirValueId(3)],
                    },
                    ty: t_ty,
                    span: add_span,
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            span(),
        ),
        return_ty: t_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let mut interner = Interner::new();
    let spec = SavedCompanionSpec {
        forward_saved_def_id: COMP_FWD,
        forward_saved_name: interner.intern("f_forward_saved"),
        saves_def_id: SAVES_DEF,
    };
    let pair = transform_reverse_ad_saved_with_combines_and_record(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        COMP_BWD,
        interner.intern("f_backward"),
        &FxHashMap::default(),
        &FxHashMap::default(),
        None,
        spec,
        &mut interner,
    )
    .expect("saved pair should transform");

    // forward_saved: (x, y) -> (Y, Saves)
    assert_eq!(pair.forward_saved.params.len(), 2);
    assert_eq!(
        pair.forward_saved.return_ty,
        types.find_tuple(&[t_ty, saves_ty]).unwrap()
    );
    // backward: (x, y, Saves, upstream) -> (dx, dy)
    assert_eq!(pair.backward.params.len(), 4);
    assert_eq!(pair.backward.params[2].ty, saves_ty);
    assert_eq!(pair.backward.params[3].ty, t_ty);

    // Both exp(x) and exp(y) are saved; backward must NOT replay Exp, it must project Saves.
    assert_eq!(pair.saves_fields.len(), 2);
    let exp_in_bwd = pair.backward.body.bindings.iter().filter(|b| {
        matches!(
            b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Exp,
                ..
            }
        )
    });
    assert_eq!(exp_in_bwd.count(), 0);
    let field_reads_in_bwd: Vec<_> = pair
        .backward
        .body
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                b.expr,
                AirExpr::Field {
                    field: AirFieldKey::Name(_),
                    ..
                }
            )
        })
        .collect();
    assert_eq!(field_reads_in_bwd.len(), 2);

    // Field order is preserved (`__save_0` for exp(x), `__save_1` for exp(y)).
    assert_eq!(interner.resolve(pair.saves_fields[0].0), "__save_0");
    assert_eq!(interner.resolve(pair.saves_fields[1].0), "__save_1");
    let saves_param = pair.backward.params[2].value;
    assert_eq!(
        field_reads_in_bwd[0].expr,
        AirExpr::Field {
            object: saves_param,
            field: AirFieldKey::Name(pair.saves_fields[0].0),
        }
    );
    assert_eq!(
        field_reads_in_bwd[1].expr,
        AirExpr::Field {
            object: saves_param,
            field: AirFieldKey::Name(pair.saves_fields[1].0),
        }
    );

    // Each saved field read resolves to its own primal Exp producer and span.
    let program = AirProgram {
        functions: vec![primal.clone(), pair.backward.clone()],
    };
    let expected_reads = [
        (field_reads_in_bwd[0], AirValueId(2), exp_x_span),
        (field_reads_in_bwd[1], AirValueId(3), exp_y_span),
    ];
    for (binding, expected_primal_bind, expected_span) in expected_reads {
        assert_eq!(
            binding.role,
            AirOriginRole::Vjp {
                primal_fn: primal.id,
                primal_bind: expected_primal_bind,
            }
        );
        let (resolved_fn, resolved_bind) = crate::resolve_vjp_origin(&program, binding.role)
            .expect("saved field read Vjp origin should resolve");
        assert_eq!(resolved_fn.id, primal.id);
        assert_eq!(resolved_bind, expected_primal_bind);
        assert_eq!(binding.span, expected_span);
    }

    // The output tuple still targets the primal result binding v4.
    let result_val = pair
        .backward
        .body
        .result
        .expect("backward companion should return a result");
    let result_binding = pair
        .backward
        .body
        .bindings
        .iter()
        .find(|b| b.value == result_val)
        .expect("result tuple binding should exist");
    assert!(matches!(result_binding.expr, AirExpr::Tuple(_)));
    assert_eq!(
        result_binding.role,
        AirOriginRole::Vjp {
            primal_fn: primal.id,
            primal_bind: AirValueId(4),
        }
    );
    let (resolved_fn, resolved_bind) = crate::resolve_vjp_origin(&program, result_binding.role)
        .expect("output tuple Vjp origin should resolve");
    assert_eq!(resolved_fn.id, primal.id);
    assert_eq!(resolved_bind, AirValueId(4));
    assert_eq!(result_binding.span, primal.body.span);
}

#[test]
fn wrt_pruning_excludes_saves_needed_only_by_dead_gradients() {
    let mut types = TypeTable::new();
    let t_ty = tensor_ty(&mut types, 4);
    let saves_ty = types.intern(Type::Struct(SAVES_DEF));
    types.tuple(vec![t_ty, saves_ty]);
    types.tuple(vec![t_ty]);
    types.unit();

    // f(x, y) = exp(x) + exp(y), with wrt = [x]: only exp(x) is needed in Saves, exp(y) is dead.
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(1),
        name: Symbol(1),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: X,
                name: Some(Symbol(2)),
                ty: t_ty,
                mode: HirParamMode::Owned,
                span: span(),
            },
            AirParam {
                value: AirValueId(1),
                source: Y,
                name: Some(Symbol(3)),
                ty: t_ty,
                mode: HirParamMode::Owned,
                span: span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Exp,
                        args: vec![AirValueId(0)],
                    },
                    ty: t_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Exp,
                        args: vec![AirValueId(1)],
                    },
                    ty: t_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(2), AirValueId(3)],
                    },
                    ty: t_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            span(),
        ),
        return_ty: t_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let mut interner = Interner::new();
    let spec = SavedCompanionSpec {
        forward_saved_def_id: COMP_FWD,
        forward_saved_name: interner.intern("f_forward_saved"),
        saves_def_id: SAVES_DEF,
    };
    let pair = transform_reverse_ad_saved_selected_ordered(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        COMP_BWD,
        interner.intern("f_backward"),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &[X],
        None,
        spec,
        &mut interner,
    )
    .expect("wrt saved pair should transform");

    assert_eq!(pair.saves_fields.len(), 1);
    assert_eq!(pair.backward.return_ty, types.find_tuple(&[t_ty]).unwrap());
}

/// A staged saved callee's backward companion takes `primals..., Saves,
/// upstream`. A caller whose companion is not itself staged has no `Saves`
/// parameter to project the bundle from, so the shape is refused by name at
/// the transform instead of emitting a sub-companion call MIR would reject
/// for its argument count.
#[test]
fn saved_callee_inside_a_plain_companion_is_refused_by_name() {
    let mut types = TypeTable::new();
    let t_ty = tensor_ty(&mut types, 4);
    let saves_ty = types.intern(Type::Struct(SAVES_DEF));
    types.tuple(vec![t_ty]);
    types.unit();
    let pair_ty = types.tuple(vec![t_ty, saves_ty]);

    // f(x) = inner(x), where inner is a staged saved callee.
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(1),
        name: Symbol(1),
        params: vec![AirParam {
            value: AirValueId(0),
            source: X,
            name: Some(Symbol(2)),
            ty: t_ty,
            mode: HirParamMode::Owned,
            span: span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Call {
                    callee: DefId(40),
                    args: vec![AirValueId(0)],
                },
                ty: t_ty,
                span: span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            span(),
        ),
        return_ty: t_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let callee_companions = FxHashMap::from_iter([(
        DefId(40),
        CalleeCompanionInfo {
            companion_def_id: DefId(41),
            func_sig_ret: types.tuple(vec![t_ty]),
            param_count: 1,
            record_projection: None,
            selected_param_indices: None,
            saves: Some(CalleeSavesInfo {
                saves_ty,
                forward_saved_def_id: COMP_FWD,
                pair_ty,
            }),
        },
    )]);

    let mut names = AirNameAllocator::new();
    let mut interner = Interner::new();
    let errors = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        COMP_BWD,
        interner.intern("f_backward"),
        &callee_companions,
    )
    .expect_err("a plain companion calling a saved callee must be refused");
    assert_eq!(
        errors[0].issue(),
        "reverse_ad_saved_callee_requires_saved_caller",
        "unexpected refusal: {errors:?}"
    );
}

/// Two unrolled saved calls keep their lane roles on the Y projection that
/// reuses each call's value. A primal call stays primal. Fresh pair and Saves
/// values stay distinct and primal. Descending-index splices must not mix the
/// lanes.
#[test]
fn saved_callee_preserves_call_origin() {
    let mut types = TypeTable::new();
    let t_ty = tensor_ty(&mut types, 4);
    let caller_saves_ty = types.intern(Type::Struct(SAVES_DEF));
    let callee_saves_ty = types.intern(Type::Struct(DefId(0x8000_0004)));
    types.tuple(vec![t_ty, caller_saves_ty]);
    types.tuple(vec![t_ty]);
    types.unit();
    let pair_ty = types.tuple(vec![t_ty, callee_saves_ty]);
    let grad_ty = types.tuple(vec![t_ty]);

    let lane = |iter| AirOriginRole::Unroll {
        loop_span_start: 40,
        iter,
    };
    let call = |value, callee, role| AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Call {
            callee: DefId(callee),
            args: vec![AirValueId(0)],
        },
        ty: t_ty,
        span: span(),
        role,
    };
    // f(x) = inner0(x) + inner1(x) + inner_primal(x)
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(1),
        name: Symbol(1),
        params: vec![AirParam {
            value: AirValueId(0),
            source: X,
            name: Some(Symbol(2)),
            ty: t_ty,
            mode: HirParamMode::Owned,
            span: span(),
        }],
        body: AirBlock::new(
            vec![
                call(2, 50, lane(0)),
                call(3, 60, lane(1)),
                call(4, 70, AirOriginRole::Primal),
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(2), AirValueId(3)],
                    },
                    ty: t_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(5), AirValueId(4)],
                    },
                    ty: t_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(6)),
            span(),
        ),
        return_ty: t_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let companion = |fwd: u32| CalleeCompanionInfo {
        companion_def_id: DefId(fwd + 1),
        func_sig_ret: grad_ty,
        param_count: 1,
        record_projection: None,
        selected_param_indices: None,
        saves: Some(CalleeSavesInfo {
            saves_ty: callee_saves_ty,
            forward_saved_def_id: DefId(fwd),
            pair_ty,
        }),
    };
    let callee_companions = FxHashMap::from_iter([
        (DefId(50), companion(0x8000_0010)),
        (DefId(60), companion(0x8000_0020)),
        (DefId(70), companion(0x8000_0030)),
    ]);

    let mut names = AirNameAllocator::new();
    let mut interner = Interner::new();
    let spec = SavedCompanionSpec {
        forward_saved_def_id: COMP_FWD,
        forward_saved_name: interner.intern("f_forward_saved"),
        saves_def_id: SAVES_DEF,
    };
    let pair = transform_reverse_ad_saved_with_combines_and_record(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        COMP_BWD,
        interner.intern("f_backward"),
        &callee_companions,
        &FxHashMap::default(),
        None,
        spec,
        &mut interner,
    )
    .expect("staged saved caller should transform");

    let bindings = &pair.forward_saved.body.bindings;
    let y_projections: Vec<_> = bindings
        .iter()
        .filter(|binding| {
            matches!(
                binding.expr,
                AirExpr::Field {
                    field: AirFieldKey::Position(0),
                    ..
                }
            )
        })
        .collect();
    assert_eq!(y_projections.len(), 3);
    assert_eq!(
        y_projections
            .iter()
            .map(|binding| binding.role)
            .collect::<Vec<_>>(),
        vec![lane(0), lane(1), AirOriginRole::Primal]
    );
    assert!(
        y_projections.iter().all(|binding| binding.ty == t_ty),
        "Y projections must keep the call result type"
    );

    // Downstream adds still name the replayed call values, which the Y
    // projections now own.
    let add_args: Vec<AirValueId> = bindings
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Add,
                args,
            } => Some(args.clone()),
            _ => None,
        })
        .flatten()
        .filter(|arg| y_projections.iter().any(|y| y.value == *arg))
        .collect();
    assert_eq!(add_args.len(), 3);
    let y_values: Vec<_> = y_projections.iter().map(|binding| binding.value).collect();
    assert_eq!(add_args, y_values);

    let staged_pairs: Vec<_> = bindings
        .iter()
        .filter(|binding| matches!(binding.expr, AirExpr::Call { .. }))
        .collect();
    assert_eq!(staged_pairs.len(), 3);
    assert!(
        staged_pairs
            .iter()
            .all(|binding| binding.role == AirOriginRole::Primal)
    );
    let saves_projections: Vec<_> = bindings
        .iter()
        .filter(|binding| {
            matches!(
                binding.expr,
                AirExpr::Field {
                    field: AirFieldKey::Position(1),
                    ..
                }
            )
        })
        .collect();
    assert_eq!(saves_projections.len(), 3);
    assert!(
        saves_projections.iter().all(|binding| {
            binding.role == AirOriginRole::Primal && binding.ty == callee_saves_ty
        })
    );
    for (index, y) in y_projections.iter().enumerate() {
        let pair_value = staged_pairs[index].value;
        let saves_value = saves_projections[index].value;
        assert_ne!(pair_value, y.value);
        assert_ne!(saves_value, y.value);
        assert_ne!(pair_value, saves_value);
        assert_eq!(staged_pairs[index].ty, pair_ty);
    }

    // Bundle layout: one Saves field per staged call, callee bundle type.
    assert_eq!(pair.saves_fields.len(), 3);
    assert!(
        pair.saves_fields
            .iter()
            .all(|(_, ty)| *ty == callee_saves_ty)
    );
}
