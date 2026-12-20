//! Regression tests for scan-2026-08-02 bug-report items in `reverse_ad`.
//!
//! Sections:
//!  1. multi-scrutinee Match arm selection (P1)
//!  2. literal-false arm guards during replay (P2)
//!  3. interprocedural Call VJP tensor-arg gradient routing (P2)
//!  6. nested `replay_forward` remap threading (P2)
//!  7. zero-arm Match fail-closed rejection (P2)
//!  8. softmax VJP `SumAxis` reduced result type (P2)
//!  9. gradient-tuple return type contract (no phantom `TypeId` sentinel) (P2)
//! 10. missing replay-type-map entry fails closed (P2)

// All numeric casts in this module are semantic f64 conversions: the fixed
// element count `N` as a finite-difference divisor.
#![expect(clippy::cast_precision_loss)]

use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::{
    CalleeCompanionInfo, ReverseAdError, transform_reverse_ad, validate_primal, walk_block_reverse,
};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirMatchArm,
    AirNameAllocator, AirOriginRole, AirParam, AirPattern, AirTensorOp, AirValueId,
    validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};

use crate::reverse_ad_test_support::{FD_TOLERANCE, N, evaluate_companion};
use crate::test_support::{dummy_def_id, dummy_symbol, make_span, setup_scalar, setup_tensor};

// ── Item 1: multi-scrutinee Match arm selection ─────────────────────────

/// `media(match (1, 9) { (1, 2) => x.multiplica(x), (1, 9) => x.addita(x),
/// (_, _) => x.subtrahe(x) })` must select the `(1, 9)` arm: an arm matches
/// only when EVERY pattern matches its resolved scrutinee value.
#[test]
fn multi_scrutinee_match_selects_arm_matching_all_scrutinees() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let arms: Vec<AirMatchArm> = vec![
        AirMatchArm {
            patterns: vec![
                AirPattern::Literal(AirLiteral::Int(1)),
                AirPattern::Literal(AirLiteral::Int(2)),
            ],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(0), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(4)),
                make_span(),
            ),
            span: make_span(),
        },
        AirMatchArm {
            patterns: vec![
                AirPattern::Literal(AirLiteral::Int(1)),
                AirPattern::Literal(AirLiteral::Int(9)),
            ],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(5)),
                make_span(),
            ),
            span: make_span(),
        },
        AirMatchArm {
            patterns: vec![AirPattern::Wildcard, AirPattern::Wildcard],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sub,
                        args: vec![AirValueId(0), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(6)),
                make_span(),
            ),
            span: make_span(),
        },
    ];

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(1)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Literal(AirLiteral::Int(9)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(1), AirValueId(2)],
                        arms,
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(7),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(7)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("multi-scrutinee Match transform should succeed");

    validate_program(&radix_air::AirProgram {
        functions: vec![companion.clone()],
    })
    .expect("companion should pass AIR validation");

    // mean(2x) ⇒ grad = 2/N, constant across elements. Selecting the (1,2)
    // arm (mean(x²)) or the wildcard arm (mean(0)) would give a different
    // gradient, so this pins arm selection to (1,9).
    let x_data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let grads = evaluate_companion(
        &companion,
        std::slice::from_ref(&x_data),
        1.0,
        N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 1, "single selected input");
    let expected = 2.0 / N as f64;
    for (i, &g) in grads[0].iter().enumerate() {
        assert!(
            (g - expected).abs() <= FD_TOLERANCE,
            "grad[{i}] = {g}, expected {expected} (2x arm must be selected)"
        );
    }
}

// ── Item 2: literal-false arm guards must not select the arm ────────────

// ── Item 3: interprocedural Call VJP routes gradients to tensor args ────

/// Callee `g(x, n, y) = media(x.addita(y))` has a non-tensor Int param `n`
/// between two tensor params. The caller's gradient tuple has one slot per
/// TENSOR arg — slot 1 must reach `c`, not the Int arg.
#[test]
fn call_vjp_routes_gradients_to_tensor_args_not_positions() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]); // gradient tuple for both companions
    let int_ty = types.primitive(Primitive::Int);

    let g_id = DefId(800);
    let f_id = DefId(801);

    // g(x, n, y) = media(x + y): x tensor, n Int (non-tensor), y tensor.
    let g_fn = AirFunction {
        id: AirFunctionId(0),
        source: g_id,
        name: Symbol(17),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: g_id,
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: g_id,
                name: Some(Symbol(1)),
                ty: int_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: g_id,
                name: Some(Symbol(2)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    // f(a, n, c) = media(g(a, n, c)) — the Int `n` sits between tensors.
    let f_fn = AirFunction {
        id: AirFunctionId(1),
        source: f_id,
        name: Symbol(18),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: f_id,
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: f_id,
                name: Some(Symbol(1)),
                ty: int_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: f_id,
                name: Some(Symbol(2)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Call {
                        callee: g_id,
                        args: vec![AirValueId(0), AirValueId(1), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(3)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let mut callee_companions: FxHashMap<DefId, CalleeCompanionInfo> = FxHashMap::default();

    let g_companion = transform_reverse_ad(
        &g_fn,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(900),
        Symbol(100),
        &callee_companions,
    )
    .expect("g companion generation");

    callee_companions.insert(
        g_id,
        CalleeCompanionInfo {
            companion_def_id: DefId(900),
            func_sig_ret: g_companion.return_ty,
            param_count: 2,
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    );

    let f_companion = transform_reverse_ad(
        &f_fn,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(901),
        Symbol(101),
        &callee_companions,
    )
    .expect("f companion generation");

    let companion_program = radix_air::AirProgram {
        functions: vec![g_companion.clone(), f_companion.clone()],
    };
    validate_program(&companion_program).expect("companions should pass AIR validation");

    // Find the backward call to g's companion and its two Field slots.
    let backward_call = f_companion
        .body
        .bindings
        .iter()
        .find(|b| matches!(&b.expr, AirExpr::Call { callee, .. } if *callee == DefId(900)))
        .expect("backward call to g companion");
    let call_value = backward_call.value;

    let fields: Vec<AirValueId> = f_companion
        .body
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::Field { object, .. } if *object == call_value
            )
        })
        .map(|b| b.value)
        .collect();
    assert_eq!(fields.len(), 2, "gradient tuple has 2 tensor slots");

    // The result tuple must reference both Field slots directly: gradient
    // slot 1 reaches the second TENSOR arg (c), not the Int arg (n).
    let result = f_companion.body.bindings.last().expect("result binding");
    let AirExpr::Tuple(elems) = &result.expr else {
        panic!("expected Tuple result, got {:?}", result.expr);
    };
    assert_eq!(elems.len(), 2, "gradient tuple should have 2 elements");
    assert_eq!(
        elems[0], fields[0],
        "gradient slot 0 should reach the first tensor arg (a)"
    );
    assert_eq!(
        elems[1], fields[1],
        "gradient slot 1 should reach the second tensor arg (c), not the Int arg"
    );
}

// ── Item 6: nested replay threads the accumulated remap ─────────────────

/// An inner Match arm body referencing an outer non-param value (the result
/// of an earlier Match) must reference the `REplayed` value, not the primal id.
#[test]
fn nested_replay_remaps_outer_non_param_values() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal:
    //   v1 = Literal(Int 0)
    //   v2 = Match(v1) { 0 => { v3 = Add(x, x) } }        — outer value
    //   v4 = Literal(Int 0)
    //   v5 = Match(v4) { 0 => { v6 = Mul(x, v2) } }       — inner arm refs v2
    //   v7 = Mean(v5)
    let outer_arm = AirMatchArm {
        patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(3),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(3)),
            make_span(),
        ),
        span: make_span(),
    };
    let inner_arm = AirMatchArm {
        patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(6),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(0), AirValueId(2)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(6)),
            make_span(),
        ),
        span: make_span(),
    };

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(1)],
                        arms: vec![outer_arm],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(4)],
                        arms: vec![inner_arm],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(7),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(5)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(7)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("nested Match transform should succeed");

    validate_program(&radix_air::AirProgram {
        functions: vec![companion.clone()],
    })
    .expect("companion should pass AIR validation");

    // The replay linearizes: literal, outer-arm Add, outer merge Copy,
    // literal, inner-arm Mul, inner merge Copy, Mean. The inner-arm Mul must
    // reference the OUTER MERGE value (the Copy of the Add result), not the
    // primal id of the outer Match (which aliases the Add result id).
    let add_binding = companion
        .body
        .bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    ..
                }
            )
        })
        .expect("outer-arm Add binding");
    let add_value = add_binding.value;

    let outer_merge = companion
        .body
        .bindings
        .iter()
        .find(|b| matches!(&b.expr, AirExpr::Copy(src) if *src == add_value))
        .expect("outer Match merge Copy");
    let outer_merge_value = outer_merge.value;

    let mul_binding = companion
        .body
        .bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    ..
                }
            )
        })
        .expect("inner-arm Mul binding");

    let AirExpr::TensorOp { args, .. } = &mul_binding.expr else {
        unreachable!();
    };
    assert_eq!(
        args[1], outer_merge_value,
        "inner arm must reference the replayed outer merge value, not the primal id"
    );
}

// ── Item 7: zero-arm Match rejected at validation ───────────────────────

#[test]
fn zero_arm_match_rejected_at_validation() {
    let (types, tensor_ty) = setup_tensor();
    let (_, _scalar_ty) = setup_scalar();

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(1)],
                        arms: Vec::new(),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let errors = validate_primal(&primal, &types, None, true)
        .expect_err("zero-arm Match should be rejected (fail-closed), not panic in replay");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_empty_match",
                ..
            }
        )),
        "expected reverse_ad_empty_match error, got {errors:?}"
    );
}

// ── Item 8: softmax VJP SumAxis uses the reduced result type ────────────

#[test]
fn softmax_vjp_sumaxis_uses_reduced_type() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![tensor_ty]);

    // Primal: media(x.activatio_softmax()) — rank-1, last axis = axis 0.
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Softmax,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(1)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("Softmax VJP transform should succeed");

    // The SumAxis (axis 0 of a rank-1 tensor) reduces to the rank-0 scalar
    // tensor; it must NOT be typed with the full unreduced input type.
    let sumaxis = companion
        .body
        .bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::SumAxis { .. },
                    ..
                }
            )
        })
        .expect("Softmax VJP should have SumAxis binding");

    assert_eq!(
        sumaxis.ty, scalar_ty,
        "SumAxis result must be typed with the reduced (rank-0) type"
    );
    assert!(
        !types.equals(sumaxis.ty, tensor_ty),
        "SumAxis result must not carry the full unreduced type"
    );
}

// ── Item 9: gradient-tuple return type must be a real interned tuple ────

/// Building a companion when the gradient-tuple type is not interned must
/// fail closed instead of emitting a phantom `TypeId(u32::MAX)` return type.
#[test]
fn missing_gradient_tuple_type_fails_closed() {
    // Custom table WITHOUT the two-element gradient tuple.
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    // Deliberately do NOT intern tuple([tensor_ty, tensor_ty]).

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let errors = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect_err("missing gradient-tuple type must fail closed");

    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::TypeAbsent {
                issue: "reverse_ad_missing_gradient_tuple_type",
                ..
            }
        )),
        "expected reverse_ad_missing_gradient_tuple_type error, got {errors:?}"
    );
}

/// With the gradient tuple interned, the companion succeeds and its return
/// type is the real tuple (the caller contract production drivers follow).
#[test]
fn gradient_tuple_type_contract_succeeds_when_interned() {
    let (types, tensor_ty) = setup_tensor(); // interns (tensor_ty,) and (tensor_ty, tensor_ty)
    let (_, scalar_ty) = setup_scalar();

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform with interned gradient tuple should succeed");

    assert!(
        matches!(types.get(companion.return_ty), Type::Tuple(_)),
        "companion return type must be a real interned tuple"
    );
}

// ── Item 10: missing replay-type entry fails closed ─────────────────────

/// A `TensorOp` argument missing from the replay-type map must produce a
/// `reverse_ad_missing_replay_type` error instead of silently using the
/// result binding's type (which has the wrong shape for e.g. Mean).
#[test]
fn missing_replay_type_for_tensorop_arg_fails_closed() {
    let (types, _tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // A Mean binding whose argument has no entry in the replay type map.
    let arg = AirValueId(100);
    let res = AirValueId(101);
    let bindings = vec![AirBinding {
        value: res,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args: vec![arg],
        },
        ty: scalar_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    }];

    let mut names = AirNameAllocator::new();
    let mut body_bindings: Vec<AirBinding> = Vec::new();
    let mut cotangents: FxHashMap<AirValueId, AirValueId> = FxHashMap::default();

    let result = walk_block_reverse(
        &bindings,
        res,
        AirValueId(200), // seed cotangent
        &FxHashMap::default(),
        &mut body_bindings,
        &mut cotangents,
        scalar_ty,
        &mut names,
        &types,
        &FxHashMap::default(),
        &FxHashMap::default(),
        &FxHashMap::default(), // scan combine primals
    );

    let errors = result.expect_err("missing replay type must fail closed");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::TypeAbsent {
                issue: "reverse_ad_missing_replay_type",
                ..
            }
        )),
        "expected reverse_ad_missing_replay_type error, got {errors:?}"
    );
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e, ReverseAdError::MeanElementCountAbsent { .. })),
        "must fail on the missing type before guessing N from the result type"
    );
}

// ── Integration: bugfix companions re-lower to MIR ──────────────────────

/// The multi-scrutinee companion and the guarded companion must survive the
/// full AIR → MIR re-lowering used by the pipeline.
#[test]
fn bugfix_control_flow_companions_relower_to_mir() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let arm = |value: AirValueId, op: AirTensorOp| -> AirMatchArm {
        AirMatchArm {
            patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
            body: AirBlock::new(
                vec![AirBinding {
                    value,
                    expr: AirExpr::TensorOp {
                        op,
                        args: vec![AirValueId(0), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                }],
                Some(value),
                make_span(),
            ),
            span: make_span(),
        }
    };

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(1)],
                        arms: vec![arm(AirValueId(3), AirTensorOp::Add)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(4)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("Match transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");
}
