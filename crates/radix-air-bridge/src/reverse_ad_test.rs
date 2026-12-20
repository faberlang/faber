//! Interprocedural AD (callgraph/call-VJP) + diagnostic tests for `reverse_ad`.
//!
//! Sections: call-graph construction, simple call VJP, dead call skip, cycle
//! diagnostic, call-VJP FD oracle, post-LN composition, `CruxEntropia` VJP.

// All numeric casts in this module are semantic f64 conversions: the fixed
// element count `N` as a finite-difference divisor, and f64 epsilon literals
// narrowed to the f32 bit patterns stored by the LayerNorm op.
#![expect(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::transform_reverse_ad;
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator,
    AirOriginRole, AirParam, AirProgram, AirTensorOp, AirValueId, validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{TypeId, TypeTable};

use crate::reverse_ad_test_support::{FD_STEP, FD_TOLERANCE, N, evaluate_companion};
use crate::test_support::{dummy_def_id, dummy_symbol, make_span, setup_scalar, setup_tensor};

// ═══════════════════════════════════════════════════════════════════════
// Stage H.1 — Interprocedural AD Tests
// ═══════════════════════════════════════════════════════════════════════

use radix_air::reverse_ad::CalleeCompanionInfo;
use radix_air::reverse_ad_callgraph::build_call_graph;

/// A simple callee: `g(a) = addita(a, a)` (self-add).
fn make_simple_callee(def_id: DefId, tensor_ty: TypeId) -> AirFunction {
    AirFunction {
        id: AirFunctionId(0),
        source: def_id,
        name: Symbol(10),
        params: vec![AirParam {
            value: AirValueId(0),
            source: def_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// A callee with two params: `h(a, b) = addita(a, b)`.
fn make_two_param_callee(def_id: DefId, tensor_ty: TypeId) -> AirFunction {
    AirFunction {
        id: AirFunctionId(0),
        source: def_id,
        name: Symbol(11),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: def_id,
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: def_id,
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// A chain callee: `g(x) = h(x, x)` where it calls h.
fn make_chained_callee(def_id: DefId, callee_def_id: DefId, tensor_ty: TypeId) -> AirFunction {
    AirFunction {
        id: AirFunctionId(0),
        source: def_id,
        name: Symbol(12),
        params: vec![AirParam {
            value: AirValueId(0),
            source: def_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: callee_def_id,
                    args: vec![AirValueId(0), AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

// ── Call-graph construction tests ───────────────────────────────────────

#[test]
fn call_graph_construction_simple() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_scalar_types, scalar_ty) = setup_scalar();
    types.unit();

    let callee_id = DefId(200);
    let caller_id = DefId(201);

    let callee = make_two_param_callee(callee_id, tensor_ty);

    let caller_params = vec![
        AirParam {
            value: AirValueId(0),
            source: caller_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        },
        AirParam {
            value: AirValueId(1),
            source: caller_id,
            name: Some(Symbol(1)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        },
    ];
    let caller_body = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Call {
                    callee: callee_id,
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
    );
    let caller = AirFunction {
        id: AirFunctionId(1),
        source: caller_id,
        name: Symbol(1),
        params: caller_params,
        body: caller_body,
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![callee, caller],
    };
    let order =
        build_call_graph(&air_program, &[caller_id]).expect("should produce generation order");
    assert_eq!(order.len(), 2);
    assert_eq!(order[0], callee_id, "callee should be first (leaf)");
    assert_eq!(order[1], caller_id, "caller should be second");
}

#[test]
fn call_graph_chain() {
    let (types, tensor_ty) = setup_tensor();
    let _ = types;

    let h_id = DefId(300);
    let g_id = DefId(301);
    let f_id = DefId(302);

    let h_fn = make_two_param_callee(h_id, tensor_ty);
    let g_fn = make_chained_callee(g_id, h_id, tensor_ty);
    let f_fn = AirFunction {
        id: AirFunctionId(2),
        source: f_id,
        name: Symbol(13),
        params: vec![AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: g_id,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![h_fn, g_fn, f_fn],
    };
    let order = build_call_graph(&air_program, &[f_id]).expect("should produce generation order");
    assert_eq!(order.len(), 3);
    assert_eq!(order[0], h_id, "leaf h should be first");
    assert_eq!(order[1], g_id, "g should be second");
    assert_eq!(order[2], f_id, "f should be third");
}

#[test]
fn call_graph_diamond() {
    let (types, tensor_ty) = setup_tensor();
    let _ = types;

    let i_id = DefId(400);
    let g_id = DefId(401);
    let h_id = DefId(402);
    let f_id = DefId(403);

    let i_fn = make_simple_callee(i_id, tensor_ty);
    let g_fn = make_chained_callee(g_id, i_id, tensor_ty);
    let h_fn = make_chained_callee(h_id, i_id, tensor_ty);

    let f_fn = AirFunction {
        id: AirFunctionId(3),
        source: f_id,
        name: Symbol(14),
        params: vec![AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Call {
                        callee: g_id,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Call {
                        callee: h_id,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(1), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![i_fn, g_fn, h_fn, f_fn],
    };
    let order = build_call_graph(&air_program, &[f_id]).expect("should produce generation order");
    assert_eq!(order.len(), 4);
    assert_eq!(order[0], i_id, "leaf i should be first");
    assert!(order[1] == g_id || order[1] == h_id);
    assert!(order[2] == g_id || order[2] == h_id);
    assert_ne!(order[1], order[2]);
    assert_eq!(order[3], f_id, "f should be last");
}

#[test]
fn call_graph_cycle_detection() {
    let (types, tensor_ty) = setup_tensor();
    let _ = types;

    let f_id = DefId(500);
    let g_id = DefId(501);

    let f_fn = AirFunction {
        id: AirFunctionId(0),
        source: f_id,
        name: Symbol(15),
        params: vec![AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: g_id,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let g_fn = AirFunction {
        id: AirFunctionId(1),
        source: g_id,
        name: Symbol(16),
        params: vec![AirParam {
            value: AirValueId(0),
            source: g_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: f_id,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![f_fn, g_fn],
    };
    let result = build_call_graph(&air_program, &[f_id]);
    assert!(result.is_err(), "should detect cycle");
    let errors = result.unwrap_err();
    assert!(!errors.is_empty());
    let all_ids: Vec<u32> = errors
        .iter()
        .flat_map(|e| e.functions.iter().map(|(id, _)| id.0))
        .collect();
    assert!(all_ids.contains(&f_id.0));
    assert!(all_ids.contains(&g_id.0));
}

#[test]
fn call_graph_self_cycle() {
    let (types, tensor_ty) = setup_tensor();
    let _ = types;

    let f_id = DefId(600);

    let f_fn = AirFunction {
        id: AirFunctionId(0),
        source: f_id,
        name: Symbol(17),
        params: vec![AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: f_id,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![f_fn],
    };
    let result = build_call_graph(&air_program, &[f_id]);
    assert!(result.is_err(), "should detect self-cycle");
}

#[test]
fn call_graph_cross_package_rejected() {
    let (types, tensor_ty) = setup_tensor();
    let _ = types;

    let external_id = DefId(99999);
    let f_id = DefId(700);

    let f_fn = AirFunction {
        id: AirFunctionId(0),
        source: f_id,
        name: Symbol(18),
        params: vec![AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: external_id,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![f_fn],
    };
    let result = build_call_graph(&air_program, &[f_id]);
    assert!(result.is_err(), "should reject cross-package call");
    let errors = result.unwrap_err();
    assert!(
        errors[0].message.contains("cross-package") || errors[0].message.contains("not supported"),
        "message should mention cross-package: {}",
        errors[0].message
    );
}

// ── Integration: simple call VJP ───────────────────────────────────────

#[test]
fn simple_call_vjp() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_scalar_types, scalar_ty) = setup_scalar();
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);

    let g_id = DefId(800);
    let f_id = DefId(801);

    let g_fn = make_two_param_callee(g_id, tensor_ty);

    let f_params = vec![
        AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Ref,
            span: make_span(),
        },
        AirParam {
            value: AirValueId(1),
            source: f_id,
            name: Some(Symbol(1)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Mut,
            span: make_span(),
        },
    ];
    let f_body = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Call {
                    callee: g_id,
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
    );
    let f_fn = AirFunction {
        id: AirFunctionId(1),
        source: f_id,
        name: Symbol(19),
        params: f_params,
        body: f_body,
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![g_fn, f_fn],
    };

    let order = build_call_graph(&air_program, &[f_id]).expect("should produce generation order");
    assert_eq!(order, vec![g_id, f_id]);

    let mut names = AirNameAllocator::new();
    let mut callee_companions: FxHashMap<DefId, CalleeCompanionInfo> = FxHashMap::default();

    let g_primal = &air_program.functions[0];
    let g_companion = transform_reverse_ad(
        g_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(900),
        Symbol(100),
        &callee_companions,
    )
    .expect("g companion generation");
    assert!(
        g_companion
            .params
            .iter()
            .all(|param| param.mode == radix_hir::HirParamMode::Owned)
    );

    callee_companions.insert(
        g_id,
        CalleeCompanionInfo {
            companion_def_id: DefId(900),
            func_sig_ret: g_companion.return_ty,
            param_count: g_primal.params.len(),
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    );

    let f_primal = &air_program.functions[1];
    let f_companion = transform_reverse_ad(
        f_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(901),
        Symbol(101),
        &callee_companions,
    )
    .expect("f companion generation");
    assert!(
        f_companion
            .params
            .iter()
            .all(|param| param.mode == radix_hir::HirParamMode::Owned)
    );

    let companion_program = AirProgram {
        functions: vec![g_companion.clone(), f_companion.clone()],
    };
    validate_program(&companion_program).expect("companions should pass AIR validation");
    to_mir_program(&companion_program, &AirToMirContext::new())
        .expect("companions should re-lower to MIR");

    let has_backward_call = f_companion
        .body
        .bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Call { callee, .. } if *callee == DefId(900)));
    assert!(has_backward_call, "f's companion should call g's companion");

    let g_has_call = g_companion
        .body
        .bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Call { .. }));
    assert!(!g_has_call, "g's companion should not contain calls");
}

// ── Integration: dead call skipped ──────────────────────────────────────

#[test]
fn dead_call_skipped() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_scalar_types, scalar_ty) = setup_scalar();
    types.unit();
    types.tuple(vec![tensor_ty]);

    let g_id = DefId(1000);
    let f_id = DefId(1001);

    let g_fn = make_simple_callee(g_id, tensor_ty);

    let f_params = vec![AirParam {
        value: AirValueId(0),
        source: f_id,
        name: Some(Symbol(0)),
        ty: tensor_ty,
        mode: radix_hir::HirParamMode::Owned,
        span: make_span(),
    }];
    let f_body = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: g_id,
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
                    args: vec![AirValueId(0)],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(2)),
        make_span(),
    );
    let f_fn = AirFunction {
        id: AirFunctionId(1),
        source: f_id,
        name: Symbol(20),
        params: f_params,
        body: f_body,
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![g_fn, f_fn],
    };

    let mut names = AirNameAllocator::new();
    let mut callee_companions: FxHashMap<DefId, CalleeCompanionInfo> = FxHashMap::default();

    let g_primal = &air_program.functions[0];
    let g_companion = transform_reverse_ad(
        g_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(1100),
        Symbol(110),
        &callee_companions,
    )
    .expect("g companion generation");

    callee_companions.insert(
        g_id,
        CalleeCompanionInfo {
            companion_def_id: DefId(1100),
            func_sig_ret: g_companion.return_ty,
            param_count: g_primal.params.len(),
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    );

    let f_primal = &air_program.functions[1];
    let f_companion = transform_reverse_ad(
        f_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(1101),
        Symbol(111),
        &callee_companions,
    )
    .expect("f companion generation");

    let has_backward_call = f_companion
        .body
        .bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Call { callee, .. } if *callee == DefId(1100)));
    assert!(
        !has_backward_call,
        "dead call should not emit backward sub-companion call"
    );

    let companion_program = AirProgram {
        functions: vec![g_companion, f_companion],
    };
    validate_program(&companion_program).expect("companions should pass AIR validation");
}

// ── Integration: cycle diagnostic ───────────────────────────────────────

#[test]
fn cycle_diagnostic_actionable() {
    let (types, tensor_ty) = setup_tensor();
    let _ = types;

    let f_id = DefId(1200);
    let g_id = DefId(1201);

    let f_fn = AirFunction {
        id: AirFunctionId(0),
        source: f_id,
        name: Symbol(21),
        params: vec![AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: g_id,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let g_fn = AirFunction {
        id: AirFunctionId(1),
        source: g_id,
        name: Symbol(22),
        params: vec![AirParam {
            value: AirValueId(0),
            source: g_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee: f_id,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![f_fn, g_fn],
    };
    let result = build_call_graph(&air_program, &[f_id]);
    assert!(result.is_err(), "should detect cycle");
    let errors = result.unwrap_err();
    assert!(
        errors[0].message.contains("mutual recursion") || errors[0].message.contains("cycle"),
        "error should mention recursion/cycle: {}",
        errors[0].message
    );
    assert!(
        errors[0].functions.len() >= 2,
        "should list at least 2 functions"
    );
}

// ── Call-VJP finite-difference oracle tests (H.1 P1 Fix 2) ────────────
//
// These tests verify that interprocedural Call VJP gradients match
// independent central finite-difference approximations.  Each test:
//  1. Builds a multi-function AirProgram with primal Call(s)
//  2. Generates companions bottom-up (callee first, then caller)
//  3. Validates AIR structure and MIR re-lowering
//  4. Evaluates the caller's companion on concrete f64 inputs
//  5. Compares dx_compiler against independent central FD within tolerance

/// FD helper for simple call: f(a,b) = Mean(Add(a,b)), df/da[i] = 1/N
fn fd_simple_call_a(a: &[f64; N], b: &[f64; N], i: usize, n: f64) -> f64 {
    let mut ap = *a;
    let mut am = *a;
    ap[i] += FD_STEP;
    am[i] -= FD_STEP;
    let fp: f64 = ap.iter().zip(b.iter()).map(|(ai, bi)| ai + bi).sum::<f64>() / n;
    let fm: f64 = am.iter().zip(b.iter()).map(|(ai, bi)| ai + bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

fn fd_simple_call_b(a: &[f64; N], b: &[f64; N], i: usize, n: f64) -> f64 {
    let mut bp = *b;
    let mut bm = *b;
    bp[i] += FD_STEP;
    bm[i] -= FD_STEP;
    let fp: f64 = a.iter().zip(bp.iter()).map(|(ai, bi)| ai + bi).sum::<f64>() / n;
    let fm: f64 = a.iter().zip(bm.iter()).map(|(ai, bi)| ai + bi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

/// FD helper for chained call: f(z) = Mean(Add(z,z)), df/dz[i] = 2/N
fn fd_chained_z(z: &[f64; N], i: usize, n: f64) -> f64 {
    let mut zp = *z;
    let mut zm = *z;
    zp[i] += FD_STEP;
    zm[i] -= FD_STEP;
    let fp: f64 = zp.iter().map(|&zi| zi + zi).sum::<f64>() / n;
    let fm: f64 = zm.iter().map(|&zi| zi + zi).sum::<f64>() / n;
    (fp - fm) / (2.0 * FD_STEP)
}

/// FD helper for shared callee: f(a,b) = Mean(Add(g(a,b), g(a,b))) where g=Add.
/// Equivalently: f(a,b) = Mean(2*(a+b)), df/da[i] = df/db[i] = 2/N
fn fd_shared_a(a: &[f64; N], b: &[f64; N], i: usize, n: f64) -> f64 {
    let mut ap = *a;
    let mut am = *a;
    ap[i] += FD_STEP;
    am[i] -= FD_STEP;
    let fp: f64 = ap
        .iter()
        .zip(b.iter())
        .map(|(ai, bi)| (ai + bi) + (ai + bi))
        .sum::<f64>()
        / n;
    let fm: f64 = am
        .iter()
        .zip(b.iter())
        .map(|(ai, bi)| (ai + bi) + (ai + bi))
        .sum::<f64>()
        / n;
    (fp - fm) / (2.0 * FD_STEP)
}

fn fd_shared_b(a: &[f64; N], b: &[f64; N], i: usize, n: f64) -> f64 {
    let mut bp = *b;
    let mut bm = *b;
    bp[i] += FD_STEP;
    bm[i] -= FD_STEP;
    let fp: f64 = a
        .iter()
        .zip(bp.iter())
        .map(|(ai, bi)| (ai + bi) + (ai + bi))
        .sum::<f64>()
        / n;
    let fm: f64 = a
        .iter()
        .zip(bm.iter())
        .map(|(ai, bi)| (ai + bi) + (ai + bi))
        .sum::<f64>()
        / n;
    (fp - fm) / (2.0 * FD_STEP)
}

#[test]
fn simple_call_oracle() {
    // f(a,b) = Mean(g(a,b)) where g(a,b) = a + b
    // Expected: df/da = df/db = 1/N
    let (mut types, tensor_ty) = setup_tensor();
    let (_scalar_types, scalar_ty) = setup_scalar();
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);

    let g_id = DefId(2000);
    let f_id = DefId(2001);

    let g_fn = make_two_param_callee(g_id, tensor_ty);

    let f_params = vec![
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
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        },
    ];
    let f_body = AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Call {
                    callee: g_id,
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
    );
    let f_fn = AirFunction {
        id: AirFunctionId(1),
        source: f_id,
        name: Symbol(30),
        params: f_params,
        body: f_body,
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![g_fn, f_fn],
    };

    // Bottom-up companion generation.
    let mut names = AirNameAllocator::new();
    let mut callee_companions: FxHashMap<DefId, CalleeCompanionInfo> = FxHashMap::default();

    let g_primal = &air_program.functions[0];
    let g_companion = transform_reverse_ad(
        g_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2100),
        Symbol(300),
        &callee_companions,
    )
    .expect("g companion generation");

    callee_companions.insert(
        g_id,
        CalleeCompanionInfo {
            companion_def_id: DefId(2100),
            func_sig_ret: g_companion.return_ty,
            param_count: g_primal.params.len(),
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    );

    let f_primal = &air_program.functions[1];
    let f_companion = transform_reverse_ad(
        f_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2101),
        Symbol(301),
        &callee_companions,
    )
    .expect("f companion generation");

    let companion_program = AirProgram {
        functions: vec![g_companion.clone(), f_companion.clone()],
    };
    validate_program(&companion_program).expect("companions should pass AIR validation");
    to_mir_program(&companion_program, &AirToMirContext::new())
        .expect("companions should re-lower to MIR");

    // Concrete inputs.
    let a_data: [f64; N] = [1.0, 2.0, 3.0, 4.0, 5.0];
    let b_data: [f64; N] = [0.5, 1.5, 2.5, 3.5, 4.5];

    // Evaluate companion.
    let mut callee_map: std::collections::HashMap<DefId, AirFunction> =
        std::collections::HashMap::new();
    callee_map.insert(DefId(2100), g_companion);
    let mut replay_map: std::collections::HashMap<DefId, AirFunction> =
        std::collections::HashMap::new();
    replay_map.insert(g_id, g_primal.clone());
    let grads = evaluate_companion(
        &f_companion,
        &[a_data.to_vec(), b_data.to_vec()],
        1.0,
        N,
        &callee_map,
        &replay_map,
    );
    assert_eq!(grads.len(), 2, "should have 2 gradients (a, b)");

    let dx = &grads[0];
    let dw = &grads[1];
    let n = N as f64;
    for i in 0..N {
        let fd = fd_simple_call_a(&a_data, &b_data, i, n);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "simple-call dx_compiler[{i}]: compiler={}, FD={fd}",
            dx[i]
        );
        let fd = fd_simple_call_b(&a_data, &b_data, i, n);
        assert!(
            (dw[i] - fd).abs() <= FD_TOLERANCE,
            "simple-call dw_compiler[{i}]: compiler={}, FD={fd}",
            dw[i]
        );
    }
}

#[test]
fn chained_call_oracle() {
    // f(x) = Mean(g(x)) where g(x) = x + x (self-add, one param)
    // Effective: f(x) = Mean(2x), df/dx = 2/N
    let (mut types, tensor_ty) = setup_tensor();
    let (_scalar_types, scalar_ty) = setup_scalar();
    types.unit();
    types.tuple(vec![tensor_ty]);

    // g(x) = Add(x, x) — one-param self-add
    let g_id = DefId(2200);
    let g_fn = make_simple_callee(g_id, tensor_ty);

    // f(x) = Mean(g(x)) — calls g, takes mean
    let f_id = DefId(2202);
    let f_fn = AirFunction {
        id: AirFunctionId(1),
        source: f_id,
        name: Symbol(32),
        params: vec![AirParam {
            value: AirValueId(0),
            source: f_id,
            name: Some(Symbol(0)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Call {
                        callee: g_id,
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

    let air_program = AirProgram {
        functions: vec![g_fn, f_fn],
    };

    // Bottom-up: g (leaf), then f (caller)
    let mut names = AirNameAllocator::new();
    let mut callee_companions: FxHashMap<DefId, CalleeCompanionInfo> = FxHashMap::default();

    let g_primal = &air_program.functions[0];
    let g_companion = transform_reverse_ad(
        g_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2300),
        Symbol(400),
        &callee_companions,
    )
    .expect("g companion");

    callee_companions.insert(
        g_id,
        CalleeCompanionInfo {
            companion_def_id: DefId(2300),
            func_sig_ret: g_companion.return_ty,
            param_count: g_primal.params.len(),
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    );

    let f_primal = &air_program.functions[1];
    let f_companion = transform_reverse_ad(
        f_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2302),
        Symbol(402),
        &callee_companions,
    )
    .expect("f companion");

    let companion_program = AirProgram {
        functions: vec![g_companion.clone(), f_companion.clone()],
    };
    validate_program(&companion_program).expect("companions should pass AIR validation");
    to_mir_program(&companion_program, &AirToMirContext::new())
        .expect("companions should re-lower to MIR");

    // Concrete input.
    let z_data: [f64; N] = [1.0, 2.0, 3.0, 4.0, 5.0];

    // Evaluate f's companion (recursively through g's companion).
    let mut callee_map: std::collections::HashMap<DefId, AirFunction> =
        std::collections::HashMap::new();
    callee_map.insert(DefId(2300), g_companion);
    let mut replay_map: std::collections::HashMap<DefId, AirFunction> =
        std::collections::HashMap::new();
    replay_map.insert(g_id, g_primal.clone());
    let grads = evaluate_companion(
        &f_companion,
        &[z_data.to_vec()],
        1.0,
        N,
        &callee_map,
        &replay_map,
    );
    assert_eq!(grads.len(), 1, "should have 1 gradient (z)");

    let dz = &grads[0];
    let n = N as f64;
    for (i, &dz_value) in dz.iter().enumerate().take(N) {
        let fd = fd_chained_z(&z_data, i, n);
        assert!(
            (dz_value - fd).abs() <= FD_TOLERANCE,
            "chained-call dz_compiler[{i}]: compiler={dz_value}, FD={fd}"
        );
    }
}

#[test]
fn shared_callee_oracle() {
    // f(a,b) = Mean(Add(g(a,b), g(a,b))) where g(a,b) = a + b
    // Effective: f(a,b) = Mean(2*(a+b)), df/da = df/db = 2/N
    // Two calls to g accumulate gradients in the backward pass.
    let (mut types, tensor_ty) = setup_tensor();
    let (_scalar_types, scalar_ty) = setup_scalar();
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);

    let g_id = DefId(2400);
    let f_id = DefId(2401);

    let g_fn = make_two_param_callee(g_id, tensor_ty);

    // f(a,b): call g(a,b) twice, add the results, take mean
    let f_params = vec![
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
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        },
    ];
    let f_body = AirBlock::new(
        vec![
            // call1: g(a, b)
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Call {
                    callee: g_id,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            // call2: g(a, b) — same callee, shared
            AirBinding {
                value: AirValueId(3),
                expr: AirExpr::Call {
                    callee: g_id,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            // Outer add
            AirBinding {
                value: AirValueId(4),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(2), AirValueId(3)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            // Mean
            AirBinding {
                value: AirValueId(5),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mean,
                    args: vec![AirValueId(4)],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(5)),
        make_span(),
    );
    let f_fn = AirFunction {
        id: AirFunctionId(1),
        source: f_id,
        name: Symbol(33),
        params: f_params,
        body: f_body,
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let air_program = AirProgram {
        functions: vec![g_fn, f_fn],
    };

    // Bottom-up companion generation.
    let mut names = AirNameAllocator::new();
    let mut callee_companions: FxHashMap<DefId, CalleeCompanionInfo> = FxHashMap::default();

    let g_primal = &air_program.functions[0];
    let g_companion = transform_reverse_ad(
        g_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2500),
        Symbol(500),
        &callee_companions,
    )
    .expect("g companion");

    callee_companions.insert(
        g_id,
        CalleeCompanionInfo {
            companion_def_id: DefId(2500),
            func_sig_ret: g_companion.return_ty,
            param_count: g_primal.params.len(),
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    );

    let f_primal = &air_program.functions[1];
    let f_companion = transform_reverse_ad(
        f_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2501),
        Symbol(501),
        &callee_companions,
    )
    .expect("f companion");

    let companion_program = AirProgram {
        functions: vec![g_companion.clone(), f_companion.clone()],
    };
    validate_program(&companion_program).expect("companions should pass AIR validation");
    to_mir_program(&companion_program, &AirToMirContext::new())
        .expect("companions should re-lower to MIR");

    // Concrete inputs.
    let a_data: [f64; N] = [1.0, 2.0, 3.0, 4.0, 5.0];
    let b_data: [f64; N] = [0.5, 1.5, 2.5, 3.5, 4.5];

    // Evaluate companion.
    let mut callee_map: std::collections::HashMap<DefId, AirFunction> =
        std::collections::HashMap::new();
    callee_map.insert(DefId(2500), g_companion);
    let mut replay_map: std::collections::HashMap<DefId, AirFunction> =
        std::collections::HashMap::new();
    replay_map.insert(g_id, g_primal.clone());
    let grads = evaluate_companion(
        &f_companion,
        &[a_data.to_vec(), b_data.to_vec()],
        1.0,
        N,
        &callee_map,
        &replay_map,
    );
    assert_eq!(grads.len(), 2, "should have 2 gradients (a, b)");

    let dx = &grads[0];
    let dw = &grads[1];
    let n = N as f64;
    for i in 0..N {
        let fd = fd_shared_a(&a_data, &b_data, i, n);
        assert!(
            (dx[i] - fd).abs() <= FD_TOLERANCE,
            "shared-callee dx_compiler[{i}]: compiler={}, FD={fd}",
            dx[i]
        );
        let fd = fd_shared_b(&a_data, &b_data, i, n);
        assert!(
            (dw[i] - fd).abs() <= FD_TOLERANCE,
            "shared-callee dw_compiler[{i}]: compiler={}, FD={fd}",
            dw[i]
        );
    }
}

// ── DIAGNOSTIC Unit 1: post-LN composition gradient non-zero check ──────
//
/// Verify that gradient flows through LN → Sub → Mul → Mean chain.
/// This mimics the BERT loss computation (without `MatMul`, Softmax, or GELU)
/// and checks that the gradient for the LN input is non-zero.
///
/// Hand-5 diagnostic: if this test passes but BERT fails, the issue is
/// in Softmax, GELU, or `MatMul` composition, not in LN+loss chain.
#[test]
fn diagnostic_ln_sub_mul_mean_gradient_nonzero() {
    let (mut types, tensor_ty) = setup_tensor(); // tensor<f32,[5]>
    let (_, scalar_ty) = setup_scalar();
    types.tuple(vec![tensor_ty, tensor_ty]);

    let x_data: Vec<f64> = vec![-2.0, -1.0, 0.5, 2.0, 3.0];
    let target_data: Vec<f64> = vec![1.0, 0.5, 0.0, 0.8, 0.2];
    let epsilon = 1e-5_f64;

    // Primal: media(layernorm(x, 0, eps).subtrahe(target).multiplica(...).media())
    //   v0 = param x
    //   v1 = param target
    //   v2 = LayerNorm(axis=0, eps)(v0)
    //   v3 = Sub(v2, v1)
    //   v4 = Mul(v3, v3)
    //   v5 = Mean(v4)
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
                        op: AirTensorOp::LayerNorm {
                            axis: 0,
                            epsilon_bits: epsilon.to_bits(),
                            has_gamma: false,
                            has_beta: false,
                        },
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sub,
                        args: vec![AirValueId(2), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(3), AirValueId(3)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(5)),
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
        DefId(9999),
        Symbol(9999),
        &FxHashMap::default(),
    )
    .expect("LN→Sub→Mul→Mean companion should succeed");

    // Validate and lower.
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new()).expect("companion should lower to MIR");

    // Check companion structure: should have 0 zero-fill params.
    // Companion params: x, target, residual, upstream = 4.
    assert_eq!(companion.params.len(), 4, "companion should have 4");

    // Check that the companion body does NOT contain zero-fill for x or target.
    // Zero-fill is: Literal(Float(0.0)) followed by Fill(param, _).
    let _body_has_zero_literal = companion
        .body
        .bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(f)) if *f == 0.0));
    // Zero literal IS expected from Mean VJP (Div by N) and other places.
    // The key check: all params should have non-zero cotangents.
    // We verify this by evaluating the companion.

    // Execute companion through value interpreter.
    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), target_data.clone()],
        1.0,
        N, // upstream = 1.0
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "should have 2 gradients (x, target)");
    let dx = &grads[0];
    let dt = &grads[1];

    // Compute analytical gradient for x by hand.
    // loss = mean((ln(x) - t)^2)
    // dloss/dx[i] = 2 * (ln(x)[i] - t[i]) / N * d(ln(x))[i]/dx[i]
    // d(ln(x))[i]/dx[i] = ... LayerNorm derivative ...
    // For diagnostic purposes, we just check that dx is NOT all zeros.
    let dx_abs_sum: f64 = dx.iter().map(|&v| v.abs()).sum();
    eprintln!("DIAG_HAND5: LN→Sub→Mul→Mean dx_abs_sum = {dx_abs_sum:.8}");
    assert!(
        dx_abs_sum > 1e-10,
        "dx gradient should be non-zero (got abs_sum={dx_abs_sum:.2e}) — LN→Sub→Mul→Mean chain produces gradient"
    );

    // dt should also be non-zero (Neg of dx).
    let dt_abs_sum: f64 = dt.iter().map(|&v| v.abs()).sum();
    eprintln!("DIAG_HAND5: LN→Sub→Mul→Mean dt_abs_sum = {dt_abs_sum:.8}");
    assert!(
        dt_abs_sum > 1e-10,
        "dt gradient should be non-zero (got abs_sum={dt_abs_sum:.2e})"
    );
}

// ── CruxEntropia (cross-entropy loss) VJP test ─────────────────────────

/// `CruxEntropia` VJP: `crux_entropia(logits, targets)` with rank-2
/// logits `[B, C]` and targets `[B, C]` (B = 4, C = 3).
///
/// The ruled logits VJP is upstream * (softmax - targets) / B. Normalized
/// target rows also admit an independent finite-difference check of the loss.
#[test]
fn crux_entropia_vjp_matches_forward_finite_differences() {
    use radix_types::IndexExpr;

    // ── Setup: rank-2 tensor<f32, [4, 3]> ─────────────────────────
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim4, dim3]));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    // The per-row type `SumAxis(axis = 1)` produces; the type setup interns
    // it before the immutable transform runs.
    let _reduced_ty = types.tensor_with_shape(f32_id, dim4);
    let scalar_ty = f32_id;
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);

    // ── Primal: crux_entropia(logits, targets) ──────────────────
    let targets = AirValueId(1);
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
                value: targets,
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::CrossEntropy,
                    args: vec![AirValueId(0), targets],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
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
        DefId(300),
        Symbol(100),
        &FxHashMap::default(),
    )
    .expect("CruxEntropia VJP transform should succeed");

    let air_program = AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("CruxEntropia companion should pass AIR validation");
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("CruxEntropia companion should re-lower to MIR without errors");

    // The VJP no longer needs a class reduction or epsilon literal.
    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];
    assert!(!vjp_bindings.iter().any(|binding| matches!(
        binding.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::SumAxis { .. } | AirTensorOp::Sum,
            ..
        }
    )));
    assert!(!vjp_bindings.iter().any(
        |binding| matches!(&binding.expr, AirExpr::Literal(AirLiteral::Float(f)) if *f == 1e-7)
    ));

    // ── Rows: masked, unit, non-unit and saturated targets ────────
    let logits = vec![
        0.4, -0.7, 0.1, // masked row
        0.0, 0.5, -1.5, // unit target
        2.0, -1.0, 0.25, // non-unit target
        5.0, -3.0, 0.5, // saturated target
    ];
    let targets = vec![
        0.0, 0.0, 0.0, // masked
        1.0, 0.0, 0.0, // unit
        2.0, 0.5, 0.0, // non-unit
        1.0, 0.0, 0.0, // saturated
    ];
    let upstream = 2.5;
    let grads = crate::reverse_ad_test_support::evaluate_companion_with_rows(
        &companion,
        &[logits.clone(), targets.clone()],
        upstream,
        &[4, 3],
        &FxHashMap::default(),
    );

    for row in 0..4 {
        let x = &logits[row * 3..row * 3 + 3];
        let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = x.iter().map(|v| (v - max).exp()).sum();
        for col in 0..3 {
            let i = row * 3 + col;
            let expected = upstream * ((x[col] - max).exp() / sum - targets[i]) / 4.0;
            assert!(
                (grads[0][i] - expected).abs() < 1e-10,
                "index {i}: {} != {expected}",
                grads[0][i]
            );
            if row == 1 || row == 3 {
                let h = crate::reverse_ad_test_support::FD_STEP;
                let mut plus = logits.clone();
                let mut minus = logits.clone();
                plus[i] += h;
                minus[i] -= h;
                let numeric = upstream
                    * (crate::reverse_ad_test_support::cross_entropy_rows(&plus, &targets, 3)
                        - crate::reverse_ad_test_support::cross_entropy_rows(&minus, &targets, 3))
                    / (2.0 * h);
                assert!(
                    (grads[0][i] - numeric).abs() < crate::reverse_ad_test_support::FD_TOLERANCE
                );
            }
        }
    }
    assert!(
        grads[1].iter().all(|&x| x == 0.0),
        "targets are constants: their gradient is a zero fill"
    );
}

/// Rank-one VJP uses one batch row and does not reduce the class axis.
#[test]
fn crux_entropia_vjp_rank_one_matches_forward_finite_differences() {
    use radix_types::IndexExpr;

    // ── Setup: rank-1 tensor<f32, [3]> ────────────────────────────
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let shape_3 = types.intern_index(IndexExpr::Tuple(vec![dim3]));
    let tensor_ty = types.tensor_with_shape(f32_id, shape_3);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);
    types.tuple(vec![tensor_ty]);

    // ── Primal: crux_entropia(logits, targets) ──────────────────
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
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::CrossEntropy,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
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
        DefId(300),
        Symbol(100),
        &FxHashMap::default(),
    )
    .expect("rank-1 CruxEntropia VJP: transform should succeed");

    validate_program(&AirProgram {
        functions: vec![companion.clone()],
    })
    .expect("rank-1 CruxEntropia companion should pass AIR validation");
    to_mir_program(
        &AirProgram {
            functions: vec![companion.clone()],
        },
        &AirToMirContext::new(),
    )
    .expect("rank-1 CruxEntropia companion should re-lower to MIR");

    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];
    assert!(!vjp_bindings.iter().any(|binding| matches!(
        binding.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Sum | AirTensorOp::SumAxis { .. },
            ..
        }
    )));

    let extreme = evaluate_companion(
        &companion,
        &[vec![1000.0, -1000.0, 0.0], vec![0.0, 1.0, 0.0]],
        1.0,
        3,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(extreme[0], [1.0, -1.0, 0.0]);

    // ── Independent forward finite differences, non-unit upstream ──
    let upstream = 1.7;
    for targets in [vec![1.0, 0.0, 0.0], vec![0.0, 0.0, 0.0]] {
        let logits = vec![2.0, 1.0, 0.0];
        let grads = evaluate_companion(
            &companion,
            &[logits.clone(), targets.clone()],
            upstream,
            3,
            &std::collections::HashMap::new(),
            &std::collections::HashMap::new(),
        );
        assert_eq!(grads.len(), 2, "should have 2 gradients (logits, targets)");
        let sum: f64 = logits.iter().map(|v| (v - 2.0_f64).exp()).sum();
        for i in 0..logits.len() {
            let expected = upstream * ((logits[i] - 2.0_f64).exp() / sum - targets[i]);
            assert!((grads[0][i] - expected).abs() < 1e-10);
            if targets[0] == 1.0 {
                let h = crate::reverse_ad_test_support::FD_STEP;
                let mut plus = logits.clone();
                let mut minus = logits.clone();
                plus[i] += h;
                minus[i] -= h;
                let numeric = upstream
                    * (crate::reverse_ad_test_support::cross_entropy_rows(&plus, &targets, 3)
                        - crate::reverse_ad_test_support::cross_entropy_rows(&minus, &targets, 3))
                    / (2.0 * h);
                assert!(
                    (grads[0][i] - numeric).abs() < crate::reverse_ad_test_support::FD_TOLERANCE
                );
            }
        }
        assert!(grads[1].iter().all(|&x| x == 0.0));
    }
}
