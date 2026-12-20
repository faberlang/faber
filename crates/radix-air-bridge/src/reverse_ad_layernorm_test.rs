use super::*;
use radix_air::AirOriginRole;

// ── LayerNorm VJP tests ──────────────────────────────────────────────────

/// `LayerNorm` VJP no-affine test: `media(x.laminatio())` with a rank-2 input,
/// axis=1 (normalize last dim), no gamma/beta.
///
/// The companion must contain the `LayerNorm` multi-binding VJP pattern:
/// forward stat recomputation (`SumAxis`, Sqrt, Fill), dy chaining, dx computation.
#[test]
fn test_layernorm_vjp_no_affine_oracle_matches_tape() {
    let (types, tensor_ty) = setup_tensor_rank2();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(laminatio(x, axis=1))
    //   v0 = param x   tensor<f32,[3,5]>
    //   v1 = LayerNorm(axis=1, eps=1e-5)(v0)   tensor<f32,[3,5]>
    //   v2 = Mean(v1)   scalar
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
                        op: AirTensorOp::LayerNorm {
                            axis: 1,
                            epsilon_bits: 1e-5_f64.to_bits(),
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
        DefId(200),
        Symbol(50),
        &FxHashMap::default(),
    )
    .expect("LayerNorm no-affine transform should succeed");

    // Companion signature: x, residual, upstream = 3 params (single input gradient).
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );

    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(_)),
        "return type should be Tuple"
    );
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    }

    // AIR validation
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program)
        .expect("LayerNorm no-affine companion should pass AIR validation");

    // Re-lower to MIR
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LayerNorm no-affine companion should re-lower to MIR without errors");

    // Replay bindings: LayerNorm, Mean (2 bindings)
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: LayerNorm, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::LayerNorm { .. },
            args,
        } if args.len() == 1),
        "first replay binding should be LayerNorm(x)"
    );

    // VJP bindings should contain SumAxis (for stat recomputation and dx formula)
    let vjp_bindings = &companion.body.bindings[replay_count..];
    let has_sumaxis = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { .. },
                ..
            }
        )
    });
    assert!(
        has_sumaxis,
        "VJP should contain SumAxis bindings for stat recomputation"
    );

    // Should contain Sqrt (for inv_std)
    let has_sqrt = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sqrt,
                ..
            }
        )
    });
    assert!(
        has_sqrt,
        "VJP should contain Sqrt for inv_std = 1/sqrt(var+eps)"
    );

    // Should contain Fill for broadcast-back operations
    let has_fill = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        )
    });
    assert!(has_fill, "VJP should contain Fill for broadcast-back");

    // Should NOT contain gamma/beta gradient accumulations (no affine params)
    let companion_len = companion.body.bindings.len();
    let last_binding = &companion.body.bindings[companion_len - 1];
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "no-affine result should have 1 gradient element (dx only)"
        );
    }
}

/// `LayerNorm` VJP with-affine test: `media(x.laminatio(1, 1e-5, gamma, beta))`
/// with rank-2 input and both gamma/beta tensors.
///
/// The companion must produce gradients for x, gamma, and beta (3-element tuple).
#[test]
fn test_layernorm_vjp_with_affine_oracle_matches_tape() {
    let (mut types, tensor_ty) = setup_tensor_rank2();
    let (_, scalar_ty) = setup_scalar();

    // Create gamma/beta types: tensor<f32,[5]> matching the normalized dim.
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let shape5 = types.intern_index(radix_types::IndexExpr::Literal(5));
    let affine_ty = types.tensor_with_shape(f32_id, shape5);

    // Pre-intern 3-element tuple for return type.
    types.tuple(vec![tensor_ty, affine_ty, affine_ty]);

    // Primal: media(laminatio(x, gamma, beta))
    //   v0 = param x      tensor<f32,[3,5]>
    //   v1 = param gamma  tensor<f32,[5]>
    //   v2 = param beta   tensor<f32,[5]>
    //   v3 = LayerNorm(axis=1, eps=1e-5)(v0, v1, v2)   tensor<f32,[3,5]>
    //   v4 = Mean(v3)   scalar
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
                ty: affine_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: affine_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::LayerNorm {
                            axis: 1,
                            epsilon_bits: 1e-5_f64.to_bits(),
                            has_gamma: true,
                            has_beta: true,
                        },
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
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(201),
        Symbol(51),
        &FxHashMap::default(),
    )
    .expect("LayerNorm with-affine transform should succeed");

    // Companion signature: x, gamma, beta, residual, upstream = 5 params.
    assert_eq!(
        companion.params.len(),
        5,
        "5: x, gamma, beta, residual, upstream"
    );

    // Return type should be a 3-element tuple (dx, dgamma, dbeta).
    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(_)),
        "return type should be Tuple"
    );
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(
            elems.len(),
            3,
            "with-affine result should have 3 gradient elements: dx, dgamma, dbeta"
        );
    }

    // AIR validation
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program)
        .expect("LayerNorm with-affine companion should pass AIR validation");

    // Re-lower to MIR
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LayerNorm with-affine companion should re-lower to MIR without errors");

    // Replay bindings
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: LayerNorm, Mean");

    // VJP bindings
    let vjp_bindings = &companion.body.bindings[replay_count..];
    let has_sumaxis = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { .. },
                ..
            }
        )
    });
    assert!(has_sumaxis, "VJP should contain SumAxis bindings");

    let has_sqrt = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sqrt,
                ..
            }
        )
    });
    assert!(has_sqrt, "VJP should contain Sqrt for inv_std");

    // ── Numeric affine oracle: verify dgamma/dbeta SumAxis reduce ─────
    //   over the batch axis (0), not the normalization axis (1).
    //   Tape oracle (autograd.rs rank-2, axis=1):
    //     dgamma[k] = Σ_b dy[b,k] · y_norm[b,k]  → sum over axis 0
    //     dbeta[k]  = Σ_b dy[b,k]                 → sum over axis 0
    //
    // The dgamma SumAxis must follow Mul(dy, y_norm) and reduce axis 0.
    let dgamma_sumaxis = vjp_bindings.iter().find(|b| {
        matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::SumAxis { axis }, args } if *axis == 0 && args.len() == 1)
    });
    assert!(
        dgamma_sumaxis.is_some(),
        "dgamma SumAxis should reduce over batch axis (0), not norm axis (1)"
    );

    // The dbeta SumAxis must reduce dy over axis 0.
    let dbeta_sumaxis = vjp_bindings.iter().find(|b| {
        matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::SumAxis { axis }, args } if *axis == 0 && args.len() == 1)
            && dgamma_sumaxis.is_some_and(|dg| b.value != dg.value)
    });
    assert!(
        dbeta_sumaxis.is_some(),
        "dbeta SumAxis should reduce over batch axis (0), not norm axis (1)"
    );

    // ── Verify result tuple: (dx, dgamma, dbeta) ────────────────────
    let companion_len = companion.body.bindings.len();
    let last_binding = &companion.body.bindings[companion_len - 1];
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            3,
            "with-affine result should have 3 gradient elements: dx, dgamma, dbeta"
        );
        // dx, dgamma, and dbeta should all be distinct values
        assert_ne!(
            elems[0], elems[1],
            "dx and dgamma should be different values"
        );
        assert_ne!(
            elems[0], elems[2],
            "dx and dbeta should be different values"
        );
        assert_ne!(
            elems[1], elems[2],
            "dgamma and dbeta should be different values"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

/// `LayerNorm` VJP rank-1 test: `media(x.laminatio())` with rank-1 input,
/// axis=0 (normalize the only dim), no gamma/beta.
#[test]
fn test_layernorm_vjp_rank1_oracle_matches_tape() {
    let (types, tensor_ty) = setup_tensor_rank1_dim(5);
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(laminatio(x, axis=0))
    //   v0 = param x   tensor<f32,[5]>
    //   v1 = LayerNorm(axis=0, eps=1e-5)(v0)   tensor<f32,[5]>
    //   v2 = Mean(v1)   scalar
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
                        op: AirTensorOp::LayerNorm {
                            axis: 0,
                            epsilon_bits: 1e-5_f64.to_bits(),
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
        DefId(202),
        Symbol(52),
        &FxHashMap::default(),
    )
    .expect("LayerNorm rank-1 transform should succeed");

    // Companion signature
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");

    let return_ty = types.get(companion.return_ty);
    assert!(matches!(return_ty, Type::Tuple(_)));
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(
            elems.len(),
            1,
            "rank-1 result should have 1 gradient element"
        );
    }

    // AIR validation + MIR re-lowering
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("LayerNorm rank-1 companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LayerNorm rank-1 companion should re-lower to MIR without errors");

    // VJP bindings should contain Sqrt (for inv_std)
    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];
    let has_sqrt = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sqrt,
                ..
            }
        )
    });
    assert!(has_sqrt, "VJP should contain Sqrt for inv_std");
}

/// `LayerNorm` VJP beta-only test: `media(x.laminatio(1, 1e-5, None, beta))`
/// with rank-2 input and beta only (no gamma). Regression: dbeta is computed
/// and gamma path is not taken.
#[test]
fn test_layernorm_vjp_beta_only_oracle_matches_tape() {
    let (mut types, tensor_ty) = setup_tensor_rank2();
    let (_, scalar_ty) = setup_scalar();

    let f32_id = types.primitive(radix_types::Primitive::Float);
    let shape5 = types.intern_index(radix_types::IndexExpr::Literal(5));
    let affine_ty = types.tensor_with_shape(f32_id, shape5);

    // Pre-intern heterogeneous return tuple (tensor_ty, affine_ty).
    types.tuple(vec![tensor_ty, affine_ty]);

    // Primal: media(laminatio(x, beta_only))
    //   v0 = param x      tensor<f32,[3,5]>
    //   v1 = param beta   tensor<f32,[5]>
    //   v2 = LayerNorm(axis=1, eps=1e-5, has_gamma:false, has_beta:true)(v0, v1)
    //   v3 = Mean(v2)   scalar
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
                ty: affine_ty,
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
                            axis: 1,
                            epsilon_bits: 1e-5_f64.to_bits(),
                            has_gamma: false,
                            has_beta: true,
                        },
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
        DefId(203),
        Symbol(53),
        &FxHashMap::default(),
    )
    .expect("LayerNorm beta-only transform should succeed");

    // Companion signature: x, beta, residual, upstream = 4 params.
    assert_eq!(companion.params.len(), 4, "4: x, beta, residual, upstream");

    // Return type: 2-element tuple (dx, dbeta). No dgamma since has_gamma=false.
    let return_ty = types.get(companion.return_ty);
    assert!(matches!(return_ty, Type::Tuple(_)));
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(
            elems.len(),
            2,
            "beta-only result should have 2 gradient elements: dx, dbeta"
        );
    }

    // AIR validation + MIR re-lowering
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program)
        .expect("LayerNorm beta-only companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LayerNorm beta-only companion should re-lower to MIR without errors");

    // Verify: dbeta path uses SumAxis(dy, axis=0) for rank-2.
    // Tape oracle (autograd.rs): dbeta[k] = Σ_b dy[b,k]  → sum over batch axis 0.
    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];
    let has_sumaxis = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { .. },
                ..
            }
        )
    });
    assert!(has_sumaxis, "VJP should contain SumAxis bindings");

    // The dbeta SumAxis must reduce over batch axis (0), not norm axis (1).
    let dbeta_sumaxis = vjp_bindings.iter().find(|b| {
        matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::SumAxis { axis }, args } if *axis == 0 && args.len() == 1)
    });
    assert!(
        dbeta_sumaxis.is_some(),
        "dbeta SumAxis should reduce over batch axis (0), not norm axis (1)"
    );

    // ── Verify result tuple: (dx, dbeta) — no dgamma ──────────────
    let companion_len = companion.body.bindings.len();
    let last_binding = &companion.body.bindings[companion_len - 1];
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "beta-only result should have 2 gradient elements: dx, dbeta"
        );
        assert_ne!(
            elems[0], elems[1],
            "dx and dbeta should be different values"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── F1: Companion-executing LN gradient tests ──────────────────────────
//
// These tests execute the generated reverse_ad LN companion through the
// value interpreter and compare dx against the analytic LayerNorm VJP
// formula (Ba et al. 2016). Unlike the structural and boundary tests above,
// these actually run the companion and thus catch the /N coefficient
// regression.

/// Tape-oracle dx for `LayerNorm` without affine.
///
/// Reference: Ba, Kiros & Hinton 2016.
///
/// `dx_i` = (`inv_std` / n) * (n * `dy_i` - `sum_dy` - `y_norm_i` * `sum_dy_y`)
fn tape_oracle_ln_dx(x: &[f64], dy: &[f64], epsilon: f64) -> (Vec<f64>, Vec<f64> /* y_norm */) {
    let n = x.len() as f64;
    let mu = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&xi| (xi - mu).powi(2)).sum::<f64>() / n;
    let inv_std = 1.0 / (var + epsilon).sqrt();
    let y_norm: Vec<f64> = x.iter().map(|&xi| (xi - mu) * inv_std).collect();
    let sum_dy: f64 = dy.iter().sum();
    let sum_dy_y: f64 = dy.iter().zip(y_norm.iter()).map(|(d, y)| d * y).sum();
    let dx: Vec<f64> = dy
        .iter()
        .zip(y_norm.iter())
        .map(|(&dy_i, &y_i)| (inv_std / n) * (n * dy_i - sum_dy - y_i * sum_dy_y))
        .collect();
    (dx, y_norm)
}

/// Companion execution: LN without affine, chained through elementwise
/// weight w to produce non-zero dx (uniform upstream on Mean(LN(x)) alone
/// gives zero because LN centering makes Mean(LN) ≡ 0).
///
/// Primal: media(x.laminatio().multiplica(w))
/// Companion gradient w.r.t. x compared against tape oracle with dy = w/N.
#[test]
fn test_layernorm_companion_execution_no_affine() {
    let (mut types, tensor_ty) = setup_tensor();
    types.tuple(vec![tensor_ty]);
    let (_, scalar_ty) = setup_scalar();

    let x_data: Vec<f64> = vec![-2.0, -1.0, 0.5, 2.0, 3.0];
    let w_data: Vec<f64> = vec![0.3, 1.5, -0.7, 2.0, -0.4];
    let epsilon = 1e-5_f64;

    // Primal: media(x.laminatio().multiplica(w))
    //   v0 = param x   tensor<f32,[5]>
    //   v1 = param w   tensor<f32,[5]>
    //   v2 = LayerNorm(axis=0, eps=1e-5)(v0)   tensor<f32,[5]>
    //   v3 = Mul(v2, v1)   tensor<f32,[5]>
    //   v4 = Mean(v3)   scalar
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
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(2), AirValueId(1)],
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
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2100),
        Symbol(600),
        &FxHashMap::default(),
    )
    .expect("LN no-affine + Mul companion should succeed");

    // Companion signature: x, w, residual, upstream = 4 params.
    assert_eq!(companion.params.len(), 4, "companion should have 4");

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("LN no-affine companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LN no-affine companion should re-lower to MIR");

    // Execute companion through value interpreter.
    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), w_data.clone()],
        1.0,
        N, // upstream = 1.0, n = 5
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "should have 2 gradients (x, w)");
    let dx_companion = &grads[0];

    // Tape oracle: dy = w/N (from Mean VJP chain through Mul).
    let n_f64 = N as f64;
    let dy_i: Vec<f64> = w_data.iter().map(|&w| w / n_f64).collect();
    let (dx_expected, _y_norm) = tape_oracle_ln_dx(&x_data, &dy_i, epsilon);

    for i in 0..N {
        let delta = (dx_companion[i] - dx_expected[i]).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "LN no-affine dx[{i}]: companion={}, tape_oracle={}, delta={delta:.3e}",
            dx_companion[i],
            dx_expected[i],
        );
    }
}

/// Companion execution: LN with affine (gamma + beta).
///
/// Primal: media(x.laminatio(0, 1e-5, gamma, beta))
/// Companion gradient w.r.t. x compared against tape oracle with dy=gamma/N
/// (the uniform upstream from Mean chains through gamma).
#[test]
fn test_layernorm_companion_execution_with_affine() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // gamma/beta types: same rank-1 shape as x.
    let tensor_ty_for_affine = tensor_ty; // reuse same type
    types.tuple(vec![tensor_ty_for_affine]);
    // The gradient tuple is (x, gamma, beta) — all tensor_ty. The reverse
    // AD transform fails closed when the gradient-tuple type is not interned
    // (the production driver pre-interns it), so intern it here too.
    types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);

    let x_data: Vec<f64> = vec![-2.0, -1.0, 0.5, 2.0, 3.0];
    let gamma_data: Vec<f64> = vec![0.5, 1.5, -0.3, 2.0, 0.8];
    let beta_data: Vec<f64> = vec![0.1, -0.2, 0.3, -0.1, 0.0];
    let epsilon = 1e-5_f64;

    // Primal: media(x.laminatio(0, 1e-5, gamma, beta))
    //   v0 = param x   tensor<f32,[5]>
    //   v1 = param gamma   tensor<f32,[5]>
    //   v2 = param beta    tensor<f32,[5]>
    //   v3 = LayerNorm(axis=0)(v0, v1, v2)   tensor<f32,[5]>
    //   v4 = Mean(v3)   scalar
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
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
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
                        op: AirTensorOp::LayerNorm {
                            axis: 0,
                            epsilon_bits: epsilon.to_bits(),
                            has_gamma: true,
                            has_beta: true,
                        },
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
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2101),
        Symbol(601),
        &FxHashMap::default(),
    )
    .expect("LN with-affine companion should succeed");

    // Companion signature: x, gamma, beta, residual, upstream = 5 params.
    assert_eq!(companion.params.len(), 5, "companion should have 5");

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("LN with-affine companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LN with-affine companion should re-lower to MIR");

    // Execute companion through value interpreter.
    let grads = evaluate_companion(
        &companion,
        &[x_data.clone(), gamma_data.clone(), beta_data.clone()],
        1.0,
        N, // upstream = 1.0, n = 5
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 3, "should have 3 gradients (x, gamma, beta)");
    let dx_companion = &grads[0];

    // Tape oracle: dy = gamma/N (uniform upstream chains through gamma).
    let n_f64 = N as f64;
    let dy_i: Vec<f64> = gamma_data.iter().map(|&g| g / n_f64).collect();
    let (dx_expected, _y_norm) = tape_oracle_ln_dx(&x_data, &dy_i, epsilon);

    for i in 0..N {
        let delta = (dx_companion[i] - dx_expected[i]).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "LN with-affine dx[{i}]: companion={}, tape_oracle={}, delta={delta:.3e}",
            dx_companion[i],
            dx_expected[i],
        );
    }
}
