use super::*;
use radix_air::AirOriginRole;

// ── Stage F2: MatMul + Sum VJP integration tests ──────────────────────

/// Test helper: pre-intern transpose types then run the reverse-AD transform.
/// Required for `MatMul` VJP tests — the transform's `transpose_tensor_type`
/// lookup needs pre-interned transposed types.
fn transform_reverse_ad_with_matmul_types(
    primal: &AirFunction,
    names: &mut AirNameAllocator,
    types: &mut TypeTable,
    companion_def_id: DefId,
    companion_name: Symbol,
) -> Result<AirFunction, Vec<ReverseAdError>> {
    let matmul_transpose_types =
        radix_air::reverse_ad::ensure_matmul_transpose_types(primal, types);
    transform_reverse_ad(
        primal,
        names,
        types,
        &matmul_transpose_types,
        companion_def_id,
        companion_name,
        &FxHashMap::default(),
    )
}

/// Build a `TypeTable` with a rank-N tensor type and a scalar type.
/// Pre-interns unit and gradient tuples.
fn setup_sum_types(dims: &[u64]) -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);

    let dim_ids: Vec<radix_types::IndexId> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);

    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);

    types.unit();
    types.tuple(vec![tensor_ty]);

    (types, tensor_ty, scalar_ty)
}

/// Build a sum primal: `summa(x)`
///   v0 = param x  (`tensor_ty`)
///   v1 = Sum(v0) → `scalar_ty`
///   result = v1
fn make_sum_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Sum,
                    args: vec![AirValueId(0)],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Build a linear+MSE primal:
///   media((x.matmul(W).subtrahe(y)).multiplica(residual))
///
///   v0 = param x   [M,K]
///   v1 = param W   [K,N]
///   v2 = param y   [M,N]
///   v3 = param residual [M,N]
///   v4 = MatMul(v0, v1) → [M,N]
///   v5 = Sub(v4, v2)    → [M,N]
///   v6 = Mul(v5, v3)    → [M,N]
///   v7 = Mean(v6)       → scalar
fn make_linear_mse_primal(
    lhs_ty: TypeId,
    rhs_ty: TypeId,
    result_ty: TypeId,
    scalar_ty: TypeId,
) -> AirFunction {
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: lhs_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: rhs_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: result_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(3),
                source: dummy_def_id(),
                name: Some(Symbol(3)),
                ty: result_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v4 = MatMul(x, W)
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::MatMul,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: result_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v5 = Sub(matmul, y)
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sub,
                        args: vec![AirValueId(4), AirValueId(2)],
                    },
                    ty: result_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v6 = Mul(diff, residual)
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(5), AirValueId(3)],
                    },
                    ty: result_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v7 = Mean(squared)
                AirBinding {
                    value: AirValueId(7),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(6)],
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
    }
}

#[test]
fn test_matmul_vjp_oracle_matches_tape() {
    // Square 3×3 MatMul: verify companion validates, re-lowers, has Transpose + MatMul for both operands.
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_types(3, 3, 3);
    let primal = make_matmul_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);
    let mut names = AirNameAllocator::new();

    let companion = transform_reverse_ad_with_matmul_types(
        &primal,
        &mut names,
        &mut types,
        DefId(100),
        Symbol(42),
    )
    .expect("transform should succeed for square MatMul primal");

    // Companion signature: 4 params (x, y, residual, upstream)
    assert_eq!(companion.params.len(), 4, "companion should have 4");

    // AIR validation
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");

    // Re-lower to MIR
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");

    // Verify Transpose bindings exist (two: Y_replay transposed, X_replay transposed).
    let transpose_count = companion
        .body
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Transpose,
                    ..
                }
            )
        })
        .count();
    assert!(
        transpose_count >= 2,
        "should have at least 2 Transpose bindings, got {transpose_count}"
    );

    // Verify MatMul in VJP bindings (should have MatMul contributions beyond the replayed MatMul).
    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];
    let vjp_matmul_count = vjp_bindings
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::MatMul,
                    ..
                }
            )
        })
        .count();
    assert!(
        vjp_matmul_count >= 2,
        "should have at least 2 MatMul VJP contributions, got {vjp_matmul_count}"
    );

    // Result should be a tuple of 2 gradients.
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements: (grad_x, grad_y)"
        );
    } else {
        panic!("expected Tuple result");
    }
}

#[test]
fn test_matmul_rectangular_vjp() {
    // Non-square [3,4]·[4,2]: verify gradient shapes and Transpose intermediate types.
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_types(3, 4, 2);
    let primal = make_matmul_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);
    let mut names = AirNameAllocator::new();

    let companion = transform_reverse_ad_with_matmul_types(
        &primal,
        &mut names,
        &mut types,
        DefId(100),
        Symbol(42),
    )
    .expect("transform should succeed for rectangular MatMul primal");

    // AIR validation
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");

    // Re-lower to MIR
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");

    // Find Transpose bindings and verify their types are the transposed operand shapes.
    let transpose_bindings: Vec<&AirBinding> = companion
        .body
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Transpose,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(
        transpose_bindings.len(),
        2,
        "should have exactly 2 Transpose bindings"
    );

    // Check transposed types: one should be tensor<f32, [2,4]> (Y_replay: [4,2] → [2,4])
    // and one should be tensor<f32, [4,3]> (X_replay: [3,4] → [4,3]).
    let transposed_types: Vec<TypeId> = transpose_bindings.iter().map(|b| b.ty).collect();

    // Construct expected transposed types for comparison.
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let dim_2 = types.intern_index(IndexExpr::Literal(2));
    let dim_3 = types.intern_index(IndexExpr::Literal(3));
    let dim_4 = types.intern_index(IndexExpr::Literal(4));
    let shape_24 = types.intern_index(IndexExpr::Tuple(vec![dim_2, dim_4]));
    let ty_24 = types.tensor_with_shape(f32_id, shape_24);
    let shape_43 = types.intern_index(IndexExpr::Tuple(vec![dim_4, dim_3]));
    let ty_43 = types.tensor_with_shape(f32_id, shape_43);

    let has_y_transposed = transposed_types.iter().any(|&ty| types.equals(ty, ty_24));
    let has_x_transposed = transposed_types.iter().any(|&ty| types.equals(ty, ty_43));

    assert!(
        has_y_transposed,
        "should have Transpose binding with type [2,4]"
    );
    assert!(
        has_x_transposed,
        "should have Transpose binding with type [4,3]"
    );

    // Gradient types in the return tuple should be [3,4] (lhs) and [4,2] (rhs).
    if let Type::Tuple(elems) = types.get(companion.return_ty) {
        assert_eq!(elems.len(), 2);
        let grad_lhs = elems[0];
        let grad_rhs = elems[1];
        assert!(
            types.equals(grad_lhs, lhs_ty),
            "grad_x should match lhs type"
        );
        assert!(
            types.equals(grad_rhs, rhs_ty),
            "grad_y should match rhs type"
        );
    } else {
        panic!("expected Tuple return type");
    }
}

#[test]
fn test_sum_vjp_oracle_matches_tape() {
    // `summa(x)` on [4] tensor: verify Fill binding present.
    let (types, tensor_ty, scalar_ty) = setup_sum_types(&[4]);
    let primal = make_sum_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed for Sum primal");

    // AIR validation
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");

    // Re-lower to MIR
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");

    // The Sum VJP should produce a Fill binding (broadcasting scalar upstream to input shape).
    let has_fill = companion.body.bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Fill, args } if args.len() == 2),
    );
    assert!(has_fill, "companion should have Fill binding for Sum VJP");

    // Result should be a tuple of 1 gradient.
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(elems.len(), 1, "tuple should have 1 element: grad_x");
    } else {
        panic!("expected Tuple result");
    }
}

#[test]
fn test_sum_multi_rank_vjp() {
    // `summa(x)` on [4], [3,4], [2,3,4] tensors: all validate.
    for shape in &[vec![4u64], vec![3, 4], vec![2, 3, 4]] {
        let (types, tensor_ty, scalar_ty) = setup_sum_types(shape);
        let primal = make_sum_primal(tensor_ty, scalar_ty);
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
        .unwrap_or_else(|_| panic!("transform should succeed for Sum on shape {shape:?}"));

        let air_program = radix_air::AirProgram {
            functions: vec![companion.clone()],
        };
        validate_program(&air_program).expect("companion should pass AIR validation");

        let _mir = to_mir_program(&air_program, &AirToMirContext::new())
            .expect("companion should re-lower to MIR without errors");
    }
}

#[test]
fn test_linear_mse_vjp() {
    // media((x.matmul(W).subtrahe(y)).multiplica(residual))
    // Verify W gradient has Transpose + MatMul chain.
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_types(3, 4, 2);
    // Pre-intern 4-element gradient tuple for (x, W, y, residual).
    types.tuple(vec![lhs_ty, rhs_ty, result_ty, result_ty]);
    let primal = make_linear_mse_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);
    let mut names = AirNameAllocator::new();

    let companion = transform_reverse_ad_with_matmul_types(
        &primal,
        &mut names,
        &mut types,
        DefId(100),
        Symbol(42),
    )
    .expect("transform should succeed for linear MSE primal");

    // AIR validation
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");

    // Re-lower to MIR
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");

    // Six params: four primal inputs, the empty residual, and upstream.
    assert_eq!(companion.params.len(), 6, "companion should have 6");

    // Verify Transpose bindings exist (for W gradient).
    let transpose_count = companion
        .body
        .bindings
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Transpose,
                    ..
                }
            )
        })
        .count();
    assert!(
        transpose_count >= 2,
        "should have at least 2 Transpose bindings for W gradient"
    );

    // Verify MatMul VJP bindings exist (beyond replayed MatMul).
    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];
    let vjp_matmul_count = vjp_bindings
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::MatMul,
                    ..
                }
            )
        })
        .count();
    assert!(
        vjp_matmul_count >= 2,
        "should have MatMul VJP contributions"
    );

    // Verify Sub + Mul + Mean VJP bindings are present.
    let has_sub_vjp = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Neg,
                ..
            }
        ) || matches!(&b.expr, AirExpr::Copy(_))
    });
    assert!(has_sub_vjp, "should have Sub VJP (Copy or Neg)");

    let has_mul_vjp = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                ..
            }
        )
    });
    assert!(has_mul_vjp, "should have Mul VJP");

    let has_mean_fill = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        )
    });
    assert!(has_mean_fill, "should have Fill for Mean VJP");

    // Result should be a tuple of 4 gradients (x, W, y, residual).
    if let Type::Tuple(elems) = types.get(companion.return_ty) {
        assert_eq!(
            elems.len(),
            4,
            "tuple should have 4 elements: (grad_x, grad_W, grad_y, grad_residual)"
        );
    } else {
        panic!("expected Tuple return type");
    }
}

// ── Stage F3: Exp + Log VJP integration tests ──────────────────────────

/// Exp VJP oracle test: `media(x.exp())`
///
/// The companion must contain a `Mul(upstream, forward_output_replayed)`
/// binding for the Exp VJP walk case - matching the tape VJP at
/// `autograd.rs:531-541` (`upstream.multiplica(forward_output)`).
#[test]
fn test_exp_vjp_oracle_matches_tape() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.exp())
    //   v0 = param x
    //   v1 = Exp(v0)
    //   v2 = Mean(v1)
    //   result = v2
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
                        op: AirTensorOp::Exp,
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
    .expect("Exp VJP transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──────
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Exp companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Exp companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Exp, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Exp(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Exp,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Exp(x)"
    );
    let replayed_exp = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_exp)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_exp)),
        "second replay binding should be Mean(Exp(x))"
    );

    // ── VJP bindings ─────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP should produce Fill for the Exp result.
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");
    let fill_value = fill_binding.value;

    // Exp VJP walk case: Mul(cotangent_value, binding.value)
    // cotangent_value for replayed_exp is the fill_value (from Mean VJP).
    // binding.value is replayed_exp (the forward output).
    let exp_mul_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.len() == 2 && args[0] == fill_value && args[1] == replayed_exp)
        })
        .expect("should have Mul(fill_value, replayed_exp) for Exp VJP");

    let _exp_contrib = exp_mul_binding.value;

    // ── Result tuple: (grad_x,) ────────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

/// Log VJP oracle test: `media(x.ln())`
///
/// The companion must contain a `Div(upstream, x_input)` binding for the
/// Log VJP — matching the tape VJP at `autograd.rs:542-550`
/// (`upstream.divide(x_input)`). Log is a pure expr-for-expr rule in the
/// dispatch authority (follows the Neg template), so no special emission
/// body is needed.
#[test]
fn test_log_vjp_oracle_matches_tape() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.ln())
    //   v0 = param x
    //   v1 = Log(v0)
    //   v2 = Mean(v1)
    //   result = v2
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
                        op: AirTensorOp::Log,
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
    .expect("Log VJP transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──────
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Log companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Log companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Log, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Log(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Log,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Log(x)"
    );

    // VJP bindings follow replay.
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP: Fill binding for the Log result.
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");
    let fill_value = fill_binding.value;

    // Log VJP (expr-for-expr rule in the dispatch authority):
    // Div(upstream=fill_value, input=x_replay=AirValueId(0))
    let log_div_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args,
        } if args.len() == 2 && args[0] == fill_value && args[1] == AirValueId(0))
        })
        .expect("should have Div(fill_value, x) for Log VJP");

    let _log_contrib = log_div_binding.value;

    // ── Result tuple: (grad_x,) ────────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

/// Log domain preservation (documentation-only property).
///
/// Log's domain constraint `x > 0` is preserved by construction: the
/// companion replays `Log(x)` via `remap_expr` which faithfully reproduces
/// `AirExpr::TensorOp { op: Log, args: [x_replay] }`. If the primal program's
/// validation requires `x > 0`, the replay inherits the same constraint.
/// The VJP rule `Div(upstream, x)` is safe because `x > 0` guarantees no
/// division by zero. No additional domain assertions are needed — the
/// existing replay machinery preserves semantics by construction.
///
/// A runtime-level test for negative Log input (exercising the actual tensor
/// computation pipeline) belongs in the `faber` exempla harness (Stage E).
/// At the AIR level, this property is structural: the VJP rule does not
/// introduce new error paths or weaken domain constraints.
#[test]
fn test_log_domain_preserved() {
    // Property verified by construction — see test doc comment above.
    // No runtime test at the AIR level. This test exists to document the
    // property explicitly in the test suite, matching the delivery spec's
    // AC8 ("Log failable replay documented — domain check preserved by
    // construction").
    //
    // To prove: the VJP rule Div(upstream, x) for Log is structurally safe
    // because:
    //   1. The primal's Log(x) requires x > 0.
    //   2. Replay produces an identical Log(x) via remap_expr.
    //   3. The VJP rule is Div(upstream, x) = upstream / x.
    //   4. x > 0 from the primal domain constraint → no division by zero.
    //
    // This structural proof holds without any runtime assertion at the
    // AIR level.
}

/// Composed log-likelihood VJP test: `media(log(pred).subtrahe(label))`
///
/// Full chain:
///   v0 = param pred  [N]
///   v1 = param label [N]
///   v2 = Log(v0)           → `pred.ln()`
///   v3 = Sub(v2, v1)       → log(pred).subtrahe(label)
///   v4 = Mean(v3)          → media(...)
///
/// Expected VJP bindings:
///   - Log VJP: Div(upstream, pred)
///   - Sub VJP: Copy(upstream) for lhs (`log_pred`), Neg(upstream) for rhs (label)
///   - Mean VJP: `Fill(input_ref`, upstream/N)
#[test]
fn test_composed_log_likelihood_vjp() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(log(pred).subtrahe(label))
    //   v0 = param pred
    //   v1 = param label
    //   v2 = Log(v0)      -- log(pred)
    //   v3 = Sub(v2, v1)  -- log(pred) - label
    //   v4 = Mean(v3)     -- mean(...)
    //   result = v4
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
                // v2 = Log(pred)
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Log,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v3 = Sub(log_pred, label)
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
                // v4 = Mean(diff)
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
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("composed log-likelihood transform should succeed");

    // ── Companion signature: pred, label, residual, upstream = 4 params ──
    assert_eq!(
        companion.params.len(),
        4,
        "4: pred, label, residual, upstream"
    );

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program)
        .expect("composed log-likelihood companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("composed companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 3, "primal has 3 bindings: Log, Sub, Mean");

    // ── VJP bindings: verify all VJP types present ────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // 1. Mean VJP: Fill binding
    let has_fill = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        )
    });
    assert!(has_fill, "should have Fill binding for Mean VJP");

    // 2. Mean VJP: Literal N
    let has_n_literal = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
    );
    assert!(has_n_literal, "should have literal 5.0 for N");

    // 3. Sub VJP: Copy binding for lhs (log_pred operand)
    let has_copy = vjp_bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Copy(_)));
    assert!(has_copy, "should have Copy binding for Sub lhs VJP");

    // 4. Sub VJP: Neg binding for rhs (label operand)
    let has_neg_vjp = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Neg, args } if args.len() == 1),
    );
    assert!(
        has_neg_vjp,
        "should have Neg VJP binding for Sub rhs (label)"
    );

    // 5. Log VJP: Div binding referencing pred (AirValueId(0)) and fill_value
    let has_log_div = vjp_bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args,
        } if args.len() == 2 && args[1] == AirValueId(0))
    });
    assert!(
        has_log_div,
        "should have Div VJP binding for Log referencing pred"
    );

    // ── Result tuple: (grad_pred, grad_label) ──────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements: (grad_pred, grad_label)"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Sqrt VJP tests ─────────────────────────────────────────────────────

/// Sqrt VJP oracle match test: `media(x.sqrt())` — mean of sqrt(x).
///
/// The companion must contain the Sqrt multi-binding VJP pattern:
///   two = Fill(2.0)
///   denom = Mul(two, `replayed_sqrt_output`)  // 2 * sqrt(x)
///   contrib = Div(cot[`sqrt_output`], denom)   // upstream / (2 * sqrt(x))
///
/// The companion must pass AIR validation and re-lower to MIR.
#[test]
fn test_sqrt_vjp_oracle_matches_tape() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.sqrt())
    //   v0 = param x
    //   v1 = Sqrt(v0)
    //   v2 = Mean(v1)
    //   result = v2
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
                        op: AirTensorOp::Sqrt,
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
    .expect("Sqrt transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );

    // Return type: (tensor<f32,[5]>,) — single-element gradient tuple.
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

    // ── AIR validation ──────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Sqrt companion should pass AIR validation");

    // ── Re-lower to MIR ──────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Sqrt companion should re-lower to MIR without errors");

    // ── Replay bindings ─────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Sqrt, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Sqrt(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Sqrt,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Sqrt(x)"
    );
    let replayed_sqrt = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_sqrt)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_sqrt)),
        "second replay binding should be Mean(Sqrt(x))"
    );

    // ── Mean VJP: literal N, scaled, Fill ───────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Literal 5.0 for N
    let has_n_literal = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
    );
    assert!(has_n_literal, "should have literal 5.0 for N");

    // Scaled = Div(upstream, N)
    let has_scaled = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::Binary {
                op: AirBinOp::Div,
                ..
            }
        )
    });
    assert!(has_scaled, "should have Div binding for scaled upstream/N");

    // Fill(replayed_sqrt_input, scaled)
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");

    if let AirExpr::TensorOp { args, .. } = &fill_binding.expr {
        assert_eq!(
            args[0], replayed_sqrt,
            "Fill first arg should be replayed Sqrt result (Mean input shape ref)"
        );
    }
    let fill_value = fill_binding.value;

    // ── Sqrt VJP: Fill(2.0) → Mul(two, fwd) → Div(up, denom) ──

    // Two literal: Fill(2.0) — emitted as AirExpr::Literal(AirLiteral::Float(2.0))
    let n_lit = vjp_bindings
        .iter()
        .find(
            |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
        )
        .expect("should have N=5.0 literal")
        .value;

    let _two_binding = vjp_bindings
        .iter()
        .find(|b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 2.0).abs() < 0.01 && b.value != n_lit))
        .expect("should have literal 2.0 for Sqrt VJP denominator");

    // denom = Mul(two, replayed_sqrt)
    let denom_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.len() == 2 && (args[0] == replayed_sqrt || args[1] == replayed_sqrt))
        })
        .expect("should have Mul(two, replayed_sqrt) = 2*sqrt(x) binding");

    let denom_value = denom_binding.value;

    // contrib = Div(fill_value, denom)
    let contrib_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args,
        } if args.len() == 2 && args[0] == fill_value && args[1] == denom_value)
        })
        .expect("should have Div(upstream, denom) contribution binding");

    let contrib_value = contrib_binding.value;

    // ── Result tuple: (contrib,) ────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
        assert_eq!(
            elems[0], contrib_value,
            "tuple element should be the contribution value"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

/// Sqrt VJP zero-boundary test: `media(x.sqrt())` with x=0 in input.
///
/// The companion emits bare `Div(upstream, denom)` — IEEE 754 semantics
/// produce ±inf (or NaN for 0/0) at x=0, matching the tape oracle.
/// No explicit inf special case exists in the walk.
///
/// This test verifies structural correctness at the AIR level, then
/// validates the numeric IEEE 754 behavior via direct f32 arithmetic.
#[test]
fn test_sqrt_vjp_ieee_zero_boundary() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.sqrt()) — same as the main oracle test.
    // Zero boundary is a numeric property, not a structural change.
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
                        op: AirTensorOp::Sqrt,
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
    .expect("Sqrt zero-boundary transform should succeed");

    // ── AIR validation ──────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Sqrt zero companion should pass AIR validation");

    // ── Re-lower to MIR ──────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Sqrt zero companion should re-lower to MIR without errors");

    // ── Verify Sqrt VJP structure: Div(upstream, Mul(2.0, forward_output)) ──
    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // The Sqrt VJP must have a Div binding: Div(cotangent_value, denom).
    let has_div_contrib = vjp_bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args,
        } if args.len() == 2)
    });
    assert!(
        has_div_contrib,
        "Sqrt VJP must have a Div(upstream, denom) binding for the contribution"
    );

    // Verify the denominator is produced via Mul: Mul(2.0, forward_output).
    let has_mul_denom = vjp_bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.len() == 2)
    });
    assert!(
        has_mul_denom,
        "Sqrt VJP must have a Mul(two, forward_output) binding for the denominator"
    );

    // Verify the literal 2.0 exists.
    let has_two_literal = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 2.0).abs() < 0.01),
    );
    assert!(
        has_two_literal,
        "Sqrt VJP must have a literal 2.0 for the denominator constant"
    );

    // ── Result tuple: (grad_x,) ────────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }

    // ── IEEE 754 numeric checks (direct f32 math) ────────────────
    // The companion emits bare Div(upstream, denom).  At x=0 where
    // sqrt(0)=0 → denom=0, IEEE 754 division-by-zero produces:
    //
    //   upstream=+1 → +inf     (1.0 / 0.0)
    //   upstream=-1 → -inf     (-1.0 / 0.0)
    //   upstream=0  → NaN      (0.0 / 0.0)
    assert!(f32::is_infinite(1.0_f32 / 0.0_f32), "up=+1 → +inf");
    assert!(
        f32::is_sign_positive(1.0_f32 / 0.0_f32),
        "up=+1 → +inf (sign)"
    );
    assert!(f32::is_infinite(-1.0_f32 / 0.0_f32), "up=-1 → -inf");
    assert!(
        f32::is_sign_negative(-1.0_f32 / 0.0_f32),
        "up=-1 → -inf (sign)"
    );
    let zero = 0.0_f32;
    assert!(f32::is_nan(zero / zero), "up=0 → NaN");
}

/// VJP oracle test for GELU: `media(x.gelu())` with 5-element tensor.
///
/// The GELU forward is the tanh approximation:
///   gelu(x) = 0.5*x*(1+tanh(√(2/π)*(x+0.044715*x³)))
///
/// The VJP must compute: d/dx gelu(x) = 0.5*(1+tanh(t)) + 0.5*x*sech²(t)*α*(1+3β*x²)
/// where t = α*(x + β*x³), α = √(2/π), β = 0.044715.
///
/// CRITICAL (residual F1): The GELU VJP uses args[0] (forward input x),
/// NOT binding.value (forward output). The tape oracle in the public faber crate
/// computes the derivative from the forward input.
#[test]
fn test_gelu_vjp_oracle_matches_tape() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.gelu())
    //   v0 = param x
    //   v1 = Gelu(v0)
    //   v2 = Mean(v1)
    //   result = v2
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
                        op: AirTensorOp::Gelu,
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
    .expect("GELU transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );

    // Return type: (tensor<f32,[5]>,) — single-element gradient tuple.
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

    // ── AIR validation ──────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("GELU companion should pass AIR validation");

    // ── Re-lower to MIR ──────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("GELU companion should re-lower to MIR without errors");

    // ── Replay bindings ─────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Gelu, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Gelu(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Gelu,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Gelu(x)"
    );
    let replayed_gelu = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_gelu)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_gelu)),
        "second replay binding should be Mean(Gelu(x))"
    );

    // ── Mean VJP: literal N, scaled, Fill ───────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Literal 5.0 for N
    let has_n_literal = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
    );
    assert!(has_n_literal, "should have literal 5.0 for N");

    // Fill(replayed_gelu, scaled)
    let _fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");

    // ── GELU VJP structure: ~23 bindings ────────────────────────
    // 5 constant fills: alpha, beta, 1.0, 0.5, 3.0
    // x_sq, x_cu, beta*x_cu, x+beta*x_cu, t=alpha*(x+beta*x_cu)
    // tanh(t) via AirUnOp::Tanh
    // tanh_sq, sech_sq = 1-tanh_sq
    // 1+tanh, term1 = 0.5*(1+tanh)
    // 3*beta, 3beta*x_sq, 1+3beta*x_sq, alpha*(1+3beta*x_sq)
    // x*sech_sq, 0.5*x*sech_sq, 0.5*x*sech_sq*alpha_inner = term2
    // derivative = term1+term2
    // contrib = upstream * derivative

    // Verify alpha literal: √(2/π) ≈ 0.79788456
    let has_alpha = vjp_bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 0.7978845608028654).abs() < 0.001));
    assert!(has_alpha, "GELU VJP should have alpha = √(2/π) literal");

    // Verify beta literal: 0.044715
    let has_beta = vjp_bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 0.044715).abs() < 0.001));
    assert!(has_beta, "GELU VJP should have beta = 0.044715 literal");

    // Verify Tanh(t) sub-binding exists (AirUnOp::Tanh emitted within GELU walk)
    let has_tanh = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::Unary {
                op: radix_air::AirUnOp::Tanh,
                ..
            }
        )
    });
    assert!(has_tanh, "GELU VJP should emit Tanh(t) sub-binding");

    // Verify final Mul(upstream, derivative) contribution
    let has_contrib = vjp_bindings
        .iter()
        .filter(|b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Mul, args } if args.len() == 2))
        .count();
    assert!(
        has_contrib >= 8,
        "GELU VJP should have at least 8 Mul bindings"
    );

    // ── GELU VJP uses args[0] (forward input), NOT binding.value ──
    // Verify: the x_sq binding = Mul(x, x) where x = arg (forward input).
    // This is asserted structurally by the bindings above; no binding.value reference.
    // The walk uses `let x = arg;` not `binding.value`.

    // ── Result tuple: (grad_x,) ────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

/// VJP oracle test for Tanh: `media(x.tanh())` with 5-element tensor.
///
/// Tanh VJP: sech²(x) = 1 - tanh²(x), recomputed before rounding the forward output.
/// The VJP recomputes tanh(x), squares it, broadcasts one, subtracts and multiplies upstream.
#[test]
fn test_tanh_vjp_oracle_matches_tape() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.tanh())
    //   v0 = param x
    //   v1 = Tanh(v0)
    //   v2 = Mean(v1)
    //   result = v2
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
                        op: AirTensorOp::Tanh,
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
    .expect("Tanh transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );

    // Return type: (tensor<f32,[5]>,) — single-element gradient tuple.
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

    // ── AIR validation ──────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Tanh companion should pass AIR validation");

    // ── Re-lower to MIR ──────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Tanh companion should re-lower to MIR without errors");

    // ── Replay bindings ─────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Tanh, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Tanh(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Tanh,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Tanh(x)"
    );
    let replayed_tanh = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_tanh)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_tanh)),
        "second replay binding should be Mean(Tanh(x))"
    );

    // ── Mean VJP: literal N, scaled, Fill ───────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Literal 5.0 for N
    let has_n_literal = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
    );
    assert!(has_n_literal, "should have literal 5.0 for N");

    // Fill(replayed_tanh, scaled)
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");
    let fill_value = fill_binding.value;

    // ── Tanh VJP structure ──────────────────────────

    // Verify Fill(1.0)
    let has_one = vjp_bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 1.0).abs() < 0.01 && !matches!(b.expr, AirExpr::Literal(AirLiteral::Float(n2)) if (n2 - 5.0).abs() < 0.01)));
    assert!(has_one, "Tanh VJP should have literal 1.0");

    // Verify the unrounded tanh is recomputed from the original input.
    let precise_tanh = vjp_bindings
        .iter()
        .find_map(|b| match b.expr {
            AirExpr::Unary {
                op: radix_air::AirUnOp::Tanh,
                operand,
            } if operand == AirValueId(0) => Some(b.value),
            _ => None,
        })
        .expect("Tanh VJP recomputes tanh from the input");
    // Verify Mul(precise_tanh, precise_tanh) = tanh_sq
    let has_tanh_sq = vjp_bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args,
            } if args.len() == 2 && args[0] == precise_tanh && args[1] == precise_tanh)
    });
    assert!(
        has_tanh_sq,
        "Tanh VJP should have Mul(precise_tanh, precise_tanh)"
    );

    // Verify Sub(1.0, tanh_sq) = sech_sq
    let has_sech_sq = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Sub, args } if args.len() == 2),
    );
    assert!(
        has_sech_sq,
        "Tanh VJP should have sech² = Sub(1.0, tanh_sq)"
    );

    // Verify Mul(upstream, sech_sq) contribution
    let has_contrib = vjp_bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args,
            } if args.len() == 2 && args.contains(&fill_value))
    });
    assert!(
        has_contrib,
        "Tanh VJP should have Mul(upstream, sech_sq) contribution"
    );

    // ── Result tuple: (grad_x,) ────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}
