use super::*;
use radix_air::AirOriginRole;

// ── Stage F5: Transpose + Forma VJP tests ────────────────────────────────

/// Helper: build a `TypeTable` with a rank-2 tensor type `tensor<f32, [R, C]>`
/// and its transpose `tensor<f32, [C, R]>`, plus scalar support types.
fn setup_transpose_types(r: u64, c: u64) -> (TypeTable, TypeId, TypeId, TypeId) {
    use radix_types::IndexExpr;
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let dim_r = types.intern_index(IndexExpr::Literal(r));
    let dim_c = types.intern_index(IndexExpr::Literal(c));
    let shape_rc = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    let shape_cr = types.intern_index(IndexExpr::Tuple(vec![dim_c, dim_r]));
    let input_ty = types.tensor_with_shape(f32_id, shape_rc);
    let transposed_ty = types.tensor_with_shape(f32_id, shape_cr);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![input_ty]);
    (types, input_ty, transposed_ty, scalar_ty)
}

/// Transpose VJP oracle test: `media(x.transpone())` — mean of Transpose(x).
///
/// Transpose is self-inverse: the VJP emits `Transpose(cotangent_value)`.
/// The companion must contain a Transpose binding in the VJP section,
/// pass AIR validation, and re-lower to MIR.
#[test]
fn test_transpose_vjp_oracle_matches_tape() {
    let (types, input_ty, transposed_ty, scalar_ty) = setup_transpose_types(3, 2);

    // Primal: media(x.transpone())
    //   v0 = param x   tensor<f32,[3,2]>
    //   v1 = Transpose(v0) → tensor<f32,[2,3]>
    //   v2 = Mean(v1) → scalar
    //   result = v2
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: input_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Transpose,
                        args: vec![AirValueId(0)],
                    },
                    ty: transposed_ty,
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
    .expect("Transpose VJP transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──────
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Transpose companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Transpose companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Transpose, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Transpose(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Transpose,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Transpose(x)"
    );
    let replayed_transpose = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_transpose)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_transpose)),
        "second replay binding should be Mean(Transpose(x))"
    );

    // ── VJP bindings ─────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP should produce Fill for the Transpose result.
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

    // Transpose VJP walk special case: Transpose(cotangent_value)
    // cotangent_value for replayed_transpose is the fill_value (from Mean VJP).
    // Type should be input_ty (original shape [3,2]).
    let vjp_transpose = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Transpose,
            args,
        } if args.len() == 1 && args[0] == fill_value)
        })
        .expect("should have Transpose(fill_value) for Transpose VJP");

    // Verify the transpose VJP binding has the correct type (grad_ty = input_ty).
    assert!(
        types.equals(vjp_transpose.ty, input_ty),
        "Transpose VJP binding type should be input_ty (original shape [3,2])"
    );

    let _transpose_contrib = vjp_transpose.value;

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

/// Helper: build a `TypeTable` with a 1D tensor `tensor<f32, [N]>` and a
/// 2D tensor `tensor<f32, [R, C]>` where N = R*C (preserving element count).
/// Also adds a pre-interned shape array type and scalar support.
fn setup_reshape_types(n: u64, r: u64, c: u64) -> (TypeTable, TypeId, TypeId, TypeId) {
    use radix_types::IndexExpr;
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);

    let dim_n = types.intern_index(IndexExpr::Literal(n));
    let dim_r = types.intern_index(IndexExpr::Literal(r));
    let dim_c = types.intern_index(IndexExpr::Literal(c));

    let shape_1d = types.intern_index(IndexExpr::Tuple(vec![dim_n]));
    let shape_2d = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));

    let input_ty = types.tensor_with_shape(f32_id, shape_1d);
    let output_ty = types.tensor_with_shape(f32_id, shape_2d);

    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);

    types.unit();
    types.tuple(vec![input_ty]);
    (types, input_ty, output_ty, scalar_ty)
}

/// Forma VJP oracle test: `media(x.forma([2, 3]))` — mean of reshaped x.
///
/// Forma VJP reshapes the cotangent back to the input shape via Forma.
/// The companion must contain a Forma binding in the VJP section with
/// `ty: grad_ty` (the original input type), pass AIR validation, and
/// re-lower to MIR.
#[test]
fn test_reshape_vjp_oracle_matches_tape() {
    let (types, input_ty, output_ty, scalar_ty) = setup_reshape_types(6, 2, 3);

    // Primal: media(x.forma([2, 3]))
    //   v0 = param x   tensor<f32,[6]>
    //   v1 = Literal(2)
    //   v2 = Literal(3)
    //   v3 = Array([v1, v2])  — shape array
    //   v4 = Forma(v0, v3) → tensor<f32,[2,3]>
    //   v5 = Mean(v4) → scalar
    //   result = v5
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: input_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                // v1 = 2 (literal dim)
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(2)),
                    ty: input_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v2 = 3 (literal dim)
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Literal(AirLiteral::Int(3)),
                    ty: input_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v3 = [2, 3] (shape array)
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Array(vec![AirValueId(1), AirValueId(2)]),
                    ty: input_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v4 = Forma(v0, v3) → tensor<f32,[2,3]>
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Reshape,
                        args: vec![AirValueId(0), AirValueId(3)],
                    },
                    ty: output_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v5 = Mean(v4) → scalar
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
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("Forma VJP transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──────
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Forma companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Forma companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(
        replay_count, 5,
        "primal has 5 bindings: dim2, dim3, Array, Forma, Mean"
    );
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[3] = Forma(x, shape)
    assert!(
        matches!(&replay_bindings[3].expr, AirExpr::TensorOp {
            op: AirTensorOp::Reshape,
            args,
        } if args.len() == 2),
        "fourth replay binding should be Forma(x, shape) — replayed forward"
    );
    let replayed_forma = replay_bindings[3].value;

    // Replay[4] = Mean(replayed_forma)
    assert!(
        matches!(&replay_bindings[4].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_forma)),
        "fifth replay binding should be Mean(Forma(x, shape))"
    );

    // ── VJP bindings ─────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP should produce Fill for the Forma result.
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

    // Forma VJP walk special case: Forma(cotangent_value) with ty: grad_ty
    // cotangent_value for replayed_forma is the fill_value (from Mean VJP).
    // Type should be input_ty (original shape [6]).
    let vjp_forma = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Reshape,
            args,
        } if args.len() == 1 && args[0] == fill_value)
        })
        .expect("should have Forma(fill_value) for Forma VJP");

    // Verify the Forma VJP binding has the correct type (grad_ty = input_ty).
    assert!(
        types.equals(vjp_forma.ty, input_ty),
        "Forma VJP binding type should be input_ty (original shape [6])"
    );

    let _forma_contrib = vjp_forma.value;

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

/// Attention transpose integration test: `media(Q.matmul(K.transpone()))`.
///
/// Verifies the companion contains a Transpose intermediate (from K)
/// and the VJP correctly computes gradients through both Transpose
/// and `MatMul` operations.
#[test]
fn test_attention_transpose() {
    // Build types: Q[M,K], K[N,K], K^T[K,N], result[M,N]
    let m = 2u64;
    let k = 3u64;
    let n = 4u64;

    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let dim_m = types.intern_index(IndexExpr::Literal(m));
    let dim_k = types.intern_index(IndexExpr::Literal(k));
    let dim_n = types.intern_index(IndexExpr::Literal(n));

    // Q type: [M, K]
    let q_shape = types.intern_index(IndexExpr::Tuple(vec![dim_m, dim_k]));
    let q_ty = types.tensor_with_shape(f32_id, q_shape);

    // K type: [N, K]
    let k_shape = types.intern_index(IndexExpr::Tuple(vec![dim_n, dim_k]));
    let k_ty = types.tensor_with_shape(f32_id, k_shape);

    // K^T type: [K, N] — transposed K
    let kt_shape = types.intern_index(IndexExpr::Tuple(vec![dim_k, dim_n]));
    let kt_ty = types.tensor_with_shape(f32_id, kt_shape);

    // MatMul result: [M, N]
    let result_shape = types.intern_index(IndexExpr::Tuple(vec![dim_m, dim_n]));
    let result_ty = types.tensor_with_shape(f32_id, result_shape);

    // Scalar type
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);

    // Pre-intern support types
    types.unit();
    types.tuple(vec![q_ty, k_ty]);

    // Pre-intern transposed type for K
    let _kt_interned = types.tensor_with_shape(f32_id, kt_shape);

    // Primal: media(Q.matmul(K.transpone()))
    //   v0 = param Q   [M, K]
    //   v1 = param K   [N, K]
    //   v2 = Transpose(v1) → [K, N]
    //   v3 = MatMul(v0, v2) → [M, N]
    //   v4 = Mean(v3) → scalar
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
                ty: q_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: k_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v2 = Transpose(K)
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Transpose,
                        args: vec![AirValueId(1)],
                    },
                    ty: kt_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v3 = MatMul(Q, K^T)
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::MatMul,
                        args: vec![AirValueId(0), AirValueId(2)],
                    },
                    ty: result_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v4 = Mean(matmul)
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
    // Pre-intern transpose types for the MatMul operands before transforming.
    let matmul_transpose_types =
        radix_air::reverse_ad::ensure_matmul_transpose_types(&primal, &mut types);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &matmul_transpose_types,
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("attention transpose transform should succeed");

    // ── Companion signature: Q, K, residual, upstream = 4 params ──
    assert_eq!(companion.params.len(), 4, "4: Q, K, residual, upstream");

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program)
        .expect("attention transpose companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("attention transpose companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(
        replay_count, 3,
        "primal has 3 bindings: Transpose, MatMul, Mean"
    );
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Transpose(K)
    assert!(
        matches!(
            &replay_bindings[0].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Transpose,
                ..
            }
        ),
        "first replay binding should be Transpose(K)"
    );
    let _replayed_kt = replay_bindings[0].value;

    // Replay[1] = MatMul(Q, K^T)
    assert!(
        matches!(
            &replay_bindings[1].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::MatMul,
                ..
            }
        ),
        "second replay binding should be MatMul(Q, K^T)"
    );

    // Replay[2] = Mean(replayed_matmul)
    assert!(
        matches!(
            &replay_bindings[2].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Mean,
                ..
            }
        ),
        "third replay binding should be Mean"
    );

    // ── VJP bindings ─────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP: Fill binding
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

    // MatMul VJP: should have Transpose (for K^T transpose-back) and MatMul contributions.
    // There must be at least one Transpose in the VJP section (not counting the replayed one).
    let vjp_transpose_count = vjp_bindings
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
        vjp_transpose_count >= 1,
        "should have at least 1 Transpose in VJP section (for one MatMul operand transpose)"
    );

    // MatMul VJP contributions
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
        vjp_matmul_count >= 1,
        "should have at least 1 MatMul VJP contribution"
    );

    // ── Result tuple: (grad_Q, grad_K) ────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements: (grad_Q, grad_K)"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Softmax VJP tests ───────────────────────────────────────────────────

#[test]
fn test_softmax_vjp_rank1_oracle_matches_tape() {
    // ── Rank-1 softmax: [5] ─────────────────────────────────────
    {
        let (types, tensor_ty) = setup_tensor();
        let (_, scalar_ty) = setup_scalar();

        // Primal: media(x.activatio_softmax())
        //   v0 = param x   tensor<f32,[5]>
        //   v1 = Softmax(v0)   tensor<f32,[5]>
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
        .expect("rank-1 Softmax VJP transform should succeed");

        assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
        assert_eq!(
            companion.params[0].value,
            AirValueId(0),
            "first param should be x"
        );

        // AIR validation
        let air_program = radix_air::AirProgram {
            functions: vec![companion.clone()],
        };
        validate_program(&air_program)
            .expect("rank-1 Softmax companion should pass AIR validation");

        // Re-lower to MIR
        let _mir = to_mir_program(&air_program, &AirToMirContext::new())
            .expect("rank-1 Softmax companion should re-lower to MIR");

        // Replay bindings
        let replay_count = primal.body.bindings.len();
        assert_eq!(replay_count, 2, "primal has 2 bindings: Softmax, Mean");
        let replay_bindings = &companion.body.bindings[..replay_count];

        assert!(
            matches!(&replay_bindings[0].expr, AirExpr::TensorOp { op: AirTensorOp::Softmax, args } if args == &[AirValueId(0)]),
            "first replay binding should be Softmax(x)"
        );
        let replayed_softmax = replay_bindings[0].value;

        assert!(
            matches!(&replay_bindings[1].expr, AirExpr::TensorOp { op: AirTensorOp::Mean, args } if args.contains(&replayed_softmax)),
            "second replay binding should be Mean(Softmax(x))"
        );

        // VJP bindings: Mean VJP + Softmax VJP 5-binding pattern
        let vjp_bindings = &companion.body.bindings[replay_count..];

        // Mean VJP: literal N, scaled, Fill
        let has_n_literal = vjp_bindings.iter().any(
            |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
        );
        assert!(has_n_literal, "should have literal 5.0 for N");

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

        // Softmax VJP 5-binding pattern:
        //   t1 = Mul(softmax_out, upstream)  — elementwise
        //   t2 = SumAxis(t1, rank-1)         — sum along last axis
        //   t3 = Fill(arg, t2)               — broadcast sum back
        //   t4 = Sub(upstream, t3)           — centered upstream
        //   contrib = Mul(softmax_out, t4)   — final gradient

        // Verify Mul(softmax_out, fill_value) — t1
        let has_t1 = vjp_bindings.iter().any(|b| {
            matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Mul, args } if args.len() == 2 && args.contains(&replayed_softmax) && args.contains(&fill_value))
        });
        assert!(has_t1, "Softmax VJP should have Mul(softmax_out, upstream)");

        // Verify SumAxis — rank-1 means axis=0
        let has_sumaxis = vjp_bindings.iter().any(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::SumAxis { .. },
                    ..
                }
            )
        });
        assert!(has_sumaxis, "Softmax VJP should have SumAxis binding");

        // Verify Sub binding
        let has_sub = vjp_bindings.iter().any(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Sub,
                    ..
                }
            )
        });
        assert!(
            has_sub,
            "Softmax VJP should have Sub binding for centered upstream"
        );

        // Result tuple: (grad_x,)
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
}

// ── Rank-2 softmax: [3, 5] ────────────────────────────────────

#[test]
fn test_softmax_vjp_rank2_oracle_matches_tape() {
    {
        let (types, tensor_ty) = setup_tensor_rank2();
        let (_, scalar_ty) = setup_scalar();

        // Primal: media(x.activatio_softmax())
        //   v0 = param x   tensor<f32,[3,5]>
        //   v1 = Softmax(v0)   tensor<f32,[3,5]>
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
        .expect("rank-2 Softmax VJP transform should succeed");

        assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");

        // AIR validation
        let air_program = radix_air::AirProgram {
            functions: vec![companion.clone()],
        };
        validate_program(&air_program)
            .expect("rank-2 Softmax companion should pass AIR validation");

        // Re-lower to MIR
        let _mir = to_mir_program(&air_program, &AirToMirContext::new())
            .expect("rank-2 Softmax companion should re-lower to MIR");

        // Replay bindings
        let replay_count = primal.body.bindings.len();
        assert_eq!(replay_count, 2, "primal has 2 bindings: Softmax, Mean");
        let replay_bindings = &companion.body.bindings[..replay_count];

        assert!(
            matches!(
                &replay_bindings[0].expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Softmax,
                    ..
                }
            ),
            "first replay binding should be Softmax(x)"
        );
        let replayed_softmax = replay_bindings[0].value;

        // VJP bindings
        let vjp_bindings = &companion.body.bindings[replay_count..];

        // Mean VJP: Fill binding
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

        // Softmax VJP: verify SumAxis with axis=1 (last axis for rank-2)
        let has_sumaxis_1 = vjp_bindings.iter().any(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::SumAxis { axis: 1 },
                    ..
                }
            )
        });
        assert!(
            has_sumaxis_1,
            "rank-2 Softmax VJP should have SumAxis with axis=1"
        );

        // Verify Mul(softmax_out, fill_value) exists
        let has_mul_with_fill = vjp_bindings.iter().any(|b| {
            matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Mul, args } if args.contains(&fill_value) && args.contains(&replayed_softmax))
        });
        assert!(
            has_mul_with_fill,
            "Softmax VJP should have Mul(softmax_out, upstream)"
        );

        // Result tuple
        let last_binding = companion.body.bindings.last().unwrap();
        assert!(
            matches!(last_binding.expr, AirExpr::Tuple(_)),
            "result should be Tuple"
        );
    }
}

/// F-031: Independent numerical oracle for Softmax VJP.
///
/// Verifies the Softmax VJP against analytically pre-computed gradients
/// (independent of the tape/autograd infrastructure). Uses the standard
/// formula: dL/dx = s ⊙ (v - (s·v)·1) where s = softmax(x).
///
/// Primal chain: `summa(softmax(x).multiplica(w))` where w = [2, 1, 0].
///
/// Oracle values hand-computed with f64 precision:
///   x = [1.0, 2.0, 3.0]
///   softmax(x) ≈ [0.09003057317038, 0.24472847105480, 0.66524095577482]
///   s·w ≈ 0.42478961739556
///   dL/dx ≈ [0.14181730814810, 0.14076949160081, -0.28258680044645]
///
/// Note: This is a minimal independent check. A full softmax oracle would
/// require multi-row, multi-column batched test cases and would be added
/// to the `same_shape_derivative_oracle` packet when that scope expands.
#[test]
fn test_softmax_vjp_numerical_oracle() {
    use radix_types::IndexExpr;

    // Types: tensor<f32, [3]>, tensor<f32, [3]> for w, scalar for Sum output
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

    // Primal: `summa(x.activatio_softmax().multiplica(w))`
    //   v0 = param x      tensor<f32,[3]>
    //   v1 = param w      tensor<f32,[3]>
    //   v2 = Softmax(v0)  tensor<f32,[3]>
    //   v3 = Mul(v2, v1)  tensor<f32,[3]>
    //   v4 = Sum(v3)      scalar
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
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Softmax,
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
                        op: AirTensorOp::Sum,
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
    .expect("Softmax numerical oracle: transform should succeed");

    validate_program(&radix_air::AirProgram {
        functions: vec![companion.clone()],
    })
    .expect("Softmax numerical oracle: companion should pass AIR validation");

    to_mir_program(
        &radix_air::AirProgram {
            functions: vec![companion.clone()],
        },
        &AirToMirContext::new(),
    )
    .expect("Softmax numerical oracle: companion should re-lower to MIR");

    // Evaluate companion with:
    //   x = [1.0, 2.0, 3.0]
    //   w = [2.0, 1.0, 0.0]
    //   upstream = 1.0 (scalar loss derivative)
    let grads = evaluate_companion(
        &companion,
        &[vec![1.0, 2.0, 3.0], vec![2.0, 1.0, 0.0]],
        1.0,
        3,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );

    assert_eq!(grads.len(), 2, "should have 2 gradients (x, w)");
    let dx = &grads[0];
    let dw = &grads[1];
    assert_eq!(dx.len(), 3, "dx should have 3 elements");
    assert_eq!(dw.len(), 3, "dw should have 3 elements");

    // Independent hand-computed analytical values (F-031 oracle):
    // x = [1, 2, 3], w = [2, 1, 0], upstream = 1
    // softmax(x) = [exp(1),exp(2),exp(3)] / sum
    // s ≈ [0.09003057317038046, 0.24472847105479767, 0.6652409557748219]
    // Sum VJP: upstreamₛ = 1 broadcast → [1, 1, 1]
    // Mul VJP for lhs (softmax output): d_mul = upstreamₛ * w
    //   d_softmax_out = [1*2, 1*1, 1*0] = [2, 1, 0]
    // Softmax VJP: d_x = s ⊙ (d_softmax_out - (s·d_softmax_out)·1)
    //   s·d_softmax_out = 0.09003*2 + 0.24473*1 + 0.66524*0 = 0.4247896173955586
    //   d_x[0] = 0.09003057317038046 * (2 - 0.4247896173955586) = 0.14181730814810304
    //   d_x[1] = 0.24472847105479767 * (1 - 0.4247896173955586) = 0.14076949160080645
    //   d_x[2] = 0.6652409557748219  * (0 - 0.4247896173955586) = -0.28258680044645363
    //
    // Mul VJP for rhs (w): d_w = upstreamₛ * softmax_out
    //   d_w = [1*0.09003, 1*0.24473, 1*0.66524]
    //   ≈ [0.09003057317038046, 0.24472847105479767, 0.6652409557748219]

    let expected_dx = [
        0.14181730814810304_f64,
        0.14076949160080645_f64,
        -0.282_586_800_446_453_6_f64,
    ];
    let expected_dw = [
        0.09003057317038046_f64,
        0.24472847105479767_f64,
        0.6652409557748219_f64,
    ];

    // F-031: analytical oracle comparison. Tolerance allows ~1 ulp
    // per operation through the ~20-op evaluator chain (Softmax,
    // Sum, Fill, Mul VJP ×2, Softmax VJP, accumulate Add ×3).
    const TOL: f64 = 1e-6;
    for i in 0..3 {
        assert!(
            (dx[i] - expected_dx[i]).abs() < TOL,
            "Softmax oracle dx[{i}]: expected {}, got {}",
            expected_dx[i],
            dx[i]
        );
        assert!(
            (dw[i] - expected_dw[i]).abs() < TOL,
            "Softmax oracle dw[{i}]: expected {}, got {}",
            expected_dw[i],
            dw[i]
        );
    }
}

/// Full BERT-tiny attention fragment:
///   media(softmax(Q.matmul(K.transpone())).matmul(V))
///
/// Exercises: Transpose, `MatMul`, Softmax, `MatMul`, Mean — all with VJPs.
#[test]
fn test_attention_block_oracle() {
    use radix_types::IndexExpr;

    // Types: Q[S,D], K[S,D], V[S,D]
    let s = 2u64;
    let d = 3u64;

    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let dim_s = types.intern_index(IndexExpr::Literal(s));
    let dim_d = types.intern_index(IndexExpr::Literal(d));

    // Q, K, V: [S, D]
    let qkv_shape = types.intern_index(IndexExpr::Tuple(vec![dim_s, dim_d]));
    let qkv_ty = types.tensor_with_shape(f32_id, qkv_shape);

    // K^T: [D, S] — transposed K
    let kt_shape = types.intern_index(IndexExpr::Tuple(vec![dim_d, dim_s]));
    let kt_ty = types.tensor_with_shape(f32_id, kt_shape);

    // Scores/attn: [S, S]
    let ss_shape = types.intern_index(IndexExpr::Tuple(vec![dim_s, dim_s]));
    let ss_ty = types.tensor_with_shape(f32_id, ss_shape);

    // Weighted V output: [S, D]
    let wv_ty = types.tensor_with_shape(f32_id, qkv_shape);

    // Scalar
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);

    // Pre-intern support types
    types.unit();
    types.tuple(vec![qkv_ty, qkv_ty, qkv_ty]);

    // Primal: media(softmax(Q.matmul(K.transpone())).matmul(V))
    //   v0 = param Q   [S, D]
    //   v1 = param K   [S, D]
    //   v2 = param V   [S, D]
    //   v3 = Transpose(v1) → [D, S]
    //   v4 = MatMul(v0, v3) → [S, S]
    //   v5 = Softmax(v4) → [S, S]
    //   v6 = MatMul(v5, v2) → [S, D]
    //   v7 = Mean(v6) → scalar
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: qkv_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: qkv_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: qkv_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v3 = Transpose(K)
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Transpose,
                        args: vec![AirValueId(1)],
                    },
                    ty: kt_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v4 = MatMul(Q, K^T)
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::MatMul,
                        args: vec![AirValueId(0), AirValueId(3)],
                    },
                    ty: ss_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v5 = Softmax(scores)
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Softmax,
                        args: vec![AirValueId(4)],
                    },
                    ty: ss_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v6 = MatMul(attn_weights, V)
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::MatMul,
                        args: vec![AirValueId(5), AirValueId(2)],
                    },
                    ty: wv_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v7 = Mean(weighted)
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
    };

    let mut names = AirNameAllocator::new();
    // Pre-intern transpose types for the MatMul operands.
    let matmul_transpose_types =
        radix_air::reverse_ad::ensure_matmul_transpose_types(&primal, &mut types);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &matmul_transpose_types,
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("attention block transform should succeed");

    // ── Companion signature: Q, K, V, residual, upstream = 5 params ──
    assert_eq!(companion.params.len(), 5, "5: Q, K, V, residual, upstream");

    // ── AIR validation ─────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("attention block companion should pass AIR validation");

    // ── Re-lower to MIR ─────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("attention block companion should re-lower to MIR without errors");

    // ── Replay bindings: 5 ops (Transpose, MatMul, Softmax, MatMul, Mean) ──
    let replay_count = primal.body.bindings.len();
    assert_eq!(
        replay_count, 5,
        "primal has 5 bindings: Transpose, MatMul, Softmax, MatMul, Mean"
    );
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Transpose(K)
    assert!(
        matches!(
            &replay_bindings[0].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Transpose,
                ..
            }
        ),
        "replay[0] should be Transpose(K)"
    );

    // Replay[1] = MatMul(Q, K^T)
    assert!(
        matches!(
            &replay_bindings[1].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::MatMul,
                ..
            }
        ),
        "replay[1] should be MatMul(Q, K^T)"
    );

    // Replay[2] = Softmax(scores)
    assert!(
        matches!(
            &replay_bindings[2].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Softmax,
                ..
            }
        ),
        "replay[2] should be Softmax(scores)"
    );

    // Replay[3] = MatMul(attn, V)
    assert!(
        matches!(
            &replay_bindings[3].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::MatMul,
                ..
            }
        ),
        "replay[3] should be MatMul(attn, V)"
    );

    // Replay[4] = Mean(weighted)
    assert!(
        matches!(
            &replay_bindings[4].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Mean,
                ..
            }
        ),
        "replay[4] should be Mean(weighted)"
    );

    // ── VJP bindings ────────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP: Fill binding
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

    // MatMul VJPs: Transpose contributions
    let vjp_transpose_count = vjp_bindings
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
        vjp_transpose_count >= 2,
        "should have at least 2 Transpose VJP contributions (one per MatMul operand transpose)"
    );

    // MatMul VJPs: MatMul contributions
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
        "should have at least 2 MatMul VJP contributions (one per primal MatMul)"
    );

    // Softmax VJP: SumAxis binding (rank-2 → axis=1)
    let has_softmax_sumaxis = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { axis: 1 },
                ..
            }
        )
    });
    assert!(
        has_softmax_sumaxis,
        "attention block should have SumAxis(axis=1) for Softmax VJP (rank-2 scores)"
    );

    // Softmax VJP: Sub binding
    let has_softmax_sub = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sub,
                ..
            }
        )
    });
    assert!(
        has_softmax_sub,
        "Softmax VJP should have Sub binding for centered upstream"
    );

    // ── Result tuple: (grad_Q, grad_K, grad_V) ────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            3,
            "tuple should have 3 elements: (grad_Q, grad_K, grad_V)"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}
