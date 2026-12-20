use super::*;
use radix_air::AirOriginRole;

fn setup_scan_types(dim: u64) -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(dim));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    (types, tensor_ty, f32_id)
}

/// Combine primal `f(a, b) = a ⊙ b` (`mul` by default; `add` for the
/// additive variant). Params are scalar floats.
fn make_scan_combine(scalar_ty: TypeId, mul: bool) -> AirFunction {
    let op = if mul {
        AirTensorOp::Mul
    } else {
        AirTensorOp::Add
    };
    AirFunction {
        id: AirFunctionId(ARC5_LIFTED_COMBINE.0),
        source: ARC5_LIFTED_COMBINE,
        name: Symbol(9),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: ARC5_LIFTED_COMBINE,
                name: Some(Symbol(1)),
                ty: scalar_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: ARC5_LIFTED_COMBINE,
                name: Some(Symbol(2)),
                ty: scalar_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op,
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
    }
}

/// Primal `fn loss(x) { y = x.cumulata(lifted_combine, init) }` with the
/// scalar init as a literal binding.
fn make_scan_primal(tensor_ty: TypeId, scalar_ty: TypeId, init: f64) -> AirFunction {
    AirFunction {
        id: AirFunctionId(ARC5_LOSS.0),
        source: ARC5_LOSS,
        name: Symbol(8),
        params: vec![AirParam {
            value: AirValueId(0),
            source: ARC5_LOSS,
            name: Some(Symbol(3)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Float(init)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Scan {
                            combine: ARC5_LIFTED_COMBINE,
                        },
                        args: vec![AirValueId(0), AirValueId(1)],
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
    }
}

fn arc5_callee_info() -> FxHashMap<DefId, CalleeCompanionInfo> {
    FxHashMap::from_iter([(
        ARC5_LIFTED_COMBINE,
        CalleeCompanionInfo {
            companion_def_id: DefId(0x8000_0001),
            func_sig_ret: TypeId(0),
            param_count: 0,
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    )])
}

/// End-to-end scan gradient check: the lifted (ARC-4) multiplicative
/// combine `f(a,b) = a*b` scans `x` from `init = 1.0`; the companion
/// gradient of `L(x) = Σ y` (upstream 1) must match a central
/// finite-difference oracle on the same serial scan.
#[test]
fn scan_adjoint_matches_finite_difference() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let combine = make_scan_combine(scalar_ty, true);
    let primal = make_scan_primal(tensor_ty, scalar_ty, 1.0);

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(300),
        Symbol(60),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect("cumulata scan transform with lifted combine should succeed");

    let x: Vec<f64> = (0..N).map(|i| 0.3 + 0.21 * i as f64).collect();
    let replay_callees = std::collections::HashMap::from([(ARC5_LIFTED_COMBINE, combine)]);
    let grads = evaluate_companion(
        &companion,
        std::slice::from_ref(&x),
        1.0,
        N,
        &std::collections::HashMap::new(),
        &replay_callees,
    );

    // Independent oracle: L(x) = Σ y with y the serial mul scan; central
    // differences on the same sequence.
    let loss = |xs: &[f64]| -> f64 {
        let mut acc = 1.0_f64;
        let mut total = 0.0;
        for &xi in xs {
            acc *= xi;
            total += acc;
        }
        total
    };
    for j in 0..N {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[j] += FD_STEP;
        xm[j] -= FD_STEP;
        let expected = (loss(&xp) - loss(&xm)) / (2.0 * FD_STEP);
        assert!(
            (grads[0][j] - expected).abs() < FD_TOLERANCE,
            "dx[{j}] = {} but finite difference says {expected}",
            grads[0][j]
        );
    }
}

/// Additive combine (cumsum): with upstream 1 the scan adjoint is exact —
/// `dx[i] = N − i` (the adjoint of a scan is a scan).
#[test]
fn scan_additive_combine_gradient_is_exact_tail_sum() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let combine = make_scan_combine(scalar_ty, false);
    let primal = make_scan_primal(tensor_ty, scalar_ty, 0.0);

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(301),
        Symbol(61),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect("cumulata additive scan transform should succeed");

    let x: Vec<f64> = (0..N).map(|i| -1.7 + 0.9 * i as f64).collect();
    let replay_callees = std::collections::HashMap::from([(ARC5_LIFTED_COMBINE, combine)]);
    let grads = evaluate_companion(
        &companion,
        &[x],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &replay_callees,
    );
    for (i, grad) in grads[0].iter().enumerate() {
        let expected = (N - i) as f64;
        assert!(
            (grad - expected).abs() < 1.0e-9,
            "cumsum dx[{i}] = {grad} but exact tail sum is {expected}"
        );
    }
}

/// Fail-closed admission: a scan whose combine has no companion (unknown
/// `DefId` or the pre-finalizer seed DefId(0)) never reaches the VJP walk.
#[test]
fn scan_fails_closed_without_a_companion() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let combine = make_scan_combine(scalar_ty, true);
    let mut primal = make_scan_primal(tensor_ty, scalar_ty, 1.0);

    // Unknown combine DefId: callee map without the combine.
    let mut names = AirNameAllocator::new();
    let err = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(302),
        Symbol(62),
        &FxHashMap::default(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect_err("scan without a companion combine must fail closed");
    assert!(
        err.iter().any(|e| matches!(e, ReverseAdError::ExpressionUnsupported { issue, .. } if *issue == "reverse_ad_scan_combine_no_companion")),
        "expected reverse_ad_scan_combine_no_companion, got {err:?}"
    );

    // Pre-finalizer seed DefId(0): rejected even when a map is present.
    if let AirExpr::TensorOp { op, .. } = &mut primal.body.bindings[1].expr {
        *op = AirTensorOp::Scan { combine: DefId(0) };
    }
    let mut names = AirNameAllocator::new();
    let err = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(303),
        Symbol(63),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(DefId(0), &combine)]),
    )
    .expect_err("scan with the seed combine DefId must fail closed");
    assert!(
        err.iter().any(|e| matches!(e, ReverseAdError::ExpressionUnsupported { issue, .. } if *issue == "reverse_ad_scan_combine_no_companion")),
        "seed DefId(0) must fail closed, got {err:?}"
    );
}

/// Fail-closed shape: a non-literal (zero) extent has no serial unroll.
#[test]
fn scan_fails_closed_without_literal_extent() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(0);
    let combine = make_scan_combine(scalar_ty, true);
    let primal = make_scan_primal(tensor_ty, scalar_ty, 1.0);

    let mut names = AirNameAllocator::new();
    let err = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(304),
        Symbol(64),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect_err("scan over an empty literal extent must fail closed");
    assert!(
        err.iter().any(|e| matches!(e, ReverseAdError::ExpressionUnsupported { issue, .. } if *issue == "reverse_ad_scan_requires_literal_extent")),
        "expected reverse_ad_scan_requires_literal_extent, got {err:?}"
    );
}

// ── ARC-6: reduce companion tests ──────────────────────────────

/// reduce fold primal: the `cumulata` scan with the
/// same combine, whose last element is the fold result.
fn make_reduce_primal(
    tensor_ty: TypeId,
    scalar_ty: TypeId,
    int_ty: TypeId,
    init: f64,
    extent: u64,
    index_is_last: bool,
) -> AirFunction {
    let index = if index_is_last { extent - 1 } else { 0 };
    AirFunction {
        id: AirFunctionId(ARC5_LOSS.0),
        source: ARC5_LOSS,
        name: Symbol(8),
        params: vec![AirParam {
            value: AirValueId(0),
            source: ARC5_LOSS,
            name: Some(Symbol(3)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Float(init)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Scan {
                            combine: ARC5_LIFTED_COMBINE,
                        },
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    // The scan extent is test-sized; the fold index stays
                    // far below i64::MAX.
                    #[expect(clippy::cast_possible_wrap)]
                    expr: AirExpr::Literal(AirLiteral::Int(index as i64)),
                    ty: int_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::Index {
                        object: AirValueId(2),
                        index: AirValueId(3),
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
    }
}

/// End-to-end reduce gradient check: `r = foldl(mul, 1.0, x)` (the lifted
/// multiplicative combine from the ARC-5 fixtures). The reduce adjoint
/// consumes the scan adjoint through the one-hot upstream; the companion
/// gradient of `L(x) = r` must match a central finite-difference oracle on
/// the same serial fold.
#[test]
fn reduce_adjoint_matches_finite_difference() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let combine = make_scan_combine(scalar_ty, true);
    let primal = make_reduce_primal(tensor_ty, scalar_ty, int_ty, 1.0, N as u64, true);

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(400),
        Symbol(80),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect("reducta reduce transform with lifted combine should succeed");

    let x: Vec<f64> = (0..N).map(|i| 0.4 + 0.23 * i as f64).collect();
    let replay_callees = std::collections::HashMap::from([(ARC5_LIFTED_COMBINE, combine)]);
    let grads = evaluate_companion(
        &companion,
        std::slice::from_ref(&x),
        1.0,
        N,
        &std::collections::HashMap::new(),
        &replay_callees,
    );

    // Independent oracle: L(x) = foldl(mul, 1.0, x) = ∏ x_i; central
    // differences on the same serial fold.
    let loss = |xs: &[f64]| -> f64 { xs.iter().product() };
    for j in 0..N {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[j] += FD_STEP;
        xm[j] -= FD_STEP;
        let expected = (loss(&xp) - loss(&xm)) / (2.0 * FD_STEP);
        assert!(
            (grads[0][j] - expected).abs() < FD_TOLERANCE,
            "dx[{j}] = {} but finite difference says {expected}",
            grads[0][j]
        );
    }
}

/// Additive combine reduce (cumsum → last element = total): with upstream 1
/// the reduce adjoint is exact — `dx[i] = 1` for every element (the
/// gradient of `sum(x)`).
#[test]
fn reduce_additive_combine_gradient_is_exact() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let combine = make_scan_combine(scalar_ty, false);
    let primal = make_reduce_primal(tensor_ty, scalar_ty, int_ty, 0.0, N as u64, true);

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(401),
        Symbol(81),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect("reducta additive reduce transform should succeed");

    let x: Vec<f64> = (0..N).map(|i| -0.7 + 0.31 * i as f64).collect();
    let replay_callees = std::collections::HashMap::from([(ARC5_LIFTED_COMBINE, combine)]);
    let grads = evaluate_companion(
        &companion,
        &[x],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &replay_callees,
    );
    for (i, &g) in grads[0].iter().enumerate() {
        assert!(
            (g - 1.0).abs() < 1.0e-9,
            "sum-reduce dx[{i}] = {g} but exact gradient is 1"
        );
    }
}

/// Maskless softmax-shaped MSE driver: `loss(x, target) = mean((softmax(x)
/// − target)²)`, where the mean is a sum reduction divided by N. The
/// full driver — softmax, sub, square, scan, reduce last-element read, and
/// the scalar scale — must reach reverse AD and gradient-check both inputs
/// (ARC-7 adds the masked variant).
#[test]
fn reduce_maskless_softmax_mse_driver_reaches_reverse_ad() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let combine = make_scan_combine(scalar_ty, false);

    // fn loss(x, target) → f32 {
    //   y = softmax(x); d = y − target; sq = d ⊙ d;
    //   scan = cumulata(sq, add, 0.0); r = scan[N−1]; loss = r / N }
    let primal = AirFunction {
        id: AirFunctionId(ARC5_LOSS.0),
        source: ARC5_LOSS,
        name: Symbol(8),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: ARC5_LOSS,
                name: Some(Symbol(3)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: ARC5_LOSS,
                name: Some(Symbol(4)),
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
                    expr: AirExpr::Literal(AirLiteral::Float(0.0)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Scan {
                            combine: ARC5_LIFTED_COMBINE,
                        },
                        args: vec![AirValueId(4), AirValueId(5)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(7),
                    // The scan extent is test-sized; N−1 stays far below
                    // i64::MAX.
                    #[expect(clippy::cast_possible_wrap)]
                    expr: AirExpr::Literal(AirLiteral::Int(N as i64 - 1)),
                    ty: int_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(8),
                    expr: AirExpr::Index {
                        object: AirValueId(6),
                        index: AirValueId(7),
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(9),
                    expr: AirExpr::Literal(AirLiteral::Float(N as f64)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(10),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Div,
                        args: vec![AirValueId(8), AirValueId(9)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(10)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(402),
        Symbol(82),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect("maskless softmax MSE driver must reach reverse AD");

    let x: Vec<f64> = (0..N).map(|i| 0.2 + 0.17 * i as f64).collect();
    let targets: Vec<f64> = (0..N).map(|i| ((i as f64) / (N as f64)) * 0.5).collect();
    let replay_callees = std::collections::HashMap::from([(ARC5_LIFTED_COMBINE, combine)]);
    let grads = evaluate_companion(
        &companion,
        &[x.clone(), targets.clone()],
        1.0,
        N,
        &std::collections::HashMap::new(),
        &replay_callees,
    );

    // Independent oracle: mean((softmax(x) − target)²) with a numerically
    // stable softmax; central differences on both inputs.
    let softmax = |xs: &[f64]| -> Vec<f64> {
        let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = xs.iter().map(|&v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.iter().map(|&e| e / sum).collect()
    };
    let loss = |xs: &[f64], ts: &[f64]| -> f64 {
        let sm = softmax(xs);
        sm.iter()
            .zip(ts.iter())
            .map(|(y, t)| {
                let d = y - t;
                d * d
            })
            .sum::<f64>()
            / (N as f64)
    };
    for (param_idx, grad_row) in grads.iter().enumerate() {
        for j in 0..N {
            let mut xp = x.clone();
            let mut xm = x.clone();
            let mut tp = targets.clone();
            let mut tm = targets.clone();
            if param_idx == 0 {
                xp[j] += FD_STEP;
                xm[j] -= FD_STEP;
            } else {
                tp[j] += FD_STEP;
                tm[j] -= FD_STEP;
            }
            let expected = (loss(&xp, &tp) - loss(&xm, &tm)) / (2.0 * FD_STEP);
            assert!(
                (grad_row[j] - expected).abs() < FD_TOLERANCE,
                "input {param_idx} d[{j}] = {} but finite difference says {expected}",
                grad_row[j]
            );
        }
    }
}

/// Fail-closed: a reduce read of a scan position that is not the last
/// element (a prefix, not the fold result) never reaches the VJP walk.
#[test]
fn reduce_fails_closed_on_non_last_element_index() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let int_ty = types.primitive(radix_types::Primitive::Int);
    let combine = make_scan_combine(scalar_ty, true);
    let primal = make_reduce_primal(tensor_ty, scalar_ty, int_ty, 1.0, N as u64, false);

    let mut names = AirNameAllocator::new();
    let err = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(403),
        Symbol(83),
        &arc5_callee_info(),
        &FxHashMap::from_iter([(ARC5_LIFTED_COMBINE, &combine)]),
    )
    .expect_err("a non-last scan read must fail closed");
    assert!(
        err.iter().any(|e| matches!(e, ReverseAdError::ExpressionUnsupported { issue, .. } if *issue == "reverse_ad_reduce_index_last")),
        "expected reverse_ad_reduce_index_last, got {err:?}"
    );
}

/// Fail-closed: the relaxed result rule admits only `Index` reads of a
/// `cumulata` scan output — an `Index` result reading any other object
/// still rejects at the gate.
#[test]
fn reduce_result_must_read_a_scan() {
    let (types, tensor_ty, scalar_ty) = setup_scan_types(N as u64);
    let int_ty = types.primitive(radix_types::Primitive::Int);

    // result = x[0] — an Index read of the tensor param, not a scan.
    let primal = AirFunction {
        id: AirFunctionId(ARC5_LOSS.0),
        source: ARC5_LOSS,
        name: Symbol(8),
        params: vec![AirParam {
            value: AirValueId(0),
            source: ARC5_LOSS,
            name: Some(Symbol(3)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: int_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Index {
                        object: AirValueId(0),
                        index: AirValueId(1),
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
    let err = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(404),
        Symbol(84),
        &arc5_callee_info(),
        &FxHashMap::default(),
    )
    .expect_err("a non-scan Index result must fail closed");
    assert!(
        err.iter()
            .any(|e| matches!(e, ReverseAdError::ResultInvalid { issue, .. } if *issue == "reverse_ad_non_tensorop_result")),
        "expected reverse_ad_non_tensorop_result, got {err:?}"
    );
}
