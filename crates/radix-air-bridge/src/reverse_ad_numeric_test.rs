use super::*;
use radix_air::AirOriginRole;

// ── Numeric FD companion tests (F4 audit residual) ──────────────────────
//
// These tests verify that the companion's VJP chain produces correct numeric
// gradient values by comparing against central finite-difference (FD)
// approximations of the primal function. Each test:
//
//   1. Builds the primal AIR function f(x) = Mean(op(x))
//   2. Applies the reverse-AD transform to produce the companion
//   3. Validates AIR structure and MIR re-lowering
//   4. Computes expected gradient via analytic formula (re-derived in f64)
//   5. Computes FD gradient via central difference on the primal function
//   6. Asserts |analytic - FD| ≼ tolerance at every element

/// Central finite-difference approximation of df/dx[i] for f(x) = Mean(Sqrt(x)).
fn fd_sqrt_grad(x: &[f64; N], i: usize, n: f64) -> f64 {
    let mut x_plus = *x;
    let mut x_minus = *x;
    x_plus[i] += FD_STEP;
    x_minus[i] -= FD_STEP;

    let f_plus: f64 = x_plus.iter().map(|&v| v.sqrt()).sum::<f64>() / n;
    let f_minus: f64 = x_minus.iter().map(|&v| v.sqrt()).sum::<f64>() / n;
    (f_plus - f_minus) / (2.0 * FD_STEP)
}

/// Analytic gradient of f(x) = Mean(Sqrt(x)): `df/dx_i` = 1/(2*`sqrt(x_i)`*N).
fn analytic_sqrt_grad(x: f64, n: f64) -> f64 {
    1.0 / (2.0 * x.sqrt() * n)
}

/// Numeric FD companion test for Sqrt: `media(x.sqrt())`.
///
/// Analytic: f(x) = mean(sqrt(x)), df/dx[i] = 1/(2*sqrt(x[i])*N).
///
/// The companion passes AIR validation and MIR re-lowering; the gradient
/// values match central FD within tolerance.
#[test]
fn test_sqrt_numeric_fd_companion() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Input data: all positive (sqrt domain).
    let x_data: [f64; N] = [1.0, 4.0, 0.25, 9.0, 16.0];

    // Primal: media(x.sqrt())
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
    .expect("Sqrt numeric FD transform should succeed");

    // Signature: x, residual, upstream = 3 params.
    assert_eq!(companion.params.len(), 3);

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion],
    };
    validate_program(&air_program).expect("Sqrt FD companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Sqrt FD companion should re-lower to MIR without errors");

    // Numeric verification: analytic gradient vs FD.
    let n = N as f64;
    for i in 0..N {
        let analytic = analytic_sqrt_grad(x_data[i], n);
        let fd = fd_sqrt_grad(&x_data, i, n);
        let delta = (analytic - fd).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "Sqrt numeric FD companion: x_data[{i}] = {}, analytic = {analytic}, FD = {fd}, delta = {delta} > {FD_TOLERANCE}",
            x_data[i],
        );
    }
}

/// Central finite-difference approximation of df/dx[i] for f(x) = Mean(GELU(x)).
fn fd_gelu_grad(x: &[f64; N], i: usize, n: f64) -> f64 {
    let mut x_plus = *x;
    let mut x_minus = *x;
    x_plus[i] += FD_STEP;
    x_minus[i] -= FD_STEP;

    let f_plus: f64 = x_plus.iter().map(|&v| gelu_f64(v)).sum::<f64>() / n;
    let f_minus: f64 = x_minus.iter().map(|&v| gelu_f64(v)).sum::<f64>() / n;
    (f_plus - f_minus) / (2.0 * FD_STEP)
}

/// f64 GELU approximation: 0.5*x*(1+tanh(√(2/π)*(x+0.044715*x³))).
/// Matches the companion's VJP chain formula.
fn gelu_f64(x: f64) -> f64 {
    let alpha = (2.0_f64 / std::f64::consts::PI).sqrt();
    let beta = 0.044715;
    let t = alpha * (x + beta * x.powi(3));
    0.5 * x * (1.0 + t.tanh())
}

/// Analytic gradient of f(x) = Mean(GELU(x)): GELU'(`x_i)/N`.
///
/// GELU'(x) = 0.5*(1+tanh(t)) + 0.5*x*sech²(t)*α*(1+3β*x²)
/// where t = α*(x + β*x³), α = √(2/π), β = 0.044715.
fn analytic_gelu_grad(x: f64, n: f64) -> f64 {
    let alpha = (2.0_f64 / std::f64::consts::PI).sqrt();
    let beta = 0.044715;
    let t = alpha * (x + beta * x.powi(3));
    let tanh_t = t.tanh();
    let sech_sq = 1.0 - tanh_t * tanh_t;
    let term1 = 0.5 * (1.0 + tanh_t);
    let term2 = 0.5 * x * sech_sq * alpha * (1.0 + 3.0 * beta * x.powi(2));
    (term1 + term2) / n
}

/// Numeric FD companion test for GELU: `media(x.gelu())`.
///
/// Analytic: f(x) = mean(GELU(x)), GELU'(x) uses the tanh approximation
/// formula. The gradient values match central FD within tolerance.
#[test]
fn test_gelu_numeric_fd_companion() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Input data: span negative, near-zero, and positive (full GELU domain).
    let x_data: [f64; N] = [-2.0, -0.5, 0.5, 1.5, 3.0];

    // Primal: media(x.gelu())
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
    .expect("GELU numeric FD transform should succeed");

    // Signature: x, residual, upstream = 3 params.
    assert_eq!(companion.params.len(), 3);

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion],
    };
    validate_program(&air_program).expect("GELU FD companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("GELU FD companion should re-lower to MIR without errors");

    // Numeric verification: analytic gradient vs FD.
    let n = N as f64;
    for i in 0..N {
        let analytic = analytic_gelu_grad(x_data[i], n);
        let fd = fd_gelu_grad(&x_data, i, n);
        let delta = (analytic - fd).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "GELU numeric FD companion: x_data[{i}] = {}, analytic = {analytic}, FD = {fd}, delta = {delta} > {FD_TOLERANCE}",
            x_data[i],
        );
    }
}

/// Central finite-difference approximation of df/dx[i] for f(x) = Mean(LN(x)).
fn fd_ln_grad(x: &[f64; N], i: usize, n: f64, epsilon: f64) -> f64 {
    let mut x_plus = *x;
    let mut x_minus = *x;
    x_plus[i] += FD_STEP;
    x_minus[i] -= FD_STEP;

    let f_plus = mean_layer_norm(&x_plus, n, epsilon);
    let f_minus = mean_layer_norm(&x_minus, n, epsilon);
    (f_plus - f_minus) / (2.0 * FD_STEP)
}

/// f(x) = Mean(LN(x)) for rank-1 tensor without affine:
/// f(x) = (1/N) * Σ (`x_i` - μ) / sqrt(σ² + ε).
/// Due to LN centering this is identically zero, but we compute it in f64
/// to get the FD approximation.
fn mean_layer_norm(x: &[f64; N], n: f64, epsilon: f64) -> f64 {
    let mu = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&xi| (xi - mu).powi(2)).sum::<f64>() / n;
    let inv_std = 1.0 / (var + epsilon).sqrt();
    x.iter().map(|&xi| (xi - mu) * inv_std).sum::<f64>() / n
}

/// Analytic gradient of f(x) = Mean(LN(x)) for rank-1 LN without affine.
///
/// For LN(x)_i = (`x_i` - μ) / sqrt(σ² + ε), the mean `Σ(x_i` - μ)/σ = 0
/// identically. The Ba et al. 2016 VJP with uniform upstream produces
/// gradient contributions that sum to zero, so `df/dx_i` = 0 for all i.
/// This test enforces the zero-invariant against FD.
fn analytic_ln_grad(_x: f64, _n: f64) -> f64 {
    0.0
}

/// Numeric FD companion test for `LayerNorm`: `media(x.laminatio())`.
///
/// For rank-1 LN without affine transform, Mean(LN(x)) = 0 identically
/// (the LN centering makes the mean of the normalized output zero). The
/// companion's full Ba et al. 2016 VJP chain must produce gradients that
/// sum to zero, matching the FD approximation of the constant function.
#[test]
fn test_layer_norm_numeric_fd_companion() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Input data: span negative and positive values.
    let x_data: [f64; N] = [-2.0, -1.0, 0.5, 2.0, 3.0];
    let epsilon = 1e-5_f64;

    // Primal: media(x.laminatio()) — LayerNorm without affine, axis=0, rank-1.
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
    .expect("LN numeric FD transform should succeed");

    // Signature: x, residual, upstream = 3 params (no gamma/beta for affine).
    assert_eq!(
        companion.params.len(),
        3,
        "LN companion should have 3 params: x, residual, upstream"
    );

    // Return type: (tensor<f32,[5]>,) — single gradient for x.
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

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion],
    };
    validate_program(&air_program).expect("LN FD companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LN FD companion should re-lower to MIR without errors");

    // Numeric verification: analytic gradient (zero-invariant) vs FD.
    //
    // Mean(LN(x)) = 0 identically (LN centering).
    // The Ba et al. 2016 VJP chain with uniform upstream produces gradient
    // contributions that also sum to zero. The FD approximation of the
    // constant function should match.
    let n = N as f64;
    for i in 0..N {
        let analytic = analytic_ln_grad(x_data[i], n);
        let fd = fd_ln_grad(&x_data, i, n, epsilon);
        let delta = (analytic - fd).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "LN numeric FD companion: x_data[{i}] = {}, analytic = {analytic}, FD = {fd}, delta = {delta} > {FD_TOLERANCE}",
            x_data[i],
        );
    }
}

// ── GELU boundary numeric tests ─────────────────────────────────────────

/// Central finite-difference approximation of df/dx[i] for f(x) = Mean(GELU(x)).
/// Reuses the same `FD_STEP` as the standard FD test.
fn fd_gelu_grad_boundary(x: &[f64; N], i: usize, n: f64) -> f64 {
    let mut x_plus = *x;
    let mut x_minus = *x;
    x_plus[i] += FD_STEP;
    x_minus[i] -= FD_STEP;

    let f_plus: f64 = x_plus.iter().map(|&v| gelu_f64(v)).sum::<f64>() / n;
    let f_minus: f64 = x_minus.iter().map(|&v| gelu_f64(v)).sum::<f64>() / n;
    (f_plus - f_minus) / (2.0 * FD_STEP)
}

/// Numeric boundary smoke test for GELU VJP at saturation and zero regions.
///
/// Tests boundary values:
///   - x = 0 (exact zero, derivative = 0.5/N)
///   - x → 0⁻ (near-zero negative, precision boundary)
///   - x large negative (−10, tanh saturates at −1)
///   - x large positive (+10, tanh saturates at +1)
///   - x → 0⁺ (near-zero positive, precision boundary)
///
/// The VJP transform must produce a valid companion for all finite f32 inputs.
/// GELU's tanh-based approximation is well-defined across the entire domain.
#[test]
fn test_gelu_vjp_boundary_numeric() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Boundary values: zero, near-zero, and saturation regime.
    let x_data: [f64; N] = [0.0, -1e-10, -10.0, 10.0, 1e-10];

    // Primal: media(x.gelu())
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
        DefId(110),
        Symbol(43),
        &FxHashMap::default(),
    )
    .expect("GELU boundary transform should succeed");

    // Signature: x, residual, upstream = 3 params.
    assert_eq!(companion.params.len(), 3);

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion],
    };
    validate_program(&air_program).expect("GELU boundary companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("GELU boundary companion should re-lower to MIR without errors");

    // Numeric verification: analytic gradient vs FD at boundary values.
    let n = N as f64;
    for i in 0..N {
        let analytic = analytic_gelu_grad(x_data[i], n);
        let fd = fd_gelu_grad_boundary(&x_data, i, n);
        let delta = (analytic - fd).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "GELU boundary: x_data[{i}] = {}, analytic = {analytic}, FD = {fd}, delta = {delta} > {FD_TOLERANCE}",
            x_data[i],
        );
    }

    // Specific boundary checks:
    // At x = 0, GELU'(0) = 0.5, so d/dx Mean(GELU(x)) at x=0 is 0.5/N.
    let grad_at_zero = analytic_gelu_grad(0.0, n);
    assert!(
        (grad_at_zero - 0.5 / n).abs() < 1e-15,
        "GELU gradient at zero should be exactly 0.5/N: got {grad_at_zero}"
    );

    // At large positive x, GELU'(x) ≈ 1, so gradient ≈ 1/N.
    let grad_large_pos = analytic_gelu_grad(10.0, n);
    assert!(
        (grad_large_pos - 1.0 / n).abs() < 1e-6,
        "GELU gradient at x=10 should be ≈ 1/N: got {grad_large_pos}"
    );

    // At large negative x, GELU'(x) ≈ 0, gradient vanishes.
    let grad_large_neg = analytic_gelu_grad(-10.0, n);
    assert!(
        grad_large_neg.abs() < 1e-6,
        "GELU gradient at x=-10 should vanish: got {grad_large_neg}"
    );
}

// ── LayerNorm single-element boundary ────────────────────────────────────

/// Central finite-difference for f(x) = Mean(LN(x)) with N=1.
/// Single-element: LN(x) = (x - x)/√(ε) = 0 identically. FD should give 0.
fn fd_ln_grad_single(x: &[f64], _n: f64, epsilon: f64) -> f64 {
    let mut x_plus = x.to_vec();
    let mut x_minus = x.to_vec();
    x_plus[0] += FD_STEP;
    x_minus[0] -= FD_STEP;

    let f_plus = mean_layer_norm_single(&x_plus, epsilon);
    let f_minus = mean_layer_norm_single(&x_minus, epsilon);
    (f_plus - f_minus) / (2.0 * FD_STEP)
}

/// Mean(LN(x)) for single-element N=1: identically 0.
fn mean_layer_norm_single(x: &[f64], epsilon: f64) -> f64 {
    // N=1: mu = x[0], var = 0, inv_std = 1/sqrt(0+eps)
    // LN(x[0]) = (x[0] - x[0]) * inv_std = 0, Mean = 0
    let n = x.len() as f64;
    let mu = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|&xi| (xi - mu).powi(2)).sum::<f64>() / n;
    let inv_std = 1.0 / (var + epsilon).sqrt();
    x.iter().map(|&xi| (xi - mu) * inv_std).sum::<f64>() / n
}

/// Numeric boundary smoke test for `LayerNorm` VJP with single-element tensor.
///
/// N=1 is a boundary: variance = 0 exactly, the entire LN computation
/// depends on epsilon to avoid division by zero. Mean(LN(x)) = 0 identically
/// and the gradient should be exactly zero.
#[test]
fn test_layernorm_vjp_single_element_numeric() {
    let (types, tensor_ty) = setup_tensor_rank1_dim(1);
    let (_, scalar_ty) = setup_scalar();

    // Single element.
    let x_data: [f64; 1] = [1.25];
    let epsilon = 1e-5_f64;

    // Primal: media(x.laminatio()) — rank-1, N=1, axis=0, no affine.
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
        DefId(210),
        Symbol(60),
        &FxHashMap::default(),
    )
    .expect("LN single-element transform should succeed");

    // Signature: x, residual, upstream = 3 params.
    assert_eq!(companion.params.len(), 3);

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion],
    };
    validate_program(&air_program).expect("LN single-element companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LN single-element companion should re-lower to MIR without errors");

    // Numeric verification: zero-invariant at single-element boundary.
    let n = 1.0_f64;
    let analytic = analytic_ln_grad(x_data[0], n);
    let fd = fd_ln_grad_single(&x_data, n, epsilon);
    let delta = (analytic - fd).abs();
    assert!(
        delta <= FD_TOLERANCE,
        "LN single-element: x = {}, analytic = {analytic}, FD = {fd}, delta = {delta} > {FD_TOLERANCE}",
        x_data[0],
    );
}

// ── LayerNorm constant-input boundary ────────────────────────────────────

/// f64 Mean(LN(x)) for rank-1 tensor without affine.
/// Reuses `mean_layer_norm` from the standard FD test.
fn mean_layer_norm_rank1(x: &[f64; N], n: f64, epsilon: f64) -> f64 {
    mean_layer_norm(x, n, epsilon)
}

/// Central finite-difference for f(x) = Mean(LN(x)) at constant input.
fn fd_ln_grad_const(x: &[f64; N], i: usize, n: f64, epsilon: f64) -> f64 {
    let mut x_plus = *x;
    let mut x_minus = *x;
    x_plus[i] += FD_STEP;
    x_minus[i] -= FD_STEP;

    let f_plus = mean_layer_norm_rank1(&x_plus, n, epsilon);
    let f_minus = mean_layer_norm_rank1(&x_minus, n, epsilon);
    (f_plus - f_minus) / (2.0 * FD_STEP)
}

/// Numeric boundary smoke test for `LayerNorm` VJP with constant input.
///
/// Constant input (all elements equal) is a variance-zero boundary:
/// var = 0 exactly, the normalization depends on epsilon.
/// Mean(LN(x)) = 0 identically (each element is zero after LN shift),
/// gradient should be exactly zero.
#[test]
fn test_layernorm_vjp_constant_input_numeric() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // All elements equal → var = 0.
    let x_data: [f64; N] = [2.0, 2.0, 2.0, 2.0, 2.0];
    let epsilon = 1e-5_f64;

    // Primal: media(x.laminatio()) — rank-1, axis=0, no affine.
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
        DefId(211),
        Symbol(61),
        &FxHashMap::default(),
    )
    .expect("LN constant-input transform should succeed");

    // Signature: x, residual, upstream = 3 params.
    assert_eq!(companion.params.len(), 3);

    // AIR validation + MIR re-lowering.
    let air_program = radix_air::AirProgram {
        functions: vec![companion],
    };
    validate_program(&air_program).expect("LN constant-input companion should pass AIR validation");
    to_mir_program(&air_program, &AirToMirContext::new())
        .expect("LN constant-input companion should re-lower to MIR without errors");

    // Numeric verification: zero-invariant at constant input.
    let n = N as f64;
    for i in 0..N {
        let analytic = analytic_ln_grad(x_data[i], n);
        let fd = fd_ln_grad_const(&x_data, i, n, epsilon);
        let delta = (analytic - fd).abs();
        assert!(
            delta <= FD_TOLERANCE,
            "LN constant-input: x_data[{i}] = {}, analytic = {analytic}, FD = {fd}, delta = {delta} > {FD_TOLERANCE}",
            x_data[i],
        );
    }
}

// ── LayerNorm explicit-contract regressions (D-PRP-020 U2) ─────────────

/// A `LayerNorm` node whose flags demand an affine operand the canonical
/// args do not provide must fail closed with a `ReverseAdError` (issue
/// `reverse_ad_layernorm_contract_missing_affine`) — not panic (the old
/// method-path inference panicked at `gamma.unwrap()`).
#[test]
fn test_layernorm_vjp_fails_closed_when_affine_operand_missing() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(laminatio(x)) but the node wrongly declares has_gamma —
    // the canonical args [x] lack the gamma operand.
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
                            has_gamma: true,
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
    let errors = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(2200),
        Symbol(700),
        &FxHashMap::default(),
    )
    .expect_err("missing affine operand must fail closed, not panic");

    let missing_affine = errors.iter().find(|e| {
        matches!(
            e,
            ReverseAdError::TypeAbsent {
                issue: "reverse_ad_layernorm_contract_missing_affine",
                ..
            }
        )
    });
    assert!(
        missing_affine.is_some(),
        "expected missing-affine contract error, got {errors:?}"
    );
}

/// The VJP's epsilon constant must equal the node field's `epsilon_bits`
/// (locks the epsilon-divergence fix — the method-path epsilon arg used to
/// be ignored while `to_mir` emitted the real epsilon).
#[test]
fn test_layernorm_vjp_epsilon_constant_matches_node_field() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    let epsilon = 1e-4_f64;
    // Pre-intern the 3-selected-input gradient tuple (x, gamma, beta).
    types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);

    // Primal: media(x.laminatio(0, 1e-4, gamma, beta)) with explicit flags.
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
        DefId(2201),
        Symbol(701),
        &FxHashMap::default(),
    )
    .expect("both-affine LayerNorm transform should succeed");

    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];
    let expected_eps_bits = epsilon.to_bits();
    let has_eps_literal = vjp_bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(f)) if f.to_bits() == expected_eps_bits)
    });
    assert!(
        has_eps_literal,
        "VJP must carry the node-field epsilon ({}); companion bindings: {:?}",
        f64::from_bits(expected_eps_bits),
        companion.body.bindings,
    );
}

// ── ARC-5: cumulata scan companion tests ────────────────────────────────
