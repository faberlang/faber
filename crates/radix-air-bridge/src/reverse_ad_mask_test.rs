//! Guard-as-mask subset (unit-3F): padded lanes get exactly zero gradient.
//!
//! The live `Mul` VJP is the product rule `d(x·m)/dx = m`. A caller-built 0/1
//! mask therefore zeros the cotangent on every padded lane. These proofs
//! construct the unrolled AIR form directly — the unroll pass is pinned in
//! `air_unroll_test` — and do not widen the admitted op set.

#![expect(clippy::cast_precision_loss, clippy::float_cmp)]

use crate::AirToMirContext;
use handroll::FxHashMap;
use radix_air::reverse_ad::{
    CalleeCompanionInfo, ReverseAdError, transform_reverse_ad, transform_reverse_ad_with_combines,
};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirNameAllocator, AirOriginRole,
    AirParam, AirTensorOp, AirValueId, validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{IndexExpr, Primitive, TypeId};

use crate::reverse_ad_test_support::{
    FD_STEP, FD_TOLERANCE, evaluate_companion, evaluate_selected_companion,
};
use crate::test_support::{
    MASKED_LIFTED_COMBINE, dummy_def_id, dummy_symbol, make_span,
    masked_attention_scan_driver_primal, masked_callee_info, masked_scan_combine,
    masked_softmax_driver_primal, setup_masked_driver_types, setup_mul_mean_types,
};
use radix_air::reverse_ad::{
    ReverseAdFailedLaneCarrier, transform_reverse_ad_failable,
    transform_reverse_ad_failable_selected_ordered,
};

const MASK_N: usize = 4;

/// `loss(x, mask) = summa(x.multiplica(mask))` — the product-rule pin.
fn make_masked_sum_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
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
    }
}

/// `loss(x, mask) = media(x.multiplica(mask))` — the training-shaped oracle.
fn make_masked_mean_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                        op: AirTensorOp::Mul,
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
    }
}

/// `d(x·m)/dx = m`: a padded lane (`mask[i] = 0`) receives exactly zero
/// gradient, and live lanes receive exactly the mask itself (Sum + upstream 1).
#[test]
fn padded_lanes_receive_exactly_zero_gradient() {
    let (types, tensor_ty, scalar_ty) = setup_mul_mean_types(MASK_N as u64);
    let primal = make_masked_sum_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(300),
        Symbol(80),
        &FxHashMap::default(),
    )
    .expect("masked sum primal must generate a companion");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("masked-sum companion must pass AIR validation");
    crate::to_mir_program(&air_program, &AirToMirContext::new())
        .expect("masked-sum companion must re-lower to MIR");

    let x = vec![1.5, -2.0, 3.25, 9.0];
    let mask = vec![1.0, 1.0, 1.0, 0.0];
    let grads = evaluate_companion(
        &companion,
        &[x, mask.clone()],
        1.0,
        MASK_N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "companion returns (grad_x, grad_mask)");
    let dx = &grads[0];
    assert_eq!(dx.len(), MASK_N);
    assert_eq!(
        dx[3], 0.0,
        "padded lane must receive exactly zero gradient (d(x·m)/dx = m); got {dx:?}"
    );
    assert_eq!(
        dx, &mask,
        "product rule made visible: d sum(x·m) / dx == m (upstream 1)"
    );
}

#[test]
fn live_lanes_match_mean_oracle() {
    let (types, tensor_ty, scalar_ty) = setup_mul_mean_types(MASK_N as u64);
    let primal = make_masked_mean_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(301),
        Symbol(81),
        &FxHashMap::default(),
    )
    .expect("masked mean primal must generate a companion");

    let x = vec![2.0, 4.0, 6.0, 8.0];
    let mask = vec![1.0, 1.0, 0.0, 0.0];
    let grads = evaluate_companion(
        &companion,
        &[x, mask.clone()],
        1.0,
        MASK_N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let dx = &grads[0];
    let inv_n = 1.0 / MASK_N as f64;
    for i in 0..MASK_N {
        let expected = mask[i] * inv_n;
        assert_eq!(
            dx[i], expected,
            "mean oracle: d media(x·m)/dx[{i}] = m[{i}]/N; got {} want {expected}",
            dx[i]
        );
    }
    assert_eq!(dx[2], 0.0, "padded lane 2 must be exactly zero");
    assert_eq!(dx[3], 0.0, "padded lane 3 must be exactly zero");
}

#[test]
fn backward_only_op_stays_rejected_as_primal_op() {
    let (types, tensor_ty, _) = setup_mul_mean_types(MASK_N as u64);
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
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::LogSumExpVjp { axis: 0 },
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
    let mut names = AirNameAllocator::new();
    let errors = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(302),
        Symbol(82),
        &FxHashMap::default(),
    )
    .expect_err("LogSumExpVjp must stay outside the admitted AD op set");
    assert!(
        errors.iter().any(|err| matches!(
            err,
            ReverseAdError::OperationUnsupported {
                op: AirTensorOp::LogSumExpVjp { axis: 0 },
                ..
            }
        )),
        "LogSumExpVjp must remain reverse_ad_unsupported_op; got {errors:?}"
    );
}

// ── ARC-7: masked reduce/scan driver proofs ────────────────────────────
//
// The masked drivers (softmax/attention shapes) reach reverse AD and
// gradient-check end-to-end. The 0/1 masks are caller-built operands at the
// region boundary (standing 3F rule): every fixture passes the mask in as a
// parameter vector and no fixture constructs a mask inside the region.

/// Masked softmax-shaped MSE driver (ARC-7, reduction):
/// `loss(x, target, mask) = reducta(mask ⊙ (softmax(x) − target)², add, 0) / N`
/// — the mean is a sum reduction divided by N (the maskless ARC-6
/// shape plus the caller-built mask operand). Gradient-checks all three
/// operands against a central finite-difference oracle on the same serial
/// masked fold.
#[test]
fn masked_softmax_mse_driver_gradient_checks_with_caller_built_mask() {
    let (types, tensor_ty, scalar_ty, int_ty) = setup_masked_driver_types(MASK_N as u64);
    let combine = masked_scan_combine(scalar_ty);
    let primal = masked_softmax_driver_primal(tensor_ty, scalar_ty, int_ty, MASK_N as u64);

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(403),
        Symbol(83),
        &masked_callee_info(),
        &FxHashMap::from_iter([(MASKED_LIFTED_COMBINE, &combine)]),
    )
    .expect("masked softmax MSE driver must reach reverse AD");

    let x: Vec<f64> = (0..MASK_N).map(|i| 0.2 + 0.17 * i as f64).collect();
    let targets: Vec<f64> = (0..MASK_N)
        .map(|i| ((i as f64) / (MASK_N as f64)) * 0.5)
        .collect();
    let mask: Vec<f64> = vec![1.0, 1.0, 0.0, 0.0]; // caller-built at the boundary
    let replay_callees = std::collections::HashMap::from([(MASKED_LIFTED_COMBINE, combine)]);
    let grads = evaluate_companion(
        &companion,
        &[x.clone(), targets.clone(), mask.clone()],
        1.0,
        MASK_N,
        &std::collections::HashMap::new(),
        &replay_callees,
    );
    assert_eq!(
        grads.len(),
        3,
        "companion returns (grad_x, grad_target, grad_mask)"
    );

    // Independent oracle: mean(mask ⊙ (softmax(x) − target)²) with a
    // numerically stable softmax; central differences on all three inputs.
    let softmax = |xs: &[f64]| -> Vec<f64> {
        let max = xs.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = xs.iter().map(|&v| (v - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.iter().map(|&e| e / sum).collect()
    };
    let loss = |xs: &[f64], ts: &[f64], ms: &[f64]| -> f64 {
        let sm = softmax(xs);
        sm.iter()
            .zip(ts.iter())
            .zip(ms.iter())
            .map(|((y, t), m)| {
                let d = y - t;
                m * d * d
            })
            .sum::<f64>()
            / (MASK_N as f64)
    };
    for (param_idx, grad_row) in grads.iter().enumerate() {
        for j in 0..MASK_N {
            let mut xp = x.clone();
            let mut xm = x.clone();
            let mut tp = targets.clone();
            let mut tm = targets.clone();
            let mut mp = mask.clone();
            let mut mm = mask.clone();
            match param_idx {
                0 => {
                    xp[j] += FD_STEP;
                    xm[j] -= FD_STEP;
                }
                1 => {
                    tp[j] += FD_STEP;
                    tm[j] -= FD_STEP;
                }
                _ => {
                    mp[j] += FD_STEP;
                    mm[j] -= FD_STEP;
                }
            }
            let expected = (loss(&xp, &tp, &mp) - loss(&xm, &tm, &mm)) / (2.0 * FD_STEP);
            assert!(
                (grad_row[j] - expected).abs() < FD_TOLERANCE,
                "input {param_idx} d[{j}] = {} but finite difference says {expected}",
                grad_row[j]
            );
        }
    }
    // The mask's own gradient is the per-lane squared error / N.
    let sm = softmax(&x);
    for j in 0..MASK_N {
        let expected = (sm[j] - targets[j]).powi(2) / (MASK_N as f64);
        assert!(
            (grads[2][j] - expected).abs() < FD_TOLERANCE,
            "d/dmask[{j}] = {} but the oracle says {expected}",
            grads[2][j]
        );
    }
}

/// Masked attention-shaped scan driver (ARC-7, `cumulata`):
/// `loss(x, mask) = summa(mask ⊙ cumulata(x, add, 0))` — a masked cumulative
/// aggregation over the sequence. The scan adjoint is exact for the additive
/// combine: `dx[i] = Σ_{j≽i} mask[j]` (tail sum), so padded lanes receive
/// exactly zero gradient, and `dm[j] = cumsum(x)[j]`.
#[test]
fn masked_attention_scan_driver_gradient_checks_with_caller_built_mask() {
    let (types, tensor_ty, scalar_ty, _) = setup_masked_driver_types(MASK_N as u64);
    let combine = masked_scan_combine(scalar_ty);
    let primal = masked_attention_scan_driver_primal(tensor_ty, scalar_ty);

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(405),
        Symbol(85),
        &masked_callee_info(),
        &FxHashMap::from_iter([(MASKED_LIFTED_COMBINE, &combine)]),
    )
    .expect("masked attention scan driver must reach reverse AD");

    let x: Vec<f64> = (0..MASK_N).map(|i| -0.7 + 0.31 * i as f64).collect();
    let mask: Vec<f64> = vec![1.0, 1.0, 0.0, 0.0]; // caller-built at the boundary
    let replay_callees = std::collections::HashMap::from([(MASKED_LIFTED_COMBINE, combine)]);
    let grads = evaluate_companion(
        &companion,
        &[x.clone(), mask.clone()],
        1.0,
        MASK_N,
        &std::collections::HashMap::new(),
        &replay_callees,
    );
    assert_eq!(grads.len(), 2, "companion returns (grad_x, grad_mask)");

    // Exact oracle: dx[i] = Σ_{j≽i} mask[j]; dm[j] = y[j] (cumsum).
    let mut tail = 0.0;
    let mut cumsum: Vec<f64> = Vec::with_capacity(MASK_N);
    let mut acc = 0.0;
    for x_i in &x {
        acc += *x_i;
        cumsum.push(acc);
    }
    for i in (0..MASK_N).rev() {
        tail += mask[i];
        assert!(
            (grads[0][i] - tail).abs() < 1.0e-9,
            "dx[{i}] = {} but the exact tail-sum oracle says {tail}",
            grads[0][i]
        );
    }
    for j in 0..MASK_N {
        assert!(
            (grads[1][j] - cumsum[j]).abs() < 1.0e-9,
            "dm[{j}] = {} but the exact cumsum oracle says {}",
            grads[1][j],
            cumsum[j]
        );
    }
    assert_eq!(
        grads[0][2], 0.0,
        "padded lane 2 must receive exactly zero gradient"
    );
    assert_eq!(
        grads[0][3], 0.0,
        "padded lane 3 must receive exactly zero gradient"
    );

    // Independent finite-difference spot-check on the live lanes.
    let loss = |xs: &[f64], ms: &[f64]| -> f64 {
        let mut acc = 0.0;
        let mut total = 0.0;
        for i in 0..MASK_N {
            acc += xs[i];
            total += ms[i] * acc;
        }
        total
    };
    for j in 0..2 {
        let mut xp = x.clone();
        let mut xm = x.clone();
        xp[j] += FD_STEP;
        xm[j] -= FD_STEP;
        let expected = (loss(&xp, &mask) - loss(&xm, &mask)) / (2.0 * FD_STEP);
        assert!(
            (grads[0][j] - expected).abs() < FD_TOLERANCE,
            "dx[{j}] = {} but finite difference says {expected}",
            grads[0][j]
        );
    }
}

/// Decline path (impure capture): a masked-driver combine that was never
/// lifted has no companion, so the scan fails closed — the masked surface
/// widens nothing, and the diagnostic still names the combine (the capture
/// object) instead of silently admitting it.
#[test]
fn masked_driver_with_uncompanioned_combine_fails_closed_naming_the_combine() {
    let (types, tensor_ty, scalar_ty, int_ty) = setup_masked_driver_types(MASK_N as u64);
    let combine = masked_scan_combine(scalar_ty);
    let primal = masked_softmax_driver_primal(tensor_ty, scalar_ty, int_ty, MASK_N as u64);

    let mut names = AirNameAllocator::new();
    let errors = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(406),
        Symbol(86),
        // Empty companion map: the impure-capture combine was never lifted,
        // so it owns no companion on the AIR lane.
        &FxHashMap::default(),
        &FxHashMap::from_iter([(MASKED_LIFTED_COMBINE, &combine)]),
    )
    .expect_err("an uncompanioned combine on the masked driver must fail closed");
    let message = errors
        .iter()
        .find_map(|err| match err {
            ReverseAdError::ExpressionUnsupported { issue, message, .. }
                if *issue == "reverse_ad_scan_combine_no_companion" =>
            {
                Some(message)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("expected reverse_ad_scan_combine_no_companion; got {errors:?}"));
    assert!(
        message.contains("DefId(1073741826)"),
        "the decline must name the combine (capture object): {message}"
    );
    assert!(
        message.contains("capture-free and lifted"),
        "the decline must keep the capture-free/lifted requirement text: {message}"
    );
}

// ── AT1-2: failed-lane zero-gradient discipline ────────────────────────
//
// The AT1-1 failed-lane identity (`AirCompanionFailedLaneIdentity`: lane
// slot + typed lane-status carrier) is threaded through reverse AD at the
// carrier seam. The proofs pin three facts:
//   - every failed lane (lane status 0) receives an EXACT zero gradient
//     while successful lanes keep their nonzero gradient (product-rule
//     zero-mask discipline — no new VJP rule),
//   - a failed value consumed as a normal success operand — including by a
//     later companion op — is rejected fail-closed BEFORE any VJP runs
//     (`reverse_ad_failed_value_as_success_operand`), so a mask applied
//     after the value entered an op is never reachable,
//   - the carrier's typed identity must agree with the primal's actual
//     operands (named declines on operand/type/shape disagreement).

/// The failed value of the failable boundary fixture: `v = x + b`, guarded
/// by the caller-built 0/1 lane-status operand `lane`.
const AT1_2_LANE_STATUS: AirValueId = AirValueId(2);
const AT1_2_GUARDED: AirValueId = AirValueId(4);

/// AT1-2 failable-boundary fixture. `gated = true` is the disciplined
/// shape: the failed value is consumed only through the lane-status gate
/// `g = v * lane`, then reduced. `gated = false` consumes the failed value
/// directly as a success operand of the Sum — the shape the seam must
/// reject.
fn make_at1_2_failable_boundary_primal(
    tensor_ty: TypeId,
    scalar_ty: TypeId,
    gated: bool,
) -> AirFunction {
    let mut bindings = vec![AirBinding {
        value: AT1_2_GUARDED,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Add,
            args: vec![AirValueId(0), AirValueId(1)],
        },
        ty: tensor_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    }];
    let result = if gated {
        bindings.push(AirBinding {
            value: AirValueId(5),
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args: vec![AT1_2_GUARDED, AT1_2_LANE_STATUS],
            },
            ty: tensor_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
        bindings.push(AirBinding {
            value: AirValueId(6),
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Sum,
                args: vec![AirValueId(5)],
            },
            ty: scalar_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
        AirValueId(6)
    } else {
        bindings.push(AirBinding {
            value: AirValueId(5),
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Sum,
                args: vec![AT1_2_GUARDED],
            },
            ty: scalar_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
        AirValueId(5)
    };

    let tensor_param = |value: AirValueId, name: u32| AirParam {
        value,
        source: dummy_def_id(),
        name: Some(Symbol(name)),
        ty: tensor_ty,
        mode: radix_hir::HirParamMode::Owned,
        span: make_span(),
    };
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            tensor_param(AirValueId(0), 0),
            tensor_param(AirValueId(1), 1),
            tensor_param(AT1_2_LANE_STATUS, 2),
        ],
        body: AirBlock::new(bindings, Some(result), make_span()),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// The AT1-2 carrier: lane slot 2 of the boundary result (value, error,
/// lane status) with the tensor-typed lane-status identity.
fn at1_2_carrier(lane_ty: TypeId) -> ReverseAdFailedLaneCarrier {
    ReverseAdFailedLaneCarrier {
        identity: radix_air::AirCompanionFailedLaneIdentity {
            lane_slot: 2,
            lane_ty,
        },
        lane_status: AT1_2_LANE_STATUS,
        guarded_value: AT1_2_GUARDED,
    }
}

/// Type table for the AT1-2 fixtures: the 3-input gradient tuple must be
/// interned for the companion return type.
fn setup_at1_2_types() -> (radix_types::TypeTable, TypeId, TypeId) {
    let (mut types, tensor_ty, scalar_ty) = setup_mul_mean_types(MASK_N as u64);
    types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);
    (types, tensor_ty, scalar_ty)
}

#[test]
fn at1_2_failed_lanes_receive_exactly_zero_gradient() {
    let (types, tensor_ty, scalar_ty) = setup_at1_2_types();
    let primal = make_at1_2_failable_boundary_primal(tensor_ty, scalar_ty, true);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_failable(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(410),
        Symbol(90),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &at1_2_carrier(tensor_ty),
    )
    .expect("failable boundary primal must generate a masked companion");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("AT1-2 companion must pass AIR validation");
    crate::to_mir_program(&air_program, &AirToMirContext::new())
        .expect("AT1-2 companion must re-lower to MIR");

    // Evaluation order is unchanged: the primal gate Mul stays ahead of the
    // Sum in the replayed prefix, and the seam's zero-gradient mask is a
    // reverse-walk emission appended after them — nothing is reordered.
    let mul_positions: Vec<usize> = companion
        .body
        .bindings
        .iter()
        .enumerate()
        .filter_map(|(i, b)| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    ..
                }
            )
            .then_some(i)
        })
        .collect();
    let sum_pos = companion
        .body
        .bindings
        .iter()
        .position(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Sum,
                    ..
                }
            )
        })
        .expect("companion replays the primal Sum");
    assert!(
        mul_positions.len() >= 2,
        "gate Mul plus the seam zero-gradient mask: {mul_positions:?}"
    );
    assert!(
        mul_positions[0] < sum_pos,
        "primal gate Mul must stay before the Sum (evaluation order unchanged)"
    );
    assert!(
        mul_positions[1] > sum_pos,
        "the seam mask is a reverse-walk emission appended after the replay prefix"
    );

    let x = vec![1.5, -2.0, 3.25, 9.0];
    let b = vec![0.5, 0.25, -1.0, 2.0];
    let lane = vec![1.0, 1.0, 0.0, 0.0]; // lanes 2 and 3 failed
    let grads = evaluate_companion(
        &companion,
        &[x.clone(), b.clone(), lane.clone()],
        1.0,
        MASK_N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(
        grads.len(),
        3,
        "companion returns (grad_x, grad_b, grad_lane)"
    );

    // d sum((x+b)·lane)/dx = lane and d/db = lane: failed lanes are EXACTLY
    // zero (status 0), successful lanes keep the nonzero product rule.
    for (name, grad) in [("dx", &grads[0]), ("db", &grads[1])] {
        assert_eq!(grad[2], 0.0, "{name} failed lane 2 must be exactly zero");
        assert_eq!(grad[3], 0.0, "{name} failed lane 3 must be exactly zero");
        assert_eq!(grad[0], 1.0, "{name} success lane 0 keeps its gradient");
        assert_eq!(grad[1], 1.0, "{name} success lane 1 keeps its gradient");
    }
    // The lane-status operand's own gradient is the gated value v = x + b
    // on every lane (the loss genuinely depends on the status there).
    for j in 0..MASK_N {
        assert!(
            (grads[2][j] - (x[j] + b[j])).abs() < 1.0e-9,
            "dlane[{j}] = {} but the oracle says {}",
            grads[2][j],
            x[j] + b[j]
        );
    }
}

#[test]
fn at1_2_failed_value_as_success_operand_is_rejected_at_the_carrier_seam() {
    let (types, tensor_ty, scalar_ty) = setup_at1_2_types();
    let primal = make_at1_2_failable_boundary_primal(tensor_ty, scalar_ty, false);
    let mut names = AirNameAllocator::new();
    let errors = transform_reverse_ad_failable(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(411),
        Symbol(91),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &at1_2_carrier(tensor_ty),
    )
    .expect_err("a failed value consumed as a success operand must fail closed");
    let message = errors
        .iter()
        .find_map(|err| match err {
            ReverseAdError::ExpressionUnsupported { issue, message, .. }
                if *issue == "reverse_ad_failed_value_as_success_operand" =>
            {
                Some(message.clone())
            }
            _ => None,
        })
        .unwrap_or_else(|| {
            panic!("expected reverse_ad_failed_value_as_success_operand; got {errors:?}")
        });
    assert!(
        message.contains("lane slot 2"),
        "the decline must name the failed-lane identity it carries: {message}"
    );
    assert!(
        message.contains("consumed as a success operand") && message.contains("lane-status gate"),
        "the decline must name the seam fact and the one legal consumer: {message}"
    );
}

#[test]
fn at1_2_failed_value_in_a_later_companion_call_is_rejected_at_the_carrier_seam() {
    // Same rejection when the success consumer is a companion op (a Call
    // argument), not a tensor op: the failed value cannot enter a later
    // companion operation as a normal success.
    let (types, tensor_ty, scalar_ty) = setup_at1_2_types();
    let mut primal = make_at1_2_failable_boundary_primal(tensor_ty, scalar_ty, true);
    // Replace the gate Mul with a companioned Call consuming the failed
    // value directly: the callee owns a companion, so the call itself is
    // admissible — the seam, not the call gate, must decline it.
    for binding in &mut primal.body.bindings {
        if binding.value == AirValueId(5) {
            binding.expr = AirExpr::Call {
                callee: DefId(4242),
                args: vec![AT1_2_GUARDED, AT1_2_LANE_STATUS],
            };
        }
    }
    let callee_companions = FxHashMap::from_iter([(
        DefId(4242),
        CalleeCompanionInfo {
            companion_def_id: DefId(4243),
            func_sig_ret: types
                .find_tuple(&[tensor_ty, tensor_ty])
                .expect("2-gradient tuple is interned by the fixture setup"),
            param_count: 2,
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    )]);
    let mut names = AirNameAllocator::new();
    let errors = transform_reverse_ad_failable(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(412),
        Symbol(92),
        &callee_companions,
        &FxHashMap::default(),
        &at1_2_carrier(tensor_ty),
    )
    .expect_err("a failed value entering a later companion op must fail closed");
    assert!(
        errors.iter().any(|err| matches!(
            err,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_failed_value_as_success_operand",
                ..
            }
        )),
        "expected reverse_ad_failed_value_as_success_operand; got {errors:?}"
    );
}

#[test]
fn at1_2_carrier_disagreements_decline_named() {
    let (mut types, tensor_ty, scalar_ty) = setup_at1_2_types();

    // (a) Lane-status operand is not a primal parameter.
    let primal = make_at1_2_failable_boundary_primal(tensor_ty, scalar_ty, true);
    let mut carrier = at1_2_carrier(tensor_ty);
    carrier.lane_status = AirValueId(99);
    let errors = transform_reverse_ad_failable(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(413),
        Symbol(93),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &carrier,
    )
    .expect_err("a carrier operand that is not a boundary param must decline");
    assert!(
        errors.iter().any(|err| matches!(
            err,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_failed_lane_operand_absent",
                ..
            }
        )),
        "expected reverse_ad_failed_lane_operand_absent; got {errors:?}"
    );

    // (b) The AT1-1 identity's lane type disagrees with the operand type.
    let f32_id = types.primitive(Primitive::Float);
    let other_shape = types.intern_index(IndexExpr::Literal(MASK_N as u64 + 1));
    let other_lane_ty = types.tensor_with_shape(f32_id, other_shape);
    let errors = transform_reverse_ad_failable(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(414),
        Symbol(94),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &at1_2_carrier(other_lane_ty),
    )
    .expect_err("a typed identity that disagrees with the operand must decline");
    assert!(
        errors.iter().any(|err| matches!(
            err,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_failed_lane_type_mismatch",
                ..
            }
        )),
        "expected reverse_ad_failed_lane_type_mismatch; got {errors:?}"
    );

    // (c) The guarded value is not defined by the primal body.
    let mut carrier = at1_2_carrier(tensor_ty);
    carrier.guarded_value = AirValueId(99);
    let errors = transform_reverse_ad_failable(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(415),
        Symbol(95),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &carrier,
    )
    .expect_err("a carrier pointing at an undefined value must decline");
    assert!(
        errors.iter().any(|err| matches!(
            err,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_failed_value_absent",
                ..
            }
        )),
        "expected reverse_ad_failed_value_absent; got {errors:?}"
    );
}

#[test]
fn at1_2_success_only_surface_is_unchanged() {
    // The gated fixture still transforms through the historical
    // success-only entry with byte-identical behavior: no carrier, no seam
    // machinery, same companion shape (the standing mask tests own the
    // gradient proofs for that path).
    let (types, tensor_ty, scalar_ty) = setup_at1_2_types();
    let primal = make_at1_2_failable_boundary_primal(tensor_ty, scalar_ty, true);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(416),
        Symbol(96),
        &FxHashMap::default(),
    )
    .expect("success-only entry must keep admitting the gated fixture");
    assert_eq!(
        companion.params.len(),
        primal.params.len() + 2,
        "companion keeps the (params + residual + upstream) signature"
    );
}

// ── AT1-2 under a `wrt` selection ─────────────────────────────────────

const AT1_2_X: DefId = DefId(61);
const AT1_2_B: DefId = DefId(62);
const AT1_2_LANE: DefId = DefId(63);

/// The fixture with one source per parameter, so a `wrt` list can name them:
/// `x`, the frozen peer `b`, and the caller-built lane status.
fn at1_2_selectable_primal(tensor_ty: TypeId, scalar_ty: TypeId, gated: bool) -> AirFunction {
    let mut primal = make_at1_2_failable_boundary_primal(tensor_ty, scalar_ty, gated);
    for (param, source) in primal.params.iter_mut().zip([AT1_2_X, AT1_2_B, AT1_2_LANE]) {
        param.source = source;
    }
    primal
}

/// The replayed forward bindings a companion keeps: the guarded value, the
/// lane-status gate and the Sum, in primal order. Replay values follow the
/// companion's parameters in allocation order, one per primal binding.
fn at1_2_retained_replays(companion: &AirFunction) -> Vec<AirValueId> {
    let first = AirValueId(companion.params.last().expect("upstream").value.0 + 1);
    let replay_values = [first, AirValueId(first.0 + 1), AirValueId(first.0 + 2)];
    let retained: Vec<AirValueId> = companion
        .body
        .bindings
        .iter()
        .take_while(|binding| replay_values.contains(&binding.value))
        .map(|binding| binding.value)
        .collect();
    assert!(
        companion.body.bindings[retained.len()..]
            .iter()
            .all(|binding| !replay_values.contains(&binding.value)),
        "a replayed binding followed a gradient binding"
    );
    retained
}

/// The `Mul` bindings on the path from `root` that read `lane`: the seam
/// mask, the gate product, or a gate VJP term.
fn path_lane_products(companion: &AirFunction, root: AirValueId, lane: AirValueId) -> usize {
    fn values(expr: &AirExpr, out: &mut Vec<AirValueId>) {
        match expr {
            AirExpr::Copy(value) => out.push(*value),
            AirExpr::Literal(_) | AirExpr::Unit | AirExpr::ShapeSize { .. } => {}
            AirExpr::Unary { operand, .. } => out.push(*operand),
            AirExpr::Binary { lhs, rhs, .. } => out.extend([*lhs, *rhs]),
            AirExpr::TensorOp { args, .. }
            | AirExpr::ScaledContraction { args, .. }
            | AirExpr::RoutedContraction { args, .. }
            | AirExpr::Call { args, .. } => out.extend(args.iter().copied()),
            AirExpr::Array(values) | AirExpr::Tuple(values) => out.extend(values.iter().copied()),
            other => panic!("unexpected companion node {other:?}"),
        }
    }
    let defs: FxHashMap<AirValueId, &AirExpr> = companion
        .body
        .bindings
        .iter()
        .map(|binding| (binding.value, &binding.expr))
        .collect();
    let mut pending = vec![root];
    let mut seen = FxHashMap::default();
    let mut products = 0;
    while let Some(value) = pending.pop() {
        if value == lane || seen.insert(value, ()).is_some() {
            continue;
        }
        // A companion parameter is a path leaf.
        let Some(expr) = defs.get(&value) else {
            continue;
        };
        if let AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } = expr
            && args.len() == 2
            && args.contains(&lane)
        {
            products += 1;
        }
        values(expr, &mut pending);
    }
    products
}

fn at1_2_inputs() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    // Lanes 2 and 3 failed.
    (
        vec![1.5, -2.0, 3.25, 9.0],
        vec![0.5, 0.25, -1.0, 2.0],
        vec![1.0, 1.0, 0.0, 0.0],
    )
}

#[test]
fn at1_2_selected_companion_keeps_the_guarded_replay_and_zeroes_failed_lanes() {
    let (types, tensor_ty, scalar_ty) = setup_at1_2_types();
    let primal = at1_2_selectable_primal(tensor_ty, scalar_ty, true);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_failable_selected_ordered(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(417),
        Symbol(97),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &at1_2_carrier(tensor_ty),
        &[AT1_2_X],
    )
    .expect("a selected failable boundary primal generates a masked companion");
    assert_eq!(
        *types.get(companion.return_ty),
        radix_types::Type::Tuple(vec![tensor_ty]),
        "only the selected parameter keeps a gradient slot"
    );

    // The guarded value and the lane-status gate stay replayed (the Sum's VJP
    // fills the gate's shape); only the Sum itself, which no VJP reads, goes.
    let retained = at1_2_retained_replays(&companion);
    assert_eq!(
        retained.len(),
        2,
        "the guarded value and the gate are replayed"
    );
    assert!(matches!(
        &companion.body.bindings[0].expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Add,
            ..
        }
    ));
    let lane = companion.params.last().expect("upstream").value;
    let AirExpr::Tuple(slots) = &companion.body.bindings.last().expect("result").expr else {
        panic!("expected a tuple result");
    };
    assert_eq!(slots.len(), 1, "the companion returns (grad_x,)");
    // The sum's VJP hands the masked cotangent straight to `x`, so the slot is a
    // `Copy` of the seam mask.
    let AirExpr::Copy(masked) = &companion
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == slots[0])
        .expect("the gradient slot is a body binding")
        .expr
    else {
        panic!("the gradient slot passes the masked cotangent through");
    };
    let seam_mask = &companion
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == *masked)
        .expect("the seam mask is a body binding")
        .expr;
    assert!(
        matches!(
            seam_mask,
            AirExpr::TensorOp { op: AirTensorOp::Mul, args } if args.len() == 2 && args.contains(&lane)
        ),
        "the selected gradient is the seam mask Mul(cotangent, lane_status): {seam_mask:?}"
    );

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("the selected AT1-2 companion passes AIR validation");
    crate::to_mir_program(&air_program, &AirToMirContext::new())
        .expect("the selected AT1-2 companion re-lowers to MIR");

    let (x, b, lane) = at1_2_inputs();
    let grads = evaluate_selected_companion(
        &companion,
        &[x, b, lane],
        1.0,
        MASK_N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 1, "the companion returns (grad_x,)");
    assert_eq!(
        grads[0],
        [1.0, 1.0, 0.0, 0.0],
        "failed lanes are exactly zero"
    );
}

#[test]
fn at1_2_selected_companion_keeps_each_selected_gradients_seam_mask() {
    let (types, tensor_ty, scalar_ty) = setup_at1_2_types();
    let primal = at1_2_selectable_primal(tensor_ty, scalar_ty, true);
    let mut names = AirNameAllocator::new();
    // Written order `["lane", "x"]`: the lane gradient reads the guarded
    // value, and the frozen peer `b` keeps no slot.
    let companion = transform_reverse_ad_failable_selected_ordered(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(418),
        Symbol(98),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &at1_2_carrier(tensor_ty),
        &[AT1_2_LANE, AT1_2_X],
    )
    .expect("a selected failable boundary primal generates a masked companion");
    assert_eq!(
        *types.get(companion.return_ty),
        radix_types::Type::Tuple(vec![tensor_ty, tensor_ty]),
        "the written wrt order lays the slots out"
    );
    assert_eq!(at1_2_retained_replays(&companion).len(), 2);
    let lane = companion.params.last().expect("upstream").value;
    let root = companion.body.result.expect("result");
    // The path from the result reads the lane status three times: the replayed
    // gate (the Sum's fill carries its shape), the gate product `fill ⊙ lane`
    // that becomes the guarded value's cotangent, and the seam mask behind
    // `dx`. `dlane = fill ⊙ v` reads none.
    assert_eq!(path_lane_products(&companion, root, lane), 3);

    let (x, b, lane) = at1_2_inputs();
    let grads = evaluate_selected_companion(
        &companion,
        &[x.clone(), b.clone(), lane.clone()],
        1.0,
        MASK_N,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "the companion returns (grad_lane, grad_x)");
    for j in 0..MASK_N {
        assert!(
            (grads[0][j] - (x[j] + b[j])).abs() < 1.0e-9,
            "dlane[{j}] = {} but the oracle says {}",
            grads[0][j],
            x[j] + b[j]
        );
    }
    assert_eq!(
        grads[1],
        [1.0, 1.0, 0.0, 0.0],
        "dx failed lanes are exactly zero"
    );
}

#[test]
fn at1_2_selected_companion_still_rejects_a_failed_value_used_as_success_operand() {
    let (types, tensor_ty, scalar_ty) = setup_at1_2_types();
    let primal = at1_2_selectable_primal(tensor_ty, scalar_ty, false);
    let errors = transform_reverse_ad_failable_selected_ordered(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(419),
        Symbol(99),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &at1_2_carrier(tensor_ty),
        &[AT1_2_X],
    )
    .expect_err("a failed value consumed as a success operand must fail closed under a selection");
    assert!(
        errors.iter().any(|err| matches!(
            err,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_failed_value_as_success_operand",
                ..
            }
        )),
        "expected reverse_ad_failed_value_as_success_operand; got {errors:?}"
    );
}
