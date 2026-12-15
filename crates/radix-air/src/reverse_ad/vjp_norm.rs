//! Composite normalization and positional-encoding VJP rules (`RmsNorm`,
//! `LayerNorm`, `Rope`).
//!
//! Each rule operates on [`VjpEmitter`] and [`OperandVjp`] and is dispatched
//! from `reverse_ad::vjp::ReverseWalk::dispatch_tensor_op_operand`.

use crate::{AirBinOp, AirExpr, AirTensorOp, AirValueId};
use handroll::FxHashMap;
use radix_lexer::Span;
use radix_types::{IndexExpr, Type, TypeId, TypeTable, i64s_from_literal_index};

use super::type_helpers::{
    is_tensor_type, layer_norm_affine_reduce_axis, reduced_tensor_type_after_axis, shape_size_expr,
    tensor_element_type, tensor_rank_known,
};
use super::types::ReverseAdError;
use super::vjp::{VjpEmitter, reverse_ad_contract_error};
use super::vjp_ops::OperandVjp;

/// Contract parameters carried on an `AirTensorOp::LayerNorm` node.
pub(super) struct LayerNormSpec {
    pub(super) axis: i64,
    pub(super) epsilon_bits: u64,
    pub(super) has_gamma: bool,
    pub(super) has_beta: bool,
}

struct LayerNormStats {
    n_literal: AirValueId,
    inv_std_val: AirValueId,
    y_norm: AirValueId,
}

// ── RMSNorm VJP ─────────────────────────────────────────────────────────

struct RmsNormValidated {
    rank: i64,
    axis: i64,
    gamma_ty: TypeId,
    elem_ty: TypeId,
    reduced_ty: TypeId,
    n_expr: AirExpr,
}

impl RmsNormValidated {
    fn emit_sum(&self, emitter: &mut VjpEmitter<'_>, input: AirValueId, span: Span) -> AirValueId {
        let op = if self.rank == 1 {
            AirTensorOp::Sum
        } else {
            AirTensorOp::SumAxis { axis: self.axis }
        };
        emitter.emit_tensor_op(op, vec![input], self.reduced_ty, span)
    }

    fn emit_binary(
        &self,
        emitter: &mut VjpEmitter<'_>,
        scalar_op: AirBinOp,
        tensor_op: AirTensorOp,
        lhs: AirValueId,
        rhs: AirValueId,
        span: Span,
    ) -> AirValueId {
        if self.rank == 1 {
            emitter.emit_binary(scalar_op, lhs, rhs, self.reduced_ty, span)
        } else {
            emitter.emit_tensor_op(tensor_op, vec![lhs, rhs], self.reduced_ty, span)
        }
    }
}

fn validate_rms_norm_contract(
    axis: i64,
    gamma: AirValueId,
    x_ty: TypeId,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
    types: &TypeTable,
    span: Span,
) -> Result<RmsNormValidated, Vec<ReverseAdError>> {
    let rank = tensor_rank_known(x_ty, types).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_rms_norm_rank",
            "RmsNorm VJP requires a tensor with a statically known rank",
            span,
        )
    })?;
    if !(1..=2).contains(&rank) {
        return Err(reverse_ad_contract_error(
            "reverse_ad_rms_norm_rank",
            format!("RmsNorm VJP supports rank 1 or 2, got rank {rank}"),
            span,
        ));
    }
    if axis < 0 || axis != rank - 1 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_rms_norm_axis",
            format!("RmsNorm VJP requires the forward last axis, got axis {axis} for rank {rank}"),
            span,
        ));
    }
    let axis_usize = usize::try_from(axis).map_err(|_| {
        reverse_ad_contract_error(
            "reverse_ad_rms_norm_axis",
            format!("RmsNorm VJP axis {axis} does not fit the host index type"),
            span,
        )
    })?;
    let gamma_ty = replay_type_map.get(&gamma).copied().ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!("no replay type recorded for RmsNorm gamma a{}", gamma.0),
            issue: "reverse_ad_missing_replay_type",
            span,
        }]
    })?;
    if !is_tensor_type(gamma_ty, types) {
        return Err(reverse_ad_contract_error(
            "reverse_ad_rms_norm_gamma",
            "RmsNorm VJP requires a tensor gamma operand",
            span,
        ));
    }

    let elem_ty = tensor_element_type(x_ty, types);
    let reduced_ty = if rank == 1 {
        elem_ty
    } else {
        reduced_tensor_type_after_axis(x_ty, axis_usize, types).ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: format!(
                    "RmsNorm VJP requires an interned per-row type for SumAxis(axis={axis})"
                ),
                issue: "reverse_ad_rms_norm_missing_reduced_type",
                span,
            }]
        })?
    };
    let n_expr = shape_size_expr(x_ty, Some(axis), types).ok_or_else(|| {
        vec![ReverseAdError::MeanElementCountAbsent {
            message: format!("RmsNorm VJP requires a known size for axis {axis}"),
            issue: "reverse_ad_rms_norm_requires_known_axis_size",
            span,
        }]
    })?;

    Ok(RmsNormValidated {
        rank,
        axis,
        gamma_ty,
        elem_ty,
        reduced_ty,
        n_expr,
    })
}

/// Emit the VJP for the forward `RMSNorm` composition:
/// `y = x * r * gamma`, where `r = 1 / sqrt(mean(x²) + eps)`.
///
/// The reduction follows the forward's last-axis geometry. Rank one uses the
/// scalar `Sum` path; rank two uses `SumAxis(axis)` and keeps the per-row
/// reduced tensor until `Fill` broadcasts it back to `[B, D]`. This is the
/// chain-rule expansion of the mean/rsqrt composition, not a fused or guessed
/// normalization derivative.
pub(super) fn emit_rms_norm_vjp(
    emitter: &mut VjpEmitter<'_>,
    axis: i64,
    epsilon_bits: u64,
    gamma: AirValueId,
    target: OperandVjp,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    let x = target.arg;
    let x_ty = target.grad_ty;
    let upstream = target.upstream;
    let span = target.span;
    let spec = validate_rms_norm_contract(axis, gamma, x_ty, replay_type_map, emitter.types, span)?;

    let squared = emitter.emit_tensor_op(AirTensorOp::Mul, vec![x, x], x_ty, span);
    let sum_squared = spec.emit_sum(emitter, squared, span);
    let n_value = emitter.emit(spec.n_expr.clone(), spec.elem_ty, span);
    let mean_squared = spec.emit_binary(
        emitter,
        AirBinOp::Div,
        AirTensorOp::Div,
        sum_squared,
        n_value,
        span,
    );
    let epsilon = emitter.emit_float(f64::from_bits(epsilon_bits), spec.elem_ty, span);
    let mean_plus_epsilon = spec.emit_binary(
        emitter,
        AirBinOp::Add,
        AirTensorOp::Add,
        mean_squared,
        epsilon,
        span,
    );
    let rms = emitter.emit_tensor_op(
        AirTensorOp::Sqrt,
        vec![mean_plus_epsilon],
        spec.reduced_ty,
        span,
    );
    let one = emitter.emit_float(1.0, spec.elem_ty, span);
    let inverse_rms = spec.emit_binary(emitter, AirBinOp::Div, AirTensorOp::Div, one, rms, span);
    let inverse_rms_broadcast =
        emitter.emit_tensor_op(AirTensorOp::Fill, vec![x, inverse_rms], x_ty, span);
    let gamma_broadcast = emitter.emit_tensor_op(AirTensorOp::Fill, vec![x, gamma], x_ty, span);

    // p = dy * gamma is the cotangent of the normalized value before the
    // input-dependent scale. Its dot product with x supplies dr/dx.
    let dy_gamma = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![upstream, gamma_broadcast],
        x_ty,
        span,
    );
    let dy_gamma_x = emitter.emit_tensor_op(AirTensorOp::Mul, vec![dy_gamma, x], x_ty, span);
    let dot = spec.emit_sum(emitter, dy_gamma_x, span);
    let dot_over_n = spec.emit_binary(emitter, AirBinOp::Div, AirTensorOp::Div, dot, n_value, span);
    let dot_over_n_broadcast =
        emitter.emit_tensor_op(AirTensorOp::Fill, vec![x, dot_over_n], x_ty, span);
    let inverse_rms_squared = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![inverse_rms_broadcast, inverse_rms_broadcast],
        x_ty,
        span,
    );
    let inverse_rms_cubed = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![inverse_rms_squared, inverse_rms_broadcast],
        x_ty,
        span,
    );
    let primary = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![dy_gamma, inverse_rms_broadcast],
        x_ty,
        span,
    );
    let x_inverse_rms_cubed =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![x, inverse_rms_cubed], x_ty, span);
    let correction = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![x_inverse_rms_cubed, dot_over_n_broadcast],
        x_ty,
        span,
    );
    let dx = emitter.emit_tensor_op(AirTensorOp::Sub, vec![primary, correction], x_ty, span);
    emitter.accumulate(x, dx, x_ty, span);

    let dgamma_scaled = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![upstream, inverse_rms_broadcast],
        x_ty,
        span,
    );
    let dgamma_per_element =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![dgamma_scaled, x], x_ty, span);
    let dgamma_expr = if spec.rank == 1 {
        AirExpr::Copy(dgamma_per_element)
    } else {
        AirExpr::TensorOp {
            op: AirTensorOp::SumAxis { axis: 0 },
            args: vec![dgamma_per_element],
        }
    };
    let dgamma = emitter.emit(dgamma_expr, spec.gamma_ty, span);
    emitter.accumulate(gamma, dgamma, spec.gamma_ty, span);
    Ok(())
}

// ── RoPE VJP ────────────────────────────────────────────────────────────

/// Build the alternating sign tensor used to conjugate a positive-position
/// `RoPE` into its inverse. With `D = diag(1, -1, 1, -1, ...)`,
/// `D * R(pos) * D = R(-pos)`: the cosine terms stay unchanged while the sine
/// terms change sign. The mask resets at each row so rank-2 tensors use the
/// same consecutive-pair layout as `Rope`.
pub(super) fn emit_rope_sign_mask(
    emitter: &mut VjpEmitter<'_>,
    x_ty: TypeId,
    span: Span,
) -> Result<AirValueId, Vec<ReverseAdError>> {
    let shape = match emitter.types.get(x_ty) {
        Type::Tensor(_, shape) => *shape,
        _ => {
            return Err(reverse_ad_contract_error(
                "reverse_ad_rope_shape",
                "Rope VJP requires a tensor input shape for the inverse sign mask",
                span,
            ));
        }
    };
    let dims = i64s_from_literal_index(shape, emitter.types).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_rope_shape",
            "Rope VJP requires literal tensor dimensions for the inverse sign mask",
            span,
        )
    })?;
    let width = dims
        .last()
        .copied()
        .filter(|width| *width > 0)
        .and_then(|width| usize::try_from(width).ok())
        .ok_or_else(|| {
            reverse_ad_contract_error(
                "reverse_ad_rope_shape",
                "Rope VJP requires a positive last-axis extent for the inverse sign mask",
                span,
            )
        })?;
    let element_count = dims
        .iter()
        .try_fold(1_usize, |count, dim| {
            usize::try_from(*dim).ok()?.checked_mul(count)
        })
        .ok_or_else(|| {
            reverse_ad_contract_error(
                "reverse_ad_rope_shape",
                "Rope VJP tensor dimensions overflow the inverse sign mask",
                span,
            )
        })?;
    let elem_ty = tensor_element_type(x_ty, emitter.types);
    (0..emitter.types.type_count())
        .map(|index| {
            // TypeId is a u32-by-design id; the type arena is bounded well
            // below u32::MAX in any compiled program.
            #[expect(clippy::cast_possible_truncation)]
            TypeId(index as u32)
        })
        .find(|&ty| {
            matches!(emitter.types.get(ty), Type::Array(element) if emitter.types.equals(*element, elem_ty))
        })
        .ok_or_else(|| {
            reverse_ad_contract_error(
                "reverse_ad_rope_shape",
                "Rope VJP requires an interned scalar array type for the inverse sign mask",
                span,
            )
        })?;
    let mut elements = Vec::with_capacity(element_count);
    for ordinal in 0..element_count {
        let sign = if ordinal % width % 2 == 0 { 1.0 } else { -1.0 };
        elements.push(emitter.emit_float(sign, elem_ty, span));
    }
    // The mask participates in tensor arithmetic, so preserve its full shape.
    // A list-valued mask reaches the runner as a scalar array, not as a tensor.
    Ok(emitter.emit(AirExpr::Array(elements), x_ty, span))
}

/// Emit the adjoint of the explicit consecutive-pair `RoPE` rotation without
/// materializing a negative MIR position. The positive-position rotation is
/// conjugated by an alternating elementwise sign mask, which negates only its
/// sine component while preserving its cosine component. The caller-owned
/// `rope_table` operand is carried through the inverse unchanged: it is a
/// non-differentiated data operand, so the companion reuses the replayed
/// primal table rather than synthesizing or dropping it.
pub(super) fn emit_rope_vjp(
    emitter: &mut VjpEmitter<'_>,
    pos: i64,
    dim: i64,
    rope_table: AirValueId,
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    let x = target.arg;
    let x_ty = target.grad_ty;
    let span = target.span;
    let rank = tensor_rank_known(x_ty, emitter.types).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_rope_rank",
            "Rope VJP requires a tensor with a statically known rank",
            span,
        )
    })?;
    if !(1..=2).contains(&rank) {
        return Err(reverse_ad_contract_error(
            "reverse_ad_rope_rank",
            format!("Rope VJP supports rank 1 or 2, got rank {rank}"),
            span,
        ));
    }
    if dim <= 0 || dim % 2 != 0 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_rope_dim",
            format!("Rope VJP requires a positive even dim, got {dim}"),
            span,
        ));
    }
    if pos < 0 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_rope_position",
            format!("Rope VJP requires a non-negative position, got {pos}"),
            span,
        ));
    }

    let mask = emit_rope_sign_mask(emitter, x_ty, span)?;
    let masked_upstream =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![target.upstream, mask], x_ty, span);
    let rotated = emitter.emit_tensor_op(
        AirTensorOp::Rope { pos, dim },
        vec![masked_upstream, rope_table],
        x_ty,
        span,
    );
    let inverse = emitter.emit_tensor_op(AirTensorOp::Mul, vec![rotated, mask], x_ty, span);
    emitter.accumulate(x, inverse, x_ty, span);
    Ok(())
}

// ── LayerNorm VJP ───────────────────────────────────────────────────────

fn resolve_layer_norm_affine_args(
    spec: &LayerNormSpec,
    args: &[AirValueId],
    span: Span,
) -> Result<(Option<AirValueId>, Option<AirValueId>), Vec<ReverseAdError>> {
    // Explicit contract: axis/epsilon/has_gamma/has_beta come exclusively from
    // the node fields; affine operands are positional in the canonical AIR
    // layout [x, gamma?, beta?]. No arity-based layout inference.
    let gamma = if spec.has_gamma {
        Some(args.get(1).copied().ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: "LayerNorm node declares has_gamma but the canonical args lack the gamma operand".to_owned(),
                issue: "reverse_ad_layernorm_contract_missing_affine",
                span,
            }]
        })?)
    } else {
        None
    };
    let beta = if spec.has_beta {
        let beta_idx = if spec.has_gamma { 2 } else { 1 };
        Some(args.get(beta_idx).copied().ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail:
                    "LayerNorm node declares has_beta but the canonical args lack the beta operand"
                        .to_owned(),
                issue: "reverse_ad_layernorm_contract_missing_affine",
                span,
            }]
        })?)
    } else {
        None
    };
    Ok((gamma, beta))
}

fn emit_layer_norm_stats(
    emitter: &mut VjpEmitter<'_>,
    spec: &LayerNormSpec,
    target: OperandVjp,
) -> Result<LayerNormStats, Vec<ReverseAdError>> {
    let x = target.arg;
    let grad_ty = target.grad_ty;
    let span = target.span;
    let axis = spec.axis;
    let epsilon = f64::from_bits(spec.epsilon_bits);
    let n_expr = shape_size_expr(grad_ty, Some(axis), emitter.types).ok_or_else(|| {
        vec![ReverseAdError::MeanElementCountAbsent {
            message: format!("LayerNorm VJP requires statically known size for axis {axis}"),
            issue: "reverse_ad_layernorm_requires_known_axis_size",
            span,
        }]
    })?;
    let elem_ty = tensor_element_type(grad_ty, emitter.types);

    let n_literal = emitter.emit(n_expr, grad_ty, span);
    let sum_x = emitter.emit_tensor_op(AirTensorOp::SumAxis { axis }, vec![x], grad_ty, span);
    let mean_val = emitter.emit_tensor_op(AirTensorOp::Div, vec![sum_x, n_literal], grad_ty, span);
    let mean_broadcast =
        emitter.emit_tensor_op(AirTensorOp::Fill, vec![x, mean_val], grad_ty, span);
    let centered = emitter.emit_tensor_op(AirTensorOp::Sub, vec![x, mean_broadcast], grad_ty, span);
    let centered_sq =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![centered, centered], grad_ty, span);
    let sum_sq = emitter.emit_tensor_op(
        AirTensorOp::SumAxis { axis },
        vec![centered_sq],
        grad_ty,
        span,
    );
    let var_val = emitter.emit_tensor_op(AirTensorOp::Div, vec![sum_sq, n_literal], grad_ty, span);
    let eps_literal = emitter.emit_float(epsilon, elem_ty, span);
    let var_plus_eps =
        emitter.emit_tensor_op(AirTensorOp::Add, vec![var_val, eps_literal], grad_ty, span);
    let std_val = emitter.emit_tensor_op(AirTensorOp::Sqrt, vec![var_plus_eps], grad_ty, span);
    let one_literal = emitter.emit_float(1.0, elem_ty, span);
    let inv_std_val =
        emitter.emit_tensor_op(AirTensorOp::Div, vec![one_literal, std_val], grad_ty, span);
    let inv_std_broadcast = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![centered, inv_std_val],
        grad_ty,
        span,
    );
    let y_norm = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![centered, inv_std_broadcast],
        grad_ty,
        span,
    );

    Ok(LayerNormStats {
        n_literal,
        inv_std_val,
        y_norm,
    })
}

fn is_rank_at_least_two_tuple(ty: TypeId, types: &TypeTable) -> bool {
    let Type::Tensor(_, shape) = types.get(ty) else {
        return false;
    };
    matches!(types.get_index(*shape), IndexExpr::Tuple(dims) if dims.len() >= 2)
}

fn emit_layer_norm_dx(
    emitter: &mut VjpEmitter<'_>,
    axis: i64,
    gamma: Option<AirValueId>,
    stats: &LayerNormStats,
    target: OperandVjp,
) {
    let x = target.arg;
    let dy = target.upstream;
    let grad_ty = target.grad_ty;
    let span = target.span;

    let dy_norm = match gamma {
        Some(gamma_val) => {
            // For rank-2 LN (axis > 0), gamma is rank-1 [D] but dy is rank-2
            // [B, D]; broadcast gamma via Fill before elementwise multiply.
            // For rank-1 LN, dy and gamma are same-shape.
            let gamma_bc = if is_rank_at_least_two_tuple(grad_ty, emitter.types) {
                emitter.emit_tensor_op(AirTensorOp::Fill, vec![dy, gamma_val], grad_ty, span)
            } else {
                gamma_val
            };
            emitter.emit_tensor_op(AirTensorOp::Mul, vec![dy, gamma_bc], grad_ty, span)
        }
        None => dy,
    };

    let sum_dy =
        emitter.emit_tensor_op(AirTensorOp::SumAxis { axis }, vec![dy_norm], grad_ty, span);
    let dy_y = emitter.emit_tensor_op(AirTensorOp::Mul, vec![dy_norm, stats.y_norm], grad_ty, span);
    let sum_dy_y = emitter.emit_tensor_op(AirTensorOp::SumAxis { axis }, vec![dy_y], grad_ty, span);
    let inv_std_scalar = emitter.emit(AirExpr::Copy(stats.inv_std_val), grad_ty, span);
    let inv_std_broadcast = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![dy_norm, inv_std_scalar],
        grad_ty,
        span,
    );
    let sum_dy_over_n = emitter.emit_tensor_op(
        AirTensorOp::Div,
        vec![sum_dy, stats.n_literal],
        grad_ty,
        span,
    );
    let sum_dy_n_broadcast = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![dy_norm, sum_dy_over_n],
        grad_ty,
        span,
    );
    let sum_dy_y_over_n = emitter.emit_tensor_op(
        AirTensorOp::Div,
        vec![sum_dy_y, stats.n_literal],
        grad_ty,
        span,
    );
    let sum_dy_y_n_broadcast = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![dy_norm, sum_dy_y_over_n],
        grad_ty,
        span,
    );
    let dy_minus_mean = emitter.emit_tensor_op(
        AirTensorOp::Sub,
        vec![dy_norm, sum_dy_n_broadcast],
        grad_ty,
        span,
    );
    let y_times_sumdyy = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![stats.y_norm, sum_dy_y_n_broadcast],
        grad_ty,
        span,
    );
    let dy_centered = emitter.emit_tensor_op(
        AirTensorOp::Sub,
        vec![dy_minus_mean, y_times_sumdyy],
        grad_ty,
        span,
    );
    let dx_contrib = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![inv_std_broadcast, dy_centered],
        grad_ty,
        span,
    );
    emitter.accumulate(x, dx_contrib, grad_ty, span);
}

fn emit_layer_norm_affine_grads(
    emitter: &mut VjpEmitter<'_>,
    axis: i64,
    affine: (Option<AirValueId>, Option<AirValueId>),
    y_norm: AirValueId,
    target: OperandVjp,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) {
    let (gamma, beta) = affine;
    let dy = target.upstream;
    let grad_ty = target.grad_ty;
    let span = target.span;
    let batch_axis = layer_norm_affine_reduce_axis(grad_ty, axis, emitter.types);

    if let Some(gamma_id) = gamma {
        let gamma_ty = replay_type_map.get(&gamma_id).copied().unwrap_or(grad_ty);
        let dy_y_for_gamma =
            emitter.emit_tensor_op(AirTensorOp::Mul, vec![dy, y_norm], grad_ty, span);
        let dgamma_contrib = match batch_axis {
            Some(reduce_axis) => emitter.emit_tensor_op(
                AirTensorOp::SumAxis { axis: reduce_axis },
                vec![dy_y_for_gamma],
                gamma_ty,
                span,
            ),
            None => dy_y_for_gamma,
        };
        emitter.accumulate(gamma_id, dgamma_contrib, gamma_ty, span);
    }
    if let Some(beta_id) = beta {
        let beta_ty = replay_type_map.get(&beta_id).copied().unwrap_or(grad_ty);
        let dbeta_contrib = match batch_axis {
            Some(reduce_axis) => emitter.emit_tensor_op(
                AirTensorOp::SumAxis { axis: reduce_axis },
                vec![dy],
                beta_ty,
                span,
            ),
            None => dy,
        };
        emitter.accumulate(beta_id, dbeta_contrib, beta_ty, span);
    }
}

pub(super) fn emit_layer_norm_vjp(
    emitter: &mut VjpEmitter<'_>,
    spec: &LayerNormSpec,
    args: &[AirValueId],
    target: OperandVjp,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    let (gamma, beta) = resolve_layer_norm_affine_args(spec, args, target.span)?;
    let stats = emit_layer_norm_stats(emitter, spec, target)?;
    emit_layer_norm_dx(emitter, spec.axis, gamma, &stats, target);
    emit_layer_norm_affine_grads(
        emitter,
        spec.axis,
        (gamma, beta),
        stats.y_norm,
        target,
        replay_type_map,
    );
    Ok(())
}

#[cfg(test)]
#[path = "vjp_norm_test.rs"]
mod tests;
