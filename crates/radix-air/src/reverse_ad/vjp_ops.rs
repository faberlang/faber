//! Per-op VJP emission helpers for `reverse_ad::vjp`.
//!
//! Each helper here owns the binding emission for one `AirTensorOp` rule (or
//! one small op family) or scalar `AirExpr::Binary` arithmetic, operating on
//! [`VjpEmitter`] plus an [`OperandVjp`] target rather than threading separate
//! binding, cotangent, allocator, and type-table parameters. Normalization and
//! positional-encoding composites live in `super::vjp_norm`; the dispatch
//! authority stays in `vjp.rs`.

use crate::{
    AirBinOp, AirBinding, AirExpr, AirTensorOp, AirUnOp, AirValueId, IndexedScatterPolicy,
};
use handroll::FxHashMap;
use radix_lexer::Span;
use radix_types::{IndexExpr, IndexId, Primitive, Type, TypeId, TypeTable};

use super::type_helpers::{
    FillBroadcast, bool_mask_type, classify_fill_broadcast, find_tensor_with_shape_dims,
    is_tensor_type, peel_tensor_type, relu_mask_type, shape_size_expr, tensor_element_type,
    tensor_rank, tensor_rank_known,
};
use super::types::ReverseAdError;
use super::vjp::{
    VjpEmitter, differentiable_scalar_binary, required_vjp_operand, reverse_ad_contract_error,
};

/// Operand-level target handed to each per-op VJP rule.
#[derive(Clone, Copy)]
pub(super) struct OperandVjp {
    pub(super) arg: AirValueId,
    pub(super) grad_ty: TypeId,
    pub(super) result_ty: TypeId,
    pub(super) upstream: AirValueId,
    pub(super) span: Span,
}

// ── Elementwise & reduction VJP rules ───────────────────────────────────

pub(super) fn emit_mean_vjp(
    emitter: &mut VjpEmitter<'_>,
    target: OperandVjp,
    upstream_ty: TypeId,
) -> Result<(), Vec<ReverseAdError>> {
    // N is the operand's element count: a folded Float literal when every dim
    // is literal, a symbolic `ShapeSize` term when the shape carries `Param`
    // dims (the gradus `simple_loss` media() route).
    let n_expr = shape_size_expr(target.grad_ty, None, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::MeanElementCountAbsent {
            message: "Mean VJP requires a statically known element count N; type does not have known dimensions".to_owned(),
            issue: "reverse_ad_mean_requires_known_n",
            span: target.span,
        }]
    })?;
    let n_literal = emitter.emit(n_expr, upstream_ty, target.span);
    let scaled = emitter.emit_binary(
        AirBinOp::Div,
        target.upstream,
        n_literal,
        upstream_ty,
        target.span,
    );
    let fill_value = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![target.arg, scaled],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, fill_value, target.grad_ty, target.span);
    Ok(())
}

pub(super) fn emit_relu_vjp(
    emitter: &mut VjpEmitter<'_>,
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // VJP: Select(Gt(arg, 0.0), upstream, 0.0)
    //
    // Subgradient convention at x = 0: +0.0 (`0.0 > 0.0` is false).
    // Exact comparison + select avoids every singularity of dividing
    // `relu(x) / (x + ε)`:
    // - x = -1e-30: false -> +0.0 (no 0/0 NaN, no signed -0.0)
    // - x = +1e-30: true  -> upstream (exact, no 50% attenuation)
    // - x = +inf:   true  -> upstream (no inf/inf NaN, even when upstream = 0)
    // - x = -inf:   false -> +0.0 (no signed -0.0)
    // - x <= 0:     false -> +0.0 (exact positive zero, even if upstream is
    //               negative, NaN, or ±inf)
    let mask_ty = relu_mask_type(target.grad_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "cannot resolve the boolean mask tensor type for ReLU VJP operand a{}; tensor<bool, shape> must be interned in the TypeTable before the walk",
                target.arg.0
            ),
            issue: "reverse_ad_relu_missing_mask_type",
            span: target.span,
        }]
    })?;
    let peeled_grad_ty = peel_tensor_type(target.grad_ty, emitter.types);
    let elem_ty = tensor_element_type(peeled_grad_ty, emitter.types);
    let zero_lit = emitter.emit_float(0.0, elem_ty, target.span);
    let mask = emitter.emit_tensor_op(
        AirTensorOp::Gt,
        vec![target.arg, zero_lit],
        mask_ty,
        target.span,
    );
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![mask, target.upstream, zero_lit],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
    Ok(())
}

pub(super) fn emit_sum_vjp(emitter: &mut VjpEmitter<'_>, target: OperandVjp) {
    let fill_value = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![target.arg, target.upstream],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, fill_value, target.grad_ty, target.span);
}

/// Emit the symmetric tie-splitting VJP for full-tensor `Max` / `Min`
/// reductions: every element achieving the extremum receives `upstream / k`
/// where `k` is the count of tied extrema, and every non-extremum element
/// receives exact `+0.0` via `Select` (no `0 * ±inf` / `0 * NaN` leak or
/// signed `-0.0`).
pub(super) fn emit_extremum_vjp(
    emitter: &mut VjpEmitter<'_>,
    op: AirTensorOp,
    replayed_output: AirValueId,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    let span = target.span;
    if args.len() != 1 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_extremum_arity",
            format!(
                "tensor op `{}` requires 1 operand; found {}",
                op.method_name(),
                args.len()
            ),
            span,
        ));
    }
    let mask_ty = bool_mask_type(target.grad_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "cannot resolve the boolean mask tensor type for `{}` VJP operand a{}; call ensure_vjp_mask_types before the walk",
                op.method_name(),
                target.arg.0
            ),
            issue: "reverse_ad_extremum_missing_mask_type",
            span,
        }]
    })?;
    let peeled_grad_ty = peel_tensor_type(target.grad_ty, emitter.types);
    let elem_ty = tensor_element_type(peeled_grad_ty, emitter.types);
    let zero_lit = emitter.emit_float(0.0, elem_ty, span);
    let one_lit = emitter.emit_float(1.0, elem_ty, span);
    let result_is_tensor = is_tensor_type(target.result_ty, emitter.types);
    let extremum_peer = if result_is_tensor {
        emitter.emit_tensor_op(
            AirTensorOp::Fill,
            vec![target.arg, replayed_output],
            target.grad_ty,
            span,
        )
    } else {
        replayed_output
    };
    let mask = emitter.emit_tensor_op(
        AirTensorOp::Eq,
        vec![target.arg, extremum_peer],
        mask_ty,
        span,
    );
    let indicator = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![mask, one_lit, zero_lit],
        target.grad_ty,
        span,
    );
    let tie_count = emitter.emit_tensor_op(AirTensorOp::Sum, vec![indicator], elem_ty, span);
    let contrib = if result_is_tensor {
        let up_filled = emitter.emit_tensor_op(
            AirTensorOp::Fill,
            vec![target.arg, target.upstream],
            target.grad_ty,
            span,
        );
        let cnt_filled = emitter.emit_tensor_op(
            AirTensorOp::Fill,
            vec![target.arg, tie_count],
            target.grad_ty,
            span,
        );
        let split_up = emitter.emit_tensor_op(
            AirTensorOp::Div,
            vec![up_filled, cnt_filled],
            target.grad_ty,
            span,
        );
        emitter.emit_tensor_op(
            AirTensorOp::Select,
            vec![mask, split_up, zero_lit],
            target.grad_ty,
            span,
        )
    } else {
        let split_up = emitter.emit_binary(
            AirBinOp::Div,
            target.upstream,
            tie_count,
            target.result_ty,
            span,
        );
        emitter.emit_tensor_op(
            AirTensorOp::Select,
            vec![mask, split_up, zero_lit],
            target.grad_ty,
            span,
        )
    };
    emitter.accumulate(target.arg, contrib, target.grad_ty, span);
    Ok(())
}

/// Emit the VJP for `AirTensorOp::Fill(shape_ref, value)`.
///
/// `shape_ref` (`op_idx == 0`) supplies only the destination shape and receives
/// no cotangent. `value` (`op_idx == 1`) reduces the upstream cotangent over
/// the broadcast axes established by `classify_fill_broadcast` (scalar, rank-0,
/// equal-shape, prefix, suffix, or leading-singleton suffix); flat-cycle shapes
/// without an axis broadcast law fail closed.
pub(super) fn emit_fill_vjp(
    emitter: &mut VjpEmitter<'_>,
    op_idx: usize,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    let span = target.span;
    if args.len() != 2 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_fill_arity",
            format!(
                "Fill VJP requires canonical operands [shape_ref, value]; found {}",
                args.len()
            ),
            span,
        ));
    }
    if op_idx == 0 {
        // WHY: `args[0]` is a shape-only template; its values are never read.
        return Ok(());
    }
    if op_idx != 1 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_fill_arity",
            format!("Fill VJP operand index {op_idx} out of range"),
            span,
        ));
    }
    match classify_fill_broadcast(target.grad_ty, target.result_ty, emitter.types)
        .map_err(|e| vec![e])?
    {
        FillBroadcast::Scalar => {
            let sum_value = emitter.emit_tensor_op(
                AirTensorOp::Sum,
                vec![target.upstream],
                target.grad_ty,
                span,
            );
            emitter.accumulate_scalar(target.arg, sum_value, target.grad_ty, span);
        }
        FillBroadcast::RankZero => {
            let elem_ty = tensor_element_type(target.grad_ty, emitter.types);
            let sum_value =
                emitter.emit_tensor_op(AirTensorOp::Sum, vec![target.upstream], elem_ty, span);
            let contrib = emitter.emit_tensor_op(
                AirTensorOp::Fill,
                vec![target.arg, sum_value],
                target.grad_ty,
                span,
            );
            emitter.accumulate(target.arg, contrib, target.grad_ty, span);
        }
        FillBroadcast::SameShape => {
            emitter.emit_direct_local_rule(
                AirExpr::Copy(target.upstream),
                target.arg,
                target.grad_ty,
                span,
            );
        }
        FillBroadcast::Prefix(axes) | FillBroadcast::Suffix(axes) => {
            let (reduced, _) = emitter.reduce_broadcast_axes(
                &axes,
                target.upstream,
                target.result_ty,
                target.grad_ty,
                span,
            )?;
            emitter.accumulate(target.arg, reduced, target.grad_ty, span);
        }
        FillBroadcast::LeadingSingletonSuffix => {
            emitter.emit_local_vjp_rule(AirExpr::Copy(target.upstream), target)?;
        }
    }
    Ok(())
}

pub(super) fn emit_exp_vjp(
    emitter: &mut VjpEmitter<'_>,
    replayed_output: AirValueId,
    target: OperandVjp,
) {
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![target.upstream, replayed_output],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
}

pub(super) fn emit_sqrt_vjp(
    emitter: &mut VjpEmitter<'_>,
    replayed_output: AirValueId,
    target: OperandVjp,
) {
    let elem_ty = tensor_element_type(target.grad_ty, emitter.types);
    let two = emitter.emit_float(2.0, elem_ty, target.span);
    let denom = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![two, replayed_output],
        target.grad_ty,
        target.span,
    );
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Div,
        vec![target.upstream, denom],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
}

pub(super) fn emit_gelu_vjp(emitter: &mut VjpEmitter<'_>, target: OperandVjp) {
    let x = target.arg;
    let grad_ty = target.grad_ty;
    let span = target.span;
    let elem_ty = tensor_element_type(grad_ty, emitter.types);
    let fill_alpha = emitter.emit_float((2.0_f64 / std::f64::consts::PI).sqrt(), elem_ty, span);
    let fill_beta = emitter.emit_float(0.044_715, elem_ty, span);
    let fill_one = emitter.emit_float(1.0, elem_ty, span);
    let fill_half = emitter.emit_float(0.5, elem_ty, span);
    let fill_three = emitter.emit_float(3.0, elem_ty, span);

    let x_sq = emitter.emit_tensor_op(AirTensorOp::Mul, vec![x, x], grad_ty, span);
    let x_cu = emitter.emit_tensor_op(AirTensorOp::Mul, vec![x_sq, x], grad_ty, span);
    let bx_cu = emitter.emit_tensor_op(AirTensorOp::Mul, vec![fill_beta, x_cu], grad_ty, span);
    let x_plus = emitter.emit_tensor_op(AirTensorOp::Add, vec![x, bx_cu], grad_ty, span);
    let t_val = emitter.emit_tensor_op(AirTensorOp::Mul, vec![fill_alpha, x_plus], grad_ty, span);
    // Keep the intermediate unrounded for the derivative, as in the tanh VJP.
    let tanh_t = emitter.emit_unary(AirUnOp::Tanh, t_val, grad_ty, span);
    let tanh_sq = emitter.emit_tensor_op(AirTensorOp::Mul, vec![tanh_t, tanh_t], grad_ty, span);
    let sech_sq = emitter.emit_tensor_op(AirTensorOp::Sub, vec![fill_one, tanh_sq], grad_ty, span);
    let one_plus_tanh =
        emitter.emit_tensor_op(AirTensorOp::Add, vec![fill_one, tanh_t], grad_ty, span);
    let term1 = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![fill_half, one_plus_tanh],
        grad_ty,
        span,
    );

    // Elementwise TensorMul needs a tensor peer; materialize 3.0 so the
    // following operation is not scalar×scalar with a tensor result.
    let three_tensor =
        emitter.emit_tensor_op(AirTensorOp::Fill, vec![x, fill_three], grad_ty, span);
    let three_beta = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![three_tensor, fill_beta],
        grad_ty,
        span,
    );
    let three_beta_x_sq =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![three_beta, x_sq], grad_ty, span);
    let inner = emitter.emit_tensor_op(
        AirTensorOp::Add,
        vec![fill_one, three_beta_x_sq],
        grad_ty,
        span,
    );
    let alpha_inner =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![fill_alpha, inner], grad_ty, span);
    let x_sech = emitter.emit_tensor_op(AirTensorOp::Mul, vec![x, sech_sq], grad_ty, span);
    let half_x_sech =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![fill_half, x_sech], grad_ty, span);
    let term2 = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![half_x_sech, alpha_inner],
        grad_ty,
        span,
    );
    let derivative = emitter.emit_tensor_op(AirTensorOp::Add, vec![term1, term2], grad_ty, span);
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![target.upstream, derivative],
        grad_ty,
        span,
    );
    emitter.accumulate(x, contrib, grad_ty, span);
}

pub(super) fn emit_tanh_vjp(emitter: &mut VjpEmitter<'_>, target: OperandVjp) {
    let elem_ty = tensor_element_type(target.grad_ty, emitter.types);
    let fill_one = emitter.emit_float(1.0, elem_ty, target.span);
    // Keep the forward result at its declared width, but calculate its derivative
    // from the input before rounding tanh. This avoids cancellation magnifying
    // the rounded forward value's error in 1 - tanh(x)^2.
    let tanh = emitter.emit_unary(AirUnOp::Tanh, target.arg, target.grad_ty, target.span);
    let tanh_sq = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![tanh, tanh],
        target.grad_ty,
        target.span,
    );
    // Broadcast the literal to the tensor shape before the subtraction: a
    // scalar-first `Sub` has no tensor-first spelling and MIR validation
    // rejects a scalar `TensorSub` receiver.
    let one_tensor = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![tanh_sq, fill_one],
        target.grad_ty,
        target.span,
    );
    let sech_sq = emitter.emit_tensor_op(
        AirTensorOp::Sub,
        vec![one_tensor, tanh_sq],
        target.grad_ty,
        target.span,
    );
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![target.upstream, sech_sq],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
}

pub(super) fn emit_div_rhs_vjp(
    emitter: &mut VjpEmitter<'_>,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    let lhs_replay = required_vjp_operand(args, 0, AirTensorOp::Div, target.span)?;
    let rhs_squared = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![target.arg, target.arg],
        target.result_ty,
        target.span,
    );
    let upstream_over_rhs_sq = emitter.emit_tensor_op(
        AirTensorOp::Div,
        vec![target.upstream, rhs_squared],
        target.result_ty,
        target.span,
    );
    let negated = emitter.emit_tensor_op(
        AirTensorOp::Neg,
        vec![upstream_over_rhs_sq],
        target.result_ty,
        target.span,
    );
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![negated, lhs_replay],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
    Ok(())
}

pub(super) fn emit_matmul_vjp(
    emitter: &mut VjpEmitter<'_>,
    op_idx: usize,
    args: &[AirValueId],
    target: OperandVjp,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
    matmul_transpose_types: &FxHashMap<TypeId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    let other_idx = usize::from(op_idx == 0);
    let other_replay = required_vjp_operand(args, other_idx, AirTensorOp::MatMul, target.span)?;
    let other_ty = replay_type_map
        .get(&other_replay)
        .copied()
        .unwrap_or(target.result_ty);
    let transposed_ty = matmul_transpose_types
        .get(&other_ty)
        .copied()
        .ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: format!(
                    "cannot compute transposed type for MatMul operand a{}",
                    other_replay.0
                ),
                issue: "reverse_ad_missing_transpose_type",
                span: target.span,
            }]
        })?;
    let t_value = emitter.emit_tensor_op(
        AirTensorOp::Transpose,
        vec![other_replay],
        transposed_ty,
        target.span,
    );
    let (matmul_lhs, matmul_rhs) = if op_idx == 0 {
        (target.upstream, t_value)
    } else {
        (t_value, target.upstream)
    };
    // A symmetric batch-prefix matmul gives the shorter operand a cotangent
    // matmul over the result's batch dims; reduce the non-shared batch axes
    // back to the operand shape before accumulating.
    let result_rank = tensor_rank(target.result_ty, emitter.types);
    let operand_rank = tensor_rank(target.grad_ty, emitter.types);
    if result_rank <= operand_rank || operand_rank < 2 {
        let contrib = emitter.emit_tensor_op(
            AirTensorOp::MatMul,
            vec![matmul_lhs, matmul_rhs],
            target.grad_ty,
            target.span,
        );
        emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
        return Ok(());
    }
    let Some(contrib_ty) =
        batched_matmul_cotangent_type(target.result_ty, target.grad_ty, emitter.types)
    else {
        return Err(vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "cannot resolve the cotangent matmul type for the shorter MatMul operand a{}",
                target.arg.0
            ),
            issue: "reverse_ad_matmul_batch_reduction_missing_type",
            span: target.span,
        }]);
    };
    let raw = emitter.emit_tensor_op(
        AirTensorOp::MatMul,
        vec![matmul_lhs, matmul_rhs],
        contrib_ty,
        target.span,
    );
    let axes: Vec<usize> = (operand_rank - 2..result_rank - 2).collect();
    let (contrib, _) =
        emitter.reduce_broadcast_axes(&axes, raw, contrib_ty, target.grad_ty, target.span)?;
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
    Ok(())
}

/// The cotangent matmul result for a shorter matmul operand: the forward
/// result's batch dims, then the operand's trailing two dims. `None` unless
/// that exact type is interned.
fn batched_matmul_cotangent_type(
    result_ty: TypeId,
    operand_ty: TypeId,
    types: &TypeTable,
) -> Option<TypeId> {
    let (_, result_payload) = types.peel_access_marker(result_ty);
    let (_, operand_payload) = types.peel_access_marker(operand_ty);
    let (Type::Tensor(_, result_shape), Type::Tensor(elem, operand_shape)) =
        (types.get(result_payload), types.get(operand_payload))
    else {
        return None;
    };
    let (IndexExpr::Tuple(result_dims), IndexExpr::Tuple(operand_dims)) = (
        types.get_index(*result_shape),
        types.get_index(*operand_shape),
    ) else {
        return None;
    };
    let batch = result_dims.len() - 2;
    let mut dims = result_dims[..batch].to_vec();
    dims.extend_from_slice(&operand_dims[operand_dims.len() - 2..]);
    find_tensor_with_shape_dims(*elem, &dims, types)
}

pub(super) fn emit_unary_tensor_vjp(
    emitter: &mut VjpEmitter<'_>,
    op: AirTensorOp,
    target: OperandVjp,
) {
    let contrib = emitter.emit_tensor_op(op, vec![target.upstream], target.grad_ty, target.span);
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
}

// ── Softmax & cross-entropy VJP ─────────────────────────────────────────

fn softmax_reduced_type(binding_ty: TypeId, types: &TypeTable) -> TypeId {
    // SumAxis reduces the last axis, so its result type is the input shape
    // with the last dimension removed. The walk only holds `&TypeTable`, so
    // reuse an already-interned reduced type when present.
    let Type::Tensor(elem, shape_id) = types.get(binding_ty) else {
        return binding_ty;
    };
    let elem = *elem;
    let reduced_dims: Vec<IndexId> = match types.get_index(*shape_id) {
        IndexExpr::Tuple(dims) => {
            let mut dims = dims.clone();
            dims.pop();
            dims
        }
        _ => Vec::new(),
    };
    find_tensor_with_shape_dims(elem, &reduced_dims, types).unwrap_or(binding_ty)
}

pub(super) fn emit_softmax_vjp(
    emitter: &mut VjpEmitter<'_>,
    softmax_out: AirValueId,
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // Rank is structural (tuple-of-Param shapes have a known arity even when
    // the dims are symbolic).
    let rank = tensor_rank_known(target.result_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: "Softmax VJP requires a tensor type with known rank".to_owned(),
            issue: "reverse_ad_softmax_rank",
            span: target.span,
        }]
    })?;
    let t1 = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![softmax_out, target.upstream],
        target.result_ty,
        target.span,
    );
    let t2_ty = softmax_reduced_type(target.result_ty, emitter.types);
    let t2 = emitter.emit_tensor_op(
        AirTensorOp::SumAxis { axis: rank - 1 },
        vec![t1],
        t2_ty,
        target.span,
    );
    let t3 = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![target.arg, t2],
        target.result_ty,
        target.span,
    );
    let t4 = emitter.emit_tensor_op(
        AirTensorOp::Sub,
        vec![target.upstream, t3],
        target.result_ty,
        target.span,
    );
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![softmax_out, t4],
        target.grad_ty,
        target.span,
    );
    emitter.accumulate(target.arg, contrib, target.grad_ty, target.span);
    Ok(())
}

fn emit_crux_entropia_batch_divisor(
    emitter: &mut VjpEmitter<'_>,
    target: OperandVjp,
    rank: i64,
) -> Result<Option<AirValueId>, Vec<ReverseAdError>> {
    // Batch row count as a scalar: the product of the leading-axis sizes (each
    // a folded Float literal, or a symbolic `ShapeSize` term for `Param` dims).
    // Rank-1 has batch 1, so no divisor binding is emitted.
    let mut batch: Option<AirValueId> = None;
    for axis in 0..rank - 1 {
        let size_expr =
            shape_size_expr(target.grad_ty, Some(axis), emitter.types).ok_or_else(|| {
                vec![ReverseAdError::MeanElementCountAbsent {
                    message: format!(
                        "CruxEntropia VJP requires statically known size for batch axis ({axis})"
                    ),
                    issue: "reverse_ad_crux_entropia_requires_known_axis_size",
                    span: target.span,
                }]
            })?;
        let size = emitter.emit(size_expr, target.result_ty, target.span);
        batch = Some(match batch {
            None => size,
            Some(acc) => emitter.emit_tensor_op(
                AirTensorOp::Mul,
                vec![acc, size],
                target.result_ty,
                target.span,
            ),
        });
    }
    Ok(batch)
}

pub(super) fn emit_crux_entropia_vjp(
    emitter: &mut VjpEmitter<'_>,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // The ruled logits VJP is upstream * (softmax(logits) - targets) / batch.
    // A rank-one input has a single batch row.
    let logits = target.arg;
    let targets = args.get(1).copied().ok_or_else(|| {
        vec![ReverseAdError::ExpressionUnsupported {
            message: "CruxEntropia takes canonical args [logits, targets]".to_owned(),
            issue: "reverse_ad_crux_entropia_arity",
            span: target.span,
        }]
    })?;
    let rank = tensor_rank_known(target.grad_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: "CruxEntropia VJP requires a tensor type with known rank".to_owned(),
            issue: "reverse_ad_crux_entropia_rank",
            span: target.span,
        }]
    })?;
    let batch = emit_crux_entropia_batch_divisor(emitter, target, rank)?;
    let softmax_out = emitter.emit_tensor_op(
        AirTensorOp::Softmax,
        vec![logits],
        target.grad_ty,
        target.span,
    );
    let diff = emitter.emit_tensor_op(
        AirTensorOp::Sub,
        vec![softmax_out, targets],
        target.grad_ty,
        target.span,
    );
    let up_broadcast = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![logits, target.upstream],
        target.grad_ty,
        target.span,
    );
    let contrib = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![up_broadcast, diff],
        target.grad_ty,
        target.span,
    );
    let contrib = match batch {
        None => contrib,
        Some(batch) => emitter.emit_tensor_op(
            AirTensorOp::Div,
            vec![contrib, batch],
            target.grad_ty,
            target.span,
        ),
    };
    emitter.accumulate(logits, contrib, target.grad_ty, target.span);
    Ok(())
}

// ── Indexed & conditional VJP rules ─────────────────────────────────────

pub(super) fn emit_gather_vjp(
    emitter: &mut VjpEmitter<'_>,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // ∂/∂table = ScatterAdd(ids, upstream): the rows the gather read
    // accumulate back into their source slots.
    let ids = args.get(1).copied().ok_or_else(|| {
        vec![ReverseAdError::ExpressionUnsupported {
            message: "gather VJP requires canonical operands [table, ids]".to_owned(),
            issue: "reverse_ad_gather_arity",
            span: target.span,
        }]
    })?;
    // ScatterAdd maps the gather-output cotangent back to the table's shape
    // directly; the table and gathered result are not broadcast operands.
    emitter.emit_direct_local_rule(
        AirExpr::TensorOp {
            op: AirTensorOp::ScatterAdd,
            args: vec![ids, target.upstream],
        },
        target.arg,
        target.grad_ty,
        target.span,
    );
    Ok(())
}

pub(super) fn emit_indexed_gather_vjp(
    emitter: &mut VjpEmitter<'_>,
    axis: u32,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // ∂/∂source = IndexedScatter<via sum>(axis, ids, upstream): an explicit
    // zero-filled destination on the same axis accumulates the cotangent rows
    // the gather read, so repeated ids sum. Same-axis mirror of ScatterAdd.
    let ids = args.get(1).copied().ok_or_else(|| {
        vec![ReverseAdError::ExpressionUnsupported {
            message: "indexed_gather VJP requires canonical operands [source, ids]".to_owned(),
            issue: "reverse_ad_indexed_gather_arity",
            span: target.span,
        }]
    })?;
    let elem_ty = tensor_element_type(target.grad_ty, emitter.types);
    let zero = emitter.emit_float(0.0, elem_ty, target.span);
    let destination = emitter.emit_tensor_op(
        AirTensorOp::Fill,
        vec![target.arg, zero],
        target.grad_ty,
        target.span,
    );
    emitter.emit_direct_local_rule(
        AirExpr::TensorOp {
            op: AirTensorOp::IndexedScatter {
                axis,
                policy: IndexedScatterPolicy::Sum,
            },
            args: vec![destination, ids, target.upstream],
        },
        target.arg,
        target.grad_ty,
        target.span,
    );
    Ok(())
}

pub(super) fn emit_indexed_scatter_updates_vjp(
    emitter: &mut VjpEmitter<'_>,
    axis: u32,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // ∂/∂updates = IndexedGather(axis, upstream, ids): each accumulated slot's
    // cotangent is gathered back to its update position on the same axis.
    let ids = args.get(1).copied().ok_or_else(|| {
        vec![ReverseAdError::ExpressionUnsupported {
            message: "indexed_scatter VJP requires canonical operands [destination, ids, updates]"
                .to_owned(),
            issue: "reverse_ad_indexed_scatter_arity",
            span: target.span,
        }]
    })?;
    emitter.emit_direct_local_rule(
        AirExpr::TensorOp {
            op: AirTensorOp::IndexedGather { axis },
            args: vec![target.upstream, ids],
        },
        target.arg,
        target.grad_ty,
        target.span,
    );
    Ok(())
}

struct ProductFactorStats {
    zero_ind: AirValueId,
    inf_ind: AirValueId,
    nan_ind: AirValueId,
    sign: AirValueId,
    fin_log: AirValueId,
}

#[derive(Clone, Copy)]
struct ProductConstants {
    zero: AirValueId,
    one: AirValueId,
    neg_one: AirValueId,
    pos_inf: AirValueId,
    neg_inf: AirValueId,
    nan: AirValueId,
}

fn classify_product_factor(
    emitter: &mut VjpEmitter<'_>,
    value: AirValueId,
    value_ty: TypeId,
    mask_ty: TypeId,
    c: ProductConstants,
    span: Span,
) -> ProductFactorStats {
    // IEEE 754 disjoint classification: NaN (x != x), zero (x == 0), ±inf
    // (x == +inf || x == -inf), and finite non-zero (the complement).
    let is_nan = emitter.emit_tensor_op(AirTensorOp::NotEq, vec![value, value], mask_ty, span);
    let is_zero = emitter.emit_tensor_op(AirTensorOp::Eq, vec![value, c.zero], mask_ty, span);
    let is_pos_inf = emitter.emit_tensor_op(AirTensorOp::Eq, vec![value, c.pos_inf], mask_ty, span);
    let is_neg_inf = emitter.emit_tensor_op(AirTensorOp::Eq, vec![value, c.neg_inf], mask_ty, span);
    let is_inf =
        emitter.emit_tensor_op(AirTensorOp::Or, vec![is_pos_inf, is_neg_inf], mask_ty, span);
    let is_nan_or_zero =
        emitter.emit_tensor_op(AirTensorOp::Or, vec![is_nan, is_zero], mask_ty, span);
    let is_non_fin_nz =
        emitter.emit_tensor_op(AirTensorOp::Or, vec![is_nan_or_zero, is_inf], mask_ty, span);
    let is_fin_nz = emitter.emit_tensor_op(AirTensorOp::Not, vec![is_non_fin_nz], mask_ty, span);

    let zero_ind = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![is_zero, c.one, c.zero],
        value_ty,
        span,
    );
    let inf_ind = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![is_inf, c.one, c.zero],
        value_ty,
        span,
    );
    let nan_ind = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![is_nan, c.one, c.zero],
        value_ty,
        span,
    );

    let is_neg = emitter.emit_tensor_op(AirTensorOp::Lt, vec![value, c.zero], mask_ty, span);
    let sign = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![is_neg, c.neg_one, c.one],
        value_ty,
        span,
    );

    // Feed `Log` strictly positive finite values (`1.0` for non-finite/zero
    // lanes so `ln(1.0) = 0.0` and `total_fin_log` never contains ±inf or NaN).
    let neg_val = emitter.emit_tensor_op(AirTensorOp::Neg, vec![value], value_ty, span);
    let abs_val = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![is_neg, neg_val, value],
        value_ty,
        span,
    );
    let safe_abs = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![is_fin_nz, abs_val, c.one],
        value_ty,
        span,
    );
    let fin_log = emitter.emit_tensor_op(AirTensorOp::Log, vec![safe_abs], value_ty, span);

    ProductFactorStats {
        zero_ind,
        inf_ind,
        nan_ind,
        sign,
        fin_log,
    }
}

/// Emit the overflow-safe, underflow-safe, zero-safe, and infinity-safe VJP for
/// `IndexedScatter { axis, policy: Product }` on both `destination` (`args[0]`)
/// and `updates` (`args[2]`).
///
/// Classifies every factor into disjoint `{NaN, zero, ±inf, finite non-zero}`
/// buckets and accumulates per-cell finite log-magnitudes, exact `±1` sign
/// parity, and `{zero, inf, nan}` counts. Subtracting an update's own finite
/// log-magnitude from the strictly finite total log-sum never forms `inf - inf`
/// or divides an overflowed/underflowed full product.
pub(super) fn emit_indexed_scatter_product_vjp(
    emitter: &mut VjpEmitter<'_>,
    axis: u32,
    args: &[AirValueId],
    target: OperandVjp,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    let span = target.span;
    let [dst, ids, updates] = args else {
        return Err(reverse_ad_contract_error(
            "reverse_ad_indexed_scatter_arity",
            "indexed_scatter VJP requires canonical operands [destination, ids, updates]",
            span,
        ));
    };
    let dst_ty = target.grad_ty;
    let updates_ty = replay_type_map.get(updates).copied().ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "no replay type recorded for indexed_scatter updates a{}",
                updates.0
            ),
            issue: "reverse_ad_missing_replay_type",
            span,
        }]
    })?;
    let dst_mask_ty = bool_mask_type(dst_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "cannot resolve the boolean mask tensor type for indexed_scatter product destination a{}; call ensure_vjp_mask_types before the walk",
                dst.0
            ),
            issue: "reverse_ad_indexed_scatter_missing_mask_type",
            span,
        }]
    })?;
    let upd_mask_ty = bool_mask_type(updates_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "cannot resolve the boolean mask tensor type for indexed_scatter product updates a{}; call ensure_vjp_mask_types before the walk",
                updates.0
            ),
            issue: "reverse_ad_indexed_scatter_missing_mask_type",
            span,
        }]
    })?;
    let elem_ty = tensor_element_type(peel_tensor_type(dst_ty, emitter.types), emitter.types);
    let c = ProductConstants {
        zero: emitter.emit_float(0.0, elem_ty, span),
        one: emitter.emit_float(1.0, elem_ty, span),
        neg_one: emitter.emit_float(-1.0, elem_ty, span),
        pos_inf: emitter.emit_float(f64::INFINITY, elem_ty, span),
        neg_inf: emitter.emit_float(f64::NEG_INFINITY, elem_ty, span),
        nan: emitter.emit_float(f64::NAN, elem_ty, span),
    };
    let ones_dst = emitter.emit_tensor_op(AirTensorOp::Fill, vec![*dst, c.one], dst_ty, span);

    // ∂/∂dst = dy * prod_{ids[k] = i} updates[k]; `dst` is already excluded.
    let prod_updates = emitter.emit_tensor_op(
        AirTensorOp::IndexedScatter {
            axis,
            policy: IndexedScatterPolicy::Product,
        },
        vec![ones_dst, *ids, *updates],
        dst_ty,
        span,
    );
    let d_dst = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![target.upstream, prod_updates],
        dst_ty,
        span,
    );

    // Classify destination and updates into disjoint finite-log, sign, zero,
    // inf, and NaN channels.
    let dst_s = classify_product_factor(emitter, *dst, dst_ty, dst_mask_ty, c, span);
    let upd_s = classify_product_factor(emitter, *updates, updates_ty, upd_mask_ty, c, span);

    let total_zero = emitter.emit_tensor_op(
        AirTensorOp::IndexedScatter {
            axis,
            policy: IndexedScatterPolicy::Sum,
        },
        vec![dst_s.zero_ind, *ids, upd_s.zero_ind],
        dst_ty,
        span,
    );
    let total_inf = emitter.emit_tensor_op(
        AirTensorOp::IndexedScatter {
            axis,
            policy: IndexedScatterPolicy::Sum,
        },
        vec![dst_s.inf_ind, *ids, upd_s.inf_ind],
        dst_ty,
        span,
    );
    let total_nan = emitter.emit_tensor_op(
        AirTensorOp::IndexedScatter {
            axis,
            policy: IndexedScatterPolicy::Sum,
        },
        vec![dst_s.nan_ind, *ids, upd_s.nan_ind],
        dst_ty,
        span,
    );
    let total_sign = emitter.emit_tensor_op(
        AirTensorOp::IndexedScatter {
            axis,
            policy: IndexedScatterPolicy::Product,
        },
        vec![dst_s.sign, *ids, upd_s.sign],
        dst_ty,
        span,
    );
    let total_fin_log = emitter.emit_tensor_op(
        AirTensorOp::IndexedScatter {
            axis,
            policy: IndexedScatterPolicy::Sum,
        },
        vec![dst_s.fin_log, *ids, upd_s.fin_log],
        dst_ty,
        span,
    );

    // Gather per-cell totals and subtract each update's own contribution.
    let tz = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![total_zero, *ids],
        updates_ty,
        span,
    );
    let ti = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![total_inf, *ids],
        updates_ty,
        span,
    );
    let tn = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![total_nan, *ids],
        updates_ty,
        span,
    );
    let ts = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![total_sign, *ids],
        updates_ty,
        span,
    );
    let tl = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![total_fin_log, *ids],
        updates_ty,
        span,
    );

    let excl_zero =
        emitter.emit_tensor_op(AirTensorOp::Sub, vec![tz, upd_s.zero_ind], updates_ty, span);
    let excl_inf =
        emitter.emit_tensor_op(AirTensorOp::Sub, vec![ti, upd_s.inf_ind], updates_ty, span);
    let excl_nan =
        emitter.emit_tensor_op(AirTensorOp::Sub, vec![tn, upd_s.nan_ind], updates_ty, span);
    let excl_sign =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![ts, upd_s.sign], updates_ty, span);
    // EDGE: both `tl` and `upd_s.fin_log` contain only sums of finite
    // log-magnitudes, so this subtraction can never produce `inf - inf`.
    let excl_fin_log =
        emitter.emit_tensor_op(AirTensorOp::Sub, vec![tl, upd_s.fin_log], updates_ty, span);

    let has_zero =
        emitter.emit_tensor_op(AirTensorOp::Gt, vec![excl_zero, c.zero], upd_mask_ty, span);
    let has_inf =
        emitter.emit_tensor_op(AirTensorOp::Gt, vec![excl_inf, c.zero], upd_mask_ty, span);
    let has_nan =
        emitter.emit_tensor_op(AirTensorOp::Gt, vec![excl_nan, c.zero], upd_mask_ty, span);
    let zero_times_inf =
        emitter.emit_tensor_op(AirTensorOp::And, vec![has_zero, has_inf], upd_mask_ty, span);
    let result_is_nan = emitter.emit_tensor_op(
        AirTensorOp::Or,
        vec![has_nan, zero_times_inf],
        upd_mask_ty,
        span,
    );

    let fin_mag = emitter.emit_tensor_op(AirTensorOp::Exp, vec![excl_fin_log], updates_ty, span);
    let fin_prod =
        emitter.emit_tensor_op(AirTensorOp::Mul, vec![excl_sign, fin_mag], updates_ty, span);
    let excl_sign_neg =
        emitter.emit_tensor_op(AirTensorOp::Lt, vec![excl_sign, c.zero], upd_mask_ty, span);
    let inf_prod = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![excl_sign_neg, c.neg_inf, c.pos_inf],
        updates_ty,
        span,
    );
    let non_zero_prod = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![has_inf, inf_prod, fin_prod],
        updates_ty,
        span,
    );

    let dy_at_ids = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![target.upstream, *ids],
        updates_ty,
        span,
    );
    let raw_d_updates = emitter.emit_tensor_op(
        AirTensorOp::Mul,
        vec![dy_at_ids, non_zero_prod],
        updates_ty,
        span,
    );
    let no_nan_d_updates = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![has_zero, c.zero, raw_d_updates],
        updates_ty,
        span,
    );
    let d_updates = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![result_is_nan, c.nan, no_nan_d_updates],
        updates_ty,
        span,
    );

    emitter.accumulate(*dst, d_dst, dst_ty, span);
    emitter.accumulate(*updates, d_updates, updates_ty, span);
    Ok(())
}

/// Emit the symmetric tie-splitting VJP for `IndexedScatter` with `Max` or
/// `Min` policy on both `destination` (`args[0]`) and `updates` (`args[2]`).
///
/// At every destination cell, every participating value (`dst[i]` and any
/// `updates[k]` with `ids[k] == i`) equal to the output extremum shares
/// `dy[i] / tie_count[i]` equally; non-winners receive exact `+0.0`.
pub(super) fn emit_indexed_scatter_extremum_vjp(
    emitter: &mut VjpEmitter<'_>,
    axis: u32,
    replayed_output: AirValueId,
    args: &[AirValueId],
    target: OperandVjp,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    let span = target.span;
    let [dst, ids, updates] = args else {
        return Err(reverse_ad_contract_error(
            "reverse_ad_indexed_scatter_arity",
            "indexed_scatter VJP requires canonical operands [destination, ids, updates]",
            span,
        ));
    };
    let dst_ty = target.grad_ty;
    let updates_ty = replay_type_map.get(updates).copied().ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "no replay type recorded for indexed_scatter updates a{}",
                updates.0
            ),
            issue: "reverse_ad_missing_replay_type",
            span,
        }]
    })?;
    let dst_mask_ty = bool_mask_type(dst_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "cannot resolve the boolean mask tensor type for indexed_scatter destination a{}; call ensure_vjp_mask_types before the walk",
                dst.0
            ),
            issue: "reverse_ad_indexed_scatter_missing_mask_type",
            span,
        }]
    })?;
    let upd_mask_ty = bool_mask_type(updates_ty, emitter.types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "cannot resolve the boolean mask tensor type for indexed_scatter updates a{}; call ensure_vjp_mask_types before the walk",
                updates.0
            ),
            issue: "reverse_ad_indexed_scatter_missing_mask_type",
            span,
        }]
    })?;
    let elem_ty = tensor_element_type(peel_tensor_type(dst_ty, emitter.types), emitter.types);
    let zero = emitter.emit_float(0.0, elem_ty, span);
    let one = emitter.emit_float(1.0, elem_ty, span);

    let dst_wins = emitter.emit_tensor_op(
        AirTensorOp::Eq,
        vec![*dst, replayed_output],
        dst_mask_ty,
        span,
    );
    let y_at_ids = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![replayed_output, *ids],
        updates_ty,
        span,
    );
    let upd_wins =
        emitter.emit_tensor_op(AirTensorOp::Eq, vec![*updates, y_at_ids], upd_mask_ty, span);
    let dst_ind =
        emitter.emit_tensor_op(AirTensorOp::Select, vec![dst_wins, one, zero], dst_ty, span);
    let upd_ind = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![upd_wins, one, zero],
        updates_ty,
        span,
    );
    let tie_count = emitter.emit_tensor_op(
        AirTensorOp::IndexedScatter {
            axis,
            policy: IndexedScatterPolicy::Sum,
        },
        vec![dst_ind, *ids, upd_ind],
        dst_ty,
        span,
    );
    let split_dy = emitter.emit_tensor_op(
        AirTensorOp::Div,
        vec![target.upstream, tie_count],
        dst_ty,
        span,
    );
    let d_dst = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![dst_wins, split_dy, zero],
        dst_ty,
        span,
    );
    let split_dy_at_ids = emitter.emit_tensor_op(
        AirTensorOp::IndexedGather { axis },
        vec![split_dy, *ids],
        updates_ty,
        span,
    );
    let d_updates = emitter.emit_tensor_op(
        AirTensorOp::Select,
        vec![upd_wins, split_dy_at_ids, zero],
        updates_ty,
        span,
    );

    emitter.accumulate(*dst, d_dst, dst_ty, span);
    emitter.accumulate(*updates, d_updates, updates_ty, span);
    Ok(())
}

pub(super) fn emit_scatter_add_vjp(
    emitter: &mut VjpEmitter<'_>,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // ∂/∂updates = Gather(upstream, ids): each accumulated slot's cotangent is
    // gathered back to its update position.
    let ids = args.first().copied().ok_or_else(|| {
        vec![ReverseAdError::ExpressionUnsupported {
            message: "scatter_add VJP requires canonical operands [ids, updates]".to_owned(),
            issue: "reverse_ad_scatter_add_arity",
            span: target.span,
        }]
    })?;
    emitter.emit_local_vjp_rule(
        AirExpr::TensorOp {
            op: AirTensorOp::Gather,
            args: vec![target.upstream, ids],
        },
        target,
    )
}

pub(super) fn emit_select_vjp(
    emitter: &mut VjpEmitter<'_>,
    op_idx: usize,
    args: &[AirValueId],
    target: OperandVjp,
) -> Result<(), Vec<ReverseAdError>> {
    // Canonical args are [mask, then_value, else_value]; a malformed arity
    // fails closed rather than guessing which slot an extra operand occupies.
    if args.len() != 3 {
        return Err(vec![ReverseAdError::ExpressionUnsupported {
            message: format!(
                "select VJP requires canonical operands [mask, then_value, else_value]; found {}",
                args.len()
            ),
            issue: "reverse_ad_select_arity",
            span: target.span,
        }]);
    }
    // The mask (operand 0) receives no cotangent: no real direction exists
    // through a bool result, and no rule propagates one here.
    if op_idx == 0 {
        return Ok(());
    }
    // Branch cotangents select, never multiply: `Select(mask, dy, 0)` (then
    // arm) or `Select(mask, 0, dy)` (else arm). A product rule `dy·mask` would
    // turn a NaN or ±∞ upstream cotangent on an unselected lane into NaN/±∞
    // (NaN·0 = NaN), while select emits the exact zero the unselected lane's
    // branch derivative dictates. A tensor branch gets a zero peer
    // (`Fill(arg, 0)`); a scalar branch passes the literal zero and the shared
    // broadcast tail sums the selected cotangent into a scalar.
    let elem_ty = tensor_element_type(target.grad_ty, emitter.types);
    let zero_literal = emitter.emit_float(0.0, elem_ty, target.span);
    let zeros = if is_tensor_type(target.grad_ty, emitter.types) {
        emitter.emit_tensor_op(
            AirTensorOp::Fill,
            vec![target.arg, zero_literal],
            target.grad_ty,
            target.span,
        )
    } else {
        zero_literal
    };
    let select_args = if op_idx == 1 {
        vec![args[0], target.upstream, zeros]
    } else {
        vec![args[0], zeros, target.upstream]
    };
    emitter.emit_local_vjp_rule(
        AirExpr::TensorOp {
            op: AirTensorOp::Select,
            args: select_args,
        },
        target,
    )
}

// ── Scalar binary VJP ───────────────────────────────────────────────────

/// The reverse walk's named decline for a scalar `Binary` outside
/// [`differentiable_scalar_binary`]'s admission.
fn scalar_binary_op_unsupported(op: AirBinOp, span: Span) -> Vec<ReverseAdError> {
    vec![ReverseAdError::expression_not_yet(
        format!(
            "scalar binary op {op:?} on the derivative path has no VJP rule; differentiable scalar arithmetic is one float width of Add, Sub, Mul, Div"
        ),
        "reverse_ad_binary_op_unsupported",
        span,
    )]
}

fn validate_scalar_binary_operands(
    binding: &AirBinding,
    op: AirBinOp,
    lhs: AirValueId,
    rhs: AirValueId,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
    types: &TypeTable,
) -> Result<(), Vec<ReverseAdError>> {
    if !differentiable_scalar_binary(op, binding.ty, types) {
        return Err(scalar_binary_op_unsupported(op, binding.span));
    }
    for operand in [lhs, rhs] {
        let operand_ty = replay_type_map.get(&operand).copied().ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: format!(
                    "no replay type recorded for Binary operand a{}; cannot compute its cotangent type",
                    operand.0
                ),
                issue: "reverse_ad_missing_replay_type",
                span: binding.span,
            }]
        })?;
        if !types.equals(operand_ty, binding.ty) {
            return Err(vec![ReverseAdError::ExpressionUnsupported {
                message: format!(
                    "Binary operand a{} carries type id {} but its binding a{} carries {}; the scalar VJP rules are closed only under one float width",
                    operand.0, operand_ty.0, binding.value.0, binding.ty.0
                ),
                issue: "reverse_ad_binary_operand_width",
                span: binding.span,
            }]);
        }
    }
    Ok(())
}

/// The reverse walk's permanent refusal for a scalar `Unary` that can carry
/// no cotangent: `Not`/`BitNot` complement a boolean or bit pattern, and a
/// `Neg` outside one float width negates a discrete value. No VJP rule
/// exists for any of them, so this is not a not-yet decline
/// ([`ReverseAdError::expression_not_yet`] stays reserved for a valid VJP
/// rule that has not been implemented).
fn scalar_unary_not_differentiable(op: AirUnOp, span: Span) -> Vec<ReverseAdError> {
    vec![ReverseAdError::ExpressionUnsupported {
        message: format!(
            "scalar unary op {op:?} on the derivative path is not differentiable; only negation of one float width carries a cotangent"
        ),
        issue: "reverse_ad_unary_not_differentiable",
        span,
    }]
}

fn validate_scalar_unary_operand(
    binding: &AirBinding,
    op: AirUnOp,
    operand: AirValueId,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
    types: &TypeTable,
) -> Result<(), Vec<ReverseAdError>> {
    let scalar_float = matches!(
        types.get(binding.ty),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _),
    );
    if !(scalar_float && matches!(op, AirUnOp::Neg)) {
        return Err(scalar_unary_not_differentiable(op, binding.span));
    }
    let operand_ty = replay_type_map.get(&operand).copied().ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "no replay type recorded for Unary operand a{}; cannot compute its cotangent type",
                operand.0
            ),
            issue: "reverse_ad_missing_replay_type",
            span: binding.span,
        }]
    })?;
    if !types.equals(operand_ty, binding.ty) {
        return Err(vec![ReverseAdError::ExpressionUnsupported {
            message: format!(
                "Unary operand a{} carries type id {} but its binding a{} carries {}; the scalar VJP rules are closed only under one float width",
                operand.0, operand_ty.0, binding.value.0, binding.ty.0
            ),
            issue: "reverse_ad_unary_operand_width",
            span: binding.span,
        }]);
    }
    Ok(())
}

/// Scalar `AirExpr::Unary` VJP: negation passes its cotangent through
/// negated (`d(-x)/dx = -g`), the scalar twin of the `TensorOp::Neg` rule.
/// Whether the operand's cotangent matters at all is decided by the map,
/// not here — a constant (the Literal a negation wraps) and a non-tensor
/// parameter (no gradient slot) simply let theirs die.
pub(super) fn emit_scalar_unary_vjp(
    emitter: &mut VjpEmitter<'_>,
    binding: &AirBinding,
    op: AirUnOp,
    operand: AirValueId,
    upstream: AirValueId,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    validate_scalar_unary_operand(binding, op, operand, replay_type_map, emitter.types)?;
    let negated = emitter.emit_unary(AirUnOp::Neg, upstream, binding.ty, binding.span);
    emitter.accumulate_scalar(operand, negated, binding.ty, binding.span);
    Ok(())
}

pub(super) fn emit_scalar_binary_vjp(
    emitter: &mut VjpEmitter<'_>,
    binding: &AirBinding,
    op: AirBinOp,
    operands: (AirValueId, AirValueId),
    upstream: AirValueId,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    // A scalar `Binary` binding is the arithmetic that scales or combines an
    // already-reduced loss (`crux_entropia * ((N ↦ f32) / valid_count)`). Every
    // operand is a scalar, so each partial below is closed under the binding's
    // own float type; whether an operand's cotangent matters at all is decided
    // by the map, not here — a constant (the Literal arm) and a non-tensor
    // parameter (no gradient slot) simply let theirs die.
    let (lhs, rhs) = operands;
    validate_scalar_binary_operands(binding, op, lhs, rhs, replay_type_map, emitter.types)?;
    let scalar_ty = binding.ty;
    let span = binding.span;
    match op {
        AirBinOp::Add => {
            // ∂/∂lhs = ∂/∂rhs = upstream
            emitter.accumulate_scalar(lhs, upstream, scalar_ty, span);
            emitter.accumulate_scalar(rhs, upstream, scalar_ty, span);
        }
        AirBinOp::Sub => {
            // ∂/∂lhs = upstream; ∂/∂rhs = -upstream
            let negated = emitter.emit_unary(AirUnOp::Neg, upstream, scalar_ty, span);
            emitter.accumulate_scalar(lhs, upstream, scalar_ty, span);
            emitter.accumulate_scalar(rhs, negated, scalar_ty, span);
        }
        AirBinOp::Mul => {
            // ∂/∂lhs = upstream·rhs; ∂/∂rhs = upstream·lhs
            let lhs_contrib = emitter.emit_binary(AirBinOp::Mul, upstream, rhs, scalar_ty, span);
            let rhs_contrib = emitter.emit_binary(AirBinOp::Mul, upstream, lhs, scalar_ty, span);
            emitter.accumulate_scalar(lhs, lhs_contrib, scalar_ty, span);
            emitter.accumulate_scalar(rhs, rhs_contrib, scalar_ty, span);
        }
        AirBinOp::Div => {
            // ∂/∂lhs = upstream / rhs
            let lhs_contrib = emitter.emit_binary(AirBinOp::Div, upstream, rhs, scalar_ty, span);
            // ∂/∂rhs = -(upstream·lhs) / rhs²
            let numerator = emitter.emit_binary(AirBinOp::Mul, upstream, lhs, scalar_ty, span);
            let denominator = emitter.emit_binary(AirBinOp::Mul, rhs, rhs, scalar_ty, span);
            let quotient =
                emitter.emit_binary(AirBinOp::Div, numerator, denominator, scalar_ty, span);
            let negated = emitter.emit_unary(AirUnOp::Neg, quotient, scalar_ty, span);
            emitter.accumulate_scalar(lhs, lhs_contrib, scalar_ty, span);
            emitter.accumulate_scalar(rhs, negated, scalar_ty, span);
        }
        // `differentiable_scalar_binary` admits exactly the four ops above;
        // anything else declines by name rather than claiming an unreachable
        // compiler state.
        _ => return Err(scalar_binary_op_unsupported(op, span)),
    }
    Ok(())
}

#[cfg(test)]
#[path = "vjp_ops_test.rs"]
mod tests;
