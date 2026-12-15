//! Reverse-mode VJP rule for fused head-batched attention
//! (`AirTensorOp::BatchedAttention`).
//!
//! Computes exact gradients for `Q`, `K`, `V`, and scalar `scale` under both
//! `BuiltinAttentionPolicy::Causal` and `BuiltinAttentionPolicy::Full`,
//! supporting multi-head (`q_per_kv == 1`) and grouped-query (`q_per_kv > 1`)
//! attention without broadcasting `K` or `V`: reshaping `Q` from
//! `[G, M, T, D]` to `[G, M·T, D]` folds the query-head group axis into the
//! row axis so batched rank-3 `MatMul` reduces `dK` and `dV` over `M`
//! automatically.

use crate::{AirExpr, AirPermutation, AirTensorOp, AirValueId};
use handroll::FxHashMap;
use radix_lexer::Span;
use radix_types::{BuiltinAttentionPolicy, Primitive, TypeId, TypeTable};

use super::type_helpers::{
    find_tensor_with_literal_dims, iota_split, is_tensor_type, peel_tensor_type,
    tensor_element_type,
};
use super::types::ReverseAdError;
use super::vjp::{VjpEmitter, reverse_ad_contract_error};
use super::vjp_ops::OperandVjp;

/// Contract parameters carried on an `AirTensorOp::BatchedAttention` node.
#[derive(Clone, Copy)]
pub(super) struct BatchedAttentionSpec {
    pub(super) policy: BuiltinAttentionPolicy,
    pub(super) kv_heads: i64,
    pub(super) q_per_kv: i64,
    pub(super) seq: i64,
    pub(super) head_dim: i64,
    pub(super) hidden: i64,
}

struct AttentionTypes {
    elem_ty: TypeId,
    q_ty: TypeId,
    k_ty: TypeId,
    v_ty: TypeId,
    scale_ty: TypeId,
    ty_g_mt_d: TypeId,
    ty_g_d_t: TypeId,
    ty_g_mt_t: TypeId,
    ty_g_t_mt: TypeId,
    ty_r_t: TypeId,
    ty_r: TypeId,
    ty_t_1: Option<TypeId>,
    ty_1_t: Option<TypeId>,
    ty_t_t: Option<TypeId>,
    ty_t_gm_d: TypeId,
    ty_gm_t_d: TypeId,
    ty_bool_r_t: Option<TypeId>,
    gm: u64,
    t: u64,
}

fn require_tensor_type(
    elem_ty: TypeId,
    dims: &[u64],
    label: &str,
    types: &TypeTable,
    span: Span,
) -> Result<TypeId, Vec<ReverseAdError>> {
    find_tensor_with_literal_dims(elem_ty, dims, types).ok_or_else(|| {
        vec![ReverseAdError::TypeAbsent {
            detail: format!(
                "BatchedAttention VJP requires an interned tensor type {dims:?} for {label}; call ensure_batched_attention_types before the walk"
            ),
            issue: "reverse_ad_attention_missing_type",
            span,
        }]
    })
}

fn resolve_attention_types(
    spec: BatchedAttentionSpec,
    args: &[AirValueId],
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
    types: &TypeTable,
    span: Span,
) -> Result<AttentionTypes, Vec<ReverseAdError>> {
    let [q, k, v, scale] = args else {
        return Err(reverse_ad_contract_error(
            "reverse_ad_attention_arity",
            format!(
                "BatchedAttention VJP requires canonical operands [q, k, v, scale]; found {}",
                args.len()
            ),
            span,
        ));
    };
    let lookup = |value: AirValueId, name: &str| {
        replay_type_map.get(&value).copied().ok_or_else(|| {
            vec![ReverseAdError::TypeAbsent {
                detail: format!(
                    "no replay type recorded for BatchedAttention {name} a{}",
                    value.0
                ),
                issue: "reverse_ad_missing_replay_type",
                span,
            }]
        })
    };
    let q_ty = lookup(*q, "q")?;
    let k_ty = lookup(*k, "k")?;
    let v_ty = lookup(*v, "v")?;
    let scale_ty = lookup(*scale, "scale")?;
    if is_tensor_type(scale_ty, types) {
        return Err(reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention VJP requires a scalar float scale operand",
            span,
        ));
    }
    let (Ok(g), Ok(m), Ok(t), Ok(d), Ok(h)) = (
        u64::try_from(spec.kv_heads),
        u64::try_from(spec.q_per_kv),
        u64::try_from(spec.seq),
        u64::try_from(spec.head_dim),
        u64::try_from(spec.hidden),
    ) else {
        return Err(reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention axes must be positive integers",
            span,
        ));
    };
    if g == 0 || m == 0 || t == 0 || d == 0 {
        return Err(reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention axes must be positive integers",
            span,
        ));
    }
    let gm = g.checked_mul(m).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention kv_heads * q_per_kv overflows u64",
            span,
        )
    })?;
    let expected_hidden = gm.checked_mul(d).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention hidden extent overflows u64",
            span,
        )
    })?;
    if h != expected_hidden {
        return Err(reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            format!(
                "BatchedAttention hidden {h} must equal kv_heads*q_per_kv*head_dim ({expected_hidden})"
            ),
            span,
        ));
    }
    let mt = m.checked_mul(t).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention q_per_kv * seq overflows u64",
            span,
        )
    })?;
    let r = gm.checked_mul(t).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention total query rows overflow u64",
            span,
        )
    })?;

    let elem_ty = tensor_element_type(peel_tensor_type(q_ty, types), types);
    let ty_g_mt_d = require_tensor_type(
        elem_ty,
        &[g, mt, d],
        "Q/dO reshaped [G, M*T, D]",
        types,
        span,
    )?;
    let ty_g_d_t = require_tensor_type(elem_ty, &[g, d, t], "K^T/V^T [G, D, T]", types, span)?;
    let ty_g_mt_t = require_tensor_type(elem_ty, &[g, mt, t], "scores [G, M*T, T]", types, span)?;
    let ty_g_t_mt = require_tensor_type(elem_ty, &[g, t, mt], "P^T/dU^T [G, T, M*T]", types, span)?;
    let ty_r_t = require_tensor_type(elem_ty, &[r, t], "2D scores [G*M*T, T]", types, span)?;
    let ty_r = require_tensor_type(elem_ty, &[r], "row dot product [G*M*T]", types, span)?;
    let ty_t_gm_d =
        require_tensor_type(elem_ty, &[t, gm, d], "dY reshaped [T, G*M, D]", types, span)?;
    let ty_gm_t_d =
        require_tensor_type(elem_ty, &[gm, t, d], "dY permuted [G*M, T, D]", types, span)?;

    let (ty_t_1, ty_1_t, ty_t_t, ty_bool_r_t) = if spec.policy == BuiltinAttentionPolicy::Causal {
        let ty_t_1 = require_tensor_type(
            elem_ty,
            &[t, 1],
            "causal row column-vec [T, 1]",
            types,
            span,
        )?;
        let ty_1_t =
            require_tensor_type(elem_ty, &[1, t], "causal ones row-vec [1, T]", types, span)?;
        let ty_t_t = require_tensor_type(elem_ty, &[t, t], "causal tile [T, T]", types, span)?;
        let bool_ty = types.primitive(Primitive::Bool);
        let ty_bool_r_t =
            require_tensor_type(bool_ty, &[r, t], "causal mask [G*M*T, T]", types, span)?;
        (Some(ty_t_1), Some(ty_1_t), Some(ty_t_t), Some(ty_bool_r_t))
    } else {
        (None, None, None, None)
    };

    Ok(AttentionTypes {
        elem_ty,
        q_ty,
        k_ty,
        v_ty,
        scale_ty,
        ty_g_mt_d,
        ty_g_d_t,
        ty_g_mt_t,
        ty_g_t_mt,
        ty_r_t,
        ty_r,
        ty_t_1,
        ty_1_t,
        ty_t_t,
        ty_t_gm_d,
        ty_gm_t_d,
        ty_bool_r_t,
        gm,
        t,
    })
}

/// Emit `[0.0, 1.0, ..., n - 1]` of shape `[n]`.
///
/// Composite `n > 16` factors recursively as `n = a * b` via `MatMul` outer
/// products so common sequence lengths (e.g. `4096 = 64 * 64 -> 8 * 8`) emit
/// `O(log n)` bindings without any fixed row cap.
fn emit_iota(
    emitter: &mut VjpEmitter<'_>,
    n: u64,
    elem_ty: TypeId,
    span: Span,
) -> Result<AirValueId, Vec<ReverseAdError>> {
    let ty_n = require_tensor_type(elem_ty, &[n], "causal iota [N]", emitter.types, span)?;
    if let Some((a, b)) = iota_split(n) {
        let u = emit_iota(emitter, a, elem_ty, span)?;
        let v = if a == b {
            u
        } else {
            emit_iota(emitter, b, elem_ty, span)?
        };
        let ty_a =
            require_tensor_type(elem_ty, &[a], "causal iota factor [a]", emitter.types, span)?;
        let ty_b =
            require_tensor_type(elem_ty, &[b], "causal iota factor [b]", emitter.types, span)?;
        let ty_a_1 =
            require_tensor_type(elem_ty, &[a, 1], "causal iota [a, 1]", emitter.types, span)?;
        let ty_1_b =
            require_tensor_type(elem_ty, &[1, b], "causal iota [1, b]", emitter.types, span)?;
        let ty_a_b =
            require_tensor_type(elem_ty, &[a, b], "causal iota [a, b]", emitter.types, span)?;

        // WHY: sequence indices up to 2^24 are exact in f32 (and 2^53 in f64).
        #[expect(clippy::cast_precision_loss)]
        let b_lit = emitter.emit_float(b as f64, elem_ty, span);
        let b_vec = emitter.emit_tensor_op(AirTensorOp::Fill, vec![u, b_lit], ty_a, span);
        let u_scaled = emitter.emit_tensor_op(AirTensorOp::Mul, vec![u, b_vec], ty_a, span);
        let u_col = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![u_scaled], ty_a_1, span);

        let one_lit = emitter.emit_float(1.0, elem_ty, span);
        let ones_b_1d = emitter.emit_tensor_op(AirTensorOp::Fill, vec![v, one_lit], ty_b, span);
        let ones_b = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![ones_b_1d], ty_1_b, span);
        let hi = emitter.emit_tensor_op(AirTensorOp::MatMul, vec![u_col, ones_b], ty_a_b, span);

        let ones_a_1d = emitter.emit_tensor_op(AirTensorOp::Fill, vec![u, one_lit], ty_a, span);
        let ones_a = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![ones_a_1d], ty_a_1, span);
        let v_row = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![v], ty_1_b, span);
        let lo = emitter.emit_tensor_op(AirTensorOp::MatMul, vec![ones_a, v_row], ty_a_b, span);

        let grid = emitter.emit_tensor_op(AirTensorOp::Add, vec![hi, lo], ty_a_b, span);
        return Ok(emitter.emit_tensor_op(AirTensorOp::Reshape, vec![grid], ty_n, span));
    }

    let n_usize = usize::try_from(n).map_err(|_| {
        reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "BatchedAttention causal sequence length overflows usize",
            span,
        )
    })?;
    let mut elems = Vec::with_capacity(n_usize);
    for idx in 0..n_usize {
        // WHY: sequence indices up to 2^24 are exact in f32 (and 2^53 in f64).
        #[expect(clippy::cast_precision_loss)]
        let val = idx as f64;
        elems.push(emitter.emit_float(val, elem_ty, span));
    }
    Ok(emitter.emit(AirExpr::Array(elems), ty_n, span))
}

/// Emit the `[R, T]` boolean lower-triangular causal mask (`c <= r % T`) by
/// building one `[T, T]` coordinate tile from `emit_iota(T)` and tiling it
/// across all `G * M` query heads with `Fill` — completely independent of
/// `G * M` and without any fixed row cap.
fn emit_causal_mask(
    emitter: &mut VjpEmitter<'_>,
    at: &AttentionTypes,
    scores_2d: AirValueId,
    span: Span,
) -> Result<AirValueId, Vec<ReverseAdError>> {
    let (Some(ty_t_1), Some(ty_1_t), Some(ty_t_t), Some(bool_r_t)) =
        (at.ty_t_1, at.ty_1_t, at.ty_t_t, at.ty_bool_r_t)
    else {
        return Err(reverse_ad_contract_error(
            "reverse_ad_attention_missing_type",
            "BatchedAttention causal mask types were not resolved",
            span,
        ));
    };

    let pos_t = emit_iota(emitter, at.t, at.elem_ty, span)?;
    let ty_t = require_tensor_type(at.elem_ty, &[at.t], "causal iota [T]", emitter.types, span)?;
    let pos_col = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![pos_t], ty_t_1, span);
    let one_lit = emitter.emit_float(1.0, at.elem_ty, span);
    let ones_1d = emitter.emit_tensor_op(AirTensorOp::Fill, vec![pos_t, one_lit], ty_t, span);
    let ones_row = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![ones_1d], ty_1_t, span);
    let row_idx_tt =
        emitter.emit_tensor_op(AirTensorOp::MatMul, vec![pos_col, ones_row], ty_t_t, span);
    let col_idx_tt = emitter.emit_tensor_op(AirTensorOp::Transpose, vec![row_idx_tt], ty_t_t, span);

    // When `G * M == 1`, `[R, T] == [T, T]` directly. When `G * M > 1`,
    // `scores_2d` has shape `[G*M*T, T]` (does not start with `[T, T]` and is
    // an exact multiple of `T*T`), so `Fill` tiles the `[T, T]` block `G * M`
    // times across heads.
    let (row_idx, col_idx) = if at.gm == 1 {
        (row_idx_tt, col_idx_tt)
    } else {
        let r_tiled = emitter.emit_tensor_op(
            AirTensorOp::Fill,
            vec![scores_2d, row_idx_tt],
            at.ty_r_t,
            span,
        );
        let c_tiled = emitter.emit_tensor_op(
            AirTensorOp::Fill,
            vec![scores_2d, col_idx_tt],
            at.ty_r_t,
            span,
        );
        (r_tiled, c_tiled)
    };

    Ok(emitter.emit_tensor_op(AirTensorOp::GtEq, vec![row_idx, col_idx], bool_r_t, span))
}

/// Emit the reverse-mode VJP for `AirTensorOp::BatchedAttention`.
///
/// Emits gradients for all four canonical operands `[q, k, v, scale]` in a
/// single pass (called on `op_idx == 0`; subsequent operand indices return
/// without re-emitting).
pub(super) fn emit_batched_attention_vjp(
    emitter: &mut VjpEmitter<'_>,
    spec: BatchedAttentionSpec,
    args: &[AirValueId],
    target: OperandVjp,
    replay_type_map: &FxHashMap<AirValueId, TypeId>,
) -> Result<(), Vec<ReverseAdError>> {
    let span = target.span;
    let at = resolve_attention_types(spec, args, replay_type_map, emitter.types, span)?;
    let [q, k, v, scale] = [args[0], args[1], args[2], args[3]];
    let perm_102 = AirPermutation::new(&[1, 0, 2]).ok_or_else(|| {
        reverse_ad_contract_error(
            "reverse_ad_attention_contract",
            "failed to construct [1, 0, 2] permutation for BatchedAttention VJP",
            span,
        )
    })?;

    // ── 1. Forward recomputation of attention weights P ──────────────
    let q_3d = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![q], at.ty_g_mt_d, span);
    let k_t = emitter.emit_tensor_op(AirTensorOp::Transpose, vec![k], at.ty_g_d_t, span);
    let u_3d = emitter.emit_tensor_op(AirTensorOp::MatMul, vec![q_3d, k_t], at.ty_g_mt_t, span);
    let scale_3d = emitter.emit_tensor_op(AirTensorOp::Fill, vec![u_3d, scale], at.ty_g_mt_t, span);
    let s_3d = emitter.emit_tensor_op(AirTensorOp::Mul, vec![u_3d, scale_3d], at.ty_g_mt_t, span);
    let s_2d = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![s_3d], at.ty_r_t, span);

    let causal_mask = if spec.policy == BuiltinAttentionPolicy::Causal {
        Some(emit_causal_mask(emitter, &at, s_2d, span)?)
    } else {
        None
    };

    let p_2d = if let Some(mask) = causal_mask {
        let neg_inf = emitter.emit_float(f64::NEG_INFINITY, at.elem_ty, span);
        let s_masked = emitter.emit_tensor_op(
            AirTensorOp::Select,
            vec![mask, s_2d, neg_inf],
            at.ty_r_t,
            span,
        );
        emitter.emit_tensor_op(AirTensorOp::Softmax, vec![s_masked], at.ty_r_t, span)
    } else {
        emitter.emit_tensor_op(AirTensorOp::Softmax, vec![s_2d], at.ty_r_t, span)
    };
    let p_3d = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![p_2d], at.ty_g_mt_t, span);

    // ── 2. Unpack upstream dY [T, H] -> dO [G, M*T, D] ───────────────
    let dy_t_h_d = emitter.emit_tensor_op(
        AirTensorOp::Reshape,
        vec![target.upstream],
        at.ty_t_gm_d,
        span,
    );
    let dy_h_t_d = emitter.emit_tensor_op(
        AirTensorOp::Permute(perm_102),
        vec![dy_t_h_d],
        at.ty_gm_t_d,
        span,
    );
    let do_3d = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![dy_h_t_d], at.ty_g_mt_d, span);

    // ── 3. Value & weight gradients from O = P @ V ───────────────────
    let p_3d_t = emitter.emit_tensor_op(AirTensorOp::Transpose, vec![p_3d], at.ty_g_t_mt, span);
    let dv = emitter.emit_tensor_op(AirTensorOp::MatMul, vec![p_3d_t, do_3d], at.v_ty, span);

    let v_t = emitter.emit_tensor_op(AirTensorOp::Transpose, vec![v], at.ty_g_d_t, span);
    let dp_3d = emitter.emit_tensor_op(AirTensorOp::MatMul, vec![do_3d, v_t], at.ty_g_mt_t, span);
    let dp_2d = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![dp_3d], at.ty_r_t, span);

    // ── 4. Softmax (+ causal mask) backward ──────────────────────────
    let zero_lit = causal_mask.map(|_| emitter.emit_float(0.0, at.elem_ty, span));
    let dp_eff = match (causal_mask, zero_lit) {
        (Some(mask), Some(zero)) => {
            // EDGE: zero masked lanes before multiplying by P so a non-finite
            // upstream on a masked position never leaks NaN into the row dot.
            emitter.emit_tensor_op(
                AirTensorOp::Select,
                vec![mask, dp_2d, zero],
                at.ty_r_t,
                span,
            )
        }
        _ => dp_2d,
    };
    let p_dp = emitter.emit_tensor_op(AirTensorOp::Mul, vec![p_2d, dp_eff], at.ty_r_t, span);
    let dot = emitter.emit_tensor_op(AirTensorOp::SumAxis { axis: 1 }, vec![p_dp], at.ty_r, span);
    let dot_2d = emitter.emit_tensor_op(AirTensorOp::Fill, vec![p_2d, dot], at.ty_r_t, span);
    let diff = emitter.emit_tensor_op(AirTensorOp::Sub, vec![dp_eff, dot_2d], at.ty_r_t, span);
    let ds_raw_2d = emitter.emit_tensor_op(AirTensorOp::Mul, vec![p_2d, diff], at.ty_r_t, span);
    let ds_2d = match (causal_mask, zero_lit) {
        (Some(mask), Some(zero)) => emitter.emit_tensor_op(
            AirTensorOp::Select,
            vec![mask, ds_raw_2d, zero],
            at.ty_r_t,
            span,
        ),
        _ => ds_raw_2d,
    };
    let ds_3d = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![ds_2d], at.ty_g_mt_t, span);

    // ── 5. Scale, query, and key gradients from S = scale * (Q @ K^T) ─
    let ds_u = emitter.emit_tensor_op(AirTensorOp::Mul, vec![ds_3d, u_3d], at.ty_g_mt_t, span);
    let dscale = emitter.emit_tensor_op(AirTensorOp::Sum, vec![ds_u], at.scale_ty, span);

    let du_3d = emitter.emit_tensor_op(AirTensorOp::Mul, vec![ds_3d, scale_3d], at.ty_g_mt_t, span);
    let dq_3d = emitter.emit_tensor_op(AirTensorOp::MatMul, vec![du_3d, k], at.ty_g_mt_d, span);
    let dq = emitter.emit_tensor_op(AirTensorOp::Reshape, vec![dq_3d], at.q_ty, span);

    let du_3d_t = emitter.emit_tensor_op(AirTensorOp::Transpose, vec![du_3d], at.ty_g_t_mt, span);
    let dk = emitter.emit_tensor_op(AirTensorOp::MatMul, vec![du_3d_t, q_3d], at.k_ty, span);

    emitter.accumulate(q, dq, at.q_ty, span);
    emitter.accumulate(k, dk, at.k_ty, span);
    emitter.accumulate(v, dv, at.v_ty, span);
    emitter.accumulate_scalar(scale, dscale, at.scale_ty, span);
    Ok(())
}

#[cfg(test)]
#[path = "vjp_attention_test.rs"]
mod tests;
