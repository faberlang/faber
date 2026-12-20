//! Finite-difference and fail-closed tests for `BatchedAttention` reverse-mode VJP.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use crate::reverse_ad::{ensure_batched_attention_types, transform_reverse_ad, validate_primal};
use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator,
    AirOriginRole, AirParam, AirTensorOp, AirValueId,
};
use handroll::FxHashMap;
use radix_hir::{DefId, HirParamMode};
use radix_lexer::{Span, Symbol};
use radix_types::{
    BuiltinAttentionPolicy, IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable,
    i64s_from_literal_index,
};
use std::collections::HashMap;

const FD_STEP: f64 = 1.0e-5;
const FD_TOL: f64 = 1.0e-6;

fn span() -> Span {
    Span::new(0, 10)
}

#[derive(Clone, Debug)]
enum EvalVal {
    Float { dims: Vec<usize>, data: Vec<f64> },
    Bool { dims: Vec<usize>, data: Vec<bool> },
    Tuple(Vec<EvalVal>),
    Unit,
}

impl EvalVal {
    fn scalar(v: f64) -> Self {
        Self::Float {
            dims: Vec::new(),
            data: vec![v],
        }
    }

    fn tensor(dims: &[usize], data: Vec<f64>) -> Self {
        assert_eq!(dims.iter().product::<usize>(), data.len());
        Self::Float {
            dims: dims.to_vec(),
            data,
        }
    }

    fn as_float(&self) -> (&[usize], &[f64]) {
        match self {
            Self::Float { dims, data } => (dims, data),
            other => panic!("expected Float val, got {other:?}"),
        }
    }

    fn as_bool(&self) -> (&[usize], &[bool]) {
        match self {
            Self::Bool { dims, data } => (dims, data),
            other => panic!("expected Bool val, got {other:?}"),
        }
    }
}

fn shape_of_type(ty: TypeId, types: &TypeTable) -> Vec<usize> {
    match types.get(types.peel_access_marker(ty).1) {
        Type::Tensor(_, shape) => i64s_from_literal_index(*shape, types)
            .expect("static shape")
            .into_iter()
            .map(|d| usize::try_from(d).expect("non-negative dim"))
            .collect(),
        _ => Vec::new(),
    }
}

fn forward_batched_attention(
    policy: BuiltinAttentionPolicy,
    g: usize,
    m: usize,
    t: usize,
    d: usize,
    q: &[f64],
    k: &[f64],
    v: &[f64],
    scale: f64,
) -> Vec<f64> {
    let h = g * m * d;
    let mut out = vec![0.0; t * h];
    for kv_h in 0..g {
        for q_sub in 0..m {
            let head = kv_h * m + q_sub;
            for r in 0..t {
                let col_end = match policy {
                    BuiltinAttentionPolicy::Causal => r + 1,
                    BuiltinAttentionPolicy::Full => t,
                };
                let mut scores = Vec::with_capacity(col_end);
                let mut max_s = f64::NEG_INFINITY;
                for c in 0..col_end {
                    let mut dot = 0.0;
                    for dim in 0..d {
                        let q_val = q[((kv_h * m + q_sub) * t + r) * d + dim];
                        let k_val = k[(kv_h * t + c) * d + dim];
                        dot += q_val * k_val;
                    }
                    let s = dot * scale;
                    max_s = max_s.max(s);
                    scores.push(s);
                }
                let exps: Vec<f64> = scores.iter().map(|s| (s - max_s).exp()).collect();
                let sum_exp: f64 = exps.iter().sum();
                for dim in 0..d {
                    let mut acc = 0.0;
                    for (c, &e) in exps.iter().enumerate() {
                        let w = e / sum_exp;
                        acc += w * v[(kv_h * t + c) * d + dim];
                    }
                    out[r * h + head * d + dim] = acc;
                }
            }
        }
    }
    out
}

fn eval_fill(like_dims: &[usize], val: &EvalVal) -> EvalVal {
    let (v_dims, v_data) = val.as_float();
    let total: usize = like_dims.iter().product();
    let data = if v_dims.is_empty() {
        vec![v_data[0]; total]
    } else if v_dims == like_dims {
        v_data.to_vec()
    } else if like_dims.starts_with(v_dims) {
        let rep = total / v_data.len();
        v_data
            .iter()
            .flat_map(|&x| std::iter::repeat_n(x, rep))
            .collect()
    } else {
        v_data.iter().copied().cycle().take(total).collect()
    };
    EvalVal::tensor(like_dims, data)
}

fn eval_matmul(lhs: &EvalVal, rhs: &EvalVal) -> EvalVal {
    let (ld, la) = lhs.as_float();
    let (rd, ra) = rhs.as_float();
    match (ld, rd) {
        ([m, k], [rk, n]) => {
            assert_eq!(k, rk);
            let mut out = vec![0.0; m * n];
            for i in 0..*m {
                for j in 0..*n {
                    let mut acc = 0.0;
                    for p in 0..*k {
                        acc += la[i * k + p] * ra[p * n + j];
                    }
                    out[i * n + j] = acc;
                }
            }
            EvalVal::tensor(&[*m, *n], out)
        }
        ([b, m, k], [rb, rk, n]) => {
            assert_eq!(b, rb);
            assert_eq!(k, rk);
            let mut out = vec![0.0; b * m * n];
            for bi in 0..*b {
                for i in 0..*m {
                    for j in 0..*n {
                        let mut acc = 0.0;
                        for p in 0..*k {
                            acc += la[(bi * m + i) * k + p] * ra[(bi * k + p) * n + j];
                        }
                        out[(bi * m + i) * n + j] = acc;
                    }
                }
            }
            EvalVal::tensor(&[*b, *m, *n], out)
        }
        _ => panic!("unexpected matmul shapes {ld:?} @ {rd:?}"),
    }
}

fn eval_transpose(v: &EvalVal) -> EvalVal {
    let (dims, data) = v.as_float();
    let rank = dims.len();
    assert!(rank >= 2);
    let rows = dims[rank - 2];
    let cols = dims[rank - 1];
    let batch: usize = dims[..rank - 2].iter().product();
    let mut new_dims = dims.to_vec();
    new_dims.swap(rank - 2, rank - 1);
    let mut out = vec![0.0; data.len()];
    for b in 0..batch {
        for r in 0..rows {
            for c in 0..cols {
                out[(b * cols + c) * rows + r] = data[(b * rows + r) * cols + c];
            }
        }
    }
    EvalVal::tensor(&new_dims, out)
}

fn eval_permute(v: &EvalVal, map: &[u8]) -> EvalVal {
    let (dims, data) = v.as_float();
    let rank = dims.len();
    assert_eq!(map.len(), rank);
    let out_dims: Vec<usize> = map.iter().map(|&a| dims[usize::from(a)]).collect();
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1] * dims[i + 1];
    }
    let total: usize = out_dims.iter().product();
    let mut out = Vec::with_capacity(total);
    for flat in 0..total {
        let mut rem = flat;
        let mut out_coords = vec![0usize; rank];
        for i in (0..rank).rev() {
            out_coords[i] = rem % out_dims[i];
            rem /= out_dims[i];
        }
        let mut in_flat = 0usize;
        for (out_axis, &coord) in out_coords.iter().enumerate() {
            let in_axis = usize::from(map[out_axis]);
            in_flat += coord * in_strides[in_axis];
        }
        out.push(data[in_flat]);
    }
    EvalVal::tensor(&out_dims, out)
}

fn eval_softmax_2d(v: &EvalVal) -> EvalVal {
    let (dims, data) = v.as_float();
    assert_eq!(dims.len(), 2);
    let (rows, cols) = (dims[0], dims[1]);
    let mut out = Vec::with_capacity(data.len());
    for r in 0..rows {
        let row = &data[r * cols..(r + 1) * cols];
        let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|&x| (x - max).exp()).collect();
        let sum: f64 = exps.iter().sum();
        out.extend(exps.into_iter().map(|e| e / sum));
    }
    EvalVal::tensor(dims, out)
}

fn eval_companion(
    companion: &AirFunction,
    types: &TypeTable,
    param_vals: Vec<EvalVal>,
) -> HashMap<AirValueId, EvalVal> {
    assert_eq!(companion.params.len(), param_vals.len());
    let mut env: HashMap<AirValueId, EvalVal> = companion
        .params
        .iter()
        .zip(param_vals)
        .map(|(p, v)| (p.value, v))
        .collect();
    for binding in &companion.body.bindings {
        let target_dims = shape_of_type(binding.ty, types);
        let val = match &binding.expr {
            AirExpr::Literal(AirLiteral::Float(v)) => EvalVal::scalar(*v),
            AirExpr::Copy(src) => env[src].clone(),
            AirExpr::Array(elems) => {
                let data: Vec<f64> = elems.iter().map(|id| env[id].as_float().1[0]).collect();
                EvalVal::tensor(&target_dims, data)
            }
            AirExpr::Tuple(elems) => {
                EvalVal::Tuple(elems.iter().map(|id| env[id].clone()).collect())
            }
            AirExpr::Binary { op, lhs, rhs } => {
                let l = env[lhs].as_float().1[0];
                let r = env[rhs].as_float().1[0];
                let res = match op {
                    crate::AirBinOp::Add => l + r,
                    crate::AirBinOp::Sub => l - r,
                    crate::AirBinOp::Mul => l * r,
                    crate::AirBinOp::Div => l / r,
                    other => panic!("unexpected scalar binop {other:?}"),
                };
                EvalVal::scalar(res)
            }
            AirExpr::TensorOp { op, args } => match op {
                AirTensorOp::BatchedAttention {
                    policy,
                    kv_heads,
                    q_per_kv,
                    seq,
                    head_dim,
                    ..
                } => {
                    let q = env[&args[0]].as_float().1;
                    let k = env[&args[1]].as_float().1;
                    let v = env[&args[2]].as_float().1;
                    let s = env[&args[3]].as_float().1[0];
                    let out = forward_batched_attention(
                        *policy,
                        *kv_heads as usize,
                        *q_per_kv as usize,
                        *seq as usize,
                        *head_dim as usize,
                        q,
                        k,
                        v,
                        s,
                    );
                    EvalVal::tensor(&target_dims, out)
                }
                AirTensorOp::Reshape => {
                    let (_, data) = env[&args[0]].as_float();
                    EvalVal::tensor(&target_dims, data.to_vec())
                }
                AirTensorOp::Transpose => eval_transpose(&env[&args[0]]),
                AirTensorOp::Permute(map) => eval_permute(&env[&args[0]], map.as_slice()),
                AirTensorOp::MatMul => eval_matmul(&env[&args[0]], &env[&args[1]]),
                AirTensorOp::Fill => {
                    let (like_dims, _) = env[&args[0]].as_float();
                    eval_fill(like_dims, &env[&args[1]])
                }
                AirTensorOp::Softmax => eval_softmax_2d(&env[&args[0]]),
                AirTensorOp::Sum => {
                    let (_, data) = env[&args[0]].as_float();
                    EvalVal::scalar(data.iter().sum())
                }
                AirTensorOp::SumAxis { axis } => {
                    let (dims, data) = env[&args[0]].as_float();
                    assert_eq!(dims.len(), 2);
                    assert_eq!(*axis, 1);
                    let (rows, cols) = (dims[0], dims[1]);
                    let out: Vec<f64> = (0..rows)
                        .map(|r| data[r * cols..(r + 1) * cols].iter().sum())
                        .collect();
                    EvalVal::tensor(&[rows], out)
                }
                AirTensorOp::Add | AirTensorOp::Sub | AirTensorOp::Mul | AirTensorOp::Div => {
                    let (ld, la) = env[&args[0]].as_float();
                    let (rd, ra) = env[&args[1]].as_float();
                    assert_eq!(ld, rd);
                    let data: Vec<f64> = la
                        .iter()
                        .zip(ra)
                        .map(|(&a, &b)| match op {
                            AirTensorOp::Add => a + b,
                            AirTensorOp::Sub => a - b,
                            AirTensorOp::Mul => a * b,
                            AirTensorOp::Div => a / b,
                            _ => unreachable!(),
                        })
                        .collect();
                    EvalVal::tensor(ld, data)
                }
                AirTensorOp::GtEq => {
                    let (ld, la) = env[&args[0]].as_float();
                    let (rd, ra) = env[&args[1]].as_float();
                    assert_eq!(ld, rd);
                    let data: Vec<bool> = la.iter().zip(ra).map(|(&a, &b)| a >= b).collect();
                    EvalVal::Bool {
                        dims: ld.to_vec(),
                        data,
                    }
                }
                AirTensorOp::Select => {
                    let (md, mask) = env[&args[0]].as_bool();
                    let (td, then_d) = env[&args[1]].as_float();
                    let (ed, else_d) = env[&args[2]].as_float();
                    let data: Vec<f64> = mask
                        .iter()
                        .enumerate()
                        .map(|(i, &m)| {
                            if m {
                                if td.is_empty() { then_d[0] } else { then_d[i] }
                            } else if ed.is_empty() {
                                else_d[0]
                            } else {
                                else_d[i]
                            }
                        })
                        .collect();
                    EvalVal::tensor(md, data)
                }
                other => panic!("unexpected tensor op in attention companion: {other:?}"),
            },
            other => panic!("unexpected expr in attention companion: {other:?}"),
        };
        env.insert(binding.value, val);
    }
    env
}

fn build_attention_primal(
    policy: BuiltinAttentionPolicy,
    g: u64,
    m: u64,
    t: u64,
    d: u64,
) -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let dim = |types: &mut TypeTable, v: u64| types.intern_index(IndexExpr::Literal(v));
    let [gd, md, td, dd] = [g, m, t, d].map(|v| dim(&mut types, v));
    let hd = dim(&mut types, g * m * d);
    let q_shape = types.intern_index(IndexExpr::Tuple(vec![gd, md, td, dd]));
    let kv_shape = types.intern_index(IndexExpr::Tuple(vec![gd, td, dd]));
    let out_shape = types.intern_index(IndexExpr::Tuple(vec![td, hd]));
    let q_ty = types.tensor_with_shape(f64_ty, q_shape);
    let k_ty = types.tensor_with_shape(f64_ty, kv_shape);
    let v_ty = types.tensor_with_shape(f64_ty, kv_shape);
    let out_ty = types.tensor_with_shape(f64_ty, out_shape);
    types.unit();
    types.tuple(vec![q_ty, k_ty, v_ty]);

    let mk_param = |id: u32, ty: TypeId| AirParam {
        value: AirValueId(id),
        source: DefId(id + 1),
        name: Some(Symbol(id)),
        ty,
        mode: HirParamMode::Owned,
        span: span(),
    };
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(50),
        name: Symbol(50),
        params: vec![
            mk_param(0, q_ty),
            mk_param(1, k_ty),
            mk_param(2, v_ty),
            mk_param(3, f64_ty),
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(4),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::BatchedAttention {
                        policy,
                        kv_heads: g as i64,
                        q_per_kv: m as i64,
                        seq: t as i64,
                        head_dim: d as i64,
                        hidden: (g * m * d) as i64,
                    },
                    args: vec![AirValueId(0), AirValueId(1), AirValueId(2), AirValueId(3)],
                },
                ty: out_ty,
                span: span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(4)),
            span(),
        ),
        return_ty: out_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}

fn check_attention_case(
    policy: BuiltinAttentionPolicy,
    g: usize,
    m: usize,
    t: usize,
    d: usize,
    scale: f64,
    q_scale: f64,
) {
    let (mut types, primal) =
        build_attention_primal(policy, g as u64, m as u64, t as u64, d as u64);
    ensure_batched_attention_types(&primal, &mut types);
    validate_primal(&primal, &types, None, true).expect("attention primal must validate");

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(100),
        &FxHashMap::default(),
    )
    .expect("attention transform must succeed");

    let h = g * m * d;
    let q_data: Vec<f64> = (0..g * m * t * d)
        .map(|i| q_scale * (((i * 7 + 3) % 13) as f64 - 6.0) * 0.19)
        .collect();
    let k_data: Vec<f64> = (0..g * t * d)
        .map(|i| q_scale * (((i * 5 + 1) % 11) as f64 - 5.0) * 0.21)
        .collect();
    let v_data: Vec<f64> = (0..g * t * d)
        .map(|i| (((i * 11 + 2) % 9) as f64 - 4.0) * 0.31)
        .collect();
    let dy_data: Vec<f64> = (0..t * h)
        .map(|i| (((i * 13 + 4) % 17) as f64 - 8.0) * 0.27)
        .collect();

    let env = eval_companion(
        &companion,
        &types,
        vec![
            EvalVal::tensor(&[g, m, t, d], q_data.clone()),
            EvalVal::tensor(&[g, t, d], k_data.clone()),
            EvalVal::tensor(&[g, t, d], v_data.clone()),
            EvalVal::scalar(scale),
            EvalVal::tensor(&[t, h], dy_data.clone()),
        ],
    );
    let result_id = companion.body.result.expect("companion result");
    let EvalVal::Tuple(grads) = &env[&result_id] else {
        panic!("expected gradient tuple");
    };
    assert_eq!(grads.len(), 3);
    let dq = grads[0].as_float().1;
    let dk = grads[1].as_float().1;
    let dv = grads[2].as_float().1;

    // Also verify the scalar scale gradient emitted by the walk (bound to Sum of ds_u).
    let dscale_binding = companion
        .body
        .bindings
        .iter()
        .find(|b| {
            matches!(
                b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Sum,
                    ..
                }
            )
        })
        .expect("attention companion must emit Sum for dscale");
    let dscale = env[&dscale_binding.value].as_float().1[0];

    let loss = |q: &[f64], k: &[f64], v: &[f64], s: f64| -> f64 {
        let out = forward_batched_attention(policy, g, m, t, d, q, k, v, s);
        out.iter().zip(&dy_data).map(|(o, dy)| o * dy).sum()
    };

    for i in 0..q_data.len() {
        let mut qp = q_data.clone();
        let mut qm = q_data.clone();
        qp[i] += FD_STEP;
        qm[i] -= FD_STEP;
        let fd = (loss(&qp, &k_data, &v_data, scale) - loss(&qm, &k_data, &v_data, scale))
            / (2.0 * FD_STEP);
        assert!(
            dq[i].is_finite() && (dq[i] - fd).abs() <= FD_TOL,
            "{policy:?} dQ[{i}]: analytic {} vs fd {fd}",
            dq[i]
        );
    }
    for i in 0..k_data.len() {
        let mut kp = k_data.clone();
        let mut km = k_data.clone();
        kp[i] += FD_STEP;
        km[i] -= FD_STEP;
        let fd = (loss(&q_data, &kp, &v_data, scale) - loss(&q_data, &km, &v_data, scale))
            / (2.0 * FD_STEP);
        assert!(
            dk[i].is_finite() && (dk[i] - fd).abs() <= FD_TOL,
            "{policy:?} dK[{i}]: analytic {} vs fd {fd}",
            dk[i]
        );
    }
    for i in 0..v_data.len() {
        let mut vp = v_data.clone();
        let mut vm = v_data.clone();
        vp[i] += FD_STEP;
        vm[i] -= FD_STEP;
        let fd = (loss(&q_data, &k_data, &vp, scale) - loss(&q_data, &k_data, &vm, scale))
            / (2.0 * FD_STEP);
        assert!(
            dv[i].is_finite() && (dv[i] - fd).abs() <= FD_TOL,
            "{policy:?} dV[{i}]: analytic {} vs fd {fd}",
            dv[i]
        );
    }
    let fd_scale = (loss(&q_data, &k_data, &v_data, scale + FD_STEP)
        - loss(&q_data, &k_data, &v_data, scale - FD_STEP))
        / (2.0 * FD_STEP);
    assert!(
        dscale.is_finite() && (dscale - fd_scale).abs() <= FD_TOL,
        "{policy:?} dScale: analytic {dscale} vs fd {fd_scale}"
    );
}

#[test]
fn batched_attention_full_mha_vjp_matches_finite_differences() {
    check_attention_case(BuiltinAttentionPolicy::Full, 2, 1, 3, 4, 0.37, 1.0);
}

#[test]
fn batched_attention_causal_single_head_vjp_matches_finite_differences() {
    check_attention_case(BuiltinAttentionPolicy::Causal, 1, 1, 4, 3, 0.5, 1.0);
}

#[test]
fn batched_attention_causal_gqa_vjp_matches_finite_differences() {
    check_attention_case(BuiltinAttentionPolicy::Causal, 2, 2, 3, 4, 0.25, 1.0);
}

#[test]
fn batched_attention_full_gqa_vjp_matches_finite_differences() {
    check_attention_case(BuiltinAttentionPolicy::Full, 2, 3, 2, 3, 0.45, 1.0);
}

#[test]
fn batched_attention_causal_seq_one_and_large_scores_are_numerically_stable() {
    check_attention_case(BuiltinAttentionPolicy::Causal, 2, 2, 1, 3, 0.5, 1.0);
    // Large-magnitude Q/K scores (~±50) verify stable softmax recomputation and VJP.
    check_attention_case(BuiltinAttentionPolicy::Causal, 1, 2, 3, 3, 1.0, 5.0);
}

#[test]
fn batched_attention_causal_factored_iota_seq_matches_finite_differences() {
    // `seq = 20 = 4 * 5` exercises the factored `MatMul` iota path (`n > 16`)
    // tiled across multiple heads (`G = 2, M = 1`).
    check_attention_case(BuiltinAttentionPolicy::Causal, 2, 1, 20, 2, 0.3, 1.0);
}

#[test]
fn batched_attention_causal_beyond_65536_rows_transforms_compactly() {
    // 32 query heads x 4,096 seq = 131,072 rows (exceeds the old 65,536-row cap).
    // Factored iota (`4096 = 64 * 64 -> 8 * 8`) + `[T, T]` tiling keeps the
    // generated companion compact with O(log T) bindings.
    let (mut types, primal) =
        build_attention_primal(BuiltinAttentionPolicy::Causal, 32, 1, 4096, 64);
    ensure_batched_attention_types(&primal, &mut types);
    validate_primal(&primal, &types, None, true)
        .expect("large causal attention primal must validate");

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(102),
        Symbol(102),
        &FxHashMap::default(),
    )
    .expect("32-head 4096-seq causal attention must transform without row cap");

    assert!(
        companion.body.bindings.len() < 120,
        "factored causal mask must stay compact; emitted {} bindings",
        companion.body.bindings.len()
    );
}

#[test]
fn batched_attention_vjp_fails_closed_without_preinterned_types_and_on_bad_contract() {
    // Missing pre-interned intermediate types -> fail closed with TypeAbsent.
    let (types, primal) = build_attention_primal(BuiltinAttentionPolicy::Causal, 1, 2, 3, 4);
    let mut names = AirNameAllocator::new();
    let errs = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(101),
        Symbol(101),
        &FxHashMap::default(),
    )
    .expect_err("BatchedAttention VJP must fail closed without pre-interned types");
    assert!(
        errs.iter()
            .any(|e| e.issue() == "reverse_ad_attention_missing_type"),
        "expected reverse_ad_attention_missing_type, got {errs:?}"
    );

    // Malformed hidden extent -> fail closed in validate_primal.
    let (types, mut bad_hidden) =
        build_attention_primal(BuiltinAttentionPolicy::Causal, 1, 2, 3, 4);
    if let AirExpr::TensorOp {
        op: AirTensorOp::BatchedAttention { hidden, .. },
        ..
    } = &mut bad_hidden.body.bindings[0].expr
    {
        *hidden = 999;
    }
    let errs = validate_primal(&bad_hidden, &types, None, true)
        .expect_err("mismatched hidden must fail validation");
    assert!(
        errs.iter()
            .any(|e| e.issue() == "reverse_ad_attention_contract"),
        "expected reverse_ad_attention_contract, got {errs:?}"
    );

    // Malformed arity -> fail closed in validate_primal.
    let (types, mut bad_arity) = build_attention_primal(BuiltinAttentionPolicy::Full, 1, 1, 2, 2);
    if let AirExpr::TensorOp { args, .. } = &mut bad_arity.body.bindings[0].expr {
        args.pop();
    }
    let errs = validate_primal(&bad_arity, &types, None, true)
        .expect_err("missing scale operand must fail validation");
    assert!(
        errs.iter()
            .any(|e| e.issue() == "reverse_ad_attention_arity"),
        "expected reverse_ad_attention_arity, got {errs:?}"
    );
}
