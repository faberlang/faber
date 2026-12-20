//! Unit tests for per-op VJP emission helpers in `vjp_ops.rs`.

use super::*;
use crate::AirFunctionId;
use crate::AirLiteral;
use crate::AirNameAllocator;
use crate::AirOriginRole;
use radix_types::{IndexExpr, IndexId, Primitive, Type};

fn span() -> Span {
    Span::new(0, 10)
}

fn issues(errors: &[ReverseAdError]) -> Vec<&'static str> {
    errors.iter().map(ReverseAdError::issue).collect()
}

fn tensor_ty(types: &mut TypeTable, dims: &[u64]) -> TypeId {
    let f32_ty = types.primitive(Primitive::Float);
    let dim_ids: Vec<IndexId> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    types.intern(Type::Tensor(f32_ty, shape))
}

#[test]
fn scalar_binary_vjp_declines_non_float_or_mismatched_width() {
    let types = TypeTable::new();
    let f_ty = types.primitive(Primitive::Float);
    let i_ty = types.primitive(Primitive::Int);
    let lhs = AirValueId(1);
    let rhs = AirValueId(2);
    let upstream = AirValueId(3);
    let mut replay_types = FxHashMap::default();
    replay_types.insert(lhs, f_ty);
    replay_types.insert(rhs, i_ty);

    let binding = AirBinding {
        value: AirValueId(4),
        expr: AirExpr::Binary {
            op: AirBinOp::Mul,
            lhs,
            rhs,
        },
        ty: f_ty,
        span: span(),
        role: AirOriginRole::Primal,
    };
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );
    let err = emit_scalar_binary_vjp(
        &mut emitter,
        &binding,
        AirBinOp::Mul,
        (lhs, rhs),
        upstream,
        &replay_types,
    )
    .expect_err("mismatched operand width must fail closed");
    assert_eq!(issues(&err), ["reverse_ad_binary_operand_width"]);

    let int_binding = AirBinding {
        ty: i_ty,
        ..binding
    };
    let err = emit_scalar_binary_vjp(
        &mut emitter,
        &int_binding,
        AirBinOp::Add,
        (lhs, rhs),
        upstream,
        &replay_types,
    )
    .expect_err("non-float scalar binary op must fail closed");
    assert_eq!(issues(&err), ["reverse_ad_binary_op_unsupported"]);
}

#[test]
fn softmax_vjp_uses_interned_reduced_type_and_rejects_unknown_rank() {
    let mut types = TypeTable::new();
    let x_ty = tensor_ty(&mut types, &[2, 3]);
    let reduced_ty = tensor_ty(&mut types, &[2]);
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    {
        let mut emitter = VjpEmitter::new(
            &mut body,
            &mut cotangents,
            &mut names,
            &types,
            AirFunctionId(0),
        );
        emit_softmax_vjp(
            &mut emitter,
            AirValueId(10),
            OperandVjp {
                arg: AirValueId(1),
                grad_ty: x_ty,
                result_ty: x_ty,
                upstream: AirValueId(2),
                span: span(),
            },
        )
        .expect("known-rank softmax VJP");
    }

    let sum_axis_binding = body
        .iter()
        .find(|b| {
            matches!(
                b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::SumAxis { axis: 1 },
                    ..
                }
            )
        })
        .expect("SumAxis binding");
    assert_eq!(sum_axis_binding.ty, reduced_ty);

    let unknown_rank_ty = types.primitive(Primitive::Float);
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );
    let err = emit_softmax_vjp(
        &mut emitter,
        AirValueId(10),
        OperandVjp {
            arg: AirValueId(1),
            grad_ty: unknown_rank_ty,
            result_ty: unknown_rank_ty,
            upstream: AirValueId(2),
            span: span(),
        },
    )
    .expect_err("unknown rank must fail closed");
    assert_eq!(issues(&err), ["reverse_ad_softmax_rank"]);
}

#[test]
fn crux_entropia_vjp_divides_rank2_by_batch_and_skips_divisor_for_rank1() {
    let mut types = TypeTable::new();
    let rank1_ty = tensor_ty(&mut types, &[4]);
    let rank2_ty = tensor_ty(&mut types, &[3, 4]);
    let scalar_ty = types.primitive(Primitive::Float);
    let mut body_r1 = Vec::new();
    let mut cotangents_r1 = FxHashMap::default();
    let mut names_r1 = AirNameAllocator::new();
    let mut emitter_r1 = VjpEmitter::new(
        &mut body_r1,
        &mut cotangents_r1,
        &mut names_r1,
        &types,
        AirFunctionId(0),
    );
    emit_crux_entropia_vjp(
        &mut emitter_r1,
        &[AirValueId(1), AirValueId(2)],
        OperandVjp {
            arg: AirValueId(1),
            grad_ty: rank1_ty,
            result_ty: scalar_ty,
            upstream: AirValueId(3),
            span: span(),
        },
    )
    .expect("rank-1 crux_entropia");
    // Neither rank needs a class-axis reduction for softmax minus targets.
    assert!(!body_r1.iter().any(|b| matches!(
        b.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Sum,
            ..
        }
    )));
    assert!(
        !body_r1.iter().any(|b| matches!(
            b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { .. },
                ..
            }
        )),
        "rank-1 cross-entropy must not emit a row reduction"
    );
    assert!(
        !body_r1.iter().any(
            |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (*n - 4.0).abs() < 0.5)
        ),
        "rank-1 cross-entropy must not emit the class count as a batch divisor"
    );

    let mut body_r2 = Vec::new();
    let mut cotangents_r2 = FxHashMap::default();
    let mut names_r2 = AirNameAllocator::new();
    let mut emitter_r2 = VjpEmitter::new(
        &mut body_r2,
        &mut cotangents_r2,
        &mut names_r2,
        &types,
        AirFunctionId(0),
    );
    emit_crux_entropia_vjp(
        &mut emitter_r2,
        &[AirValueId(1), AirValueId(2)],
        OperandVjp {
            arg: AirValueId(1),
            grad_ty: rank2_ty,
            result_ty: scalar_ty,
            upstream: AirValueId(3),
            span: span(),
        },
    )
    .expect("rank-2 crux_entropia");
    let batch_literal = body_r2
        .iter()
        .find(
            |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (*n - 3.0).abs() < 0.5),
        )
        .expect("rank-2 cross-entropy carries the leading batch extent")
        .value;
    assert!(
        body_r2.iter().any(|b| matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Div,
                args,
            } if args.len() == 2 && args[1] == batch_literal
        )),
        "rank-2 cross-entropy must divide by leading batch extent"
    );
    assert!(!body_r2.iter().any(|b| matches!(
        b.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::SumAxis { .. },
            ..
        }
    )));
}

#[test]
fn crux_entropia_vjp_subtracts_targets_without_reduction_or_epsilon() {
    let mut types = TypeTable::new();
    let logits = AirValueId(1);
    let targets = AirValueId(2);
    let rank2_ty = tensor_ty(&mut types, &[2, 4]);
    let scalar_ty = types.primitive(Primitive::Float);
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );
    emit_crux_entropia_vjp(
        &mut emitter,
        &[logits, targets],
        OperandVjp {
            arg: logits,
            grad_ty: rank2_ty,
            result_ty: scalar_ty,
            upstream: AirValueId(3),
            span: span(),
        },
    )
    .expect("no reduced tensor type needed");
    let softmax = body.iter().find(|b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Softmax, args } if args == &[logits])).unwrap().value;
    assert!(body.iter().any(|b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Sub, args } if args == &[softmax, targets])));
    assert!(
        !body
            .iter()
            .any(|b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if *n == 1e-7))
    );
    assert!(!body.iter().any(|b| matches!(
        b.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Sum | AirTensorOp::SumAxis { .. },
            ..
        }
    )));
}

#[test]
fn select_vjp_enforces_arity_before_skipping_mask_operand() {
    let mut types = TypeTable::new();
    let x_ty = tensor_ty(&mut types, &[4]);
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );

    let err = emit_select_vjp(
        &mut emitter,
        0,
        &[AirValueId(1), AirValueId(2)],
        OperandVjp {
            arg: AirValueId(1),
            grad_ty: x_ty,
            result_ty: x_ty,
            upstream: AirValueId(4),
            span: span(),
        },
    )
    .expect_err("malformed select arity must fail even on mask operand");
    assert_eq!(issues(&err), ["reverse_ad_select_arity"]);

    emit_select_vjp(
        &mut emitter,
        0,
        &[AirValueId(1), AirValueId(2), AirValueId(3)],
        OperandVjp {
            arg: AirValueId(1),
            grad_ty: x_ty,
            result_ty: x_ty,
            upstream: AirValueId(4),
            span: span(),
        },
    )
    .expect("mask operand is skipped for valid 3-arg select");
    assert!(body.is_empty());
    assert!(cotangents.is_empty());
}

#[test]
fn matmul_vjp_fails_closed_when_transpose_type_is_absent() {
    let mut types = TypeTable::new();
    let mat_ty = tensor_ty(&mut types, &[2, 3]);
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );
    let replay_types = FxHashMap::default();
    let transpose_types = FxHashMap::default();

    let err = emit_matmul_vjp(
        &mut emitter,
        0,
        &[AirValueId(1), AirValueId(2)],
        OperandVjp {
            arg: AirValueId(1),
            grad_ty: mat_ty,
            result_ty: mat_ty,
            upstream: AirValueId(3),
            span: span(),
        },
        &replay_types,
        &transpose_types,
    )
    .expect_err("missing transpose type must fail closed");
    assert_eq!(issues(&err), ["reverse_ad_missing_transpose_type"]);
}

/// A shorter matmul operand receives a cotangent matmul over the result's
/// batch dims, reduced over the non-shared batch axis back to its shape.
#[test]
fn matmul_vjp_reduces_the_shorter_operand_over_non_shared_batch_axes() {
    let mut types = TypeTable::new();
    let left_ty = tensor_ty(&mut types, &[2, 3]);
    let right_ty = tensor_ty(&mut types, &[4, 3, 5]);
    let right_t_ty = tensor_ty(&mut types, &[4, 5, 3]);
    let result_ty = tensor_ty(&mut types, &[4, 2, 5]);
    let contrib_ty = tensor_ty(&mut types, &[4, 2, 3]);
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );
    let replay_types = FxHashMap::from_iter([(AirValueId(2), right_ty)]);
    let transpose_types = FxHashMap::from_iter([(right_ty, right_t_ty)]);

    emit_matmul_vjp(
        &mut emitter,
        0,
        &[AirValueId(1), AirValueId(2)],
        OperandVjp {
            arg: AirValueId(1),
            grad_ty: left_ty,
            result_ty,
            upstream: AirValueId(3),
            span: span(),
        },
        &replay_types,
        &transpose_types,
    )
    .expect("the shorter operand's cotangent reduces over axis 1");

    let ops: Vec<(&AirTensorOp, Vec<u64>)> = body
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp { op, .. } => Some((op, shape_dims(&types, binding.ty))),
            _ => None,
        })
        .collect();
    assert_eq!(
        ops[0],
        (&AirTensorOp::Transpose, shape_dims(&types, right_t_ty))
    );
    assert_eq!(
        ops[1],
        (&AirTensorOp::MatMul, shape_dims(&types, contrib_ty))
    );
    assert_eq!(
        ops[2],
        (
            &AirTensorOp::SumAxis { axis: 0 },
            shape_dims(&types, left_ty)
        )
    );
}

/// A shorter argument's cotangent is the transposed shorter receiver's product
/// with the upstream, reduced over the non-shared leading batch axis.
#[test]
fn matmul_vjp_reduces_the_shorter_argument_over_leading_batch_axes() {
    let mut types = TypeTable::new();
    let left_ty = tensor_ty(&mut types, &[4, 5, 2]);
    let left_t_ty = tensor_ty(&mut types, &[4, 2, 5]);
    let right_ty = tensor_ty(&mut types, &[2, 5]);
    let result_ty = tensor_ty(&mut types, &[4, 5, 5]);
    let contrib_ty = tensor_ty(&mut types, &[4, 2, 5]);
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );
    let replay_types = FxHashMap::from_iter([(AirValueId(1), left_ty)]);
    let transpose_types = FxHashMap::from_iter([(left_ty, left_t_ty)]);

    emit_matmul_vjp(
        &mut emitter,
        1,
        &[AirValueId(1), AirValueId(2)],
        OperandVjp {
            arg: AirValueId(2),
            grad_ty: right_ty,
            result_ty,
            upstream: AirValueId(3),
            span: span(),
        },
        &replay_types,
        &transpose_types,
    )
    .expect("the shorter argument's cotangent reduces over axis 0");

    let ops: Vec<(&AirTensorOp, Vec<u64>)> = body
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp { op, .. } => Some((op, shape_dims(&types, binding.ty))),
            _ => None,
        })
        .collect();
    assert_eq!(
        ops[0],
        (&AirTensorOp::Transpose, shape_dims(&types, left_t_ty))
    );
    assert_eq!(
        ops[1],
        (&AirTensorOp::MatMul, shape_dims(&types, contrib_ty))
    );
    assert_eq!(
        ops[2],
        (
            &AirTensorOp::SumAxis { axis: 0 },
            shape_dims(&types, right_ty)
        )
    );
}

/// The literal tuple dims of a tensor type, so shapes compare by extent
/// rather than by `TypeId` or interned `IndexId` spelling.
fn shape_dims(types: &TypeTable, ty: TypeId) -> Vec<u64> {
    match types.get(ty) {
        Type::Tensor(_, shape) => match types.get_index(*shape) {
            IndexExpr::Tuple(dims) => dims
                .iter()
                .map(|dim| match types.get_index(*dim) {
                    IndexExpr::Literal(extent) => *extent,
                    other => panic!("literal extent expected, found {other:?}"),
                })
                .collect(),
            other => panic!("tuple shape expected, found {other:?}"),
        },
        other => panic!("tensor type expected, found {other:?}"),
    }
}

#[test]
fn indexed_op_vjps_fail_closed_on_missing_ids_operand() {
    let mut types = TypeTable::new();
    let x_ty = tensor_ty(&mut types, &[4]);
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut names = AirNameAllocator::new();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types,
        AirFunctionId(0),
    );
    let target = OperandVjp {
        arg: AirValueId(1),
        grad_ty: x_ty,
        result_ty: x_ty,
        upstream: AirValueId(3),
        span: span(),
    };

    assert_eq!(
        issues(&emit_gather_vjp(&mut emitter, &[AirValueId(1)], target).unwrap_err()),
        ["reverse_ad_gather_arity"]
    );
    assert_eq!(
        issues(&emit_indexed_gather_vjp(&mut emitter, 0, &[AirValueId(1)], target).unwrap_err()),
        ["reverse_ad_indexed_gather_arity"]
    );
    assert_eq!(
        issues(
            &emit_indexed_scatter_updates_vjp(&mut emitter, 0, &[AirValueId(1)], target)
                .unwrap_err()
        ),
        ["reverse_ad_indexed_scatter_arity"]
    );
    assert_eq!(
        issues(&emit_scatter_add_vjp(&mut emitter, &[], target).unwrap_err()),
        ["reverse_ad_scatter_add_arity"]
    );
}

// ── Numerical gradient & contract tests for Max, Min, Fill, IndexedScatter ──

mod missing_ops_numerical {
    #![allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        clippy::float_cmp
    )]

    use super::*;
    use crate::reverse_ad::{
        ensure_broadcast_reduction_types, ensure_vjp_mask_types, reverse_ad_op_supported,
        transform_reverse_ad, validate_primal,
    };
    use crate::{AirBlock, AirFunction, AirFunctionId, AirOriginRole, AirParam};
    use radix_hir::{DefId, HirParamMode};
    use radix_lexer::Symbol;
    use radix_types::{NumericWidth, i64s_from_literal_index};
    use std::collections::HashMap;

    const FD_STEP: f64 = 1.0e-5;
    const FD_TOL: f64 = 1.0e-6;

    #[derive(Clone, Debug)]
    enum Val {
        Float { dims: Vec<usize>, data: Vec<f64> },
        Bool { dims: Vec<usize>, data: Vec<bool> },
        Int(Vec<i64>),
        Tuple(Vec<Val>),
        Unit,
    }

    impl Val {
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

        fn ids(data: Vec<i64>) -> Self {
            Self::Int(data)
        }

        fn as_float(&self) -> (&[usize], &[f64]) {
            match self {
                Self::Float { dims, data } => (dims, data),
                other => panic!("expected Float, got {other:?}"),
            }
        }

        fn as_bool(&self) -> (&[usize], &[bool]) {
            match self {
                Self::Bool { dims, data } => (dims, data),
                other => panic!("expected Bool, got {other:?}"),
            }
        }

        fn as_ids(&self) -> &[i64] {
            match self {
                Self::Int(data) => data,
                other => panic!("expected Int ids, got {other:?}"),
            }
        }
    }

    fn eval_fill(like_dims: &[usize], val: &Val) -> Val {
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
        Val::tensor(like_dims, data)
    }

    fn eval_sum_axis(v: &Val, axis: i64) -> Val {
        let (dims, data) = v.as_float();
        let axis = usize::try_from(axis).expect("non-negative axis");
        let outer: usize = dims[..axis].iter().product();
        let extent = dims[axis];
        let inner: usize = dims[axis + 1..].iter().product();
        let mut out_dims = dims.to_vec();
        out_dims.remove(axis);
        let mut out = vec![0.0; outer * inner];
        for o in 0..outer {
            for e in 0..extent {
                for i in 0..inner {
                    out[o * inner + i] += data[(o * extent + e) * inner + i];
                }
            }
        }
        Val::tensor(&out_dims, out)
    }

    fn eval_indexed_gather(src: &Val, ids: &Val, axis: u32) -> Val {
        let (dims, data) = src.as_float();
        let id_slice = ids.as_ids();
        let axis = axis as usize;
        let outer: usize = dims[..axis].iter().product();
        let extent = dims[axis];
        let inner: usize = dims[axis + 1..].iter().product();
        let mut out_dims = dims.to_vec();
        out_dims[axis] = id_slice.len();
        let mut out = Vec::with_capacity(outer * id_slice.len() * inner);
        for o in 0..outer {
            for &id in id_slice {
                let idx = usize::try_from(id).expect("non-negative id");
                assert!(idx < extent);
                let start = (o * extent + idx) * inner;
                out.extend_from_slice(&data[start..start + inner]);
            }
        }
        Val::tensor(&out_dims, out)
    }

    fn eval_indexed_scatter(
        dst: &Val,
        ids: &Val,
        updates: &Val,
        axis: u32,
        policy: IndexedScatterPolicy,
    ) -> Val {
        let (dims, dst_data) = dst.as_float();
        let (_, upd_data) = updates.as_float();
        let id_slice = ids.as_ids();
        let axis = axis as usize;
        let outer: usize = dims[..axis].iter().product();
        let extent = dims[axis];
        let inner: usize = dims[axis + 1..].iter().product();
        let mut out = dst_data.to_vec();
        for o in 0..outer {
            for (lane, &id) in id_slice.iter().enumerate() {
                let idx = usize::try_from(id).expect("non-negative id");
                assert!(idx < extent);
                let src_base = (o * id_slice.len() + lane) * inner;
                let dst_base = (o * extent + idx) * inner;
                for c in 0..inner {
                    let cur = out[dst_base + c];
                    let upd = upd_data[src_base + c];
                    out[dst_base + c] = match policy {
                        IndexedScatterPolicy::Overwrite => upd,
                        IndexedScatterPolicy::Sum => cur + upd,
                        IndexedScatterPolicy::Product => cur * upd,
                        IndexedScatterPolicy::Max => cur.max(upd),
                        IndexedScatterPolicy::Min => cur.min(upd),
                    };
                }
            }
        }
        Val::tensor(dims, out)
    }

    fn shape_of(ty: TypeId, types: &TypeTable) -> Vec<usize> {
        match types.get(types.peel_access_marker(ty).1) {
            Type::Tensor(_, shape) => i64s_from_literal_index(*shape, types)
                .expect("static shape")
                .into_iter()
                .map(|d| usize::try_from(d).expect("non-negative dim"))
                .collect(),
            _ => Vec::new(),
        }
    }

    fn eval_fn(
        func: &AirFunction,
        types: &TypeTable,
        params: Vec<Val>,
    ) -> HashMap<AirValueId, Val> {
        assert_eq!(func.params.len(), params.len());
        let mut env: HashMap<AirValueId, Val> = func
            .params
            .iter()
            .zip(params)
            .map(|(p, v)| (p.value, v))
            .collect();
        for b in &func.body.bindings {
            let val = match &b.expr {
                AirExpr::Literal(AirLiteral::Float(v)) => Val::scalar(*v),
                AirExpr::Literal(AirLiteral::Int(v)) => Val::Int(vec![*v]),
                AirExpr::Copy(src) => env[src].clone(),
                AirExpr::Array(elems) => {
                    let ints: Vec<i64> = elems.iter().map(|id| env[id].as_ids()[0]).collect();
                    Val::ids(ints)
                }
                AirExpr::Tuple(elems) => {
                    Val::Tuple(elems.iter().map(|id| env[id].clone()).collect())
                }
                AirExpr::Binary { op, lhs, rhs } => {
                    let l = env[lhs].as_float().1[0];
                    let r = env[rhs].as_float().1[0];
                    let res = match op {
                        AirBinOp::Add => l + r,
                        AirBinOp::Sub => l - r,
                        AirBinOp::Mul => l * r,
                        AirBinOp::Div => l / r,
                        other => panic!("unexpected scalar binop {other:?}"),
                    };
                    Val::scalar(res)
                }
                AirExpr::TensorOp { op, args } => match op {
                    AirTensorOp::Max => {
                        let (_, data) = env[&args[0]].as_float();
                        let m = data.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        Val::tensor(&shape_of(b.ty, types), vec![m])
                    }
                    AirTensorOp::Min => {
                        let (_, data) = env[&args[0]].as_float();
                        let m = data.iter().copied().fold(f64::INFINITY, f64::min);
                        Val::tensor(&shape_of(b.ty, types), vec![m])
                    }
                    AirTensorOp::Sum => {
                        let (_, data) = env[&args[0]].as_float();
                        Val::scalar(data.iter().sum())
                    }
                    AirTensorOp::SumAxis { axis } => eval_sum_axis(&env[&args[0]], *axis),
                    AirTensorOp::Fill => {
                        let (like_dims, _) = env[&args[0]].as_float();
                        eval_fill(like_dims, &env[&args[1]])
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
                        Val::tensor(ld, data)
                    }
                    AirTensorOp::Neg => {
                        let (dims, data) = env[&args[0]].as_float();
                        Val::tensor(dims, data.iter().map(|&x| -x).collect())
                    }
                    AirTensorOp::Log => {
                        let (dims, data) = env[&args[0]].as_float();
                        Val::tensor(dims, data.iter().map(|&x| x.ln()).collect())
                    }
                    AirTensorOp::Exp => {
                        let (dims, data) = env[&args[0]].as_float();
                        Val::tensor(dims, data.iter().map(|&x| x.exp()).collect())
                    }
                    AirTensorOp::Eq | AirTensorOp::NotEq | AirTensorOp::Lt | AirTensorOp::Gt => {
                        let (ld, la) = env[&args[0]].as_float();
                        let (rd, ra) = env[&args[1]].as_float();
                        let data: Vec<bool> = la
                            .iter()
                            .enumerate()
                            .map(|(i, &a)| {
                                let b = if rd.is_empty() { ra[0] } else { ra[i] };
                                match op {
                                    AirTensorOp::Eq => a == b,
                                    AirTensorOp::NotEq => a != b,
                                    AirTensorOp::Lt => a < b,
                                    AirTensorOp::Gt => a > b,
                                    _ => unreachable!(),
                                }
                            })
                            .collect();
                        Val::Bool {
                            dims: ld.to_vec(),
                            data,
                        }
                    }
                    AirTensorOp::And | AirTensorOp::Or => {
                        let (ld, la) = env[&args[0]].as_bool();
                        let (_, ra) = env[&args[1]].as_bool();
                        let data: Vec<bool> = la
                            .iter()
                            .zip(ra)
                            .map(|(&a, &b)| match op {
                                AirTensorOp::And => a && b,
                                AirTensorOp::Or => a || b,
                                _ => unreachable!(),
                            })
                            .collect();
                        Val::Bool {
                            dims: ld.to_vec(),
                            data,
                        }
                    }
                    AirTensorOp::Not => {
                        let (dims, data) = env[&args[0]].as_bool();
                        Val::Bool {
                            dims: dims.to_vec(),
                            data: data.iter().map(|&b| !b).collect(),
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
                        Val::tensor(md, data)
                    }
                    AirTensorOp::IndexedGather { axis } => {
                        eval_indexed_gather(&env[&args[0]], &env[&args[1]], *axis)
                    }
                    AirTensorOp::IndexedScatter { axis, policy } => eval_indexed_scatter(
                        &env[&args[0]],
                        &env[&args[1]],
                        &env[&args[2]],
                        *axis,
                        *policy,
                    ),
                    other => panic!("unexpected op {other:?}"),
                },
                other => panic!("unexpected expr {other:?}"),
            };
            env.insert(b.value, val);
        }
        env
    }

    fn make_tensor_ty(types: &mut TypeTable, elem: TypeId, dims: &[u64]) -> TypeId {
        let shape = if dims.is_empty() {
            types.rank0_shape()
        } else {
            let dim_ids = dims
                .iter()
                .map(|&d| types.intern_index(IndexExpr::Literal(d)))
                .collect();
            types.intern_index(IndexExpr::Tuple(dim_ids))
        };
        types.tensor_with_shape(elem, shape)
    }

    fn make_param(id: u32, ty: TypeId) -> AirParam {
        AirParam {
            value: AirValueId(id),
            source: DefId(id + 1),
            name: Some(Symbol(id)),
            ty,
            mode: HirParamMode::Owned,
            span: span(),
        }
    }

    fn run_companion(
        primal: &AirFunction,
        types: &TypeTable,
        params: Vec<Val>,
    ) -> (AirFunction, HashMap<AirValueId, Val>, Vec<Val>) {
        let mut names = AirNameAllocator::new();
        let companion = transform_reverse_ad(
            primal,
            &mut names,
            types,
            &FxHashMap::default(),
            DefId(900),
            Symbol(900),
            &FxHashMap::default(),
        )
        .expect("transform must succeed");
        let env = eval_fn(&companion, types, params);
        let res_id = companion.body.result.expect("result");
        let Val::Tuple(grads) = env[&res_id].clone() else {
            panic!("expected gradient tuple");
        };
        (companion, env, grads)
    }

    #[test]
    fn max_and_min_vjp_match_finite_differences_with_nontrivial_cotangents() {
        for op in [AirTensorOp::Max, AirTensorOp::Min] {
            for (dims, x_data, dy) in [
                (vec![4usize], vec![1.2, -3.5, 4.7, 0.4], 2.5),
                (vec![2, 3], vec![-1.0, 2.3, -4.2, 5.1, 0.0, 3.8], -1.75),
            ] {
                let mut types = TypeTable::new();
                let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
                let dims_u64: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
                let x_ty = make_tensor_ty(&mut types, f64_ty, &dims_u64);
                types.unit();
                types.tuple(vec![x_ty]);

                let primal = AirFunction {
                    id: AirFunctionId(0),
                    source: DefId(10),
                    name: Symbol(10),
                    params: vec![make_param(0, x_ty)],
                    body: AirBlock::new(
                        vec![AirBinding {
                            value: AirValueId(1),
                            expr: AirExpr::TensorOp {
                                op,
                                args: vec![AirValueId(0)],
                            },
                            ty: f64_ty,
                            span: span(),
                            role: AirOriginRole::Primal,
                        }],
                        Some(AirValueId(1)),
                        span(),
                    ),
                    return_ty: f64_ty,
                    span: span(),
                    device: false,
                    role: AirOriginRole::Primal,
                };
                ensure_vjp_mask_types(&primal, &mut types);
                validate_primal(&primal, &types, None, true).expect("must validate");

                let (_, _, grads) = run_companion(
                    &primal,
                    &types,
                    vec![Val::tensor(&dims, x_data.clone()), Val::scalar(dy)],
                );
                let dx = grads[0].as_float().1;

                let eval_loss = |xs: &[f64]| -> f64 {
                    let ext = match op {
                        AirTensorOp::Max => xs.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                        AirTensorOp::Min => xs.iter().copied().fold(f64::INFINITY, f64::min),
                        _ => unreachable!(),
                    };
                    ext * dy
                };
                for i in 0..x_data.len() {
                    let mut xp = x_data.clone();
                    let mut xm = x_data.clone();
                    xp[i] += FD_STEP;
                    xm[i] -= FD_STEP;
                    let fd = (eval_loss(&xp) - eval_loss(&xm)) / (2.0 * FD_STEP);
                    assert!(
                        (dx[i] - fd).abs() <= FD_TOL,
                        "{op:?} dx[{i}]: analytic {} vs fd {fd}",
                        dx[i]
                    );
                }
            }
        }
    }

    #[test]
    fn max_and_min_vjp_split_ties_symmetrically_and_zero_non_extrema() {
        for (op, x_two_tie, expected_two, x_all_tie) in [
            (
                AirTensorOp::Max,
                vec![5.0, 2.0, 5.0, -1.0],
                vec![-1.5, 0.0, -1.5, 0.0],
                vec![3.0, 3.0, 3.0, 3.0],
            ),
            (
                AirTensorOp::Min,
                vec![-2.0, 4.0, -2.0, 1.0],
                vec![-1.5, 0.0, -1.5, 0.0],
                vec![-7.0, -7.0, -7.0, -7.0],
            ),
        ] {
            let mut types = TypeTable::new();
            let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
            let x_ty = make_tensor_ty(&mut types, f64_ty, &[4]);
            types.unit();
            types.tuple(vec![x_ty]);

            let primal = AirFunction {
                id: AirFunctionId(0),
                source: DefId(11),
                name: Symbol(11),
                params: vec![make_param(0, x_ty)],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(1),
                        expr: AirExpr::TensorOp {
                            op,
                            args: vec![AirValueId(0)],
                        },
                        ty: f64_ty,
                        span: span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(1)),
                    span(),
                ),
                return_ty: f64_ty,
                span: span(),
                device: false,
                role: AirOriginRole::Primal,
            };
            ensure_vjp_mask_types(&primal, &mut types);

            // 2-way tie with negative upstream dy = -3.0: tied winners get -1.5,
            // non-extrema get exact +0.0 (never -0.0).
            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![Val::tensor(&[4], x_two_tie.clone()), Val::scalar(-3.0)],
            );
            let dx = grads[0].as_float().1;
            assert_eq!(dx, expected_two.as_slice());
            assert!(dx[1] == 0.0 && dx[1].is_sign_positive());
            assert!(dx[3] == 0.0 && dx[3].is_sign_positive());

            // 4-way tie with dy = 6.0 -> every slot gets 1.5, sum == 6.0.
            let (_, _, grads_all) = run_companion(
                &primal,
                &types,
                vec![Val::tensor(&[4], x_all_tie), Val::scalar(6.0)],
            );
            assert_eq!(grads_all[0].as_float().1, &[1.5, 1.5, 1.5, 1.5]);

            // Non-finite upstream (+inf) must still emit exact +0.0 on non-extrema.
            let (_, _, grads_inf) = run_companion(
                &primal,
                &types,
                vec![Val::tensor(&[4], x_two_tie), Val::scalar(f64::INFINITY)],
            );
            let dx_inf = grads_inf[0].as_float().1;
            assert_eq!(dx_inf[1], 0.0);
            assert_eq!(dx_inf[3], 0.0);
        }
    }

    #[test]
    fn max_and_min_vjp_fail_closed_without_mask_type_and_on_bad_arity() {
        for op in [AirTensorOp::Max, AirTensorOp::Min] {
            let mut types = TypeTable::new();
            let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
            let x_ty = make_tensor_ty(&mut types, f64_ty, &[3]);
            types.unit();
            types.tuple(vec![x_ty]);

            let primal = AirFunction {
                id: AirFunctionId(0),
                source: DefId(12),
                name: Symbol(12),
                params: vec![make_param(0, x_ty)],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(1),
                        expr: AirExpr::TensorOp {
                            op,
                            args: vec![AirValueId(0)],
                        },
                        ty: f64_ty,
                        span: span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(1)),
                    span(),
                ),
                return_ty: f64_ty,
                span: span(),
                device: false,
                role: AirOriginRole::Primal,
            };
            let errs = transform_reverse_ad(
                &primal,
                &mut AirNameAllocator::new(),
                &types,
                &FxHashMap::default(),
                DefId(901),
                Symbol(901),
                &FxHashMap::default(),
            )
            .expect_err("missing bool mask must fail closed");
            assert_eq!(issues(&errs), ["reverse_ad_extremum_missing_mask_type"]);

            let mut bad_arity = primal.clone();
            bad_arity.body.bindings[0].expr = AirExpr::TensorOp {
                op,
                args: vec![AirValueId(0), AirValueId(0)],
            };
            let errs = validate_primal(&bad_arity, &types, None, true)
                .expect_err("bad arity must fail closed");
            assert_eq!(issues(&errs), ["reverse_ad_extremum_arity"]);
        }
    }

    #[test]
    fn fill_vjp_scalar_rank_zero_and_same_shape_match_finite_differences() {
        // 1. Scalar fill: Fill(shape_ref [2, 3], scalar s) -> shape_ref gets exact 0,
        //    scalar s gets sum(dy).
        {
            let mut types = TypeTable::new();
            let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
            let dst_ty = make_tensor_ty(&mut types, f64_ty, &[2, 3]);
            types.unit();
            types.tuple(vec![dst_ty]);

            let primal = AirFunction {
                id: AirFunctionId(0),
                source: DefId(20),
                name: Symbol(20),
                params: vec![make_param(0, dst_ty), make_param(1, f64_ty)],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(2),
                        expr: AirExpr::TensorOp {
                            op: AirTensorOp::Fill,
                            args: vec![AirValueId(0), AirValueId(1)],
                        },
                        ty: dst_ty,
                        span: span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(2)),
                    span(),
                ),
                return_ty: dst_ty,
                span: span(),
                device: false,
                role: AirOriginRole::Primal,
            };
            validate_primal(&primal, &types, None, true).expect("scalar fill validates");
            let dy = vec![1.0, -2.5, 3.0, 0.5, -1.0, 4.25];
            let (companion, env, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(&[2, 3], vec![9.0; 6]),
                    Val::scalar(2.5),
                    Val::tensor(&[2, 3], dy.clone()),
                ],
            );
            // shape_ref receives zero gradient.
            assert_eq!(grads[0].as_float().1, &[0.0; 6]);
            // Scalar sum binding carries sum(dy) = 5.25.
            let sum_b = companion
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
                .expect("scalar fill VJP must emit Sum");
            let expected_sum: f64 = dy.iter().sum();
            assert!((env[&sum_b.value].as_float().1[0] - expected_sum).abs() <= FD_TOL);
        }

        // 2. Rank-0 tensor fill and same-shape tensor fill.
        for (val_dims, val_data) in [
            (vec![], vec![3.25]),
            (vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ] {
            let mut types = TypeTable::new();
            let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
            let dst_ty = make_tensor_ty(&mut types, f64_ty, &[2, 3]);
            let val_dims_u64: Vec<u64> = val_dims.iter().map(|&d| d as u64).collect();
            let val_ty = make_tensor_ty(&mut types, f64_ty, &val_dims_u64);
            types.unit();
            types.tuple(vec![dst_ty, val_ty]);

            let primal = AirFunction {
                id: AirFunctionId(0),
                source: DefId(21),
                name: Symbol(21),
                params: vec![make_param(0, dst_ty), make_param(1, val_ty)],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(2),
                        expr: AirExpr::TensorOp {
                            op: AirTensorOp::Fill,
                            args: vec![AirValueId(0), AirValueId(1)],
                        },
                        ty: dst_ty,
                        span: span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(2)),
                    span(),
                ),
                return_ty: dst_ty,
                span: span(),
                device: false,
                role: AirOriginRole::Primal,
            };
            ensure_broadcast_reduction_types(&primal, &mut types);
            let dy = vec![1.5, -0.5, 2.0, -3.0, 0.25, 4.0];
            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(&[2, 3], vec![7.0; 6]),
                    Val::tensor(&val_dims, val_data.clone()),
                    Val::tensor(&[2, 3], dy.clone()),
                ],
            );
            assert_eq!(grads[0].as_float().1, &[0.0; 6]);
            let dval = grads[1].as_float().1;
            let loss = |v: &[f64]| -> f64 {
                let filled = eval_fill(&[2, 3], &Val::tensor(&val_dims, v.to_vec()));
                filled
                    .as_float()
                    .1
                    .iter()
                    .zip(&dy)
                    .map(|(a, b)| a * b)
                    .sum()
            };
            for i in 0..val_data.len() {
                let mut vp = val_data.clone();
                let mut vm = val_data.clone();
                vp[i] += FD_STEP;
                vm[i] -= FD_STEP;
                let fd = (loss(&vp) - loss(&vm)) / (2.0 * FD_STEP);
                assert!((dval[i] - fd).abs() <= FD_TOL);
            }
        }
    }

    #[test]
    fn fill_vjp_prefix_suffix_and_singleton_broadcasts_match_finite_differences() {
        let cases: &[(&str, &[usize], &[usize])] = &[
            ("prefix [3]->[3,4]", &[3], &[3, 4]),
            ("square prefix [3]->[3,3]", &[3], &[3, 3]),
            ("suffix [4]->[3,4]", &[4], &[3, 4]),
            ("3d prefix [2]->[2,3,4]", &[2], &[2, 3, 4]),
            ("3d prefix [2,3]->[2,3,4]", &[2, 3], &[2, 3, 4]),
            ("3d suffix [4]->[2,3,4]", &[4], &[2, 3, 4]),
            ("leading singleton [1,4]->[3,4]", &[1, 4], &[3, 4]),
            ("all singleton [1,1]->[3,4]", &[1, 1], &[3, 4]),
        ];
        for &(label, val_dims, dst_dims) in cases {
            let mut types = TypeTable::new();
            let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
            let val_u64: Vec<u64> = val_dims.iter().map(|&d| d as u64).collect();
            let dst_u64: Vec<u64> = dst_dims.iter().map(|&d| d as u64).collect();
            let dst_ty = make_tensor_ty(&mut types, f64_ty, &dst_u64);
            let val_ty = make_tensor_ty(&mut types, f64_ty, &val_u64);
            types.unit();
            types.tuple(vec![dst_ty, val_ty]);

            let primal = AirFunction {
                id: AirFunctionId(0),
                source: DefId(22),
                name: Symbol(22),
                params: vec![make_param(0, dst_ty), make_param(1, val_ty)],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(2),
                        expr: AirExpr::TensorOp {
                            op: AirTensorOp::Fill,
                            args: vec![AirValueId(0), AirValueId(1)],
                        },
                        ty: dst_ty,
                        span: span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(2)),
                    span(),
                ),
                return_ty: dst_ty,
                span: span(),
                device: false,
                role: AirOriginRole::Primal,
            };
            ensure_broadcast_reduction_types(&primal, &mut types);
            validate_primal(&primal, &types, None, true).expect("fill broadcast validates");

            let dst_len: usize = dst_dims.iter().product();
            let val_len: usize = val_dims.iter().product();
            let val_data: Vec<f64> = (0..val_len).map(|i| (i as f64) * 0.7 - 1.1).collect();
            let dy_data: Vec<f64> = (0..dst_len)
                .map(|i| (((i * 7 + 2) % 13) as f64 - 6.0) * 0.4)
                .collect();

            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(dst_dims, vec![1.0; dst_len]),
                    Val::tensor(val_dims, val_data.clone()),
                    Val::tensor(dst_dims, dy_data.clone()),
                ],
            );
            assert_eq!(grads[0].as_float().1, vec![0.0; dst_len].as_slice());
            let dval = grads[1].as_float().1;

            let loss = |v: &[f64]| -> f64 {
                let filled = eval_fill(dst_dims, &Val::tensor(val_dims, v.to_vec()));
                filled
                    .as_float()
                    .1
                    .iter()
                    .zip(&dy_data)
                    .map(|(a, b)| a * b)
                    .sum()
            };
            for i in 0..val_len {
                let mut vp = val_data.clone();
                let mut vm = val_data.clone();
                vp[i] += FD_STEP;
                vm[i] -= FD_STEP;
                let fd = (loss(&vp) - loss(&vm)) / (2.0 * FD_STEP);
                assert!(
                    (dval[i] - fd).abs() <= FD_TOL,
                    "{label}: dval[{i}] analytic {} vs fd {fd}",
                    dval[i]
                );
            }
        }
    }

    #[test]
    fn fill_vjp_fails_closed_on_flat_cycle_shape_and_bad_arity() {
        let mut types = TypeTable::new();
        let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let dst_ty = make_tensor_ty(&mut types, f64_ty, &[2, 3]);
        let val_ty = make_tensor_ty(&mut types, f64_ty, &[2, 1]);
        types.unit();
        types.tuple(vec![dst_ty, val_ty]);

        let primal = AirFunction {
            id: AirFunctionId(0),
            source: DefId(23),
            name: Symbol(23),
            params: vec![make_param(0, dst_ty), make_param(1, val_ty)],
            body: AirBlock::new(
                vec![AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Fill,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: dst_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                }],
                Some(AirValueId(2)),
                span(),
            ),
            return_ty: dst_ty,
            span: span(),
            device: false,
            role: AirOriginRole::Primal,
        };
        let errs = transform_reverse_ad(
            &primal,
            &mut AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            DefId(902),
            Symbol(902),
            &FxHashMap::default(),
        )
        .expect_err("[2,1]->[2,3] flat cycle must fail closed");
        assert_eq!(issues(&errs), ["reverse_ad_fill_broadcast_unsupported"]);

        let mut bad_arity = primal;
        bad_arity.body.bindings[0].expr = AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args: vec![AirValueId(0)],
        };
        let errs = validate_primal(&bad_arity, &types, None, true)
            .expect_err("1-arg Fill must fail closed");
        assert_eq!(issues(&errs), ["reverse_ad_fill_arity"]);
    }

    fn build_scatter_primal(
        axis: u32,
        policy: IndexedScatterPolicy,
        dst_dims: &[u64],
        upd_dims: &[u64],
        ids: &[i64],
    ) -> (TypeTable, AirFunction) {
        let mut types = TypeTable::new();
        let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
        let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
        let dst_ty = make_tensor_ty(&mut types, f64_ty, dst_dims);
        let upd_ty = make_tensor_ty(&mut types, f64_ty, upd_dims);
        let ids_ty = make_tensor_ty(&mut types, i32_ty, &[ids.len() as u64]);
        types.unit();
        types.tuple(vec![dst_ty, upd_ty]);

        let mut bindings = Vec::new();
        let mut id_elems = Vec::new();
        for (i, &id) in ids.iter().enumerate() {
            let vid = AirValueId(10 + i as u32);
            bindings.push(AirBinding {
                value: vid,
                expr: AirExpr::Literal(AirLiteral::Int(id)),
                ty: i32_ty,
                span: span(),
                role: AirOriginRole::Primal,
            });
            id_elems.push(vid);
        }
        bindings.push(AirBinding {
            value: AirValueId(30),
            expr: AirExpr::Array(id_elems),
            ty: ids_ty,
            span: span(),
            role: AirOriginRole::Primal,
        });
        bindings.push(AirBinding {
            value: AirValueId(31),
            expr: AirExpr::TensorOp {
                op: AirTensorOp::IndexedScatter { axis, policy },
                args: vec![AirValueId(0), AirValueId(30), AirValueId(1)],
            },
            ty: dst_ty,
            span: span(),
            role: AirOriginRole::Primal,
        });
        let primal = AirFunction {
            id: AirFunctionId(0),
            source: DefId(30),
            name: Symbol(30),
            params: vec![make_param(0, dst_ty), make_param(1, upd_ty)],
            body: AirBlock::new(bindings, Some(AirValueId(31)), span()),
            return_ty: dst_ty,
            span: span(),
            device: false,
            role: AirOriginRole::Primal,
        };
        (types, primal)
    }

    #[test]
    fn indexed_scatter_product_vjp_matches_finite_differences_including_duplicates_and_zeros() {
        // Test axis 0 and axis 1, duplicate IDs, zero dst, single zero update, double zero update.
        let cases: &[(
            &str,
            u32,
            &[usize],
            &[usize],
            &[i64],
            &[f64],
            &[f64],
            &[f64],
        )] = &[
            (
                "axis0 duplicates nonzero",
                0,
                &[3, 2],
                &[3, 2],
                &[1, 0, 1],
                &[2.0, -3.0, 1.5, 4.0, -2.5, 0.5],
                &[3.0, 2.0, -1.5, 0.5, 2.5, -4.0],
                &[1.2, -0.7, 2.3, 0.9, -1.5, 3.1],
            ),
            (
                "axis0 zero dst + single zero update + double zero update",
                0,
                &[3, 2],
                &[3, 2],
                &[0, 0, 2],
                &[5.0, 0.0, 3.0, 4.0, 2.0, -1.5],
                &[0.0, 2.0, 3.0, 0.0, 0.0, 0.0],
                &[7.0, -2.0, 1.5, 3.5, -4.0, 2.5],
            ),
            (
                "axis0 double zero updates on same cell",
                0,
                &[2, 1],
                &[2, 1],
                &[0, 0],
                &[5.0, 2.0],
                &[0.0, 0.0],
                &[7.0, -3.0],
            ),
            (
                "axis1 duplicates + untouched col",
                1,
                &[2, 3],
                &[2, 2],
                &[2, 2],
                &[1.5, -2.0, 3.0, 4.0, 0.5, -1.0],
                &[2.0, 0.0, -3.0, 5.0],
                &[0.8, -1.2, 2.5, -0.4, 3.3, 1.7],
            ),
        ];

        for &(label, axis, dst_dims, upd_dims, ids, dst_data, upd_data, dy_data) in cases {
            let dst_u64: Vec<u64> = dst_dims.iter().map(|&d| d as u64).collect();
            let upd_u64: Vec<u64> = upd_dims.iter().map(|&d| d as u64).collect();
            let (mut types, primal) =
                build_scatter_primal(axis, IndexedScatterPolicy::Product, &dst_u64, &upd_u64, ids);
            ensure_vjp_mask_types(&primal, &mut types);
            validate_primal(&primal, &types, None, true).expect("product scatter validates");

            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(dst_dims, dst_data.to_vec()),
                    Val::tensor(upd_dims, upd_data.to_vec()),
                    Val::tensor(dst_dims, dy_data.to_vec()),
                ],
            );
            let d_dst = grads[0].as_float().1;
            let d_upd = grads[1].as_float().1;

            let loss = |d: &[f64], u: &[f64]| -> f64 {
                let y = eval_indexed_scatter(
                    &Val::tensor(dst_dims, d.to_vec()),
                    &Val::ids(ids.to_vec()),
                    &Val::tensor(upd_dims, u.to_vec()),
                    axis,
                    IndexedScatterPolicy::Product,
                );
                y.as_float().1.iter().zip(dy_data).map(|(a, b)| a * b).sum()
            };
            for i in 0..dst_data.len() {
                let mut dp = dst_data.to_vec();
                let mut dm = dst_data.to_vec();
                dp[i] += FD_STEP;
                dm[i] -= FD_STEP;
                let fd = (loss(&dp, upd_data) - loss(&dm, upd_data)) / (2.0 * FD_STEP);
                assert!(
                    d_dst[i].is_finite() && (d_dst[i] - fd).abs() <= FD_TOL,
                    "{label}: d_dst[{i}] analytic {} vs fd {fd}",
                    d_dst[i]
                );
            }
            for i in 0..upd_data.len() {
                let mut up = upd_data.to_vec();
                let mut um = upd_data.to_vec();
                up[i] += FD_STEP;
                um[i] -= FD_STEP;
                let fd = (loss(dst_data, &up) - loss(dst_data, &um)) / (2.0 * FD_STEP);
                assert!(
                    d_upd[i].is_finite() && (d_upd[i] - fd).abs() <= FD_TOL,
                    "{label}: d_upd[{i}] analytic {} vs fd {fd}",
                    d_upd[i]
                );
            }
        }
    }

    fn round_f32_val(v: Val) -> Val {
        match v {
            Val::Float { dims, data } => Val::Float {
                dims,
                data: data.into_iter().map(|x| f64::from(x as f32)).collect(),
            },
            Val::Tuple(elems) => Val::Tuple(elems.into_iter().map(round_f32_val).collect()),
            other => other,
        }
    }

    /// Evaluate a companion rounding every tensor op result to `f32` precision,
    /// mirroring f32 kernel execution so overflow (`1e30 * 1e30 -> inf`) and
    /// underflow (`1e-30 * 1e-30 -> 0.0`) manifest identically to real f32 runs.
    fn eval_fn_f32(func: &AirFunction, params: Vec<Val>) -> HashMap<AirValueId, Val> {
        let mut env: HashMap<AirValueId, Val> = func
            .params
            .iter()
            .zip(params)
            .map(|(p, v)| (p.value, round_f32_val(v)))
            .collect();
        for b in &func.body.bindings {
            let val = match &b.expr {
                AirExpr::Literal(AirLiteral::Float(v)) => Val::scalar(f64::from(*v as f32)),
                AirExpr::Literal(AirLiteral::Int(v)) => Val::Int(vec![*v]),
                AirExpr::Copy(src) => env[src].clone(),
                AirExpr::Array(elems) => {
                    Val::ids(elems.iter().map(|id| env[id].as_ids()[0]).collect())
                }
                AirExpr::Tuple(elems) => {
                    Val::Tuple(elems.iter().map(|id| env[id].clone()).collect())
                }
                AirExpr::TensorOp { op, args } => {
                    let raw = match op {
                        AirTensorOp::Fill => {
                            let (like_dims, _) = env[&args[0]].as_float();
                            eval_fill(like_dims, &env[&args[1]])
                        }
                        AirTensorOp::Add
                        | AirTensorOp::Sub
                        | AirTensorOp::Mul
                        | AirTensorOp::Div => {
                            let (ld, la) = env[&args[0]].as_float();
                            let (_, ra) = env[&args[1]].as_float();
                            let data: Vec<f64> = la
                                .iter()
                                .zip(ra)
                                .map(|(&a, &b)| {
                                    let (a, b) = (a as f32, b as f32);
                                    f64::from(match op {
                                        AirTensorOp::Add => a + b,
                                        AirTensorOp::Sub => a - b,
                                        AirTensorOp::Mul => a * b,
                                        AirTensorOp::Div => a / b,
                                        _ => unreachable!(),
                                    })
                                })
                                .collect();
                            Val::tensor(ld, data)
                        }
                        AirTensorOp::Neg => {
                            let (dims, data) = env[&args[0]].as_float();
                            Val::tensor(
                                dims,
                                data.iter().map(|&x| f64::from(-(x as f32))).collect(),
                            )
                        }
                        AirTensorOp::Log => {
                            let (dims, data) = env[&args[0]].as_float();
                            Val::tensor(
                                dims,
                                data.iter().map(|&x| f64::from((x as f32).ln())).collect(),
                            )
                        }
                        AirTensorOp::Exp => {
                            let (dims, data) = env[&args[0]].as_float();
                            Val::tensor(
                                dims,
                                data.iter().map(|&x| f64::from((x as f32).exp())).collect(),
                            )
                        }
                        AirTensorOp::Eq
                        | AirTensorOp::NotEq
                        | AirTensorOp::Lt
                        | AirTensorOp::Gt => {
                            let (ld, la) = env[&args[0]].as_float();
                            let (rd, ra) = env[&args[1]].as_float();
                            let data: Vec<bool> = la
                                .iter()
                                .enumerate()
                                .map(|(i, &a)| {
                                    let b = if rd.is_empty() { ra[0] } else { ra[i] };
                                    match op {
                                        AirTensorOp::Eq => (a as f32) == (b as f32),
                                        AirTensorOp::NotEq => (a as f32) != (b as f32),
                                        AirTensorOp::Lt => (a as f32) < (b as f32),
                                        AirTensorOp::Gt => (a as f32) > (b as f32),
                                        _ => unreachable!(),
                                    }
                                })
                                .collect();
                            Val::Bool {
                                dims: ld.to_vec(),
                                data,
                            }
                        }
                        AirTensorOp::And | AirTensorOp::Or => {
                            let (ld, la) = env[&args[0]].as_bool();
                            let (_, ra) = env[&args[1]].as_bool();
                            let data: Vec<bool> = la
                                .iter()
                                .zip(ra)
                                .map(|(&a, &b)| match op {
                                    AirTensorOp::And => a && b,
                                    AirTensorOp::Or => a || b,
                                    _ => unreachable!(),
                                })
                                .collect();
                            Val::Bool {
                                dims: ld.to_vec(),
                                data,
                            }
                        }
                        AirTensorOp::Not => {
                            let (dims, data) = env[&args[0]].as_bool();
                            Val::Bool {
                                dims: dims.to_vec(),
                                data: data.iter().map(|&b| !b).collect(),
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
                            Val::tensor(md, data)
                        }
                        AirTensorOp::IndexedGather { axis } => {
                            eval_indexed_gather(&env[&args[0]], &env[&args[1]], *axis)
                        }
                        AirTensorOp::IndexedScatter { axis, policy } => {
                            let (dims, dst_data) = env[&args[0]].as_float();
                            let id_slice = env[&args[1]].as_ids();
                            let (_, upd_data) = env[&args[2]].as_float();
                            let axis = *axis as usize;
                            let outer: usize = dims[..axis].iter().product();
                            let extent = dims[axis];
                            let inner: usize = dims[axis + 1..].iter().product();
                            let mut out: Vec<f32> = dst_data.iter().map(|&x| x as f32).collect();
                            for o in 0..outer {
                                for (lane, &id) in id_slice.iter().enumerate() {
                                    let idx = usize::try_from(id).expect("non-negative id");
                                    let src_base = (o * id_slice.len() + lane) * inner;
                                    let dst_base = (o * extent + idx) * inner;
                                    for c in 0..inner {
                                        let cur = out[dst_base + c];
                                        let upd = upd_data[src_base + c] as f32;
                                        out[dst_base + c] = match policy {
                                            IndexedScatterPolicy::Overwrite => upd,
                                            IndexedScatterPolicy::Sum => cur + upd,
                                            IndexedScatterPolicy::Product => cur * upd,
                                            IndexedScatterPolicy::Max => cur.max(upd),
                                            IndexedScatterPolicy::Min => cur.min(upd),
                                        };
                                    }
                                }
                            }
                            Val::tensor(dims, out.into_iter().map(f64::from).collect())
                        }
                        other => panic!("unexpected op in f32 scatter eval: {other:?}"),
                    };
                    round_f32_val(raw)
                }
                other => panic!("unexpected expr in f32 scatter eval: {other:?}"),
            };
            env.insert(b.value, val);
        }
        env
    }

    #[test]
    fn indexed_scatter_product_vjp_handles_f32_overflow_and_underflow_with_duplicates() {
        let cases: &[(&str, f32, [f32; 2], f32, [f32; 2])] = &[
            // 1e30 * 1e30 overflows f32 to +inf, but each exclusive sibling product is 1e30.
            (
                "f32 overflow positive",
                1.0,
                [1e30, 1e30],
                1.0,
                [1e30, 1e30],
            ),
            // Signed overflow: (-1) * (-1e30) * (+1e30) with dy = 2.0.
            (
                "f32 overflow signed",
                -1.0,
                [-1e30, 1e30],
                2.0,
                [-2e30, 2e30],
            ),
            // 1e-30 * 1e-30 underflows f32 to 0.0, but each exclusive sibling product is 1e-30.
            (
                "f32 underflow positive",
                1.0,
                [1e-30, 1e-30],
                1.0,
                [1e-30, 1e-30],
            ),
            // Signed underflow with nontrivial dy.
            (
                "f32 underflow signed",
                -1.0,
                [1e-30, -1e-30],
                3.0,
                [3e-30, -3e-30],
            ),
            // Large sibling product paired with a single zero update.
            (
                "f32 large + single zero",
                1e20,
                [0.0, 1e10],
                1.0,
                [1e30, 0.0],
            ),
        ];

        for &(label, dst_v, upd_v, dy_v, expected_dupd) in cases {
            let (mut types, primal) =
                build_scatter_primal(0, IndexedScatterPolicy::Product, &[1], &[2], &[0, 0]);
            ensure_vjp_mask_types(&primal, &mut types);
            validate_primal(&primal, &types, None, true).expect("product scatter validates");

            let mut names = AirNameAllocator::new();
            let companion = transform_reverse_ad(
                &primal,
                &mut names,
                &types,
                &FxHashMap::default(),
                DefId(905),
                Symbol(905),
                &FxHashMap::default(),
            )
            .expect("product scatter transform");

            let env = eval_fn_f32(
                &companion,
                vec![
                    Val::tensor(&[1], vec![f64::from(dst_v)]),
                    Val::tensor(&[2], vec![f64::from(upd_v[0]), f64::from(upd_v[1])]),
                    Val::tensor(&[1], vec![f64::from(dy_v)]),
                ],
            );
            let res_id = companion.body.result.expect("result");
            let Val::Tuple(grads) = &env[&res_id] else {
                panic!("expected gradient tuple");
            };
            let d_upd = grads[1].as_float().1;
            for (i, &exp) in expected_dupd.iter().enumerate() {
                let got = d_upd[i] as f32;
                assert!(
                    got.is_finite(),
                    "{label}: d_upd[{i}] must stay finite, got {got}"
                );
                if exp == 0.0 {
                    assert_eq!(got, 0.0, "{label}: d_upd[{i}] expected exact 0.0");
                } else {
                    let rel_err = ((got - exp) / exp).abs();
                    assert!(
                        rel_err <= 1e-4,
                        "{label}: d_upd[{i}] got {got} vs expected {exp} (rel_err {rel_err})"
                    );
                }
            }
        }
    }

    #[test]
    fn indexed_scatter_product_vjp_handles_single_and_duplicate_infinities() {
        // 1. Single +inf update with dst = 1.0:
        //    d_upd = [1.0] (never inf - inf = NaN), d_dst = [+inf].
        {
            let (mut types, primal) =
                build_scatter_primal(0, IndexedScatterPolicy::Product, &[1], &[1], &[0]);
            ensure_vjp_mask_types(&primal, &mut types);
            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(&[1], vec![1.0]),
                    Val::tensor(&[1], vec![f64::INFINITY]),
                    Val::tensor(&[1], vec![1.0]),
                ],
            );
            assert_eq!(grads[0].as_float().1, &[f64::INFINITY]);
            assert_eq!(grads[1].as_float().1, &[1.0]);
        }

        // 2. Duplicate +inf and -inf updates with dst = 1.0:
        //    d_upd = [-inf, +inf], d_dst = [-inf].
        {
            let (mut types, primal) =
                build_scatter_primal(0, IndexedScatterPolicy::Product, &[1], &[2], &[0, 0]);
            ensure_vjp_mask_types(&primal, &mut types);
            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(&[1], vec![1.0]),
                    Val::tensor(&[2], vec![f64::INFINITY, f64::NEG_INFINITY]),
                    Val::tensor(&[1], vec![1.0]),
                ],
            );
            assert_eq!(grads[0].as_float().1, &[f64::NEG_INFINITY]);
            assert_eq!(grads[1].as_float().1, &[f64::NEG_INFINITY, f64::INFINITY]);
        }

        // 3. Duplicate 0.0 and +inf updates with dst = 2.0:
        //    d_upd[0] (for 0.0) = 2 * (+inf) = +inf,
        //    d_upd[1] (for +inf) = 2 * 0.0 = 0.0,
        //    d_dst = 0.0 * (+inf) = NaN.
        {
            let (mut types, primal) =
                build_scatter_primal(0, IndexedScatterPolicy::Product, &[1], &[2], &[0, 0]);
            ensure_vjp_mask_types(&primal, &mut types);
            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(&[1], vec![2.0]),
                    Val::tensor(&[2], vec![0.0, f64::INFINITY]),
                    Val::tensor(&[1], vec![1.0]),
                ],
            );
            assert!(grads[0].as_float().1[0].is_nan());
            assert_eq!(grads[1].as_float().1, &[f64::INFINITY, 0.0]);
        }

        // 4. Signed -inf paired with finite negative destination and finite update:
        //    dst = -2.0, updates = [-inf, 3.0], dy = 1.0:
        //    d_upd[0] (for -inf) = (-2.0) * 3.0 = -6.0,
        //    d_upd[1] (for 3.0) = (-2.0) * (-inf) = +inf,
        //    d_dst = (-inf) * 3.0 = -inf.
        {
            let (mut types, primal) =
                build_scatter_primal(0, IndexedScatterPolicy::Product, &[1], &[2], &[0, 0]);
            ensure_vjp_mask_types(&primal, &mut types);
            let (_, _, grads) = run_companion(
                &primal,
                &types,
                vec![
                    Val::tensor(&[1], vec![-2.0]),
                    Val::tensor(&[2], vec![f64::NEG_INFINITY, 3.0]),
                    Val::tensor(&[1], vec![1.0]),
                ],
            );
            assert_eq!(grads[0].as_float().1, &[f64::NEG_INFINITY]);
            let d_upd = grads[1].as_float().1;
            assert!((d_upd[0] - (-6.0)).abs() <= FD_TOL, "got {}", d_upd[0]);
            assert_eq!(d_upd[1], f64::INFINITY);
        }
    }

    #[test]
    fn indexed_scatter_max_and_min_vjp_match_finite_differences_and_split_ties() {
        // 1. Strict (no ties) finite-difference check on axis 0 and axis 1 for both Max and Min.
        for policy in [IndexedScatterPolicy::Max, IndexedScatterPolicy::Min] {
            for (axis, dst_dims, upd_dims, ids) in [
                (0u32, vec![3usize, 2], vec![3usize, 2], vec![1i64, 0, 1]),
                (1u32, vec![2, 3], vec![2, 2], vec![2, 0]),
            ] {
                let dst_u64: Vec<u64> = dst_dims.iter().map(|&d| d as u64).collect();
                let upd_u64: Vec<u64> = upd_dims.iter().map(|&d| d as u64).collect();
                let (mut types, primal) =
                    build_scatter_primal(axis, policy, &dst_u64, &upd_u64, &ids);
                ensure_vjp_mask_types(&primal, &mut types);
                validate_primal(&primal, &types, None, true).expect("extremum scatter validates");

                let dst_data = vec![1.0, -2.5, 4.0, 0.5, -3.0, 2.2];
                let upd_len: usize = upd_dims.iter().product();
                let upd_data: Vec<f64> = (0..upd_len).map(|i| -1.2 + (i as f64) * 1.15).collect();
                let dy_data = vec![2.0, -1.5, 3.0, -0.5, 1.25, -2.75];

                let (_, _, grads) = run_companion(
                    &primal,
                    &types,
                    vec![
                        Val::tensor(&dst_dims, dst_data.clone()),
                        Val::tensor(&upd_dims, upd_data.clone()),
                        Val::tensor(&dst_dims, dy_data.clone()),
                    ],
                );
                let d_dst = grads[0].as_float().1;
                let d_upd = grads[1].as_float().1;

                let loss = |d: &[f64], u: &[f64]| -> f64 {
                    let y = eval_indexed_scatter(
                        &Val::tensor(&dst_dims, d.to_vec()),
                        &Val::ids(ids.clone()),
                        &Val::tensor(&upd_dims, u.to_vec()),
                        axis,
                        policy,
                    );
                    y.as_float()
                        .1
                        .iter()
                        .zip(&dy_data)
                        .map(|(a, b)| a * b)
                        .sum()
                };
                for i in 0..dst_data.len() {
                    let mut dp = dst_data.clone();
                    let mut dm = dst_data.clone();
                    dp[i] += FD_STEP;
                    dm[i] -= FD_STEP;
                    let fd = (loss(&dp, &upd_data) - loss(&dm, &upd_data)) / (2.0 * FD_STEP);
                    assert!((d_dst[i] - fd).abs() <= FD_TOL);
                }
                for i in 0..upd_data.len() {
                    let mut up = upd_data.clone();
                    let mut um = upd_data.clone();
                    up[i] += FD_STEP;
                    um[i] -= FD_STEP;
                    let fd = (loss(&dst_data, &up) - loss(&dst_data, &um)) / (2.0 * FD_STEP);
                    assert!((d_upd[i] - fd).abs() <= FD_TOL);
                }
            }
        }

        // 2. Explicit tie-splitting check for Max scatter:
        //    dst = [5.0, 2.0, 9.0] (shape [3])
        //    ids = [0, 0, 1, 1]
        //    updates = [5.0, 5.0, 4.0, 4.0]
        //    - cell 0: dst (5.0) ties with upd[0] (5.0) and upd[1] (5.0) -> 3-way split!
        //    - cell 1: upd[2] (4.0) and upd[3] (4.0) beat dst (2.0) -> 2-way split, dst[1] gets +0.0!
        //    - cell 2: untouched -> dst[2] gets full dy[2]!
        let (mut types, primal) =
            build_scatter_primal(0, IndexedScatterPolicy::Max, &[3], &[4], &[0, 0, 1, 1]);
        ensure_vjp_mask_types(&primal, &mut types);
        let (_, _, grads) = run_companion(
            &primal,
            &types,
            vec![
                Val::tensor(&[3], vec![5.0, 2.0, 9.0]),
                Val::tensor(&[4], vec![5.0, 5.0, 4.0, 4.0]),
                Val::tensor(&[3], vec![-6.0, -4.0, 2.5]),
            ],
        );
        let d_dst = grads[0].as_float().1;
        let d_upd = grads[1].as_float().1;
        assert_eq!(d_dst, &[-2.0, 0.0, 2.5]);
        assert!(d_dst[1].is_sign_positive());
        assert_eq!(d_upd, &[-2.0, -2.0, -2.0, -2.0]);
    }

    #[test]
    fn indexed_scatter_overwrite_fails_closed_explicitly() {
        assert!(!reverse_ad_op_supported(AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Overwrite,
        }));
        let (mut types, primal) = build_scatter_primal(
            0,
            IndexedScatterPolicy::Overwrite,
            &[3, 2],
            &[2, 2],
            &[0, 2],
        );
        ensure_vjp_mask_types(&primal, &mut types);

        let val_errs = validate_primal(&primal, &types, None, true)
            .expect_err("Overwrite scatter must fail closed in validate_primal");
        assert!(
            val_errs
                .iter()
                .any(|e| e.issue() == "reverse_ad_scatter_add_contract"),
            "expected reverse_ad_scatter_add_contract, got {val_errs:?}"
        );

        let tr_errs = transform_reverse_ad(
            &primal,
            &mut AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            DefId(903),
            Symbol(903),
            &FxHashMap::default(),
        )
        .expect_err("Overwrite scatter must fail closed in transform_reverse_ad");
        assert!(
            tr_errs
                .iter()
                .any(|e| e.issue() == "reverse_ad_scatter_add_contract"),
            "expected reverse_ad_scatter_add_contract, got {tr_errs:?}"
        );
    }

    #[test]
    fn indexed_scatter_non_sum_fails_closed_without_mask_types() {
        for policy in [
            IndexedScatterPolicy::Product,
            IndexedScatterPolicy::Max,
            IndexedScatterPolicy::Min,
        ] {
            let (types, primal) = build_scatter_primal(0, policy, &[3, 2], &[2, 2], &[0, 2]);
            let errs = transform_reverse_ad(
                &primal,
                &mut AirNameAllocator::new(),
                &types,
                &FxHashMap::default(),
                DefId(904),
                Symbol(904),
                &FxHashMap::default(),
            )
            .expect_err("non-sum scatter without pre-interned mask must fail closed");
            assert_eq!(
                issues(&errs),
                ["reverse_ad_indexed_scatter_missing_mask_type"]
            );
        }
    }
}
