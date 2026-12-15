//! Unit tests for normalization and positional-encoding VJP helpers in
//! `vjp_norm.rs`.

use super::*;
use crate::{AirFunctionId, AirNameAllocator};
use radix_types::{IndexExpr, IndexId, Primitive};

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
fn layer_norm_vjp_fails_closed_when_declared_affine_args_are_missing() {
    let mut types = TypeTable::new();
    let x_ty = tensor_ty(&mut types, &[2, 4]);
    let target = OperandVjp {
        arg: AirValueId(1),
        grad_ty: x_ty,
        result_ty: x_ty,
        upstream: AirValueId(2),
        span: span(),
    };
    let replay_types = FxHashMap::default();

    let missing_gamma = LayerNormSpec {
        axis: 1,
        epsilon_bits: 1e-5_f64.to_bits(),
        has_gamma: true,
        has_beta: false,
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
    let err = emit_layer_norm_vjp(
        &mut emitter,
        &missing_gamma,
        &[AirValueId(1)],
        target,
        &replay_types,
    )
    .expect_err("missing gamma must fail closed");
    assert_eq!(
        issues(&err),
        ["reverse_ad_layernorm_contract_missing_affine"]
    );

    let missing_beta = LayerNormSpec {
        axis: 1,
        epsilon_bits: 1e-5_f64.to_bits(),
        has_gamma: true,
        has_beta: true,
    };
    let err = emit_layer_norm_vjp(
        &mut emitter,
        &missing_beta,
        &[AirValueId(1), AirValueId(3)],
        target,
        &replay_types,
    )
    .expect_err("missing beta must fail closed");
    assert_eq!(
        issues(&err),
        ["reverse_ad_layernorm_contract_missing_affine"]
    );
}

#[test]
fn layer_norm_vjp_accumulates_dx_dgamma_and_dbeta_for_rank2() {
    let mut types = TypeTable::new();
    let x_ty = tensor_ty(&mut types, &[2, 4]);
    let affine_ty = tensor_ty(&mut types, &[4]);
    let x = AirValueId(1);
    let gamma = AirValueId(2);
    let beta = AirValueId(3);
    let dy = AirValueId(4);
    let mut replay_types = FxHashMap::default();
    replay_types.insert(gamma, affine_ty);
    replay_types.insert(beta, affine_ty);

    let spec = LayerNormSpec {
        axis: 1,
        epsilon_bits: 1e-5_f64.to_bits(),
        has_gamma: true,
        has_beta: true,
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
    emit_layer_norm_vjp(
        &mut emitter,
        &spec,
        &[x, gamma, beta],
        OperandVjp {
            arg: x,
            grad_ty: x_ty,
            result_ty: x_ty,
            upstream: dy,
            span: span(),
        },
        &replay_types,
    )
    .expect("rank-2 affine LayerNorm VJP");

    assert!(cotangents.contains_key(&x), "dx must be accumulated");
    assert!(
        cotangents.contains_key(&gamma),
        "dgamma must be accumulated"
    );
    assert!(cotangents.contains_key(&beta), "dbeta must be accumulated");
}
