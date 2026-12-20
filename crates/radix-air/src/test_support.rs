//! Shared test helpers for radix-air tests.

// All numeric casts in this module are semantic f64 conversions: the fixture
// element count and the analytic gradient formulas are fixed constants.
#![expect(clippy::cast_precision_loss)]

use crate::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirOriginRole, AirParam,
    AirTensorOp, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, Primitive, TypeId, TypeTable};

#[must_use]
pub fn test_span() -> Span {
    Span::default()
}

/// Non-default span for reverse-ad/fusion fixture AIR.
///
/// Distinct from [`test_span`] (`Span::default()`): `test_span_propagation`
/// in `reverse_ad_core_test` asserts VJP bindings carry the primal fixture's
/// non-default span (`b.span != Span::default()`), so reverse-ad fixture
/// builders must use a span that is *not* `Span::default()`. Fixtures that
/// never assert on span content use [`test_span`].
#[must_use]
pub fn make_span() -> Span {
    Span::new(0, 10)
}

/// Dummy `DefId` for fixture AIR functions.
#[must_use]
pub fn dummy_def_id() -> DefId {
    DefId(42)
}

#[must_use]
pub fn dummy_symbol() -> Symbol {
    Symbol(0)
}

/// Build the type table for the S3-B1 Mul+Mean fixture at a given element
/// count: `tensor<f32, [N]>` for the two inputs, the rank-0 `tensor<f32, []>`
/// scalar for the loss, plus the 1- and 2-element tuple types the companion
/// result contract needs. Returns `(types, tensor_ty, scalar_ty)`.
#[must_use]
pub fn setup_mul_mean_types(element_count: u64) -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(element_count));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    (types, tensor_ty, scalar_ty)
}

/// Build the S3-B1 Mul+Mean primal:
/// `simple_loss(x, w) = media(x.multiplica(w))` (the shape admitted to the
/// AIR lane by the SEM059 relaxation; see
/// `examples/training/mul-mean/src/mul_mean.fab`).
///
/// Primal AIR:
///   v0 = param x
///   v1 = param w
///   v2 = Mul(v0, v1)
///   v3 = Mean(v2)
///   result = v3
#[must_use]
pub fn make_simple_loss_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    let primal_def = dummy_def_id();
    AirFunction {
        id: AirFunctionId(0),
        source: primal_def,
        name: Symbol(1),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: primal_def,
                name: Some(Symbol(0)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: test_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: primal_def,
                name: Some(Symbol(1)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: test_span(),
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
                    span: test_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: scalar_ty,
                    span: test_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            test_span(),
        ),
        return_ty: scalar_ty,
        span: test_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// The S3-B1 Mul+Mean fixture inputs at `n` elements (non-half-integer,
/// non-structurally-exact by construction):
/// `x[i] = (10·(i+1)+3)/100`, `w[i] = (10·(i+1)+7)/100`.
///
/// Returns `(x, w)` as `Vec<f64>` (the exact-rational f64 form the
/// analytic gradients use).
#[must_use]
pub fn mul_mean_inputs(n: usize) -> (Vec<f64>, Vec<f64>) {
    let x: Vec<f64> = (0..n)
        .map(|i| (10.0 * (i as f64 + 1.0) + 3.0) / 100.0)
        .collect();
    let w: Vec<f64> = (0..n)
        .map(|i| (10.0 * (i as f64 + 1.0) + 7.0) / 100.0)
        .collect();
    (x, w)
}

/// The S3-B1 analytic companion gradients (exact rationals):
/// `grad_w[i] = x[i]/N`, `grad_x[i] = w[i]/N`.
///
/// The arithmetic mirrors the companion's own op sequence (scalar `1/N`
/// division, then broadcast-multiply per element), so the values are
/// bit-for-bit reproducible from this formula.
#[must_use]
pub fn mul_mean_analytic_gradients(n: usize) -> (Vec<f64>, Vec<f64>) {
    let (x, w) = mul_mean_inputs(n);
    let inv_n = 1.0 / n as f64;
    let grad_w: Vec<f64> = x.iter().map(|&xi| xi * inv_n).collect();
    let grad_x: Vec<f64> = w.iter().map(|&wi| wi * inv_n).collect();
    (grad_x, grad_w)
}

// ── Reverse-ad / fusion fixture helpers ────────────────────────────────

/// Build a `TypeTable` with a tensor<f32, [5]> and return its `TypeId`.
#[must_use]
pub fn setup_tensor() -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    (types, tensor_ty)
}

/// Build a `TypeTable` with a scalar tensor<f32, []> and return its `TypeId`.
#[must_use]
pub fn setup_scalar() -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    (types, scalar_ty)
}

/// Build the canonical MVP primal for:
///   media((x.addita(b)).multiplica(x))
///
/// Primal AIR:
///   v0 = param x
///   v1 = param b
///   v2 = Add(v0, v1)
///   v3 = Mul(v2, v0)
///   v4 = Mean(v3)
///   result = v4
#[must_use]
pub fn make_mvp_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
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
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(2), AirValueId(0)],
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
    }
}
