//! Shared test helpers for radix-air tests.

// All numeric casts in this module are semantic f64 conversions: the fixture
// element count and the analytic gradient formulas are fixed constants.
#![expect(clippy::cast_precision_loss)]

use handroll::FxHashMap;
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirOriginRole, AirParam,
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
    let (mut types, tensor_ty) = setup_tensor_inner();
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    (types, tensor_ty)
}

#[must_use]
pub fn setup_tensor_inner() -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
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

/// Build a `TypeTable` with two rank-2 tensor types for `MatMul`:
/// `tensor<f32, [m,k]>`, `tensor<f32, [k,n]>`, result `tensor<f32, [m,n]>`.
/// Pre-interns unit, gradient tuples, and scalar type.
#[must_use]
pub fn setup_matmul_types(m: u64, k: u64, n: u64) -> (TypeTable, TypeId, TypeId, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);

    let dim_m = types.intern_index(IndexExpr::Literal(m));
    let dim_k = types.intern_index(IndexExpr::Literal(k));
    let dim_n = types.intern_index(IndexExpr::Literal(n));

    let mk_shape = types.intern_index(IndexExpr::Tuple(vec![dim_m, dim_k]));
    let lhs_ty = types.tensor_with_shape(f32_id, mk_shape);

    let kn_shape = types.intern_index(IndexExpr::Tuple(vec![dim_k, dim_n]));
    let rhs_ty = types.tensor_with_shape(f32_id, kn_shape);

    let mn_shape = types.intern_index(IndexExpr::Tuple(vec![dim_m, dim_n]));
    let result_ty = types.tensor_with_shape(f32_id, mn_shape);

    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);

    types.unit();
    types.tuple(vec![lhs_ty, rhs_ty]);

    (types, lhs_ty, rhs_ty, result_ty, scalar_ty)
}

/// Build a `MatMul` primal: `media(x.matmul(y))`
///   v0 = param x  (`lhs_ty`)
///   v1 = param y  (`rhs_ty`)
///   v2 = MatMul(v0, v1) → `result_ty`
///   v3 = Mean(v2) → `scalar_ty`
///   result = v3
#[must_use]
pub fn make_matmul_primal(
    lhs_ty: TypeId,
    rhs_ty: TypeId,
    result_ty: TypeId,
    scalar_ty: TypeId,
) -> AirFunction {
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: lhs_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: rhs_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::MatMul,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: result_ty,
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

// ── ARC-7 masked reduce/scan driver fixtures ───────────────────────────

/// Lifted-combine `DefId` for the ARC-7 masked-driver fixtures (kept off
/// the ARC-5 `0x4000_0000` shape so the two fixture families stay
/// independent).
pub const MASKED_LIFTED_COMBINE: DefId = DefId(0x4000_0002);

/// Build the masked-driver type table at `dim` elements: `tensor<f32,[dim]>`
/// for the x/target/mask operands, the primitive `f32` scalar (the scan's
/// init/combine element type — a tensor-typed init fails closed to the
/// reduce companion), the integer type for scan index literals, plus the
/// 1/2/3-element gradient-tuple types the companion result contract needs.
/// Returns `(types, tensor_ty, scalar_ty, int_ty)`.
#[must_use]
pub fn setup_masked_driver_types(dim: u64) -> (TypeTable, TypeId, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(dim));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    let int_ty = types.primitive(Primitive::Int);
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);
    (types, tensor_ty, f32_id, int_ty)
}

/// Combine primal `f(a, b) = a + b` (scalar params) for the masked-driver
/// scan/reduce fixtures.
#[must_use]
pub fn masked_scan_combine(scalar_ty: TypeId) -> AirFunction {
    AirFunction {
        id: AirFunctionId(MASKED_LIFTED_COMBINE.0),
        source: MASKED_LIFTED_COMBINE,
        name: Symbol(19),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: MASKED_LIFTED_COMBINE,
                name: Some(Symbol(1)),
                ty: scalar_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: MASKED_LIFTED_COMBINE,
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
                    op: AirTensorOp::Add,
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

/// Callee-companion info for the masked-driver scan combine (mirrors the
/// ARC-5 `arc5_callee_info` shape with a distinct companion `DefId`).
#[must_use]
pub fn masked_callee_info() -> FxHashMap<DefId, radix_air::reverse_ad::CalleeCompanionInfo> {
    FxHashMap::from_iter([(
        MASKED_LIFTED_COMBINE,
        radix_air::reverse_ad::CalleeCompanionInfo {
            companion_def_id: DefId(0x8000_0002),
            func_sig_ret: TypeId(0),
            param_count: 0,
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    )])
}

/// Masked softmax-shaped MSE driver (ARC-7):
/// `loss(x, target, mask) = reducta(mask ⊙ (softmax(x) − target)², add, 0) / N`
/// — the mean is a sum reduction divided by N, and the mask is a
/// caller-built third operand consumed at the region boundary (standing 3F
/// rule); no mask is ever constructed inside the region.
#[must_use]
pub fn masked_softmax_driver_primal(
    tensor_ty: TypeId,
    scalar_ty: TypeId,
    int_ty: TypeId,
    n: u64,
) -> AirFunction {
    let driver = DefId(8);
    AirFunction {
        id: AirFunctionId(driver.0),
        source: driver,
        name: Symbol(8),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: driver,
                name: Some(Symbol(3)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: driver,
                name: Some(Symbol(4)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: driver,
                name: Some(Symbol(5)),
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
                        op: AirTensorOp::Softmax,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sub,
                        args: vec![AirValueId(3), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(4), AirValueId(4)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // 3F: the caller-built 0/1 mask is consumed at this single
                // boundary point — the only masking site in the region.
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(5), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(7),
                    expr: AirExpr::Literal(AirLiteral::Float(0.0)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(8),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Scan {
                            combine: MASKED_LIFTED_COMBINE,
                        },
                        args: vec![AirValueId(6), AirValueId(7)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(9),
                    // The scan extent is test-sized; N−1 stays far below
                    // i64::MAX.
                    #[expect(clippy::cast_possible_wrap)]
                    expr: AirExpr::Literal(AirLiteral::Int(n as i64 - 1)),
                    ty: int_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(10),
                    expr: AirExpr::Index {
                        object: AirValueId(8),
                        index: AirValueId(9),
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(11),
                    expr: AirExpr::Literal(AirLiteral::Float(n as f64)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(12),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Div,
                        args: vec![AirValueId(10), AirValueId(11)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(12)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Masked attention-shaped scan driver (ARC-7):
/// `loss(x, mask) = summa(mask ⊙ cumulata(x, add, 0))` — a masked cumulative
/// aggregation over the sequence (the attention aggregation shape), with the
/// caller-built 0/1 mask zeroing padded lanes at the region boundary.
#[must_use]
pub fn masked_attention_scan_driver_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    let driver = DefId(9);
    AirFunction {
        id: AirFunctionId(driver.0),
        source: driver,
        name: Symbol(9),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: driver,
                name: Some(Symbol(3)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: driver,
                name: Some(Symbol(5)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Literal(AirLiteral::Float(0.0)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Scan {
                            combine: MASKED_LIFTED_COMBINE,
                        },
                        args: vec![AirValueId(0), AirValueId(2)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // 3F: the caller-built 0/1 mask is consumed at this single
                // boundary point — the only masking site in the region.
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(3), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(5)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}
