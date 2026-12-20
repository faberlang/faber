//! Shape diversity tests for `reverse_ad` transform.
//! Verifies N derivation, rank-2 tensors, N=1 edge case, and dynamic shape rejection.

// All numeric casts in this module are semantic f64 conversions: element
// counts, epsilon literals, and FD divisors for the broadcast cotangent
// gradient checks.
#![expect(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use crate::test_support::{dummy_def_id, dummy_symbol, make_span};
use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::{
    ReverseAdError, shape_size_expr, tensor_element_count, transform_reverse_ad,
};
use radix_air::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral,
    AirNameAllocator, AirOriginRole, AirParam, AirTensorOp, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_types::{
    IndexExpr, IndexId, IndexVar, Primitive, RuntimeExtentId, Type, TypeId, TypeTable,
};

// ── Helpers ────────────────────────────────────────────────────────────

/// Build a `TypeTable` with `tensor<f32, [N]>` and pre-intern the companion
/// tuple types (unit + single-element gradient tuple).
fn setup_tensor_of_n(n: u64) -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(n));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty)
}

/// Build a `TypeTable` with `tensor<f32, [d1, d2]>` (rank-2) and pre-intern
/// companion tuple types.
fn setup_tensor_rank2(d1: u64, d2: u64) -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim1 = types.intern_index(IndexExpr::Literal(d1));
    let dim2 = types.intern_index(IndexExpr::Literal(d2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim1, dim2]));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty)
}

/// Build a `TypeTable` with `tensor<f32, Infer(IndexVar(0))>` (dynamic shape)
/// and pre-intern companion tuple types.
fn setup_dynamic_tensor() -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dyn_shape = types.intern_index(IndexExpr::Infer(IndexVar(0)));
    let tensor_ty = types.tensor_with_shape(f32_id, dyn_shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty)
}

/// Build scalar type `tensor<f32, []>` in the given `TypeTable`.
fn setup_scalar(types: &mut TypeTable) -> TypeId {
    let f32_id = types.primitive(Primitive::Float);
    let scalar_shape = types.rank0_shape();
    types.tensor_with_shape(f32_id, scalar_shape)
}

/// Primal: `media(x)` — single Mean binding on param x.
///   v0 = param x  (`tensor_ty`)
///   v1 = Mean(v0) → `scalar_ty`
///   result = v1
fn make_mean_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                    op: AirTensorOp::Mean,
                    args: vec![AirValueId(0)],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

// ── N derivation from type table ───────────────────────────────────────

/// Mean VJP N must come from the type-table shape, not a hardcoded constant.
///
/// The MVP tests all use N=5. If someone hardcodes 5.0 the N-derivation code
/// path is untested. This test uses `tensor<f32, [3]>` (N=3) and asserts the
/// Float literal in the companion's Mean VJP is 3.0, not 5.0.
#[test]
fn test_mean_n_derived_from_type_table_shape_not_hardcoded() {
    let (mut types, tensor_ty) = setup_tensor_of_n(3);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_mean_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed for Mean on tensor<f32, [3]>");

    // Find the Float literal in the companion body that represents N.
    let n_literal = companion
        .body
        .bindings
        .iter()
        .find_map(|b| {
            if let AirExpr::Literal(AirLiteral::Float(n)) = &b.expr {
                Some(*n)
            } else {
                None
            }
        })
        .expect("companion should have a Float literal for N");

    assert!(
        (n_literal - 3.0).abs() < 1e-9,
        "N should be 3.0 (from tensor<f32, [3]>), got {n_literal}"
    );
}

// ── Rank-2 tensor ──────────────────────────────────────────────────────

/// Mean VJP N must multiply all dimensions of a rank-2 tensor.
///
/// `tensor<f32, [2,3]>` has N=6. The companion must produce 6.0, not 2.0 or
/// 3.0 or 5.0.
#[test]
fn test_mean_n_for_rank2_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank2(2, 3);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_mean_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed for Mean on tensor<f32, [2,3]>");

    // Find the Float literal in the companion body that represents N.
    let n_literal = companion
        .body
        .bindings
        .iter()
        .find_map(|b| {
            if let AirExpr::Literal(AirLiteral::Float(n)) = &b.expr {
                Some(*n)
            } else {
                None
            }
        })
        .expect("companion should have a Float literal for N");

    assert!(
        (n_literal - 6.0).abs() < 1e-9,
        "N should be 6.0 (2*3 from tensor<f32, [2,3]>), got {n_literal}"
    );
}

// ── Single-element tensor ──────────────────────────────────────────────

/// Mean on a single-element tensor (`tensor<f32, [1]>`, N=1).
///
/// Verifies N=1.0 is derived correctly and the companion is valid (no
/// division-by-zero issues, no special-casing).
#[test]
fn test_n1_single_element_tensor() {
    let (mut types, tensor_ty) = setup_tensor_of_n(1);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_mean_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed for Mean on tensor<f32, [1]>");

    // Find the Float literal in the companion body that represents N.
    let n_literal = companion
        .body
        .bindings
        .iter()
        .find_map(|b| {
            if let AirExpr::Literal(AirLiteral::Float(n)) = &b.expr {
                Some(*n)
            } else {
                None
            }
        })
        .expect("companion should have a Float literal for N");

    assert!(
        (n_literal - 1.0).abs() < 1e-9,
        "N should be 1.0 (from tensor<f32, [1]>), got {n_literal}"
    );

    // AIR validation ensures the Div(upstream, 1.0) and Fill are well-formed.
    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program)
        .expect("companion for N=1 should pass AIR validation (no division-by-zero issues)");
}

// ── Dynamic shape rejection ────────────────────────────────────────────

/// Mean on a dynamically-shaped tensor must be rejected.
///
/// `tensor<f32, Infer(IndexVar(0))>` has no statically-known element count,
/// so `tensor_element_count` returns `None` and the transform must return
/// the `MeanElementCountAbsent` error variant.
#[test]
fn test_mean_rejects_dynamic_shape() {
    let (mut types, dyn_tensor_ty) = setup_dynamic_tensor();
    let scalar_ty = setup_scalar(&mut types);

    // Sanity-check: tensor_element_count must return None for dynamic shape.
    assert_eq!(
        tensor_element_count(dyn_tensor_ty, &types),
        None,
        "tensor_element_count should return None for dynamic (Infer) shape"
    );

    let primal = make_mean_primal(dyn_tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();

    let result = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );

    assert!(
        result.is_err(),
        "transform should reject Mean on dynamic-shape tensor"
    );

    let errors = result.unwrap_err();
    let has_missing_n = errors
        .iter()
        .any(|e| matches!(e, ReverseAdError::MeanElementCountAbsent { .. }));
    assert!(
        has_missing_n,
        "errors should contain MeanElementCountAbsent, got: {errors:?}"
    );
}

// ── Shape diversity: Sub/Div/Neg on 1D tensors ─────────────────────────

/// Build a primal `media(op(x, b))` for binary ops (Sub, Div).
fn make_binary_op_primal(op: AirTensorOp, tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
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
                        op,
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

/// Build a primal `media(op(x))` for unary ops (Neg).
fn make_unary_op_primal(op: AirTensorOp, tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                        op,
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
    }
}

/// Run the transform and validate for a shape-diversity test.
fn transform_and_validate(primal: &AirFunction, types: &mut TypeTable) {
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        primal,
        &mut names,
        types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for shape diversity test");

    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("companion should pass AIR validation");
}

/// Same as `transform_and_validate` but pre-interns transpose types for `MatMul`.
fn transform_and_validate_matmul(primal: &AirFunction, types: &mut TypeTable) {
    let matmul_transpose_types =
        radix_air::reverse_ad::ensure_matmul_transpose_types(primal, types);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        primal,
        &mut names,
        types,
        &matmul_transpose_types,
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("transform should succeed for MatMul shape diversity test");

    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("companion should pass AIR validation");
}

// ── 1D Sub/Div/Neg ─────────────────────────────────────────────────────

#[test]
fn test_sub_on_1d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_of_n(5);
    let scalar_ty = setup_scalar(&mut types);
    let _ = types.tuple(vec![tensor_ty, tensor_ty]); // 2-element gradient tuple
    let primal = make_binary_op_primal(AirTensorOp::Sub, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_div_on_1d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_of_n(5);
    let scalar_ty = setup_scalar(&mut types);
    let _ = types.tuple(vec![tensor_ty, tensor_ty]);
    let primal = make_binary_op_primal(AirTensorOp::Div, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_neg_on_1d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_of_n(5);
    let scalar_ty = setup_scalar(&mut types);
    types.tuple(vec![tensor_ty]); // single-element gradient tuple
    let primal = make_unary_op_primal(AirTensorOp::Neg, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// ── 2D Sub/Div/Neg ─────────────────────────────────────────────────────

#[test]
fn test_sub_on_2d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank2(3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let _ = types.tuple(vec![tensor_ty, tensor_ty]);
    let primal = make_binary_op_primal(AirTensorOp::Sub, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_div_on_2d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank2(3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let _ = types.tuple(vec![tensor_ty, tensor_ty]);
    let primal = make_binary_op_primal(AirTensorOp::Div, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_neg_on_2d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank2(3, 4);
    let scalar_ty = setup_scalar(&mut types);
    types.tuple(vec![tensor_ty]);
    let primal = make_unary_op_primal(AirTensorOp::Neg, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// ── 3D Sub/Div/Neg ─────────────────────────────────────────────────────

fn setup_tensor_rank3(d1: u64, d2: u64, d3: u64) -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim1 = types.intern_index(IndexExpr::Literal(d1));
    let dim2 = types.intern_index(IndexExpr::Literal(d2));
    let dim3 = types.intern_index(IndexExpr::Literal(d3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim1, dim2, dim3]));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty)
}

#[test]
fn test_sub_on_3d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank3(2, 3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let _ = types.tuple(vec![tensor_ty, tensor_ty]);
    let primal = make_binary_op_primal(AirTensorOp::Sub, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_div_on_3d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank3(2, 3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let _ = types.tuple(vec![tensor_ty, tensor_ty]);
    let primal = make_binary_op_primal(AirTensorOp::Div, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_neg_on_3d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank3(2, 3, 4);
    let scalar_ty = setup_scalar(&mut types);
    types.tuple(vec![tensor_ty]);
    let primal = make_unary_op_primal(AirTensorOp::Neg, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// ── MatMul shape diversity ─────────────────────────────────────────────

/// Build matmul shape types: `tensor<f32, [m,k]>` and `tensor<f32, [k,n]>`.
fn setup_matmul_shape_types(m: u64, k: u64, n: u64) -> (TypeTable, TypeId, TypeId, TypeId, TypeId) {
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
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![lhs_ty, rhs_ty]);
    (types, lhs_ty, rhs_ty, result_ty, scalar_ty)
}

/// Build `MatMul` primal: `media(x.matmul(y))`
fn make_matmul_shape_primal(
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

#[test]
fn test_matmul_2x3_times_3x2() {
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_shape_types(2, 3, 2);
    let primal = make_matmul_shape_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);
    transform_and_validate_matmul(&primal, &mut types);
}

#[test]
fn test_matmul_3x4_times_4x2() {
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_shape_types(3, 4, 2);
    let primal = make_matmul_shape_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);
    transform_and_validate_matmul(&primal, &mut types);
}

#[test]
fn test_matmul_4x2_times_2x3() {
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_shape_types(4, 2, 3);
    let primal = make_matmul_shape_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);
    transform_and_validate_matmul(&primal, &mut types);
}

#[test]
fn test_matmul_2x2_times_2x4() {
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty) = setup_matmul_shape_types(2, 2, 4);
    let primal = make_matmul_shape_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);
    transform_and_validate_matmul(&primal, &mut types);
}

// ── Sum shape diversity ────────────────────────────────────────────────

/// Build Sum shape types: `tensor<f32, [dims...]>` and scalar.
fn setup_sum_shape_types(dims: &[u64]) -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim_ids: Vec<radix_types::IndexId> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty, scalar_ty)
}

/// Build sum primal: `summa(x)`
fn make_sum_shape_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    AirFunction {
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
                    op: AirTensorOp::Sum,
                    args: vec![AirValueId(0)],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(1)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

#[test]
fn test_sum_on_1d_tensor() {
    let (mut types, tensor_ty, scalar_ty) = setup_sum_shape_types(&[4]);
    let primal = make_sum_shape_primal(tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_sum_on_2d_tensor() {
    let (mut types, tensor_ty, scalar_ty) = setup_sum_shape_types(&[3, 4]);
    let primal = make_sum_shape_primal(tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_sum_on_3d_tensor() {
    let (mut types, tensor_ty, scalar_ty) = setup_sum_shape_types(&[2, 3, 4]);
    let primal = make_sum_shape_primal(tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// ── Stage F3: Exp + Log shape diversity tests ──────────────────────────

// 1D Exp/Log

#[test]
fn test_exp_on_1d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_of_n(5);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_unary_op_primal(AirTensorOp::Exp, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_log_on_1d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_of_n(5);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_unary_op_primal(AirTensorOp::Log, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// 2D Exp/Log

#[test]
fn test_exp_on_2d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank2(3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_unary_op_primal(AirTensorOp::Exp, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_log_on_2d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank2(3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_unary_op_primal(AirTensorOp::Log, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// 3D Exp/Log

#[test]
fn test_exp_on_3d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank3(2, 3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_unary_op_primal(AirTensorOp::Exp, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_log_on_3d_tensor() {
    let (mut types, tensor_ty) = setup_tensor_rank3(2, 3, 4);
    let scalar_ty = setup_scalar(&mut types);
    let primal = make_unary_op_primal(AirTensorOp::Log, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// ── Scalar (rank-0) tensor ────────────────────────────────────────────

/// Build a `TypeTable` with `tensor<f32, []>` (scalar) and pre-intern
/// companion tuple types.
fn setup_scalar_tensor() -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let scalar_shape = types.rank0_shape();
    let tensor_ty = types.tensor_with_shape(f32_id, scalar_shape);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty, scalar_ty)
}

#[test]
fn test_neg_on_scalar_tensor() {
    let (mut types, tensor_ty, scalar_ty) = setup_scalar_tensor();
    let primal = make_unary_op_primal(AirTensorOp::Neg, tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

#[test]
fn test_sum_on_scalar_tensor() {
    let (mut types, tensor_ty, scalar_ty) = setup_scalar_tensor();
    let primal = make_sum_shape_primal(tensor_ty, scalar_ty);
    transform_and_validate(&primal, &mut types);
}

// ── Broadcast cotangent reduction: CPU + FD tests (S6-C1) ───────────────

/// Concrete tensor value with an explicit shape (row-major data).
#[derive(Clone, Debug)]
struct Shaped {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Shaped {
    fn scalar(v: f64) -> Self {
        Shaped {
            shape: Vec::new(),
            data: vec![v],
        }
    }

    #[must_use]
    fn count(&self) -> usize {
        self.data.len()
    }
}

fn shaped(shape: &[usize], data: &[f64]) -> Shaped {
    Shaped {
        shape: shape.to_vec(),
        data: data.to_vec(),
    }
}

/// Row-major multi-index of a flat `idx` in `shape`.
fn decode_index(mut idx: usize, shape: &[usize]) -> Vec<usize> {
    let mut out = vec![0; shape.len()];
    for k in (0..shape.len()).rev() {
        out[k] = idx % shape[k];
        idx /= shape[k];
    }
    out
}

/// Flat row-major index of a multi-index in `shape`.
fn flat_index(idx: &[usize], shape: &[usize]) -> usize {
    let mut acc = 0;
    for (i, &d) in idx.iter().enumerate() {
        acc = acc * shape[i] + d;
    }
    acc
}

/// Broadcast `a`'s data into `target` shape with trailing-dimension
/// alignment (a dim of 1 stretches; every other dim must match).
fn broadcast_to(a: &Shaped, target: &[usize]) -> Shaped {
    let offset = target.len() - a.shape.len();
    let count: usize = target.iter().product();
    let mut data = Vec::with_capacity(count);
    for flat in 0..count {
        let t = decode_index(flat, target);
        let mut a_idx = vec![0; a.shape.len()];
        for (k, &t_k) in t.iter().enumerate().skip(offset) {
            a_idx[k - offset] = if a.shape[k - offset] == 1 { 0 } else { t_k };
        }
        data.push(a.data[flat_index(&a_idx, &a.shape)]);
    }
    Shaped {
        shape: target.to_vec(),
        data,
    }
}

/// Elementwise `op` over `a` and `b`, broadcasting the smaller into the
/// larger with trailing alignment when shapes differ.
fn elementwise_or_broadcast(a: &Shaped, b: &Shaped, op: impl Fn(f64, f64) -> f64) -> Shaped {
    if a.shape == b.shape {
        return Shaped {
            shape: a.shape.clone(),
            data: a
                .data
                .iter()
                .zip(&b.data)
                .map(|(&x, &y)| op(x, y))
                .collect(),
        };
    }
    let (big, small) = if a.shape.len() >= b.shape.len() {
        (a, b)
    } else {
        (b, a)
    };
    let small_bc = broadcast_to(small, &big.shape);
    Shaped {
        shape: big.shape.clone(),
        data: big
            .data
            .iter()
            .zip(&small_bc.data)
            .map(|(&x, &y)| op(x, y))
            .collect(),
    }
}

/// Fill: broadcast a scalar (rank-0) or tensor value into `receiver_shape`.
/// Tensor-valued fills mirror the runner's `TensorFill`: a prefix shape
/// repeats each element, otherwise the block is cycled.
fn fill_broadcast(receiver_shape: &[usize], value: &Shaped) -> Shaped {
    let count: usize = receiver_shape.iter().product();
    let data = if value.shape.is_empty() {
        vec![value.data[0]; count]
    } else {
        let fill_count = value.data.len();
        assert!(
            fill_count > 0 && count.is_multiple_of(fill_count),
            "fill tensor element count must divide receiver element count"
        );
        if receiver_shape.starts_with(&value.shape) {
            let repeats = count / fill_count;
            value
                .data
                .iter()
                .flat_map(|v| std::iter::repeat_n(*v, repeats))
                .collect()
        } else {
            value.data.iter().cycle().take(count).copied().collect()
        }
    };
    Shaped {
        shape: receiver_shape.to_vec(),
        data,
    }
}

/// Sum a tensor over one axis (the AIR `SumAxis` semantics: rank − 1).
fn sum_axis(a: &Shaped, axis: usize) -> Shaped {
    assert!(
        axis < a.shape.len(),
        "SumAxis axis {} out of range for {:?}",
        axis,
        a.shape
    );
    let mut out_shape = a.shape.clone();
    out_shape.remove(axis);
    let out_count: usize = out_shape.iter().product();
    let mut data = vec![0.0; out_count];
    for flat in 0..a.data.len() {
        let mut out_idx = decode_index(flat, &a.shape);
        out_idx.remove(axis);
        data[flat_index(&out_idx, &out_shape)] += a.data[flat];
    }
    Shaped {
        shape: out_shape,
        data,
    }
}

/// Shape-aware straight-line evaluator over an AIR function's bindings.
/// Supports the ops emitted by the S6-C1 broadcast cotangent-reduction
/// companions and their primals: Copy, Float literals, scalar Binary ops,
/// `TensorOp` (Add with broadcast, Mul/Sub/Div elementwise, Fill with a
/// scalar or tensor value, `SumAxis`, Mean), and Tuple.
fn evaluate_shaped(
    function: &AirFunction,
    seed: &FxHashMap<AirValueId, Shaped>,
) -> FxHashMap<AirValueId, Shaped> {
    evaluate_shaped_with_shape_dims(function, seed, &FxHashMap::default())
}

/// Like [`evaluate_shaped`], with concrete dims for every shape id a
/// companion `AirExpr::ShapeSize` term references. Symbolic companions
/// (tuple-of-`Param` shapes) need this to resolve the shape-size scalar;
/// literal companions never carry the term and evaluate identically with an
/// empty map.
fn evaluate_shaped_with_shape_dims(
    function: &AirFunction,
    seed: &FxHashMap<AirValueId, Shaped>,
    shape_dims: &FxHashMap<IndexId, Vec<u64>>,
) -> FxHashMap<AirValueId, Shaped> {
    evaluate_typed_shapes(function, seed, shape_dims, None)
}

fn evaluate_typed_shapes(
    function: &AirFunction,
    seed: &FxHashMap<AirValueId, Shaped>,
    shape_dims: &FxHashMap<IndexId, Vec<u64>>,
    types: Option<&TypeTable>,
) -> FxHashMap<AirValueId, Shaped> {
    let mut values: FxHashMap<AirValueId, Shaped> = seed.clone();
    for binding in &function.body.bindings {
        let result: Shaped = match &binding.expr {
            AirExpr::Copy(src) => values.get(src).cloned().expect("Copy source"),
            AirExpr::Literal(AirLiteral::Float(f)) => Shaped::scalar(*f),
            AirExpr::Literal(AirLiteral::Int(n)) => Shaped::scalar(*n as f64),
            AirExpr::Array(ids) => Shaped {
                shape: vec![ids.len()],
                data: ids.iter().map(|id| values[id].data[0]).collect(),
            },
            AirExpr::ShapeSize { shape, axis } => {
                let dims = shape_dims.get(shape).unwrap_or_else(|| {
                    panic!(
                        "ShapeSize term references shape#{} without concrete dims; pass \
                         evaluate_shaped_with_shape_dims for symbolic companions",
                        shape.0
                    )
                });
                let value = match axis {
                    None => dims.iter().product::<u64>(),
                    Some(a) => {
                        let a_usize = if *a >= 0 {
                            usize::try_from(*a).expect("ShapeSize axis within usize")
                        } else {
                            // Guarded: `axis < 0`; `try_from` rejects values
                            // beyond `usize` instead of wrapping.
                            let neg =
                                usize::try_from(-*a).expect("ShapeSize neg-axis within usize");
                            dims.len().checked_sub(neg).unwrap_or_else(|| {
                                panic!("ShapeSize negative axis out of range for dims {dims:?}")
                            })
                        };
                        *dims.get(a_usize).unwrap_or_else(|| {
                            panic!("ShapeSize axis out of range for dims {dims:?}")
                        })
                    }
                };
                #[expect(clippy::cast_precision_loss)]
                Shaped::scalar(value as f64)
            }
            AirExpr::Binary { op, lhs, rhs } => {
                let l = values.get(lhs).expect("Binary lhs");
                let r = values.get(rhs).expect("Binary rhs");
                Shaped {
                    shape: l.shape.clone(),
                    data: l
                        .data
                        .iter()
                        .zip(&r.data)
                        .map(|(&a, &b)| match op {
                            AirBinOp::Add => a + b,
                            AirBinOp::Sub => a - b,
                            AirBinOp::Mul => a * b,
                            AirBinOp::Div => a / b,
                            other => panic!("unsupported Binary op in shaped evaluator: {other:?}"),
                        })
                        .collect(),
                }
            }
            AirExpr::TensorOp { op, args } => {
                let a = values.get(&args[0]).expect("TensorOp arg");
                match op {
                    AirTensorOp::Add => {
                        let b = values.get(&args[1]).expect("Add rhs");
                        elementwise_or_broadcast(a, b, |x, y| x + y)
                    }
                    AirTensorOp::Sub => {
                        let b = values.get(&args[1]).expect("Sub rhs");
                        elementwise_or_broadcast(a, b, |x, y| x - y)
                    }
                    AirTensorOp::Mul => {
                        let b = values.get(&args[1]).expect("Mul rhs");
                        elementwise_or_broadcast(a, b, |x, y| x * y)
                    }
                    AirTensorOp::Div => {
                        let b = values.get(&args[1]).expect("Div rhs");
                        elementwise_or_broadcast(a, b, |x, y| x / y)
                    }
                    AirTensorOp::Mean => {
                        let sum: f64 = a.data.iter().sum();
                        Shaped::scalar(sum / a.count() as f64)
                    }
                    AirTensorOp::Fill => {
                        let value = values.get(&args[1]).expect("Fill value");
                        fill_broadcast(&a.shape, value)
                    }
                    AirTensorOp::Permute(map) => {
                        let shape: Vec<usize> = map
                            .as_slice()
                            .iter()
                            .map(|&i| a.shape[usize::from(i)])
                            .collect();
                        let mut data = Vec::with_capacity(a.data.len());
                        for flat in 0..a.data.len() {
                            let mut remaining = flat;
                            let mut source_coords = vec![0; shape.len()];
                            for out_axis in (0..shape.len()).rev() {
                                source_coords[usize::from(map.as_slice()[out_axis])] =
                                    remaining % shape[out_axis];
                                remaining /= shape[out_axis];
                            }
                            let source = source_coords
                                .iter()
                                .zip(&a.shape)
                                .fold(0, |index, (coord, extent)| index * extent + coord);
                            data.push(a.data[source]);
                        }
                        Shaped { shape, data }
                    }
                    AirTensorOp::Neg => Shaped {
                        shape: a.shape.clone(),
                        data: a.data.iter().map(|v| -v).collect(),
                    },
                    AirTensorOp::Reshape | AirTensorOp::Expand => {
                        let types = types.expect("view result type");
                        let Type::Tensor(_, shape) = types.get(binding.ty) else {
                            panic!("non-tensor view")
                        };
                        let dims = radix_types::i64s_from_literal_index(*shape, types).unwrap();
                        if let Some(id) = args.get(1) {
                            assert_eq!(
                                values[id].data,
                                dims.iter().map(|&d| d as f64).collect::<Vec<_>>()
                            );
                        } else {
                            assert_eq!(*op, AirTensorOp::Reshape);
                        }
                        let shape: Vec<_> = dims
                            .into_iter()
                            .map(|d| usize::try_from(d).unwrap())
                            .collect();
                        if *op == AirTensorOp::Expand {
                            broadcast_to(a, &shape)
                        } else {
                            assert_eq!(shape.iter().product::<usize>(), a.count());
                            shaped(&shape, &a.data)
                        }
                    }
                    AirTensorOp::SumAxis { axis } => {
                        let axis = usize::try_from(*axis)
                            .expect("SumAxis axis must be non-negative in shaped evaluator");
                        sum_axis(a, axis)
                    }
                    other => panic!("unsupported TensorOp in shaped evaluator: {other:?}"),
                }
            }
            AirExpr::Tuple(elems) => {
                let mut data = Vec::new();
                for e in elems {
                    let v = values.get(e).expect("Tuple elem");
                    data.extend_from_slice(&v.data);
                }
                Shaped {
                    shape: vec![data.len()],
                    data,
                }
            }
            other => panic!("unsupported binding in shaped evaluator: {other:?}"),
        };
        values.insert(binding.value, result);
    }
    values
}

/// Seed a function's tensor params (first N params) and the trailing
/// upstream param (default 1.0). Residual params are left unseeded.
fn seed_params(function: &AirFunction, tensor_data: &[Shaped]) -> FxHashMap<AirValueId, Shaped> {
    let mut seed: FxHashMap<AirValueId, Shaped> = FxHashMap::default();
    for (i, d) in tensor_data.iter().enumerate() {
        seed.insert(function.params[i].value, d.clone());
    }
    if let Some(last) = function.params.last() {
        seed.entry(last.value)
            .or_insert_with(|| Shaped::scalar(1.0));
    }
    seed
}

/// Extract the result tuple's field values (gradient order = tensor-param
/// order) from an evaluated companion.
fn extract_result_values(
    function: &AirFunction,
    map: &FxHashMap<AirValueId, Shaped>,
) -> Vec<Shaped> {
    let result_id = function.body.result.expect("function result");
    let result_binding = function
        .body
        .bindings
        .iter()
        .find(|b| b.value == result_id)
        .expect("result binding");
    match &result_binding.expr {
        AirExpr::Tuple(elems) => elems
            .iter()
            .map(|e| map.get(e).cloned().expect("tuple elem value"))
            .collect(),
        _ => vec![map.get(&result_id).cloned().expect("result value")],
    }
}

/// Numeric-policy v1.0.0 gradient-row comparison (`atol = rtol = 1e-4`,
/// §3.1 gradient row) applied per element: `|obs − ref| ≼ atol + rtol·|ref|`.
fn assert_gradient_row(name: &str, observed: &[f64], reference: &[f64]) {
    const ATOL: f64 = 1e-4;
    const RTOL: f64 = 1e-4;
    assert_eq!(
        observed.len(),
        reference.len(),
        "{name}: observed/reference length mismatch"
    );
    for (i, (&obs, &r)) in observed.iter().zip(reference).enumerate() {
        let bound = ATOL + RTOL * r.abs();
        let delta = (obs - r).abs();
        assert!(
            delta <= bound,
            "{name}[{i}]: companion={obs}, FD={r}, delta={delta:.3e} over bound {bound:.3e}"
        );
    }
}

/// Central finite difference (numeric-policy v1.0.0 §4: `ε = 1e-3`) of
/// `f` w.r.t. one flat parameter vector, all other inputs held fixed.
fn central_difference(f: &dyn Fn(&[f64]) -> f64, params: &[f64], eps: f64) -> Vec<f64> {
    params
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let mut plus = params.to_vec();
            plus[i] = p + eps;
            let mut minus = params.to_vec();
            minus[i] = p - eps;
            (f(&plus) - f(&minus)) / (2.0 * eps)
        })
        .collect()
}

/// S6-C1: `media(x.addita(b))` with `x: [2,8]`, `b: [8]` — the rank-extension
/// bias add. The `[8]` operand cotangent must reduce with `SumAxis(axis=0)`
/// over the broadcast (batch) axis; gradients must match an independent
/// central-difference oracle on the primal function.
#[test]
fn test_rank_extension_bias_add_fd_8_vs_2x8() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim8 = types.intern_index(IndexExpr::Literal(8));
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim8]));
    let shape_x = types.intern_index(IndexExpr::Tuple(vec![dim2, dim8]));
    let tensor_b = types.tensor_with_shape(f32_id, shape_b);
    let tensor_x = types.tensor_with_shape(f32_id, shape_x);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![tensor_x, tensor_b]);

    // Primal: media(x.addita(b))
    //   v2 = Add(x, b)   [2,8]
    //   v3 = Mean(v2)    scalar
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_x,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_b,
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
                    ty: tensor_x,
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
    };

    let mut names = AirNameAllocator::new();
    radix_air::reverse_ad::ensure_broadcast_reduction_types(&primal, &mut types);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("rank-extension [8]-vs-[2,8] add should differentiate");

    // AIR validation + MIR re-lowering: only existing AIR ops (A1).
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("companion should validate");
    to_mir_program(&program, &AirToMirContext::new()).expect("companion should re-lower to MIR");

    // The [8] operand's cotangent must be reduced with SumAxis(axis=0).
    let sum_axis_0 = companion.body.bindings.iter().find_map(|b| match &b.expr {
        AirExpr::TensorOp {
            op: AirTensorOp::SumAxis { axis },
            ..
        } => Some(*axis),
        _ => None,
    });
    assert_eq!(
        sum_axis_0,
        Some(0),
        "rank-extension companion should emit SumAxis(axis=0)"
    );

    let x_data: Vec<f64> = (0..16).map(|i| f64::from(i) * 0.5 - 3.0).collect();
    let b_data: Vec<f64> = vec![-2.0, -1.0, 0.5, 2.0, 3.0, -0.5, 0.25, 1.75];

    let seed = seed_params(
        &companion,
        &[shaped(&[2, 8], &x_data), shaped(&[8], &b_data)],
    );
    let map = evaluate_shaped(&companion, &seed);
    let grads = extract_result_values(&companion, &map);
    assert_eq!(grads.len(), 2, "two gradients (x, b)");
    let grad_x = &grads[0];
    let grad_b = &grads[1];
    assert_eq!(grad_x.shape, vec![2, 8], "grad_x shape");
    assert_eq!(grad_b.shape, vec![8], "grad_b shape");

    // Independent FD oracle on the primal function f(x,b) = mean(x + b_bc).
    let primal_loss = |x: &[f64], b: &[f64]| -> f64 {
        let seed = seed_params(&primal, &[shaped(&[2, 8], x), shaped(&[8], b)]);
        let map = evaluate_shaped(&primal, &seed);
        map.get(&primal.body.result.expect("primal result"))
            .expect("primal result value")
            .data[0]
    };
    let eps = 1e-3_f64; // numeric-policy v1.0.0 §4
    let fd_x = central_difference(&|x| primal_loss(x, &b_data), &x_data, eps);
    let fd_b = central_difference(&|b| primal_loss(&x_data, b), &b_data, eps);

    assert_gradient_row("dL/dx", &grad_x.data, &fd_x);
    assert_gradient_row("dL/db", &grad_b.data, &fd_b);
}

/// S6-C1: `media((x.addita(b)).multiplica(w))` with `x: [3,4]`, `b: [3,1]`,
/// `w: [3,4]` — a partial broadcast with a non-uniform upstream. The `[3,1]`
/// operand cotangent must reduce with `SumAxis(axis=1)` then `Fill` back
/// into the singleton-dim operand shape; gradients must match an
/// independent central-difference oracle on the primal function.
#[test]
fn test_partial_broadcast_bias_add_fd_3x1_vs_3x4() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim1 = types.intern_index(IndexExpr::Literal(1));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim3, dim1]));
    let shape_x = types.intern_index(IndexExpr::Tuple(vec![dim3, dim4]));
    let tensor_b = types.tensor_with_shape(f32_id, shape_b);
    let tensor_x = types.tensor_with_shape(f32_id, shape_x);
    let tensor_w = tensor_x;
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![tensor_x, tensor_b, tensor_w]);

    // Primal: media((x.addita(b)).multiplica(w))
    //   v2 = Add(x, b)   [3,4]
    //   v3 = Mul(v2, w)  [3,4]
    //   v4 = Mean(v3)    scalar
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_x,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_b,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: tensor_w,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_x,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(3), AirValueId(2)],
                    },
                    ty: tensor_x,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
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
    };

    let mut names = AirNameAllocator::new();
    radix_air::reverse_ad::ensure_broadcast_reduction_types(&primal, &mut types);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("partial broadcast [3,1]-vs-[3,4] add should differentiate");

    // AIR validation + MIR re-lowering: only existing AIR ops (A1).
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("companion should validate");
    to_mir_program(&program, &AirToMirContext::new()).expect("companion should re-lower to MIR");

    // The [3,1] operand's cotangent must reduce with SumAxis(axis=1) and
    // then Fill back into the [3,1] operand shape.
    let sum_axis_1 = companion.body.bindings.iter().find_map(|b| match &b.expr {
        AirExpr::TensorOp {
            op: AirTensorOp::SumAxis { axis },
            ..
        } => Some(*axis),
        _ => None,
    });
    assert_eq!(
        sum_axis_1,
        Some(1),
        "partial broadcast companion should emit SumAxis(axis=1)"
    );
    let fill_to_operand = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        ) && match types.get(b.ty) {
            Type::Tensor(_, shape) => types.index_equals(*shape, shape_b),
            _ => false,
        }
    });
    assert!(
        fill_to_operand,
        "partial broadcast companion should Fill the reduced tensor into [3,1]"
    );

    let x_data: Vec<f64> = (0..12).map(|i| f64::from(i) * 0.25 - 1.0).collect();
    let b_data: Vec<f64> = vec![1.0, -2.0, 0.5];
    let w_data: Vec<f64> = (0..12).map(|i| 0.1 + f64::from(i) * 0.05).collect();

    let seed = seed_params(
        &companion,
        &[
            shaped(&[3, 4], &x_data),
            shaped(&[3, 1], &b_data),
            shaped(&[3, 4], &w_data),
        ],
    );
    let map = evaluate_shaped(&companion, &seed);
    let grads = extract_result_values(&companion, &map);
    assert_eq!(grads.len(), 3, "three gradients (x, b, w)");
    let grad_x = &grads[0];
    let grad_b = &grads[1];
    let grad_w = &grads[2];
    assert_eq!(grad_x.shape, vec![3, 4], "grad_x shape");
    assert_eq!(grad_b.shape, vec![3, 1], "grad_b shape");
    assert_eq!(grad_w.shape, vec![3, 4], "grad_w shape");

    // Independent FD oracle on the primal f(x,b,w) = mean((x+b_bc)*w).
    let primal_loss = |x: &[f64], b: &[f64], w: &[f64]| -> f64 {
        let seed = seed_params(
            &primal,
            &[shaped(&[3, 4], x), shaped(&[3, 1], b), shaped(&[3, 4], w)],
        );
        let map = evaluate_shaped(&primal, &seed);
        map.get(&primal.body.result.expect("primal result"))
            .expect("primal result value")
            .data[0]
    };
    let eps = 1e-3_f64; // numeric-policy v1.0.0 §4
    let fd_x = central_difference(&|x| primal_loss(x, &b_data, &w_data), &x_data, eps);
    let fd_b = central_difference(&|b| primal_loss(&x_data, b, &w_data), &b_data, eps);
    let fd_w = central_difference(&|w| primal_loss(&x_data, &b_data, w), &w_data, eps);

    assert_gradient_row("dL/dx", &grad_x.data, &fd_x);
    assert_gradient_row("dL/db", &grad_b.data, &fd_b);
    assert_gradient_row("dL/dw", &grad_w.data, &fd_w);
}

// ── Symbolic (Param-dims) shape surface ────────────────────────────────

/// Build a `TypeTable` with `tensor<f32, [Param r, Param c]>` (symbolic
/// rank-2). Returns the table, the tensor type, and the shape `IndexId`.
fn setup_symbolic_tensor_rank2(r: u32, c: u32) -> (TypeTable, TypeId, IndexId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(r)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(c)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    (types, tensor_ty, shape)
}

/// Build a `TypeTable` with `tensor<f32, [Param n]>` (symbolic rank-1).
/// Returns the table, the tensor type, and the shape `IndexId`.
fn setup_symbolic_tensor_rank1(n: u32) -> (TypeTable, TypeId, IndexId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Param(Symbol(n)));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    (types, tensor_ty, shape)
}

/// Symbolic matmul shape types: `tensor<f32, [Param r, Param k]>` and
/// `tensor<f32, [Param k, Param c]>` plus the `[r,c]` result.
fn setup_symbolic_matmul_shape_types(
    r: u32,
    k: u32,
    c: u32,
) -> (TypeTable, TypeId, TypeId, TypeId, TypeId, IndexId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(r)));
    let dim_k = types.intern_index(IndexExpr::Param(Symbol(k)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(c)));

    let rk_shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_k]));
    let lhs_ty = types.tensor_with_shape(f32_id, rk_shape);
    let kc_shape = types.intern_index(IndexExpr::Tuple(vec![dim_k, dim_c]));
    let rhs_ty = types.tensor_with_shape(f32_id, kc_shape);
    let rc_shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    let result_ty = types.tensor_with_shape(f32_id, rc_shape);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![lhs_ty, rhs_ty]);
    (types, lhs_ty, rhs_ty, result_ty, scalar_ty, rc_shape)
}

/// Symbolic mean `[R,C]`: the companion must divide by a `ShapeSize` term,
/// never a folded Float literal; the term constant-folds only at literal
/// shapes (covered by `test_mean_n_for_rank2_tensor`).
#[test]
fn test_symbolic_mean_r_c_uses_shape_size_term() {
    let (mut types, tensor_ty, shape_id) = setup_symbolic_tensor_rank2(10, 11);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);
    let primal = make_mean_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed for Mean on tensor<f32, [Param R, Param C]>");

    // N must be one whole-shape ShapeSize term referencing the [R,C] shape.
    let shape_terms: Vec<(IndexId, Option<i64>)> = companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::ShapeSize { shape, axis } => Some((*shape, *axis)),
            _ => None,
        })
        .collect();
    assert_eq!(
        shape_terms,
        vec![(shape_id, None)],
        "companion should carry one whole-shape ShapeSize term"
    );

    // AIR validation + MIR re-lowering must accept the symbolic term.
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("symbolic companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic companion should re-lower to MIR");

    // Numeric: at concrete dims [2,3] the companion divides by N=6.
    let x_data: Vec<f64> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut shape_dims: FxHashMap<IndexId, Vec<u64>> = FxHashMap::default();
    shape_dims.insert(shape_id, vec![2, 3]);
    let grads = crate::reverse_ad_test_support::evaluate_companion_with_shape_dims(
        &companion,
        &[x_data],
        1.0,
        6,
        &shape_dims,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 1, "one gradient (x)");
    for (i, g) in grads[0].iter().enumerate() {
        assert!(
            (g - 1.0 / 6.0).abs() < 1e-9,
            "grad[{i}] should be 1/6 (N=2*3), got {g}"
        );
    }
}

/// Mean over a whole-shape `Param` (`tensor<f32, [P]>`): the element count
/// is the shape term itself (rank-1), still symbolic.
#[test]
fn test_symbolic_mean_whole_shape_param() {
    let (mut types, tensor_ty, shape_id) = setup_symbolic_tensor_rank1(12);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);
    let primal = make_mean_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed for Mean on tensor<f32, [Param N]>");

    let has_shape_size =
        companion.body.bindings.iter().any(
            |b| matches!(&b.expr, AirExpr::ShapeSize { shape, axis: None } if *shape == shape_id),
        );
    assert!(
        has_shape_size,
        "whole-shape Param mean should carry a ShapeSize term"
    );

    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("whole-shape Param companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("whole-shape Param companion should re-lower to MIR");

    let x_data: Vec<f64> = vec![1.0, -1.0, 2.0, -2.0];
    let mut shape_dims: FxHashMap<IndexId, Vec<u64>> = FxHashMap::default();
    shape_dims.insert(shape_id, vec![4]);
    let grads = crate::reverse_ad_test_support::evaluate_companion_with_shape_dims(
        &companion,
        &[x_data],
        1.0,
        4,
        &shape_dims,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    for (i, g) in grads[0].iter().enumerate() {
        assert!(
            (g - 0.25).abs() < 1e-9,
            "grad[{i}] should be 1/4 (N=4), got {g}"
        );
    }
}

/// Literal shapes must stay byte-identical: a literal `[2,3]` mean folds N
/// to a Float literal and never emits a `ShapeSize` term.
#[test]
fn test_mean_literal_folds_to_float_no_shape_size() {
    let (mut types, tensor_ty) = setup_tensor_rank2(2, 3);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);
    let primal = make_mean_primal(tensor_ty, scalar_ty);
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
    .expect("literal mean transform should succeed");

    assert!(
        !companion
            .body
            .bindings
            .iter()
            .any(|b| matches!(b.expr, AirExpr::ShapeSize { .. })),
        "literal companion must not carry a ShapeSize term (byte-identical contract)"
    );
    let n_literal = companion
        .body
        .bindings
        .iter()
        .find_map(|b| {
            if let AirExpr::Literal(AirLiteral::Float(n)) = &b.expr {
                Some(*n)
            } else {
                None
            }
        })
        .expect("literal companion should fold N to a Float literal");
    assert!(
        (n_literal - 6.0).abs() < 1e-9,
        "literal [2,3] mean should fold N to 6.0, got {n_literal}"
    );
}

#[test]
fn shape_size_preserves_runtime_extent_identity_and_folds_affine_literals() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let runtime_extent =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
            parameter: 0,
            axis: 0,
        }));
    let runtime_tensor = types.tensor_with_shape(element, runtime_extent);
    assert!(matches!(
        shape_size_expr(runtime_tensor, Some(0), &types),
        Some(AirExpr::ShapeSize {
            shape,
            axis: Some(0)
        }) if shape == runtime_extent
    ));

    let four = types.intern_index(IndexExpr::Literal(4));
    let minus_one = types.intern_index(IndexExpr::Affine {
        base: four,
        offset: -1,
    });
    let affine_tensor = types.tensor_with_shape(element, minus_one);
    assert!(matches!(
        shape_size_expr(affine_tensor, Some(0), &types),
        Some(AirExpr::Literal(AirLiteral::Float(3.0)))
    ));
}

/// Symbolic partial broadcast `[R,1]` + `[R,C]`: the bias cotangent must
/// reduce with `SumAxis(axis=1)` into the pre-interned `[R]` type, then
/// `Fill` back into `[R,1]`; the Mean N stays a `ShapeSize` term. Gradients
/// match an independent central-difference oracle at concrete dims [2,3].
#[test]
fn test_symbolic_broadcast_r1_rc_fd() {
    let (mut types, tensor_x, rc_shape) = setup_symbolic_tensor_rank2(20, 21);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(20)));
    let dim_one = types.intern_index(IndexExpr::Literal(1));
    let b_shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_one]));
    let tensor_b = types.tensor_with_shape(types.primitive(Primitive::Float), b_shape);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_x, tensor_b, tensor_x]);

    // Primal: media((x.addita(b)).multiplica(w)) with x,w:[R,C], b:[R,1].
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_x,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_b,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(2),
                source: dummy_def_id(),
                name: Some(Symbol(2)),
                ty: tensor_x,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_x,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(3), AirValueId(2)],
                    },
                    ty: tensor_x,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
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
    };

    let mut names = AirNameAllocator::new();
    radix_air::reverse_ad::ensure_broadcast_reduction_types(&primal, &mut types);
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("symbolic partial broadcast [R,1]-vs-[R,C] add should differentiate");

    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("symbolic broadcast companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic broadcast companion should re-lower to MIR");

    // The [R,1] operand's cotangent must reduce with SumAxis(axis=1).
    let sum_axis_1 = companion.body.bindings.iter().find_map(|b| match &b.expr {
        AirExpr::TensorOp {
            op: AirTensorOp::SumAxis { axis },
            ..
        } => Some(*axis),
        _ => None,
    });
    assert_eq!(
        sum_axis_1,
        Some(1),
        "symbolic broadcast companion should emit SumAxis(axis=1)"
    );

    // Concrete evaluation at dims [2,3] with the ShapeSize term resolved.
    let x_data: Vec<f64> = (0..6).map(|i| f64::from(i) * 0.25 - 1.0).collect();
    let b_data: Vec<f64> = vec![1.0, -2.0];
    let w_data: Vec<f64> = (0..6).map(|i| 0.1 + f64::from(i) * 0.05).collect();

    let mut shape_dims: FxHashMap<IndexId, Vec<u64>> = FxHashMap::default();
    shape_dims.insert(rc_shape, vec![2, 3]);
    let seed = seed_params(
        &companion,
        &[
            shaped(&[2, 3], &x_data),
            shaped(&[2, 1], &b_data),
            shaped(&[2, 3], &w_data),
        ],
    );
    let map = evaluate_shaped_with_shape_dims(&companion, &seed, &shape_dims);
    let grads = extract_result_values(&companion, &map);
    assert_eq!(grads.len(), 3, "three gradients (x, b, w)");
    let grad_x = &grads[0];
    let grad_b = &grads[1];
    let grad_w = &grads[2];
    assert_eq!(grad_x.shape, vec![2, 3], "grad_x shape");
    assert_eq!(grad_b.shape, vec![2, 1], "grad_b shape");
    assert_eq!(grad_w.shape, vec![2, 3], "grad_w shape");

    // Independent FD oracle on the primal f(x,b,w) = mean((x+b_bc)*w).
    let primal_loss = |x: &[f64], b: &[f64], w: &[f64]| -> f64 {
        let seed = seed_params(
            &primal,
            &[shaped(&[2, 3], x), shaped(&[2, 1], b), shaped(&[2, 3], w)],
        );
        let map = evaluate_shaped(&primal, &seed);
        map.get(&primal.body.result.expect("primal result"))
            .expect("primal result value")
            .data[0]
    };
    let eps = 1e-3_f64; // numeric-policy v1.0.0 §4
    let fd_x = central_difference(&|x| primal_loss(x, &b_data, &w_data), &x_data, eps);
    let fd_b = central_difference(&|b| primal_loss(&x_data, b, &w_data), &b_data, eps);
    let fd_w = central_difference(&|w| primal_loss(&x_data, &b_data, w), &w_data, eps);

    assert_gradient_row("dL/dx", &grad_x.data, &fd_x);
    assert_gradient_row("dL/db", &grad_b.data, &fd_b);
    assert_gradient_row("dL/dw", &grad_w.data, &fd_w);
}

/// Symbolic matmul `[R,K]×[K,C]→[R,C]`: transposed `[K,R]`/`[C,K]` types
/// resolve from the pre-intern map and the companion validates + lowers.
#[test]
fn test_symbolic_matmul_rk_kc() {
    let (mut types, lhs_ty, rhs_ty, result_ty, scalar_ty, _) =
        setup_symbolic_matmul_shape_types(30, 31, 32);
    let primal = make_matmul_shape_primal(lhs_ty, rhs_ty, result_ty, scalar_ty);

    let matmul_transpose_types =
        radix_air::reverse_ad::ensure_matmul_transpose_types(&primal, &mut types);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &matmul_transpose_types,
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("symbolic MatMul [R,K]x[K,C] should differentiate");

    // Every Transpose binding in the companion must use a transposed type
    // resolved from the map (never a missing-transpose failure).
    let transpose_tys: Vec<TypeId> = companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Transpose,
                ..
            } => Some(b.ty),
            _ => None,
        })
        .collect();
    assert!(
        !transpose_tys.is_empty(),
        "companion should transpose both MatMul operands"
    );
    for ty in transpose_tys {
        assert!(
            matmul_transpose_types.values().any(|&t| t == ty),
            "transpose binding type must come from the pre-interned map"
        );
    }

    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("symbolic matmul companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic matmul companion should re-lower to MIR");
}

/// Symbolic transpose `[R,C]` → `[C,R]`: structurally valid, no literal dims.
#[test]
fn test_symbolic_transpose_rc() {
    let (mut types, tensor_ty, _shape_id) = setup_symbolic_tensor_rank2(40, 41);
    let f32_id = types.primitive(Primitive::Float);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(40)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(41)));
    let c_r_shape = types.intern_index(IndexExpr::Tuple(vec![dim_c, dim_r]));
    let transposed_ty = types.tensor_with_shape(f32_id, c_r_shape);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);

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
                        op: AirTensorOp::Transpose,
                        args: vec![AirValueId(0)],
                    },
                    ty: transposed_ty,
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
    .expect("symbolic transpose [R,C] should differentiate");

    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("symbolic transpose companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic transpose companion should re-lower to MIR");
}

/// Softmax on a tuple-of-Param rank-2 shape: the rank is structural, so no
/// `reverse_ad_softmax_rank` failure; the VJP sums over the last axis.
#[test]
fn test_symbolic_softmax_param_rank2() {
    let (mut types, tensor_ty, _shape_id) = setup_symbolic_tensor_rank2(50, 51);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);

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
                        op: AirTensorOp::Softmax,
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
    .expect("Softmax on tuple-of-Param rank 2 should not fail on rank");

    // Last-axis reduction: SumAxis(axis=1) for rank-2.
    let has_sum_axis_1 = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { axis },
                ..
            } if *axis == 1
        )
    });
    assert!(
        has_sum_axis_1,
        "softmax VJP should emit SumAxis(axis=1) for rank 2"
    );

    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("symbolic softmax companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic softmax companion should re-lower to MIR");
}

/// Softmax on an `Unspecified` (whole-shape bridge) type stays fail-closed:
/// no dim-level rank rule can be proven, so `reverse_ad_softmax_rank` fires.
#[test]
fn test_softmax_rejects_unspecified_shape() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let unspecified_shape = types.intern_index(IndexExpr::Unspecified);
    let tensor_ty = types.tensor_with_shape(f32_id, unspecified_shape);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);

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
                        op: AirTensorOp::Softmax,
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
    let result = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );
    assert!(
        result.is_err(),
        "Softmax on an Unspecified shape must fail closed (no provable rank)"
    );
}

/// Softmax on an `Infer` (whole-shape dynamic) type stays fail-closed: no
/// dim-level rank rule can be proven, so `reverse_ad_softmax_rank` fires.
#[test]
fn test_softmax_rejects_infer_shape() {
    let (types, tensor_ty) = setup_dynamic_tensor();

    // Softmax-only primal (the softmax result is the function's return) so
    // the rank gate — not a downstream Mean N-failure — is what is pinned.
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
                    op: AirTensorOp::Softmax,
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
    let result = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );
    let errors = result.expect_err("Softmax on an Infer shape must fail closed (no provable rank)");
    assert!(
        errors.iter().any(|e| matches!(
            e,
            ReverseAdError::TypeAbsent {
                issue: "reverse_ad_softmax_rank",
                ..
            }
        )),
        "errors should contain reverse_ad_softmax_rank, got: {errors:?}"
    );
}

/// Symbolic `LayerNorm` `[R,C]` axis=1: the normalization size is a
/// `ShapeSize { axis: Some(1) }` term, and the companion validates + lowers.
#[test]
fn test_symbolic_layernorm_axis_size() {
    let (mut types, tensor_ty, shape_id) = setup_symbolic_tensor_rank2(60, 61);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty]);

    let epsilon = 1e-5_f64;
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
                            axis: 1,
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
    .expect("LayerNorm on tuple-of-Param [R,C] should differentiate");

    // The axis size must be a ShapeSize term for axis 1 of [R,C].
    let axis_terms: Vec<(IndexId, Option<i64>)> = companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::ShapeSize { shape, axis } => Some((*shape, *axis)),
            _ => None,
        })
        .collect();
    assert!(
        axis_terms.contains(&(shape_id, Some(1))),
        "LayerNorm companion should carry ShapeSize(axis=1) for the normalization size, got {axis_terms:?}"
    );

    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("symbolic LayerNorm companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic LayerNorm companion should re-lower to MIR");
}

/// Symbolic rank-1 `LayerNorm` `[N]`: the `ShapeSize` axis term resolves to the
/// single dim and the companion executes against the tape oracle.
#[test]
fn test_symbolic_layernorm_rank1_numeric() {
    let (mut types, tensor_ty, shape_id) = setup_symbolic_tensor_rank1(70);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);

    let x_data: Vec<f64> = vec![-2.0, -1.0, 0.5, 2.0, 3.0];
    let w_data: Vec<f64> = vec![0.3, 1.5, -0.7, 2.0, -0.4];
    let epsilon = 1e-5_f64;
    let n = x_data.len();

    // Primal: media(x.laminatio().multiplica(w)) with x,w:[Param N].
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
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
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
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(2), AirValueId(1)],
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
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("LayerNorm on tensor<f32, [Param N]> should differentiate");

    // The axis size is a ShapeSize term for axis 0 of [N].
    let has_axis_0 = companion.body.bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::ShapeSize { shape, axis: Some(0) } if *shape == shape_id),
    );
    assert!(
        has_axis_0,
        "rank-1 LayerNorm companion should carry ShapeSize(axis=0)"
    );

    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("symbolic rank-1 LN companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic rank-1 LN companion should re-lower to MIR");

    // Execute the companion at concrete dims [5].
    let mut shape_dims: FxHashMap<IndexId, Vec<u64>> = FxHashMap::default();
    shape_dims.insert(shape_id, vec![5]);
    let grads = crate::reverse_ad_test_support::evaluate_companion_with_shape_dims(
        &companion,
        &[x_data.clone(), w_data.clone()],
        1.0,
        n,
        &shape_dims,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    assert_eq!(grads.len(), 2, "two gradients (x, w)");
    let dx_companion = &grads[0];

    // Tape oracle: dy = w/N (uniform upstream from Mean through Mul).
    let n_f64 = n as f64;
    let dy_i: Vec<f64> = w_data.iter().map(|&w| w / n_f64).collect();
    let mu = x_data.iter().sum::<f64>() / n_f64;
    let var = x_data.iter().map(|&xi| (xi - mu).powi(2)).sum::<f64>() / n_f64;
    let inv_std = 1.0 / (var + epsilon).sqrt();
    let y_norm: Vec<f64> = x_data.iter().map(|&xi| (xi - mu) * inv_std).collect();
    let sum_dy: f64 = dy_i.iter().sum();
    let sum_dy_y: f64 = dy_i.iter().zip(&y_norm).map(|(&d, &y)| d * y).sum::<f64>();
    for i in 0..n {
        let expected = (inv_std / n_f64) * (n_f64 * dy_i[i] - sum_dy - y_norm[i] * sum_dy_y);
        assert!(
            (dx_companion[i] - expected).abs() <= 5.0e-7,
            "symbolic LN dx[{i}]: companion={}, tape_oracle={expected}",
            dx_companion[i]
        );
    }
}

/// Symbolic `CruxEntropia` `[R,C]`: the batch row count B is a
/// `ShapeSize { axis: Some(0) }` term; validates, lowers, and matches an
/// independent finite difference of the forward loss at concrete dims.
#[test]
fn test_symbolic_entropy_axis_size() {
    let (mut types, tensor_ty, shape_id) = setup_symbolic_tensor_rank2(80, 81);
    // The type setup interns the per-row `[R]` shape the last-axis reduction
    // produces before the immutable transform runs.
    let row_shape = match types.get_index(shape_id) {
        IndexExpr::Tuple(dims) => types.intern_index(IndexExpr::Tuple(vec![dims[0]])),
        other => panic!("expected a tuple shape, got {other:?}"),
    };
    let Type::Tensor(elem, _) = types.get(tensor_ty) else {
        panic!("expected a tensor type");
    };
    types.tensor_with_shape(*elem, row_shape);
    let scalar_ty = setup_scalar(&mut types);
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);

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
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::CrossEntropy,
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
    .expect("CruxEntropia on tuple-of-Param [R,C] should differentiate");

    // Batch row count B must be a ShapeSize term for the leading axis (0),
    // never the class-count axis (1).
    let axis_terms: Vec<(IndexId, Option<i64>)> = companion
        .body
        .bindings
        .iter()
        .filter_map(|b| match &b.expr {
            AirExpr::ShapeSize { shape, axis } => Some((*shape, *axis)),
            _ => None,
        })
        .collect();
    assert!(
        axis_terms.contains(&(shape_id, Some(0))),
        "CruxEntropia companion should carry ShapeSize(leading axis) for B, got {axis_terms:?}"
    );
    assert!(
        !axis_terms.contains(&(shape_id, Some(1))),
        "CruxEntropia companion must not divide by the class-count axis, got {axis_terms:?}"
    );

    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("symbolic CruxEntropia companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("symbolic CruxEntropia companion should re-lower to MIR");

    // Numeric: at concrete dims [2,3] the symbolic B resolves to 2, and the
    // gradient matches an independent central finite difference of the
    // forward loss (masked, unit and saturated target rows).
    let logits = vec![0.4, -0.7, 0.1, 1.0, -2.0, 0.5];
    let targets = vec![0.0, 0.0, 0.0, 2.0, 0.0, 0.5];
    let upstream = 1.5;
    let mut shape_dims: FxHashMap<IndexId, Vec<u64>> = FxHashMap::default();
    shape_dims.insert(shape_id, vec![2, 3]);
    let grads = crate::reverse_ad_test_support::evaluate_companion_with_rows(
        &companion,
        &[logits.clone(), targets.clone()],
        upstream,
        &[2, 3],
        &shape_dims,
    );
    assert_eq!(
        &grads[0][..3],
        &[0.0, 0.0, 0.0],
        "masked row must be exactly zero"
    );
    let h = crate::reverse_ad_test_support::FD_STEP;
    for i in 0..logits.len() {
        let mut plus = logits.clone();
        let mut minus = logits.clone();
        plus[i] += h;
        minus[i] -= h;
        let numeric = upstream
            * (crate::reverse_ad_test_support::cross_entropy_rows(&plus, &targets, 3)
                - crate::reverse_ad_test_support::cross_entropy_rows(&minus, &targets, 3))
            / (2.0 * h);
        assert!(
            (grads[0][i] - numeric).abs() < crate::reverse_ad_test_support::FD_TOLERANCE,
            "symbolic B index {i}: companion {} != finite difference {numeric}",
            grads[0][i]
        );
    }
}

#[path = "reverse_ad_sum_axis_test.rs"]
mod sum_axis_test;

#[path = "axis_normalization_test.rs"]
mod axis_normalization_test;
