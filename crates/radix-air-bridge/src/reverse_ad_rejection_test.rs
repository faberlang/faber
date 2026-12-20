//! Rejection and diagnostic tests for `reverse_ad` transform.
//! Verifies broadcast rejection, control-flow rejection through transform, error spans, issue strings.

use crate::test_support::{dummy_def_id, dummy_symbol, make_span};
use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::{ReverseAdError, transform_reverse_ad};
use radix_air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirMatchArm,
    AirNameAllocator, AirOriginRole, AirParam, AirPattern, AirTensorOp, AirValueId,
};
use radix_hir::DefId;
use radix_lexer::{Span, Symbol};
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};

// ── Helpers ────────────────────────────────────────────────────────────

/// Build `TypeTable` with two different tensor types: tensor<f32, [5]> and
/// tensor<f32, [1]>. Also pre-interns the unit and gradient-tuple types
/// needed by the transform.
fn setup_broadcast_types() -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape_5 = types.intern_index(IndexExpr::Literal(5));
    let shape_1 = types.intern_index(IndexExpr::Literal(1));
    let tensor_5 = types.tensor_with_shape(f32_id, shape_5);
    let tensor_1 = types.tensor_with_shape(f32_id, shape_1);
    // Pre-intern types needed by the transform internals.
    types.unit();
    types.tuple(vec![tensor_5, tensor_1]);
    (types, tensor_5, tensor_1)
}

/// Build a `TypeTable` with a single tensor<f32, [5]> type, plus support
/// types needed by the transform.
fn setup_single_tensor() -> (TypeTable, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    (types, tensor_ty)
}

// ── Call rejection through transform ───────────────────────────────────

#[test]
fn test_transform_rejects_call_in_primal_control_flow() {
    // Call is still rejected (Stage H territory). The test previously used Match,
    // which is now admitted by Stage G.1.
    let (types, tensor_ty) = setup_single_tensor();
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
                expr: AirExpr::Call {
                    callee: dummy_def_id(),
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
    assert!(
        result.is_err(),
        "expected transform to reject Call in primal"
    );
}

// ── Error span matches binding span ────────────────────────────────────

#[test]
fn test_validation_error_span_matches_binding_span() {
    let (types, tensor_ty) = setup_single_tensor();
    let specific_span = Span::new(100, 200);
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
                span: specific_span,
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
    assert!(
        result.is_err(),
        "expected transform to reject unsupported op"
    );
    let errors = result.unwrap_err();

    // Find the OperationUnsupported error and verify it carries the binding's span.
    let found = errors
        .iter()
        .find(|e| matches!(e, ReverseAdError::OperationUnsupported { .. }));
    assert!(
        found.is_some(),
        "expected an OperationUnsupported error, got: {errors:?}"
    );
    match found.unwrap() {
        ReverseAdError::OperationUnsupported { span, .. } => {
            assert_eq!(
                *span, specific_span,
                "error span should match the offending binding's span, not default"
            );
        }
        _ => unreachable!(),
    }
}

// ── Issue strings ───────────────────────────────────────────────────────

#[test]
fn test_validation_error_issue_strings() {
    // ── OperationUnsupported issue string ───────────────────────────────
    let (types, tensor_ty) = setup_single_tensor();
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
    let result = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    );
    assert!(result.is_err());
    let errors = result.unwrap_err();
    let unsupported_op_error = errors
        .iter()
        .find(|e| matches!(e, ReverseAdError::OperationUnsupported { .. }))
        .expect("expected OperationUnsupported error");
    match unsupported_op_error {
        ReverseAdError::OperationUnsupported { issue, .. } => {
            assert_eq!(*issue, "reverse_ad_unsupported_op");
        }
        _ => unreachable!(),
    }
}

// ── Broadcast now accepted (Stage C) ────────────────────────────────────

#[test]
fn test_broadcast_accepted_with_stage_c() {
    let (types, tensor_5, tensor_1) = setup_broadcast_types();
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_5,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_1,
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
                ty: tensor_5,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_5,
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
        result.is_ok(),
        "Stage C: broadcasted operands are now supported"
    );

    // Verify the companion has broadcast reduction (Sum+Fill bindings).
    let companion = result.unwrap();
    let has_sum = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sum,
                ..
            }
        )
    });
    assert!(
        has_sum,
        "companion should have Sum binding for broadcast reduction"
    );
}

// ── Partial broadcast admitted (S6-C1) ────────────────────────────────

/// Partial broadcast (`tensor<f32, [3,1]> + tensor<f32, [3,4]>`) now
/// differentiates (S6-C1): the `[3,1]` operand cotangent is reduced to its
/// shape with `SumAxis` over the broadcast axis (axis 1 in result
/// coordinates), then accumulated. This test asserts the transform
/// succeeds and the emitted companion reduces with `SumAxis(axis = 1)` —
/// existing AIR ops only, no forked VJP (A1).
#[test]
fn test_broadcast_ad_rank2_partial_admitted() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim1 = types.intern_index(IndexExpr::Literal(1));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape_a = types.intern_index(IndexExpr::Tuple(vec![dim3, dim1]));
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim3, dim4]));
    let tensor_a = types.tensor_with_shape(f32_id, shape_a);
    let tensor_b = types.tensor_with_shape(f32_id, shape_b);
    types.unit();
    types.tuple(vec![tensor_a, tensor_b]);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_a,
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
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_b, // result shape = [3, 4]
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_b,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    // Pre-intern the intermediate SumAxis-reduced type ([3], the row shape)
    // so the walk can type the reduction chain against `&TypeTable`.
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
    .expect("partial broadcast [3,1] + [3,4] should now differentiate (S6-C1)");

    // The companion must reduce the [3,4]-shaped cotangent with SumAxis over
    // the broadcast axis 1 (collapsing to [3]), then Fill it back into the
    // [3,1] operand shape.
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
        "companion should reduce the partial broadcast with SumAxis(axis=1)"
    );

    // The SumAxis result collapses the broadcast axis (rank-1 [3]); the
    // Fill re-broadcasts it into the [3,1] operand shape.
    let shape_row = types.intern_index(IndexExpr::Tuple(vec![dim3]));
    let sumaxis_reduces_axis = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { axis: 1 },
                ..
            }
        ) && match types.get(b.ty) {
            Type::Tensor(_, shape) => types.index_equals(*shape, shape_row),
            _ => false,
        }
    });
    assert!(
        sumaxis_reduces_axis,
        "SumAxis(axis=1) result should be the collapsed [3] shape"
    );

    let fill_to_operand = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        ) && match types.get(b.ty) {
            Type::Tensor(_, shape) => types.index_equals(*shape, shape_a),
            _ => false,
        }
    });
    assert!(
        fill_to_operand,
        "the partial broadcast reduction should Fill the reduced tensor into the [3,1] operand shape"
    );

    // AIR validation + MIR re-lowering: the companion is a well-formed
    // program using only existing AIR ops.
    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("partial broadcast companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("partial broadcast companion should re-lower to MIR");
}

// ── Structural scalar broadcast gradient chain ──────────────────────────

/// Verify the broadcast gradient chain for `media(x.addita(scala))`
/// where `x: tensor<f32, [5]>` and `scala: tensor<f32, [1]>`.
///
/// The correct gradient for scala is `sum(upstream) / N` where N=5 and
/// upstream through Mean is `[1,1,1,1,1]`, giving `5/5 = 1.0` per-element.
/// This test verifies structurally that:
/// 1. The scala operand (non-result-shape) goes through Sum+Fill reduction.
/// 2. The x operand (same-shape) goes through direct Copy.
/// 3. The result tuple has the right shapes: `grad_x`: [5], `grad_scala`: [1].
#[test]
fn test_broadcast_ad_mean_add_scalar_gradient_chain() {
    let (mut types, tensor_5, tensor_1) = setup_broadcast_types();
    let scalar_ty = types.intern_index(IndexExpr::Tuple(vec![]));
    let scalar_tensor_ty = types.tensor_with_shape(types.primitive(Primitive::Float), scalar_ty);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_5,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_1,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                // v2 = Add(v0, v1) — broadcast: [5] ← [1]
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_5,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                // v3 = Mean(v2) → scalar
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
                    },
                    ty: scalar_tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            make_span(),
        ),
        return_ty: scalar_tensor_ty,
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
    .expect("scalar broadcast AD for media(x.addita(scala)) should succeed");

    // ── AIR validation ────────────────────────────────────────────
    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program).expect("broadcast companion should pass AIR validation");

    // ── Result type verification ──────────────────────────────────
    let return_ty = types.get(companion.return_ty);
    let elems: Vec<TypeId> = match return_ty {
        Type::Tuple(e) => e.clone(),
        _ => panic!("return type should be Tuple"),
    };
    assert_eq!(
        elems.len(),
        2,
        "return type should be Tuple of 2: (grad_x, grad_scala)"
    );

    let grad_x_shape = match types.get(elems[0]) {
        Type::Tensor(_, shape) => *shape,
        _ => panic!("grad_x should be tensor type"),
    };
    let grad_scala_shape = match types.get(elems[1]) {
        Type::Tensor(_, shape) => *shape,
        _ => panic!("grad_scala should be tensor type"),
    };

    let shape_5 = types.intern_index(IndexExpr::Literal(5));
    assert!(
        types.index_equals(grad_x_shape, shape_5),
        "grad_x should have shape [5]"
    );

    let shape_1 = types.intern_index(IndexExpr::Literal(1));
    assert!(
        types.index_equals(grad_scala_shape, shape_1),
        "grad_scala should have shape [1] (reduced from [5])"
    );

    // ── Bound-check scala operand path: Sum+Fill must exist ────────
    let has_sum = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sum,
                ..
            }
        )
    });
    assert!(
        has_sum,
        "companion should have Sum binding for broadcast reduction"
    );

    let has_fill = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        )
    });
    assert!(
        has_fill,
        "companion should have Fill binding for broadcast reduction"
    );

    // ── Structural: Mean VJP N should be 5.0 ──────────────────────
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
        (n_literal - 5.0).abs() < 1e-9,
        "Mean VJP N should be 5.0 (from tensor<f32, [5]>), got {n_literal}"
    );
}

// ── Multi-axis scalar broadcast (all dims stretched) ────────────────────

/// `tensor<f32, [1,1]> + tensor<f32, [3,4]>`: all operand axes are
/// stretched (axis 0: 1→3, axis 1: 1→4). Total Sum+Fill is correct.
#[test]
fn test_broadcast_ad_multi_axis_scalar() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim1_0 = types.intern_index(IndexExpr::Literal(1));
    let dim1_1 = types.intern_index(IndexExpr::Literal(1));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let shape_scalar = types.intern_index(IndexExpr::Tuple(vec![dim1_0, dim1_1]));
    let shape_result = types.intern_index(IndexExpr::Tuple(vec![dim3, dim4]));
    let tensor_scalar = types.tensor_with_shape(f32_id, shape_scalar);
    let tensor_result = types.tensor_with_shape(f32_id, shape_result);
    types.unit();
    types.tuple(vec![tensor_scalar, tensor_result]);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_scalar,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor_result,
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
                ty: tensor_result,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_result,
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
    .expect("multi-axis scalar broadcast should succeed");

    let program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    radix_air::validate_program(&program)
        .expect("multi-axis scalar companion should pass AIR validation");

    // First operand (scalar) gradient should have shape [1, 1].
    let return_ty = types.get(companion.return_ty);
    let elems: Vec<TypeId> = match return_ty {
        Type::Tuple(e) => e.clone(),
        _ => panic!("expected Tuple return type"),
    };
    let grad0_shape = match types.get(elems[0]) {
        Type::Tensor(_, shape) => *shape,
        _ => panic!("grad[0] should be tensor type"),
    };
    assert!(
        types.index_equals(grad0_shape, shape_scalar),
        "grad[0] should have shape [1,1]"
    );

    let has_sum = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sum,
                ..
            }
        )
    });
    assert!(
        has_sum,
        "multi-axis scalar broadcast should have Sum binding"
    );
}

// ── Rank-extension broadcast admitted (S6-C1) ──────────────────────────

/// Rank-extension broadcast (`tensor<f32, [3]> + tensor<f32, [2,3]>`) now
/// differentiates (S6-C1): the `[3]` operand cotangent is reduced to its
/// shape with `SumAxis` over the leading broadcast axis of the result
/// (axis 0), then accumulated. This test asserts the transform succeeds
/// and the emitted companion reduces with `SumAxis(axis = 0)` — existing
/// AIR ops only, no forked VJP (A1).
#[test]
fn test_broadcast_ad_rank_extension_admitted() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let shape_a = types.intern_index(IndexExpr::Tuple(vec![dim3])); // [3]
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3])); // [2, 3]
    let tensor_a = types.tensor_with_shape(f32_id, shape_a);
    let tensor_b = types.tensor_with_shape(f32_id, shape_b);
    types.unit();
    types.tuple(vec![tensor_a, tensor_b]);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_a,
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
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_b, // result shape = [2, 3]
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_b,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    // Pre-intern any intermediate SumAxis-reduced types (the rank-extension
    // chain needs none — the reduced shape is the operand's own shape — but
    // the helper keeps the pattern uniform).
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
    .expect("rank-extension broadcast [3] + [2,3] should now differentiate (S6-C1)");

    // The companion must reduce the [2,3]-shaped cotangent back to the [3]
    // operand shape with SumAxis over the broadcast axis 0.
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
        "companion should reduce the rank-extension broadcast with SumAxis(axis=0)"
    );

    // The SumAxis result must be typed exactly as the [3] operand.
    let has_reduced_to_operand_shape = companion.body.bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::SumAxis { axis: 0 },
                ..
            }
        ) && match types.get(b.ty) {
            Type::Tensor(_, shape) => types.index_equals(*shape, shape_a),
            _ => false,
        }
    });
    assert!(
        has_reduced_to_operand_shape,
        "SumAxis(axis=0) result should carry the [3] operand shape"
    );

    // AIR validation + MIR re-lowering: the companion is a well-formed
    // program using only existing AIR ops.
    let program = radix_air::AirProgram {
        functions: vec![companion],
    };
    radix_air::validate_program(&program).expect("rank-extension companion should validate");
    to_mir_program(&program, &AirToMirContext::new())
        .expect("rank-extension companion should re-lower to MIR");
}

// ── Genuinely non-broadcast-compatible pair rejected ────────────────────

/// A shape pair that is not broadcast-compatible in either direction must
/// still fail closed with the typed `BroadcastUnsupported` diagnostic:
/// `tensor<f32, [2,3]> + tensor<f32, [4,5]>` has no common broadcast shape.
#[test]
fn test_broadcast_ad_incompatible_shapes_rejected() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim4 = types.intern_index(IndexExpr::Literal(4));
    let dim5 = types.intern_index(IndexExpr::Literal(5));
    let shape_a = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3]));
    let shape_b = types.intern_index(IndexExpr::Tuple(vec![dim4, dim5]));
    let tensor_a = types.tensor_with_shape(f32_id, shape_a);
    let tensor_b = types.tensor_with_shape(f32_id, shape_b);
    types.unit();
    types.tuple(vec![tensor_a, tensor_b]);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor_a,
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
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_b, // result shape = [4, 5]
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_b,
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
        "incompatible shapes [2,3] + [4,5] should still be rejected"
    );

    let errors = result.unwrap_err();
    let incompatible_error = errors
        .iter()
        .find(|e| matches!(e, ReverseAdError::BroadcastUnsupported { .. }));
    assert!(
        incompatible_error.is_some(),
        "expected BroadcastUnsupported error, got: {errors:?}"
    );
    if let ReverseAdError::BroadcastUnsupported { issue, .. } = incompatible_error.unwrap() {
        assert_eq!(
            *issue, "reverse_ad_incompatible_broadcast",
            "issue string should identify the incompatible-broadcast rejection"
        );
    }
}

// ── Edge cases: empty / boundary ─────────────────────────────────────────

#[test]
fn test_transform_rejects_empty_param_list() {
    let (types, _tensor_ty) = setup_single_tensor();

    // A primal with no parameters cannot anchor gradient computation.
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(0),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Add,
                    args: vec![],
                },
                ty: types.primitive(Primitive::Float),
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(0)),
            make_span(),
        ),
        return_ty: types.primitive(Primitive::Float),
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
        "transform should reject primal with no params"
    );
}

#[test]
fn test_transform_rejects_empty_body() {
    let (types, tensor_ty) = setup_single_tensor();

    // A primal with no bindings is degenerate — nothing to differentiate.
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
        body: AirBlock::new(vec![], Some(AirValueId(0)), make_span()),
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
    assert!(
        result.is_err(),
        "transform should reject primal with empty body"
    );
}

// ── Fail-closed branch rejection (D-PRP-003) ───────────────────────────

/// Build a `TypeTable` with tensor<f32, [5]> and scalar tensor<f32, []>
/// types plus the support types the transform needs.
fn setup_tensor_and_scalar() -> (TypeTable, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![tensor_ty, tensor_ty]);
    (types, tensor_ty, scalar_ty)
}

/// A two-tensor-param primal whose body contains the given control-flow
/// binding, terminated by a Mean so the result is a valid `TensorOp`.
fn make_control_flow_primal(
    tensor_ty: TypeId,
    scalar_ty: TypeId,
    control_binding: AirBinding,
) -> AirFunction {
    let control_value = control_binding.value;
    let terminal_value = AirValueId(control_value.0 + 100);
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
                control_binding,
                AirBinding {
                    value: terminal_value,
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![control_value],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(terminal_value),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    }
}

/// Assert that the transform rejected the primal with the fail-closed
/// branch-condition diagnostic carrying the offending binding's span.
fn assert_unresolved_branch_rejected(
    result: Result<AirFunction, Vec<ReverseAdError>>,
    expected_span: Span,
) {
    assert!(
        result.is_err(),
        "transform should reject an unresolvable branch condition"
    );
    let errors = result.unwrap_err();
    let branch_err = errors.iter().find(|e| {
        matches!(
            e,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_unresolved_branch_condition",
                ..
            }
        )
    });
    assert!(
        branch_err.is_some(),
        "expected ExpressionUnsupported with reverse_ad_unresolved_branch_condition, got: {errors:?}"
    );
    match branch_err.unwrap() {
        ReverseAdError::ExpressionUnsupported { issue, span, .. } => {
            assert_eq!(*issue, "reverse_ad_unresolved_branch_condition");
            assert_eq!(
                *span, expected_span,
                "error span should be the offending If/Match binding's span"
            );
        }
        _ => unreachable!(),
    }
}

#[test]
fn test_transform_rejects_unresolved_if_condition() {
    // An If whose cond is a parameter value (not a top-level Bool literal
    // binding). The transform cannot discharge which branch executed, so it
    // must reject fail-closed instead of guessing the then-branch.
    let (types, tensor_ty, scalar_ty) = setup_tensor_and_scalar();
    let specific_span = Span::new(100, 200);
    let primal = make_control_flow_primal(
        tensor_ty,
        scalar_ty,
        AirBinding {
            value: AirValueId(2),
            expr: AirExpr::If {
                cond: AirValueId(0), // param value: not a Bool literal binding
                then_block: Box::new(AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(3),
                        expr: AirExpr::TensorOp {
                            op: AirTensorOp::Add,
                            args: vec![AirValueId(0), AirValueId(1)],
                        },
                        ty: tensor_ty,
                        span: make_span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(3)),
                    make_span(),
                )),
                else_block: Some(Box::new(AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(4),
                        expr: AirExpr::TensorOp {
                            op: AirTensorOp::Mul,
                            args: vec![AirValueId(0), AirValueId(1)],
                        },
                        ty: tensor_ty,
                        span: make_span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(4)),
                    make_span(),
                ))),
            },
            ty: tensor_ty,
            span: specific_span,
            role: AirOriginRole::Primal,
        },
    );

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
    assert_unresolved_branch_rejected(result, specific_span);
}

#[test]
fn test_transform_rejects_unresolved_match_scrutinee() {
    // A Match whose scrutinee is a parameter value (not a top-level Int
    // literal binding). Arm selection cannot be discharged at transform
    // time, so the transform must reject fail-closed instead of falling
    // back to the first arm's result.
    let (types, tensor_ty, scalar_ty) = setup_tensor_and_scalar();
    let specific_span = Span::new(200, 300);
    let primal = make_control_flow_primal(
        tensor_ty,
        scalar_ty,
        AirBinding {
            value: AirValueId(2),
            expr: AirExpr::Match {
                scrutinees: vec![AirValueId(0)], // param value: not an Int literal
                arms: vec![
                    AirMatchArm {
                        patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                        body: AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(3),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Add,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(3)),
                            make_span(),
                        ),
                        span: make_span(),
                    },
                    AirMatchArm {
                        patterns: vec![AirPattern::Wildcard],
                        body: AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(4),
                                expr: AirExpr::TensorOp {
                                    op: AirTensorOp::Mul,
                                    args: vec![AirValueId(0), AirValueId(1)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(4)),
                            make_span(),
                        ),
                        span: make_span(),
                    },
                ],
            },
            ty: tensor_ty,
            span: specific_span,
            role: AirOriginRole::Primal,
        },
    );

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
    assert_unresolved_branch_rejected(result, specific_span);
}
