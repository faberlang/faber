//! Core transform mechanics tests for `reverse_ad`.
//!
//! Sections: validation gate tests, a dispatch-authority AD-support pin,
//! forward replay tests, and full transform structural correctness tests.

use super::*;
use crate::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirMatchArm,
    AirNameAllocator, AirOriginRole, AirParam, AirPattern, AirStructField, AirTensorOp, AirValueId,
    IndexedScatterPolicy,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{
    IndexExpr, Primitive, Type, TypeId, TypeTable,
    record_projection::{RecordLeafSchema, RecordProjection},
};

use crate::test_support::{
    dummy_def_id, dummy_symbol, make_mvp_primal, make_span, setup_scalar, setup_tensor,
};

// ── Validation gate tests ───────────────────────────────────────────────

#[test]
fn test_validate_rejects_if() {
    // Control flow (If) is now ADMITTED by validate_primal (Stage G.1).
    // This test now verifies that Call is still rejected (Stage H territory).
    let (types, tensor_ty) = setup_tensor();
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
    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "expected validation to reject Call expression"
    );
}

#[test]
fn test_validate_rejects_match() {
    // Control flow (Match) is now ADMITTED by validate_primal (Stage G.1).
    // This test now verifies that Call is still rejected (Stage H territory).
    let (types, tensor_ty) = setup_tensor();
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
    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "expected validation to reject Call expression"
    );
}

#[test]
fn test_validate_rejects_block() {
    // Control flow (Block) is now ADMITTED by validate_primal (Stage G.1).
    // This test now verifies that Call is still rejected (Stage H territory).
    let (types, tensor_ty) = setup_tensor();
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
    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "expected validation to reject Call expression"
    );
}

#[test]
fn test_validate_rejects_call() {
    let (types, tensor_ty) = setup_tensor();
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
    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "expected validation to reject Call expression"
    );
}

#[test]
fn test_validate_rejects_unsupported_op() {
    let (types, tensor_ty) = setup_tensor();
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
                    op: AirTensorOp::Fill,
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
    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "expected validation to reject Fill (permanently rejected — intermediate-only, never user-facing)"
    );
}

#[test]
fn test_validate_accepts_add_mul_mean() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_ok(),
        "expected Add+Mul+Mean primal to pass validation, got: {result:?}"
    );
}

// ── Nested control-flow bodies reach the per-op gate ────────────────────

/// Control-flow body that binds `dead` (value `base`, never read) beside a
/// live `Neg(x)` result (`base + 1`), keeping `dead` off the gradient path.
fn body_with_dead_binding(base: u32, dead: AirExpr, ty: TypeId) -> AirBlock {
    AirBlock::new(
        vec![
            AirBinding {
                value: AirValueId(base),
                expr: dead,
                ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(base + 1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Neg,
                    args: vec![AirValueId(0)],
                },
                ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        Some(AirValueId(base + 1)),
        make_span(),
    )
}

/// `media(<container>)` over one tensor param: a1 is the resolvable `true`
/// condition, a2 the resolvable `0` scrutinee, a3 the container, a4 its mean.
fn primal_around_container(
    container: AirExpr,
    tensor_ty: TypeId,
    scalar_ty: TypeId,
) -> AirFunction {
    let literal = |value: u32, lit: AirLiteral| AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Literal(lit),
        ty: TypeId(u32::MAX),
        span: make_span(),
        role: AirOriginRole::Primal,
    };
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
                literal(1, AirLiteral::Bool(true)),
                literal(2, AirLiteral::Int(0)),
                AirBinding {
                    value: AirValueId(3),
                    expr: container,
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

#[test]
fn test_validate_rejects_match_without_matching_arm() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let primal = primal_around_container(
        AirExpr::Match {
            scrutinees: vec![AirValueId(2)],
            arms: vec![AirMatchArm {
                patterns: vec![AirPattern::Literal(AirLiteral::Int(1))],
                body: AirBlock::new(
                    vec![AirBinding {
                        value: AirValueId(10),
                        expr: AirExpr::Copy(AirValueId(0)),
                        ty: tensor_ty,
                        span: make_span(),
                        role: AirOriginRole::Primal,
                    }],
                    Some(AirValueId(10)),
                    make_span(),
                ),
                span: make_span(),
            }],
        },
        tensor_ty,
        scalar_ty,
    );

    let errors = validate_primal(&primal, &types, None, true).unwrap_err();
    assert!(errors.iter().any(|error| matches!(
        error,
        ReverseAdError::ExpressionUnsupported {
            issue: "reverse_ad_unresolved_branch_condition",
            message,
            ..
        } if message.contains("no arm that matches")
    )));
}

#[test]
fn test_validate_rejects_unsupported_op_nested_in_control_flow() {
    // The top-level gate rejects every op without a VJP rule, on or off the
    // gradient path (`test_validate_rejects_unsupported_op`). A nested op
    // meets the same gate: replay inlines every branch body, selected or not.
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let dead_unsupported = || AirExpr::TensorOp {
        op: AirTensorOp::LogSumExpVjp { axis: 0 },
        args: vec![AirValueId(0), AirValueId(0)],
    };
    let dead_neg = || AirExpr::TensorOp {
        op: AirTensorOp::Neg,
        args: vec![AirValueId(0)],
    };
    let cases = [
        (
            "Block",
            AirExpr::Block(Box::new(body_with_dead_binding(
                10,
                dead_unsupported(),
                tensor_ty,
            ))),
        ),
        (
            "If then-branch",
            AirExpr::If {
                cond: AirValueId(1),
                then_block: Box::new(body_with_dead_binding(10, dead_unsupported(), tensor_ty)),
                else_block: None,
            },
        ),
        (
            "If else-branch",
            AirExpr::If {
                cond: AirValueId(1),
                then_block: Box::new(body_with_dead_binding(10, dead_neg(), tensor_ty)),
                else_block: Some(Box::new(body_with_dead_binding(
                    20,
                    dead_unsupported(),
                    tensor_ty,
                ))),
            },
        ),
        (
            "Match arm",
            AirExpr::Match {
                scrutinees: vec![AirValueId(2)],
                arms: vec![AirMatchArm {
                    patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                    body: body_with_dead_binding(10, dead_unsupported(), tensor_ty),
                    span: make_span(),
                }],
            },
        ),
    ];
    for (label, container) in cases {
        let primal = primal_around_container(container, tensor_ty, scalar_ty);
        let Err(errors) = validate_primal(&primal, &types, None, true) else {
            panic!("{label}: nested LogSumExpVjp must be rejected like a top-level LogSumExpVjp");
        };
        assert!(
            errors.iter().any(|e| matches!(
                e,
                ReverseAdError::OperationUnsupported {
                    op: AirTensorOp::LogSumExpVjp { axis: 0 },
                    issue: "reverse_ad_unsupported_op",
                    ..
                }
            )),
            "{label}: expected reverse_ad_unsupported_op for LogSumExpVjp, got {errors:?}"
        );
    }
}

/// Rank-2 indexed-op primal: `media(op)` where `op` is `Gather [a0, ids]`
/// (a0 a `[3,2]` table) or `ScatterAdd [ids, a0]` (a0 `[2,2]` updates). With
/// `literal_ids` the id array is declared in the same block as the op;
/// without it the ids are a param (a1) the contract cannot resolve. `nested`
/// puts the op, and its literal ids, inside the then-body of an `If` with a
/// literal condition.
fn indexed_op_primal(
    op: AirTensorOp,
    nested: bool,
    literal_ids: Option<&[i64]>,
) -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let id_scalar_ty = types.primitive(Primitive::Int);
    let ids_ty = types.array(id_scalar_ty);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let rows_shape = types.intern_index(IndexExpr::Tuple(vec![dim3, dim2]));
    let picked_shape = types.intern_index(IndexExpr::Tuple(vec![dim2, dim2]));
    let rows_ty = types.tensor_with_shape(value_ty, rows_shape);
    let picked_ty = types.tensor_with_shape(value_ty, picked_shape);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(value_ty, scalar_shape);
    types.unit();

    let (operand_ty, result_ty) = match op {
        AirTensorOp::Gather | AirTensorOp::IndexedGather { .. } => (rows_ty, picked_ty),
        _ => (picked_ty, rows_ty),
    };
    let mut params = vec![AirParam {
        value: AirValueId(0),
        source: dummy_def_id(),
        name: Some(Symbol(0)),
        ty: operand_ty,
        mode: radix_hir::HirParamMode::Owned,
        span: make_span(),
    }];
    let mut op_body = Vec::new();
    let ids_value = if let Some(ids) = literal_ids {
        let elements: Vec<AirValueId> = (0..ids.len()).map(|i| AirValueId(20 + i as u32)).collect();
        for (&element, &id) in elements.iter().zip(ids) {
            op_body.push(AirBinding {
                value: element,
                expr: AirExpr::Literal(AirLiteral::Int(id)),
                ty: id_scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            });
        }
        op_body.push(AirBinding {
            value: AirValueId(30),
            expr: AirExpr::Array(elements),
            ty: ids_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
        AirValueId(30)
    } else {
        params.push(AirParam {
            value: AirValueId(1),
            source: dummy_def_id(),
            name: Some(Symbol(1)),
            ty: ids_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        });
        AirValueId(1)
    };
    let args = match op {
        AirTensorOp::Gather | AirTensorOp::IndexedGather { .. } => {
            vec![AirValueId(0), ids_value]
        }
        _ => vec![ids_value, AirValueId(0)],
    };
    op_body.push(AirBinding {
        value: AirValueId(10),
        expr: AirExpr::TensorOp { op, args },
        ty: result_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    });

    let mut bindings = Vec::new();
    let op_value = if nested {
        bindings.push(AirBinding {
            value: AirValueId(2),
            expr: AirExpr::Literal(AirLiteral::Bool(true)),
            ty: TypeId(u32::MAX),
            span: make_span(),
            role: AirOriginRole::Primal,
        });
        bindings.push(AirBinding {
            value: AirValueId(3),
            expr: AirExpr::If {
                cond: AirValueId(2),
                then_block: Box::new(AirBlock::new(op_body, Some(AirValueId(10)), make_span())),
                else_block: None,
            },
            ty: result_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
        AirValueId(3)
    } else {
        bindings.extend(op_body);
        AirValueId(10)
    };
    bindings.push(AirBinding {
        value: AirValueId(11),
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args: vec![op_value],
        },
        ty: scalar_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    });
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params,
        body: AirBlock::new(bindings, Some(AirValueId(11)), make_span()),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}

#[test]
fn test_validate_rejects_nested_indexed_op_with_non_literal_ids() {
    // The literal-ID contract is a structural fact the VJP rule relies on
    // (the rule reuses the ids operand verbatim). A nested Gather/ScatterAdd
    // with param ids must fail closed exactly like the top-level form.
    for (op, issue) in [
        (AirTensorOp::Gather, "reverse_ad_gather_contract"),
        (AirTensorOp::ScatterAdd, "reverse_ad_scatter_add_contract"),
    ] {
        for nested in [false, true] {
            let (types, primal) = indexed_op_primal(op, nested, None);
            let Err(errors) = validate_primal(&primal, &types, None, true) else {
                panic!("{op:?} nested={nested}: non-literal ids must be rejected");
            };
            assert!(
                errors.iter().any(|e| matches!(
                    e,
                    ReverseAdError::ExpressionUnsupported { issue: got, .. } if *got == issue
                )),
                "{op:?} nested={nested}: expected {issue}, got {errors:?}"
            );
        }
    }
}

#[test]
fn test_validate_accepts_nested_indexed_op_with_block_local_literal_ids() {
    // Guard for the nested contract check: ids declared inside the branch
    // body resolve against the replayed (flattened) bindings, so a valid
    // nested op is not rejected for living off the top level.
    for op in [AirTensorOp::Gather, AirTensorOp::ScatterAdd] {
        for nested in [false, true] {
            let (types, primal) = indexed_op_primal(op, nested, Some(&[0, 2]));
            let result = validate_primal(&primal, &types, None, true);
            assert!(
                result.is_ok(),
                "{op:?} nested={nested}: literal ids must be admitted, got {result:?}"
            );
        }
    }
}

// ── Dispatch-authority AD-support pin ───────────────────────────────────

/// design note: the derived allowlist (`reverse_ad_op_supported`) mirrors the
/// dispatch authority's rule set exactly. All 45 primal/reduction ops (including
/// `Max`, `Min`, `Fill`, `BatchedAttention`, and `IndexedScatter` for `Sum`,
/// `Product`, `Max`, `Min`) resolve supported; backward-only ops (`LogSumExpVjp`,
/// `CrossEntropyIntegerVjp`) and `IndexedScatter::Overwrite` remain named
/// declines.
#[test]
fn test_reverse_ad_op_support_pins_the_dispatch_authority() {
    let supported = [
        AirTensorOp::Add,
        AirTensorOp::Sub,
        AirTensorOp::Mul,
        AirTensorOp::Div,
        AirTensorOp::Neg,
        AirTensorOp::Sum,
        AirTensorOp::Mean,
        AirTensorOp::Max,
        AirTensorOp::Min,
        AirTensorOp::MatMul,
        AirTensorOp::Transpose,
        AirTensorOp::Fill,
        AirTensorOp::Reshape,
        AirTensorOp::Expand,
        AirTensorOp::Exp,
        AirTensorOp::Log,
        AirTensorOp::Relu,
        AirTensorOp::Sqrt,
        AirTensorOp::Gelu,
        AirTensorOp::Tanh,
        AirTensorOp::Softmax,
        AirTensorOp::LayerNorm {
            axis: 0,
            epsilon_bits: 0,
            has_gamma: false,
            has_beta: false,
        },
        AirTensorOp::SumAxis { axis: 0 },
        AirTensorOp::CrossEntropy,
        AirTensorOp::RmsNorm {
            axis: 0,
            epsilon_bits: None,
        },
        AirTensorOp::Rope { pos: 0, dim: 2 },
        AirTensorOp::BatchedAttention {
            policy: radix_types::BuiltinAttentionPolicy::Causal,
            kv_heads: 1,
            q_per_kv: 1,
            seq: 2,
            head_dim: 4,
            hidden: 4,
        },
        AirTensorOp::BatchedAttention {
            policy: radix_types::BuiltinAttentionPolicy::Full,
            kv_heads: 1,
            q_per_kv: 1,
            seq: 2,
            head_dim: 4,
            hidden: 4,
        },
        AirTensorOp::Gather,
        AirTensorOp::ScatterAdd,
        AirTensorOp::IndexedGather { axis: 0 },
        AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Sum,
        },
        AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Product,
        },
        AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Max,
        },
        AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Min,
        },
        AirTensorOp::Scan { combine: DefId(7) },
    ];
    for op in supported {
        assert!(
            reverse_ad_op_supported(op),
            "{op:?} carries a dispatch rule and must resolve supported"
        );
    }
    for op in [
        AirTensorOp::LogSumExpVjp { axis: 0 },
        AirTensorOp::CrossEntropyIntegerVjp,
        AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Overwrite,
        },
    ] {
        assert!(
            !reverse_ad_op_supported(op),
            "{op:?} has no established rule and must stay a named decline"
        );
    }
}

// ── Static-axis indexed ops ───────────────────────────────────────

/// Dedicated primal for the static-axis indexed family: `media(op)` where op
/// is `IndexedGather{axis} [source, ids]` (source `[sd0, sd1]`, ids a rank-one
/// `tensor<i32, [count]>`) or `IndexedScatter{axis, Sum} [destination, ids, updates]` into
/// an explicit `[rd0, rd1]` destination. Literal ids declared beside the
/// op; the id carrier is the ruled rank-one i32 tensor.
fn indexed_axis_primal(
    op: AirTensorOp,
    source_dims: [u64; 2],
    indexed_dims: [u64; 2],
    result_dims: [u64; 2],
    gather: bool,
) -> (TypeTable, AirFunction) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let id_scalar_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let id_count = types.intern_index(IndexExpr::Literal(2));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![id_count]));
    let ids_ty = types.tensor_with_shape(id_scalar_ty, ids_shape);
    let shape = |t: &mut TypeTable, dims: [u64; 2]| {
        let d0 = t.intern_index(IndexExpr::Literal(dims[0]));
        let d1 = t.intern_index(IndexExpr::Literal(dims[1]));
        t.intern_index(IndexExpr::Tuple(vec![d0, d1]))
    };
    let source_shape = shape(&mut types, source_dims);
    let source_ty = types.tensor_with_shape(value_ty, source_shape);
    let indexed_shape = shape(&mut types, indexed_dims);
    let indexed_ty = types.tensor_with_shape(value_ty, indexed_shape);
    let result_shape = shape(&mut types, result_dims);
    let result_ty = types.tensor_with_shape(value_ty, result_shape);
    types.unit();

    let operand_ty = if gather { source_ty } else { indexed_ty };
    types.tuple(if gather {
        vec![operand_ty]
    } else {
        vec![operand_ty, result_ty]
    });
    let mut op_body = Vec::new();
    let elements: Vec<AirValueId> = (0..2).map(|i| AirValueId(20 + i)).collect();
    for &element in &elements {
        op_body.push(AirBinding {
            value: element,
            expr: AirExpr::Literal(AirLiteral::Int(0)),
            ty: id_scalar_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
    }
    op_body.push(AirBinding {
        value: AirValueId(30),
        expr: AirExpr::Array(elements),
        ty: ids_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    });
    let ids_value = AirValueId(30);
    let args = if gather {
        vec![AirValueId(0), ids_value]
    } else {
        vec![AirValueId(1), ids_value, AirValueId(0)]
    };
    op_body.push(AirBinding {
        value: AirValueId(10),
        expr: AirExpr::TensorOp { op, args },
        ty: result_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    });
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: {
            let mut params = vec![AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: operand_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            }];
            if !gather {
                params.push(AirParam {
                    value: AirValueId(1),
                    source: dummy_def_id(),
                    name: Some(Symbol(1)),
                    ty: result_ty,
                    mode: radix_hir::HirParamMode::Owned,
                    span: make_span(),
                });
            }
            params
        },
        body: AirBlock::new(op_body, Some(AirValueId(10)), make_span()),
        return_ty: result_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal)
}

#[test]
fn test_indexed_gather_vjp_is_same_axis_scatter_sum() {
    // `IndexedGather{axis:0}` over a [3,2] source with two i32 tensor ids has
    // result [2,2]; its VJP is `IndexedScatter<via sum>{axis:0}` over an
    // explicit zero-filled [3,2] destination with canonical args [destination, ids, cot].
    let (types, primal) = indexed_axis_primal(
        AirTensorOp::IndexedGather { axis: 0 },
        [3, 2],
        [2, 2],
        [2, 2],
        true,
    );
    validate_primal(&primal, &types, None, true)
        .expect("indexed_gather with a valid axis contract must validate");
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
    .expect("indexed_gather must transform");
    let scatter = companion
        .body
        .bindings
        .iter()
        .find(|binding| {
            matches!(
                &binding.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::IndexedScatter {
                        axis: 0,
                        policy: IndexedScatterPolicy::Sum,
                    },
                    ..
                }
            )
        })
        .expect("the gather VJP must be a same-axis scatter sum");
    let AirExpr::TensorOp { args, .. } = &scatter.expr else {
        unreachable!("selected IndexedScatter binding")
    };
    assert_eq!(
        args.len(),
        3,
        "canonical args [destination, ids, cotangent]"
    );
    assert!(companion.body.bindings.iter().any(|b| b.value == args[0]
        && matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        )));
    assert_eq!(
        scatter.ty, companion.params[0].ty,
        "zero destination = source shape"
    );
}

#[test]
fn test_indexed_scatter_vjp_is_same_axis_gather() {
    // `IndexedScatter{axis:0}` with updates [2,2] into [3,2] validates; its
    // updates cotangent is `IndexedGather{axis:0}` with args [cot, ids].
    let (types, primal) = indexed_axis_primal(
        AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Sum,
        },
        [3, 2],
        [2, 2],
        [3, 2],
        false,
    );
    validate_primal(&primal, &types, None, true)
        .expect("indexed_scatter with a valid axis contract must validate");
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
    .expect("indexed_scatter must transform");
    assert!(companion.body.bindings.iter().any(|binding| matches!(
        &binding.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::IndexedGather { axis: 0 },
            args,
        } if args.len() == 2
    )));
}

#[test]
fn test_indexed_gather_rejects_axis_result_shape_mismatch() {
    // Axis 1 on a [3,2] source with two ids needs a [3,2] result; the [2,2]
    // binding violates the contract and must fail closed by issue.
    let (types, primal) = indexed_axis_primal(
        AirTensorOp::IndexedGather { axis: 1 },
        [3, 2],
        [2, 2],
        [2, 2],
        true,
    );
    let Err(errors) = validate_primal(&primal, &types, None, true) else {
        panic!("an axis/shape contract violation must be rejected");
    };
    assert!(errors.iter().any(|e| matches!(
        e,
        ReverseAdError::ExpressionUnsupported {
            message,
            issue: "reverse_ad_gather_contract",
            ..
        } if message.contains("indexed tensor shape must be")
    )));
}

#[test]
fn test_indexed_gather_axis_one_and_scatter_policy_refusal() {
    let (types, primal) = indexed_axis_primal(
        AirTensorOp::IndexedGather { axis: 1 },
        [2, 3],
        [2, 2],
        [2, 2],
        true,
    );
    let companion = transform_reverse_ad(
        &primal,
        &mut AirNameAllocator::new(),
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("axis one gather");
    assert!(companion.body.bindings.iter().any(|b| matches!(
        b.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::IndexedScatter {
                axis: 1,
                policy: IndexedScatterPolicy::Sum
            },
            ..
        }
    )));
    for policy in [
        IndexedScatterPolicy::Product,
        IndexedScatterPolicy::Max,
        IndexedScatterPolicy::Min,
    ] {
        let (types, primal) = indexed_axis_primal(
            AirTensorOp::IndexedScatter { axis: 0, policy },
            [3, 2],
            [2, 2],
            [3, 2],
            false,
        );
        assert!(
            validate_primal(&primal, &types, None, true).is_ok(),
            "{policy:?} has an established commutative scatter VJP and must validate"
        );
    }
    let (types, primal) = indexed_axis_primal(
        AirTensorOp::IndexedScatter {
            axis: 0,
            policy: IndexedScatterPolicy::Overwrite,
        },
        [3, 2],
        [2, 2],
        [3, 2],
        false,
    );
    assert!(
        validate_primal(&primal, &types, None, true).is_err(),
        "Overwrite duplicate write ordering is unestablished and must fail closed"
    );
}

// ── Forward replay tests ────────────────────────────────────────────────

#[test]
fn test_replay_identity_remap() {
    let mut names = AirNameAllocator::new();
    let param_remap: FxHashMap<AirValueId, AirValueId> = [
        (AirValueId(0), AirValueId(0)),
        (AirValueId(1), AirValueId(1)),
    ]
    .into_iter()
    .collect();
    let (_, remap) = replay_forward(
        &AirBlock::new(vec![], None, make_span()),
        &mut names,
        &param_remap,
        &FxHashMap::default(),
    )
    .expect("replay");
    assert_eq!(remap.get(&AirValueId(0)), Some(&AirValueId(0)));
    assert_eq!(remap.get(&AirValueId(1)), Some(&AirValueId(1)));
}

#[test]
fn test_replay_rejects_unresolved_if_condition() {
    let mut names = AirNameAllocator::new();
    let binding = AirBinding {
        value: AirValueId(2),
        expr: AirExpr::If {
            cond: AirValueId(1),
            then_block: Box::new(AirBlock::new(vec![], None, make_span())),
            else_block: None,
        },
        ty: TypeId(0),
        span: make_span(),
        role: AirOriginRole::Primal,
    };
    let block = AirBlock::new(vec![binding], None, make_span());
    let error = replay_forward(
        &block,
        &mut names,
        &FxHashMap::default(),
        &FxHashMap::default(),
    )
    .expect_err("unresolved conditions must not select the then branch");
    assert!(matches!(
        &error[0],
        ReverseAdError::ExpressionUnsupported {
            issue: "reverse_ad_replay_invariant",
            ..
        }
    ));
}

#[test]
fn test_replay_rejects_unresolved_match_scrutinee() {
    let mut names = AirNameAllocator::new();
    let binding = AirBinding {
        value: AirValueId(2),
        expr: AirExpr::Match {
            scrutinees: vec![AirValueId(1)],
            arms: vec![],
        },
        ty: TypeId(0),
        span: make_span(),
        role: AirOriginRole::Primal,
    };
    let block = AirBlock::new(vec![binding], None, make_span());
    let error = replay_forward(
        &block,
        &mut names,
        &FxHashMap::default(),
        &FxHashMap::default(),
    )
    .expect_err("unresolved scrutinees must not select a fallback arm");
    assert!(matches!(
        &error[0],
        ReverseAdError::ExpressionUnsupported {
            issue: "reverse_ad_replay_invariant",
            ..
        }
    ));
}

#[test]
fn test_replay_remaps_intermediates() {
    let mut names = AirNameAllocator::new();
    let (_, tensor_ty) = setup_tensor();

    let block = AirBlock::new(
        vec![AirBinding {
            value: AirValueId(2),
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Add,
                args: vec![AirValueId(0), AirValueId(1)],
            },
            ty: tensor_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        }],
        Some(AirValueId(2)),
        make_span(),
    );

    let param_remap: FxHashMap<AirValueId, AirValueId> = [
        (AirValueId(0), AirValueId(0)),
        (AirValueId(1), AirValueId(1)),
    ]
    .into_iter()
    .collect();
    let (replayed, remap) =
        replay_forward(&block, &mut names, &param_remap, &FxHashMap::default()).expect("replay");

    assert_eq!(replayed.len(), 1);
    assert!(remap.contains_key(&AirValueId(2)));
    let new_v = remap[&AirValueId(2)];
    assert_ne!(
        new_v,
        AirValueId(2),
        "intermediate value should be remapped"
    );
    match &replayed[0].expr {
        AirExpr::TensorOp {
            op: AirTensorOp::Add,
            args,
        } => {
            assert_eq!(args[0], AirValueId(0));
            assert_eq!(args[1], AirValueId(1));
        }
        _ => panic!("expected replayed Add"),
    }
}

// ── Full transform tests ────────────────────────────────────────────────

#[test]
fn test_transform_mvp_media_add_mul() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let primal = make_mvp_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed for MVP primal");

    // Check companion signature: x, b, residual, upstream.
    assert_eq!(
        companion.params.len(),
        4,
        "companion should have 4 params: x, b, residual, upstream"
    );

    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );
    assert_eq!(
        companion.params[1].value,
        AirValueId(1),
        "second param should be b"
    );

    assert!(matches!(
        types.get(companion.params[2].ty),
        Type::Primitive(Primitive::None)
    ));

    // Check return type is a Type::Tuple.
    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(_)),
        "return type should be Tuple, got {return_ty:?}"
    );
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements (grad_x, grad_b)"
        );
    }

    // Check result binding is a Tuple.
    let result_binding = companion
        .body
        .bindings
        .last()
        .expect("companion should have result binding");
    assert!(
        matches!(result_binding.expr, AirExpr::Tuple(_)),
        "result should be Tuple"
    );

    // Verify companion body has replay + VJP + result bindings.
    assert!(
        companion.body.bindings.len() >= 4,
        "companion should have at least replay + VJP + result bindings"
    );
}

#[test]
fn generated_vjp_bindings_carry_primal_fn_and_bind_handles() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let primal_binding_ids: handroll::FxHashSet<AirValueId> =
        primal.body.bindings.iter().map(|b| b.value).collect();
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
    .expect("MVP primal transforms");

    let vjp_bindings: Vec<_> = companion
        .body
        .bindings
        .iter()
        .filter(|binding| binding.role.is_vjp())
        .collect();
    assert!(
        !vjp_bindings.is_empty(),
        "generated companion must stamp Vjp origins on cotangent bindings"
    );

    let program = crate::AirProgram {
        functions: vec![primal.clone(), companion.clone()],
    };
    for binding in &vjp_bindings {
        let AirOriginRole::Vjp {
            primal_fn,
            primal_bind,
        } = binding.role
        else {
            unreachable!("filtered is_vjp");
        };
        assert_eq!(
            primal_fn, primal.id,
            "vjp primal_fn must be the primal AirFunctionId, not a name/span guess"
        );
        assert!(
            primal_binding_ids.contains(&primal_bind),
            "vjp primal_bind {primal_bind:?} must name a primal body binding"
        );
        let resolved = crate::resolve_vjp_origin(&program, binding.role).unwrap_or_else(|| {
            panic!(
                "every Vjp origin must resolve by handles alone; dangling role {:?}",
                binding.role
            )
        });
        assert_eq!(resolved.0.id, primal.id);
        assert_eq!(resolved.1, primal_bind);
    }

    // Replayed forward bindings keep their forward roles (not Vjp).
    let replayed_forward = companion.body.bindings.iter().filter(|binding| {
        matches!(
            binding.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Add | AirTensorOp::Mul | AirTensorOp::Mean,
                ..
            }
        ) && binding.role.is_primal()
    });
    assert!(
        replayed_forward.count() >= 3,
        "replayed Add/Mul/Mean bindings keep primal roles"
    );
}

#[test]
fn cumulata_combine_vjp_origins_resolve_against_combine_function() {
    use crate::reverse_ad::{CalleeCompanionInfo, transform_reverse_ad_with_combines};

    const COMBINE: DefId = DefId(0x4000_0007);
    // Scan init/combine element type must be a primitive float — a rank-0
    // tensor init fails closed to the reduce companion (ARC-6).
    let (mut types, tensor_ty) = setup_tensor();
    let f32_id = types.primitive(Primitive::Float);
    let scalar_shape = types.rank0_shape();
    let loss_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.tuple(vec![tensor_ty]);

    let combine = AirFunction {
        id: AirFunctionId(COMBINE.0),
        source: COMBINE,
        name: Symbol(19),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(70),
                name: Some(Symbol(1)),
                ty: f32_id,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(71),
                name: Some(Symbol(2)),
                ty: f32_id,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        // Mul (not Add): the Mul VJP must emit intermediate cotangent bindings
        // so combine-scoped Vjp origins are observable on the companion body.
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Binary {
                    op: AirBinOp::Mul,
                    lhs: AirValueId(0),
                    rhs: AirValueId(1),
                },
                ty: f32_id,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: f32_id,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let combine_binding_ids: handroll::FxHashSet<AirValueId> =
        combine.body.bindings.iter().map(|b| b.value).collect();

    let driver = DefId(9);
    let primal = AirFunction {
        id: AirFunctionId(driver.0),
        source: driver,
        name: Symbol(9),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(90),
            name: Some(Symbol(3)),
            ty: tensor_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Literal(AirLiteral::Float(0.0)),
                    ty: f32_id,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Scan { combine: COMBINE },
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
                    ty: loss_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(3)),
            make_span(),
        ),
        return_ty: loss_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let primal_binding_ids: handroll::FxHashSet<AirValueId> =
        primal.body.bindings.iter().map(|b| b.value).collect();

    let callee_companions = FxHashMap::from_iter([(
        COMBINE,
        CalleeCompanionInfo {
            companion_def_id: DefId(0x8000_0007),
            func_sig_ret: TypeId(0),
            param_count: 0,
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    )]);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &callee_companions,
        &FxHashMap::from_iter([(COMBINE, &combine)]),
    )
    .expect("cumulata scan driver transforms");

    let program = crate::AirProgram {
        functions: vec![primal.clone(), combine.clone(), companion.clone()],
    };
    let mut saw_combine_vjp = false;
    let mut saw_driver_vjp = false;
    for binding in &companion.body.bindings {
        if !binding.role.is_vjp() {
            continue;
        }
        let AirOriginRole::Vjp {
            primal_fn,
            primal_bind,
        } = binding.role
        else {
            unreachable!("filtered is_vjp");
        };
        let resolved = crate::resolve_vjp_origin(&program, binding.role).unwrap_or_else(|| {
            panic!(
                "cumulata Vjp origin must resolve; dangling {:?}",
                binding.role
            )
        });
        if primal_fn == combine.id {
            saw_combine_vjp = true;
            assert!(
                combine_binding_ids.contains(&primal_bind),
                "combine Vjp must name a combine body binding, got {primal_bind:?}"
            );
            assert_eq!(resolved.0.id, combine.id);
        } else {
            saw_driver_vjp = true;
            assert_eq!(primal_fn, primal.id);
            assert!(
                primal_binding_ids.contains(&primal_bind),
                "driver Vjp must name a driver body binding, got {primal_bind:?}"
            );
            assert_eq!(resolved.0.id, primal.id);
        }
    }
    assert!(
        saw_combine_vjp,
        "combine-body cotangents must stamp Vjp against the combine function"
    );
    assert!(
        saw_driver_vjp,
        "driver-body cotangents must stamp Vjp against the scan driver"
    );
}

#[test]
fn test_companion_passes_air_validation() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let primal = make_mvp_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed");

    let program = crate::AirProgram {
        functions: vec![companion],
    };
    crate::validate_program(&program).expect("companion should pass AIR validation");
}

/// A mixed tensor and scalar primal generates a companion that forwards every
/// primal parameter — tensor and scalar alike — before the empty residual
/// and the upstream cotangent, while the result tuple still carries one slot
/// per tensor-typed param only. The layout is the shared companion-ABI
/// description (`radix_types::companion_abi`), the same one the semantic
/// companion-signature pass reads.
#[test]
fn mixed_primal_companion_forwards_every_primal_param() {
    let (mut types, tensor_ty) = setup_tensor();
    let float_ty = types.primitive(Primitive::Float);
    let gradient_tuple_ty = types.tuple(vec![tensor_ty]);

    // Primal: scaled(x, k) = x * k — one Mul tensor op against the scalar.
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
                ty: float_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![AirValueId(0), AirValueId(1)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_ty,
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
    .expect("mixed-primal transform should succeed");

    // Param layout: x, k, residual, upstream (tensor).
    let param_tys: Vec<TypeId> = companion.params.iter().map(|p| p.ty).collect();
    assert_eq!(
        param_tys,
        vec![
            tensor_ty,
            float_ty,
            types.primitive(Primitive::None),
            tensor_ty
        ],
        "the companion must forward every primal param before residual and upstream"
    );

    // The result tuple carries the tensor gradient slot only.
    assert_eq!(companion.return_ty, gradient_tuple_ty);

    // And the generated AIR validates.
    let program = crate::AirProgram {
        functions: vec![companion],
    };
    crate::validate_program(&program).expect("companion should pass AIR validation");
}

#[test]
fn test_transform_rejects_call_in_primal() {
    // Call is still rejected (Stage H territory).
    let (types, tensor_ty) = setup_tensor();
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
    assert!(result.is_err(), "transform should reject Call in primal");
}

#[test]
fn test_validate_rejects_call_in_branch_body() {
    // validate_primal should recurse into Block/If/Match branch bodies
    // and reject nested Call (Stage H territory).
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // If with Call in then-branch body.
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
                    expr: AirExpr::Literal(AirLiteral::Bool(true)),
                    ty: TypeId(u32::MAX),
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::If {
                        cond: AirValueId(1),
                        then_block: Box::new(AirBlock::new(
                            vec![AirBinding {
                                value: AirValueId(3),
                                expr: AirExpr::Call {
                                    callee: dummy_def_id(),
                                    args: vec![AirValueId(0)],
                                },
                                ty: tensor_ty,
                                span: make_span(),
                                role: AirOriginRole::Primal,
                            }],
                            Some(AirValueId(3)),
                            make_span(),
                        )),
                        else_block: None,
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(2)],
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

    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "validate_primal should reject Call inside branch body"
    );

    let errors = result.unwrap_err();
    let call_err = errors.iter().find(|e| {
        matches!(
            e,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_call_not_supported",
                ..
            }
        )
    });
    assert!(
        call_err.is_some(),
        "should have Call-not-supported error for Call inside branch body"
    );
}

#[test]
fn test_disconnected_input_zero() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: only Mean(x) -> scalar. b is a selected input but unused.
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
                    op: AirTensorOp::Mean,
                    args: vec![AirValueId(0)],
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
    .expect("transform should succeed");

    // Find a Fill binding that references param b (AirValueId(1)).
    let has_zero_fill =
        companion.body.bindings.iter().any(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args,
        } if args.first() == Some(&AirValueId(1)))
                && companion.body.bindings.iter().any(
                    |lb| matches!(&lb.expr, AirExpr::Literal(AirLiteral::Float(f)) if (f - 0.0).abs() < f64::EPSILON),
                )
        });
    assert!(
        has_zero_fill,
        "companion should contain Fill(b, 0.0) for disconnected input"
    );
}

#[test]
fn test_result_tuple_order() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let primal = make_mvp_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed");

    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(elems.len(), 2);
        assert_ne!(
            elems[0], elems[1],
            "grad_x and grad_b should be different values"
        );
    } else {
        panic!("expected Tuple result");
    }
}

#[test]
fn test_span_propagation() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    let primal = make_mvp_primal(tensor_ty, scalar_ty);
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
    .expect("transform should succeed");

    let replay_count = primal.body.bindings.len();
    let vjp_bindings = &companion.body.bindings[replay_count..];

    let has_non_default = vjp_bindings.iter().any(|b| b.span != Span::default());
    assert!(
        has_non_default,
        "VJP bindings should carry primal span, not default"
    );
}

#[test]
fn test_rejects_empty_body() {
    let (types, tensor_ty) = setup_tensor();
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
        body: AirBlock::new(vec![], None, make_span()),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let result = validate_primal(&primal, &types, None, true);
    assert!(result.is_err(), "should reject empty body");
}

#[test]
fn test_validate_rejects_non_tensorop_result() {
    // Primal whose result binding is a Copy, not a TensorOp.
    let (types, tensor_ty) = setup_tensor();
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
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Copy(AirValueId(1)),
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(2)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let result = validate_primal(&primal, &types, None, true);
    assert!(result.is_err(), "should reject non-TensorOp result binding");
}

#[test]
fn test_validate_rejects_primal_undefined_result() {
    // Primal whose result value references a non-existent binding.
    let (types, tensor_ty) = setup_tensor();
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
                    op: AirTensorOp::Mean,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(99)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let result = validate_primal(&primal, &types, None, true);
    assert!(
        result.is_err(),
        "should reject result value that has no defining binding"
    );
}

#[test]
fn test_validate_rejects_match_too_many_arms() {
    // Match expression with 6 arms (max is 5).
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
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
                    expr: AirExpr::Literal(AirLiteral::Int(0)),
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Match {
                        scrutinees: vec![AirValueId(1)],
                        arms: vec![
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(0))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(10),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(0)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(10)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            // Arms 2-6 (same structure, different values)
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(1))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(11),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(0)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(11)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(2))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(12),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(0)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(12)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(3))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(13),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(0)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(13)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(4))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(14),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(0)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(14)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                            AirMatchArm {
                                patterns: vec![AirPattern::Literal(AirLiteral::Int(5))],
                                body: AirBlock::new(
                                    vec![AirBinding {
                                        value: AirValueId(15),
                                        expr: AirExpr::TensorOp {
                                            op: AirTensorOp::Mul,
                                            args: vec![AirValueId(0), AirValueId(0)],
                                        },
                                        ty: tensor_ty,
                                        span: make_span(),
                                        role: AirOriginRole::Primal,
                                    }],
                                    Some(AirValueId(15)),
                                    make_span(),
                                ),
                                span: make_span(),
                            },
                        ],
                    },
                    ty: tensor_ty,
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
    let result = validate_primal(&primal, &types, None, true);
    assert!(result.is_err(), "should reject Match with more than 5 arms");
}

// ── LayerNorm affine axis / CruxEntropia arity fail-closed tests ────────

/// Type table for the symbolic `LayerNorm` fixtures: the rank-2
/// `tensor<f32, [Param R, Param C]>` input, the rank-1 `[Param C]` affine
/// operand type, and the rank-0 loss type. Returns
/// `(types, x_ty, affine_ty, scalar_ty)`.
fn symbolic_layernorm_types() -> (TypeTable, TypeId, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(20)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(21)));
    let rc_shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    let x_ty = types.tensor_with_shape(f32_id, rc_shape);
    let affine_ty = types.tensor_with_shape(f32_id, dim_c);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![x_ty, affine_ty, affine_ty]);
    (types, x_ty, affine_ty, scalar_ty)
}

/// `media(laminatio(x, gamma, beta))` over a symbolic `[R, C]` input with the
/// given normalization `axis` (canonical args `[x, gamma, beta]`).
fn symbolic_layernorm_primal(
    axis: i64,
    x_ty: TypeId,
    affine_ty: TypeId,
    scalar_ty: TypeId,
) -> AirFunction {
    let param = |value: u32, ty: TypeId| AirParam {
        value: AirValueId(value),
        source: dummy_def_id(),
        name: Some(Symbol(value)),
        ty,
        mode: radix_hir::HirParamMode::Owned,
        span: make_span(),
    };
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![param(0, x_ty), param(1, affine_ty), param(2, affine_ty)],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::LayerNorm {
                            axis,
                            epsilon_bits: 1e-5_f64.to_bits(),
                            has_gamma: true,
                            has_beta: true,
                        },
                        args: vec![AirValueId(0), AirValueId(1), AirValueId(2)],
                    },
                    ty: x_ty,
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

fn transform_symbolic_layernorm(axis: i64) -> Result<AirFunction, Vec<ReverseAdError>> {
    let (types, x_ty, affine_ty, scalar_ty) = symbolic_layernorm_types();
    let primal = symbolic_layernorm_primal(axis, x_ty, affine_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
}

/// A symbolic rank-2 `LayerNorm` axis outside `[-2, 1]` must fail closed. The
/// affine-gradient reduction axis is `1 - normalized_axis`; without a range
/// check it came out as `2` / `-1` and became an out-of-range `SumAxis`.
#[test]
fn test_layernorm_vjp_rejects_out_of_range_axis_on_symbolic_rank2() {
    for axis in [2, 3, -3, -4] {
        let errors = transform_symbolic_layernorm(axis)
            .expect_err("out-of-range LayerNorm axis must not differentiate");
        assert!(
            errors.iter().any(|error| matches!(
                error,
                ReverseAdError::MeanElementCountAbsent {
                    issue: "reverse_ad_layernorm_requires_known_axis_size",
                    ..
                }
            )),
            "axis {axis}: expected reverse_ad_layernorm_requires_known_axis_size, got {errors:?}"
        );
    }
}

/// In-range symbolic rank-2 axes keep reducing dgamma/dbeta over the
/// complementary (batch) axis: `1 - normalized_axis`.
#[test]
fn test_layernorm_vjp_symbolic_rank2_affine_reduces_over_batch_axis() {
    let (_, _, affine_ty, _) = symbolic_layernorm_types();
    for (axis, batch_axis) in [(1, 0), (-1, 0), (0, 1), (-2, 1)] {
        let companion = transform_symbolic_layernorm(axis)
            .unwrap_or_else(|errors| panic!("axis {axis} should differentiate: {errors:?}"));
        let affine_reductions: Vec<i64> = companion
            .body
            .bindings
            .iter()
            .filter(|binding| binding.ty == affine_ty)
            .filter_map(|binding| match &binding.expr {
                AirExpr::TensorOp {
                    op: AirTensorOp::SumAxis { axis },
                    ..
                } => Some(*axis),
                _ => None,
            })
            .collect();
        assert_eq!(
            affine_reductions,
            vec![batch_axis, batch_axis],
            "axis {axis}: dgamma and dbeta must reduce over axis {batch_axis}"
        );
    }
}

/// A `CruxEntropia` node whose canonical args lack the targets operand is
/// malformed AIR; the VJP must return a `ReverseAdError`, not index past the
/// end of `args`.
#[test]
fn test_crux_entropia_vjp_rejects_missing_targets_operand() {
    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let logits_ty = types.tensor_with_shape(f32_id, shape);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_id, scalar_shape);
    types.unit();
    types.tuple(vec![logits_ty]);

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: logits_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::CrossEntropy,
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
    };

    let mut names = AirNameAllocator::new();
    let errors = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect_err("CruxEntropia without a targets operand must not differentiate");
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_crux_entropia_arity",
                ..
            }
        )),
        "expected reverse_ad_crux_entropia_arity, got {errors:?}"
    );
}

// ── Extreme negative axis normalization (R11) ─────────────────────────

#[test]
fn test_shape_size_helpers_reject_element_count_overflow() {
    let mut types = TypeTable::new();
    let elem = types.primitive(Primitive::Float);
    let max_dim = types.intern_index(IndexExpr::Literal(i64::MAX as u64));
    let two = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![max_dim, two]));
    let tensor_ty = types.tensor_with_shape(elem, shape);

    assert_eq!(tensor_element_count(tensor_ty, &types), None);
    assert_eq!(shape_size_expr(tensor_ty, None, &types), None);
    assert_eq!(
        shape_size_expr(tensor_ty, Some(0), &types),
        Some(AirExpr::Literal(AirLiteral::Float(i64::MAX as f64)))
    );
}

/// Rank-2 tensor with symbolic dims (`Param`/`Param`): the shape takes the
/// `ShapeSize` path in `shape_size_expr`, which normalizes the axis against
/// the structural rank.
fn symbolic_rank2_tensor(types: &mut TypeTable) -> TypeId {
    let f32_ty = types.primitive(Primitive::Float);
    let dim_r = types.intern_index(IndexExpr::Param(Symbol(20)));
    let dim_c = types.intern_index(IndexExpr::Param(Symbol(21)));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    types.tensor_with_shape(f32_ty, shape)
}

/// Rank-2 tensor with literal dims `[2, 3]`: the shape takes the
/// constant-folded literal path, which normalizes the axis against the
/// literal dim list.
fn literal_rank2_tensor(types: &mut TypeTable) -> TypeId {
    let f32_ty = types.primitive(Primitive::Float);
    let dim_r = types.intern_index(IndexExpr::Literal(2));
    let dim_c = types.intern_index(IndexExpr::Literal(3));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim_r, dim_c]));
    types.tensor_with_shape(f32_ty, shape)
}

/// `i64::MIN` (and its neighbour `i64::MIN + 1`) must be rejected as
/// out-of-range axes — not panic on negation overflow — for a symbolic
/// rank-2 shape. Valid negative axes keep working.
#[test]
fn test_shape_size_expr_rejects_extreme_negative_axis_symbolic_shape() {
    let mut types = TypeTable::new();
    let tensor_ty = symbolic_rank2_tensor(&mut types);

    assert!(shape_size_expr(tensor_ty, Some(i64::MIN), &types).is_none());
    assert!(shape_size_expr(tensor_ty, Some(i64::MIN + 1), &types).is_none());

    for axis in [-1, -2] {
        assert!(
            matches!(
                shape_size_expr(tensor_ty, Some(axis), &types),
                Some(AirExpr::ShapeSize { axis: Some(a), .. }) if a == axis
            ),
            "valid negative axis {axis} must stay representable"
        );
    }
}

/// Same extreme-axis rejection for a literal rank-2 shape, where the axis
/// normalizes against the literal dim list instead of the structural rank.
#[test]
fn test_shape_size_expr_rejects_extreme_negative_axis_literal_shape() {
    let mut types = TypeTable::new();
    let tensor_ty = literal_rank2_tensor(&mut types);

    assert!(shape_size_expr(tensor_ty, Some(i64::MIN), &types).is_none());
    assert!(shape_size_expr(tensor_ty, Some(i64::MIN + 1), &types).is_none());

    assert_eq!(
        shape_size_expr(tensor_ty, Some(-1), &types),
        Some(AirExpr::Literal(AirLiteral::Float(3.0)))
    );
    assert_eq!(
        shape_size_expr(tensor_ty, Some(-2), &types),
        Some(AirExpr::Literal(AirLiteral::Float(2.0)))
    );
}

/// `tensor_axis_size` shares the same normalization and must reject the
/// extreme axes for both shape kinds without panicking.
#[test]
fn test_tensor_axis_size_rejects_extreme_negative_axis() {
    let mut types = TypeTable::new();
    let symbolic_ty = symbolic_rank2_tensor(&mut types);
    let literal_ty = literal_rank2_tensor(&mut types);

    for tensor_ty in [symbolic_ty, literal_ty] {
        assert!(tensor_axis_size(tensor_ty, i64::MIN, &types).is_none());
        assert!(tensor_axis_size(tensor_ty, i64::MIN + 1, &types).is_none());
    }

    assert_eq!(tensor_axis_size(literal_ty, -1, &types), Some(3.0));
    assert_eq!(tensor_axis_size(literal_ty, -2, &types), Some(2.0));
}

// ── LayerNorm affine reduction axis normalization (R11) ───────────────

/// `layer_norm_affine_reduce_axis` must range-check a non-negative axis too:
/// axis 5 on a rank-2 tensor previously folded to `Some(1 - 5) = Some(-4)`
/// instead of failing closed.
#[test]
fn test_layer_norm_affine_axis_range_rejects_out_of_range_axes() {
    let mut types = TypeTable::new();
    let tensor_ty = literal_rank2_tensor(&mut types);

    for axis in [2, 3, 5, i64::MAX, -3, -4, i64::MIN] {
        assert_eq!(
            super::type_helpers::layer_norm_affine_reduce_axis(tensor_ty, axis, &types),
            None,
            "rank-2 axis {axis} is out of range and must fail closed"
        );
    }
}

/// In-range rank-2 axes keep the complementary-axis result: axis 0 and
/// axis -2 normalize to 0 -> `Some(1)`; axis 1 and axis -1 normalize to 1
/// -> `Some(0)`.
#[test]
fn test_layer_norm_affine_axis_range_normalizes_in_range_axes() {
    let mut types = TypeTable::new();
    let tensor_ty = literal_rank2_tensor(&mut types);

    for (axis, batch_axis) in [(0, 1), (1, 0), (-1, 0), (-2, 1)] {
        assert_eq!(
            super::type_helpers::layer_norm_affine_reduce_axis(tensor_ty, axis, &types),
            Some(batch_axis),
            "rank-2 axis {axis} must reduce over the complementary axis {batch_axis}"
        );
    }
}

/// Only rank 2 takes the batch-axis reduction; rank-1, rank-0, and
/// non-tensor types return `None` for every axis.
#[test]
fn test_layer_norm_affine_axis_range_requires_rank_two() {
    let mut types = TypeTable::new();
    let f32_ty = types.primitive(Primitive::Float);
    let rank1_shape = types.intern_index(IndexExpr::Literal(3));
    let rank1_ty = types.tensor_with_shape(f32_ty, rank1_shape);
    let scalar_shape = types.rank0_shape();
    let scalar_ty = types.tensor_with_shape(f32_ty, scalar_shape);

    for ty in [rank1_ty, scalar_ty, f32_ty] {
        for axis in [0, 1, -1] {
            assert_eq!(
                super::type_helpers::layer_norm_affine_reduce_axis(ty, axis, &types),
                None,
                "non-rank-2 types must not reduce over a batch axis"
            );
        }
    }
}

// ── Record-parameter probe (Reduce family 6) ────────────────────────────

#[test]
fn record_parameter_probe_records_field_vjp_refusal() {
    let (mut types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(5);
    let mut interner = Interner::new();
    let field = interner.intern("weight");
    let record_ty = types.record([(field, tensor_ty)]);
    let schema = RecordLeafSchema::extract(DefId(70), record_ty, &types, &interner)
        .expect("record schema should be extractable");
    let projection = schema
        .select(&[vec![field]], &types)
        .expect("record tensor leaf should be selectable");
    let gradient_ty = schema
        .gradient_type(&projection, &mut types)
        .expect("gradient record type should be interned");
    types.tuple(vec![gradient_ty]);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: DefId(70),
                name: Some(Symbol(70)),
                ty: record_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: DefId(71),
                name: Some(Symbol(71)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(field),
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
    let errors = transform_reverse_ad_with_combines(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
    )
    .expect_err("the field read has no VJP before record-leaf support");
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_unsupported_binding",
                ..
            }
        )),
        "expected the field-read VJP refusal, got {errors:?}"
    );

    let companion = transform_reverse_ad_selected(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &projection,
    )
    .expect("the same primal should transform with its explicit record projection");
    assert_eq!(
        companion.return_ty,
        types.find_tuple(&[gradient_ty]).unwrap()
    );
}

#[test]
fn selected_record_field_vjp_keeps_frozen_chain_value_and_record_slot_shape() {
    let (mut types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(5);
    let mut interner = Interner::new();
    let scale = interner.intern("scale");
    let weight = interner.intern("w");
    let step = interner.intern("step");
    let unused = interner.intern("unused");
    let int_ty = types.primitive(Primitive::Int);
    let record_ty = types.record([
        (scale, tensor_ty),
        (weight, tensor_ty),
        (step, int_ty),
        (unused, tensor_ty),
    ]);
    let schema = RecordLeafSchema::extract(DefId(70), record_ty, &types, &interner)
        .expect("record schema should be extractable");
    let projection = schema
        .select(&[vec![weight], vec![unused]], &types)
        .expect("w and unused should be selectable");
    let gradient_ty = schema
        .gradient_type(&projection, &mut types)
        .expect("gradient record type should be interned");
    types.tuple(vec![gradient_ty]);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(70),
            name: Some(Symbol(70)),
            ty: record_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(scale),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(weight),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(1), AirValueId(2)],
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
    let companion = transform_reverse_ad_selected(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &projection,
    )
    .expect("selected record transform should succeed");

    let replayed_scale = companion
        .body
        .bindings
        .iter()
        .find(|binding| {
            matches!(binding.expr, AirExpr::Field {
            field: crate::AirFieldKey::Name(label), ..
        } if label == scale)
        })
        .expect("scale field should remain in replay")
        .value;
    assert!(
        companion.body.bindings.iter().any(|binding| {
            matches!(&binding.expr, AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.contains(&replayed_scale))
        }),
        "w's VJP must multiply by the frozen scale primal"
    );

    let result = companion
        .body
        .bindings
        .last()
        .expect("result tuple missing");
    let AirExpr::Tuple(slots) = &result.expr else {
        panic!("expected positional result slots, got {:?}", result.expr);
    };
    assert_eq!(slots.len(), 1);
    let record = companion
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == slots[0] && matches!(binding.expr, AirExpr::Record { .. }))
        .expect("record-shaped gradient slot should be built with AirExpr::Record");
    assert_eq!(record.ty, gradient_ty);
    let AirExpr::Record { fields } = &record.expr else {
        unreachable!();
    };
    let scale_slot = fields.iter().find(|field| field.name == scale).unwrap();
    let frozen = companion
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == scale_slot.value)
        .unwrap();
    assert!(matches!(frozen.expr, AirExpr::Literal(AirLiteral::Nil)));
    assert_eq!(frozen.ty, types.primitive(Primitive::None));
    let weight_slot = fields.iter().find(|field| field.name == weight).unwrap();
    let selected = companion
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == weight_slot.value)
        .unwrap();
    assert_eq!(
        selected.ty, tensor_ty,
        "selected zero/gradient is a tensor, not nihil"
    );
    assert!(!matches!(selected.expr, AirExpr::Literal(AirLiteral::Nil)));
    let forwarded = fields.iter().find(|field| field.name == step).unwrap();
    let forwarded_binding = companion
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == forwarded.value)
        .unwrap();
    assert!(matches!(forwarded_binding.expr, AirExpr::Field { .. }));
    assert_eq!(forwarded_binding.ty, int_ty);
    let unused_slot = fields.iter().find(|field| field.name == unused).unwrap();
    let selected_zero = companion
        .body
        .bindings
        .iter()
        .find(|binding| binding.value == unused_slot.value)
        .unwrap();
    assert_eq!(selected_zero.ty, tensor_ty);
    assert!(matches!(
        selected_zero.expr,
        AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            ..
        }
    ));
    let expected_scaffold = AirOriginRole::Vjp {
        primal_fn: primal.id,
        primal_bind: AirValueId(4),
    };
    assert_eq!(record.role, expected_scaffold);
    assert_eq!(selected_zero.role, expected_scaffold);
    if let AirExpr::TensorOp { args, .. } = &selected_zero.expr {
        let zero_lit = companion
            .body
            .bindings
            .iter()
            .find(|binding| binding.value == args[1])
            .expect("zero literal operand missing");
        assert_eq!(zero_lit.role, expected_scaffold);
    }
}

#[test]
fn selected_record_field_vjp_stamps_repeated_field_disconnected_and_nested_origins() {
    use crate::reverse_ad::transform_reverse_ad_selected_ordered;

    let (mut types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(5);
    let mut interner = Interner::new();
    let scale = interner.intern("scale");
    let weight = interner.intern("w");
    let step = interner.intern("step");
    let unused = interner.intern("unused");
    let inner = interner.intern("inner");
    let inner_k = interner.intern("k");
    let inner_dead = interner.intern("dead");
    let inner_frozen = interner.intern("frozen_inner");
    let inner_tag = interner.intern("tag");
    let int_ty = types.primitive(Primitive::Int);
    let none_ty = types.primitive(Primitive::None);

    let inner_ty = types.record([
        (inner_k, tensor_ty),
        (inner_dead, tensor_ty),
        (inner_frozen, tensor_ty),
        (inner_tag, int_ty),
    ]);
    let record_ty = types.record([
        (scale, tensor_ty),
        (weight, tensor_ty),
        (step, int_ty),
        (unused, tensor_ty),
        (inner, inner_ty),
    ]);
    let schema = RecordLeafSchema::extract(DefId(70), record_ty, &types, &interner)
        .expect("nested record schema should be extractable");
    let projection = schema
        .select(
            &[
                vec![weight],
                vec![unused],
                vec![inner, inner_k],
                vec![inner, inner_dead],
            ],
            &types,
        )
        .expect("selected top-level and nested leaves should be selectable");
    let gradient_ty = schema
        .gradient_type(&projection, &mut types)
        .expect("nested gradient record type should be interned");
    let return_tuple_ty = types.tuple(vec![gradient_ty, tensor_ty]);

    // Use nonzero primal function ID and primal AirValueIds disjoint from
    // `AirNameAllocator::new()` (0..) so any parameter or replay-only handle
    // stamped as `primal_bind` cannot collide with a real primal binding.
    let unroll_role = AirOriginRole::Unroll {
        loop_span_start: 10,
        iter: 1,
    };
    let primal_fn_id = AirFunctionId(17);
    let param_record_val = AirValueId(90);
    let param_bias_val = AirValueId(91);
    let bind_scale = AirValueId(101);
    let bind_w_first = AirValueId(102);
    let bind_w_second = AirValueId(103);
    let bind_inner = AirValueId(104);
    let bind_k = AirValueId(105);
    let bind_t1 = AirValueId(106);
    let bind_t2 = AirValueId(107);
    let bind_sum = AirValueId(108);
    let bind_biased = AirValueId(109);
    let bind_loss = AirValueId(110);

    let primal = AirFunction {
        id: primal_fn_id,
        source: DefId(700),
        name: Symbol(700),
        params: vec![
            AirParam {
                value: param_record_val,
                source: DefId(70),
                name: Some(Symbol(70)),
                ty: record_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: param_bias_val,
                source: DefId(71),
                name: Some(Symbol(71)),
                ty: tensor_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
        ],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: bind_scale,
                    expr: AirExpr::Field {
                        object: param_record_val,
                        field: crate::AirFieldKey::Name(scale),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_w_first,
                    expr: AirExpr::Field {
                        object: param_record_val,
                        field: crate::AirFieldKey::Name(weight),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_w_second,
                    expr: AirExpr::Field {
                        object: param_record_val,
                        field: crate::AirFieldKey::Name(weight),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: unroll_role,
                },
                AirBinding {
                    value: bind_inner,
                    expr: AirExpr::Field {
                        object: param_record_val,
                        field: crate::AirFieldKey::Name(inner),
                    },
                    ty: inner_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_k,
                    expr: AirExpr::Field {
                        object: bind_inner,
                        field: crate::AirFieldKey::Name(inner_k),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_t1,
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![bind_scale, bind_w_first],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_t2,
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![bind_k, bind_w_second],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_sum,
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![bind_t1, bind_t2],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_biased,
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![bind_sum, param_bias_val],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: bind_loss,
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![bind_biased],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(bind_loss),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad_selected_ordered(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &[DefId(71)],
        Some(&projection),
    )
    .expect("selected nested record + tensor transform should succeed");

    // Put a decoy function with AirFunctionId(0) ahead of `primal` so origin
    // resolution proves the nonzero primal function ID is used.
    let decoy = AirFunction {
        id: AirFunctionId(0),
        source: DefId(999),
        name: Symbol(999),
        params: Vec::new(),
        body: AirBlock::new(Vec::new(), None, make_span()),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let program = crate::AirProgram {
        functions: vec![decoy, primal.clone(), companion.clone()],
    };

    let primal_param_ids: handroll::FxHashSet<AirValueId> =
        primal.params.iter().map(|p| p.value).collect();
    let primal_binding_ids: handroll::FxHashSet<AirValueId> =
        primal.body.bindings.iter().map(|b| b.value).collect();
    let replay_count = primal.body.bindings.len();

    // Forward replay bindings keep their original forward roles intact.
    let replayed_slice = &companion.body.bindings[..replay_count];
    for (primal_binding, replayed_binding) in primal.body.bindings.iter().zip(replayed_slice) {
        assert_eq!(
            replayed_binding.role, primal_binding.role,
            "forward replay binding {:?} must preserve its forward role",
            replayed_binding.value
        );
    }

    // Every post-replay binding must be stamped as Vjp and resolve to an actual
    // binding of `primal` (nonzero function ID, never a param or replay handle).
    let post_replay = &companion.body.bindings[replay_count..];
    assert!(!post_replay.is_empty());
    for binding in post_replay {
        let AirOriginRole::Vjp {
            primal_fn,
            primal_bind,
        } = binding.role
        else {
            panic!(
                "post-replay binding {:?} ({:?}) leaked non-Vjp role {:?}",
                binding.value, binding.expr, binding.role
            );
        };
        assert_ne!(primal_fn.0, 0, "primal_fn must be nonzero");
        assert_eq!(primal_fn, primal_fn_id);
        assert!(
            primal_binding_ids.contains(&primal_bind),
            "primal_bind {primal_bind:?} must name a real primal body binding"
        );
        assert!(
            !primal_param_ids.contains(&primal_bind),
            "primal_bind {primal_bind:?} must never name a parameter"
        );
        let (resolved_fn, resolved_bind) = crate::resolve_vjp_origin(&program, binding.role)
            .unwrap_or_else(|| panic!("Vjp role {:?} must resolve", binding.role));
        assert_eq!(resolved_fn.id, primal_fn_id);
        assert_eq!(resolved_bind, primal_bind);
    }

    // Verify tuple slot order (record slot 0, tensor bias slot 1) and record field order/values.
    assert_eq!(companion.return_ty, return_tuple_ty);
    let expected_scaffold = AirOriginRole::Vjp {
        primal_fn: primal_fn_id,
        primal_bind: bind_loss,
    };
    let result = companion
        .body
        .bindings
        .last()
        .expect("result tuple missing");
    assert_eq!(result.role, expected_scaffold);
    let AirExpr::Tuple(slots) = &result.expr else {
        panic!("expected tuple result, got {:?}", result.expr);
    };
    assert_eq!(slots.len(), 2);

    let find_binding = |id: AirValueId| {
        companion
            .body
            .bindings
            .iter()
            .find(|b| b.value == id)
            .unwrap_or_else(|| panic!("missing binding {id:?}"))
    };

    // Slot 0: outer gradient record, fields sorted by Symbol id.
    let outer_record = find_binding(slots[0]);
    assert_eq!(outer_record.ty, gradient_ty);
    assert_eq!(outer_record.role, expected_scaffold);
    let AirExpr::Record {
        fields: outer_fields,
    } = &outer_record.expr
    else {
        panic!("slot 0 must be Record, got {:?}", outer_record.expr);
    };
    let mut expected_outer_order = vec![scale, weight, step, unused, inner];
    expected_outer_order.sort_by_key(|sym| sym.0);
    let actual_outer_order: Vec<Symbol> = outer_fields.iter().map(|f| f.name).collect();
    assert_eq!(actual_outer_order, expected_outer_order);

    // Repeated selected field `w`: cotangent Add resolves to the second primal Field read (`bind_w_second`).
    let w_field = outer_fields.iter().find(|f| f.name == weight).unwrap();
    let w_add = find_binding(w_field.value);
    assert_eq!(w_add.ty, tensor_ty);
    let AirExpr::TensorOp {
        op: AirTensorOp::Add,
        args: w_add_args,
    } = &w_add.expr
    else {
        panic!(
            "repeated selected field must sum contributions via Add, got {:?}",
            w_add.expr
        );
    };
    assert_eq!(w_add_args.len(), 2);
    assert_eq!(
        w_add.role,
        AirOriginRole::Vjp {
            primal_fn: primal_fn_id,
            primal_bind: bind_w_second,
        },
        "repeated field cotangent Add must point at the contributing primal Field binding"
    );

    // Disconnected top-level selected field `unused`: zero literal and Fill both carry scaffold role.
    let unused_field = outer_fields.iter().find(|f| f.name == unused).unwrap();
    let unused_fill = find_binding(unused_field.value);
    assert_eq!(unused_fill.ty, tensor_ty);
    assert_eq!(unused_fill.role, expected_scaffold);
    let AirExpr::TensorOp {
        op: AirTensorOp::Fill,
        args: unused_fill_args,
    } = &unused_fill.expr
    else {
        panic!(
            "disconnected selected leaf must emit Fill, got {:?}",
            unused_fill.expr
        );
    };
    let unused_zero = find_binding(unused_fill_args[1]);
    assert!(matches!(
        unused_zero.expr,
        AirExpr::Literal(AirLiteral::Float(v)) if v == 0.0
    ));
    assert_eq!(unused_zero.role, expected_scaffold);

    // Frozen top-level field `scale` and forwarded `step`.
    let scale_field = outer_fields.iter().find(|f| f.name == scale).unwrap();
    let scale_nil = find_binding(scale_field.value);
    assert!(matches!(scale_nil.expr, AirExpr::Literal(AirLiteral::Nil)));
    assert_eq!(scale_nil.ty, none_ty);
    assert_eq!(scale_nil.role, expected_scaffold);

    let step_field = outer_fields.iter().find(|f| f.name == step).unwrap();
    let step_forwarded = find_binding(step_field.value);
    assert!(matches!(step_forwarded.expr, AirExpr::Field { .. }));
    assert_eq!(step_forwarded.ty, int_ty);
    assert_eq!(step_forwarded.role, expected_scaffold);

    // Nested gradient record `inner`: inner Record, live `k`, disconnected `dead` zero+Fill, frozen `Nil`, forwarded `tag`.
    let inner_field = outer_fields.iter().find(|f| f.name == inner).unwrap();
    let inner_record = find_binding(inner_field.value);
    assert_eq!(inner_record.role, expected_scaffold);
    let AirExpr::Record {
        fields: inner_fields,
    } = &inner_record.expr
    else {
        panic!(
            "nested gradient slot must be Record, got {:?}",
            inner_record.expr
        );
    };
    let mut expected_inner_order = vec![inner_k, inner_dead, inner_frozen, inner_tag];
    expected_inner_order.sort_by_key(|sym| sym.0);
    let actual_inner_order: Vec<Symbol> = inner_fields.iter().map(|f| f.name).collect();
    assert_eq!(actual_inner_order, expected_inner_order);

    let k_field = inner_fields.iter().find(|f| f.name == inner_k).unwrap();
    let k_grad = find_binding(k_field.value);
    assert_eq!(k_grad.ty, tensor_ty);
    assert!(!matches!(
        k_grad.expr,
        AirExpr::Literal(AirLiteral::Nil)
            | AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
    ));

    let dead_field = inner_fields.iter().find(|f| f.name == inner_dead).unwrap();
    let dead_fill = find_binding(dead_field.value);
    assert_eq!(dead_fill.ty, tensor_ty);
    assert_eq!(dead_fill.role, expected_scaffold);
    let AirExpr::TensorOp {
        op: AirTensorOp::Fill,
        args: dead_fill_args,
    } = &dead_fill.expr
    else {
        panic!(
            "nested disconnected leaf must emit Fill, got {:?}",
            dead_fill.expr
        );
    };
    let dead_zero = find_binding(dead_fill_args[1]);
    assert!(matches!(
        dead_zero.expr,
        AirExpr::Literal(AirLiteral::Float(v)) if v == 0.0
    ));
    assert_eq!(dead_zero.role, expected_scaffold);

    let inner_frozen_field = inner_fields
        .iter()
        .find(|f| f.name == inner_frozen)
        .unwrap();
    let inner_frozen_nil = find_binding(inner_frozen_field.value);
    assert!(matches!(
        inner_frozen_nil.expr,
        AirExpr::Literal(AirLiteral::Nil)
    ));
    assert_eq!(inner_frozen_nil.ty, none_ty);
    assert_eq!(inner_frozen_nil.role, expected_scaffold);

    let inner_tag_field = inner_fields.iter().find(|f| f.name == inner_tag).unwrap();
    let inner_tag_val = find_binding(inner_tag_field.value);
    assert!(matches!(inner_tag_val.expr, AirExpr::Field { .. }));
    assert_eq!(inner_tag_val.ty, int_ty);
    assert_eq!(inner_tag_val.role, expected_scaffold);

    // Slot 1: tensor bias gradient stays in second tuple slot.
    let bias_grad = find_binding(slots[1]);
    assert_eq!(bias_grad.ty, tensor_ty);
    assert!(bias_grad.role.is_vjp());
}

#[test]
fn tied_record_argument_refusal_tracks_selected_leaf_value_identity() {
    let (mut types, tensor_ty, _) = crate::test_support::setup_mul_mean_types(5);
    let mut interner = Interner::new();
    let a = interner.intern("a");
    let b = interner.intern("b");
    let enc = interner.intern("enc");
    let dec = interner.intern("dec");
    let w = interner.intern("w");
    let inner_ty = types.record([(w, tensor_ty)]);
    let record_ty = types.record([
        (a, tensor_ty),
        (b, tensor_ty),
        (enc, inner_ty),
        (dec, inner_ty),
    ]);
    let schema = RecordLeafSchema::extract(DefId(70), record_ty, &types, &interner)
        .expect("record schema should be extractable");
    let selected_ab = schema
        .select(&[vec![a], vec![b]], &types)
        .expect("a and b should be selectable");
    let selected_nested = schema
        .select(&[vec![enc, w], vec![dec, w]], &types)
        .expect("nested w leaves should be selectable");
    let selected_a = schema
        .select(&[vec![a]], &types)
        .expect("a should be selectable");
    let fields = |pairs: &[(Symbol, AirValueId)]| {
        pairs
            .iter()
            .map(|(name, value)| AirStructField {
                name: *name,
                value: *value,
            })
            .collect::<Vec<_>>()
    };
    let assert_tied = |bindings: &[AirBinding], argument, projection: &RecordProjection| {
        let errors = refuse_tied_record_argument(bindings, argument, projection)
            .expect_err("selected tied leaves should be refused");
        assert!(errors.iter().any(|error| matches!(
            error,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_record_tied_weight_unsettled",
                ..
            }
        )));
    };

    // Two selected fields that directly name the same AIR value are tied.
    assert_tied(
        &[AirBinding {
            value: AirValueId(10),
            expr: AirExpr::Record {
                fields: fields(&[(a, AirValueId(1)), (b, AirValueId(1))]),
            },
            ty: record_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        }],
        AirValueId(10),
        &selected_ab,
    );

    // Copy does not create a distinct selected leaf value.
    assert_tied(
        &[
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::Copy(AirValueId(1)),
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(10),
                expr: AirExpr::Record {
                    fields: fields(&[(a, AirValueId(1)), (b, AirValueId(2))]),
                },
                ty: record_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        AirValueId(10),
        &selected_ab,
    );

    // The same tied leaf under different nested constructor paths is refused.
    assert_tied(
        &[
            AirBinding {
                value: AirValueId(10),
                expr: AirExpr::Record {
                    fields: fields(&[(w, AirValueId(1))]),
                },
                ty: inner_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(11),
                expr: AirExpr::Record {
                    fields: fields(&[(w, AirValueId(1))]),
                },
                ty: inner_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(12),
                expr: AirExpr::Record {
                    fields: fields(&[(enc, AirValueId(10)), (dec, AirValueId(11))]),
                },
                ty: record_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ],
        AirValueId(12),
        &selected_nested,
    );

    // A selected and a frozen leaf may share a value; the frozen cotangent is dropped.
    refuse_tied_record_argument(
        &[AirBinding {
            value: AirValueId(10),
            expr: AirExpr::Record {
                fields: fields(&[(a, AirValueId(1)), (b, AirValueId(1))]),
            },
            ty: record_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        }],
        AirValueId(10),
        &selected_a,
    )
    .expect("a selected leaf tied only to a frozen leaf is accepted");

    // Distinct leaf values and opaque non-constructor arguments are accepted.
    refuse_tied_record_argument(
        &[AirBinding {
            value: AirValueId(10),
            expr: AirExpr::Record {
                fields: fields(&[(a, AirValueId(1)), (b, AirValueId(2))]),
            },
            ty: record_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        }],
        AirValueId(10),
        &selected_ab,
    )
    .expect("distinct selected values are accepted");
    refuse_tied_record_argument(&[], AirValueId(99), &selected_ab)
        .expect("an opaque argument is accepted");

    // Nominal struct constructors have the same syntactic identity rule.
    assert_tied(
        &[AirBinding {
            value: AirValueId(10),
            expr: AirExpr::Struct {
                def_id: DefId(71),
                fields: fields(&[(a, AirValueId(1)), (b, AirValueId(1))]),
            },
            ty: record_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        }],
        AirValueId(10),
        &selected_ab,
    );
}

// ── Selected-input transform (GT26) ────────────────────────────────────

/// `media(x + b)` with two tensor params whose `source` `DefId`s differ, so a
/// selection can name exactly one of them.
fn two_tensor_param_primal(tensor_ty: TypeId, scalar_ty: TypeId) -> AirFunction {
    let param = |value: u32, source: DefId| AirParam {
        value: AirValueId(value),
        source,
        name: Some(Symbol(value)),
        ty: tensor_ty,
        mode: radix_hir::HirParamMode::Owned,
        span: make_span(),
    };
    AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![param(0, DefId(7)), param(1, DefId(8))],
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

/// A selection narrows the gradient tuple: naming the second tensor param's
/// source returns a one-element tuple holding that param's type, not the
/// two-element tuple an unrestricted transform returns.
#[test]
fn transform_selected_returns_only_requested_gradients() {
    let (types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(5);
    let primal = two_tensor_param_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let mut selected: FxHashSet<DefId> = FxHashSet::default();
    selected.insert(DefId(8));

    let companion = transform_reverse_ad_selected(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &selected,
    )
    .expect("selected transform should succeed");

    let Type::Tuple(elems) = types.get(companion.return_ty) else {
        panic!(
            "companion return type should be a tuple, got {:?}",
            types.get(companion.return_ty)
        );
    };
    assert_eq!(
        elems.len(),
        1,
        "the gradient tuple covers only the selected input"
    );
    assert_eq!(
        elems[0], tensor_ty,
        "the single gradient carries the selected param's type"
    );

    let result_binding = companion
        .body
        .bindings
        .last()
        .expect("companion should have a result binding");
    let AirExpr::Tuple(result_elems) = &result_binding.expr else {
        panic!("expected a Tuple result, got {:?}", result_binding.expr);
    };
    assert_eq!(
        result_elems.len(),
        1,
        "the result tuple carries only the selected gradient"
    );
}

/// A selection that names a source which is not a tensor param of this primal
/// fails closed, even though another named source does match.
#[test]
fn transform_selected_rejects_absent_source() {
    let (types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(5);
    let primal = two_tensor_param_primal(tensor_ty, scalar_ty);
    let mut names = AirNameAllocator::new();
    let mut selected: FxHashSet<DefId> = FxHashSet::default();
    selected.insert(DefId(8));
    selected.insert(DefId(9));

    let errors = transform_reverse_ad_selected(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &selected,
    )
    .expect_err("an absent selected source must not differentiate");

    assert!(
        errors.iter().any(|error| matches!(
            error,
            ReverseAdError::ResultInvalid {
                issue: "reverse_ad_selected_param_absent",
                ..
            }
        )),
        "expected reverse_ad_selected_param_absent, got {errors:?}"
    );
}

// ── Broadcast classification alias normalization ───────────────────────

/// The broadcast reduction classifier normalizes aliases and one
/// access-discipline marker the same way the companion check
/// (`differentiates`) does: a marked or aliased tensor operand classifies
/// from its carrier shape, not as a scalar peer. An unpeeled alias would
/// misread a same-shape tensor operand as the scalar-broadcast spelling and
/// reduce its cotangent to a scalar sum.
#[test]
fn classify_broadcast_reduction_peels_aliases_and_markers() {
    let (mut types, tensor_ty) = setup_tensor();
    let alias_tensor_ty = types.intern(Type::Alias(DefId(70), tensor_ty));
    let marked_tensor_ty = types.access_marker(radix_types::AccessMarker::Mut, tensor_ty);
    let numerus_ty = types.primitive(Primitive::Int);
    let alias_scalar_ty = types.intern(Type::Alias(DefId(71), numerus_ty));

    // A same-shape tensor operand behind an alias needs no reduction; an
    // unpeeled read would classify it Scalar and sum the cotangent away.
    assert_eq!(
        super::type_helpers::classify_broadcast_reduction(alias_tensor_ty, tensor_ty, &types),
        Ok(super::type_helpers::BroadcastReduction::None)
    );
    // A marked tensor operand classifies from its carrier shape too.
    assert_eq!(
        super::type_helpers::classify_broadcast_reduction(marked_tensor_ty, tensor_ty, &types),
        Ok(super::type_helpers::BroadcastReduction::None)
    );
    // A genuinely scalar (aliased) peer against a tensor result stays the
    // scalar-broadcast spelling.
    assert_eq!(
        super::type_helpers::classify_broadcast_reduction(alias_scalar_ty, tensor_ty, &types),
        Ok(super::type_helpers::BroadcastReduction::Scalar)
    );
}

#[test]
fn transform_selected_record_refuses_non_field_use_of_root() {
    let mut interner = radix_lexer::Interner::new();
    let a = interner.intern("a");
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(element, shape);
    let record_ty = types.record([(a, tensor_ty)]);
    let tuple_ty = types.tuple(vec![record_ty]);
    let scalar_ty = element;
    types.unit();

    let schema = RecordLeafSchema::extract(DefId(1), record_ty, &types, &interner)
        .expect("record schema should extract");
    let projection = schema
        .select(&[vec![a]], &types)
        .expect("leaf a should be selectable");
    schema
        .gradient_type(&projection, &mut types)
        .expect("record gradient type should intern");

    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: interner.intern("bad_record_root_use"),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(1),
            name: Some(interner.intern("p")),
            ty: record_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Tuple(vec![AirValueId(0)]),
                    ty: tuple_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(a),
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
    };

    let mut names = AirNameAllocator::new();
    let errors = transform_reverse_ad_selected(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &projection,
    )
    .expect_err("non-Field/Copy use of record parameter root must fail closed");

    assert!(
        errors.iter().any(|error| matches!(
            error,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_record_root_use_unsupported",
                ..
            }
        )),
        "expected reverse_ad_record_root_use_unsupported, got {errors:?}"
    );
}

fn record_root_use_fixture() -> (
    Interner,
    TypeTable,
    TypeId,
    TypeId,
    Symbol,
    RecordProjection,
) {
    let mut interner = Interner::new();
    let a = interner.intern("a");
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let tensor_ty = types.tensor_with_shape(element, shape);
    let record_ty = types.record([(a, tensor_ty)]);
    types.unit();

    let schema = RecordLeafSchema::extract(DefId(1), record_ty, &types, &interner)
        .expect("record schema should extract");
    let projection = schema
        .select(&[vec![a]], &types)
        .expect("leaf a should be selectable");
    schema
        .gradient_type(&projection, &mut types)
        .expect("record gradient type should intern");
    (interner, types, record_ty, tensor_ty, a, projection)
}

fn assert_record_root_use_unsupported(result: Result<AirFunction, Vec<ReverseAdError>>) {
    let errors = result.expect_err("non-field record root use must fail closed");
    assert!(
        errors.iter().any(|error| matches!(
            error,
            ReverseAdError::ExpressionUnsupported {
                issue: "reverse_ad_record_root_use_unsupported",
                ..
            }
        )),
        "expected reverse_ad_record_root_use_unsupported, got {errors:?}"
    );
}

#[test]
fn transform_selected_record_refuses_direct_return_of_root() {
    let (mut interner, mut types, record_ty, _, _, projection) = record_root_use_fixture();
    let unit_ty = types.unit();
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: interner.intern("return_record_root"),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(1),
            name: Some(interner.intern("p")),
            ty: record_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Unit,
                ty: unit_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(0)),
            make_span(),
        ),
        return_ty: record_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let mut names = AirNameAllocator::new();
    assert_record_root_use_unsupported(transform_reverse_ad_selected(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &projection,
    ));
}

#[test]
fn transform_selected_record_refuses_call_use_of_root() {
    let (mut interner, mut types, record_ty, tensor_ty, _, projection) = record_root_use_fixture();
    let callee = DefId(20);
    let func_sig_ret = types.tuple(vec![tensor_ty]);
    let callee_companions = FxHashMap::from_iter([(
        callee,
        CalleeCompanionInfo {
            companion_def_id: DefId(21),
            func_sig_ret,
            param_count: 1,
            record_projection: None,
            selected_param_indices: None,
            saves: None,
        },
    )]);
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(10),
        name: interner.intern("call_with_record_root"),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(1),
            name: Some(interner.intern("p")),
            ty: record_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![AirBinding {
                value: AirValueId(1),
                expr: AirExpr::Call {
                    callee,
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
    assert_record_root_use_unsupported(transform_reverse_ad_selected(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &callee_companions,
        &FxHashMap::default(),
        &projection,
    ));
}

#[test]
fn select_vjp_zero_types_and_primitive_scalar_reduction() {
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(4));
    let tensor = types.tensor_with_shape(scalar, shape);
    let mask_ty = types.tensor_with_shape(types.primitive(Primitive::Bool), shape);

    for scalar_slot in [1, 2] {
        let mut names = AirNameAllocator::new();
        let mask = names.value();
        let then_value = names.value();
        let else_value = names.value();
        let result = names.value();
        let upstream = names.value();
        let (then_ty, else_ty) = if scalar_slot == 1 {
            (scalar, tensor)
        } else {
            (tensor, scalar)
        };
        let binding = AirBinding {
            value: result,
            expr: AirExpr::TensorOp {
                op: AirTensorOp::Select,
                args: vec![mask, then_value, else_value],
            },
            ty: tensor,
            span: make_span(),
            role: AirOriginRole::Primal,
        };
        let type_map = FxHashMap::from_iter([
            (mask, mask_ty),
            (then_value, then_ty),
            (else_value, else_ty),
        ]);
        let mut emitted = Vec::new();
        let mut cotangents = FxHashMap::default();
        walk_block_reverse(
            &[binding],
            result,
            upstream,
            &type_map,
            &mut emitted,
            &mut cotangents,
            tensor,
            &mut names,
            &types,
            &FxHashMap::default(),
            &FxHashMap::default(),
            &FxHashMap::default(),
        )
        .expect("select VJP");

        assert!(!cotangents.contains_key(&mask));
        for (slot, branch) in [(1, then_value), (2, else_value)] {
            let contribution = emitted
                .iter()
                .find(|b| {
                    matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Select, args }
                    if args[0] == mask && args[if slot == 1 { 1 } else { 2 }] == upstream)
                })
                .expect("selected branch contribution");
            let AirExpr::TensorOp { args, .. } = &contribution.expr else {
                unreachable!()
            };
            let zero_id = args[if slot == 1 { 2 } else { 1 }];
            let zero = emitted.iter().find(|b| b.value == zero_id).unwrap();
            let literal = if slot == scalar_slot {
                zero
            } else {
                assert_eq!(zero.ty, tensor);
                let AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    args,
                } = &zero.expr
                else {
                    panic!("tensor zero must be a fill");
                };
                assert_eq!(args[0], branch);
                emitted.iter().find(|b| b.value == args[1]).unwrap()
            };
            assert!(matches!(
                literal.expr,
                AirExpr::Literal(AirLiteral::Float(0.0))
            ));
            assert_eq!(literal.ty, scalar);
            let grad = cotangents[&branch];
            if slot == scalar_slot {
                assert!(emitted.iter().any(|b| b.value == grad && b.ty == scalar && matches!(
                    &b.expr, AirExpr::TensorOp { op: AirTensorOp::Sum, args } if args == &[contribution.value]
                )));
            } else {
                assert_eq!(grad, contribution.value);
            }
        }
    }
}

#[test]
fn tanh_and_neg_vjp_preserve_tensor_operand_order() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();
    for op in [AirTensorOp::Tanh, AirTensorOp::Neg] {
        let mut primal = make_mvp_primal(tensor_ty, scalar_ty);
        primal.params.truncate(1);
        primal.body.bindings = vec![
            AirBinding {
                value: AirValueId(2),
                expr: AirExpr::TensorOp {
                    op,
                    args: vec![AirValueId(0)],
                },
                ty: tensor_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
            AirBinding {
                value: AirValueId(4),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::Sum,
                    args: vec![AirValueId(2)],
                },
                ty: scalar_ty,
                span: make_span(),
                role: AirOriginRole::Primal,
            },
        ];
        let companion = transform_reverse_ad(
            &primal,
            &mut AirNameAllocator::new(),
            &types,
            &FxHashMap::default(),
            DefId(100),
            Symbol(42),
            &FxHashMap::default(),
        )
        .expect("transform should succeed");
        let bindings = &companion.body.bindings;
        if op == AirTensorOp::Tanh {
            let sub = bindings
                .iter()
                .find_map(|b| match &b.expr {
                    AirExpr::TensorOp {
                        op: AirTensorOp::Sub,
                        args,
                    } => Some(args),
                    _ => None,
                })
                .expect("tanh VJP subtracts tanh squared");
            let fill = bindings
                .iter()
                .find(|b| b.value == sub[0])
                .expect("subtraction lhs");
            let AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                args,
            } = &fill.expr
            else {
                panic!("subtraction lhs must be broadcast one");
            };
            assert_eq!(fill.ty, tensor_ty);
            assert_eq!(args[0], sub[1], "fill uses the squared tensor shape");
            assert!(bindings.iter().any(|b| b.value == args[1]
                && matches!(b.expr, AirExpr::Literal(AirLiteral::Float(f)) if f == 1.0)));
            let square = bindings
                .iter()
                .find(|b| b.value == sub[1])
                .expect("subtraction rhs");
            let AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args,
            } = &square.expr
            else {
                panic!("subtraction rhs must be tanh squared");
            };
            assert_eq!(args[0], args[1]);
            assert!(bindings.iter().any(|b| b.value == args[0]
                && matches!(
                    b.expr,
                    AirExpr::Unary {
                        op: crate::AirUnOp::Tanh,
                        operand,
                    } if operand == companion.params[0].value
                )));
        } else {
            let negs: Vec<(AirValueId, &[AirValueId])> = bindings
                .iter()
                .filter_map(|b| match &b.expr {
                    AirExpr::TensorOp {
                        op: AirTensorOp::Neg,
                        args,
                    } => Some((b.value, args.as_slice())),
                    _ => None,
                })
                .collect();
            assert_eq!(negs.len(), 2, "replay and upstream negation");
            let input = companion.params[0].value;
            let (replay, _) = negs
                .iter()
                .copied()
                .find(|(_, args)| args.len() == 1 && args[0] == input)
                .expect("replay negates the remapped primal input");
            // The companion replays the primal Neg and then negates the
            // cotangent of its replayed result, not the input again.
            let (grad, grad_args) = negs
                .iter()
                .copied()
                .find(|(value, _)| *value != replay)
                .expect("VJP negation is distinct from the replay");
            assert_eq!(
                grad_args.len(),
                1,
                "VJP negation takes exactly the upstream cotangent"
            );
            let neg_result = bindings
                .iter()
                .find_map(|b| match &b.expr {
                    AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args,
                    } => Some(args[0]),
                    _ => None,
                })
                .expect("replayed forward Sum consumes the replayed Neg");
            let upstream = bindings
                .iter()
                .find_map(|b| match &b.expr {
                    AirExpr::TensorOp {
                        op: AirTensorOp::Fill,
                        args,
                    } if args[0] == neg_result => Some(b.value),
                    _ => None,
                })
                .expect("Sum VJP broadcasts the upstream cotangent of the Neg result");
            assert_eq!(
                grad_args[0], upstream,
                "VJP negation negates the upstream gradient"
            );
            let result = bindings.last().expect("companion result binding");
            let AirExpr::Tuple(elems) = &result.expr else {
                panic!("companion result must be a gradient tuple");
            };
            assert_eq!(elems.len(), 1, "one selected input gradient");
            assert_eq!(
                elems[0], grad,
                "the negated upstream gradient is the input gradient"
            );
        }
    }
}

#[test]
fn nested_type_alias_records_transform_in_reverse_ad() {
    let (mut types, tensor_ty, scalar_ty) = crate::test_support::setup_mul_mean_types(2);
    let mut interner = Interner::new();
    let enc = interner.intern("enc");
    let inner = interner.intern("inner");
    let inline = interner.intern("inline");
    let w = interner.intern("w");
    let unused = interner.intern("unused");
    let v = interner.intern("v");
    let step = interner.intern("step");
    let int_ty = types.primitive(Primitive::Int);

    // 2-level nested alias: `type Weights = record<w: tf32[2]>`,
    // `type Model = record<enc: Weights, step: int>`.
    let weights_body = types.record([(w, tensor_ty)]);
    let weights = types.intern(Type::Alias(DefId(201), weights_body));
    let model2_body = types.record([(enc, weights), (step, int_ty)]);
    let model2 = types.intern(Type::Alias(DefId(202), model2_body));

    let schema2 = RecordLeafSchema::extract(DefId(70), model2, &types, &interner)
        .expect("2-level aliased record schema");
    let projection2 = schema2
        .select(&[Vec::new()], &types)
        .expect("2-level aliased record selection");
    let grad2 = schema2
        .gradient_type(&projection2, &mut types)
        .expect("2-level aliased gradient type");
    let ret2 = types.tuple(vec![grad2]);

    let primal2 = AirFunction {
        id: AirFunctionId(0),
        source: DefId(300),
        name: interner.intern("loss2"),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(70),
            name: Some(interner.intern("m")),
            ty: model2,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(enc),
                    },
                    ty: weights,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Field {
                        object: AirValueId(1),
                        field: crate::AirFieldKey::Name(w),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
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
    let companion2 = transform_reverse_ad_selected(
        &primal2,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(301),
        interner.intern("loss2_bwd"),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &projection2,
    )
    .expect("2-level nested type-aliased record must transform");
    assert_eq!(companion2.return_ty, ret2);

    // 3-level nested alias + mixed inline record + unused floating leaf + non-diff leaf:
    // `type Leaf = record<w: tf32[2], unused: tf32[2]>`,
    // `type Mid = record<inner: Leaf>`,
    // `type Deep = record<enc: Mid, inline: record<v: tf32[2]>, step: int>`.
    let leaf_body = types.record([(w, tensor_ty), (unused, tensor_ty)]);
    let leaf = types.intern(Type::Alias(DefId(203), leaf_body));
    let mid_body = types.record([(inner, leaf)]);
    let mid = types.intern(Type::Alias(DefId(204), mid_body));
    let inline_rec = types.record([(v, tensor_ty)]);
    let deep_body = types.record([(enc, mid), (inline, inline_rec), (step, int_ty)]);
    let deep = types.intern(Type::Alias(DefId(205), deep_body));

    let schema3 = RecordLeafSchema::extract(DefId(71), deep, &types, &interner)
        .expect("3-level mixed aliased record schema");
    let projection3 = schema3
        .select(&[Vec::new()], &types)
        .expect("3-level mixed aliased record selection");
    let grad3 = schema3
        .gradient_type(&projection3, &mut types)
        .expect("3-level mixed aliased gradient type");
    let ret3 = types.tuple(vec![grad3]);

    let primal3 = AirFunction {
        id: AirFunctionId(0),
        source: DefId(302),
        name: interner.intern("loss3"),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(71),
            name: Some(interner.intern("m")),
            ty: deep,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(enc),
                    },
                    ty: mid,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::Field {
                        object: AirValueId(1),
                        field: crate::AirFieldKey::Name(inner),
                    },
                    ty: leaf,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::Field {
                        object: AirValueId(2),
                        field: crate::AirFieldKey::Name(w),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::Field {
                        object: AirValueId(0),
                        field: crate::AirFieldKey::Name(inline),
                    },
                    ty: inline_rec,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::Field {
                        object: AirValueId(4),
                        field: crate::AirFieldKey::Name(v),
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(6),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(3), AirValueId(5)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(7),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args: vec![AirValueId(6)],
                    },
                    ty: scalar_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(7)),
            make_span(),
        ),
        return_ty: scalar_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    let companion3 = transform_reverse_ad_selected(
        &primal3,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(303),
        interner.intern("loss3_bwd"),
        &FxHashMap::default(),
        &FxHashMap::default(),
        &projection3,
    )
    .expect("3-level nested + mixed inline aliased record must transform");
    assert_eq!(companion3.return_ty, ret3);
}
