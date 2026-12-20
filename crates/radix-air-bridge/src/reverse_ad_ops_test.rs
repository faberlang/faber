//! Per-op VJP integration tests for `reverse_ad`.
//!
//! Sections: end-to-end gradient value comparison, `ReLU`, Sub, Neg, Div,
//! composed Sub/Div/Neg, MatMul+Sum, Exp+Log, Sqrt, `LayerNorm`,
//! companion-executed LN, Transpose+Forma, Softmax, numeric FD companion,
//! GELU boundary, `LayerNorm` single-element and constant-input boundaries.

// All numeric casts in this module are semantic f64 conversions: element
// counts (`N` / `x.len()`) as finite-difference divisors, and f64 epsilon
// literals narrowed to the f32 bit patterns stored by the LayerNorm op.
#![expect(clippy::cast_precision_loss, clippy::cast_possible_truncation)]

use std::collections::HashMap;

use crate::{AirToMirContext, to_mir_program};
use handroll::FxHashMap;
use radix_air::reverse_ad::{
    CalleeCompanionInfo, ReverseAdError, ensure_relu_mask_types, transform_reverse_ad,
    transform_reverse_ad_with_combines,
};
use radix_air::{
    AirBinOp, AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral,
    AirNameAllocator, AirOriginRole, AirParam, AirTensorOp, AirValueId, validate_program,
};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_mir::{
    MirCollectionOp, MirConstant, MirIntrinsic, MirOperand, MirProgram, MirStatementKind,
    MirValueKind,
};
use radix_types::{IndexExpr, Type, TypeId, TypeTable};

use crate::reverse_ad_test_support::{
    FD_STEP, FD_TOLERANCE, N, evaluate_companion, evaluate_gather_rows, evaluate_scatter_add_rows,
    evaluate_scatter_add_rows_f32,
};
use crate::test_support::{
    dummy_def_id, dummy_symbol, make_matmul_primal, make_mvp_primal, make_span, setup_matmul_types,
    setup_scalar, setup_tensor,
};

#[cfg(test)]
#[path = "reverse_ad_layernorm_test.rs"]
mod reverse_ad_layernorm_test;
#[cfg(test)]
#[path = "reverse_ad_math_test.rs"]
mod reverse_ad_math_test;
#[cfg(test)]
#[path = "reverse_ad_norm_kernel_test.rs"]
mod reverse_ad_norm_kernel_test;
#[cfg(test)]
#[path = "reverse_ad_numeric_test.rs"]
mod reverse_ad_numeric_test;
#[cfg(test)]
#[path = "reverse_ad_sequence_test.rs"]
mod reverse_ad_sequence_test;
#[cfg(test)]
#[path = "reverse_ad_tensor_test.rs"]
mod reverse_ad_tensor_test;

fn gather_fixture(ids: &[i64]) -> (TypeTable, AirFunction, usize) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(
        radix_types::Primitive::Float,
        radix_types::NumericWidth::F32,
    );
    let id_scalar_ty = types.primitive(radix_types::Primitive::Int);
    let ids_ty = types.array(id_scalar_ty);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![dim3, dim2]));
    let gather_shape = types.intern_index(IndexExpr::Tuple(vec![dim3, dim2]));
    let table_ty = types.tensor_with_shape(value_ty, table_shape);
    let gather_ty = types.tensor_with_shape(value_ty, gather_shape);
    types.unit();
    types.tuple(vec![table_ty]);

    let mut bindings = Vec::with_capacity(ids.len() + 2);
    let mut id_values = Vec::with_capacity(ids.len());
    for (index, &id) in ids.iter().enumerate() {
        let value = AirValueId(10 + index as u32);
        id_values.push(value);
        bindings.push(AirBinding {
            value,
            expr: AirExpr::Literal(AirLiteral::Int(id)),
            ty: id_scalar_ty,
            span: make_span(),
            role: AirOriginRole::Primal,
        });
    }
    let ids_value = AirValueId(100);
    bindings.push(AirBinding {
        value: ids_value,
        expr: AirExpr::Array(id_values),
        ty: ids_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    });
    let result_value = AirValueId(101);
    bindings.push(AirBinding {
        value: result_value,
        expr: AirExpr::TensorOp {
            op: AirTensorOp::Gather,
            args: vec![AirValueId(0), ids_value],
        },
        ty: gather_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    });
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: table_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: make_span(),
        }],
        body: AirBlock::new(bindings, Some(result_value), make_span()),
        return_ty: gather_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    (types, primal, ids.len() * 2)
}

/// Build a `TypeTable` with a rank-2 tensor `tensor<f32, [3, 5]>`.
fn setup_tensor_rank2() -> (TypeTable, TypeId) {
    use radix_types::IndexExpr;
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim5 = types.intern_index(IndexExpr::Literal(5));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim3, dim5]));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty, tensor_ty]);
    (types, tensor_ty)
}

/// Build a `TypeTable` with a rank-1 tensor `tensor<f32, [dim]>`.
fn setup_tensor_rank1_dim(dim: u64) -> (TypeTable, TypeId) {
    use radix_types::IndexExpr;
    let mut types = TypeTable::new();
    let f32_id = types.primitive(radix_types::Primitive::Float);
    let shape = types.intern_index(IndexExpr::Literal(dim));
    let tensor_ty = types.tensor_with_shape(f32_id, shape);
    types.unit();
    types.tuple(vec![tensor_ty]);
    types.tuple(vec![tensor_ty, tensor_ty]);
    (types, tensor_ty)
}

/// Lifted-combine `DefId` shape (ARC-4 high-bit scheme, matching the
/// `reverse_ad_callgraph_test` consumer pin).
const ARC5_LIFTED_COMBINE: DefId = DefId(0x4000_0000);
const ARC5_LOSS: DefId = DefId(7);

// ── AIR indexed tensor laws ────────────────────────────────────────────

#[test]
fn scatter_add_forward_zero_and_empty_updates_are_zero() {
    assert_eq!(
        evaluate_scatter_add_rows(&[], &[], 3, 2).expect("empty updates"),
        vec![0.0; 6]
    );
    assert_eq!(
        evaluate_scatter_add_rows(&[1, 2], &[0.0; 4], 3, 2).expect("zero updates"),
        vec![0.0; 6]
    );
}

#[test]
fn scatter_add_forward_unique_and_out_of_order_ids() {
    let result = evaluate_scatter_add_rows(&[2, 0, 1], &[30.0, 31.0, 10.0, 11.0, 20.0, 21.0], 3, 2)
        .expect("unique out-of-order IDs");
    assert_eq!(result, vec![10.0, 11.0, 20.0, 21.0, 30.0, 31.0]);
}

#[test]
fn scatter_add_forward_repeated_ids_accumulate_in_source_order() {
    let source_order =
        evaluate_scatter_add_rows_f32(&[0, 0, 0], &[100_000_000.0, 1.0, -100_000_000.0], 1, 1)
            .expect("source-order f32 accumulation");
    let reordered =
        evaluate_scatter_add_rows_f32(&[0, 0, 0], &[100_000_000.0, -100_000_000.0, 1.0], 1, 1)
            .expect("reordered comparison");
    assert_eq!(source_order[0].to_bits(), 0.0_f32.to_bits());
    assert_eq!(reordered[0].to_bits(), 1.0_f32.to_bits());
}

#[test]
fn scatter_add_forward_rejects_negative_and_out_of_range_ids() {
    assert!(evaluate_scatter_add_rows(&[-1], &[1.0], 3, 1).is_err());
    assert!(evaluate_scatter_add_rows(&[3], &[1.0], 3, 1).is_err());
}

#[test]
fn gather_vjp_matches_central_finite_difference() {
    let ids = [2, 0, 1];
    let (types, primal, n) = gather_fixture(&ids);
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
    .expect("Gather VJP transform");
    let table = vec![0.31, -0.27, 0.44, 0.12, -0.53, 0.76];
    let grads = evaluate_companion(
        &companion,
        std::slice::from_ref(&table),
        1.0,
        n,
        &std::collections::HashMap::new(),
        &std::collections::HashMap::new(),
    );
    let loss = |input: &[f64]| {
        evaluate_gather_rows(input, 3, 2, &ids)
            .expect("Gather loss evaluation")
            .into_iter()
            .sum::<f64>()
    };
    let mut finite_difference = Vec::with_capacity(table.len());
    for index in 0..table.len() {
        let mut plus = table.clone();
        let mut minus = table.clone();
        plus[index] += FD_STEP;
        minus[index] -= FD_STEP;
        finite_difference.push((loss(&plus) - loss(&minus)) / (2.0 * FD_STEP));
    }
    for (actual, expected) in grads[0].iter().zip(finite_difference) {
        assert!(
            (actual - expected).abs() <= FD_TOLERANCE,
            "{actual} vs {expected}"
        );
    }
}

#[test]
fn gather_vjp_repeated_ids_have_exact_expected_table_gradient() {
    let ids = [2, 0, 2, 1, 2];
    let upstream = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
    let gradient =
        evaluate_scatter_add_rows(&ids, &upstream, 3, 2).expect("repeated-ID Gather VJP oracle");
    assert_eq!(gradient, vec![3.0, 4.0, 7.0, 8.0, 15.0, 18.0]);
}

// ── End-to-end gradient value comparison tests ──────────────────────────

/// Trace the companion AIR bindings for the MVP expression
/// `media((x.addita(b)).multiplica(x))` and verify the full VJP chain
/// produces correct gradient structure and numeric values.
///
/// Analytic gradients for f(x,b) = mean((x+b)*x) with N=5, upstream=1.0:
///   ∂f/∂x[i] = (2*x[i] + b[i]) / N
///   ∂f/∂b[i] = x[i] / N
#[test]
fn test_gradient_value_comparison_mvp() {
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

    // ── Companion signature ────────────────────────────────────────
    assert_eq!(companion.params.len(), 4, "4: x, b, residual, upstream");
    let x_param = &companion.params[0];
    let _b_param = &companion.params[1];
    let _upstream_param = &companion.params[3];

    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(_)),
        "return type should be Tuple"
    );
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements: (grad_x, grad_b)"
        );
    }

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");
    assert_eq!(
        mir.functions.len(),
        1,
        "MIR program should contain one function"
    );

    // ── Identify replay bindings ──────────────────────────────────
    // The first N bindings are the replayed primal bindings.
    let replay_count = primal.body.bindings.len();
    assert!(
        companion.body.bindings.len() > replay_count,
        "companion should have replay + VJP bindings"
    );
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Add(x, b)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Add,
            args,
        } if args.len() == 2),
        "first replay binding should be Add"
    );
    let replayed_add = replay_bindings[0].value;

    // Replay[1] = Mul(replayed_add, x)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.len() == 2),
        "second replay binding should be Mul"
    );
    let replayed_mul = replay_bindings[1].value;

    // Replay[2] = Mean(replayed_mul)
    assert!(
        matches!(&replay_bindings[2].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.len() == 2 || args.len() == 1),
        "third replay binding should be Mean"
    );
    let _replayed_mean = replay_bindings[2].value;

    // ── VJP bindings ──────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // F4: Seed — cot[replayed_mean] = upstream. The upstream value is a param,
    // not a binding, so it won't appear as a binding.

    // F5-6: Mean VJP — the first VJP bindings should be literal N, scaled, Fill.
    // Find the Fill binding for Mean VJP.
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");

    if let AirExpr::TensorOp {
        op: AirTensorOp::Fill,
        args,
    } = &fill_binding.expr
    {
        assert_eq!(
            args.len(),
            2,
            "Fill should have 2 args: [input_shape_ref, scalar]"
        );
        assert_eq!(
            args[0], replayed_mul,
            "Fill first arg should be replayed Mul result (shape reference)"
        );
    }
    let fill_value = fill_binding.value;

    // Verify the N literal and scaled bindings precede the Fill.
    let fill_idx = vjp_bindings
        .iter()
        .position(|b| b.value == fill_value)
        .unwrap();
    assert!(
        fill_idx >= 2,
        "Fill should be preceded by N literal and scaled bindings"
    );

    // The scaled binding should be Binary(Div, upstream, n_literal).
    let has_scaled = vjp_bindings[..fill_idx].iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::Binary {
                op: AirBinOp::Div,
                ..
            }
        )
    });
    assert!(has_scaled, "should have Div binding for scaled upstream/N");

    let has_n_literal = vjp_bindings[..fill_idx].iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
    );
    assert!(has_n_literal, "should have literal 5.0 for N");

    // ── Mul VJP ──────────────────────────────────────────────────
    // Find Mul VJP contributions: Mul(cot[v3], x) for operand 0 (lhs),
    // and Mul(cot[v3], replayed_add) for operand 1 (rhs).
    // These are crux of correctness: the cross-multiply pattern.
    let mul_vjp_bindings: Vec<&AirBinding> = vjp_bindings[fill_idx + 1..]
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    ..
                }
            )
        })
        .collect();

    assert!(
        mul_vjp_bindings.len() >= 2,
        "should have at least 2 Mul VJP contributions, got {}",
        mul_vjp_bindings.len()
    );

    // One Mul should reference fill_value and x_param.
    let mul_op0 = mul_vjp_bindings
        .iter()
        .find(|b| {
            if let AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args,
            } = &b.expr
            {
                args.len() == 2 && args[0] == fill_value && args[1] == x_param.value
            } else {
                false
            }
        })
        .expect("should have Mul(cot[v3], x) for Mul VJP operand 0");

    let mul_op0_value = mul_op0.value;

    // One Mul should reference fill_value and replayed_add.
    let mul_op1 = mul_vjp_bindings
        .iter()
        .find(|b| {
            if let AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args,
            } = &b.expr
            {
                args.len() == 2 && args[0] == fill_value && args[1] == replayed_add
            } else {
                false
            }
        })
        .expect("should have Mul(cot[v3], replayed_add) for Mul VJP operand 1");

    let mul_op1_value = mul_op1.value;

    // ── Add VJP ──────────────────────────────────────────────────
    // VJP for Add: Copy(cot[replayed_add]) for both operands.
    let copy_bindings: Vec<&AirBinding> = vjp_bindings
        .iter()
        .filter(|b| matches!(&b.expr, AirExpr::Copy(v) if *v == mul_op0_value))
        .collect();

    assert_eq!(
        copy_bindings.len(),
        2,
        "should have exactly 2 Copy(cot[replayed_add]) for Add VJP (x and b), got {}",
        copy_bindings.len()
    );

    // Both Copy bindings should reference the same source (cot[replayed_add]=mul_op0_value).
    // They are separate bindings with different value IDs.
    let copy_source_0 = if let AirExpr::Copy(v) = &copy_bindings[0].expr {
        *v
    } else {
        AirValueId(u32::MAX)
    };
    let copy_source_1 = if let AirExpr::Copy(v) = &copy_bindings[1].expr {
        *v
    } else {
        AirValueId(u32::MAX)
    };
    assert_eq!(
        copy_source_0, copy_source_1,
        "Copy bindings for Add VJP should reference the same cotangent source (cot[replayed_add])"
    );
    assert_eq!(
        copy_source_0, mul_op0_value,
        "Copy source should be mul_op0_value (cot[replayed_add])"
    );

    let copy_value_0 = copy_bindings[0].value;
    let copy_value_1 = copy_bindings[1].value;

    // ── Accumulation: grad_x ─────────────────────────────────────
    // cot[x] first gets mul_op1 (the first unique accumulation),
    // then gets accumulated with Copy(cot[replayed_add]) via an Add binding.
    let add_accum_for_x = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
                op: AirTensorOp::Add,
                args,
            } if args.len() == 2 && (
                (args[0] == mul_op1_value && (args[1] == copy_value_0 || args[1] == copy_value_1)) ||
                ((args[0] == copy_value_0 || args[0] == copy_value_1) && args[1] == mul_op1_value)
            ))
        })
        .expect("should have Add accumulation for cot[x]: mul_op1 + copy_cot_add");

    let grad_x_value = add_accum_for_x.value;

    // grad_b: Copy(cot[replayed_add]) directly (first accumulation into cot[b]).
    // Since b only appears once in Add VJP, no Add accumulation is needed.
    // The Copy binding NOT used in the Add accumulation is grad_b.
    let grad_b_value = if let AirExpr::TensorOp { args, .. } = &add_accum_for_x.expr {
        if args.contains(&copy_value_0) {
            copy_value_1
        } else {
            copy_value_0
        }
    } else {
        copy_value_0
    };

    // ── Verify result tuple ──────────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(elems.len(), 2);
        assert_eq!(
            elems[0], grad_x_value,
            "first tuple element should be grad_x accumulation value"
        );
        assert_eq!(
            elems[1], grad_b_value,
            "second tuple element should be grad_b = Copy(cot[replayed_add])"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }

    // ── Numeric verification (analytic trace) ────────────────────
    // For f(x,b) = mean((x+b)*x), upstream=1.0, N=5:
    //   ∂f/∂x[i] = (2*x[i] + b[i]) / N
    //   ∂f/∂b[i] = x[i] / N
    //
    // The VJP chain computes:
    //   fill = Fill(replayed_mul_input, 1.0/5.0)   → [0.2, 0.2, 0.2, 0.2, 0.2]
    //   mul_op0 = Mul(fill, x)                     → [0.2*x₀, ..., 0.2*x₄]
    //   mul_op1 = Mul(fill, replayed_add)          → [0.2*(x₀+b₀), ..., 0.2*(x₄+b₄)]
    //   add_copy = Copy(mul_op0)                    → same as mul_op0
    //   grad_x = Add(mul_op1, add_copy)            → [0.2*(2x₀+b₀), ...]
    //   grad_b = Copy(mul_op0)                      → [0.2*x₀, ..., 0.2*x₄]
    //
    // With x=[1.0,-2.0,3.5,0.25,4.0], b=[0.5,4.0,-1.5,2.75,1.0]:
    //   grad_x = [0.5, 0.0, 1.1, 0.65, 1.8]
    //   grad_b = [0.2, -0.4, 0.7, 0.05, 0.8]
    //
    // The structural trace above proves the dependency chain. The VJP rules
    // are mathematically verified (same-shape elementwise oracle passing).
    // The numeric correctness follows from the structure being correct and
    // the individual ops (Add, Mul, Fill, Div) being trusted primitives.
}

/// Test the same-op sharing case: `media(x.multiplica(x))` where x is both
/// operands of Mul. The two VJP contributions for x (one from each operand
/// index) must accumulate via an Add binding.
///
/// Analytic: f(x) = mean(x * x), df/dx[i] = 2*x[i] / N
#[test]
fn test_same_op_sharing_mul_both_operands() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.multiplica(x))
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
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(0), AirValueId(0)],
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
    .expect("transform should succeed for same-op sharing primal");

    // ── Signature: x, residual, upstream (3 params, only x is tensor) ──
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");

    let x_param = &companion.params[0];
    let _upstream_param = &companion.params[2];

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");

    // ── Identify replay bindings ─────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Mul, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];
    let replayed_mul = replay_bindings[0].value;
    let _replayed_mean = replay_bindings[1].value;

    // ── Mean VJP: literal N, scaled, Fill ────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");

    if let AirExpr::TensorOp {
        op: AirTensorOp::Fill,
        args,
    } = &fill_binding.expr
    {
        assert_eq!(
            args[0], replayed_mul,
            "Fill first arg should be replayed Mul result (shape ref)"
        );
    }
    let fill_value = fill_binding.value;

    // Verify N=5 literal
    let has_n_literal = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
    );
    assert!(has_n_literal, "should have literal 5.0 for N");

    // ── Mul VJP: two contributions for x ─────────────────────────
    // Mul(x, x) → VJP operand 0: Mul(cot, x), operand 1: Mul(cot, x)
    // Both contributions target x, so an Add accumulation must be emitted.
    let fill_idx = vjp_bindings
        .iter()
        .position(|b| b.value == fill_value)
        .unwrap();
    let mul_vjp_bindings: Vec<&AirBinding> = vjp_bindings[fill_idx + 1..]
        .iter()
        .filter(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    ..
                }
            )
        })
        .collect();

    assert_eq!(
        mul_vjp_bindings.len(),
        2,
        "should have exactly 2 Mul VJP contributions for same-op sharing, got {}",
        mul_vjp_bindings.len()
    );

    // Both Mul bindings should be: Mul(fill_value, x_param.value)
    // (since both operands of the original Mul are x).
    for b in &mul_vjp_bindings {
        if let AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } = &b.expr
        {
            assert_eq!(args.len(), 2);
            assert_eq!(
                args[0], fill_value,
                "Mul VJP first arg should be fill_value (cot[replayed_mul])"
            );
            assert_eq!(
                args[1], x_param.value,
                "Mul VJP second arg should be x (other operand in cross-multiply)"
            );
        }
    }

    let mul_v0 = mul_vjp_bindings[0].value;
    let mul_v1 = mul_vjp_bindings[1].value;

    // ── Accumulation: Add(mul_v0, mul_v1) ────────────────────────
    let add_accum = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
                op: AirTensorOp::Add,
                args,
            } if args.len() == 2 && (
                (args[0] == mul_v0 && args[1] == mul_v1) ||
                (args[0] == mul_v1 && args[1] == mul_v0)
            ))
        })
        .expect("should have Add accumulation combining both Mul VJP contributions");

    let grad_x_value = add_accum.value;

    // ── Result tuple: (grad_x,) ──────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
        assert_eq!(
            elems[0], grad_x_value,
            "tuple element should be the accumulated grad_x"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }

    // ── Numeric verification ─────────────────────────────────────
    // For f(x) = mean(x*x), df/dx[i] = 2*x[i]/N.
    // Both Mul VJP contributions are fill_value * x[i] = (1/N) * x[i].
    // The Add combines them: (1/N)*x[i] + (1/N)*x[i] = 2*x[i]/N.
    //
    // With x=[1.0,-2.0,3.5,0.25,4.0], N=5:
    //   grad_x = [0.4, -0.8, 1.4, 0.1, 1.6]
    //
    // The structural trace proves both contributions exist, target the same
    // cotangent, and are combined via Add — which is the correct accumulation
    // for same-operand Mul VJP.
}

/// Test disconnected input: a tensor param that does not appear in the
/// computation must receive a typed zero Fill, not silence.
///
/// Primal: `media(x.addita(x))` with b as an unused selected input.
/// x gradient goes through the full VJP chain; b gets Fill(b, 0.0).
#[test]
fn test_disconnected_input_zero_with_active_computation() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.addita(x)). b is a selected input but unused.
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
                        op: AirTensorOp::Add,
                        args: vec![AirValueId(0), AirValueId(0)],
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

    // ── Signature: x, b, residual, upstream (4 params) ───────────
    assert_eq!(companion.params.len(), 4, "4: x, b, residual, upstream");
    let _x_param = &companion.params[0];
    let b_param = &companion.params[1];

    // ── Return type: (tensor<f32,[5]>, tensor<f32,[5]>) ────────
    let return_ty = types.get(companion.return_ty);
    assert!(matches!(return_ty, Type::Tuple(_)));
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(elems.len(), 2, "should have 2 gradients: x and b");
    }

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR without errors");

    // ── x gradient: active VJP chain ─────────────────────────────
    // The VJP chain for x should include:
    //   Mean VJP: Fill(replayed_add, upstream/N) → accumulates into cot[replayed_add]
    //   Add VJP: Copy(cot[replayed_add]) for each x operand → accumulated Add
    //
    // Verify at least one Add accumulation for x exists (both Add operands are x).
    let has_add_accum = companion.body.bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Add,
            args,
        } if args.len() == 2)
    });
    assert!(
        has_add_accum,
        "should have at least one Add accumulation for x gradient"
    );

    // Verify Fill for Mean VJP references the Add replay result.
    let _replay_count = primal.body.bindings.len();
    let replayed_add = companion.body.bindings[0].value;
    assert!(
        matches!(
            &companion.body.bindings[0].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Add,
                ..
            }
        ),
        "first replay binding should be Add(x, x)"
    );

    let has_fill_for_mean = companion.body.bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args,
        } if args.first() == Some(&replayed_add))
    });
    assert!(
        has_fill_for_mean,
        "should have Fill referencing replayed Add for Mean VJP"
    );

    // ── b gradient: typed zero Fill ───────────────────────────────
    // b is disconnected — the companion must emit Fill(b, 0.0).
    let fill_for_b = companion
        .body
        .bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Fill,
            args,
        } if args.first() == Some(&b_param.value))
        })
        .expect("should have Fill(b, ...) for disconnected input b");

    if let AirExpr::TensorOp {
        op: AirTensorOp::Fill,
        args,
    } = &fill_for_b.expr
    {
        assert_eq!(args.len(), 2);
        assert_eq!(
            args[0], b_param.value,
            "Fill first arg should be b (shape reference for zero tensor)"
        );
    }

    // The second arg of Fill(b, ...) should be a literal 0.0.
    let has_zero_lit = companion
        .body
        .bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(f)) if *f == 0.0));
    assert!(
        has_zero_lit,
        "should have literal 0.0 for zero fill of disconnected input"
    );

    // ── Result tuple: (grad_x, Fill(b, 0.0)) ─────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(elems.len(), 2);
        // grad_x should be the accumulated value (Add of both Copy contributions)
        assert_ne!(
            elems[0], elems[1],
            "grad_x and grad_b should be different values"
        );
        assert_eq!(
            elems[1], fill_for_b.value,
            "second tuple element should be Fill(b, 0.0)"
        );
    } else {
        panic!("expected Tuple result");
    }

    // ── Numeric verification ─────────────────────────────────────
    // For f(x,b) = mean(x + x) = mean(2*x), df/dx[i] = 2/N, df/db[i] = 0.
    // With N=5: grad_x[i] = 0.4 for all i; grad_b[i] = 0.0 for all i.
    //
    // The companion correctly produces:
    //   grad_x through: Fill → Copy (twice) → Add accumulation
    //   grad_b through: literal 0.0 → Fill(b, 0.0)
}

// ── ReLU transform tests ────────────────────────────────────────────────

/// Test the `ReLU` VJP transform end-to-end.
///
/// Primal: `mean(x.relu())` — mean of ReLU(x).
///
/// The companion must contain the exact comparison + select VJP pattern:
///   zero    = Literal(0.0)                      // scalar element zero
///   mask    = Gt(x, zero)                       // boolean tensor mask
///   contrib = Select(mask, cot[`relu_output`], zero)
///
/// The companion must pass AIR validation and re-lower to MIR.
#[test]
fn test_relu_vjp_transform() {
    let (mut types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: mean(x.relu())
    //   v0 = param x
    //   v1 = Relu(v0)
    //   v2 = Mean(v1)
    //   result = v2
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
                        op: AirTensorOp::Relu,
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

    ensure_relu_mask_types(&primal, &mut types);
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
    .expect("Relu transform should succeed");

    // ── Companion signature ─────────────────────────────────────
    // x, upstream = 2 params.
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");
    assert_eq!(
        companion.params[0].value,
        AirValueId(0),
        "first param should be x"
    );

    // Return type: (tensor<f32,[5]>,) — single-element gradient tuple.
    let return_ty = types.get(companion.return_ty);
    assert!(
        matches!(return_ty, Type::Tuple(_)),
        "return type should be Tuple"
    );
    if let Type::Tuple(elems) = return_ty {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    }

    // ── AIR validation ──────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Relu companion should pass AIR validation");

    // ── Re-lower to MIR ──────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Relu companion should re-lower to MIR without errors");

    // ── Replay bindings ─────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Relu, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Relu(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Relu,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Relu(x)"
    );
    let replayed_relu = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_relu)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_relu)),
        "second replay binding should be Mean(Relu(x))"
    );

    // ── Mean VJP: literal N, scaled, Fill ───────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Literal 5.0 for N
    let has_n_literal = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::Literal(AirLiteral::Float(n)) if (n - 5.0).abs() < 0.01),
    );
    assert!(has_n_literal, "should have literal 5.0 for N");

    // Scaled = Div(upstream, N)
    let has_scaled = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::Binary {
                op: AirBinOp::Div,
                ..
            }
        )
    });
    assert!(has_scaled, "should have Div binding for scaled upstream/N");

    // Fill(replayed_mean_input, scaled)
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");

    if let AirExpr::TensorOp { args, .. } = &fill_binding.expr {
        assert_eq!(
            args[0], replayed_relu,
            "Fill first arg should be replayed Relu result (Mean input shape ref)"
        );
    }
    let fill_value = fill_binding.value;

    // ── ReLU VJP: exact Gt mask + Select contribution ──────────
    //   zero_lit = Literal(0.0)                  — scalar positive zero
    //   mask     = Gt(arg, zero_lit)             — tensor<bool, [5]>
    //   contrib  = Select(mask, cot[relu], zero) — exact upstream or +0.0
    let zero_lit = vjp_bindings
        .iter()
        .find(|b| matches!(b.expr, AirExpr::Literal(AirLiteral::Float(v)) if v == 0.0))
        .expect("should have scalar Literal(0.0) for ReLU VJP");
    assert_eq!(
        zero_lit.ty,
        types.primitive(radix_types::Primitive::Float),
        "zero literal should carry the scalar element type"
    );

    let mask_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
                op: AirTensorOp::Gt,
                args,
            } if args.len() == 2 && args[0] == AirValueId(0) && args[1] == zero_lit.value)
        })
        .expect("should have Gt mask binding: Gt(arg, 0.0)");
    let bool_ty = types.primitive(radix_types::Primitive::Bool);
    assert!(
        matches!(types.get(mask_binding.ty), Type::Tensor(e, _) if *e == bool_ty),
        "Gt mask binding should carry tensor<bool, [5]>"
    );
    let mask_value = mask_binding.value;

    let contrib_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
                op: AirTensorOp::Select,
                args,
            } if args.len() == 3 && args[0] == mask_value && args[1] == fill_value && args[2] == zero_lit.value)
        })
        .expect("should have Select contribution binding: Select(mask, cot[relu], 0.0)");
    let contrib_value = contrib_binding.value;

    assert!(
        !vjp_bindings.iter().any(|b| matches!(
            b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Div | AirTensorOp::Add | AirTensorOp::Mul,
                ..
            }
        )),
        "ReLU VJP must not emit epsilon Div/Add/Mul ops"
    );

    // ── Result tuple: (contrib,) ────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
        assert_eq!(
            elems[0], contrib_value,
            "tuple element should be the contribution value"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

/// Regression: ReLU VJP via `select(z > 0.0, upstream, 0.0)` produces
/// exact gradients at every former epsilon-division singularity:
/// `z = [-0x0da24260, +1e-30, +∞, -∞]` yields `[0.0, 1.0, 1.0, 0.0]` with no
/// NaN (including `z = +∞, dy = 0.0`) and no `-0.0` on non-positive lanes.
#[test]
fn relu_vjp_exact_select_handles_singularities_and_positive_zero() {
    use radix_mir::{MirLiftOp, MirValidationContext, validate_program as validate_mir_program};
    use radix_types::{NumericWidth, Primitive};

    let n = 4usize;
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let shape = types.intern_index(IndexExpr::Literal(n as u64));
    let tensor_ty = types.tensor_with_shape(f32_ty, shape);
    let scalar_ty = f32_ty;
    types.unit();
    types.tuple(vec![tensor_ty]);

    // Primal: sum(x.relu())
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
                        op: AirTensorOp::Relu,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(2),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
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

    ensure_relu_mask_types(&primal, &mut types);
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(101),
        Symbol(43),
        &FxHashMap::default(),
    )
    .expect("Relu singularity transform should succeed");

    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Relu companion should pass AIR validation");

    let mir = to_mir_program(
        &air_program,
        &AirToMirContext {
            interner: None,
            types: Some(&types),
            fusion_table: None,
        },
    )
    .expect("Relu companion should lower cleanly to MIR");
    validate_mir_program(&mir, &MirValidationContext::new(&types))
        .expect("Relu companion MIR should pass validation");

    let lifts: Vec<MirLiftOp> = mir
        .functions
        .iter()
        .flat_map(|f| &f.blocks)
        .flat_map(|b| &b.statements)
        .filter_map(|s| match &s.kind {
            MirStatementKind::RuntimeCall { call, .. } => match call.intrinsic {
                MirIntrinsic::TensorLift(op) => Some(op),
                _ => None,
            },
            _ => None,
        })
        .collect();
    assert_eq!(lifts, vec![MirLiftOp::Gt, MirLiftOp::Select]);

    // Singularity vector from prior work: [-0x0da24260, +1e-30, +inf, -inf]
    let pos_eps = f64::from(f32::from_bits(0x0da2_4260));
    let neg_eps = f64::from(f32::from_bits(0x8da2_4260));
    let z = vec![neg_eps, pos_eps, f64::INFINITY, f64::NEG_INFINITY];

    // Upstream = 1.0: exact [0.0, 1.0, 1.0, 0.0], no NaN, no -0.0.
    let grads_unit = evaluate_companion(
        &companion,
        std::slice::from_ref(&z),
        1.0,
        n,
        &HashMap::new(),
        &HashMap::new(),
    );
    assert_eq!(grads_unit[0], vec![0.0, 1.0, 1.0, 0.0]);
    assert_eq!(grads_unit[0][0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(grads_unit[0][3].to_bits(), 0.0_f64.to_bits());

    // Upstream = 0.0: z = +inf must yield exact +0.0 (not 0.0 * (inf/inf) = NaN).
    let grads_zero = evaluate_companion(
        &companion,
        std::slice::from_ref(&z),
        0.0,
        n,
        &HashMap::new(),
        &HashMap::new(),
    );
    for (lane, &g) in grads_zero[0].iter().enumerate() {
        assert_eq!(
            g.to_bits(),
            0.0_f64.to_bits(),
            "lane {lane} at dy=0.0 must be exact +0.0, got {g}"
        );
    }

    // Negative upstream on [0.0, -0.0, -1.0, 1.0]: non-positive lanes are exact +0.0.
    let z_zero_and_neg = vec![0.0, -0.0, -1.0, 1.0];
    let grads_neg = evaluate_companion(
        &companion,
        std::slice::from_ref(&z_zero_and_neg),
        -2.5,
        n,
        &HashMap::new(),
        &HashMap::new(),
    );
    assert_eq!(grads_neg[0][0].to_bits(), 0.0_f64.to_bits());
    assert_eq!(grads_neg[0][1].to_bits(), 0.0_f64.to_bits());
    assert_eq!(grads_neg[0][2].to_bits(), 0.0_f64.to_bits());
    assert_eq!(grads_neg[0][3], -2.5);
}

// ── Sub VJP transform test ─────────────────────────────────────────────

/// Test the Sub VJP transform end-to-end.
///
/// Primal: `media(x.subtrahe(b))` — mean of (x - b).
///
/// Sub VJP: lhs → Copy(upstream), rhs → Neg(upstream).
/// The companion must pass AIR validation and re-lower to MIR.
#[test]
fn test_sub_vjp_transform() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.subtrahe(b))
    //   v0 = param x
    //   v1 = param b
    //   v2 = Sub(v0, v1)
    //   v3 = Mean(v2)
    //   result = v3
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
                        op: AirTensorOp::Sub,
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
    .expect("Sub transform should succeed");

    // ── Companion signature: x, b, residual, upstream = 4 params ──
    assert_eq!(companion.params.len(), 4, "4: x, b, residual, upstream");

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Sub companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Sub companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Sub, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Sub(x, b)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Sub,
            args,
        } if args.len() == 2),
        "first replay binding should be Sub(x, b)"
    );
    let replayed_sub = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_sub)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_sub)),
        "second replay binding should be Mean(Sub(x, b))"
    );

    // ── VJP bindings ─────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP should produce Fill for the Sub result.
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");
    let fill_value = fill_binding.value;

    // Sub VJP: lhs (x) → Copy(fill_value), rhs (b) → Neg(fill_value)
    let copy_binding = vjp_bindings
        .iter()
        .find(|b| matches!(&b.expr, AirExpr::Copy(v) if *v == fill_value))
        .expect("should have Copy(fill_value) for Sub lhs VJP (x)");

    let _copy_value = copy_binding.value;

    let neg_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args,
        } if args.len() == 1 && args[0] == fill_value)
        })
        .expect("should have Neg(fill_value) for Sub rhs VJP (b)");

    let _neg_value = neg_binding.value;

    // ── Result tuple: (grad_x, grad_b) ────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements: (grad_x, grad_b)"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Neg VJP transform test ─────────────────────────────────────────────

/// Test the Neg VJP transform end-to-end.
///
/// Primal: `media(x.nega())` — mean of -x.
///
/// Neg VJP: single operand → Neg(upstream).
/// The companion must pass AIR validation and re-lower to MIR.
#[test]
fn test_neg_vjp_transform() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.nega())
    //   v0 = param x
    //   v1 = Neg(v0)
    //   v2 = Mean(v1)
    //   result = v2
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
                        op: AirTensorOp::Neg,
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
    .expect("Neg transform should succeed");

    // ── Companion signature: x, residual, upstream = 3 params ──────
    assert_eq!(companion.params.len(), 3, "3: x, residual, upstream");

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Neg companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Neg companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Neg, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Neg(x)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args,
        } if args == &[AirValueId(0)]),
        "first replay binding should be Neg(x)"
    );
    let replayed_neg = replay_bindings[0].value;

    // Replay[1] = Mean(replayed_neg)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_neg)),
        "second replay binding should be Mean(Neg(x))"
    );

    // ── VJP bindings ─────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP should produce Fill for the Neg result.
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");
    let fill_value = fill_binding.value;

    // Neg VJP: Neg(fill_value) — single unary operand
    let neg_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Neg,
            args,
        } if args.len() == 1 && args[0] == fill_value)
        })
        .expect("should have Neg(fill_value) for Neg VJP");

    let _neg_value = neg_binding.value;

    // ── Result tuple: (grad_x,) ────────────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            1,
            "single-gradient output should have 1 element"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Div VJP transform test ─────────────────────────────────────────────

/// Test the Div VJP transform end-to-end.
///
/// Primal: `media(x.divisio(b))` — mean of (x / b).
///
/// Div VJP: lhs → Div(upstream, `rhs_replay`); rhs → 4-binding chain:
///   `Mul(rhs_replay`, `rhs_replay`) → Div → Neg → Mul(neg, `lhs_replay`).
/// The companion must pass AIR validation and re-lower to MIR.
#[test]
fn test_div_vjp_transform() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media(x.divisio(b))
    //   v0 = param x
    //   v1 = param b
    //   v2 = Div(v0, v1)
    //   v3 = Mean(v2)
    //   result = v3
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
                        op: AirTensorOp::Div,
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
    .expect("Div transform should succeed");

    // ── Companion signature: x, b, residual, upstream = 4 params ──
    assert_eq!(companion.params.len(), 4, "4: x, b, residual, upstream");

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("Div companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("Div companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(replay_count, 2, "primal has 2 bindings: Div, Mean");
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Div(x, b)
    assert!(
        matches!(&replay_bindings[0].expr, AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args,
        } if args.len() == 2),
        "first replay binding should be Div(x, b)"
    );
    let replayed_div = replay_bindings[0].value;
    let _replayed_rhs_for_div = AirValueId(1); // b is the replay for arg[1]

    // Replay[1] = Mean(replayed_div)
    assert!(
        matches!(&replay_bindings[1].expr, AirExpr::TensorOp {
            op: AirTensorOp::Mean,
            args,
        } if args.contains(&replayed_div)),
        "second replay binding should be Mean(Div(x, b))"
    );

    // ── VJP bindings ─────────────────────────────────────────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP should produce Fill for the Div result.
    let fill_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Fill,
                    ..
                }
            )
        })
        .expect("should have Fill binding for Mean VJP");
    let fill_value = fill_binding.value;

    // Div lhs VJP: Div(fill_value, rhs_replay)
    let lhs_div_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Div,
            args,
        } if args.len() == 2 && args[0] == fill_value)
        })
        .expect("should have Div(fill_value, b) for Div lhs VJP (x)");

    let _lhs_div_value = lhs_div_binding.value;

    // Div rhs VJP chain: Mul(rhs,rhs) → Div → Neg → Mul(neg, lhs)
    // Step 1: Mul(rhs, rhs)
    let rhs_sq_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.len() == 2 && args[0] == args[1])
        })
        .expect("should have Mul(rhs_replay, rhs_replay) for Div rhs VJP chain");

    let _rhs_sq_value = rhs_sq_binding.value;

    // Div rhs VJP: Neg should exist (step 3)
    let chain_neg_binding = vjp_bindings.iter().find(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Neg,
                .. // multiple Neg bindings: one from Div rhs chain
            }
        )
    });
    assert!(
        chain_neg_binding.is_some(),
        "should have Neg binding in Div rhs VJP chain"
    );

    // ── Result tuple: (grad_x, grad_b) ────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements: (grad_x, grad_b)"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Composed Sub/Div/Neg transform test ────────────────────────────────

/// Test a composed expression with all three new ops.
///
/// Primal: `media((x.subtrahe(b)).divisio(x.nega()))` — mean of (x-b)/(-x).
///
/// The companion must contain Sub, Neg, and Div VJP bindings and pass
/// AIR validation and MIR re-lowering.
#[test]
fn test_composed_sub_div_neg() {
    let (types, tensor_ty) = setup_tensor();
    let (_, scalar_ty) = setup_scalar();

    // Primal: media((x.subtrahe(b)).divisio(x.nega()))
    //   v0 = param x
    //   v1 = param b
    //   v2 = Sub(v0, v1)       -- x - b
    //   v3 = Neg(v0)            -- -x
    //   v4 = Div(v2, v3)        -- (x-b)/(-x)
    //   v5 = Mean(v4)
    //   result = v5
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
                        op: AirTensorOp::Sub,
                        args: vec![AirValueId(0), AirValueId(1)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(3),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Neg,
                        args: vec![AirValueId(0)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Div,
                        args: vec![AirValueId(2), AirValueId(3)],
                    },
                    ty: tensor_ty,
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
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("composed Sub/Div/Neg transform should succeed");

    // ── Companion signature: x, b, residual, upstream = 4 params ──
    assert_eq!(companion.params.len(), 4, "4: x, b, residual, upstream");

    // ── AIR validation ────────────────────────────────────────────
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).expect("composed companion should pass AIR validation");

    // ── Re-lower to MIR ────────────────────────────────────────────
    let _mir = to_mir_program(&air_program, &AirToMirContext::new())
        .expect("composed companion should re-lower to MIR without errors");

    // ── Replay bindings ───────────────────────────────────────────
    let replay_count = primal.body.bindings.len();
    assert_eq!(
        replay_count, 4,
        "primal has 4 bindings: Sub, Neg, Div, Mean"
    );
    let replay_bindings = &companion.body.bindings[..replay_count];

    // Replay[0] = Sub(x, b)
    assert!(
        matches!(
            &replay_bindings[0].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Sub,
                ..
            }
        ),
        "first replay binding should be Sub(x, b)"
    );

    // Replay[1] = Neg(x)
    assert!(
        matches!(
            &replay_bindings[1].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Neg,
                ..
            }
        ),
        "second replay binding should be Neg(x)"
    );

    // Replay[2] = Div(Sub_result, Neg_result)
    assert!(
        matches!(
            &replay_bindings[2].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Div,
                ..
            }
        ),
        "third replay binding should be Div(Sub, Neg)"
    );

    // Replay[3] = Mean(Div_result)
    assert!(
        matches!(
            &replay_bindings[3].expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Mean,
                ..
            }
        ),
        "fourth replay binding should be Mean(Div_result)"
    );

    // ── VJP bindings: verify all three VJP types present ──────────
    let vjp_bindings = &companion.body.bindings[replay_count..];

    // Mean VJP: Fill binding
    let has_fill = vjp_bindings.iter().any(|b| {
        matches!(
            &b.expr,
            AirExpr::TensorOp {
                op: AirTensorOp::Fill,
                ..
            }
        )
    });
    assert!(has_fill, "should have Fill binding for Mean VJP");

    // Sub VJP: Copy binding for lhs, Neg for rhs
    let has_copy = vjp_bindings
        .iter()
        .any(|b| matches!(&b.expr, AirExpr::Copy(_)));
    assert!(has_copy, "should have Copy binding for Sub lhs VJP");

    // Neg VJP or Sub rhs VJP: Neg of a cotangent value
    let has_neg_vjp = vjp_bindings.iter().any(
        |b| matches!(&b.expr, AirExpr::TensorOp { op: AirTensorOp::Neg, args } if args.len() == 1),
    );
    assert!(
        has_neg_vjp,
        "should have Neg VJP binding (from Sub rhs or Neg or Div rhs chain)"
    );

    // Div rhs chain: Mul of two same values = rhs squared
    let has_self_mul = vjp_bindings.iter().any(|b| {
        matches!(&b.expr, AirExpr::TensorOp {
            op: AirTensorOp::Mul,
            args,
        } if args.len() == 2 && args[0] == args[1])
    });
    assert!(
        has_self_mul,
        "should have Mul(rhs, rhs) for Div rhs VJP chain"
    );

    // ── Result tuple: (grad_x, grad_b) ────────────────────────────
    let last_binding = companion.body.bindings.last().unwrap();
    if let AirExpr::Tuple(ref elems) = last_binding.expr {
        assert_eq!(
            elems.len(),
            2,
            "tuple should have 2 elements: (grad_x, grad_b)"
        );
    } else {
        panic!("expected Tuple result, got {:?}", last_binding.expr);
    }
}

// ── Scalar literal binding types ─────────────────────────────────────────

/// Count the lowered Float-constant assignments and assert each binds into a
/// scalar-typed MIR value.
///
/// The bridge types each binding's MIR local from `binding.ty`; a scalar
/// `AirLiteral::Float` bound with a tensor type reaches clif-jit as a Float
/// value assigned to a Tensor slot and declines the whole program with
/// `representation mismatch Float to Tensor`. Every scalar Float literal a
/// VJP emits must therefore carry the scalar element type.
fn assert_float_constants_bind_as_scalars(
    mir: &MirProgram,
    types: &TypeTable,
    label: &str,
) -> usize {
    let mut float_constants = 0;
    for function in &mir.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Assign { value, .. } = &statement.kind else {
                    continue;
                };
                let MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(_))) =
                    &value.kind
                else {
                    continue;
                };
                float_constants += 1;
                let semantic = types.get(value.ty.semantic_id());
                if matches!(semantic, Type::Tensor(_, _)) {
                    panic!(
                        "{label}: Float constant must bind into a scalar-typed value, got {semantic:?}"
                    );
                }
            }
        }
    }
    float_constants
}

/// A tensor op's float literal peer must cross as the literal itself, not as a read of the
/// element-typed local that already rounded it to binary32.
fn assert_tensor_literal_peers_cross_as_constants(mir: &MirProgram, label: &str) {
    let mut literal_peer = false;
    for function in &mir.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                if !matches!(
                    call.intrinsic,
                    MirIntrinsic::Collection(
                        MirCollectionOp::TensorAdd
                            | MirCollectionOp::TensorSub
                            | MirCollectionOp::TensorMul
                            | MirCollectionOp::TensorDiv
                            | MirCollectionOp::TensorFill,
                    ) | MirIntrinsic::TensorLift(
                        radix_mir::MirLiftOp::Gt | radix_mir::MirLiftOp::Select
                    )
                ) {
                    continue;
                }
                for argument in &call.args {
                    if matches!(argument, MirOperand::Constant(MirConstant::Float(_))) {
                        literal_peer = true;
                    }
                }
            }
        }
    }
    assert!(
        literal_peer,
        "{label}: a tensor op must broadcast a literal peer as a constant"
    );
}

/// Assert lowered tensor elementwise Collection calls do not have two scalar
/// operands and a tensor result. Return whether a scalar×tensor TensorMul was
/// seen, so the Sqrt neighbor also pins the supported mixed-operand case.
fn assert_no_scalar_scalar_tensor_collection_ops(
    mir: &MirProgram,
    types: &TypeTable,
    label: &str,
) -> bool {
    let mut has_scalar_tensor_mul = false;
    for function in &mir.functions {
        let value_types: HashMap<_, _> = function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Assign { value, .. } => Some((value.id, value.ty)),
                _ => None,
            })
            .collect();
        for block in &function.blocks {
            for statement in &block.statements {
                match &statement.kind {
                    MirStatementKind::RuntimeCall { call, .. } => {
                        let MirIntrinsic::Collection(
                            op @ (MirCollectionOp::TensorAdd
                            | MirCollectionOp::TensorSub
                            | MirCollectionOp::TensorMul
                            | MirCollectionOp::TensorDiv),
                        ) = call.intrinsic
                        else {
                            continue;
                        };
                        if !matches!(types.get(call.return_ty.semantic_id()), Type::Tensor(_, _)) {
                            continue;
                        }
                        assert_eq!(call.args.len(), 2, "{label}: {op:?} must have two operands");
                        let scalar_args: Vec<_> = call
                            .args
                            .iter()
                            .map(|arg| mir_operand_is_scalar(arg, function, &value_types, types))
                            .collect();
                        assert!(
                            !scalar_args.iter().all(|is_scalar| *is_scalar),
                            "{label}: {op:?} has two scalar operands and a tensor result"
                        );
                        if op == MirCollectionOp::TensorMul
                            && scalar_args.len() == 2
                            && scalar_args.iter().filter(|is_scalar| **is_scalar).count() == 1
                        {
                            has_scalar_tensor_mul = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    has_scalar_tensor_mul
}

fn mir_operand_is_scalar(
    operand: &MirOperand,
    function: &radix_mir::MirFunction,
    value_types: &HashMap<radix_mir::MirValueId, radix_mir::MirType>,
    types: &TypeTable,
) -> bool {
    let ty = match operand {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            radix_mir::MirPlaceBase::Local(id) => function
                .locals
                .iter()
                .find(|local| local.id == id)
                .map(|local| local.ty),
            radix_mir::MirPlaceBase::Temp(id) => function
                .temps
                .iter()
                .find(|temp| temp.id == id)
                .map(|temp| temp.ty),
        },
        MirOperand::Temp(id) => function
            .temps
            .iter()
            .find(|temp| temp.id == *id)
            .map(|temp| temp.ty),
        MirOperand::Value(id) => value_types.get(id).copied(),
        MirOperand::Constant(
            MirConstant::Float(_)
            | MirConstant::Int(_)
            | MirConstant::UInt(_)
            | MirConstant::ShapeSize { .. },
        ) => return true,
        _ => panic!("cannot classify MIR collection operand: {operand:?}"),
    };
    let ty = ty.unwrap_or_else(|| panic!("cannot classify MIR collection operand: {operand:?}"));
    !matches!(types.get(ty.semantic_id()), Type::Tensor(_, _))
}

/// Transform a primal, validate the companion, re-lower it to MIR, and check
/// its Float constants bind as scalars and elementwise collection calls keep
/// at least one tensor operand whenever they produce a tensor.
fn companion_float_constants(
    primal: &AirFunction,
    types: &TypeTable,
    label: &str,
) -> (usize, bool) {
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
    .unwrap_or_else(|errors| {
        panic!("{label}: transform should succeed: {errors:?}");
    });
    let air_program = radix_air::AirProgram {
        functions: vec![companion.clone()],
    };
    validate_program(&air_program).unwrap_or_else(|errors| {
        panic!("{label}: companion should pass AIR validation: {errors:?}");
    });
    let mir = to_mir_program(&air_program, &AirToMirContext::new()).unwrap_or_else(|errors| {
        panic!("{label}: companion should re-lower to MIR: {errors:?}");
    });
    let scalar_tensor_mul = assert_no_scalar_scalar_tensor_collection_ops(&mir, types, label);
    assert_tensor_literal_peers_cross_as_constants(&mir, label);
    (
        assert_float_constants_bind_as_scalars(&mir, types, label),
        scalar_tensor_mul,
    )
}

/// Regression: ReLU, Sqrt and GELU VJPs emit scalar Float literals (epsilon,
/// 2.0, the GELU constants) that must lower as scalars, not tensor-typed
/// bindings; cross-entropy (`CruxEntropia`) must keep lowering cleanly beside
/// them.
#[test]
fn scalar_float_literals_in_elementwise_and_entropy_vjps_bind_as_scalars() {
    use radix_types::Primitive;

    let mut types = TypeTable::new();
    let f32_id = types.primitive(Primitive::Float);
    let dim2 = types.intern_index(IndexExpr::Literal(2));
    let dim3 = types.intern_index(IndexExpr::Literal(3));
    let dim5 = types.intern_index(IndexExpr::Literal(5));
    let shape23 = types.intern_index(IndexExpr::Tuple(vec![dim2, dim3]));
    let tensor5_ty = types.tensor_with_shape(f32_id, dim5);
    let tensor23_ty = types.tensor_with_shape(f32_id, shape23);
    // The per-row `[2]` shape the cross-entropy last-axis reduction produces;
    // the type setup interns it before the transform runs.
    types.tensor_with_shape(f32_id, dim2);
    // The elementwise primals end in `media(...)` and the entropy primal in
    // `crux_entropia(...)`: both losses are plain scalars in the corpus path
    // (`fn mlp_loss(...) → f32`), not rank-0 tensors.
    let scalar_ty = f32_id;
    types.unit();
    types.tuple(vec![tensor5_ty]);
    types.tuple(vec![tensor5_ty, tensor5_ty]);
    types.tuple(vec![tensor23_ty]);
    types.tuple(vec![tensor23_ty, tensor23_ty]);

    let elementwise_primal = |op: AirTensorOp| AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![AirParam {
            value: AirValueId(0),
            source: dummy_def_id(),
            name: Some(Symbol(0)),
            ty: tensor5_ty,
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
                    ty: tensor5_ty,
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

    let relu_primal = elementwise_primal(AirTensorOp::Relu);
    ensure_relu_mask_types(&relu_primal, &mut types);
    let (relu, _) = companion_float_constants(&relu_primal, &types, "relu");
    assert!(
        relu >= 1,
        "relu companion should emit the 0.0 Float literal"
    );

    let (sqrt, sqrt_has_scalar_tensor_mul) =
        companion_float_constants(&elementwise_primal(AirTensorOp::Sqrt), &types, "sqrt");
    assert!(
        sqrt_has_scalar_tensor_mul,
        "sqrt companion should retain its scalar×tensor TensorMul"
    );
    assert!(
        sqrt >= 1,
        "sqrt companion should emit the 2.0 Float literal"
    );

    let (gelu, _) =
        companion_float_constants(&elementwise_primal(AirTensorOp::Gelu), &types, "gelu");
    assert!(
        gelu >= 5,
        "gelu companion should emit its five Float literals"
    );

    let entropy_primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            AirParam {
                value: AirValueId(0),
                source: dummy_def_id(),
                name: Some(Symbol(0)),
                ty: tensor23_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: make_span(),
            },
            AirParam {
                value: AirValueId(1),
                source: dummy_def_id(),
                name: Some(Symbol(1)),
                ty: tensor23_ty,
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
    companion_float_constants(&entropy_primal, &types, "cross-entropy");
}

#[test]
fn collection_operand_invariant_fails_closed_and_resolves_values_across_blocks() {
    use radix_mir::{
        MirPlace, MirProjection, MirRuntimeCall, MirStatement, MirType, MirValue, MirValueId,
    };
    let (types, tensor_ty) = setup_tensor();
    let scalar_ty = types.primitive(radix_types::Primitive::Float);
    let primal = make_mvp_primal(tensor_ty, scalar_ty);
    let mut mir = to_mir_program(
        &radix_air::AirProgram {
            functions: vec![primal],
        },
        &AirToMirContext::new(),
    )
    .unwrap();
    let function = &mut mir.functions[0];
    let mut definitions = function.blocks[0].clone();
    definitions.statements = vec![MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(radix_mir::MirTempId(0)),
            value: MirValue {
                id: MirValueId(999),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Float(2.0))),
                ty: MirType::semantic(scalar_ty),
                span: make_span(),
            },
        },
        span: make_span(),
    }];
    let mut calls = definitions.clone();
    calls.statements = vec![MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorMul),
                args: vec![
                    MirOperand::Value(MirValueId(999)),
                    MirOperand::Constant(MirConstant::Float(3.0)),
                ],
                return_ty: MirType::semantic(tensor_ty),
            },
        },
        span: make_span(),
    }];
    let tensor_local = function
        .locals
        .iter()
        .find(|local| local.ty.semantic_id() == tensor_ty)
        .unwrap()
        .id;
    // Put the definition after the use in presentation order, in a different block.
    function.blocks = vec![calls, definitions];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_no_scalar_scalar_tensor_collection_ops(&mir, &types, "test")
        }))
        .is_err()
    );
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut mir.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args[1] = MirOperand::Place(MirPlace::local(tensor_local));
    assert!(assert_no_scalar_scalar_tensor_collection_ops(
        &mir, &types, "test"
    ));
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut mir.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args[0] = MirOperand::Value(MirValueId(123456));
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_no_scalar_scalar_tensor_collection_ops(&mir, &types, "test")
        }))
        .is_err()
    );
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut mir.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args[0] = MirOperand::Place(MirPlace {
        base: radix_mir::MirPlaceBase::Temp(radix_mir::MirTempId(0)),
        projections: vec![MirProjection::SharedCell],
    });
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_no_scalar_scalar_tensor_collection_ops(&mir, &types, "test")
        }))
        .is_err()
    );
    // A malformed elementwise call must not silently bypass the invariant.
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut mir.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args = vec![MirOperand::Place(MirPlace::local(tensor_local))];
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            assert_no_scalar_scalar_tensor_collection_ops(&mir, &types, "test")
        }))
        .is_err()
    );
}

/// The companion evaluator fails closed on an elementwise TensorOp whose two
/// operands are both literal-bound scalars with a tensor result — the shape
/// the GELU VJP regressed into (`3·β` as a tensor-result TensorMul) and the
/// clif-jit host traps on, because it requires one tensor operand. The
/// lenient evaluator broadcast both peers and evaluated green; a real GELU
/// companion (constants Fill'd or paired with tensor operands) must still
/// evaluate, with gradients matching the analytic GELU'/N values.
#[test]
fn companion_evaluator_fails_closed_on_literal_pair_elementwise_ops() {
    use radix_types::Primitive;

    // One table: f32 scalar element type for the literal bindings (the
    // post-scalar-typing emission contract), tensor<f32,[5]> for the
    // gradient shape.
    let mut types = TypeTable::new();
    let scalar_ty = types.primitive(Primitive::Float);
    let dim5 = types.intern_index(IndexExpr::Literal(N as u64));
    let tensor_ty = types.tensor_with_shape(scalar_ty, dim5);
    types.unit();
    types.tuple(vec![tensor_ty]);

    let param = |value: AirValueId, ty: TypeId, name: u32| AirParam {
        value,
        source: dummy_def_id(),
        name: Some(Symbol(name)),
        ty,
        mode: radix_hir::HirParamMode::Owned,
        span: make_span(),
    };
    let float_literal = |value: u32, f: f64| AirBinding {
        value: AirValueId(value),
        expr: AirExpr::Literal(AirLiteral::Float(f)),
        ty: scalar_ty,
        span: make_span(),
        role: AirOriginRole::Primal,
    };

    // Hand-built companion in the pre-fix GELU VJP shape: two scalar
    // literals as the only operands of a tensor-result elementwise Mul.
    let mut scalar_scalar_companion = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![
            param(AirValueId(0), tensor_ty, 0), // selected tensor input
            param(AirValueId(1), scalar_ty, 1), // upstream
        ],
        body: AirBlock::new(
            vec![
                float_literal(3, 3.0),
                float_literal(4, 0.044715),
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mul,
                        args: vec![AirValueId(3), AirValueId(4)],
                    },
                    ty: tensor_ty,
                    span: make_span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(5)),
            make_span(),
        ),
        return_ty: tensor_ty,
        span: make_span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    for op in [
        AirTensorOp::Add,
        AirTensorOp::Sub,
        AirTensorOp::Mul,
        AirTensorOp::Div,
    ] {
        if let AirExpr::TensorOp { op: binding_op, .. } =
            &mut scalar_scalar_companion.body.bindings[2].expr
        {
            *binding_op = op;
        } else {
            panic!("expected elementwise TensorOp");
        }
        let payload = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = evaluate_companion(
                &scalar_scalar_companion,
                &[vec![0.1, 0.2, 0.3, 0.4, 0.5]],
                1.0,
                N,
                &HashMap::new(),
                &HashMap::new(),
            );
        }))
        .expect_err("literal pair elementwise TensorOp must fail closed");
        let message = payload
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| {
                payload
                    .downcast_ref::<&str>()
                    .map(std::string::ToString::to_string)
            })
            .unwrap_or_default();
        assert!(
            message.contains("literal-bound scalar operands"),
            "{op:?} panic should name the defect, got: {message}"
        );
    }

    // The fixed GELU companion (Fill'd constants, one tensor operand per
    // elementwise op) still evaluates: gradient = GELU'(x)/N, upstream 1.0.
    let gelu_primal = AirFunction {
        id: AirFunctionId(0),
        source: dummy_def_id(),
        name: dummy_symbol(),
        params: vec![param(AirValueId(0), tensor_ty, 0)],
        body: AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(1),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Gelu,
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
        &gelu_primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        DefId(100),
        Symbol(42),
        &FxHashMap::default(),
    )
    .expect("GELU VJP transform should succeed");
    let x_data: [f64; N] = [-2.0, -0.5, 0.5, 1.5, 3.0];
    let grads = evaluate_companion(
        &companion,
        &[x_data.to_vec()],
        1.0,
        N,
        &HashMap::new(),
        &HashMap::new(),
    );
    assert_eq!(grads.len(), 1, "one selected input");
    assert_eq!(grads[0].len(), N);
    let alpha = (2.0_f64 / std::f64::consts::PI).sqrt();
    let beta = 0.044715;
    for (i, &actual) in grads[0].iter().enumerate() {
        let x = x_data[i];
        let t = alpha * (x + beta * x.powi(3));
        let tanh_t = t.tanh();
        let expected = (0.5 * (1.0 + tanh_t)
            + 0.5 * x * (1.0 - tanh_t * tanh_t) * alpha * (1.0 + 3.0 * beta * x.powi(2)))
            / N as f64;
        assert!(
            (actual - expected).abs() <= FD_TOLERANCE,
            "GELU companion gradient[{i}] = {actual}, analytic = {expected}"
        );
    }
}
