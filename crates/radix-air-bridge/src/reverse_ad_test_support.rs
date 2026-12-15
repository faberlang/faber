//! Companion AIR evaluator — test-only straight-line interpreter for
//! reverse-ad companion functions.
//!
//! The companion is a flat binding list with no control flow, so evaluation
//! is a single forward pass mapping value IDs to concrete `f64` tensors.
//!
//! The evaluator receives the companion function, concrete input data, an
//! upstream cotangent (seed), and returns the gradient tuple as
//! `Vec<Vec<f64>>`.

// All numeric casts in this module are semantic f64 conversions: integer
// literals and element counts (`n`) converted to f64 for the concrete
// companion gradient math. Precision loss only beyond 2^53, unreachable for
// test tensors.
#![expect(clippy::cast_precision_loss)]

use std::cmp::Ordering;
use std::collections::HashMap;

use radix_hir::DefId;
use radix_types::{IndexId, TypeId};

use radix_air::{AirBinOp, AirExpr, AirFieldKey, AirFunction, AirLiteral, AirTensorOp, AirValueId};

// This evaluator is flat, so this reference is valid only for one row.
/// Round half to even, the `⌊x⌉` / `.round()` semantics, unlike `f64::round` (half away from zero).
fn round_ties_even(x: f64) -> f64 {
    let floor = x.floor();
    match (x - floor).partial_cmp(&0.5) {
        Some(Ordering::Less) => floor,
        Some(Ordering::Greater) => floor + 1.0,
        _ if floor / 2.0 == (floor / 2.0).trunc() => floor,
        _ => floor + 1.0,
    }
}

fn rank_one_cross_entropy(logits: &[f64], targets: &[f64]) -> f64 {
    assert_eq!(logits.len(), targets.len());
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exp: Vec<f64> = logits.iter().map(|&x| (x - max).exp()).collect();
    let sum: f64 = exp.iter().sum();
    logits
        .iter()
        .zip(targets)
        .map(|(value, target)| -target * ((value - max) - sum.ln()))
        .sum()
}

#[test]
fn rank_one_cross_entropy_replay_uses_log_softmax() {
    let loss = rank_one_cross_entropy(&[0.0, -100.0], &[0.0, 1.0]);
    assert!((loss - 100.0).abs() < 1e-12);
    assert_eq!(rank_one_cross_entropy(&[0.0, -100.0], &[0.0, 0.0]), 0.0);
    let non_unit = rank_one_cross_entropy(&[0.0, 0.0], &[2.0, 0.0]);
    assert!((non_unit + 2.0 * (0.5_f64).ln()).abs() < 1e-12);
}

// Independent forward reference for finite-difference checks of batched losses.
// The forward operation averages over rows, not over individual elements.
pub(crate) fn cross_entropy_rows(logits: &[f64], targets: &[f64], classes: usize) -> f64 {
    assert!(classes > 0);
    assert_eq!(logits.len(), targets.len());
    assert!(!logits.is_empty() && logits.len().is_multiple_of(classes));
    let rows = logits.len() / classes;
    logits
        .chunks_exact(classes)
        .zip(targets.chunks_exact(classes))
        .map(|(row, target)| rank_one_cross_entropy(row, target))
        .sum::<f64>()
        / rows as f64
}

#[test]
fn cross_entropy_rows_finite_difference_reference() {
    let logits = [0.2, -0.4, 0.0, 0.0, 1.0, -1.0, 0.0, -20.0];
    // Masked, non-unit, unit, and saturated rows, respectively.
    let targets = [0.0, 0.0, 2.0, 0.0, 0.0, 1.0, 0.0, 1.0];
    let upstream = 2.5;
    let h = 1e-4;
    for i in 0..logits.len() {
        let mut plus = logits;
        let mut minus = logits;
        plus[i] += h;
        minus[i] -= h;
        let numeric = upstream
            * (cross_entropy_rows(&plus, &targets, 2) - cross_entropy_rows(&minus, &targets, 2))
            / (2.0 * h);
        let row = i / 2 * 2;
        let exp0 = (logits[row] - logits[row].max(logits[row + 1])).exp();
        let exp1 = (logits[row + 1] - logits[row].max(logits[row + 1])).exp();
        let p = [exp0 / (exp0 + exp1), exp1 / (exp0 + exp1)];
        let target_sum = targets[row] + targets[row + 1];
        let j = i % 2;
        let expected = upstream * (p[j] * target_sum - targets[i]) / 4.0;
        assert!(
            (numeric - expected).abs() < 1e-8,
            "index {i}: {numeric} vs {expected}"
        );
        if i < 2 {
            assert_eq!(numeric, 0.0);
        }
    }
}

#[test]
fn cross_entropy_rows_rank_one_and_invalid_shapes() {
    let logits = [0.5, -0.5, 0.25];
    let targets = [0.2, 0.3, 0.5];
    assert_eq!(
        cross_entropy_rows(&logits, &targets, 3),
        rank_one_cross_entropy(&logits, &targets)
    );
    assert!(std::panic::catch_unwind(|| cross_entropy_rows(&logits, &targets, 2)).is_err());
    assert!(std::panic::catch_unwind(|| cross_entropy_rows(&logits, &targets[..2], 3)).is_err());
    assert!(std::panic::catch_unwind(|| cross_entropy_rows(&logits, &targets, 0)).is_err());
}

/// Evaluate a reverse-ad companion on concrete f64 inputs.
///
/// * `companion` — the companion `AirFunction` produced by `transform_reverse_ad`
/// * `inputs` — concrete data for each selected tensor input, each of length N
/// * `upstream` — the upstream cotangent value (typically 1.0)
/// * `n` — tensor element count
/// * `callee_companions` — map of backward sub-companions (`DefId` → `AirFunction`)
/// * `replay_callees` — map of primal functions for forward replay (`DefId` → `AirFunction`)
///
/// Returns the gradient values for each selected input, in the same order as
/// the companion's selected-param prefix (excluding residual and upstream).
#[must_use]
pub fn evaluate_companion(
    companion: &AirFunction,
    inputs: &[Vec<f64>],
    upstream: f64,
    n: usize,
    callee_companions: &HashMap<DefId, AirFunction>,
    replay_callees: &HashMap<DefId, AirFunction>,
) -> Vec<Vec<f64>> {
    evaluate_companion_impl(
        companion,
        inputs,
        upstream,
        n,
        &handroll::FxHashMap::default(),
        None,
        callee_companions,
        replay_callees,
        None,
    )
    .expect("companion replay is unsupported")
}

/// Like [`evaluate_companion`] for a `wrt`-selected companion.
///
/// `inputs` still cover every primal parameter the companion keeps (it takes
/// them all, then the residual and the upstream cotangent); the gradient
/// tuple holds one slot per selected parameter, in written `wrt` order.
#[must_use]
pub fn evaluate_selected_companion(
    companion: &AirFunction,
    inputs: &[Vec<f64>],
    upstream: f64,
    n: usize,
    callee_companions: &HashMap<DefId, AirFunction>,
    replay_callees: &HashMap<DefId, AirFunction>,
) -> Vec<Vec<f64>> {
    evaluate_companion_impl(
        companion,
        inputs,
        upstream,
        n,
        &handroll::FxHashMap::default(),
        None,
        callee_companions,
        replay_callees,
        Some(result_tuple_arity(companion)),
    )
    .expect("companion replay is unsupported")
}

/// The number of gradient slots a companion's result tuple holds.
fn result_tuple_arity(companion: &AirFunction) -> usize {
    let AirExpr::Tuple(elements) = &companion
        .body
        .bindings
        .last()
        .expect("companion has no bindings")
        .expr
    else {
        panic!("companion result is not a tuple");
    };
    elements.len()
}

/// Like [`evaluate_companion`], with concrete dims for every shape id a
/// companion `AirExpr::ShapeSize` term references. Symbolic companions
/// (tuple-of-`Param` shapes) need this to resolve the shape-size scalar;
/// literal companions never carry the term and evaluate identically with an
/// empty map.
#[must_use]
pub fn evaluate_companion_with_shape_dims(
    companion: &AirFunction,
    inputs: &[Vec<f64>],
    upstream: f64,
    n: usize,
    shape_dims: &handroll::FxHashMap<IndexId, Vec<u64>>,
    callee_companions: &HashMap<DefId, AirFunction>,
    replay_callees: &HashMap<DefId, AirFunction>,
) -> Vec<Vec<f64>> {
    evaluate_companion_impl(
        companion,
        inputs,
        upstream,
        n,
        shape_dims,
        None,
        callee_companions,
        replay_callees,
        None,
    )
    .expect("companion replay is unsupported")
}

fn sum_last_axis_broadcast(data: &[f64], classes: usize) -> Vec<f64> {
    assert!(classes > 0 && data.len().is_multiple_of(classes));
    data.chunks_exact(classes)
        .flat_map(|row| std::iter::repeat_n(row.iter().sum::<f64>(), classes))
        .collect()
}

#[test]
fn row_sum_broadcast_preserves_distinct_rows() {
    assert_eq!(
        sum_last_axis_broadcast(&[1.0, 2.0, -1.0, 4.0], 2),
        [3.0, 3.0, 3.0, 3.0]
    );
    assert_eq!(
        sum_last_axis_broadcast(&[1.0, 2.0, 5.0, 4.0], 2),
        [3.0, 3.0, 9.0, 9.0]
    );
    assert_eq!(
        sum_last_axis_broadcast(&[1.0, 2.0, 5.0], 3),
        [8.0, 8.0, 8.0]
    );
    assert!(std::panic::catch_unwind(|| sum_last_axis_broadcast(&[1.0, 2.0, 3.0], 2)).is_err());
}

/// Evaluate a straight-line companion with a fixed last-axis row layout.
/// Intended for straight-line cross-entropy companions. Only last-axis
/// `SumAxis` is row-aware; other reductions retain the flat evaluator's
/// semantics. Reduced values are repeated per row, not typed AIR tensors, so
/// this is not a substitute for validating reduction result types.
#[must_use]
pub fn evaluate_companion_with_rows(
    companion: &AirFunction,
    inputs: &[Vec<f64>],
    upstream: f64,
    dims: &[usize],
    shape_dims: &handroll::FxHashMap<IndexId, Vec<u64>>,
) -> Vec<Vec<f64>> {
    assert!(!dims.is_empty() && dims.iter().all(|&d| d > 0));
    let n = dims.iter().product();
    assert!(inputs.iter().all(|input| input.len() == n));
    evaluate_companion_impl(
        companion,
        inputs,
        upstream,
        n,
        shape_dims,
        Some(dims),
        &HashMap::new(),
        &HashMap::new(),
        None,
    )
    .expect("companion replay is unsupported")
}

#[allow(clippy::too_many_arguments)]
fn evaluate_companion_impl(
    companion: &AirFunction,
    inputs: &[Vec<f64>],
    upstream: f64,
    n: usize,
    shape_dims: &handroll::FxHashMap<IndexId, Vec<u64>>,
    row_dims: Option<&[usize]>,
    callee_companions: &HashMap<DefId, AirFunction>,
    replay_callees: &HashMap<DefId, AirFunction>,
    // `None` for a companion with one slot per input; `Some(arity)` for a
    // `wrt`-selected companion, whose tuple holds fewer slots than inputs.
    selected_arity: Option<usize>,
) -> Result<Vec<Vec<f64>>, &'static str> {
    let mut values: HashMap<AirValueId, Vec<f64>> = HashMap::new();
    // Value IDs bound directly to a Float/Int/Bool literal, with the
    // binding's own type: scalar-shaped peers in this evaluator. AIR
    // elementwise Add/Sub/Mul/Div preserve their operand type, so a result
    // type equal to the literals' own type is scalar arithmetic (the Div
    // VJP's squared literal divisor); any other result type over two
    // literal-bound operands is a tensor built from two scalars — the
    // runtime trap the GELU VJP regression hit — so the guard below fails
    // closed on it instead of broadcasting both peers and evaluating
    // "green".
    let mut literal_tys: HashMap<AirValueId, TypeId> = HashMap::new();

    // Seed the primal inputs; the empty residual precedes the final upstream parameter.
    let num_selected = inputs.len();
    for (i, data) in inputs.iter().enumerate() {
        values.insert(companion.params[i].value, data.clone());
    }
    // Upstream param: scalar, broadcast to vec of length n.
    assert_eq!(
        companion.params.len(),
        num_selected + 2,
        "inputs, residual, upstream"
    );
    let upstream_param = companion.params.last().expect("upstream parameter");
    values.insert(upstream_param.value, vec![upstream; n]);

    for binding in &companion.body.bindings {
        let result: Vec<f64> = match &binding.expr {
            AirExpr::Copy(src) => values.get(src).cloned().expect("Copy: source not found"),
            AirExpr::Unary {
                op: radix_air::AirUnOp::Tanh,
                operand,
            } => values[operand].iter().map(|v| v.tanh()).collect(),
            AirExpr::Literal(AirLiteral::Float(f)) => {
                literal_tys.insert(binding.value, binding.ty);
                vec![*f; n]
            }
            AirExpr::Literal(AirLiteral::Int(i)) => {
                literal_tys.insert(binding.value, binding.ty);
                vec![*i as f64; n]
            }
            AirExpr::Literal(AirLiteral::Bool(b)) => {
                // Bool literals (from control-flow condition bindings) are
                // replayed forward but not used in gradient computation.
                // Store as 1.0/0.0 to make the evaluator robust.
                literal_tys.insert(binding.value, binding.ty);
                let val = if *b { 1.0_f64 } else { 0.0_f64 };
                vec![val; n]
            }
            // The empty residual carries no numeric data; retain a placeholder for calls.
            AirExpr::Literal(AirLiteral::Nil) => vec![],
            AirExpr::Literal(literal) => {
                panic!("Unsupported literal in companion evaluator: {literal:?}");
            }
            AirExpr::ShapeSize { shape, axis } => {
                // Symbolic shape-size scalar: resolve the concrete value
                // from the test-supplied shape dims (whole shape → element
                // count; axis → extent). Fail closed when the shape is not
                // supplied — literal companions never carry this term.
                let dims = shape_dims.get(shape).unwrap_or_else(|| {
                    panic!(
                        "ShapeSize term references shape#{} without concrete dims; pass \
                         evaluate_companion_with_shape_dims for symbolic companions",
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
                let value = value as f64;
                vec![value; n]
            }
            AirExpr::Binary { op, lhs, rhs } => {
                let lv = values.get(lhs).expect("Binary lhs not found");
                let rv = values.get(rhs).expect("Binary rhs not found");
                match op {
                    AirBinOp::Div => (0..n).map(|i| lv[i] / rv[i]).collect(),
                    AirBinOp::Add => (0..n).map(|i| lv[i] + rv[i]).collect(),
                    AirBinOp::Sub => (0..n).map(|i| lv[i] - rv[i]).collect(),
                    AirBinOp::Mul => (0..n).map(|i| lv[i] * rv[i]).collect(),
                    _ => panic!("Unsupported binary op in companion evaluator: {op:?}"),
                }
            }
            AirExpr::TensorOp { op, args } => {
                let a = values.get(&args[0]).expect("TensorOp: arg not found");
                if matches!(
                    op,
                    AirTensorOp::Add | AirTensorOp::Sub | AirTensorOp::Mul | AirTensorOp::Div
                ) && args.len() == 2
                    && literal_tys
                        .get(&args[0])
                        .zip(literal_tys.get(&args[1]))
                        .is_some_and(|(lhs_ty, rhs_ty)| {
                            binding.ty != *lhs_ty || binding.ty != *rhs_ty
                        })
                {
                    panic!(
                        "companion evaluator: elementwise {op:?} consumes two \
                         literal-bound scalar operands (v{}, v{}) into a non-scalar \
                         result type; fold the constants or Fill one to the result shape",
                        args[0].0, args[1].0
                    );
                }
                match op {
                    AirTensorOp::Cast => return Err("cast replay requires a type table"),
                    // Stop-gradient replays as the forward identity; it emits no cotangent.
                    AirTensorOp::Detach => a.to_vec(),
                    AirTensorOp::Add => {
                        let b = values.get(&args[1]).expect("Add rhs not found");
                        (0..n).map(|i| a[i] + b[i]).collect()
                    }
                    AirTensorOp::Sub => {
                        let b = values.get(&args[1]).expect("Sub rhs not found");
                        (0..n).map(|i| a[i] - b[i]).collect()
                    }
                    AirTensorOp::Mul => {
                        let b = values.get(&args[1]).expect("Mul rhs not found");
                        (0..n).map(|i| a[i] * b[i]).collect()
                    }
                    AirTensorOp::Div => {
                        let b = values.get(&args[1]).expect("Div rhs not found");
                        (0..n).map(|i| a[i] / b[i]).collect()
                    }
                    AirTensorOp::Mean => {
                        let sum: f64 = a.iter().sum();
                        vec![sum / n as f64; n]
                    }
                    AirTensorOp::Max => {
                        let maximum = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        vec![maximum; n]
                    }
                    AirTensorOp::Min => {
                        let minimum = a.iter().copied().fold(f64::INFINITY, f64::min);
                        vec![minimum; n]
                    }
                    AirTensorOp::Fill => {
                        // Fill(input_shape_value, fill_value): broadcast
                        // the scalar fill_value to match the input shape.
                        // args[0] is the shape reference, args[1] is the scalar.
                        if args.len() >= 2 {
                            let fv = values
                                .get(&args[1])
                                .expect("Fill: fill-value arg not found");
                            if fv.len() == n {
                                fv.clone()
                            } else {
                                fv.iter().copied().cycle().take(n).collect()
                            }
                        } else {
                            vec![a[0]; n]
                        }
                    }
                    AirTensorOp::Exp => (0..n).map(|i| a[i].exp()).collect(),
                    AirTensorOp::Sqrt => (0..n).map(|i| a[i].sqrt()).collect(),
                    AirTensorOp::Neg => (0..n).map(|i| -a[i]).collect(),
                    AirTensorOp::Abs => (0..n).map(|i| a[i].abs()).collect(),
                    AirTensorOp::Round => (0..n).map(|i| round_ties_even(a[i])).collect(),
                    AirTensorOp::Relu => (0..n).map(|i| a[i].max(0.0)).collect(),
                    AirTensorOp::Gelu => {
                        let sqrt_2_over_pi = (2.0_f64 / std::f64::consts::PI).sqrt();
                        let beta = 0.044715;
                        (0..n)
                            .map(|i| {
                                let x = a[i];
                                let x_sq = x * x;
                                let x_cu = x_sq * x;
                                let t = sqrt_2_over_pi * (x + beta * x_cu);
                                let tanh_t = t.tanh();
                                0.5 * x * (1.0 + tanh_t)
                            })
                            .collect()
                    }
                    AirTensorOp::Tanh => (0..n).map(|i| a[i].tanh()).collect(),
                    AirTensorOp::Sum => {
                        let sum: f64 = a.iter().sum();
                        vec![sum; n]
                    }
                    AirTensorOp::Log => (0..n).map(|i| a[i].ln()).collect(),
                    AirTensorOp::SumAxis { axis } => {
                        if let Some(dims) = row_dims {
                            assert_eq!(
                                *axis,
                                (dims.len() - 1) as i64,
                                "only last-axis SumAxis is supported"
                            );
                            let classes = dims[dims.len() - 1];
                            sum_last_axis_broadcast(a, classes)
                        } else {
                            // Rank-1 data with axis=0: sum all elements, broadcast back.
                            // Higher-rank would require reshape awareness; the
                            // evaluator only supports flat Vec<f64> (rank-1).
                            assert_eq!(*axis, 0, "SumAxis: only axis=0 supported in evaluator");
                            let sum: f64 = a.iter().sum();
                            vec![sum; n]
                        }
                    }
                    AirTensorOp::LayerNorm {
                        epsilon_bits,
                        has_gamma,
                        has_beta,
                        ..
                    } => {
                        // Forward LayerNorm replay: compute LN then (optionally)
                        // apply gamma/beta.
                        let epsilon = f64::from_bits(*epsilon_bits);
                        let mu = a.iter().sum::<f64>() / n as f64;
                        let var = a.iter().map(|&xi| (xi - mu).powi(2)).sum::<f64>() / n as f64;
                        let inv_std = 1.0 / (var + epsilon).sqrt();
                        let mut y: Vec<f64> = a.iter().map(|&xi| (xi - mu) * inv_std).collect();
                        if *has_gamma {
                            let gamma = values
                                .get(&args[1])
                                .expect("LayerNorm replay: gamma arg not found");
                            for i in 0..n {
                                y[i] *= gamma[i];
                            }
                        }
                        if *has_beta {
                            let beta_idx = if *has_gamma { 2 } else { 1 };
                            let beta = values
                                .get(&args[beta_idx])
                                .expect("LayerNorm replay: beta arg not found");
                            for i in 0..n {
                                y[i] += beta[i];
                            }
                        }
                        y
                    }
                    AirTensorOp::MatMul
                    | AirTensorOp::Transpose
                    | AirTensorOp::Expand
                    | AirTensorOp::Permute(_)
                    | AirTensorOp::Concat { .. }
                    | AirTensorOp::SliceAxis { .. } => {
                        panic!("Complex op {op:?} not supported in companion evaluator");
                    }
                    // Lifted mask family, masks carried as 0.0/1.0 lanes.
                    // Comparisons and logic broadcast a scalar peer (the
                    // evaluator is flat rank-1, so a scalar arrives as a
                    // one-lane value).
                    AirTensorOp::Lt
                    | AirTensorOp::Gt
                    | AirTensorOp::LtEq
                    | AirTensorOp::GtEq
                    | AirTensorOp::Eq
                    | AirTensorOp::NotEq
                    | AirTensorOp::And
                    | AirTensorOp::Or => {
                        let b = values.get(&args[1]).expect("lift: rhs arg not found");
                        let lane = |x: f64, y: f64| match op {
                            AirTensorOp::Lt => f64::from(x < y),
                            AirTensorOp::Gt => f64::from(x > y),
                            AirTensorOp::LtEq => f64::from(x <= y),
                            AirTensorOp::GtEq => f64::from(x >= y),
                            AirTensorOp::Eq => f64::from(x == y),
                            AirTensorOp::NotEq => f64::from(x != y),
                            AirTensorOp::And => f64::from(x != 0.0 && y != 0.0),
                            _ => f64::from(x != 0.0 || y != 0.0),
                        };
                        (0..n)
                            .map(|i| lane(a[i], b[if b.len() == 1 { 0 } else { i }]))
                            .collect()
                    }
                    AirTensorOp::Not => (0..n).map(|i| f64::from(a[i] == 0.0)).collect(),
                    AirTensorOp::Select => {
                        let then_v = values.get(&args[1]).expect("Select: then arg not found");
                        let else_v = values.get(&args[2]).expect("Select: else arg not found");
                        let pick = |i: usize| {
                            let then_i = if then_v.len() == 1 { 0 } else { i };
                            let else_i = if else_v.len() == 1 { 0 } else { i };
                            if a[i] != 0.0 {
                                then_v[then_i]
                            } else {
                                else_v[else_i]
                            }
                        };
                        (0..n).map(pick).collect()
                    }
                    // The evaluator is flat (rank-1 Vec<f64>) data, so a
                    // replayed reshape preserves element order — the
                    // non-differentiated RoPE table stand-in path.
                    AirTensorOp::Reshape => a.clone(),
                    AirTensorOp::Softmax => {
                        if let Some(dims) = row_dims {
                            let classes = dims[dims.len() - 1];
                            a.chunks_exact(classes)
                                .flat_map(|row| {
                                    let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                    let exp: Vec<_> = row.iter().map(|x| (x - max).exp()).collect();
                                    let sum: f64 = exp.iter().sum();
                                    exp.into_iter().map(move |x| x / sum)
                                })
                                .collect()
                        } else {
                            // Numerically stable softmax: exp(x_i - max(x))
                            let max_val = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                            let exp_vals: Vec<f64> =
                                a.iter().map(|&x| (x - max_val).exp()).collect();
                            let sum: f64 = exp_vals.iter().sum();
                            exp_vals.iter().map(|&x| x / sum).collect()
                        }
                    }
                    AirTensorOp::CrossEntropyInteger | AirTensorOp::CrossEntropyIntegerVjp => {
                        return Err("integer cross-entropy requires its fused device recipe");
                    }
                    AirTensorOp::CrossEntropy => {
                        // Cross-entropy loss: -sum(targets * log(softmax(logits) + ε)) / B
                        // where B is the batch row count; the evaluator is flat
                        // rank-1 data, so B = 1 (ruling XENTDIV).
                        // args[0] = logits, args[1] = targets
                        let b = values
                            .get(&args[1])
                            .expect("CruxEntropia: targets arg not found");
                        vec![
                            match row_dims {
                                Some(dims) => cross_entropy_rows(a, b, dims[dims.len() - 1]),
                                None => rank_one_cross_entropy(a, b),
                            };
                            n
                        ]
                    }
                    AirTensorOp::RmsNorm { epsilon_bits, .. } => {
                        let (epsilon, gamma_arg) = if let Some(bits) = epsilon_bits {
                            (f64::from_bits(*bits), args[1])
                        } else {
                            let epsilon = values
                                .get(&args[1])
                                .and_then(|value| value.first())
                                .copied()
                                .expect("RmsNorm replay: dynamic epsilon arg not found");
                            (epsilon, args[2])
                        };
                        let gamma = values
                            .get(&gamma_arg)
                            .expect("RmsNorm replay: gamma arg not found");
                        let sum_squared = a.iter().map(|value| value * value).sum::<f64>();
                        let inverse_rms = 1.0 / (sum_squared / a.len() as f64 + epsilon).sqrt();
                        a.iter()
                            .zip(gamma.iter())
                            .map(|(x, gamma)| x * inverse_rms * gamma)
                            .collect()
                    }
                    AirTensorOp::Rope { pos, dim } => {
                        let mut output = a.clone();
                        let half =
                            usize::try_from(*dim / 2).expect("Rope replay: dim must fit usize");
                        let pos = *pos as f64;
                        let dim = *dim as f64;
                        for pair in 0..half {
                            let theta = pos * 100_000.0_f64.powf(-(2.0 * pair as f64) / dim);
                            let (i0, i1) = (2 * pair, 2 * pair + 1);
                            let x0 = a[i0];
                            let x1 = a[i1];
                            output[i0] = x0 * theta.cos() - x1 * theta.sin();
                            output[i1] = x0 * theta.sin() + x1 * theta.cos();
                        }
                        output
                    }
                    AirTensorOp::Gather => {
                        let ids = values.get(&args[1]).expect("Gather: ids arg not found");
                        if ids.is_empty() {
                            Vec::new()
                        } else {
                            assert!(
                                n.is_multiple_of(ids.len()),
                                "Gather: output element count must be divisible by ID count"
                            );
                            let width = n / ids.len();
                            assert!(
                                a.len().is_multiple_of(width),
                                "Gather: table element count must be divisible by row width"
                            );
                            let rows = a.len() / width;
                            let mut out = Vec::with_capacity(n);
                            for &id_value in ids {
                                assert!(id_value >= 0.0 && id_value.fract() == 0.0);
                                let row = id_value as usize;
                                assert!(row < rows, "Gather: ID out of range");
                                let start = row * width;
                                out.extend_from_slice(&a[start..start + width]);
                            }
                            out
                        }
                    }
                    AirTensorOp::ScatterAdd => {
                        let ids = values.get(&args[0]).expect("ScatterAdd: ids arg not found");
                        let updates = values
                            .get(&args[1])
                            .expect("ScatterAdd: updates arg not found");
                        let mut out = vec![0.0; n];
                        if !ids.is_empty() {
                            assert!(updates.len().is_multiple_of(ids.len()));
                            let width = updates.len() / ids.len();
                            assert!(n.is_multiple_of(width));
                            let rows = n / width;
                            for (t, &id_value) in ids.iter().enumerate() {
                                assert!(id_value >= 0.0 && id_value.fract() == 0.0);
                                let row = id_value as usize;
                                assert!(row < rows, "ScatterAdd: ID out of range");
                                for d in 0..width {
                                    out[row * width + d] += updates[t * width + d];
                                }
                            }
                        }
                        out
                    }
                    AirTensorOp::IndexedGather { .. } | AirTensorOp::IndexedScatter { .. } => {
                        panic!("static-axis indexed replay is unsupported")
                    }
                    AirTensorOp::LogSumExp { .. } | AirTensorOp::LogSumExpVjp { .. } => {
                        panic!("logsumexp uses the strided KIR comparison")
                    }
                    AirTensorOp::BatchedAttention { .. } => {
                        panic!("batched attention has no scalar reference replay")
                    }
                    // ARC-5: serial-combine scan replay. The combine is an
                    // in-program primal (named Tier-A combine or ARC-4 lift)
                    // evaluated per element via `evaluate_primal`.
                    AirTensorOp::Scan { combine } => {
                        let init = values.get(&args[1]).expect("Cumulata: init arg not found");
                        let combine_fn = replay_callees.get(combine).unwrap_or_else(|| {
                            panic!(
                                "Cumulata: combine primal DefId({}) not found in replay map",
                                combine.0
                            )
                        });
                        let mut out = Vec::with_capacity(n);
                        let mut acc = init[0];
                        for a_i in a {
                            acc = evaluate_primal(
                                combine_fn,
                                &[vec![acc; n], vec![*a_i; n]],
                                n,
                                replay_callees,
                            )[0];
                            out.push(acc);
                        }
                        out
                    }
                }
            }
            AirExpr::Tuple(elems) => {
                // For the result tuple: we evaluate this as concatenation
                // of the element vectors. But for gradient extraction we
                // just evaluate each element and let the caller index.
                let mut flat = Vec::with_capacity(elems.len() * n);
                for e in elems {
                    let v = values.get(e).expect("Tuple elem not found");
                    flat.extend_from_slice(v);
                }
                flat
            }
            AirExpr::Call { callee, args } => {
                assert!(row_dims.is_none(), "row-aware call replay is unsupported");
                if let Some(callee_fn) = callee_companions.get(callee) {
                    // Args layout: [primal_args..., empty residual, upstream].
                    assert!(
                        args.len() >= 2,
                        "companion call requires residual and upstream"
                    );
                    let num_primal_args = args.len() - 2;
                    assert!(
                        values
                            .get(&args[num_primal_args])
                            .expect("residual arg")
                            .is_empty()
                    );
                    let primal_arg_values: Vec<Vec<f64>> = args[..num_primal_args]
                        .iter()
                        .map(|arg| values.get(arg).cloned().expect("Call arg not found"))
                        .collect();
                    let upstream_value = values
                        .get(&args[args.len() - 1])
                        .expect("Call upstream arg not found");
                    let upstream_scalar = upstream_value[0];
                    let grads = evaluate_companion_impl(
                        callee_fn,
                        &primal_arg_values,
                        upstream_scalar,
                        n,
                        shape_dims,
                        row_dims,
                        callee_companions,
                        replay_callees,
                        Some(result_tuple_arity(callee_fn)),
                    )?;
                    // Concatenate all gradient vectors into one flat vec (Tuple repr).
                    let mut flat = Vec::with_capacity(grads.len() * n);
                    for g in &grads {
                        flat.extend_from_slice(g);
                    }
                    flat
                } else if let Some(primal_fn) = replay_callees.get(callee) {
                    let arg_values: Vec<Vec<f64>> = args
                        .iter()
                        .map(|arg| values.get(arg).cloned().expect("Replay call arg not found"))
                        .collect();
                    evaluate_primal(primal_fn, &arg_values, n, replay_callees)
                } else {
                    panic!(
                        "Callee DefId({}) not found in callee_companions or replay_callees",
                        callee.0
                    );
                }
            }
            AirExpr::Field { object, field } => {
                let obj = values.get(object).expect("Field object not found");
                let AirFieldKey::Position(position) = field else {
                    panic!("Text field key {field:?} has no tuple slot");
                };
                let start = *position as usize * n;
                let end = start + n;
                obj[start..end].to_vec()
            }
            AirExpr::Index { object, index } => {
                // Rank-1 scalar element read (scan adjoint assembly): the
                // index value is an Int literal broadcast; the picked
                // element broadcasts back to length n.
                let obj = values.get(object).expect("Index object not found");
                let idx = values.get(index).expect("Index index not found");
                #[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let i = idx[0] as usize;
                vec![obj[i]; n]
            }
            AirExpr::Array(elems) => {
                // Scalar array assembly (the scan dx gradient vector): one
                // scalar per element binding.
                elems
                    .iter()
                    .map(|e| values.get(e).expect("Array elem not found")[0])
                    .collect()
            }
            _ => {
                panic!("Unsupported companion expr: {binding:?}");
            }
        };
        values.insert(binding.value, result);
    }

    // The last binding is the result tuple. Extract gradients.
    // We already processed the tuple; now extract each selected input's
    // gradient slice from the concatenated result.
    let result_binding = companion
        .body
        .bindings
        .last()
        .expect("companion has no bindings");
    // Read each tuple field directly so shape-changing companions (such as
    // Gather) can return a gradient whose element count differs from the
    // primal output count.
    let AirExpr::Tuple(elements) = &result_binding.expr else {
        panic!("companion result is not a tuple");
    };
    assert_eq!(
        elements.len(),
        selected_arity.unwrap_or(num_selected),
        "gradient tuple arity"
    );
    Ok(elements
        .iter()
        .map(|element| {
            values
                .get(element)
                .cloned()
                .expect("gradient field not evaluated")
        })
        .collect())
}

/// Evaluate a primal `AirFunction` inline, returning the function's result
/// value as a flat `Vec<f64>`.  Supports the same elementwise ops as the
/// companion evaluator and recursively evaluates nested Calls.
#[must_use]
pub fn evaluate_primal(
    primal: &AirFunction,
    inputs: &[Vec<f64>],
    n: usize,
    replay_callees: &HashMap<DefId, AirFunction>,
) -> Vec<f64> {
    let mut values: HashMap<AirValueId, Vec<f64>> = HashMap::new();
    for (i, data) in inputs.iter().enumerate() {
        values.insert(primal.params[i].value, data.clone());
    }
    for binding in &primal.body.bindings {
        let result: Vec<f64> = match &binding.expr {
            AirExpr::Copy(value) => values.get(value).cloned().expect("Copy source not found"),
            AirExpr::Literal(AirLiteral::Int(value)) => vec![*value as f64],
            AirExpr::Literal(AirLiteral::Float(value)) => vec![*value],
            AirExpr::Array(elements) => elements
                .iter()
                .map(|element| values.get(element).expect("Array element not found")[0])
                .collect(),
            // Scalar arithmetic: every value is a broadcast lane vector, so the
            // elementwise law is the scalar law.
            AirExpr::Binary { op, lhs, rhs } => {
                let lhs = values.get(lhs).expect("Binary lhs not found");
                let rhs = values.get(rhs).expect("Binary rhs not found");
                (0..n)
                    .map(|i| match op {
                        AirBinOp::Add => lhs[i] + rhs[i],
                        AirBinOp::Sub => lhs[i] - rhs[i],
                        AirBinOp::Mul => lhs[i] * rhs[i],
                        AirBinOp::Div => lhs[i] / rhs[i],
                        _ => panic!("Unsupported primal binary op in evaluator: {op:?}"),
                    })
                    .collect()
            }
            AirExpr::TensorOp { op, args } => {
                let a = values.get(&args[0]).expect("TensorOp arg not found");
                match op {
                    // A full reduction to a float scalar, broadcast like every scalar.
                    AirTensorOp::Sum => {
                        let sum: f64 = a.iter().sum();
                        vec![sum; n]
                    }
                    AirTensorOp::Add => {
                        let b = values.get(&args[1]).expect("Add rhs not found");
                        (0..a.len()).map(|i| a[i] + b[i]).collect()
                    }
                    AirTensorOp::Sub => {
                        let b = values.get(&args[1]).expect("Sub rhs not found");
                        (0..a.len()).map(|i| a[i] - b[i]).collect()
                    }
                    AirTensorOp::Mul => {
                        let b = values.get(&args[1]).expect("Mul rhs not found");
                        (0..a.len()).map(|i| a[i] * b[i]).collect()
                    }
                    AirTensorOp::Mean => {
                        let sum: f64 = a.iter().sum();
                        vec![sum / a.len() as f64; n]
                    }
                    AirTensorOp::RmsNorm { epsilon_bits, .. } => {
                        let (epsilon, gamma_arg) = if let Some(bits) = epsilon_bits {
                            (f64::from_bits(*bits), args[1])
                        } else {
                            let epsilon = values
                                .get(&args[1])
                                .and_then(|value| value.first())
                                .copied()
                                .expect("RmsNorm dynamic epsilon arg not found");
                            (epsilon, args[2])
                        };
                        let gamma = values.get(&gamma_arg).expect("RmsNorm gamma arg not found");
                        let sum_squared = a.iter().map(|value| value * value).sum::<f64>();
                        let inverse_rms = 1.0 / (sum_squared / a.len() as f64 + epsilon).sqrt();
                        a.iter()
                            .zip(gamma.iter())
                            .map(|(x, gamma)| x * inverse_rms * gamma)
                            .collect()
                    }
                    AirTensorOp::Rope { pos, dim } => {
                        let mut output = a.clone();
                        let half = usize::try_from(*dim / 2).expect("Rope dim must fit usize");
                        let pos = *pos as f64;
                        let dim = *dim as f64;
                        for pair in 0..half {
                            let theta = pos * 100_000.0_f64.powf(-(2.0 * pair as f64) / dim);
                            let (i0, i1) = (2 * pair, 2 * pair + 1);
                            let x0 = a[i0];
                            let x1 = a[i1];
                            output[i0] = x0 * theta.cos() - x1 * theta.sin();
                            output[i1] = x0 * theta.sin() + x1 * theta.cos();
                        }
                        output
                    }
                    AirTensorOp::Gather => {
                        let ids = values.get(&args[1]).expect("Gather ids not found");
                        if ids.is_empty() {
                            Vec::new()
                        } else {
                            assert!(n.is_multiple_of(ids.len()));
                            let width = n / ids.len();
                            let rows = a.len() / width;
                            let mut out = Vec::with_capacity(n);
                            for &id_value in ids {
                                assert!(id_value >= 0.0 && id_value.fract() == 0.0);
                                let row = id_value as usize;
                                assert!(row < rows);
                                out.extend_from_slice(&a[row * width..(row + 1) * width]);
                            }
                            out
                        }
                    }
                    AirTensorOp::ScatterAdd => {
                        let ids = values.get(&args[0]).expect("ScatterAdd ids not found");
                        let updates = values.get(&args[1]).expect("ScatterAdd updates not found");
                        assert!(ids.is_empty() || updates.len().is_multiple_of(ids.len()));
                        let width = ids.first().map_or(0, |_| updates.len() / ids.len());
                        let mut out = vec![0.0; n];
                        for (t, &id_value) in ids.iter().enumerate() {
                            assert!(id_value >= 0.0 && id_value.fract() == 0.0);
                            let row = id_value as usize;
                            assert!(row * width + width <= n);
                            for d in 0..width {
                                out[row * width + d] += updates[t * width + d];
                            }
                        }
                        out
                    }
                    // Forward-only quantization math replays elementwise.
                    AirTensorOp::Abs => (0..n).map(|i| a[i].abs()).collect(),
                    AirTensorOp::Round => (0..n).map(|i| round_ties_even(a[i])).collect(),
                    // The whole-tensor extrema replay as the reduction broadcast to every lane,
                    // as in the companion evaluator above.
                    AirTensorOp::Max => {
                        let maximum = a.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        vec![maximum; n]
                    }
                    AirTensorOp::Min => {
                        let minimum = a.iter().copied().fold(f64::INFINITY, f64::min);
                        vec![minimum; n]
                    }
                    // Stop-gradient replays as the forward identity.
                    AirTensorOp::Detach => a.to_vec(),
                    // Lifted mask family, masks carried as 0.0/1.0 lanes; a scalar peer
                    // arrives as a one-lane value (the companion evaluator's rule).
                    AirTensorOp::Lt
                    | AirTensorOp::Gt
                    | AirTensorOp::LtEq
                    | AirTensorOp::GtEq
                    | AirTensorOp::Eq
                    | AirTensorOp::NotEq
                    | AirTensorOp::And
                    | AirTensorOp::Or => {
                        let b = values.get(&args[1]).expect("lift: rhs arg not found");
                        let lane = |x: f64, y: f64| match op {
                            AirTensorOp::Lt => f64::from(x < y),
                            AirTensorOp::Gt => f64::from(x > y),
                            AirTensorOp::LtEq => f64::from(x <= y),
                            AirTensorOp::GtEq => f64::from(x >= y),
                            AirTensorOp::Eq => f64::from(x == y),
                            AirTensorOp::NotEq => f64::from(x != y),
                            AirTensorOp::And => f64::from(x != 0.0 && y != 0.0),
                            _ => f64::from(x != 0.0 || y != 0.0),
                        };
                        (0..n)
                            .map(|i| lane(a[i], b[if b.len() == 1 { 0 } else { i }]))
                            .collect()
                    }
                    AirTensorOp::Not => (0..n).map(|i| f64::from(a[i] == 0.0)).collect(),
                    AirTensorOp::Select => {
                        let then_v = values.get(&args[1]).expect("Select: then arg not found");
                        let else_v = values.get(&args[2]).expect("Select: else arg not found");
                        (0..n)
                            .map(|i| {
                                if a[i] != 0.0 {
                                    then_v[if then_v.len() == 1 { 0 } else { i }]
                                } else {
                                    else_v[if else_v.len() == 1 { 0 } else { i }]
                                }
                            })
                            .collect()
                    }
                    _ => panic!("Unsupported primal op in evaluator: {op:?}"),
                }
            }
            AirExpr::Call { callee, args } => {
                let callee_fn = replay_callees.get(callee).unwrap_or_else(|| {
                    panic!("Primal callee DefId({}) not found in replay map", callee.0)
                });
                let arg_values: Vec<Vec<f64>> = args
                    .iter()
                    .map(|arg| values.get(arg).cloned().expect("Primal call arg not found"))
                    .collect();
                evaluate_primal(callee_fn, &arg_values, n, replay_callees)
            }
            _ => panic!("Unsupported primal expr in evaluator: {:?}", binding.expr),
        };
        values.insert(binding.value, result);
    }
    let result_binding = primal.body.bindings.last().expect("primal has no bindings");
    values
        .get(&result_binding.value)
        .cloned()
        .expect("primal result not evaluated")
}

/// Evaluate the rank-2 first-axis Gather law independently of the companion
/// producer. Rows are flattened in row-major order and IDs are structural.
pub fn evaluate_gather_rows(
    table: &[f64],
    destination_rows: usize,
    width: usize,
    ids: &[i64],
) -> Result<Vec<f64>, String> {
    let table_len = destination_rows
        .checked_mul(width)
        .ok_or_else(|| "gather table shape overflows usize".to_owned())?;
    if table.len() != table_len {
        return Err(format!(
            "gather table has {} elements, expected {table_len} for [{destination_rows},{width}]",
            table.len()
        ));
    }
    let mut out = Vec::with_capacity(ids.len().saturating_mul(width));
    for (index, &id) in ids.iter().enumerate() {
        let row = usize::try_from(id)
            .map_err(|_| format!("gather id at index {index} is negative ({id})"))?;
        if row >= destination_rows {
            return Err(format!(
                "gather id at index {index} ({id}) is out of range for {destination_rows} rows"
            ));
        }
        let start = row * width;
        out.extend_from_slice(&table[start..start + width]);
    }
    Ok(out)
}

/// Evaluate the AIR-only `ScatterAdd` law with a fresh implicit zero
/// destination. The loop order is the contract: source row `t` is added
/// before source row `t + 1`, including for repeated IDs.
pub fn evaluate_scatter_add_rows(
    ids: &[i64],
    updates: &[f64],
    destination_rows: usize,
    width: usize,
) -> Result<Vec<f64>, String> {
    let update_len = ids
        .len()
        .checked_mul(width)
        .ok_or_else(|| "scatter_add update shape overflows usize".to_owned())?;
    if updates.len() != update_len {
        return Err(format!(
            "scatter_add updates has {} elements, expected {update_len} for [T={},{width}]",
            updates.len(),
            ids.len()
        ));
    }
    let destination_len = destination_rows
        .checked_mul(width)
        .ok_or_else(|| "scatter_add destination shape overflows usize".to_owned())?;
    let mut out = vec![0.0; destination_len];
    for (t, &id) in ids.iter().enumerate() {
        let row = usize::try_from(id)
            .map_err(|_| format!("scatter_add id at index {t} is negative ({id})"))?;
        if row >= destination_rows {
            return Err(format!(
                "scatter_add id at index {t} ({id}) is out of range for {destination_rows} rows"
            ));
        }
        for d in 0..width {
            out[row * width + d] += updates[t * width + d];
        }
    }
    Ok(out)
}

/// The same `ScatterAdd` oracle at f32 precision, retaining each addition's
/// bits so the source-order determinism law is testable rather than merely
/// approximate. Shared with `radix-kir-lower` scatter-add oracle tests via
/// `radix-kir-oracle`.
pub use radix_kir_oracle::evaluate_scatter_add_rows_f32;

// ── Shared test constants ───────────────────────────────────────────────

/// Element count for test tensors (tensor<f32, [5]>).
pub const N: usize = 5;

/// Step size for central finite-difference gradient approximation.
pub const FD_STEP: f64 = 1.0e-4;

/// Tolerance for |compiler − FD| gradient comparison (tight enough to catch
/// /N coefficient errors without being brittle on float order).
pub const FD_TOLERANCE: f64 = 5.0e-7;
