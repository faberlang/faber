//! Behaviour tests for the `RmsNorm` and `Rope` reverse-mode rules and the
//! scan-extent guard in `vjp.rs`.
//!
//! The rules are driven directly: each test hands the emitter a value for the
//! forward input, the cotangent flowing in, and a fresh binding list, then
//! evaluates the emitted bindings with a small tensor evaluator and compares
//! the resulting gradient against a central finite difference (and, for
//! `Rope`, the closed-form inverse rotation).  The evaluator knows only the
//! ops these rules emit; an op outside that set panics so a rule that starts
//! emitting something new fails loudly instead of being skipped.

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp
)]

use super::*;
use crate::{AirBinOp, AirFunctionId, AirNameAllocator};
use radix_types::IndexExpr;
use std::collections::HashMap;

/// Central finite-difference step.
const FD_STEP: f64 = 1.0e-4;
/// Tolerance for analytic against finite-difference gradients.
const FD_TOLERANCE: f64 = 5.0e-7;

fn span() -> Span {
    Span::new(0, 10)
}

// ── Mini evaluator ──────────────────────────────────────────────────────

#[derive(Clone, Debug)]
struct Val {
    dims: Vec<usize>,
    data: Vec<f64>,
}

impl Val {
    fn scalar(value: f64) -> Self {
        Self {
            dims: Vec::new(),
            data: vec![value],
        }
    }

    fn tensor(dims: &[usize], data: &[f64]) -> Self {
        assert_eq!(dims.iter().product::<usize>(), data.len());
        Self {
            dims: dims.to_vec(),
            data: data.to_vec(),
        }
    }

    fn is_scalar(&self) -> bool {
        self.dims.is_empty()
    }
}

fn zip(lhs: &Val, rhs: &Val, f: impl Fn(f64, f64) -> f64) -> Val {
    if lhs.is_scalar() && !rhs.is_scalar() {
        return Val {
            dims: rhs.dims.clone(),
            data: rhs.data.iter().map(|r| f(lhs.data[0], *r)).collect(),
        };
    }
    if rhs.is_scalar() {
        return Val {
            dims: lhs.dims.clone(),
            data: lhs.data.iter().map(|l| f(*l, rhs.data[0])).collect(),
        };
    }
    assert_eq!(lhs.data.len(), rhs.data.len(), "operand extent mismatch");
    Val {
        dims: lhs.dims.clone(),
        data: lhs
            .data
            .iter()
            .zip(&rhs.data)
            .map(|(l, r)| f(*l, *r))
            .collect(),
    }
}

/// Broadcast `value` to the shape of `like`: a scalar splats, an equal shape
/// copies, a per-row vector repeats along the row, and a trailing-axis vector
/// tiles across rows.
fn fill_like(like: &Val, value: &Val) -> Val {
    let total = like.data.len();
    let data = if value.is_scalar() {
        vec![value.data[0]; total]
    } else if value.dims == like.dims {
        value.data.clone()
    } else if like.dims.len() == 2 && value.dims == [like.dims[0]] {
        (0..total).map(|i| value.data[i / like.dims[1]]).collect()
    } else if like.dims.len() == 2 && value.dims == [like.dims[1]] {
        (0..total).map(|i| value.data[i % like.dims[1]]).collect()
    } else {
        panic!("cannot broadcast {:?} to {:?}", value.dims, like.dims);
    };
    Val {
        dims: like.dims.clone(),
        data,
    }
}

fn sum_axis(value: &Val, axis: i64) -> Val {
    assert_eq!(value.dims.len(), 2, "SumAxis is evaluated for rank 2 only");
    let (rows, cols) = (value.dims[0], value.dims[1]);
    match axis {
        0 => Val::tensor(
            &[cols],
            &(0..cols)
                .map(|c| (0..rows).map(|r| value.data[r * cols + c]).sum())
                .collect::<Vec<f64>>(),
        ),
        1 => Val::tensor(
            &[rows],
            &(0..rows)
                .map(|r| value.data[r * cols..(r + 1) * cols].iter().sum())
                .collect::<Vec<f64>>(),
        ),
        _ => panic!("axis {axis} out of range for rank 2"),
    }
}

/// Per-row consecutive-pair rotation with the angle for pair `k` equal to
/// `pos * 100000^(-2k/dim)`.  Elements past `dim` in a row pass through.
fn rope_rows(data: &[f64], last: usize, pos: i64, dim: i64) -> Vec<f64> {
    let half = (dim / 2) as usize;
    let mut out = data.to_vec();
    for row in 0..data.len() / last {
        for k in 0..half {
            let theta = pos as f64 * 100_000.0_f64.powf(-(2.0 * k as f64) / dim as f64);
            let (i0, i1) = (row * last + 2 * k, row * last + 2 * k + 1);
            out[i0] = data[i0] * theta.cos() - data[i1] * theta.sin();
            out[i1] = data[i0] * theta.sin() + data[i1] * theta.cos();
        }
    }
    out
}

fn evaluate(bindings: &[AirBinding], seeds: &[(AirValueId, Val)]) -> HashMap<AirValueId, Val> {
    let mut values: HashMap<AirValueId, Val> = seeds.iter().cloned().collect();
    for binding in bindings {
        let result = match &binding.expr {
            AirExpr::Literal(AirLiteral::Float(value)) => Val::scalar(*value),
            AirExpr::Copy(source) => values[source].clone(),
            AirExpr::Unary {
                op: AirUnOp::Neg,
                operand,
            } => {
                let v = &values[operand];
                Val {
                    dims: v.dims.clone(),
                    data: v.data.iter().map(|x| -x).collect(),
                }
            }
            AirExpr::Binary { op, lhs, rhs } => {
                let (l, r) = (&values[lhs], &values[rhs]);
                match op {
                    AirBinOp::Add => zip(l, r, |a, b| a + b),
                    AirBinOp::Div => zip(l, r, |a, b| a / b),
                    other => panic!("unexpected scalar op {other:?}"),
                }
            }
            AirExpr::Array(elements) => Val::tensor(
                &[elements.len()],
                &elements
                    .iter()
                    .map(|element| values[element].data[0])
                    .collect::<Vec<f64>>(),
            ),
            AirExpr::TensorOp { op, args } => match op {
                AirTensorOp::Add => zip(&values[&args[0]], &values[&args[1]], |a, b| a + b),
                AirTensorOp::Sub => zip(&values[&args[0]], &values[&args[1]], |a, b| a - b),
                AirTensorOp::Mul => zip(&values[&args[0]], &values[&args[1]], |a, b| a * b),
                AirTensorOp::Div => zip(&values[&args[0]], &values[&args[1]], |a, b| a / b),
                AirTensorOp::Sqrt => {
                    let v = &values[&args[0]];
                    Val {
                        dims: v.dims.clone(),
                        data: v.data.iter().map(|x| x.sqrt()).collect(),
                    }
                }
                AirTensorOp::Log => {
                    let v = &values[&args[0]];
                    Val {
                        dims: v.dims.clone(),
                        data: v.data.iter().map(|x| x.ln()).collect(),
                    }
                }
                AirTensorOp::Sum => Val::scalar(values[&args[0]].data.iter().sum()),
                AirTensorOp::SumAxis { axis } => sum_axis(&values[&args[0]], *axis),
                AirTensorOp::Fill => fill_like(&values[&args[0]], &values[&args[1]]),
                AirTensorOp::Rope { pos, dim } => {
                    let x = &values[&args[0]];
                    let last = *x.dims.last().expect("rope input has a last axis");
                    Val {
                        dims: x.dims.clone(),
                        data: rope_rows(&x.data, last, *pos, *dim),
                    }
                }
                other => panic!("unexpected tensor op {other:?}"),
            },
            other => panic!("unexpected expression {other:?}"),
        };
        values.insert(binding.value, result);
    }
    values
}

/// Central finite difference of `loss` at `input`, one component at a time.
fn finite_difference(input: &[f64], loss: impl Fn(&[f64]) -> f64) -> Vec<f64> {
    (0..input.len())
        .map(|index| {
            let mut plus = input.to_vec();
            plus[index] += FD_STEP;
            let mut minus = input.to_vec();
            minus[index] -= FD_STEP;
            (loss(&plus) - loss(&minus)) / (2.0 * FD_STEP)
        })
        .collect()
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: gradient length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance,
            "{label}[{index}]: analytic {a} vs expected {e}"
        );
    }
}

// ── Fixtures ────────────────────────────────────────────────────────────

struct Types {
    table: TypeTable,
    f32_ty: TypeId,
}

impl Types {
    fn new() -> Self {
        let table = TypeTable::new();
        let f32_ty = table.primitive(Primitive::Float);
        Self { table, f32_ty }
    }

    fn tensor(&mut self, dims: &[u64]) -> TypeId {
        let shape = if let [single] = dims {
            self.table.intern_index(IndexExpr::Literal(*single))
        } else {
            let ids = dims
                .iter()
                .map(|d| self.table.intern_index(IndexExpr::Literal(*d)))
                .collect();
            self.table.intern_index(IndexExpr::Tuple(ids))
        };
        self.table.tensor_with_shape(self.f32_ty, shape)
    }

    fn tensor_of_shape(&mut self, expr: IndexExpr) -> TypeId {
        let shape = self.table.intern_index(expr);
        self.table.tensor_with_shape(self.f32_ty, shape)
    }
}

const X: AirValueId = AirValueId(0);
const GAMMA: AirValueId = AirValueId(1);
const UPSTREAM: AirValueId = AirValueId(2);
const TABLE: AirValueId = AirValueId(3);

/// An allocator whose next id is clear of the fixture ids above.
fn names_after_fixture() -> AirNameAllocator {
    let mut names = AirNameAllocator::new();
    for _ in 0..8 {
        names.value();
    }
    names
}

fn issues(errors: &[ReverseAdError]) -> Vec<&'static str> {
    errors
        .iter()
        .map(|error| match error {
            ReverseAdError::ExpressionUnsupported { issue, .. }
            | ReverseAdError::TypeAbsent { issue, .. }
            | ReverseAdError::MeanElementCountAbsent { issue, .. } => *issue,
            other => panic!("unexpected error kind {other:?}"),
        })
        .collect()
}

struct RmsRun {
    cotangents: FxHashMap<AirValueId, AirValueId>,
    values: HashMap<AirValueId, Val>,
}

#[allow(clippy::too_many_arguments)]
fn run_rms_norm(
    types: &TypeTable,
    x_ty: TypeId,
    gamma_ty: Option<TypeId>,
    axis: i64,
    epsilon: f32,
    x: &Val,
    gamma: &Val,
    dy: &Val,
    prior_x_cotangent: Option<&Val>,
) -> Result<RmsRun, Vec<ReverseAdError>> {
    let mut names = names_after_fixture();
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut seeds = vec![
        (X, x.clone()),
        (GAMMA, gamma.clone()),
        (UPSTREAM, dy.clone()),
    ];
    if let Some(prior) = prior_x_cotangent {
        let prior_id = names.value();
        seeds.push((prior_id, prior.clone()));
        cotangents.insert(X, prior_id);
    }
    let mut replay_types = FxHashMap::default();
    if let Some(gamma_ty) = gamma_ty {
        replay_types.insert(GAMMA, gamma_ty);
    }
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        types,
        AirFunctionId(0),
    );
    emit_rms_norm_vjp(
        &mut emitter,
        axis,
        f64::from(epsilon).to_bits(),
        GAMMA,
        OperandVjp {
            arg: X,
            grad_ty: x_ty,
            result_ty: x_ty,
            upstream: UPSTREAM,
            span: span(),
        },
        &replay_types,
    )?;
    let values = evaluate(&body, &seeds);
    Ok(RmsRun { cotangents, values })
}

/// `sum(dy * rms_norm(x, gamma))`, with the norm taken per row of width `last`.
fn rms_norm_scalar_loss(x: &[f64], gamma: &[f64], dy: &[f64], last: usize, epsilon: f32) -> f64 {
    let epsilon = f64::from(epsilon);
    let mut total = 0.0;
    for row in 0..x.len() / last {
        let slice = &x[row * last..(row + 1) * last];
        let mean_squared = slice.iter().map(|v| v * v).sum::<f64>() / last as f64;
        let inverse_rms = 1.0 / (mean_squared + epsilon).sqrt();
        for (col, value) in slice.iter().enumerate() {
            total += dy[row * last + col] * value * inverse_rms * gamma[col];
        }
    }
    total
}

fn check_rms_norm_gradients(dims: &[u64], x: &[f64], gamma: &[f64], dy: &[f64], epsilon: f32) {
    let mut types = Types::new();
    let x_ty = types.tensor(dims);
    let gamma_ty = types.tensor(&dims[dims.len() - 1..]);
    if dims.len() == 2 {
        // The per-row reduced type `SumAxis(axis = 1)` produces.
        types.tensor(&dims[..1]);
    }
    let x_dims: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
    let last = *x_dims.last().expect("non-empty dims");
    let run = run_rms_norm(
        &types.table,
        x_ty,
        Some(gamma_ty),
        dims.len() as i64 - 1,
        epsilon,
        &Val::tensor(&x_dims, x),
        &Val::tensor(&[last], gamma),
        &Val::tensor(&x_dims, dy),
        None,
    )
    .expect("RmsNorm VJP emits for a supported rank and last axis");
    let dx = &run.values[&run.cotangents[&X]].data;
    let dgamma = &run.values[&run.cotangents[&GAMMA]].data;
    assert_close(
        dx,
        &finite_difference(x, |candidate| {
            rms_norm_scalar_loss(candidate, gamma, dy, last, epsilon)
        }),
        FD_TOLERANCE,
        "dx",
    );
    assert_close(
        dgamma,
        &finite_difference(gamma, |candidate| {
            rms_norm_scalar_loss(x, candidate, dy, last, epsilon)
        }),
        FD_TOLERANCE,
        "dgamma",
    );
}

// ── RmsNorm: gradients ──────────────────────────────────────────────────

#[test]
fn rms_norm_vjp_rank1_matches_finite_difference() {
    check_rms_norm_gradients(
        &[5],
        &[1.0, -2.0, 0.5, 3.0, -1.5],
        &[1.2, 0.8, 1.1, 0.9, 1.3],
        &[0.7, -0.3, 1.1, 0.4, -0.9],
        1.0e-5,
    );
}

#[test]
fn rms_norm_vjp_rank2_normalizes_each_row_independently() {
    check_rms_norm_gradients(
        &[2, 3],
        &[1.0, -2.0, 0.5, 3.0, -1.5, 0.25],
        &[1.2, 0.8, 1.1],
        &[0.7, -0.3, 1.1, 0.4, -0.9, 0.6],
        1.0e-5,
    );
}

#[test]
fn rms_norm_vjp_honours_the_epsilon_operand() {
    // A large epsilon moves the gradient far from the epsilon-free value, so a
    // rule that ignored `epsilon_bits` could not match the finite difference.
    check_rms_norm_gradients(
        &[4],
        &[0.3, -0.2, 0.1, 0.4],
        &[1.0, 0.5, -1.0, 2.0],
        &[1.0, 1.0, 1.0, 1.0],
        0.25,
    );
}

#[test]
fn rms_norm_vjp_adds_to_an_existing_x_cotangent() {
    let mut types = Types::new();
    let x_ty = types.tensor(&[3]);
    let gamma_ty = types.tensor(&[3]);
    let x = Val::tensor(&[3], &[0.5, -1.0, 2.0]);
    let gamma = Val::tensor(&[3], &[1.0, 2.0, 3.0]);
    let dy = Val::tensor(&[3], &[0.1, 0.2, 0.3]);
    let prior = Val::tensor(&[3], &[10.0, 20.0, 30.0]);
    let fresh = run_rms_norm(
        &types.table,
        x_ty,
        Some(gamma_ty),
        0,
        1.0e-5,
        &x,
        &gamma,
        &dy,
        None,
    )
    .expect("fresh");
    let accumulated = run_rms_norm(
        &types.table,
        x_ty,
        Some(gamma_ty),
        0,
        1.0e-5,
        &x,
        &gamma,
        &dy,
        Some(&prior),
    )
    .expect("accumulated");
    let expected: Vec<f64> = fresh.values[&fresh.cotangents[&X]]
        .data
        .iter()
        .zip(&prior.data)
        .map(|(g, p)| g + p)
        .collect();
    assert_close(
        &accumulated.values[&accumulated.cotangents[&X]].data,
        &expected,
        1.0e-12,
        "accumulated dx",
    );
}

// ── RmsNorm: fail-closed contract ───────────────────────────────────────

fn rms_norm_issues(
    types: &Types,
    x_ty: TypeId,
    gamma_ty: Option<TypeId>,
    axis: i64,
) -> Vec<&'static str> {
    let one = Val::tensor(&[1], &[1.0]);
    let errors = match run_rms_norm(
        &types.table,
        x_ty,
        gamma_ty,
        axis,
        1.0e-5,
        &one,
        &one,
        &one,
        None,
    ) {
        Ok(_) => panic!("expected the RmsNorm VJP to fail closed"),
        Err(errors) => errors,
    };
    issues(&errors)
}

#[test]
fn rms_norm_vjp_rejects_a_tensor_without_a_known_rank() {
    let mut types = Types::new();
    let x_ty = types.tensor_of_shape(IndexExpr::Unspecified);
    let gamma_ty = types.tensor(&[3]);
    assert_eq!(
        rms_norm_issues(&types, x_ty, Some(gamma_ty), 0),
        ["reverse_ad_rms_norm_rank"]
    );
}

#[test]
fn rms_norm_vjp_rejects_ranks_outside_one_and_two() {
    let mut types = Types::new();
    let gamma_ty = types.tensor(&[3]);
    let rank0 = types.tensor(&[]);
    let rank3 = types.tensor(&[2, 2, 3]);
    for x_ty in [rank0, rank3] {
        assert_eq!(
            rms_norm_issues(&types, x_ty, Some(gamma_ty), 0),
            ["reverse_ad_rms_norm_rank"]
        );
    }
}

#[test]
fn rms_norm_vjp_requires_the_forward_last_axis() {
    let mut types = Types::new();
    let x_ty = types.tensor(&[2, 3]);
    let gamma_ty = types.tensor(&[3]);
    for axis in [0, -1, 2] {
        assert_eq!(
            rms_norm_issues(&types, x_ty, Some(gamma_ty), axis),
            ["reverse_ad_rms_norm_axis"],
            "axis {axis}"
        );
    }
}

#[test]
fn rms_norm_vjp_requires_a_recorded_tensor_gamma() {
    let mut types = Types::new();
    let x_ty = types.tensor(&[3]);
    assert_eq!(
        rms_norm_issues(&types, x_ty, None, 0),
        ["reverse_ad_missing_replay_type"]
    );
    let scalar_gamma = types.f32_ty;
    assert_eq!(
        rms_norm_issues(&types, x_ty, Some(scalar_gamma), 0),
        ["reverse_ad_rms_norm_gamma"]
    );
}

#[test]
fn rms_norm_vjp_rank2_requires_an_interned_per_row_type() {
    let mut types = Types::new();
    let x_ty = types.tensor(&[2, 3]);
    let gamma_ty = types.tensor(&[3]);
    // `tensor<f32, [2]>` was never interned, so `SumAxis(1)` has no result type.
    assert_eq!(
        rms_norm_issues(&types, x_ty, Some(gamma_ty), 1),
        ["reverse_ad_rms_norm_missing_reduced_type"]
    );
}

#[test]
fn rms_norm_vjp_requires_a_known_last_axis_size() {
    let mut types = Types::new();
    let two = types.table.intern_index(IndexExpr::Literal(2));
    let unspecified = types.table.intern_index(IndexExpr::Unspecified);
    let shape = types
        .table
        .intern_index(IndexExpr::Tuple(vec![two, unspecified]));
    let x_ty = types.table.tensor_with_shape(types.f32_ty, shape);
    let gamma_ty = types.tensor(&[3]);
    types.tensor(&[2]);
    assert_eq!(
        rms_norm_issues(&types, x_ty, Some(gamma_ty), 1),
        ["reverse_ad_rms_norm_requires_known_axis_size"]
    );
}

// ── Rope: sign mask ─────────────────────────────────────────────────────

fn sign_mask(types: &Types, x_ty: TypeId) -> Result<Vec<f64>, Vec<ReverseAdError>> {
    let mut names = names_after_fixture();
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types.table,
        AirFunctionId(0),
    );
    let mask = emit_rope_sign_mask(&mut emitter, x_ty, span())?;
    let binding = body
        .iter()
        .find(|binding| binding.value == mask)
        .expect("mask binding");
    assert_eq!(
        binding.ty, x_ty,
        "the mask must retain the input tensor shape"
    );
    Ok(evaluate(&body, &[])[&mask].data.clone())
}

fn types_with_scalar_array() -> Types {
    let mut types = Types::new();
    types.table.intern(Type::Array(types.f32_ty));
    types
}

#[test]
fn rope_sign_mask_alternates_and_restarts_each_row() {
    let mut types = types_with_scalar_array();
    let rank1 = types.tensor(&[4]);
    assert_eq!(
        sign_mask(&types, rank1).expect("rank 1"),
        [1.0, -1.0, 1.0, -1.0]
    );
    // An odd row width would carry the previous row's parity into the next
    // row if the mask did not restart at each row boundary.
    let rank2 = types.tensor(&[2, 3]);
    assert_eq!(
        sign_mask(&types, rank2).expect("rank 2"),
        [1.0, -1.0, 1.0, 1.0, -1.0, 1.0]
    );
}

#[test]
fn rope_sign_mask_rejects_inputs_it_cannot_materialize() {
    let mut types = types_with_scalar_array();
    let not_a_tensor = types.f32_ty;
    let symbolic = types.tensor_of_shape(IndexExpr::Unspecified);
    let empty = types.tensor(&[0]);
    let huge = types.tensor(&[1 << 40, 1 << 40]);
    for (label, ty) in [
        ("not a tensor", not_a_tensor),
        ("non-literal dims", symbolic),
        ("zero width", empty),
        ("element count overflow", huge),
    ] {
        let errors = sign_mask(&types, ty).expect_err(label);
        assert_eq!(issues(&errors), ["reverse_ad_rope_shape"], "{label}");
    }
}

#[test]
fn rope_sign_mask_requires_an_interned_scalar_array_type() {
    let mut types = Types::new();
    let x_ty = types.tensor(&[4]);
    let errors = sign_mask(&types, x_ty).expect_err("no array type interned");
    assert_eq!(issues(&errors), ["reverse_ad_rope_shape"]);
}

// ── Rope: gradients ─────────────────────────────────────────────────────

fn run_rope(
    types: &Types,
    x_ty: TypeId,
    pos: i64,
    dim: i64,
    dy: &Val,
) -> Result<(Val, Vec<AirBinding>), Vec<ReverseAdError>> {
    let mut names = names_after_fixture();
    let mut body = Vec::new();
    let mut cotangents = FxHashMap::default();
    let mut emitter = VjpEmitter::new(
        &mut body,
        &mut cotangents,
        &mut names,
        &types.table,
        AirFunctionId(0),
    );
    emit_rope_vjp(
        &mut emitter,
        pos,
        dim,
        TABLE,
        OperandVjp {
            arg: X,
            grad_ty: x_ty,
            result_ty: x_ty,
            upstream: UPSTREAM,
            span: span(),
        },
    )?;
    // The table is a non-differentiated data operand; the evaluator derives
    // the angles from `pos` and `dim`, so any value will do for it.
    let values = evaluate(
        &body,
        &[(UPSTREAM, dy.clone()), (TABLE, Val::tensor(&[1], &[0.0]))],
    );
    assert!(
        !cotangents.contains_key(&TABLE),
        "the rope table owns no gradient slot"
    );
    Ok((values[&cotangents[&X]].clone(), body))
}

/// `sum(dy * rope(x))`, the scalar whose gradient in `x` the rule must give.
fn rope_scalar_loss(x: &[f64], dy: &[f64], last: usize, pos: i64, dim: i64) -> f64 {
    rope_rows(x, last, pos, dim)
        .iter()
        .zip(dy)
        .map(|(y, d)| y * d)
        .sum()
}

fn check_rope_gradient(dims: &[u64], pos: i64, dim: i64, x: &[f64], dy: &[f64]) {
    let mut types = types_with_scalar_array();
    let x_ty = types.tensor(dims);
    let x_dims: Vec<usize> = dims.iter().map(|d| *d as usize).collect();
    let last = *x_dims.last().expect("non-empty dims");
    let (dx, _) = run_rope(&types, x_ty, pos, dim, &Val::tensor(&x_dims, dy))
        .expect("Rope VJP emits for a supported rank, position and dim");
    assert_close(
        &dx.data,
        &finite_difference(x, |candidate| {
            rope_scalar_loss(candidate, dy, last, pos, dim)
        }),
        FD_TOLERANCE,
        "rope dx",
    );
    // The adjoint of a rotation is the rotation by the negated angle.
    assert_close(
        &dx.data,
        &rope_rows(dy, last, -pos, dim),
        1.0e-12,
        "rope dx against the inverse rotation",
    );
}

#[test]
fn rope_vjp_rank1_matches_finite_difference() {
    check_rope_gradient(
        &[6],
        3,
        6,
        &[1.0, -2.0, 0.5, 3.0, -1.5, 0.75],
        &[0.7, -0.3, 1.1, 0.4, -0.9, 0.2],
    );
}

#[test]
fn rope_vjp_rank2_rotates_every_row_with_the_same_angles() {
    check_rope_gradient(
        &[2, 4],
        2,
        4,
        &[1.0, -2.0, 0.5, 3.0, -1.5, 0.75, 0.25, -0.5],
        &[0.7, -0.3, 1.1, 0.4, -0.9, 0.2, 0.6, -1.2],
    );
}

#[test]
fn rope_vjp_passes_elements_past_dim_through_unchanged() {
    let dy = [0.7, -0.3, 1.1, 0.4, -0.9, 0.2];
    check_rope_gradient(&[6], 5, 4, &[1.0, -2.0, 0.5, 3.0, -1.5, 0.75], &dy);
    let mut types = types_with_scalar_array();
    let x_ty = types.tensor(&[6]);
    let (dx, _) = run_rope(&types, x_ty, 5, 4, &Val::tensor(&[6], &dy)).expect("rope");
    assert_eq!(dx.data[4..], dy[4..], "the untouched tail is not rotated");
}

#[test]
fn rope_vjp_at_position_zero_is_the_identity() {
    let dy = [0.7, -0.3, 1.1, 0.4];
    let mut types = types_with_scalar_array();
    let x_ty = types.tensor(&[4]);
    let (dx, _) = run_rope(&types, x_ty, 0, 4, &Val::tensor(&[4], &dy)).expect("rope");
    assert_close(&dx.data, &dy, 1.0e-12, "position zero");
}

#[test]
fn rope_vjp_reuses_the_table_operand_in_the_inverse_rotation() {
    let mut types = types_with_scalar_array();
    let x_ty = types.tensor(&[4]);
    let (_, body) = run_rope(&types, x_ty, 1, 4, &Val::tensor(&[4], &[1.0; 4])).expect("rope");
    let tables: Vec<AirValueId> = body
        .iter()
        .filter_map(|binding| match &binding.expr {
            AirExpr::TensorOp {
                op: AirTensorOp::Rope { pos, dim },
                args,
            } => {
                assert_eq!(
                    (*pos, *dim),
                    (1, 4),
                    "the inverse keeps the forward pos/dim"
                );
                Some(args[1])
            }
            _ => None,
        })
        .collect();
    assert_eq!(tables, [TABLE], "the caller's table feeds the inverse");
}

#[test]
fn rope_vjp_rejects_unsupported_contracts() {
    let mut types = types_with_scalar_array();
    let unspecified = types.tensor_of_shape(IndexExpr::Unspecified);
    let rank0 = types.tensor(&[]);
    let rank3 = types.tensor(&[2, 2, 4]);
    let rank1 = types.tensor(&[4]);
    let dy = Val::tensor(&[4], &[1.0; 4]);
    let cases: [(&str, TypeId, i64, i64, &str); 7] = [
        ("unknown rank", unspecified, 1, 4, "reverse_ad_rope_rank"),
        ("rank 0", rank0, 1, 4, "reverse_ad_rope_rank"),
        ("rank 3", rank3, 1, 4, "reverse_ad_rope_rank"),
        ("zero dim", rank1, 1, 0, "reverse_ad_rope_dim"),
        ("negative dim", rank1, 1, -4, "reverse_ad_rope_dim"),
        ("odd dim", rank1, 1, 3, "reverse_ad_rope_dim"),
        (
            "negative position",
            rank1,
            -1,
            4,
            "reverse_ad_rope_position",
        ),
    ];
    for (label, ty, pos, dim, issue) in cases {
        let errors = run_rope(&types, ty, pos, dim, &dy)
            .map(|_| ())
            .expect_err(label);
        assert_eq!(issues(&errors), [issue], "{label}");
    }
}

#[test]
fn rope_vjp_surfaces_sign_mask_failures() {
    // No scalar array type is interned, so the mask cannot be built and the
    // rule must fail closed instead of emitting a mask-free (wrong) inverse.
    let mut types = Types::new();
    let x_ty = types.tensor(&[4]);
    let errors = run_rope(&types, x_ty, 1, 4, &Val::tensor(&[4], &[1.0; 4]))
        .map(|_| ())
        .expect_err("mask failure");
    assert_eq!(issues(&errors), ["reverse_ad_rope_shape"]);
}

#[test]
fn missing_tensor_operand_fails_closed() {
    let errors =
        required_vjp_operand(&[], 1, AirTensorOp::Mul, span()).expect_err("missing operand");
    assert_eq!(issues(&errors), ["reverse_ad_tensor_op_arity"]);
}

// ── Scan extent ─────────────────────────────────────────────────────────

#[test]
fn literal_scan_extent_admits_one_through_the_unroll_cap() {
    let mut types = Types::new();
    for extent in [1_u64, 5, 1024] {
        let ty = types.tensor(&[extent]);
        assert_eq!(
            literal_scan_extent(ty, &types.table),
            Some(extent as usize),
            "extent {extent}"
        );
    }
}

#[test]
fn literal_scan_extent_declines_empty_oversized_and_unknown_extents() {
    let mut types = Types::new();
    let empty = types.tensor(&[0]);
    let over_cap = types.tensor(&[1025]);
    let unknown = types.tensor_of_shape(IndexExpr::Unspecified);
    let not_a_tensor = types.f32_ty;
    for (label, ty) in [
        ("empty", empty),
        ("over the unroll cap", over_cap),
        ("unknown extent", unknown),
        ("not a tensor", not_a_tensor),
    ] {
        assert_eq!(literal_scan_extent(ty, &types.table), None, "{label}");
    }
}

#[test]
fn callee_slot_classification_admits_record_and_skips_non_differentiable_args() {
    let mut types = Types::new();
    let mut interner = radix_lexer::Interner::new();
    let w = interner.intern("w");
    let tensor_ty = types.tensor(&[2, 2]);
    let int_ty = types.table.primitive(Primitive::Int);
    let record_ty = types.table.record([(w, tensor_ty)]);
    let ret_tuple_ty = types.table.tuple(vec![record_ty, tensor_ty]);
    let schema = radix_types::record_projection::RecordLeafSchema::extract(
        DefId(42),
        record_ty,
        &types.table,
        &interner,
    )
    .unwrap();
    let projection = schema.select(&[Vec::new()], &types.table).unwrap();

    let int_arg = AirValueId(0);
    let record_arg = AirValueId(1);
    let tensor_arg = AirValueId(2);
    let call_result = AirValueId(3);
    let seed = AirValueId(4);

    let block_bindings = vec![AirBinding {
        value: call_result,
        expr: AirExpr::Call {
            callee: DefId(50),
            args: vec![int_arg, record_arg, tensor_arg],
        },
        ty: types.f32_ty,
        span: span(),
        role: AirOriginRole::Primal,
    }];

    let mut replay_type_map = FxHashMap::default();
    replay_type_map.insert(int_arg, int_ty);
    replay_type_map.insert(record_arg, record_ty);
    replay_type_map.insert(tensor_arg, tensor_ty);
    replay_type_map.insert(call_result, types.f32_ty);

    let callee_companions = FxHashMap::from_iter([(
        DefId(50),
        CalleeCompanionInfo {
            companion_def_id: DefId(51),
            func_sig_ret: ret_tuple_ty,
            param_count: 2,
            record_projection: Some((1, projection)),
            selected_param_indices: None,
            saves: None,
        },
    )]);

    let mut names = AirNameAllocator::new();
    for _ in 0..10 {
        names.value();
    }
    let mut body_bindings = Vec::new();
    let mut cotangents = FxHashMap::default();

    walk_block_reverse(
        &block_bindings,
        call_result,
        seed,
        &replay_type_map,
        &mut body_bindings,
        &mut cotangents,
        types.f32_ty,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        &callee_companions,
        &FxHashMap::default(),
    )
    .expect("record and tensor callee args must classify into 2 gradient slots");

    assert!(!cotangents.contains_key(&int_arg));
    assert!(cotangents.contains_key(&record_arg));
    assert!(cotangents.contains_key(&tensor_arg));

    // Missing metadata must not silently assign this record a gradient slot.
    let mut missing_projection = callee_companions.clone();
    missing_projection
        .get_mut(&DefId(50))
        .unwrap()
        .record_projection = None;
    let errors = walk_block_reverse(
        &block_bindings,
        call_result,
        seed,
        &replay_type_map,
        &mut Vec::new(),
        &mut FxHashMap::default(),
        types.f32_ty,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        &missing_projection,
        &FxHashMap::default(),
    )
    .expect_err("a record without callee projection must be refused");
    assert!(errors.iter().any(|error| matches!(
        error,
        ReverseAdError::ExpressionUnsupported {
            issue: "reverse_ad_callee_record_projection_missing",
            ..
        }
    )));

    // A frozen projection needs a distinct, interned gradient record type.
    let mut missing_gradient = callee_companions.clone();
    missing_gradient
        .get_mut(&DefId(50))
        .unwrap()
        .record_projection = Some((1, schema.select(&[], &types.table).unwrap()));
    let errors = walk_block_reverse(
        &block_bindings,
        call_result,
        seed,
        &replay_type_map,
        &mut Vec::new(),
        &mut FxHashMap::default(),
        types.f32_ty,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        &missing_gradient,
        &FxHashMap::default(),
    )
    .expect_err("a missing gradient type must not silently drop the record slot");
    assert!(errors.iter().any(|error| matches!(
        error,
        ReverseAdError::ExpressionUnsupported {
            issue: "reverse_ad_callee_record_gradient_type_missing",
            ..
        }
    )));
}

// ── Scalar Float literal binding invariant ──────────────────────────────

/// Every scalar `AirLiteral::Float` binding a VJP emits must carry the scalar
/// element type. The AIR→MIR bridge types each binding's local from
/// `binding.ty`; a Float literal bound with the tensor `grad_ty` reaches
/// clif-jit as a Float value assigned to a Tensor slot and declines the
/// program with `representation mismatch Float to Tensor`.
fn assert_scalar_float_bindings_carry_element_types(op: AirTensorOp, expected_literals: usize) {
    let mut types = Types::new();
    let x_ty = types.tensor(&[4]);
    // The loss upstream is a plain scalar in the corpus path, not a rank-0
    // tensor: `media(x.relu())` types its mean result as the element type.
    let scalar_ty = types.table.primitive(Primitive::Float);
    types.table.unit();
    types.table.tuple(vec![x_ty]);
    types.table.tuple(vec![x_ty, x_ty]);
    let primal = AirFunction {
        id: crate::AirFunctionId(0),
        source: DefId(700),
        name: radix_lexer::Symbol(700),
        params: vec![crate::AirParam {
            value: X,
            source: DefId(701),
            name: Some(radix_lexer::Symbol(701)),
            ty: x_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: span(),
        }],
        body: crate::AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp { op, args: vec![X] },
                    ty: x_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Mean,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(5)),
            span(),
        ),
        return_ty: scalar_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    crate::reverse_ad::ensure_relu_mask_types(&primal, &mut types.table);
    let mut names = AirNameAllocator::new();
    let companion = crate::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        DefId(702),
        radix_lexer::Symbol(702),
        &FxHashMap::default(),
    )
    .unwrap_or_else(|errors| panic!("{op:?}: transform should succeed: {errors:?}"));

    let mut float_literals = 0;
    for binding in &companion.body.bindings {
        if matches!(&binding.expr, AirExpr::Literal(AirLiteral::Float(_))) {
            float_literals += 1;
            assert_eq!(
                binding.ty, types.f32_ty,
                "{op:?}: scalar Float literal must carry the tensor element type"
            );
        }
    }
    assert!(
        float_literals >= expected_literals,
        "{op:?}: expected at least {expected_literals} scalar Float literals, found {float_literals}"
    );
}

#[test]
fn relu_vjp_binds_its_zero_literal_as_a_scalar() {
    assert_scalar_float_bindings_carry_element_types(AirTensorOp::Relu, 1);
}

#[test]
fn relu_vjp_emits_gt_and_select_with_bool_mask_and_fails_closed_without_mask_type() {
    let mut types = Types::new();
    let x_ty = types.tensor(&[4]);
    let scalar_ty = types.f32_ty;
    types.table.unit();
    types.table.tuple(vec![x_ty]);
    let primal = AirFunction {
        id: crate::AirFunctionId(0),
        source: DefId(710),
        name: radix_lexer::Symbol(710),
        params: vec![crate::AirParam {
            value: X,
            source: DefId(711),
            name: Some(radix_lexer::Symbol(711)),
            ty: x_ty,
            mode: radix_hir::HirParamMode::Owned,
            span: span(),
        }],
        body: crate::AirBlock::new(
            vec![
                AirBinding {
                    value: AirValueId(4),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Relu,
                        args: vec![X],
                    },
                    ty: x_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
                AirBinding {
                    value: AirValueId(5),
                    expr: AirExpr::TensorOp {
                        op: AirTensorOp::Sum,
                        args: vec![AirValueId(4)],
                    },
                    ty: scalar_ty,
                    span: span(),
                    role: AirOriginRole::Primal,
                },
            ],
            Some(AirValueId(5)),
            span(),
        ),
        return_ty: scalar_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };

    // Without `ensure_relu_mask_types`, the walk must fail closed with
    // `reverse_ad_relu_missing_mask_type` rather than mistyping the mask.
    let mut names = AirNameAllocator::new();
    let missing_err = crate::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        DefId(712),
        radix_lexer::Symbol(712),
        &FxHashMap::default(),
    )
    .expect_err("ReLU VJP must fail closed when tensor<bool, shape> is not interned");
    assert!(
        missing_err.iter().any(|e| matches!(
            e,
            ReverseAdError::TypeAbsent {
                issue: "reverse_ad_relu_missing_mask_type",
                ..
            }
        )),
        "expected reverse_ad_relu_missing_mask_type, got {missing_err:?}"
    );

    // After pre-interning, ReLU VJP emits `zero = 0.0`, `mask = Gt(x, zero)`
    // with `tensor<bool, [4]>`, and `Select(mask, upstream, zero)` with `x_ty`.
    crate::reverse_ad::ensure_relu_mask_types(&primal, &mut types.table);
    let mut names = AirNameAllocator::new();
    let companion = crate::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        DefId(712),
        radix_lexer::Symbol(712),
        &FxHashMap::default(),
    )
    .expect("ReLU VJP should succeed with bool mask interned");

    let vjp_bindings = &companion.body.bindings[primal.body.bindings.len()..];
    let zero_binding = vjp_bindings
        .iter()
        .find(|b| matches!(b.expr, AirExpr::Literal(AirLiteral::Float(v)) if v == 0.0))
        .expect("ReLU VJP must bind scalar 0.0");
    assert_eq!(zero_binding.ty, types.f32_ty);

    let gt_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Gt,
                    args,
                } if args == &[X, zero_binding.value]
            )
        })
        .expect("ReLU VJP must emit Gt(x, 0.0)");
    let bool_ty = types.table.primitive(radix_types::Primitive::Bool);
    assert!(
        matches!(types.table.get(gt_binding.ty), radix_types::Type::Tensor(e, _) if *e == bool_ty),
        "Gt mask binding must carry a boolean tensor type"
    );

    let select_binding = vjp_bindings
        .iter()
        .find(|b| {
            matches!(
                &b.expr,
                AirExpr::TensorOp {
                    op: AirTensorOp::Select,
                    args,
                } if args.len() == 3 && args[0] == gt_binding.value && args[2] == zero_binding.value
            )
        })
        .expect("ReLU VJP must emit Select(mask, upstream, 0.0)");
    assert_eq!(select_binding.ty, x_ty);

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
}

#[test]
fn sqrt_vjp_binds_its_two_literal_as_a_scalar() {
    assert_scalar_float_bindings_carry_element_types(AirTensorOp::Sqrt, 1);
}

#[test]
fn gelu_vjp_binds_its_constants_as_scalars() {
    assert_scalar_float_bindings_carry_element_types(AirTensorOp::Gelu, 5);
}

/// The cross-entropy VJP folds its batch row count (the product of the
/// leading axes) into a scalar `AirLiteral::Float` divisor; like the
/// elementwise constants above, it must carry a scalar type so the
/// companion lowers through clif-jit instead of declining with
/// `representation mismatch Float to Tensor`.
#[test]
fn crux_entropia_vjp_binds_its_batch_divisor_literal_as_a_scalar() {
    let mut types = Types::new();
    // Rank-2 logits: the VJP divides by the batch row count (axis 0), which
    // constant-folds to the Float literal the assertion counts. The loss is a
    // plain scalar in the corpus path (`fn entropy(...) → f32`), not a
    // rank-0 tensor.
    let logits_ty = types.tensor(&[2, 2]);
    // The per-row type `SumAxis(axis = 1)` produces, interned by the type setup
    // before the immutable transform runs.
    types.tensor(&[2]);
    let scalar_ty = types.f32_ty;
    types.table.unit();
    types.table.tuple(vec![logits_ty]);
    types.table.tuple(vec![logits_ty, logits_ty]);
    let targets = AirValueId(1);
    let primal = AirFunction {
        id: crate::AirFunctionId(0),
        source: DefId(700),
        name: radix_lexer::Symbol(700),
        params: vec![
            crate::AirParam {
                value: X,
                source: DefId(701),
                name: Some(radix_lexer::Symbol(701)),
                ty: logits_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: span(),
            },
            crate::AirParam {
                value: targets,
                source: DefId(703),
                name: Some(radix_lexer::Symbol(703)),
                ty: logits_ty,
                mode: radix_hir::HirParamMode::Owned,
                span: span(),
            },
        ],
        body: crate::AirBlock::new(
            vec![AirBinding {
                value: AirValueId(4),
                expr: AirExpr::TensorOp {
                    op: AirTensorOp::CrossEntropy,
                    args: vec![X, targets],
                },
                ty: scalar_ty,
                span: span(),
                role: AirOriginRole::Primal,
            }],
            Some(AirValueId(4)),
            span(),
        ),
        return_ty: scalar_ty,
        span: span(),
        device: false,
        role: AirOriginRole::Primal,
    };
    let mut names = AirNameAllocator::new();
    let companion = crate::reverse_ad::transform_reverse_ad(
        &primal,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        DefId(702),
        radix_lexer::Symbol(702),
        &FxHashMap::default(),
    )
    .unwrap_or_else(|errors| panic!("transform should succeed: {errors:?}"));

    let mut float_literals = 0;
    let mut batch_divisor = None;
    for binding in &companion.body.bindings {
        if let AirExpr::Literal(AirLiteral::Float(value)) = &binding.expr {
            float_literals += 1;
            assert_eq!(
                binding.ty, scalar_ty,
                "Float literal must carry the element type"
            );
            if *value == 2.0 {
                batch_divisor = Some(binding.value);
            }
        }
    }
    let batch_divisor = batch_divisor.expect("expected batch row count literal 2.0");
    assert!(float_literals >= 1);
    assert!(
        companion.body.bindings.iter().any(|binding| matches!(
            &binding.expr,
            AirExpr::TensorOp { op: AirTensorOp::Div, args }
                if args.get(1) == Some(&batch_divisor)
        )),
        "batch row count must be used as divisor"
    );
}

/// The scalar `Unary { Neg }` VJP arm: a negated literal scaling a tensor leg
/// (the distillation-loss spelling `ps.ln() * -0.5`) receives a scalar
/// cotangent from the `Mul` rule's scalar-operand branch, and the walk must
/// pass that cotangent through negated into the literal instead of refusing
/// the binding with `reverse_ad_unsupported_binding`.
#[test]
fn scalar_negation_binding_passes_its_cotangent_through_negated() {
    fn binding(value: AirValueId, expr: AirExpr, ty: TypeId) -> AirBinding {
        AirBinding {
            value,
            expr,
            ty,
            span: span(),
            role: AirOriginRole::Primal,
        }
    }

    let mut types = Types::new();
    let tensor_ty = types.tensor(&[3]);
    let scalar_ty = types.f32_ty;

    // Replayed primal bindings for `sum(log(x) * -0.5)`.
    let x = AirValueId(0);
    let log_x = AirValueId(1);
    let half = AirValueId(2);
    let neg_half = AirValueId(3);
    let scaled = AirValueId(4);
    let loss = AirValueId(5);
    let upstream = AirValueId(6);

    let block_bindings = vec![
        binding(
            log_x,
            AirExpr::TensorOp {
                op: AirTensorOp::Log,
                args: vec![x],
            },
            tensor_ty,
        ),
        binding(half, AirExpr::Literal(AirLiteral::Float(0.5)), scalar_ty),
        binding(
            neg_half,
            AirExpr::Unary {
                op: AirUnOp::Neg,
                operand: half,
            },
            scalar_ty,
        ),
        binding(
            scaled,
            AirExpr::TensorOp {
                op: AirTensorOp::Mul,
                args: vec![log_x, neg_half],
            },
            tensor_ty,
        ),
        binding(
            loss,
            AirExpr::TensorOp {
                op: AirTensorOp::Sum,
                args: vec![scaled],
            },
            scalar_ty,
        ),
    ];

    let replay_type_map = FxHashMap::from_iter([
        (x, tensor_ty),
        (log_x, tensor_ty),
        (half, scalar_ty),
        (neg_half, scalar_ty),
        (scaled, tensor_ty),
        (loss, scalar_ty),
    ]);

    let mut names = AirNameAllocator::new();
    for _ in 0..8 {
        names.value();
    }
    let mut body_bindings = Vec::new();
    let mut cotangents = FxHashMap::default();

    walk_block_reverse(
        &block_bindings,
        loss,
        upstream,
        &replay_type_map,
        &mut body_bindings,
        &mut cotangents,
        scalar_ty,
        &mut names,
        &types.table,
        &FxHashMap::default(),
        &FxHashMap::default(),
        &FxHashMap::default(),
    )
    .unwrap_or_else(|errors| panic!("the negated-literal seam must walk: {errors:?}"));

    // The literal's cotangent is dead by the Literal arm, but the negation
    // itself must have been applied on the way: the accumulated cotangent of
    // `0.5` is -(sum(log(x))), not +sum(log(x)).
    let input = [0.4_f64, 0.9, 1.7];
    let mut values = evaluate(
        &block_bindings
            .iter()
            .chain(&body_bindings)
            .cloned()
            .collect::<Vec<_>>(),
        &[(x, Val::tensor(&[3], &input)), (upstream, Val::scalar(1.0))],
    );
    let log_sum: f64 = input.iter().map(|x| x.ln()).sum();
    let half_cot = values
        .remove(&cotangents[&half])
        .expect("the literal carries the propagated cotangent");
    assert_eq!(
        half_cot.data,
        vec![-log_sum],
        "the scalar negation arm must negate the propagated cotangent"
    );

    // The parameter gradient is the closed form d/dx sum(-0.5*ln x) = -0.5/x.
    let x_cot = values
        .remove(&cotangents[&x])
        .expect("the tensor parameter carries its cotangent");
    let expected: Vec<f64> = input.iter().map(|x| -0.5 / x).collect();
    assert_close(
        &x_cot.data,
        &expected,
        FD_TOLERANCE,
        "scalar-negation gradient",
    );
}

/// The permanent refusal the arm carries: `Not` and `BitNot` complement a
/// boolean or bit pattern and a `Neg` of an int negates a discrete value, so
/// none of them has a float cotangent. Each scalar `Unary` binding outside
/// the float-`Neg` admission on the derivative path must refuse as
/// not differentiable (`reverse_ad_unary_not_differentiable`) — never as a
/// not-yet decline, never by passing the cotangent through, and never by
/// falling into the catch-all `reverse_ad_unsupported_binding`.
#[test]
fn non_differentiable_scalar_unary_binding_on_the_derivative_path_refuses_permanently() {
    fn binding(value: AirValueId, expr: AirExpr, ty: TypeId) -> AirBinding {
        AirBinding {
            value,
            expr,
            ty,
            span: span(),
            role: AirOriginRole::Primal,
        }
    }

    for op in [AirUnOp::Not, AirUnOp::BitNot, AirUnOp::Neg] {
        let mut types = Types::new();
        let tensor_ty = types.tensor(&[3]);
        let int_ty = types.table.primitive(Primitive::Int);

        // The complemented (or int-negated) int constant scaling a tensor
        // leg, the int twin of the negated-literal spelling the admitting
        // corpus case uses.
        let x = AirValueId(0);
        let flags = AirValueId(1);
        let not_flags = AirValueId(2);
        let scaled = AirValueId(3);
        let loss = AirValueId(4);
        let upstream = AirValueId(5);

        let block_bindings = vec![
            binding(flags, AirExpr::Literal(AirLiteral::Int(1)), int_ty),
            binding(not_flags, AirExpr::Unary { op, operand: flags }, int_ty),
            binding(
                scaled,
                AirExpr::TensorOp {
                    op: AirTensorOp::Mul,
                    args: vec![x, not_flags],
                },
                tensor_ty,
            ),
            binding(
                loss,
                AirExpr::TensorOp {
                    op: AirTensorOp::Sum,
                    args: vec![scaled],
                },
                types.f32_ty,
            ),
        ];

        let replay_type_map = FxHashMap::from_iter([
            (x, tensor_ty),
            (flags, int_ty),
            (not_flags, int_ty),
            (scaled, tensor_ty),
            (loss, types.f32_ty),
        ]);

        let mut names = AirNameAllocator::new();
        for _ in 0..7 {
            names.value();
        }
        let mut body_bindings = Vec::new();
        let mut cotangents = FxHashMap::default();

        let errors = walk_block_reverse(
            &block_bindings,
            loss,
            upstream,
            &replay_type_map,
            &mut body_bindings,
            &mut cotangents,
            types.f32_ty,
            &mut names,
            &types.table,
            &FxHashMap::default(),
            &FxHashMap::default(),
            &FxHashMap::default(),
        )
        .expect_err("a non-differentiable scalar Unary on the derivative path must be refused");
        assert!(
            errors.iter().any(|error| matches!(
                error,
                ReverseAdError::ExpressionUnsupported {
                    issue: "reverse_ad_unary_not_differentiable",
                    ..
                }
            )),
            "{op:?}: expected the permanent not-differentiable refusal, got {errors:?}"
        );
    }
}
