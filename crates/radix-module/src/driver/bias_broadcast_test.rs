//! S6-C2 driver-level tests for the explicit bias-broadcast contract
//! (`addita_bias`).
//!
//! Proves, through the full language frontend (lex → parse → semantic →
//! HIR→AIR → reverse AD → AIR validation → MIR re-lowering), that:
//! - `x.addita_bias(b)` with the `[B,D]` + `[D]` pair compiles and its
//!   `[D]` operand gradient equals the FD oracle (gradient row 1e-4/1e-4,
//!   epsilon 1e-3 central);
//! - the lowered companion carries the S6-C1 cotangent reduction
//!   (SumAxis over the broadcast axis) for the bias operand;
//! - the forward bias add runs on CPU through the runner with the
//!   observable `[8]`-bias semantics;
//! - the backward-annotated source compiles through the driver.

#![expect(
    clippy::cast_precision_loss,
    reason = "test evaluator promotes Int elements to f64 for float comparison"
)]

use crate::air::{
    AirBinOp, AirExpr, AirFunction, AirLiteral, AirNameAllocator, AirProgram, AirTensorOp, AirValueId, lower_program,
    validate_program,
};
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, analyze_source};
use crate::semantic::{self, PassConfig};
use crate::test_support::test_session_la;
use radix_air_bridge::AirToMirContext;
use radix_lexer::Symbol;
use radix_types::TypeTable;
use std::collections::HashMap;

/// Full frontend to an AIR program plus the semantic type table the program's
/// `TypeId`s resolve against (mirrors `air/lower_test.rs`).
fn lower_with_types(source: &str) -> (AirProgram, TypeTable) {
    let la_pack = crate::locale::latin_locale_pack();
    let lex = crate::lexer::lex_with_locale_pack(source, &la_pack);
    let mut parse = crate::parser::parse(lex);
    let program = parse.program.expect("parse");
    let mut config = PassConfig::for_target(Target::MirWasm);
    config.locale_pack = Some(la_pack.clone());
    let result = semantic::analyze(&program, &config, &mut parse.interner);
    assert!(result.success(), "semantic analysis failed: {:?}", result.diagnostics);
    let semantic::SemanticResult { hir, types, radix_lanes, .. } = result;
    let air = lower_program(hir.as_ref().expect("hir"), &radix_lanes, &parse.interner, &types).expect("air lowering");
    (air, types)
}

/// The primal every C2 gradient test starts from:
/// `loss(x: [2,8], b: [8]) = media(x.addita_bias(b))`.
const BIAS_PRIMAL_SOURCE: &str = r#"
@ radix lane "air"
functio loss(tf32[2, 8] x, tf32[8] b) → fractus {
    redde x.addita_bias(b).mean()
}
"#;

/// A shape-aware straight-line evaluator over the S6-C1/S6-C2 companion AIR
/// (the ops the companion emits: Float/Int literals, scalar Binary, `Add`
/// with the rank-extension broadcast, elementwise Mul/Sub/Div, `Fill`,
/// `SumAxis`, `Mean`, and Tuple results).
#[derive(Debug, Clone)]
struct Shaped {
    shape: Vec<usize>,
    data: Vec<f64>,
}

impl Shaped {
    fn scalar(value: f64) -> Self {
        Self { shape: vec![], data: vec![value] }
    }

    fn count(&self) -> usize {
        self.shape.iter().product::<usize>().max(self.data.len())
    }
}

fn shaped(shape: &[usize], data: &[f64]) -> Shaped {
    Shaped { shape: shape.to_vec(), data: data.to_vec() }
}

fn evaluate_shaped(function: &AirFunction, seed: &HashMap<AirValueId, Shaped>) -> HashMap<AirValueId, Shaped> {
    let mut values: HashMap<AirValueId, Shaped> = seed.clone();
    for binding in &function.body.bindings {
        let result: Shaped = match &binding.expr {
            AirExpr::Copy(src) => values.get(src).cloned().expect("Copy source"),
            AirExpr::Literal(AirLiteral::Float(f)) => Shaped::scalar(*f),
            AirExpr::Literal(AirLiteral::Int(i)) => Shaped::scalar(*i as f64),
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
                    AirTensorOp::Mul => {
                        let b = values.get(&args[1]).expect("Mul rhs");
                        elementwise_or_broadcast(a, b, |x, y| x * y)
                    }
                    AirTensorOp::Sub => {
                        let b = values.get(&args[1]).expect("Sub rhs");
                        elementwise_or_broadcast(a, b, |x, y| x - y)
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
                    AirTensorOp::SumAxis { axis } => {
                        let axis =
                            usize::try_from(*axis).expect("SumAxis axis must be non-negative in shaped evaluator");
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
                Shaped { shape: vec![data.len()], data }
            }
            other => panic!("unsupported binding in shaped evaluator: {other:?}"),
        };
        values.insert(binding.value, result);
    }
    values
}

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
    // Rank-extension broadcast: the lower-rank operand replicates across the
    // leading axis of the higher-rank operand.
    let (higher, lower) = if a.shape.len() >= b.shape.len() { (a, b) } else { (b, a) };
    assert_eq!(
        higher.shape.len(),
        lower.shape.len() + 1,
        "shaped evaluator only supports the rank-extension pair"
    );
    assert_eq!(
        lower.shape,
        &higher.shape[1..],
        "shaped evaluator requires lower dims to equal higher trailing dims"
    );
    let rows = higher.shape[0];
    let mut lower_broadcast = Vec::with_capacity(lower.data.len().saturating_mul(rows));
    for _ in 0..rows {
        lower_broadcast.extend(lower.data.iter().copied());
    }
    let (a_data, b_data) = if a.shape.len() >= b.shape.len() {
        (&a.data, &lower_broadcast)
    } else {
        (&lower_broadcast, &b.data)
    };
    Shaped { shape: higher.shape.clone(), data: a_data.iter().zip(b_data).map(|(&x, &y)| op(x, y)).collect() }
}

fn fill_broadcast(shape: &[usize], value: &Shaped) -> Shaped {
    // Mirrors the runner's `TensorFill` (runtime.rs): tile the fill tensor to
    // the receiver element count — prefix-repeat each element when the fill
    // shape is a prefix, cycle the block otherwise. A scalar fill repeats.
    let count: usize = shape.iter().product();
    assert!(
        !(value.data.is_empty() || !count.is_multiple_of(value.data.len())),
        "fill tensor element count must divide receiver element count"
    );
    let data: Vec<f64> = if shape.starts_with(&value.shape) || value.shape.is_empty() {
        let repeats = count / value.data.len();
        value
            .data
            .iter()
            .flat_map(|&v| std::iter::repeat_n(v, repeats))
            .collect()
    } else {
        value.data.iter().copied().cycle().take(count).collect()
    };
    Shaped { shape: shape.to_vec(), data }
}

fn sum_axis(a: &Shaped, axis: usize) -> Shaped {
    assert!(axis < a.shape.len(), "SumAxis axis out of range");
    let mut out_shape = a.shape.clone();
    out_shape.remove(axis);
    let out_count: usize = out_shape.iter().product::<usize>().max(1);
    let mut data = vec![0.0; out_count];
    for flat in 0..a.data.len() {
        let mut out_idx = decode_index(flat, &a.shape);
        out_idx.remove(axis);
        data[flat_index(&out_idx, &out_shape)] += a.data[flat];
    }
    Shaped { shape: out_shape, data }
}

fn decode_index(flat: usize, shape: &[usize]) -> Vec<usize> {
    let mut index = vec![0; shape.len()];
    let mut remaining = flat;
    for axis in (0..shape.len()).rev() {
        index[axis] = remaining % shape[axis];
        remaining /= shape[axis];
    }
    index
}

fn flat_index(index: &[usize], shape: &[usize]) -> usize {
    let mut flat = 0;
    for (i, dim) in index.iter().enumerate() {
        flat = flat * shape[i] + dim;
    }
    flat
}

fn seed_params(function: &AirFunction, tensor_data: &[Shaped]) -> HashMap<AirValueId, Shaped> {
    let mut seed = HashMap::new();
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
fn extract_result_values(function: &AirFunction, map: &HashMap<AirValueId, Shaped>) -> Vec<Shaped> {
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
fn check_gradient_row(name: &str, observed: &[f64], reference: &[f64]) {
    const ATOL: f64 = 1e-4;
    const RTOL: f64 = 1e-4;
    assert_eq!(observed.len(), reference.len(), "{name}: observed/reference length mismatch");
    for (i, (&obs, &r)) in observed.iter().zip(reference).enumerate() {
        let bound = ATOL + RTOL * r.abs();
        let delta = (obs - r).abs();
        assert!(
            delta <= bound,
            "{name}[{i}]: companion={obs}, FD={r}, delta={delta:.3e} over bound {bound:.3e}"
        );
    }
}

fn central_difference(f: &dyn Fn(&[f64]) -> f64, params: &[f64], eps: f64) -> Vec<f64> {
    params
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let mut plus = params.to_vec();
            let mut minus = params.to_vec();
            plus[i] = p + eps;
            minus[i] = p - eps;
            (f(&plus) - f(&minus)) / (2.0 * eps)
        })
        .collect()
}

/// S6-C2: the `[D]` operand gradient of `x.addita_bias(b)` equals the FD
/// oracle through the full language frontend.
#[test]
fn added_bias_d_operand_gradient_matches_fd_oracle() {
    use crate::air::reverse_ad::transform_reverse_ad;

    let (mut program, mut types) = lower_with_types(BIAS_PRIMAL_SOURCE);
    let primal = program.functions.remove(0);

    // The production driver pre-interns the gradient-tuple type for every
    // AIR function (`prepare_air_backward_bundle`); this test bypasses the
    // driver and calls the transform directly, so the same pre-interning
    // applies here.
    let tensor_param_tys: Vec<radix_types::TypeId> = primal
        .params
        .iter()
        .filter(|p| crate::air::reverse_ad::is_tensor_type(p.ty, &types))
        .map(|p| p.ty)
        .collect();
    if !tensor_param_tys.is_empty() {
        types.tuple(tensor_param_tys);
    }

    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &handroll::FxHashMap::default(),
        radix_hir::DefId(100),
        Symbol(42),
        &handroll::FxHashMap::default(),
    )
    .expect("addita_bias companion generation should succeed");

    // The companion re-validates and re-lowers to MIR (only existing AIR ops,
    // A1).
    let companion_program = AirProgram { functions: vec![companion.clone()] };
    validate_program(&companion_program).expect("companion should validate");
    radix_air_bridge::to_mir_program(&companion_program, &AirToMirContext::new())
        .expect("companion should re-lower to MIR");

    // The bias cotangent must be reduced with SumAxis(axis=0) — the C1
    // cotangent reduction mechanism for the [8]-operand gradient.
    let sum_axis_0 = companion
        .body
        .bindings
        .iter()
        .any(|b| matches!(b.expr, AirExpr::TensorOp { op: AirTensorOp::SumAxis { axis: 0 }, .. }));
    assert!(sum_axis_0, "companion should emit SumAxis(axis=0) for the [8] bias");

    let x_data: Vec<f64> = (0..16).map(|i| f64::from(i) * 0.5 - 3.0).collect();
    let b_data: Vec<f64> = vec![-2.0, -1.0, 0.5, 2.0, 3.0, -0.5, 0.25, 1.75];

    let seed = seed_params(&companion, &[shaped(&[2, 8], &x_data), shaped(&[8], &b_data)]);
    let map = evaluate_shaped(&companion, &seed);
    let grads = extract_result_values(&companion, &map);
    assert_eq!(grads.len(), 2, "two gradients (x, b)");
    let grad_x = &grads[0];
    let grad_b = &grads[1];
    assert_eq!(grad_x.shape, vec![2, 8], "grad_x shape");
    assert_eq!(grad_b.shape, vec![8], "grad_b shape");

    // Independent FD oracle on the primal f(x,b) = mean(x + b_bc).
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

    check_gradient_row("dL/dx", &grad_x.data, &fd_x);
    check_gradient_row("dL/db", &grad_b.data, &fd_b);
}

/// S6-C2: the forward bias add runs on CPU through the runner with the
/// observable `[8]`-bias semantics (row broadcast).
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn added_bias_forward_runs_on_cpu_through_clif_jit() {
    use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};

    let source = r"incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    sit lista<f32> bias_flat ← [100.0, 200.0, 300.0, 400.0, 500.0, 600.0, 700.0, 800.0]
    sit tensor<f32, [2, 8]> x ← flat ↦ tensor<f32, [2, 8]>
    sit tensor<f32, [8]> b ← bias_flat ↦ tensor<f32, [8]>
    sit tensor<f32, [2, 8]> y ← x.addita_bias(b)
    nota y.mean()
}";

    let out = run_source_clif_jit(&ClifRunRequest::latin("bias.fab", source));

    // sum(x)=396 (1..8 plus 10..80 step 10), sum(b)=3600, y = x + b_bc →
    // sum(y) = 396 + 2*3600 = 7596; mean(y) = 7596/16 = 474.75.
    assert_eq!(out.assert_ok(), &["474.75"], "the [8]-bias broadcast mean must be 474.75");
}

/// S6-C2: the backward-annotated `addita_bias` source lowers through the
/// driver and installs both the primal and generated companion in MIR.
#[test]
fn added_bias_backward_source_compiles_through_the_driver() {
    let source = r#"
@ radix lane "air"
@ radix backward "loss_backward"
functio loss(tf32[2, 8] x, tf32[8] b) → fractus {
    redde x.addita_bias(b).mean()
}
"#;

    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(&session, "bias.fab", source, AnalyzeRequest::default())
        .expect("backward-annotated bias source should analyze");
    let lowered = super::lower_mir_with_context_for_target(&mut analysis, false, crate::driver::DeviceMode::Explicit)
        .unwrap_or_else(|error| panic!("backward-annotated bias source should lower: {}", error.message));
    let names: Vec<String> = lowered
        .validated
        .program()
        .functions
        .iter()
        .filter_map(|function| {
            function
                .name
                .map(|symbol| lowered.interner.resolve(symbol).to_owned())
        })
        .collect();
    assert!(
        names.iter().any(|name| name == "loss"),
        "the primal must remain in MIR: {names:?}"
    );
    assert!(
        names.iter().any(|name| name == "loss_backward"),
        "the generated companion must exist in MIR: {names:?}"
    );
}
