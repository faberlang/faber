//! GT19 product-boundary AD acceptance receipts, la locale.
//!
//! GT19 AD acceptance — the rope_norm backward companion, end-to-end through
//! the driver.
//!
//! The single-file runner must install AIR backward companions just like the
//! package MIR path. This pins an annotated mean-of-product primal and its
//! interprocedural unit residual through the public source runner, and the
//! batched `·` contraction receipt below runs a rank-3 matmul primal plus its
//! companion on the same runner, checking the forward and both operand
//! gradients against an independent f64 oracle. The reshape/transpose receipt
//! likewise checks the chained view gradients against an explicit permutation
//! oracle.
//!
//! # Front-end admission gap: indexed gather/scatter gradients
//!
//! The gather/scatter-add gradient chain is proven below at the AIR → MIR →
//! runtime-call boundary, not from source, because the front end admits no
//! source spelling for either indexed node on the AIR lane:
//!
//! - Source `gather` fails closed on a runtime `tensor<u32, [n]>` ids operand by
//!   design (K7c, `crates/radix-module/src/air/lower.rs:633-655`: "gather ids
//!   must be a literal integer array; a tensor<u32, [n]> ids operand is runtime
//!   data"). The AIR lane can only prove a statically literal id carrier.
//! - `scatter_add` has no source spelling at all
//!   (`crates/radix-air-nodes/src/nodes.rs:438-440`: source code cannot
//!   manufacture an AIR-only reverse node). It exists only as the compiler's
//!   reverse-AD VJP of `Gather`.
//! - No conversion on the AIR lane can turn a literal `lista<numerus>` into the
//!   literal ids carrier the node wants: `Conversio` fails closed
//!   (`crates/radix-module/src/air/lower.rs:433-480`, runtime conversion with no
//!   resolvable arm).
//!
//! Therefore no corpus exemplar for gather gradients exists in this need, and a
//! source-level admission is a separate language-change need rather than a
//! quiet extension here.

use crate::air::reverse_ad::transform_reverse_ad;
use crate::air::{
    AirBinding, AirBlock, AirExpr, AirFunction, AirFunctionId, AirLiteral, AirNameAllocator, AirParam, AirProgram,
    AirTensorOp, AirToMirContext, AirValueId, to_mir_program,
};
use crate::codegen::Target;
use crate::driver::{
    AnalyzeRequest, Config, Session, SpannedCodegenError, analyze_source, lower_mir_with_context_for_target,
};
use crate::hir::DefId;
use crate::lexer::{Span, Symbol};
use crate::mir::{
    BufferHost, MirAggregateFields, MirAggregateItem, MirCollectionOp, MirConstant, MirFunction, MirIntrinsic,
    MirOperand, MirPlaceBase, MirRuntimeCall, MirStatementKind, MirType, MirValidationContext, RunSourceError,
    run_source, validate_program as validate_mir_program,
};
use crate::test_support::test_session_la;
use handroll::FxHashMap;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable, i64s_from_literal_index};

/// Unwrap a driver result, panicking with the codegen error message
/// (`SpannedCodegenError` carries no `Debug` impl).
fn expect_codegen_ok<T>(result: Result<T, SpannedCodegenError>, what: &str) -> T {
    match result {
        Ok(value) => value,
        Err(error) => panic!("{what}: {}", error.message),
    }
}

/// Names of every lowered MIR function, resolved through the lowering
/// interner.
fn mir_function_names(program: &crate::mir::MirProgram, interner: &crate::lexer::Interner) -> Vec<String> {
    program
        .functions
        .iter()
        .filter_map(|f| f.name.map(|symbol| interner.resolve(symbol).to_owned()))
        .collect()
}

fn gt19_session() -> Session {
    Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::MirFmirBinary)
            .with_dev_locale_root(),
    )
}

fn run_gt19_la(name: &str, source: &str) -> Vec<String> {
    let session = gt19_session();
    let mut host = BufferHost::default();
    match run_source(&session, name, source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(RunSourceError::Frontend(diagnostics)) => {
            panic!("frontend should analyze cleanly: {diagnostics:?}")
        }
        Err(RunSourceError::Mir(error)) => panic!("lowering should be clean: {error:?}"),
        Err(RunSourceError::Stepper(errors)) => panic!("runner should run: {errors:?}"),
    }
}

fn parse_fractus_list(line: &str) -> Vec<f64> {
    let inner = line.trim().trim_start_matches('[').trim_end_matches(']');
    inner
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<f64>()
                .expect("list element must parse as fractus")
        })
        .collect()
}

/// Pinned `[2, 8]` fixture rows (mirrors `X_ROW_MAJOR` in
/// `rms_norm_intrinsic_test.rs`): row 0 is `[1.0..=8.0]`, row 1 is
/// `[0.5..=7.5]`. Both rows have non-zero mean.
const GT19_X_ROW_MAJOR: [f32; 16] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, //
    0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
];

/// Pinned affine gamma `[8]` (mirrors `GAMMA` in `rms_norm_intrinsic_test.rs`).
const GT19_GAMMA: [f32; 8] = [2.0, 1.0, 0.5, 1.5, 0.75, 1.25, 1.0, 0.5];

/// Analytic f64 reference for the pinned primal
/// `loss = media(x.rms_norm(axis 1, 1e-5, gamma))`. The forward mirrors
/// `rms_norm_reference` (per-row sum-of-squares mean, `r = 1/sqrt(mean+eps)`,
/// `y = x·r·gamma`); the chain rule through the full-tensor mean gives the
/// uniform upstream `1/(B·D)`, and per row with `s = mean(x²)+eps`:
///
/// - `dL/dx_i = gamma_i·u·r − x_i·r³·(Σ_j u·gamma_j·x_j)/n`
/// - `dL/dgamma_i = u·x_i·r`
fn gt19_rms_norm_mean_backward_reference(rows: usize, cols: usize) -> (f64, Vec<f64>, Vec<f64>) {
    const EPS: f64 = 1e-5;
    let n = f64::from(cols as u32);
    let upstream = 1.0 / f64::from(rows as u32 * cols as u32);
    let mut loss_sum = 0.0;
    let mut dx = vec![0.0; rows * cols];
    let mut dgamma = vec![0.0; cols];
    for row in 0..rows {
        let base = row * cols;
        let mean = GT19_X_ROW_MAJOR[base..base + cols]
            .iter()
            .map(|v| f64::from(*v) * f64::from(*v))
            .sum::<f64>()
            / n;
        let r = 1.0 / (mean + EPS).sqrt();
        let dot = (0..cols)
            .map(|j| upstream * f64::from(GT19_GAMMA[j]) * f64::from(GT19_X_ROW_MAJOR[base + j]))
            .sum::<f64>();
        for (j, cell) in dx[base..base + cols].iter_mut().enumerate() {
            let xi = f64::from(GT19_X_ROW_MAJOR[base + j]);
            *cell = f64::from(GT19_GAMMA[j]) * upstream * r - xi * r * r * r * dot / n;
            dgamma[j] += upstream * xi * r;
            loss_sum += xi * r * f64::from(GT19_GAMMA[j]);
        }
    }
    let loss = loss_sum / f64::from(rows as u32 * cols as u32);
    (loss, dx, dgamma)
}

/// Per-element close check (`atol = rtol = 1e-4`, the numeric-policy
/// gradient-row form used by `check_close` in `rms_norm_intrinsic_test.rs`).
fn gt19_check_close(name: &str, observed: &[f64], expected: &[f64]) {
    const ATOL: f64 = 1e-4;
    const RTOL: f64 = 1e-4;
    assert_eq!(observed.len(), expected.len(), "{name}: length mismatch");
    for (index, (observed, expected)) in observed.iter().zip(expected).enumerate() {
        assert!(
            (observed - expected).abs() <= ATOL + RTOL * expected.abs(),
            "{name}[{index}]: observed {observed} vs expected {expected}"
        );
    }
}

/// The GT19 rope backward companion fixture: an annotated `rope_norm` primal
/// over an interleaved `[rows, dim/2, 3]` table with
/// `theta_k = 8 * 100000^(-2k/8)`, cos and sin per pair, both rows identical.
/// `x` mirrors the pinned `rope_norm` fixture rows.
const GT19_ROPE_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "rope_backward"
functio rot(tf32[2, 8] x, tf32[2, 4, 3] table) → fractus {
    sit tensor<f32, [2, 8]> y ← x.rope_norm<magnitudo 8>(8, table)
    redde y.media()
}

functio unitas() → vacuum {
    tacet
}

incipit {
    sit lista<f32> flat ← [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, -1.5]
    sit tensor<f32, [2, 8]> x ← flat ↦ tensor<f32, [2, 8]>
    sit lista<f32> table_flat ← [8.0, -0.1455000338, 0.9893582466, 0.4498730602, 0.9005023096, 0.434851228, 0.0252982213, 0.9996800171, 0.0252955229, 0.0014226235, 0.9999989881, 0.001422623, 8.0, -0.1455000338, 0.9893582466, 0.4498730602, 0.9005023096, 0.434851228, 0.0252982213, 0.9996800171, 0.0252955229, 0.0014226235, 0.9999989881, 0.001422623]
    sit tensor<f32, [2, 4, 3]> rope_table ← table_flat ↦ tensor<f32, [2, 4, 3]>
    nota rot(x, rope_table)
    sit iuncta<tf32[2, 8], tf32[2, 4, 3]> gs ← rope_backward(x, rope_table, unitas(), 1.0)
    nota gs[0] ↦ lista<f32>
    nota gs[1] ↦ lista<f32>
}
"#;

#[test]
fn gt19_rope_backward_companion_compiles() {
    let session = test_session_la(Target::MirLlvm);
    let mut analysis = analyze_source(&session, "gt19_rope_backward.fab", GT19_ROPE_SOURCE, AnalyzeRequest::default())
        .expect("rope backward should analyze cleanly");
    let lowered = expect_codegen_ok(
        lower_mir_with_context_for_target(&mut analysis, false, crate::driver::DeviceMode::Explicit),
        "rope backward should lower after bundle application",
    );
    let names = mir_function_names(lowered.validated.program(), &lowered.interner);
    assert!(
        names.iter().any(|name| name == "rope_backward"),
        "rope backward companion must be installed; got functions: {names:?}"
    );
}

#[test]
fn gt19_rope_backward_prepares_tensor_constant_carriers_without_source_lists() {
    let source = r#"
@ radix lane "air"
@ radix backward "rope_backward"
functio rot(tf32[2, 8] x, tf32[2, 4, 3] table) → fractus {
    redde x.rope_norm<magnitudo 8>(8, table).media()
}
incipit { tacet }
"#;
    let session = test_session_la(Target::MirLlvm);
    let mut analysis = analyze_source(&session, "rope_constant_carriers.fab", source, AnalyzeRequest::default())
        .expect("rope primal without source lists should analyze cleanly");
    let bundle = expect_codegen_ok(
        crate::driver::prepare_air_backward_bundle(&mut analysis),
        "rope backward preparation should intern its constant carriers",
    );
    assert!(bundle.is_some(), "the annotated primal must prepare a backward bundle");
    let element = analysis
        .types
        .find_sized_numeric(Primitive::Fractus, NumericWidth::F32)
        .expect("the primal's f32 element type");
    let shape_element = analysis.types.primitive(Primitive::Numerus);
    assert!(
        analysis.types.find_array(element).is_some(),
        "the generated sign mask needs an interned flat-data list"
    );
    assert!(
        analysis.types.find_array(shape_element).is_some(),
        "the generated sign mask needs an interned shape list"
    );
}

/// Independent adjoint of consecutive-pair rotation for `mean(rope(x))`.
/// Derive the angles in f64 rather than calling the compiler's VJP or runner.
fn gt19_rope_mean_reference() -> (f64, Vec<f64>) {
    let x = [
        0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, -1.5,
    ];
    let mut loss = 0.0;
    let mut dx = Vec::with_capacity(x.len());
    for row in x.chunks_exact(8) {
        for (pair, values) in row.chunks_exact(2).enumerate() {
            let pair = f64::from(u32::try_from(pair).expect("four pinned pairs"));
            let theta = 8.0 * 100_000.0_f64.powf(-2.0 * pair / 8.0);
            let (sin, cos) = theta.sin_cos();
            loss += (values[0] * cos - values[1] * sin + values[0] * sin + values[1] * cos) / 16.0;
            dx.extend([(cos + sin) / 16.0, (cos - sin) / 16.0]);
        }
    }
    (loss, dx)
}

#[test]
fn gt19_rope_backward_runs_on_runner_path() {
    let (expected_loss, expected_dx) = gt19_rope_mean_reference();
    // A non-unit seed also pins the companion's upstream scaling.
    for seed in [1.0, -1.75] {
        let source = GT19_ROPE_SOURCE.replace("unitas(), 1.0)", &format!("unitas(), {seed:.2})"));
        let stdout = run_gt19_la("gt19_rope_backward.fab", &source);
        assert_eq!(stdout.len(), 3, "primal and both gradient slots should be printed");
        let loss = stdout[0]
            .parse::<f64>()
            .expect("rope loss should be numeric");
        gt19_check_close("rope loss", &[loss], &[expected_loss]);
        let expected_dx: Vec<f64> = expected_dx.iter().map(|dx| seed * dx).collect();
        gt19_check_close("rope grad_x", &parse_fractus_list(&stdout[1]), &expected_dx);
        // The table is caller-owned, non-differentiated data, not a trainable
        // angle tensor. Its explicit companion slot remains exactly zero.
        assert_eq!(parse_fractus_list(&stdout[2]), vec![0.0; 24]);
    }
}

#[test]
fn gt19_softmax_backward_runs_on_runner_path() {
    let source = r#"
functio unitas() → vacuum { tacet }

@ radix lane "air"
@ radix backward "soft_backward"
functio soft(tf32[2, 3] x, tf32[2, 3] weights) → fractus {
    sit tf32[2, 3] probabilities ← x.activatio_softmax()
    sit tf32[2, 3] weighted ← probabilities ⊙ weights
    redde weighted.media()
}

incipit {
    sit lista<f32> x_flat ← [1.0, 2.0, 3.0, -1.0, 0.5, 0.0]
    sit lista<f32> weights_flat ← [2.0, 1.0, 0.0, -0.5, 3.0, 1.5]
    sit tf32[2, 3] x ← x_flat ↦ tf32[2, 3]
    sit tf32[2, 3] weights ← weights_flat ↦ tf32[2, 3]
    nota soft(x, weights)
    sit iuncta<tf32[2, 3], tf32[2, 3]> gs ← soft_backward(x, weights, unitas(), 1.0)
    nota gs[0] ↦ lista<f32>
    nota gs[1] ↦ lista<f32>
}
"#;

    // Nonuniform row weights avoid the identically-zero derivative of
    // mean(softmax(x)); distinct rows distinguish last-axis from global softmax.
    let x = [1.0_f64, 2.0, 3.0, -1.0, 0.5, 0.0];
    let weights = [2.0, 1.0, 0.0, -0.5, 3.0, 1.5];
    let mut expected_loss = 0.0;
    let mut expected_dx = Vec::new();
    let mut expected_dw = Vec::new();
    for (row, weights) in x.chunks_exact(3).zip(weights.chunks_exact(3)) {
        let maximum = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = row.iter().map(|x| (x - maximum).exp()).collect();
        let denominator: f64 = exps.iter().sum();
        let probabilities: Vec<f64> = exps.iter().map(|x| x / denominator).collect();
        let weighted_sum: f64 = probabilities.iter().zip(weights).map(|(p, w)| p * w).sum();
        expected_loss += weighted_sum / 6.0;
        // dL/dx_i = p_i (w_i - sum_j p_j w_j) / 6; dL/dw_i = p_i / 6.
        expected_dx.extend(
            probabilities
                .iter()
                .zip(weights)
                .map(|(p, w)| p * (w - weighted_sum) / 6.0),
        );
        expected_dw.extend(probabilities.iter().map(|p| p / 6.0));
    }
    for seed in [1.0, -1.75] {
        let source = source.replace("unitas(), 1.0)", &format!("unitas(), {seed:.2})"));
        let stdout = run_gt19_la("gt19_softmax_backward.fab", &source);
        assert_eq!(stdout.len(), 3, "primal and both gradients should be printed");
        let loss = stdout[0]
            .parse::<f64>()
            .expect("softmax loss should be numeric");
        gt19_check_close("softmax loss", &[loss], &[expected_loss]);
        let dx: Vec<f64> = expected_dx.iter().map(|dx| seed * dx).collect();
        let dw: Vec<f64> = expected_dw.iter().map(|dw| seed * dw).collect();
        gt19_check_close("softmax grad_x", &parse_fractus_list(&stdout[1]), &dx);
        gt19_check_close("softmax grad_weights", &parse_fractus_list(&stdout[2]), &dw);
    }
}

#[test]
fn gt19_causal_mask_backward_zeroes_masked_positions_on_runner_path() {
    const X: [f64; 9] = [0.5, -1.0, 2.0, 1.5, -0.25, 3.0, -2.0, 0.75, 1.25];
    const CAUSAL_MASK: [f64; 9] = [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0];

    // The lower-triangular causal gate is part of the ordinary Faber primal.
    // For mean((x ⊙ mask)^2), dL/dx = 2*x*mask^2/9 and
    // dL/dmask = 2*x^2*mask/9. Thus all future (above-diagonal) score slots
    // have exactly zero input gradient, independently of their score values.
    let expected_loss = X
        .iter()
        .zip(CAUSAL_MASK)
        .map(|(x, m)| (x * m).powi(2))
        .sum::<f64>()
        / 9.0;
    let expected_dx: Vec<f64> = X
        .iter()
        .zip(CAUSAL_MASK)
        .map(|(x, m)| 2.0 * x * m * m / 9.0)
        .collect();
    let expected_dmask: Vec<f64> = X
        .iter()
        .zip(CAUSAL_MASK)
        .map(|(x, m)| 2.0 * x * x * m / 9.0)
        .collect();

    let source = r#"
functio unitas() → vacuum { tacet }

@ radix lane "air"
@ radix backward "causal_backward"
functio causal(tf32[3, 3] scores, tf32[3, 3] causal_mask) → fractus {
    sit tf32[3, 3] visible ← scores ⊙ causal_mask
    sit tf32[3, 3] squared ← visible ⊙ visible
    redde squared.media()
}

incipit {
    sit lista<f32> scores_flat ← [0.5, -1.0, 2.0, 1.5, -0.25, 3.0, -2.0, 0.75, 1.25]
    sit lista<f32> mask_flat ← [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
    sit tf32[3, 3] scores ← scores_flat ↦ tf32[3, 3]
    sit tf32[3, 3] causal_mask ← mask_flat ↦ tf32[3, 3]
    nota causal(scores, causal_mask)
    sit iuncta<tf32[3, 3], tf32[3, 3]> gradients ← causal_backward(scores, causal_mask, unitas(), 1.0)
    nota gradients[0] ↦ lista<f32>
    nota gradients[1] ↦ lista<f32>
}
"#;

    let stdout = run_gt19_la("gt19_causal_mask_backward.fab", source);
    assert_eq!(stdout.len(), 3, "loss and both gradient slots should print");
    let loss = stdout[0]
        .parse::<f64>()
        .expect("causal-mask loss should be numeric");
    gt19_check_close("causal-mask loss", &[loss], &[expected_loss]);
    let grad_scores = parse_fractus_list(&stdout[1]);
    let grad_mask = parse_fractus_list(&stdout[2]);
    gt19_check_close("causal-mask grad_scores", &grad_scores, &expected_dx);
    gt19_check_close("causal-mask grad_mask", &grad_mask, &expected_dmask);
    for index in [1, 2, 5] {
        assert_eq!(grad_scores[index], 0.0, "future score slot {index} must be exactly masked");
    }
}

#[test]
fn gt19_rms_norm_backward_runs_on_runner_path() {
    let source = r#"
functio unitas() → vacuum { tacet }

@ radix lane "air"
@ radix backward "norm_backward"
functio norm(tf32[2, 8] x, tf32[8] gamma) → fractus {
    redde x.rms_norm(axis 1, 1e-5, gamma).media()
}

incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    sit lista<f32> gamma_flat ← [2.0, 1.0, 0.5, 1.5, 0.75, 1.25, 1.0, 0.5]
    sit tf32[2, 8] x ← flat ↦ tf32[2, 8]
    sit tf32[8] gamma ← gamma_flat ↦ tf32[8]
    sit iuncta<tf32[2, 8], tf32[8]> gs ← norm_backward(x, gamma, unitas(), 1.0)
    nota gs[0] ↦ lista<f32>
    nota gs[1] ↦ lista<f32>
}
"#;

    let stdout = run_gt19_la("gt19_rms_norm_backward.fab", source);
    assert_eq!(stdout.len(), 2, "both gradients should be printed");
    let grad_x = parse_fractus_list(&stdout[0]);
    let grad_gamma = parse_fractus_list(&stdout[1]);
    let (_, expected_dx, expected_dgamma) = gt19_rms_norm_mean_backward_reference(2, 8);
    gt19_check_close("grad_x", &grad_x, &expected_dx);
    gt19_check_close("grad_gamma", &grad_gamma, &expected_dgamma);
}

#[test]
fn gt19_mul_mean_backward_runs_on_runner_path() {
    let source = r#"
functio unitas() → vacuum { tacet }

@ radix lane "air"
@ radix backward "lin_backward"
functio lin(tf32[2] a, tf32[2] b) → fractus {
    sit tf32[2] p ← a ⊙ b
    redde p.media()
}

incipit {
    sit lista<f32> a_flat ← [2.0, 4.0]
    sit lista<f32> b_flat ← [1.0, 3.0]
    sit tf32[2] a ← a_flat ↦ tf32[2]
    sit tf32[2] b ← b_flat ↦ tf32[2]
    sit fractus loss ← lin(a, b)
    nota loss
    sit iuncta<tf32[2], tf32[2]> gs ← lin_backward(a, b, unitas(), 1.0)
    nota gs[0] ↦ lista<f32>
    nota gs[1] ↦ lista<f32>
}
"#;

    let stdout = run_gt19_la("gt19_mul_mean_backward.fab", source);
    assert_eq!(stdout.len(), 3, "primal and both gradients should be printed");
    let loss = stdout[0]
        .parse::<f64>()
        .expect("loss should render as a number");
    assert!((loss - 7.0).abs() < 1e-6, "mean product should be 7.0, got {loss}");
    let grad_a = parse_fractus_list(&stdout[1]);
    let grad_b = parse_fractus_list(&stdout[2]);
    assert_eq!(grad_a.len(), 2);
    assert_eq!(grad_b.len(), 2);
    for (observed, expected) in grad_a.iter().zip([0.5, 1.5]) {
        assert!((observed - expected).abs() < 1e-6, "grad_a: {grad_a:?}");
    }
    for (observed, expected) in grad_b.iter().zip([1.0, 2.0]) {
        assert!((observed - expected).abs() < 1e-6, "grad_b: {grad_b:?}");
    }
}

// ── Reshape + transpose: the source-runner value receipt ────────────────
//
// Forma changes the view from [6] to [2, 3], transpose changes it to [3, 2],
// and a nonuniform weight tensor makes the backward permutation observable.
// The expected gradient is built by explicitly undoing those two layout maps,
// rather than by evaluating compiler-generated AIR or MIR.
#[test]
fn gt19_reshape_transpose_backward_runs_on_runner_path() {
    const X: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    const WEIGHTS: [f64; 6] = [1.0, -2.0, 0.5, 3.0, -1.0, 2.0];
    const SEED: f64 = 1.5;

    // Row-major reshape [2,3] followed by transpose [3,2] gives this order.
    let transposed = [X[0], X[3], X[1], X[4], X[2], X[5]];
    let expected_loss = transposed
        .iter()
        .zip(WEIGHTS)
        .map(|(x, w)| *x * w)
        .sum::<f64>()
        / 6.0;
    // The VJP first transposes the cotangent back to [2,3], then Forma
    // flattens that row-major cotangent to the original [6] input.
    let expected_dx: Vec<f64> = [WEIGHTS[0], WEIGHTS[2], WEIGHTS[4], WEIGHTS[1], WEIGHTS[3], WEIGHTS[5]]
        .into_iter()
        .map(|weight| SEED * weight / 6.0)
        .collect();
    let expected_dw: Vec<f64> = transposed.iter().map(|value| SEED * value / 6.0).collect();

    let source = r#"
functio unitas() → vacuum { tacet }

@ radix lane "air"
@ radix backward "reshape_transpose_backward"
functio reshape_transpose(tf32[6] x, tf32[3, 2] weights) → fractus {
    sit tf32[2, 3] reshaped ← x.forma([2, 3])
    sit tf32[3, 2] transposed ← reshaped.transpone()
    sit tf32[3, 2] weighted ← transposed ⊙ weights
    redde weighted.media()
}

incipit {
    sit lista<f32> x_flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    sit lista<f32> weights_flat ← [1.0, -2.0, 0.5, 3.0, -1.0, 2.0]
    sit tf32[6] x ← x_flat ↦ tf32[6]
    sit tf32[3, 2] weights ← weights_flat ↦ tf32[3, 2]
    nota reshape_transpose(x, weights)
    sit iuncta<tf32[6], tf32[3, 2]> gradients ← reshape_transpose_backward(x, weights, unitas(), 1.5)
    nota gradients[0] ↦ lista<f32>
    nota gradients[1] ↦ lista<f32>
}
"#;

    let stdout = run_gt19_la("gt19_reshape_transpose_backward.fab", source);
    assert_eq!(stdout.len(), 3, "primal and both gradients should print");
    let loss = stdout[0]
        .parse::<f64>()
        .expect("reshape/transpose loss should be numeric");
    gt19_check_close("reshape/transpose loss", &[loss], &[expected_loss]);
    gt19_check_close("reshape/transpose grad_x", &parse_fractus_list(&stdout[1]), &expected_dx);
    gt19_check_close("reshape/transpose grad_weights", &parse_fractus_list(&stdout[2]), &expected_dw);
}

// ── Batched matmul: the source-runner value receipt ───────────────────────
//
// The bridge tests (`reverse_ad_ops_test.rs`) inspect the generated batched
// attention/matmul companion structurally; here the rank-3 `·` contraction
// runs from Faber source through the installed companion on the public
// source runner, and every gradient slot is matched against an f64 oracle
// computed by plain loops in this file.

/// Batch extents of the pinned fixture: `[H, M, K] · [H, K, N] → [H, M, N]`
/// with all four extents distinct, so a gradient with swapped axes cannot
/// match the oracle's element counts or values.
const GT19_BMM_H: usize = 3;
const GT19_BMM_M: usize = 2;
const GT19_BMM_K: usize = 4;
const GT19_BMM_N: usize = 3;

/// Pinned `[3, 2, 4]` left operand, batch-major and row-major within each
/// batch. The three batches carry distinct data, so a companion that
/// broadcast one batch's contraction cannot match the oracle.
const GT19_BMM_A_ROW_MAJOR: [f32; GT19_BMM_H * GT19_BMM_M * GT19_BMM_K] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, // batch 0
    9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, // batch 1
    0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, // batch 2
];

/// Pinned `[3, 4, 3]` right operand, same layout.
const GT19_BMM_B_ROW_MAJOR: [f32; GT19_BMM_H * GT19_BMM_K * GT19_BMM_N] = [
    1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0, 1.0, // batch 0
    2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 2.0, 0.0, 1.0, 1.0, // batch 1
    1.0, 1.0, 1.0, 0.5, 0.0, 1.5, 2.5, 1.5, 0.5, 0.0, 2.0, 1.0, // batch 2
];

/// Pinned non-uniform `[3, 2, 3]` upstream cotangent. A uniform seed would
/// hide index and axis-order bugs the non-uniform one exposes.
const GT19_BMM_UP_ROW_MAJOR: [f32; GT19_BMM_H * GT19_BMM_M * GT19_BMM_N] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, // batch 0
    0.5, 1.5, 2.5, 3.5, 4.5, 5.5, // batch 1
    2.0, 0.0, 1.0, 0.5, 1.0, 1.5, // batch 2
];

/// Independent f64 oracle for the pinned batched contraction and its VJP:
/// per batch `C[h] = A[h] · B[h]`, and for a cotangent `up` of `C`,
/// `dA[h] = up[h] · B[h]ᵀ` and `dB[h] = A[h]ᵀ · up[h]`. Plain triple loops
/// over the pinned constants — nothing here routes through the compiler
/// under test.
fn gt19_batched_matmul_backward_reference() -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let a = |h: usize, i: usize, k: usize| {
        f64::from(GT19_BMM_A_ROW_MAJOR[h * (GT19_BMM_M * GT19_BMM_K) + i * GT19_BMM_K + k])
    };
    let b = |h: usize, k: usize, j: usize| {
        f64::from(GT19_BMM_B_ROW_MAJOR[h * (GT19_BMM_K * GT19_BMM_N) + k * GT19_BMM_N + j])
    };
    let up = |h: usize, i: usize, j: usize| {
        f64::from(GT19_BMM_UP_ROW_MAJOR[h * (GT19_BMM_M * GT19_BMM_N) + i * GT19_BMM_N + j])
    };
    let mut forward = vec![0.0; GT19_BMM_H * GT19_BMM_M * GT19_BMM_N];
    let mut grad_a = vec![0.0; GT19_BMM_H * GT19_BMM_M * GT19_BMM_K];
    let mut grad_b = vec![0.0; GT19_BMM_H * GT19_BMM_K * GT19_BMM_N];
    for h in 0..GT19_BMM_H {
        for i in 0..GT19_BMM_M {
            for j in 0..GT19_BMM_N {
                let mut cell = 0.0;
                for k in 0..GT19_BMM_K {
                    cell += a(h, i, k) * b(h, k, j);
                }
                forward[h * (GT19_BMM_M * GT19_BMM_N) + i * GT19_BMM_N + j] = cell;
            }
        }
        for i in 0..GT19_BMM_M {
            for k in 0..GT19_BMM_K {
                let mut cell = 0.0;
                for j in 0..GT19_BMM_N {
                    cell += up(h, i, j) * b(h, k, j);
                }
                grad_a[h * (GT19_BMM_M * GT19_BMM_K) + i * GT19_BMM_K + k] = cell;
            }
        }
        for k in 0..GT19_BMM_K {
            for j in 0..GT19_BMM_N {
                let mut cell = 0.0;
                for i in 0..GT19_BMM_M {
                    cell += a(h, i, k) * up(h, i, j);
                }
                grad_b[h * (GT19_BMM_K * GT19_BMM_N) + k * GT19_BMM_N + j] = cell;
            }
        }
    }
    (forward, grad_a, grad_b)
}

/// The batched `·` gradient receipt at the product boundary: the rank-3
/// primal `bmm(a, b) = a · b` runs on the source runner, and its installed
/// companion returns both operand gradients for a pinned non-uniform
/// upstream cotangent. Every slot of the forward and both gradients is
/// matched against the f64 oracle above.
#[test]
fn gt19_batched_matmul_backward_runs_on_runner_path() {
    let source = r#"
functio unitas() → vacuum { tacet }

@ radix lane "air"
@ radix backward "bmm_backward"
functio bmm(tf32[3, 2, 4] a, tf32[3, 4, 3] b) → tf32[3, 2, 3] {
    redde a · b
}

incipit {
    sit lista<f32> a_flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    sit lista<f32> b_flat ← [1.0, 0.0, 2.0, 0.0, 1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 1.0, 0.0, 2.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.5, 0.0, 1.5, 2.5, 1.5, 0.5, 0.0, 2.0, 1.0]
    sit lista<f32> up_flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 2.0, 0.0, 1.0, 0.5, 1.0, 1.5]
    sit tf32[3, 2, 4] a ← a_flat ↦ tf32[3, 2, 4]
    sit tf32[3, 4, 3] b ← b_flat ↦ tf32[3, 4, 3]
    sit tf32[3, 2, 3] up ← up_flat ↦ tf32[3, 2, 3]
    sit tf32[3, 2, 3] c ← bmm(a, b)
    nota c ↦ lista<f32>
    sit iuncta<tf32[3, 2, 4], tf32[3, 4, 3]> gs ← bmm_backward(a, b, unitas(), up)
    nota gs[0] ↦ lista<f32>
    nota gs[1] ↦ lista<f32>
}
"#;

    let stdout = run_gt19_la("gt19_batched_matmul_backward.fab", source);
    assert_eq!(stdout.len(), 3, "forward and both operand gradients should print");
    let forward = parse_fractus_list(&stdout[0]);
    let grad_a = parse_fractus_list(&stdout[1]);
    let grad_b = parse_fractus_list(&stdout[2]);
    let (expected_forward, expected_grad_a, expected_grad_b) = gt19_batched_matmul_backward_reference();
    gt19_check_close("batched matmul forward", &forward, &expected_forward);
    gt19_check_close("batched matmul grad_a", &grad_a, &expected_grad_a);
    gt19_check_close("batched matmul grad_b", &grad_b, &expected_grad_b);
}

#[test]
fn gt19_tied_use_sums_contributions_and_disconnected_slot_is_zero_on_runner_path() {
    let source = r#"
functio unitas() → vacuum { tacet }

@ radix lane "air"
@ radix backward "tied_backward"
functio tied(tf32[2] x, tf32[2] disconnected) → fractus {
    sit tf32[2] square ← x ⊙ x
    redde square.media()
}

incipit {
    sit lista<f32> x_flat ← [2.0, 4.0]
    sit lista<f32> disconnected_flat ← [-3.0, 7.0]
    sit tf32[2] x ← x_flat ↦ tf32[2]
    sit tf32[2] disconnected ← disconnected_flat ↦ tf32[2]
    sit iuncta<tf32[2], tf32[2]> gradients ← tied_backward(x, disconnected, unitas(), 1.0)
    nota gradients[0] ↦ lista<f32>
    nota gradients[1] ↦ lista<f32>
}
"#;

    let stdout = run_gt19_la("gt19_tied_use_backward.fab", source);
    assert_eq!(stdout.len(), 2, "both the connected and disconnected slots should be printed");
    let grad_x = parse_fractus_list(&stdout[0]);
    let grad_disconnected = parse_fractus_list(&stdout[1]);
    // For mean(x * x), each of the two use-sites contributes x / 2. Their
    // sum is x; the unused second input remains an explicit zero slot.
    gt19_check_close("tied grad_x", &grad_x, &[2.0, 4.0]);
    gt19_check_close("disconnected grad", &grad_disconnected, &[0.0, 0.0]);
}

// ── Gather VJP → ScatterAdd: the GT19 planner receipt ────────────────────
//
// The AIR `Gather` VJP at the product boundary: the primal gathers rows of a
// `[V, D]` table with literal ids and the companion turns the upstream
// gradient into a zero-initialized `ScatterAdd` whose destination is implicit
// in its `[V, D]` result type. This test proves the whole hand-off — AIR
// companion → MIR `TensorScatterAdd` runtime call → pinned ids materialization
// → `[V, D]` result type — and fails if any of the three regresses.
//
// The runner-side execution of the identical intrinsic is pinned by
// `tensor_scatter_add_accumulates_repeated_ids_and_fails_closed_on_bad_id`
// (`crates/radix-mir-runner/src/lib_test.rs:4464`), which runs the same
// two-operand call on the interpreter: repeated ids sum in source order into
// their destination rows, untouched slots stay zero, and an out-of-range id
// fails closed. That interpreter (`Runner`) is `pub(crate)` to
// `radix-mir-runner` (`src/lib.rs:613`), so the runner itself is not reachable
// from this crate; the chain is asserted structurally here and the runner case
// cited for the semantics.

/// The gather ids from `reverse_ad_ops_test.rs` (`[2, 0, 2, 1, 2]`), narrowed
/// to `[2, 0, 2]` and paired with a `[4, 2]` table so destination row 3 is
/// disconnected: rows 1 and 3 are never touched and must stay zero.
const GT19_GATHER_IDS: [i64; 3] = [2, 0, 2];
/// Table rows of the pinned `[4, 2]` fixture (the scatter-add destination).
const GT19_TABLE_ROWS: u64 = 4;
/// Row width of the pinned fixture (gather rows and table rows share it).
const GT19_ROW_COLS: u64 = 2;

/// Shape extents are `u64` index literals; gradient shapes compare as `i64`.
fn gt19_extent(value: u64) -> i64 {
    i64::try_from(value).expect("a pinned extent fits in i64")
}

/// The gather primal `loss = sum(gathered rows)` as the AIR lane sees it:
/// `Gather(table<f32, [4, 2]>, ids<lista<numerus>>) -> f32[3, 2]`. Mirrors
/// `gather_fixture` in `crates/radix-air-bridge/src/reverse_ad_ops_test.rs`
/// with the narrower id vector.
fn gt19_gather_primal() -> (TypeTable, AirFunction, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let value_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let id_ty = types.primitive(Primitive::Numerus);
    let ids_ty = types.array(id_ty);
    let gathered_rows = u64::try_from(GT19_GATHER_IDS.len()).expect("the pinned id vector is three ids");
    let dim_table = types.intern_index(IndexExpr::Literal(GT19_TABLE_ROWS));
    let dim_rows = types.intern_index(IndexExpr::Literal(gathered_rows));
    let dim_cols = types.intern_index(IndexExpr::Literal(GT19_ROW_COLS));
    let table_shape = types.intern_index(IndexExpr::Tuple(vec![dim_table, dim_cols]));
    let gather_shape = types.intern_index(IndexExpr::Tuple(vec![dim_rows, dim_cols]));
    let table_ty = types.tensor_with_shape(value_ty, table_shape);
    let gather_ty = types.tensor_with_shape(value_ty, gather_shape);
    types.unit();
    types.tuple(vec![table_ty]);

    let span = Span::new(0, 0);
    let mut bindings = Vec::with_capacity(GT19_GATHER_IDS.len() + 2);
    let mut id_values = Vec::with_capacity(GT19_GATHER_IDS.len());
    for (index, &id) in GT19_GATHER_IDS.iter().enumerate() {
        let value = AirValueId(10 + u32::try_from(index).expect("three pinned ids"));
        id_values.push(value);
        bindings.push(AirBinding { value, expr: AirExpr::Literal(AirLiteral::Int(id)), ty: id_ty, span });
    }
    let ids_value = AirValueId(100);
    bindings.push(AirBinding { value: ids_value, expr: AirExpr::Array(id_values), ty: ids_ty, span });
    let result_value = AirValueId(101);
    bindings.push(AirBinding {
        value: result_value,
        expr: AirExpr::TensorOp { op: AirTensorOp::Gather, args: vec![AirValueId(0), ids_value] },
        ty: gather_ty,
        span,
    });
    let primal = AirFunction {
        id: AirFunctionId(0),
        source: DefId(42),
        name: Symbol(0),
        params: vec![AirParam {
            value: AirValueId(0),
            source: DefId(42),
            name: Some(Symbol(0)),
            ty: table_ty,
            mode: crate::hir::HirParamMode::Owned,
            span,
        }],
        body: AirBlock::new(bindings, Some(result_value), span),
        return_ty: gather_ty,
        span,
    };
    (types, primal, table_ty, value_ty)
}

/// Intern the `lista<u32>` and `tensor<u32, [n]>` id carriers the MIR bridge
/// requires before it can materialize literal AIR ids (K7c).
fn gt19_intern_u32_id_carriers(types: &mut TypeTable) {
    let u32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U32);
    let gathered_rows = u64::try_from(GT19_GATHER_IDS.len()).expect("the pinned id vector is three ids");
    let dim_count = types.intern_index(IndexExpr::Literal(gathered_rows));
    let ids_shape = types.intern_index(IndexExpr::Tuple(vec![dim_count]));
    types.array(u32_ty);
    types.tensor_with_shape(u32_ty, ids_shape);
}

fn gt19_runtime_calls(function: &MirFunction) -> Vec<&MirRuntimeCall> {
    function.blocks[0]
        .statements
        .iter()
        .filter_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { call, .. } => Some(call),
            _ => None,
        })
        .collect()
}

fn gt19_local_of(operand: &MirOperand) -> crate::mir::MirLocalId {
    let MirOperand::Place(place) = operand else {
        panic!("a collection intrinsic operand must be a local place, got {operand:?}");
    };
    assert!(
        place.projections.is_empty(),
        "a collection intrinsic operand must be a plain local"
    );
    match &place.base {
        MirPlaceBase::Local(local) => *local,
        other => panic!("expected a local place base, got {other:?}"),
    }
}

fn gt19_local_type(function: &MirFunction, local: crate::mir::MirLocalId) -> TypeId {
    function
        .locals
        .iter()
        .find(|declaration| declaration.id == local)
        .expect("the operand local is declared")
        .ty
        .semantic_id()
}

#[test]
fn gt19_gather_scatter_backward_chain() {
    let (mut types, primal, table_ty, value_ty) = gt19_gather_primal();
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
    assert!(
        companion
            .body
            .bindings
            .iter()
            .any(|binding| matches!(&binding.expr, AirExpr::TensorOp { op: AirTensorOp::ScatterAdd, .. })),
        "the Gather VJP is a ScatterAdd node"
    );
    gt19_intern_u32_id_carriers(&mut types);

    let program = AirProgram { functions: vec![companion] };
    let context = AirToMirContext { interner: None, types: Some(&types), fusion_table: None };
    let mir = to_mir_program(&program, &context).expect("the ScatterAdd companion lowers to MIR");
    validate_mir_program(&mir, &MirValidationContext::new(&types)).expect("the lowered ScatterAdd companion validates");

    let function = &mir.functions[0];
    let calls = gt19_runtime_calls(function);
    let scatter_calls: Vec<&MirRuntimeCall> = calls
        .iter()
        .copied()
        .filter(|call| call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd))
        .collect();
    assert_eq!(scatter_calls.len(), 1, "exactly one ScatterAdd VJP call");
    let scatter = scatter_calls[0];
    // Runner-case operand shape (lib_test:4464): ids then updates, in that
    // order, with the destination implicit in the declared result type.
    assert_eq!(
        scatter.args.len(),
        2,
        "ScatterAdd takes [ids, updates]; the destination is implicit"
    );

    // The `[V, D]` result-type hand-off: the declared return type is the
    // table type, so the runner allocates a zeroed `[4, 2]` destination.
    assert_eq!(scatter.return_ty, MirType::semantic(table_ty));
    let Type::Tensor(result_element_ty, result_shape) = types.get(scatter.return_ty.semantic_id()) else {
        panic!("the ScatterAdd result type must be the table tensor type");
    };
    assert_eq!(*result_element_ty, value_ty);
    assert_eq!(
        i64s_from_literal_index(*result_shape, &types),
        Some(vec![gt19_extent(GT19_TABLE_ROWS), gt19_extent(GT19_ROW_COLS)])
    );

    // ids operand: a rank-1 `tensor<u32, [3]>` local, exactly the runner's
    // rank-1 id-tensor precondition.
    let ids_local = gt19_local_of(&scatter.args[0]);
    let u32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U32);
    let Type::Tensor(ids_element_ty, ids_shape) = types.get(gt19_local_type(function, ids_local)) else {
        panic!("the ScatterAdd ids operand must be a tensor local");
    };
    assert_eq!(*ids_element_ty, u32_ty);
    assert_eq!(
        i64s_from_literal_index(*ids_shape, &types),
        Some(vec![gt19_extent(
            u64::try_from(GT19_GATHER_IDS.len()).expect("three pinned ids")
        )])
    );

    // updates operand: the `[3, 2]` upstream gradient of the gather result.
    let updates_local = gt19_local_of(&scatter.args[1]);
    let Type::Tensor(updates_element_ty, updates_shape) = types.get(gt19_local_type(function, updates_local)) else {
        panic!("the ScatterAdd updates operand must be a tensor local");
    };
    assert_eq!(*updates_element_ty, value_ty);
    assert_eq!(
        i64s_from_literal_index(*updates_shape, &types),
        Some(vec![
            gt19_extent(u64::try_from(GT19_GATHER_IDS.len()).expect("three pinned ids")),
            gt19_extent(GT19_ROW_COLS)
        ])
    );

    // The ids materialization: the ids local is produced by a
    // `TensorFromFlat(seed, lista<u32>, lista<numerus> shape)` call.
    let materialize = function.blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::RuntimeCall { destination: Some(destination), call }
                if call.intrinsic == MirIntrinsic::Collection(MirCollectionOp::TensorFromFlat)
                    && destination.base == MirPlaceBase::Local(ids_local) =>
            {
                Some(call)
            }
            _ => None,
        })
        .expect("the ScatterAdd ids operand must be materialized by TensorFromFlat");
    assert_eq!(
        materialize.args.len(),
        3,
        "TensorFromFlat takes [seed, flat lista<u32>, shape lista<numerus>]"
    );
    let flat_local = gt19_local_of(&materialize.args[1]);
    let expected_list_ty = types
        .find_array(u32_ty)
        .expect("the lista<u32> id carrier is interned");
    assert_eq!(gt19_local_type(function, flat_local), expected_list_ty);

    // ...and that flat list carries the literal ids [2, 0, 2], in source order
    // with the repeat preserved: the runner sums repeated ids in source order
    // and leaves untouched destination rows zero.
    let fields = function.blocks[0]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Construct { destination, aggregate }
                if destination.base == MirPlaceBase::Local(flat_local) =>
            {
                match &aggregate.fields {
                    MirAggregateFields::Ordered(fields) => Some(fields.clone()),
                    _ => None,
                }
            }
            _ => None,
        })
        .expect("the ids lista<u32> must be constructed in the block");
    let ids: Vec<u64> = fields
        .iter()
        .map(|field| match field {
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::UInt(id))) => *id,
            other => panic!("a materialized id must be a u32 constant, got {other:?}"),
        })
        .collect();
    assert_eq!(ids, vec![2, 0, 2], "the ids materialization carries the literal ids");
    // Destination row 3 is disconnected: ids stay inside the [4, 2] table and
    // never name row 3, so rows 1 and 3 are untouched and stay zero.
    assert!(
        ids.iter().all(|id| *id < GT19_TABLE_ROWS),
        "every id lies inside the destination table: {ids:?}"
    );
    assert!(!ids.contains(&3), "row 3 of the [4, 2] destination is disconnected: {ids:?}");
}
