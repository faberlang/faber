//! A size-and-scalar scaled masked dense cross-entropy under reverse AD.
//!
//! The admitting case of the scalar `Binary` VJP arm: a loss reduced to a
//! scalar by `cross_entropy` (the `CruxEntropia` tensor op) and then scaled
//! by float arithmetic built from a size parameter and a scalar argument —
//! `loss * ((N ↦ f32) / valid_count)`. Instance specialization turns the
//! size read into a literal (`4 ↦ f32`), the const-numeric-conversion fold
//! keeps it on the AIR lane, and the reverse walk differentiates the scalar
//! `Mul`/`Div` chain into the `CruxEntropia` cotangent.
//!
//! The receipts run the primal and its generated companion from source on
//! the MIR runner and check the logits gradient against a central
//! finite-difference oracle over an independent f64 reimplementation of the
//! same objective. The `CruxEntropia` VJP rule differentiates the forward
//! epsilon-free log-softmax form; the fixtures use dense non-one-hot
//! targets whose rows sum to one, so the check measures the scalar-scaling
//! chain rather than the rule itself.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticArg;
use crate::driver::{Config, Session};
#[cfg(feature = "interpreter")]
use crate::mir::{BufferHost, RunSourceError, run_source};

/// Rows and classes of the pinned `[4, 3]` fixture.
#[cfg(feature = "interpreter")]
const ROWS: usize = 4;
#[cfg(feature = "interpreter")]
const COLS: usize = 3;

/// Distinct, signed logits of the pinned fixture.
#[cfg(feature = "interpreter")]
const LOGITS: [f64; ROWS * COLS] = [
    0.5, -1.2, 2.0, // row 0
    1.5, 0.2, -0.7, // row 1
    -2.0, 1.1, 0.3, // row 2
    0.9, -0.4, 1.8, // row 3
];

/// Dense (non-one-hot) targets; every row sums to one.
#[cfg(feature = "interpreter")]
const TARGETS: [f64; ROWS * COLS] = [
    0.5, 0.3, 0.2, // row 0
    0.2, 0.5, 0.3, // row 1
    0.9, 0.05, 0.05, // row 2
    0.1, 0.8, 0.1, // row 3
];

/// The objective of the need, verbatim: a cross-entropy scaled by a value
/// computed from the row-count size parameter and a scalar argument.
#[cfg(feature = "interpreter")]
const SCALED_OBJECTIVE_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "cross_entropy_masked_dense_backward"
fn cross_entropy_masked_dense_objective<size N, size C>(
    tensor<f32, [N, C]> logits,
    tensor<f32, [N, C]> dense_masked_targets,
    f32 valid_count
) → f32 {
    return logits.cross_entropy(dense_masked_targets) * ((N ↦ f32) / valid_count)
}

fn nil() → void {
    pass
}

main {
    let list<f32> lf ← [0.5, -1.2, 2.0, 1.5, 0.2, -0.7, -2.0, 1.1, 0.3, 0.9, -0.4, 1.8]
    let list<f32> tf ← [0.5, 0.3, 0.2, 0.2, 0.5, 0.3, 0.9, 0.05, 0.05, 0.1, 0.8, 0.1]
    let tensor<f32, [4, 3]> lg ← lf ↦ tensor<f32, [4, 3]>
    let tensor<f32, [4, 3]> tg ← tf ↦ tensor<f32, [4, 3]>
    let f32 loss ← cross_entropy_masked_dense_objective(lg, tg, 3.0)
    print "§"(loss)
    let [g, ?] ← cross_entropy_masked_dense_backward(lg, tg, 3.0, nil(), 1.0)
    for range 0 ‥ 4 let r {
        for range 0 ‥ 3 let c {
            print "§"(g[[r, c]])
        }
    }
}
"#;

/// The scalar-argument-only neighbour: the same loss divided by the scalar
/// argument alone, so the result binding is the `Div` itself with no size
/// read at all.
#[cfg(feature = "interpreter")]
const PARAM_SCALED_OBJECTIVE_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "cross_entropy_masked_dense_backward"
fn cross_entropy_masked_dense_objective(
    tensor<f32, [4, 3]> logits,
    tensor<f32, [4, 3]> dense_masked_targets,
    f32 valid_count
) → f32 {
    return logits.cross_entropy(dense_masked_targets) / valid_count
}

fn nil() → void {
    pass
}

main {
    let list<f32> lf ← [0.5, -1.2, 2.0, 1.5, 0.2, -0.7, -2.0, 1.1, 0.3, 0.9, -0.4, 1.8]
    let list<f32> tf ← [0.5, 0.3, 0.2, 0.2, 0.5, 0.3, 0.9, 0.05, 0.05, 0.1, 0.8, 0.1]
    let tensor<f32, [4, 3]> lg ← lf ↦ tensor<f32, [4, 3]>
    let tensor<f32, [4, 3]> tg ← tf ↦ tensor<f32, [4, 3]>
    let f32 loss ← cross_entropy_masked_dense_objective(lg, tg, 3.0)
    print "§"(loss)
    let [g, ?] ← cross_entropy_masked_dense_backward(lg, tg, 3.0, nil(), 1.0)
    for range 0 ‥ 4 let r {
        for range 0 ‥ 3 let c {
            print "§"(g[[r, c]])
        }
    }
}
"#;

/// A comparison result is not differentiable scalar arithmetic: the bool
/// `Binary` result must still fail companion generation fail-closed.
const BOOL_RESULT_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "cross_entropy_masked_dense_backward"
fn cross_entropy_masked_dense_objective(
    tensor<f32, [4, 3]> logits,
    tensor<f32, [4, 3]> dense_masked_targets,
    f32 valid_count
) → bool {
    return logits.cross_entropy(dense_masked_targets) ≺ valid_count
}

fn nil() → void {
    pass
}

main {
    pass
}
"#;

/// The objective forward as the runner computes it: the mean over rows of
/// `-Σ t·log_softmax(logits)`, scaled by
/// `rows / valid_count`. f64 throughout, independent of the compiler.
#[cfg(feature = "interpreter")]
fn oracle_loss(logits: &[f64], targets: &[f64], valid_count: f64) -> f64 {
    let mut total = 0.0_f64;
    for row in 0..ROWS {
        let base = row * COLS;
        let max = logits[base..base + COLS]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = logits[base..base + COLS]
            .iter()
            .map(|z| (z - max).exp())
            .sum();
        for col in 0..COLS {
            total -= targets[base + col] * ((logits[base + col] - max) - sum.ln());
        }
    }
    (total / ROWS as f64) * (ROWS as f64 / valid_count)
}

/// Central finite differences of [`oracle_loss`] over every logit.
#[cfg(feature = "interpreter")]
fn oracle_gradient(valid_count: f64) -> Vec<f64> {
    let h = 1e-3_f64;
    let mut gradient = Vec::with_capacity(LOGITS.len());
    for index in 0..LOGITS.len() {
        let mut plus = LOGITS;
        plus[index] += h;
        let mut minus = LOGITS;
        minus[index] -= h;
        gradient
            .push((oracle_loss(&plus, &TARGETS, valid_count) - oracle_loss(&minus, &TARGETS, valid_count)) / (2.0 * h));
    }
    gradient
}

/// Run one source through the full frontend, backward-bundle application and
/// MIR runner, returning every printed line parsed as f64.
#[cfg(feature = "interpreter")]
fn run_and_parse(name: &str, source: &str) -> Vec<f64> {
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let mut host = BufferHost::default();
    match run_source(&session, name, source, &mut host) {
        Ok(()) => {}
        Err(RunSourceError::Frontend(diagnostics)) => {
            panic!("{name} should analyze cleanly: {diagnostics:?}")
        }
        Err(RunSourceError::Mir(errors)) => panic!("{name} should lower cleanly: {errors:?}"),
        Err(RunSourceError::Stepper(errors)) => panic!("{name} should run: {errors:?}"),
    }
    host.stdout_lines
        .iter()
        .map(|line| {
            line.trim()
                .parse::<f64>()
                .unwrap_or_else(|error| panic!("{name} printed a non-numeric line {line:?}: {error}"))
        })
        .collect()
}

/// Per-element close check (atol 1e-4, rtol 1e-4, the numeric-policy v1.0.0
/// gradient-row form). The runner computes in f64 and rounds once at the
/// f32 store; the oracle's finite-difference truncation at h = 1e-3 is
/// below 1e-6 for these O(1) values.
#[cfg(feature = "interpreter")]
fn check_close(name: &str, observed: &[f64], expected: &[f64]) {
    const ATOL: f64 = 1e-4;
    const RTOL: f64 = 1e-4;
    assert_eq!(observed.len(), expected.len(), "{name}: length mismatch");
    for (i, (&obs, &want)) in observed.iter().zip(expected).enumerate() {
        let bound = ATOL + RTOL * want.abs();
        let delta = (obs - want).abs();
        assert!(
            delta <= bound,
            "{name}[{i}]: runner={obs}, oracle={want}, delta={delta:.3e} over bound {bound:.3e}"
        );
    }
}

/// The objective of the need compiles under `@ radix backward` and its
/// companion's logits gradient matches a finite-difference oracle: the loss
/// line first (the scale `N / valid_count` is part of the checked value), then
/// the twelve gradient entries in row-major print order.
#[cfg(feature = "interpreter")]
#[test]
fn scaled_dense_cross_entropy_backward_matches_finite_difference_oracle() {
    let lines = run_and_parse("scaled_objective.fab", SCALED_OBJECTIVE_SOURCE);
    assert_eq!(lines.len(), 1 + ROWS * COLS, "one loss line then one line per gradient element");
    let loss = lines[0];
    let want_loss = oracle_loss(&LOGITS, &TARGETS, 3.0);
    assert!(
        (loss - want_loss).abs() <= 1e-4 + 1e-4 * want_loss.abs(),
        "scaled loss: runner={loss}, oracle={want_loss}"
    );
    check_close("scaled logits gradient", &lines[1..], &oracle_gradient(3.0));
}

/// The scalar-argument-only neighbour (no size read at all): the same
/// oracle machinery with the `1 / valid_count` scale.
#[cfg(feature = "interpreter")]
#[test]
fn param_scaled_dense_cross_entropy_backward_matches_finite_difference_oracle() {
    let lines = run_and_parse("param_scaled_objective.fab", PARAM_SCALED_OBJECTIVE_SOURCE);
    assert_eq!(lines.len(), 1 + ROWS * COLS, "one loss line then one line per gradient element");
    // The neighbour's scale is 1 / valid_count; `oracle_loss` scales by
    // rows / valid_count, so passing rows · valid_count as its argument
    // yields exactly the neighbour's objective.
    let oracle_valid_count = (ROWS as f64) * 3.0;
    let want_loss = oracle_loss(&LOGITS, &TARGETS, oracle_valid_count);
    assert!(
        (lines[0] - want_loss).abs() <= 1e-4 + 1e-4 * want_loss.abs(),
        "param-scaled loss: runner={}, oracle={want_loss}",
        lines[0]
    );
    check_close(
        "param-scaled logits gradient",
        &lines[1..],
        &oracle_gradient(oracle_valid_count),
    );
}

/// Extreme-logit, masked, multi-row parity on the production route: the
/// forward loss and the companion gradient must match the epsilon-free
/// log-softmax reference and its exact `(softmax - targets) / batch`
/// counterpart, where naive `ln(softmax)` would underflow to `-inf`/`NaN`.
/// The `divisor` argument is `1.0`, so the checked values are the ruled
/// forms unscaled.
#[cfg(feature = "interpreter")]
const EXTREME_OBJECTIVE_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "extreme_cross_entropy_backward"
fn extreme_cross_entropy_objective(
    tensor<f32, [3, 2]> logits,
    tensor<f32, [3, 2]> masked_targets,
    f32 divisor
) → f32 {
    return logits.cross_entropy(masked_targets) / divisor
}

fn nil() → void {
    pass
}

main {
    let list<f32> lf ← [1000.0, -1000.0, -1000.0, 1000.0, 0.0, 0.0]
    let list<f32> tf ← [0.0, 1.0, 0.5, 0.5, 1.0, 0.0]
    let tensor<f32, [3, 2]> lg ← lf ↦ tensor<f32, [3, 2]>
    let tensor<f32, [3, 2]> tg ← tf ↦ tensor<f32, [3, 2]>
    let f32 loss ← extreme_cross_entropy_objective(lg, tg, 1.0)
    print "§"(loss)
    let [g, ?] ← extreme_cross_entropy_backward(lg, tg, 1.0, nil(), 1.0)
    for range 0 ‥ 3 let r {
        for range 0 ‥ 2 let c {
            print "§"(g[[r, c]])
        }
    }
}
"#;

/// The masked extreme fixture: three rows, one all-zero-max row, one
/// fractional row, one O(1) row; every row has a masked (zero-target) class.
#[cfg(feature = "interpreter")]
const EXTREME_ROWS: usize = 3;
#[cfg(feature = "interpreter")]
const EXTREME_COLS: usize = 2;
#[cfg(feature = "interpreter")]
const EXTREME_LOGITS: [f64; EXTREME_ROWS * EXTREME_COLS] = [
    1000.0, -1000.0, // row 0
    -1000.0, 1000.0, // row 1
    0.0, 0.0, // row 2
];
#[cfg(feature = "interpreter")]
const EXTREME_TARGETS: [f64; EXTREME_ROWS * EXTREME_COLS] = [
    0.0, 1.0, // row 0
    0.5, 0.5, // row 1
    1.0, 0.0, // row 2
];

/// The epsilon-free reference mean loss over the extreme fixture, f64
/// throughout: `-Σ t·log_softmax(logits)` per row, then the row mean.
#[cfg(feature = "interpreter")]
fn extreme_oracle_loss() -> f64 {
    let mut total = 0.0_f64;
    for row in 0..EXTREME_ROWS {
        let base = row * EXTREME_COLS;
        let max = EXTREME_LOGITS[base..base + EXTREME_COLS]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = EXTREME_LOGITS[base..base + EXTREME_COLS]
            .iter()
            .map(|z| (z - max).exp())
            .sum();
        for col in 0..EXTREME_COLS {
            total -= EXTREME_TARGETS[base + col] * ((EXTREME_LOGITS[base + col] - max) - sum.ln());
        }
    }
    total / EXTREME_ROWS as f64
}

/// The exact counterpart gradient of the reference loss:
/// `(softmax - targets) / rows`, computed independently in f64.
#[cfg(feature = "interpreter")]
fn extreme_oracle_gradient() -> Vec<f64> {
    let mut gradient = Vec::with_capacity(EXTREME_LOGITS.len());
    for row in 0..EXTREME_ROWS {
        let base = row * EXTREME_COLS;
        let max = EXTREME_LOGITS[base..base + EXTREME_COLS]
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = EXTREME_LOGITS[base..base + EXTREME_COLS]
            .iter()
            .map(|z| (z - max).exp())
            .sum();
        for col in 0..EXTREME_COLS {
            let softmax = (EXTREME_LOGITS[base + col] - max).exp() / sum;
            gradient.push((softmax - EXTREME_TARGETS[base + col]) / EXTREME_ROWS as f64);
        }
    }
    gradient
}

/// The production route (frontend, backward-bundle application, MIR runner)
/// keeps the epsilon-free forward and its exact gradient on extreme logits:
/// the loss line first, then the six gradient entries in row-major print
/// order, every element inside the numeric-policy bound.
#[cfg(feature = "interpreter")]
#[test]
fn extreme_masked_cross_entropy_forward_and_backward_match_epsilon_free_oracle() {
    let lines = run_and_parse("extreme_objective.fab", EXTREME_OBJECTIVE_SOURCE);
    assert_eq!(
        lines.len(),
        1 + EXTREME_ROWS * EXTREME_COLS,
        "one loss line then one line per gradient element"
    );
    let want_loss = extreme_oracle_loss();
    assert!(
        (lines[0] - want_loss).abs() <= 1e-4 + 1e-4 * want_loss.abs(),
        "extreme loss: runner={}, oracle={want_loss}",
        lines[0]
    );
    check_close("extreme logits gradient", &lines[1..], &extreme_oracle_gradient());
}

/// A comparison `Binary` result (bool, `≺`) is not differentiable scalar
/// arithmetic: companion generation fails closed at the module boundary with
/// the `air_companion_generation_failed` identity (the inner
/// `reverse_ad_non_tensorop_result` refusal is asserted by the air-bridge
/// tests), not a silently wrong or missing gradient.
#[test]
fn bool_result_objective_fails_closed() {
    let session = Session::new(Config::default().with_target(Target::MirStepper));
    let mut analysis = crate::driver::analyze_source(
        &session,
        "bool_objective.fab",
        BOOL_RESULT_SOURCE,
        crate::driver::AnalyzeRequest::default(),
    )
    .expect("the bool-result objective should analyze");
    let error =
        crate::driver::lower_mir_with_context_for_target(&mut analysis, false, crate::driver::DeviceMode::Explicit)
            .expect_err("a bool-result objective must not generate a companion");
    assert!(
        error
            .args
            .contains(&DiagnosticArg::new("issue", "air_companion_generation_failed")),
        "expected the companion-generation refusal identity, got args {:?}",
        error.args
    );
}

#[test]
fn cross_entropy_backward_corpus_compiles() {
    let source = include_str!("../../../../corpus/behavior/ad-activation/cross-entropy-backward-gradients/main.fab");
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English locale");
    let session = Session::new(
        Config::default()
            .with_target(Target::MirClif)
            .with_latin_locale()
            .with_locale_pack(pack),
    );
    let result = super::compile(&session, "main.fab", source, super::ModuleCompileRequest::default());
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.severity == crate::diagnostics::Severity::Error),
        "{:?}",
        result.diagnostics
    );
}

#[cfg(feature = "interpreter")]
#[test]
fn cross_entropy_subnormal_batch_mean_production_route() {
    let source = r#"
main {
    let list<f64> lf ← [0.0, -745.0, 0.0, -745.0]
    let list<f64> tf ← [1.0, 0.0, 1.0, 0.0]
    let tensor<f64, [2, 2]> lg ← lf ↦ tensor<f64, [2, 2]>
    let tensor<f64, [2, 2]> tg ← tf ↦ tensor<f64, [2, 2]>
    let f64 loss ← lg.cross_entropy(tg)
    print "§"(loss)
}
"#;
    let lines = run_and_parse("subnormal_cross_entropy.fab", source);
    assert_eq!(lines, vec![f64::from_bits(1)]);
}
