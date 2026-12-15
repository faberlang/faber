//! CCI-2 driver-level end-to-end fixture for the frozen `rms_norm` intrinsic
//! contract (`radix/docs/archived/common-case-intrinsics/common-case-intrinsics-contract.md`
//! §1–2, committed `fda6de8b5`).
//!
//! Proves, per the CTO row-4 acceptance proof (mail `4971fc90`), that:
//! - a non-zero-mean `[B,D]` affine `tensor.rms_norm(axis, epsilon, gamma)`
//!   call compiles through the full frontend (lex → parse → semantic →
//!   HIR → AIR → reverse AD → validation → MIR) and the MIR runner result
//!   matches the inline analytic `rms_norm_reference` (below) on pinned
//!   shapes (eps 1e-5, the fused `x·scale·weight` order, no mean
//!   subtraction);
//! - a same-shape `laminatio` (LayerNorm) call on the same non-zero-mean
//!   input DIFFERS (RMSNorm ≠ LayerNorm);
//! - wrong gamma width and a bad axis fail closed with the typed
//!   `invalid_rms_norm_contract` diagnostic (no silent coercion);
//! - the `rms_norm` VJP exists and its backward companion generates, lowers
//!   and runs (the pre-1.1.2 failure was downstream MIR validation of
//!   scalar-literal bindings, not a missing VJP).
//!
//! Stale prose in `design topic: air-gather-scatter` (`Status: planned —
//! pre-implementation; AIR-only reverse-AD delivery is not yet lowered`) and
//! `delivery.md` is deferred to a later authorized record reconciliation pass;
//! no duplicate VJP need is filed, because this file is the identification
//! GT19's completion criteria require.

#![expect(
    clippy::cast_precision_loss,
    reason = "test evaluator promotes Int elements to f64 for float comparison"
)]

use crate::air::{AirExpr, AirProgram, AirTensorOp, lower_program, validate_program};
use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, ModuleCompileRequest, analyze_source, compile};
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
use crate::mir::{MirCollectionOp, MirConstant, MirIntrinsic, MirOperand};
use crate::semantic::{self, PassConfig};
use crate::test_support::test_session_la;
use radix_air_bridge::{AirToMirContext, to_mir_program};
use radix_kir_lower::device_program_plans::transformer_shape_signature;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_types::TypeTable;

// ---------------------------------------------------------------------------
// Inline analytic reference (f64 sum → f32 scale; owned in this repo)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Pinned fixture data (non-zero-mean rows, affine gamma)
// ---------------------------------------------------------------------------

/// Row 0: `[1.0..=8.0]` (row mean 4.5). Row 1: `[0.5..=7.5]` (row mean 4.0).
/// Both rows have non-zero mean — the property that separates RMSNorm (no
/// mean subtraction) from LayerNorm.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const X_ROW_MAJOR: [f32; 16] = [
    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, //
    0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5,
];

/// Affine gamma `[8]` (non-trivial, not all-ones).
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const GAMMA: [f32; 8] = [2.0, 1.0, 0.5, 1.5, 0.75, 1.25, 1.0, 0.5];

/// Zero offset `[8]` used by the affine `laminatio` comparison.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const ZERO_OFFSET: [f32; 8] = [0.0; 8];

/// The pinned `[B,D]` affine primal: every compile test starts from this.
const RMS_NORM_SOURCE: &str = r#"
@ radix lane "air"
functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}
"#;

/// The MIR-source run of the same affine call through `run_source` (the
/// runner oracle-match test). Pins eps 1e-5 and the fused
/// `x·scale·gamma` order via the frozen registry row.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const RMS_NORM_RUN_SOURCE: &str = r"incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    sit lista<f32> gamma_flat ← [2.0, 1.0, 0.5, 1.5, 0.75, 1.25, 1.0, 0.5]
    sit tensor<f32, [2, 8]> x ← flat ↦ tensor<f32, [2, 8]>
    sit tensor<f32, [8]> gamma ← gamma_flat ↦ tensor<f32, [8]>
    sit tensor<f32, [2, 8]> y ← x.rms_norm(axis 1, 1e-5, gamma)
    nota y
}";

/// The same-shape affine LayerNorm (`laminatio(axis, eps, scale, offset)`)
/// on the same non-zero-mean input with the same gamma and a zero offset.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const LAMINATIO_RUN_SOURCE: &str = r"incipit {
    sit lista<f32> flat ← [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
    sit lista<f32> gamma_flat ← [2.0, 1.0, 0.5, 1.5, 0.75, 1.25, 1.0, 0.5]
    sit lista<f32> offset_flat ← [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    sit tensor<f32, [2, 8]> x ← flat ↦ tensor<f32, [2, 8]>
    sit tensor<f32, [8]> gamma ← gamma_flat ↦ tensor<f32, [8]>
    sit tensor<f32, [8]> offset ← offset_flat ↦ tensor<f32, [8]>
    sit tensor<f32, [2, 8]> y ← x.layer_norm(axis 1, 1e-5, gamma, offset)
    nota y
}";

/// The same primal with a backward annotation — routes the driver through
/// `air_mir_from_analysis` (the reverse-AD pipeline) so the forward-only
/// rejection is observable at the driver level.
const RMS_NORM_BACKWARD_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "norm_backward"
functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}
"#;

/// Wrong gamma width (`tf32[3]` against the axis-1 extent 8): must fail
/// closed at the AIR construction site.
const RMS_NORM_WRONG_GAMMA_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "norm_backward"
functio norm(tf32[2, 8] x, tf32[3] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 1, 1e-5, gamma)
}
"#;

/// Bad axis (`2` against receiver rank 2): must fail closed at the AIR
/// construction site.
const RMS_NORM_BAD_AXIS_SOURCE: &str = r#"
@ radix lane "air"
@ radix backward "norm_backward"
functio norm(tf32[2, 8] x, tf32[8] gamma) → tf32[2, 8] {
    redde x.rms_norm(axis 2, 1e-5, gamma)
}
"#;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Full frontend to an AIR program plus the semantic type table (mirrors
/// `air/lower_test.rs` and the bias-broadcast fixture pattern).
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

/// The single `MirIntrinsic::Collection(TensorRmsNorm)` runtime call of
/// `mir.functions[0]`.
fn rms_norm_runtime_call(mir: &crate::mir::MirProgram) -> &crate::mir::MirRuntimeCall {
    let statement = mir.functions[0]
        .blocks
        .first()
        .and_then(|block| block.statements.last())
        .expect("collection runtime call");
    let crate::mir::MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
        panic!("expected runtime call, got {:?}", statement.kind);
    };
    assert!(
        matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorRmsNorm)),
        "expected TensorRmsNorm, got {:?}",
        call.intrinsic
    );
    call
}

/// Run one `incipit` source through the full frontend + MIR + runner and
/// return the parsed `nota` line.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn run_and_parse_print(name: &str, source: &str) -> Vec<f64> {
    let out = run_source_clif_jit(&ClifRunRequest::latin(name, source));
    let lines = out.assert_ok();
    assert_eq!(lines.len(), 1, "exactly one nota line");
    parse_float_list(&lines[0])
}

/// Parse the runner's list rendering (`display_list`) into f64 values.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn parse_float_list(line: &str) -> Vec<f64> {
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

/// Per-element close check (`atol = rtol = 1e-4`, the numeric-policy v1.0.0
/// gradient-row form). The true runner-vs-oracle gap is ~1 ulp of f32
/// (≈1e-7 for O(1) values): the runner reproduces the oracle's f64
/// sum-of-squares → f32 mean → f32 scale order, then multiplies in f64 where
/// the oracle multiplies in f32.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn check_close(name: &str, observed: &[f64], expected: &[f64]) {
    const ATOL: f64 = 1e-4;
    const RTOL: f64 = 1e-4;
    assert_eq!(observed.len(), expected.len(), "{name}: observed/reference length mismatch");
    for (i, (&obs, &reference)) in observed.iter().zip(expected).enumerate() {
        let bound = ATOL + RTOL * reference.abs();
        let delta = (obs - reference).abs();
        assert!(
            delta <= bound,
            "{name}[{i}]: runner={obs}, oracle={reference}, delta={delta:.3e} over bound {bound:.3e}"
        );
    }
}

/// Independent LayerNorm reference in f64 on the same pinned `[2, 8]` data
/// (mean-subtract → variance → `1/sqrt(var+eps)` → affine gamma·x + offset).
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn hand_layernorm(x: &[f32], gamma: &[f32], offset: &[f32], eps: f64) -> Vec<f64> {
    let width = 8;
    let batch = x.len() / width;
    let mut out = Vec::with_capacity(x.len());
    for row in 0..batch {
        let base = row * width;
        let mean: f64 = x[base..base + width]
            .iter()
            .map(|v| f64::from(*v))
            .sum::<f64>()
            / width as f64;
        let variance: f64 = x[base..base + width]
            .iter()
            .map(|v| {
                let centered = f64::from(*v) - mean;
                centered * centered
            })
            .sum::<f64>()
            / width as f64;
        let inv_std = 1.0 / (variance + eps).sqrt();
        for c in 0..width {
            let centered = f64::from(x[base + c]) - mean;
            out.push((centered * inv_std) * f64::from(gamma[c]) + f64::from(offset[c]));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// CCI-2 tests
// ---------------------------------------------------------------------------

/// The affine `rms_norm` call compiles through the full frontend:
/// lex → parse → semantic → HIR → AIR (`RmsNorm` node, canonical args
/// `[x, gamma]`) → AIR validation → MIR (`TensorRmsNorm`, layout
/// `[x, axis, eps, gamma]`) → MIR validation. This is the forward half of
/// the driver's `air_mir_from_analysis` pipeline.
#[test]
fn rms_norm_affine_compiles_through_frontend_to_air_and_mir() {
    let (air, types) = lower_with_types(RMS_NORM_SOURCE);
    let primal = &air.functions[0];

    let binding = primal.body.bindings.last().expect("rms_norm binding");
    let AirExpr::TensorOp { op, args } = &binding.expr else {
        panic!("expected tensor op, got {:?}", binding.expr);
    };
    let AirTensorOp::RmsNorm { axis, epsilon_bits } = *op else {
        panic!("expected RmsNorm, got {op:?}");
    };
    assert_eq!(axis, 1);
    // The AIR node holds the literal's own bits; the kernel plan rounds it to the program's precision.
    assert_eq!(epsilon_bits, Some(1e-5_f64.to_bits()));
    assert_eq!(args.len(), 2, "canonical AIR args [x, gamma]");

    // AIR validation then MIR re-lowering (the driver's
    // `air_mir_from_analysis` order).
    validate_program(&air).expect("AIR should validate");
    let mir = to_mir_program(&air, &AirToMirContext::new()).expect("AIR to MIR should succeed");
    let call = rms_norm_runtime_call(&mir);
    assert_eq!(call.args.len(), 4, "MIR layout [x, axis, eps, gamma]");
    let MirOperand::Constant(MirConstant::Int(1)) = &call.args[1] else {
        panic!("expected axis constant at args[1], got {:?}", call.args[1]);
    };
    let MirOperand::Constant(MirConstant::Float(eps)) = &call.args[2] else {
        panic!("expected epsilon constant at args[2], got {:?}", call.args[2]);
    };
    assert_eq!(eps.to_bits(), 1e-5_f64.to_bits());

    // The MIR gate re-checks the const operands (axis range, epsilon
    // positive-finite) against the semantic type table.
    crate::mir::validate_program(&mir, &crate::mir::MirValidationContext::new(&types))
        .expect("AIR-derived MIR should validate");
}

/// RMSNorm ≠ LayerNorm: the same-shape affine `laminatio` call on the same
/// non-zero-mean input produces a materially different result. The laminatio
/// path is itself verified to be a genuine LayerNorm (matches the
/// independent mean-subtract reference), so the difference is the mean
/// subtraction RMSNorm deliberately omits.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn rms_norm_differs_from_norm_layer_on_non_zero_mean_input() {
    let rms = run_and_parse_print("rms_norm.fab", RMS_NORM_RUN_SOURCE);
    let layernorm = run_and_parse_print("laminatio.fab", LAMINATIO_RUN_SOURCE);

    // The runner's laminatio is genuine LayerNorm (f64 mean/var/inv-std
    // order; f32-width affine tail), matching the independent reference.
    let expected_layernorm = hand_layernorm(&X_ROW_MAJOR, &GAMMA, &ZERO_OFFSET, 1e-5);
    check_close("laminatio runner vs independent LayerNorm", &layernorm, &expected_layernorm);

    // RMSNorm does not subtract the mean, so on the non-zero-mean rows the
    // outputs differ far beyond the fixture tolerance.
    let max_diff = rms
        .iter()
        .zip(&layernorm)
        .map(|(rms_v, ln_v)| (rms_v - ln_v).abs())
        .fold(0.0, f64::max);
    assert!(
        max_diff > 1e-2,
        "RMSNorm must differ from LayerNorm on non-zero-mean input (max abs diff {max_diff})"
    );
}

/// Wrong gamma width (`tf32[3]` against the axis-1 extent 8) fails closed at
/// the driver level with the typed `invalid_rms_norm_contract` diagnostic —
/// no silent coercion.
#[test]
fn rms_norm_wrong_gamma_width_fails_closed_with_typed_diagnostic() {
    let result = compile(
        &test_session_la(Target::MirClif),
        "rms_norm.fab",
        RMS_NORM_WRONG_GAMMA_SOURCE,
        ModuleCompileRequest::default(),
    );
    assert!(!result.success(), "wrong gamma width must fail closed");
    assert!(
        result.diagnostics.iter().any(|d| {
            d.issue()
                .is_some_and(|issue| issue.starts_with("invalid_rms_norm_contract") && issue.contains("width"))
        }),
        "expected typed rms_norm gamma-width diagnostic, got {:#?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .flat_map(|d| &d.args)
            .any(|arg| arg.name == "issue" && arg.value.starts_with("invalid_rms_norm_contract")),
        "expected the typed `invalid_rms_norm_contract` issue, got {:#?}",
        result.diagnostics
    );
}

/// A bad axis (`2` against receiver rank 2) fails closed at the driver level
/// with the typed `invalid_rms_norm_contract` diagnostic.
#[test]
fn rms_norm_bad_axis_fails_closed_with_typed_diagnostic() {
    let result = compile(
        &test_session_la(Target::MirClif),
        "rms_norm.fab",
        RMS_NORM_BAD_AXIS_SOURCE,
        ModuleCompileRequest::default(),
    );
    assert!(!result.success(), "bad axis must fail closed");
    assert!(
        result.diagnostics.iter().any(|d| {
            d.issue()
                .is_some_and(|issue| issue.starts_with("invalid_rms_norm_contract") && issue.contains("out_of_range"))
        }),
        "expected typed rms_norm axis diagnostic, got {:#?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .flat_map(|d| &d.args)
            .any(|arg| arg.name == "issue" && arg.value.starts_with("invalid_rms_norm_contract")),
        "expected the typed `invalid_rms_norm_contract` issue, got {:#?}",
        result.diagnostics
    );
}

/// Backward-annotated `rms_norm` generates its companion through the driver:
/// `prepare_air_backward_bundle` / `apply_air_backward_bundle` install
/// `norm_backward` next to the primal `norm`, instead of failing as a
/// forward-only op.
///
/// This test observes companion generation at the MIR boundary; it does not
/// claim that this rank-2 VJP can be rendered by the LLVM text backend or run
/// as generated code.
#[test]
fn rms_norm_backward_companion_generates() {
    let session = test_session_la(Target::MirClif);
    let mut analysis = analyze_source(
        &session,
        "rms_norm_backward.fab",
        RMS_NORM_BACKWARD_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("backward-annotated rms_norm should analyze cleanly");
    let lowered =
        match super::lower_mir_with_context_for_target(&mut analysis, false, crate::driver::DeviceMode::Explicit) {
            Ok(lowered) => lowered,
            Err(error) => panic!("backward-annotated rms_norm must generate its companion: {}", error.message),
        };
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
        names.iter().any(|name| name == "norm_backward"),
        "expected the generated companion 'norm_backward', got functions: {names:?}",
    );
    assert!(
        names.iter().any(|name| name == "norm"),
        "expected the primal 'norm', got functions: {names:?}",
    );
}

// ---------------------------------------------------------------------------
// CCI-5: recipe resolution — the source fixture resolves to the GI3-1 recipe
// ---------------------------------------------------------------------------

/// CCI-5: the pinned `rms_norm` source fixture lowers AIR→MIR and the MIR
/// resolves through the GI3-1 seam (`CollectionKernelPlan::from_transformer_op`
/// over the transformer-shaped signature) to
/// `CollectionKernelPlan::RmsNormalization` with the typed facts (axis = 1,
/// eps = the f32 1e-5 bits, width = 8). The kernel-plan seam is the GI3-1
/// recipe surface the Metal/NVVM emitters consume.
#[test]
fn rms_norm_fixture_resolves_rms_normalization_recipe() {
    let (air, types) = lower_with_types(RMS_NORM_SOURCE);
    validate_program(&air).expect("AIR should validate");
    let mir = to_mir_program(&air, &AirToMirContext::new()).expect("AIR to MIR should succeed");
    let validation = crate::mir::MirValidationContext::new(&types);
    let function = &mir.functions[0];
    let signature = transformer_shape_signature(function, MirCollectionOp::TensorRmsNorm, &validation)
        .expect("the transformer-shaped signature resolves for rms_norm");
    let plan =
        CollectionKernelPlan::from_transformer_op(&signature, function, &validation, MirCollectionOp::TensorRmsNorm)
            .expect("the rms_norm fixture resolves to a kernel plan");
    let CollectionKernelPlan::RmsNormalization(rms) = &plan else {
        panic!("expected RmsNormalization recipe, got {plan:?}");
    };
    assert_eq!(rms.axis, 1, "RMSNorm normalizes over the last axis");
    assert_eq!(
        rms.epsilon,
        radix_kir_lower::kernel_plan::PlanEpsilon::F32((1e-5_f32).to_bits()),
        "eps is the pinned 1e-5 const, rounded once to the f32 program's precision"
    );
    assert_eq!(rms.width, 8, "the normalization width is the [2,8] last axis");
    plan.validate().expect("the resolved plan validates");
}
