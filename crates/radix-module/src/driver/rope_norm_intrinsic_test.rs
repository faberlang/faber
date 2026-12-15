//! CCI-3 driver-level tests for the `rope_norm` intrinsic (RoPE, llama-arch
//! NORM consecutive-pair rotation).
//!
//! Proves, through the full language frontend (lex → parse → semantic →
//! HIR→AIR → reverse AD → AIR validation → MIR) plus the CPU runner, that:
//! - a pinned NORM call (pos = 8, dim = 64, last-axis extent 64) compiles
//!   and its runner result matches the inline analytic `rope_norm_reference`
//!   (freq_base 100000, NORM consecutive-pair) within the fixture tolerance;
//! - a NORM-vs-NEOX distinguishing input (unit vector at x[0]) proves the
//!   consecutive-pair layout: the runner result equals the NORM oracle and
//!   differs from a hand-computed NEOX half-split rotation (a half-split
//!   would land the energy at x[32], not x[1]);
//! - odd `dim` and overlarge `dim` (> last-axis extent) fail closed with the
//!   typed `invalid_rope_norm_contract` diagnostic;
//! - a `dim` < row-width case preserves the unrotated remainder.
//!
//! Contract authority: `radix/docs/archived/common-case-intrinsics/
//! common-case-intrinsics-contract.md` §2 (RoPE) + §3 (fail-closed typed
//! diagnostics); acceptance proof: CTO matrix `4971fc90` row 5. The numeric
//! reference is an inline analytic rotation owned in this repo — no external
//! oracle dependency.

#![expect(
    clippy::cast_precision_loss,
    reason = "test fixture narrows f64 fixture data to the oracle's f32 precision for comparison"
)]

use crate::air::{AirProgram, lower_program, validate_program};
use crate::codegen::Target;
use crate::driver::{ModuleCompileRequest, compile};
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
use crate::mir::clif_harness_test::{ClifRunRequest, run_source_clif_jit};
use crate::mir::{MirCollectionOp, MirValidationContext};
use crate::semantic::{self, PassConfig};
use crate::test_support::test_session_la;
use radix_air_bridge::{AirToMirContext, to_mir_program};
use radix_kir_lower::device_program_plans::transformer_shape_signature;
use radix_kir_lower::kernel_plan::{CollectionKernelPlan, PlanDim};
use radix_types::TypeTable;

/// The frozen v1 `freq_base` source constant (contract §2 / §5) — what the
/// runner uses internally and the oracle is invoked with.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
const FREQ_BASE: f32 = 100_000.0;

// ---------------------------------------------------------------------------
// Inline analytic reference (NORM consecutive-pair rotation; in-repo)
// ---------------------------------------------------------------------------

/// Independent analytic RoPE reference (llama-arch NORM consecutive-pair
/// rotation), owned in this repo: each consecutive pair `(x[2k], x[2k+1])`
/// rotates by the angle `theta[k] = pos · freq_base^(−2k/dim)` computed in
/// f32; the NORM-vs-NEOX distinguishing test below pins the pair layout.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn rope_norm_reference(x: &[f32], pos: u32, freq_base: f32, dim: usize) -> Vec<f32> {
    assert_eq!(
        x.len(),
        dim,
        "rope_norm: x ({}) must have exactly dim ({dim}) elements",
        x.len()
    );
    assert_eq!(dim % 2, 0, "rope_norm: dim ({dim}) must be even");

    let mut out = x.to_vec();
    for k in 0..dim / 2 {
        // theta[k] = pos · freq_base^(−2k/dim) — the documented angle.
        let theta = pos as f32 * freq_base.powf(-(2.0 * k as f32) / dim as f32);
        let cos = theta.cos();
        let sin = theta.sin();
        let (x0, x1) = (out[2 * k], out[2 * k + 1]);
        out[2 * k] = x0 * cos - x1 * sin;
        out[2 * k + 1] = x0 * sin + x1 * cos;
    }
    out
}

/// Format an f64 fixture datum as a Faber `fractus` literal (always with a
/// decimal point so the parser treats it as a float literal).
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn f32_literal(value: f64) -> String {
    if value.fract() == 0.0 {
        format!("{value:.1}")
    } else {
        format!("{value}")
    }
}

/// Parse a `nota <tensor>` runner line (`[v0, v1, …]`) back to f64 values.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn parse_tensor_line(line: &str) -> Vec<f64> {
    let line = line.trim();
    assert!(line.starts_with('[') && line.ends_with(']'), "tensor nota line: {line:?}");
    let inner = &line[1..line.len() - 1];
    if inner.trim().is_empty() {
        return Vec::new();
    }
    inner
        .split(',')
        .map(|part| {
            part.trim()
                .parse::<f64>()
                .unwrap_or_else(|err| panic!("tensor element {part:?}: {err}"))
        })
        .collect()
}

/// Run an `incipit` block that builds `x` from `flat`, applies
/// `x.rope<dim>(pos, rope_table)`, and `nota`s the result; returns the runner
/// tensor as f64 data.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn run_rope_source(rows: usize, width: usize, pos: u32, dim: usize, flat: &[f64]) -> Vec<f64> {
    assert_eq!(flat.len(), rows * width, "fixture flat data must fill the shape");
    let flat_text: Vec<String> = flat.iter().map(|&v| f32_literal(v)).collect();
    let mut table = Vec::with_capacity(rows * (dim / 2) * 3);
    for _ in 0..rows {
        for k in 0..(dim / 2) {
            let theta = f64::from(pos) * f64::from(FREQ_BASE).powf(-(2.0 * k as f64) / dim as f64);
            table.extend([theta, theta.cos(), theta.sin()]);
        }
    }
    let table_text: Vec<String> = table.iter().map(|&v| f32_literal(v)).collect();
    let source = format!(
        "incipit {{
    sit lista<f32> flat ← [{}]
    sit tensor<f32, [{rows}, {width}]> x ← flat ↦ tensor<f32, [{rows}, {width}]>
    sit lista<f32> table_flat ← [{}]
    sit tensor<f32, [{rows}, {}, 3]> rope_table ← table_flat ↦ tensor<f32, [{rows}, {}, 3]>
    sit tensor<f32, [{rows}, {width}]> y ← x.rope<magnitudo {dim}>({pos}, rope_table)
    nota y
}}",
        flat_text.join(", "),
        table_text.join(", "),
        dim / 2,
        dim / 2,
    );
    let out = run_source_clif_jit(&ClifRunRequest::latin("rope_norm.fab", source));
    let lines = out.assert_ok();
    assert_eq!(lines.len(), 1, "expected one nota line, got {lines:?}");
    parse_tensor_line(&lines[0])
}

/// The analytic `rope_norm_reference` applied per row (row width `width`):
/// rotates the first `dim` elements (the reference's `x.len() == dim` case)
/// and preserves the `dim..width` remainder — the contract's `dim` ≼
/// last-axis extent generalization.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn oracle_rope_norm(flat: &[f64], pos: u32, dim: usize, width: usize) -> Vec<f64> {
    assert!(dim <= width, "oracle wrapper requires dim <= row width");
    let mut out = Vec::with_capacity(flat.len());
    for row in flat.chunks(width) {
        #[allow(clippy::cast_possible_truncation)]
        let row_f32: Vec<f32> = row.iter().map(|&v| v as f32).collect();
        let rotated = rope_norm_reference(&row_f32[..dim], pos, FREQ_BASE, dim);
        out.extend(rotated.into_iter().map(f64::from));
        out.extend(row_f32[dim..].iter().copied().map(f64::from));
    }
    out
}

/// Element-wise oracle comparison within the fixture tolerance (atol =
/// rtol = 1e-5; the runner's f64 theta/trig vs the oracle's f32 rounding is
/// ~1e-6 worst case on the pinned magnitudes).
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn check_rope_oracle(name: &str, observed: &[f64], expected: &[f64]) {
    const ATOL: f64 = 1e-5;
    const RTOL: f64 = 1e-5;
    assert_eq!(observed.len(), expected.len(), "{name}: length mismatch");
    for (i, (&obs, &exp)) in observed.iter().zip(expected).enumerate() {
        let bound = ATOL + RTOL * exp.abs();
        let delta = (obs - exp).abs();
        assert!(
            delta <= bound,
            "{name}[{i}]: runner={obs}, oracle={exp}, delta={delta:.3e} over bound {bound:.3e}"
        );
    }
}

/// A hand-computed NEOX half-split rotation (`(x[k], x[k + dim/2])` pairs) —
/// the layout the NORM variant must NOT match (contract §2: variant-explicit
/// by name; a future `rope_neox` would be a distinct row).
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
fn neox_half_split_rotation(data: &[f64], pos: f64, dim: usize) -> Vec<f64> {
    let mut out = data.to_vec();
    for k in 0..dim / 2 {
        let theta = pos * f64::from(FREQ_BASE).powf(-(2.0 * k as f64) / dim as f64);
        let cos = theta.cos();
        let sin = theta.sin();
        let (x0, x1) = (out[k], out[k + dim / 2]);
        out[k] = x0 * cos - x1 * sin;
        out[k + dim / 2] = x0 * sin + x1 * cos;
    }
    out
}

/// Compile an AIR-lane `rope_norm` source through the driver (full frontend)
/// and assert the typed `invalid_rope_norm_contract` diagnostic carrying
/// `needle`.
fn assert_rope_norm_contract_diagnostic(source: &str, needle: &str) {
    let result = compile(
        &test_session_la(Target::MirClif),
        "rope_norm.fab",
        source,
        ModuleCompileRequest::default(),
    );
    assert!(
        !result.success(),
        "rope_norm contract violation should fail closed; diagnostics: {:?}",
        result.diagnostics
    );
    // issue embeds the detail slug (air_lower_issue); assert code not prose.
    let needle_slug: String = needle
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() {
                ch.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    let needle_slug = needle_slug.trim_matches('_');
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag
                    .issue()
                    .is_some_and(|issue| issue.starts_with("invalid_rope_norm_contract") && issue.contains(needle_slug))
        }),
        "expected a typed rope_norm contract diagnostic containing {needle:?}; got {:?}",
        result.diagnostics
    );
}

/// CTO row 5 pinned case: pos = 8, dim = 64, last-axis extent 64. The pinned
/// full-width NORM call runs through the whole frontend and the runner, and
/// its result matches the analytic `rope_norm_reference` (freq_base 100000,
/// NORM consecutive-pair) elementwise across two rows ("heads").
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn rope_norm_pinned_dim_64_runner_matches_analytic_reference() {
    let row0: Vec<f64> = (0..64).map(|i| f64::from(i) * 0.25).collect();
    let row1: Vec<f64> = (0..64).map(|i| f64::from(i % 7) * 0.5 - 1.5).collect();
    let mut flat = row0;
    flat.extend(row1);

    let observed = run_rope_source(2, 64, 8, 64, &flat);
    let expected = oracle_rope_norm(&flat, 8, 64, 64);
    check_rope_oracle("rope_norm pinned [2, 64] dim=64", &observed, &expected);
}

/// NORM-vs-NEOX distinguishing input: a unit vector at x[0]. The NORM
/// consecutive-pair layout rotates the energy into x[1]; a NEOX half-split
/// layout would rotate it into x[32]. The runner must equal the NORM oracle
/// and differ from the hand-computed half-split rotation.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn rope_norm_distinguishing_input_proves_norm_consecutive_pairs_not_neox() {
    let mut flat = vec![0.0f64; 64];
    flat[0] = 1.0;

    let observed = run_rope_source(1, 64, 8, 64, &flat);
    let expected_norm = oracle_rope_norm(&flat, 8, 64, 64);
    check_rope_oracle("rope_norm distinguishing (NORM oracle)", &observed, &expected_norm);

    let neox = neox_half_split_rotation(&flat, 8.0, 64);
    assert!(
        (observed[1] - neox[1]).abs() > 0.5,
        "NORM moves the energy into x[1]; NEOX leaves x[1] untouched (runner[1] = {}, neox[1] = {})",
        observed[1],
        neox[1]
    );
    assert!(
        (observed[32] - neox[32]).abs() > 0.5,
        "NORM leaves x[32] untouched; NEOX moves the energy into x[32] (runner[32] = {}, neox[32] = {})",
        observed[32],
        neox[32]
    );
    // The cos term at x[0] is layout-independent — both layouts agree there,
    // isolating the difference to the pair layout.
    assert!(
        (observed[0] - neox[0]).abs() < 1e-6,
        "x[0] carries cos(theta0) under both layouts (runner[0] = {}, neox[0] = {})",
        observed[0],
        neox[0]
    );
}

/// Contract §3: odd `dim` fails closed with the typed rope_norm diagnostic
/// through the driver (full frontend).
#[test]
fn rope_norm_odd_dim_fails_closed() {
    assert_rope_norm_contract_diagnostic(
        r#"
@ radix lane "air"
@ radix backward "rotate_backward"
functio rotate(tf32[2, 8] x, tf32[2, 4, 3] table) → tf32[2, 8] {
    redde x.rope<magnitudo 3>(8, table)
}
"#,
        "must be even",
    );
}

/// Contract §3: `dim` > last-axis extent fails closed with the typed
/// rope_norm diagnostic through the driver (full frontend).
#[test]
fn rope_norm_overlarge_dim_fails_closed() {
    assert_rope_norm_contract_diagnostic(
        r#"
@ radix lane "air"
@ radix backward "rotate_backward"
functio rotate(tf32[2, 8] x, tf32[2, 4, 3] table) → tf32[2, 8] {
    redde x.rope<magnitudo 10>(8, table)
}
"#,
        "exceeds the last-axis extent",
    );
}

/// Contract §3: zero `dim` fails closed after the concrete generic argument
/// reaches the HIR→AIR construction site.
#[test]
fn rope_norm_zero_dim_fails_closed() {
    assert_rope_norm_contract_diagnostic(
        r#"
@ radix lane "air"
@ radix backward "rotate_backward"
functio rotate(tf32[2, 8] x, tf32[2, 4, 3] table) → tf32[2, 8] {
    redde x.rope<magnitudo 0>(8, table)
}
"#,
        "must be positive",
    );
}

/// Contract §2: elements beyond `dim` on the last axis are preserved
/// unrotated. dim = 4 < row width 8: the first two pairs rotate, indices
/// 4..8 of every row stay bit-exact.
#[cfg(all(feature = "mir-clif", feature = "private-tests"))]
#[test]
fn rope_norm_dim_less_than_width_preserves_unrotated_remainder() {
    let row0: Vec<f64> = (1..=8).map(f64::from).collect();
    let row1: Vec<f64> = (101..=108).map(f64::from).collect();
    let mut flat = row0;
    flat.extend(row1);

    let observed = run_rope_source(2, 8, 1, 4, &flat);
    let expected = oracle_rope_norm(&flat, 1, 4, 8);
    check_rope_oracle("rope_norm dim < width remainder", &observed, &expected);

    // Spot-check the preservation directly: the remainder is bit-exact.
    assert_eq!(observed[4..8], flat[4..8], "row 0 remainder must be unrotated");
    assert_eq!(observed[12..16], flat[12..16], "row 1 remainder must be unrotated");
}

// ---------------------------------------------------------------------------
// CCI-5: recipe resolution — the source fixture resolves to the GI3-1 recipe
// ---------------------------------------------------------------------------

/// Full frontend to an AIR program plus the semantic type table (mirrors the
/// RMSNorm fixture's helper — the driver's `air_mir_from_analysis` order).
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

/// The pinned full-width NORM source (pos = 8, dim = 64 over `[2, 64]`).
const ROPE_PINNED_SOURCE: &str = r#"
@ radix lane "air"
functio rotare(tf32[2, 64] x, tf32[2, 32, 3] table) → tf32[2, 64] {
    redde x.rope<magnitudo 64>(8, table)
}
"#;

/// CCI-5: the pinned `rope_norm` source fixture lowers AIR→MIR and the MIR
/// resolves through the GI3-1 seam to `CollectionKernelPlan::Rope` with the
/// typed facts (pos = 8, dim = 64, width = 64, single-position table mode).
#[test]
fn rope_norm_fixture_resolves_rope_recipe() {
    let (air, types) = lower_with_types(ROPE_PINNED_SOURCE);
    validate_program(&air).expect("AIR should validate");
    let mir = to_mir_program(&air, &AirToMirContext::new()).expect("AIR to MIR should succeed");
    let validation = MirValidationContext::new(&types);
    let function = &mir.functions[0];
    let signature = transformer_shape_signature(function, MirCollectionOp::TensorRope, &validation)
        .expect("the transformer-shaped signature resolves for rope_norm");
    let plan =
        CollectionKernelPlan::from_transformer_op(&signature, function, &validation, MirCollectionOp::TensorRope)
            .expect("the rope_norm fixture resolves to a kernel plan");
    let CollectionKernelPlan::Rope(rope) = &plan else {
        panic!("expected Rope recipe, got {plan:?}");
    };
    assert_eq!(rope.pos, PlanDim::Literal(8), "position comes from the pinned const operand");
    assert_eq!(rope.dim, PlanDim::Literal(64), "the rotated width is the pinned dim");
    assert_eq!(rope.width, PlanDim::Literal(64), "the row width is the last-axis extent");
    assert!(rope.per_row, "the explicit table is indexed per row");
    assert_eq!(rope.rows, PlanDim::Literal(2), "explicit table rows match the receiver batch");
    plan.validate().expect("the resolved plan validates");
}
