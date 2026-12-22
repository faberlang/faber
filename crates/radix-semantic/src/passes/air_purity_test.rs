//! Coverage for AIR-lane purity constraints.
//!
//! These tests prove that the pass accepts pure scalar and tensor operations,
//! rejects mutation, deferred init, `ad` invocation, and side-effecting
//! control flow (`mori`, `iace`) in `"air"`-annotated functions.

use crate::test_support::args_have_no_legacy_message;
use crate::{PassConfig, SemanticError, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn analyze(source: &str) -> Vec<crate::SemanticError> {
    let lex = crate::test_support::lex_latin(source);
    let mut parse = radix_parser::parse(lex);
    let program = parse.program.expect("parse");
    let config = PassConfig::for_target(Target::MirWasm);
    crate::analyze(&program, &config, &mut parse.interner).diagnostics
}

/// Guard for every fixture handed to [`air_errors`]: analysis skips the AIR
/// passes once typecheck has reported an error (their HIR types would be
/// unreliable), which leaves the AIR diagnostics empty and makes every
/// `is_empty` / `!has_air_issue` assertion vacuous. A fixture that
/// intentionally carries a typecheck error needs its own explicitly named
/// helper, never this assertion.
///
/// Diagnostics that only post-AIR passes can emit are exempt: they cannot
/// have suppressed the AIR passes, so an AIR observation made beside them is
/// still real. Every other error still fails this guard.
#[track_caller]
fn assert_no_typecheck_error(diagnostics: &[SemanticError]) {
    let pre_air_errors: Vec<_> = diagnostics
        .iter()
        .filter(|err| {
            err.is_error()
                && err.kind != SemanticErrorKind::AirPurityViolation
                && !is_post_air_only(err)
        })
        .collect();
    assert!(
        pre_air_errors.is_empty(),
        "fixture must typecheck before AIR assertions: {pre_air_errors:?}"
    );
}

/// Emitted only by passes scheduled after the AIR gate: borrow mode analysis
/// (`tensor_view_escape`) and definite-assignment / borrow write-once
/// (`immutable_second_assignment`). Neither can skip the AIR passes.
fn is_post_air_only(err: &SemanticError) -> bool {
    matches!(
        (err.kind, err.diagnostic_id),
        (
            SemanticErrorKind::ModeMismatch,
            Some(DiagnosticId::TensorViewEscape)
        ) | (
            SemanticErrorKind::ImmutableAssignment,
            Some(DiagnosticId::ImmutableSecondAssignment)
        )
    )
}

fn air_errors(source: &str) -> Vec<crate::SemanticError> {
    let diagnostics = analyze(source);
    assert_no_typecheck_error(&diagnostics);
    diagnostics
        .into_iter()
        .filter(|err| err.kind == SemanticErrorKind::AirPurityViolation)
        .collect()
}

fn expect_air_diagnostic<'a>(
    errors: &'a [SemanticError],
    expected: DiagnosticId,
) -> &'a SemanticError {
    let err = errors
        .iter()
        .find(|err| {
            err.diagnostic_id == Some(expected)
                && err
                    .args
                    .iter()
                    .any(|arg| arg.name == "lane" && arg.value == "air")
        })
        .expect("structured AIR purity diagnostic");
    assert!(
        args_have_no_legacy_message(&err.args),
        "migrated diagnostic should not choose prose at emit site"
    );
    err
}

#[test]
fn tensor_intrinsic_method_names_on_collection_receivers_fail_in_typecheck() {
    // prior work: a list receiver is a closed method surface, so
    // `x.gelu()` is `unknown_method` at check time and never reaches the AIR
    // purity pass (same posture as the scalar receivers below).
    let source = r#"
@ radix lane "air"
functio combine(lista<fractus> x) → lista<fractus> {
    redde x.gelu()
}
"#;
    let errors = analyze(source);
    assert!(
        errors.iter().any(|err| {
            err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownMethod)
        })
    );
    assert!(
        !errors
            .iter()
            .any(|err| err.kind == SemanticErrorKind::AirPurityViolation)
    );
}

#[test]
fn tensor_intrinsic_method_names_on_scalar_receivers_fail_in_typecheck() {
    // 433f616de: a scalar numeric receiver is a closed method surface, so
    // `x.gelu()` is `unknown_method` at check time and never reaches the AIR
    // purity pass.
    let source = r#"
@ radix lane "air"
functio combine(fractus x) → fractus {
    redde x.gelu()
}
"#;
    let errors = analyze(source);
    assert!(
        errors.iter().any(|err| {
            err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownMethod)
        })
    );
    assert!(
        !errors
            .iter()
            .any(|err| err.kind == SemanticErrorKind::AirPurityViolation)
    );
}

#[test]
fn scalar_detach_is_admitted_in_the_air_lane() {
    // `.detach()` is a method on tensors and float scalars: on the float scalar
    // `x.summa()` it passes the purity gate as the stop-gradient it is. `air_errors`
    // first proves the fixture typechecks, so the empty result is not vacuous.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio loss(tf32[2, 2] x) → f32 {
    redde x.summa() + x.summa().detach()
}
"#,
    );
    assert!(
        errors.is_empty(),
        "float-scalar `.detach()` must pass the air-purity gate: {errors:?}"
    );
}

#[test]
fn tensor_abs_is_admitted_in_the_air_lane() {
    // `.abs()` is the ruled forward-only quantization math for detached subgraphs: it
    // passes the purity gate by name, on its own and under a `.detach()`.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio quant(tf32[2, 2] x) → tf32[2, 2] {
    redde x + (x.abs() - x.abs().detach())
}
"#,
    );
    assert!(
        errors.is_empty(),
        "tensor `.abs()` must pass the air-purity gate: {errors:?}"
    );
}

#[test]
fn float_round_is_admitted_in_the_air_lane() {
    // Float-valued rounding (`.round()` on a tensor) is the ruled
    // forward-only quantization math: it passes the purity gate on a detached-only path.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio ste_round(tf32[2, 2] w) → tf32[2, 2] {
    sit tf32[2, 2] q ← w.round()
    redde w + (q - w.round()).detach()
}
"#,
    );
    assert!(
        errors.is_empty(),
        "tensor `.round()` under `.detach()` must pass the air-purity gate: {errors:?}"
    );
}

#[test]
fn integer_element_tensor_round_stays_outside_the_air_lane() {
    // An integer-element tensor destination is not the float-valued shaped form:
    // the rounding result reaches the ti32 store through an implicit conversion
    // the air gate refuses (AirStoreNotProven), so no integer-result Round node
    // is ever bound. The Round clause itself also requires a float tensor.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio whole_tensor(tf32[2, 2] w) → ti32[2, 2] {
    sit ti32[2, 2] q ← w.round()
    redde q
}
"#,
    );
    expect_air_diagnostic(&errors, DiagnosticId::AirStoreNotProven);
}

#[test]
fn integer_destination_round_stays_outside_the_air_lane() {
    // A scalar receiver with a whole-number destination is not the float-valued shaped
    // form the air lane admits: the gate keeps today's receiver refusal.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio whole(f32 x) → signatus {
    sit signatus n ← x.round()
    redde n
}
"#,
    );
    expect_air_diagnostic(&errors, DiagnosticId::TensorMethodReceiver);
}

#[test]
fn mask_ternary_under_detach_is_admitted_in_the_air_lane() {
    // The ruled comparison and mask-selection ops (`≤` and the tensor `ubi … ergo … secus`
    // ternary, lowered to `Select`) compose under a `.detach()` in the air lane.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio ste_mask(tf32[2, 2] x) → tf32[2, 2] {
    sit tf32[2, 2] m ← ubi x ≤ 1.0 ergo x secus 0.0
    redde x + m.detach()
}
"#,
    );
    assert!(
        errors.is_empty(),
        "a mask ternary under `.detach()` must pass the air-purity gate: {errors:?}"
    );
}

#[test]
fn identity_ste_shape_is_admitted_in_the_air_lane() {
    // The identity STE `w + detach(q(w) - w)` with a magnitude quantizer built from
    // `abs` and the mask ternary: the forward-only quantizer lives entirely behind the
    // `.detach()`, so the air lane admits it without a reverse rule.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio ste_magnitude(tf32[2, 2] w) → tf32[2, 2] {
    sit tf32[2, 2] q ← ubi w.abs() > 1.0 ergo w secus 0.0
    redde w + (q - w).detach()
}
"#,
    );
    assert!(
        errors.is_empty(),
        "the identity STE shape must pass the air-purity gate: {errors:?}"
    );
}

#[test]
fn clipped_ste_shape_is_admitted_in_the_air_lane() {
    // The clipped STE `(w ⊙ m) + detach(q(w) - w ⊙ m)`: the quantizer `q` stays behind the
    // `.detach()` behind a forward-only `abs`, while the clip mask `m` on the live path is
    // built from comparisons and the mask ternary alone.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio ste_clipped(tf32[2, 2] w) → tf32[2, 2] {
    sit tf32[2, 2] q ← ubi w.abs() > 1.0 ergo w secus 0.0
    sit tf32[2, 2] lo ← ubi w ≽ -1.0 ergo 1.0 secus 0.0
    sit tf32[2, 2] hi ← ubi w ≼ 1.0 ergo 1.0 secus 0.0
    sit tf32[2, 2] m ← lo ⊙ hi
    redde (w ⊙ m) + (q - (w ⊙ m)).detach()
}
"#,
    );
    assert!(
        errors.is_empty(),
        "the clipped STE shape must pass the air-purity gate: {errors:?}"
    );
}

#[test]
fn detach_on_a_non_float_scalar_receiver_stays_refused() {
    // Only tensors and float scalars carry `.detach()`; an integer receiver is
    // `unknown_method` at check time, before the AIR purity pass.
    let errors = analyze(
        r#"
@ radix lane "air"
functio count(signatus n) → signatus {
    redde n.detach()
}
"#,
    );
    assert!(
        errors.iter().any(|err| {
            err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnknownMethod)
        }),
        "integer `.detach()` must be unknown_method: {errors:?}"
    );
}

#[test]
fn rejects_reduce_expression_by_design() {
    // SFR-3 non_goals: AIR declines reduction expressions in v1 by design
    // (device admission only) — the pin test the row calls for.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio loss(tensor<f32, [8]> a) → f32 {
    redde reducta via summa ex a apud [i] sit s { redde s }
}
"#,
    );
    expect_air_diagnostic(&errors, DiagnosticId::ReductionExpressionUnsupported);
}

#[test]
fn rejects_mutation_and_deferred_init() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio loss(signatus x) → signatus {
    varia signatus total ← x
    total ← 1
    redde total
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::MutableMut);
    expect_air_diagnostic(&errors, DiagnosticId::AssignmentMutation);
}

#[test]
fn rejects_expression_ad_in_air_lane() {
    // `ad` types as `sermo`, so this probe typechecks cleanly — the decline
    // is proven in a healthy compilation, not stacked on a type error
    // (air_purity is skipped once typecheck has failed).
    let errors = air_errors(
        r#"
@ radix lane "air"
functio send() → sermo {
    redde ad 'runtime:echo' ("x")
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::ExpressionAd);
}

#[test]
fn rejects_panic_and_throw() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio fail(bivalens bad) → signatus ⇥ textus {
    si bad {
        iace "bad"
    } secus {
        mori "worse"
    }
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::Throw);
    expect_air_diagnostic(&errors, DiagnosticId::Panic);
}

#[test]
fn accepts_transpone_tensor_method_in_air_lane() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio trans(tf32[2, 3] x) → tf32[3, 2] {
    redde x.transpose()
}
"#,
    );

    assert!(
        errors.is_empty(),
        "unexpected AIR errors for transpone: {errors:?}"
    );
}

#[test]
fn accepts_tensor_method_in_air_lane() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio reshape(tf32[6] x) → tf32[2, 3] {
    redde x.reshape([2, 3])
}
"#,
    );

    assert!(
        errors.is_empty(),
        "unexpected AIR errors for forma: {errors:?}"
    );
}

#[test]
fn air_allowlist_admits_activation_tanh_row() {
    // Canonical `tanh` is the AIR-lane allowlist row (`AirTensorOp::Tanh`);
    // the retired spelling `activatio_tanh` never was a source tensor method
    // (a fixture calling `x.activatio_tanh()` fails `unknown_method`), so it
    // must fail closed at the name gate too.
    assert!(
        super::air_tensor_intrinsics::is_allowed_tensor_intrinsic("tanh"),
        "canonical tanh row must stay admitted"
    );
    assert!(
        !super::air_tensor_intrinsics::is_allowed_tensor_intrinsic("activatio_tanh"),
        "stale activatio_tanh alias must stay refused"
    );
}

// ---------------------------------------------------------------------------
// ARC-1 (air-reduced-cumulata): red drivers pinning the decline paths.
// Named combines must themselves target the AIR lane; closure combines
// additionally hit the stable closure reject.
// ---------------------------------------------------------------------------

#[test]
fn air_lane_reducta_on_tensor_receiver_declines_for_non_air_combine() {
    let errors = air_errors(
        r#"
functio comb(fractus a, fractus b) → fractus {
    redde a + b
}

@ radix lane "air"
functio loss(tf32[2, 2] x) → fractus {
    redde x.reducta(comb, 0.0)
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::NotAirCall);
}

#[test]
fn air_lane_cumulata_on_tensor_receiver_declines_for_non_air_combine() {
    let errors = air_errors(
        r#"
functio comb(fractus a, fractus b) → fractus {
    redde a + b
}

@ radix lane "air"
functio loss(tf32[2, 2] x) → tf32[2, 2] {
    redde x.cumulata(comb, 0.0)
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::NotAirCall);
}

#[test]
fn air_lane_capture_free_closure_combine_is_lifted() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio loss(tf32[2, 2] x) → fractus {
    redde x.reducta(functio (fractus a, fractus b) ∴ a + b, 0.0)
}
"#,
    );

    assert!(errors.is_empty(), "unexpected AIR errors: {errors:?}");
}

#[test]
fn base_lane_cumulata_is_registered_on_lista_only() {
    // ARC-2: the base lane now owns the list scan row, while tensor
    // admission remains reserved for ARC-3+.
    assert!(
        radix_intrinsics::lookup_method(radix_intrinsics::IntrinsicReceiver::List, "cumulata", 2,)
            .is_some(),
        "lista cumulata must be registered on the base lane"
    );
    assert!(
        radix_intrinsics::lookup_method(
            radix_intrinsics::IntrinsicReceiver::Tensor,
            "cumulata",
            2,
        )
        .is_none(),
        "tensor cumulata remains outside the base-lane registry"
    );

    let errors = analyze(
        r"
functio probe(lista<fractus> xs) → lista<fractus> {
    redde xs.cumulata(functio (fractus a, fractus b) ∴ a + b, 0.0)
}
",
    );

    assert!(
        !errors
            .iter()
            .any(|err| err.kind == SemanticErrorKind::AirPurityViolation),
        "base-lane cumulata must not reach any AIR admit path: {errors:?}"
    );
}

// ---------------------------------------------------------------------------
// ARC-1 admit fixtures — the post-goal state ARC-3 delivers: named-combine
// `reducta`/`cumulata` on typed tensor receivers are AIR-eligible, while
// closure combines keep the stable `closure` decline.
// ---------------------------------------------------------------------------

#[test]
fn air_lane_admits_named_combine_reducta_on_tensor_receiver() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio comb(fractus a, fractus b) → fractus {
    redde a + b
}

@ radix lane "air"
functio loss(tf32[2, 2] x) → fractus {
    redde x.reducta(comb, 0.0)
}
"#,
    );

    assert!(errors.is_empty(), "unexpected AIR errors: {errors:?}");
}

#[test]
fn air_lane_admits_named_combine_cumulata_on_tensor_receiver() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio comb(fractus a, fractus b) → fractus {
    redde a + b
}

@ radix lane "air"
functio loss(tf32[2, 2] x) → tf32[2, 2] {
    redde x.cumulata(comb, 0.0)
}
"#,
    );

    assert!(errors.is_empty(), "unexpected AIR errors: {errors:?}");
}

#[test]
fn air_lane_admits_named_mapper_mappata_on_tensor_receiver() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio map_one(fractus x) → fractus {
    redde x
}

@ radix lane "air"
functio map_tensor(tf32[2, 2] x) → tf32[2, 2] {
    redde x.mappata(map_one)
}
"#,
    );

    assert!(errors.is_empty(), "unexpected AIR errors: {errors:?}");
}

#[test]
fn air_lane_admits_named_predicate_filtrata_on_tensor_receiver() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio keep(fractus x) → bivalens {
    redde x ≻ 0.0
}

@ radix lane "air"
functio filter_tensor(tf32[2, 2] x) → tf32[2, 2] {
    redde x.filtrata(keep)
}
"#,
    );

    assert!(errors.is_empty(), "unexpected AIR errors: {errors:?}");
}

#[test]
fn rejects_opaque_non_air_calls() {
    let errors = air_errors(
        r#"
functio helper(signatus x) → signatus {
    redde x
}

@ radix lane "air"
functio loss(signatus x) → signatus {
    redde helper(x)
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::NotAirCall);
}

// ---------------------------------------------------------------------------
// S3-A2 (council B3): a DIFFERENTIABLE device function (`@ nucleum`
// + `@ radix backward`) is admitted to the AIR lane — its AIR form
// generates the backward companion while its kernel form is the device
// forward. The purity gate still rejects plain kernels without a
// backward annotation (no over-relaxation).
// ---------------------------------------------------------------------------

#[test]
fn accepts_backward_annotated_kernel_in_air_lane() {
    // S3-B1 fixture shape: `@ nucleum` + `@ radix lane "air"` + `@ radix
    // backward` — a differentiable device kernel. Both semantic gates pass:
    // SEM018 (backward requires the air lane) and SEM059 (the air-purity gate
    // admits the backward-annotated kernel; the generated AIR stays pure).
    let errors = analyze(
        r#"
@ nucleum
@ radix lane "air"
@ radix backward "loss_backward"
functio simple_loss(tf32[2, 2] x, tf32[2, 2] w) → tf32[2, 2] {
    redde x ⊙ w
}
"#,
    );

    assert!(
        !errors
            .iter()
            .any(|err| err.kind == SemanticErrorKind::AirPurityViolation),
        "backward-annotated device kernel must pass the air-purity gate: {errors:?}"
    );
    assert!(
        !errors
            .iter()
            .any(|err| err.kind == SemanticErrorKind::AnnotationInvalid),
        "air-lane + backward must still pass SEM018: {errors:?}"
    );
}

#[test]
fn rejects_plain_kernel_in_air_lane() {
    // No over-relaxation: a kernel without a `@ radix backward` annotation is
    // NOT a differentiable device kernel and stays outside the v1 AIR subset.
    let errors = air_errors(
        r#"
@ nucleum
@ radix lane "air"
functio forward(tf32[2, 2] x) → tf32[2, 2] {
    redde x ⊙ x
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::KernelDeviceFunction);
}

#[test]
fn rejects_conversio_assign_mutation_in_air_lane() {
    // NO-BYPASS: `↤` mutates its target place exactly like `←`, so AIR-lane
    // purity rejects the conversion-directed store with the same issue.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio loss(signatus x) → signatus ⇥ textus {
    varia signatus total ← x
    total ↤ "5"
    redde total
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::MutableMut);
    expect_air_diagnostic(&errors, DiagnosticId::AssignmentMutation);
}

// ---------------------------------------------------------------------------
// ATH-1 (AIR Tier 0.5): AR-2 attachment-map pins and keep-out decline pins.
// Test-only unit — green at tip, no production change. Two families:
//
//   1. HIR carrier pins: `cape` rides `HirExpressionKind::Handled` or
//      `Si.then_catch` only; `Itera` carries no catch field and a loop
//      `cape` wraps the WHOLE loop expression as `Handled` (per-loop, never
//      re-armed per iteration).
//   2. AIR-lane decline pins at current behavior: per-arm
//      `conditional_recovery`, whole-construct `recoverable_handler`,
//      whole-loop under the loop-spectrum causes, and the unchanged
//      `iace`/`runtime_conversion`/`optional_null_chain` causes.
//
// Plus the air_unroll facts the goal's fact table pins read-only: the
// itera-body scan rejects `Handled` with causa `impure` (unroll runs before
// air_purity, so the decline surfaces from the unroll scan), and the
// `method_call` allowlist keep-out is untouched.
// ---------------------------------------------------------------------------

fn analyze_result(source: &str) -> crate::SemanticResult {
    let lex = crate::test_support::lex_latin(source);
    let mut parse = radix_parser::parse(lex);
    let program = parse.program.expect("parse");
    let config = PassConfig::for_target(Target::MirWasm);
    crate::analyze(&program, &config, &mut parse.interner)
}

/// AR-2 structural facts collected from a lowered HIR tree.
#[derive(Default)]
struct Ar2Facts {
    handled: usize,
    si_then_catch: usize,
    handled_wrapping_itera: usize,
    handled_wrapping_block: usize,
}

impl radix_hir::visit::HirVisitor for Ar2Facts {
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        match &expr.kind {
            radix_hir::HirExpressionKind::Handled { body, .. } => {
                self.handled += 1;
                if block_contains_kind(body, |k| {
                    matches!(k, radix_hir::HirExpressionKind::For { .. })
                }) {
                    self.handled_wrapping_itera += 1;
                }
                if !block_contains_kind(body, |k| {
                    matches!(k, radix_hir::HirExpressionKind::For { .. })
                }) {
                    self.handled_wrapping_block += 1;
                }
            }
            radix_hir::HirExpressionKind::If { then_catch, .. } if then_catch.is_some() => {
                self.si_then_catch += 1;
            }
            _ => {}
        }
        radix_hir::visit::walk_expr(self, expr);
    }
}

fn block_contains_kind(
    block: &radix_hir::HirBlock,
    pred: impl Fn(&radix_hir::HirExpressionKind) -> bool,
) -> bool {
    struct Contains<'a>(bool, &'a dyn Fn(&radix_hir::HirExpressionKind) -> bool);
    impl radix_hir::visit::HirVisitor for Contains<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if (self.1)(&expr.kind) {
                self.0 = true;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    use radix_hir::visit::HirVisitor as _;
    let mut found = Contains(false, &pred);
    found.visit_block(block);
    found.0
}

fn ar2_facts(source: &str) -> Ar2Facts {
    let result = analyze_result(source);
    let hir = result.hir.as_ref().expect("lowered HIR");
    let mut facts = Ar2Facts::default();
    radix_hir::visit::walk_program(&mut facts, hir);
    facts
}

#[test]
fn ar2_itera_variant_carries_no_catch_field() {
    // Compile-time carrier-shape pin (AR-2): `Itera` is the
    // mode+bindings+source+body form (its `filum` slot is
    // declared metadata, never a catch) — it has no catch slot, so a
    // per-iteration handler cannot be represented on the loop node itself.
    // This match fails to compile if the variant gains (or drops) a field.
    let _ = |kind: &radix_hir::HirExpressionKind| match kind {
        radix_hir::HirExpressionKind::For {
            mode,
            coordinates: bindings,
            filum: None,
            binding: index_def,
            binding_name: index_name,
            binding_ty: None,
            iter: source,
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
            mutable: false,
        } => {
            let _: &radix_hir::HirForMode = mode;
            let _: &Vec<(radix_hir::DefId, radix_lexer::Symbol)> = bindings;
            let _: &radix_hir::DefId = index_def;
            let _: &radix_lexer::Symbol = index_name;
            // Carrier-shape pin: the field really is Box<HirExpression>.
            #[allow(clippy::borrowed_box)]
            let _: &Box<radix_hir::HirExpression> = source;
            let _: &radix_hir::HirBlock = body;
        }
        _ => unreachable!("carrier-shape pin only matches Itera"),
    };
}

#[test]
fn arm_failable_call_lowers_to_then_catch_carrier() {
    // Per-arm attachment: `cape` on a `si` then-arm rides `Si.then_catch`,
    // not a wrapping `Handled`.
    let facts = ar2_facts(
        r"
functio f(bivalens bad) → signatus {
    si bad {
        redde 1
    } cape err {
        redde 0
    } secus {
        redde 2
    }
}
",
    );

    assert_eq!(facts.si_then_catch, 1, "then-arm cape must ride then_catch");
    assert_eq!(facts.handled, 0, "si per-arm cape must not wrap in Handled");
}

#[test]
fn ar2_fac_elige_cape_lower_to_handled_whole_construct() {
    // Whole-construct attachment: `fac`/`elige` cape wraps the
    // complete containing construct as one `Handled` node.
    let facts = ar2_facts(
        r#"
functio g(bivalens bad) → signatus {
    fac {
        si bad { iace "x" }
        redde 1
    } cape err { redde 0 }

    elige bad {
        casu verum { redde 1 }
        ceterum { redde 2 }
    } cape err { redde 0 }

    redde 3
}
"#,
    );

    assert_eq!(facts.handled, 2, "fac/elige cape each lower to one Handled");
    assert_eq!(
        facts.handled_wrapping_block, 2,
        "whole-construct handlers wrap non-loop bodies"
    );
    assert_eq!(
        facts.handled_wrapping_itera, 0,
        "no loop is involved in whole-construct handlers"
    );
}

#[test]
fn ar2_guarded_and_range_itera_cape_wrap_the_whole_loop_once() {
    // Per-loop attachment: exactly one trailing `Handled` wraps the whole
    // `itera` expression; the loop itself carries no handler field.
    let facts = ar2_facts(
        r"
functio h(signatus n) → signatus {
    sit signatus total ← 0
    itera ∞ dum n ≻ 0 {
        total ← 1
    } cape err { redde 0 }

    itera ab 0‥4 sit i {
        total ← i
    } cape err { redde 0 }
    redde total
}
",
    );

    assert_eq!(facts.handled, 2, "one Handled per loop cape");
    assert_eq!(facts.handled_wrapping_itera, 2);
    assert_eq!(
        facts.si_then_catch, 0,
        "loop cape never rides Si.then_catch"
    );
}

// ATH-2 (red→green flip of the ATH-1 decline pins): the per-arm and
// whole-construct handlers above now ADMIT when locally resolved — recovery
// arm resolves to the outer type and every throw is caught in-region. The
// keep-out pins (loop cape, unroll scan, method allowlist, unhandled `iace`,
// bare conversion, `optional_null_chain`) below stay green unchanged.

#[test]
fn air_lane_declines_recovery_arm_type_mismatch() {
    // Statement form: the region's normal exit is a number value (redde 1),
    // but the recovery arm exits without a value of that type.
    let handled = air_errors(
        r#"
@ radix lane "air"
functio d(bivalens bad) → signatus {
    fac {
        si bad { iace "x" }
        redde 1
    } cape err { sit signatus z ← 0 }
    redde 2
}
"#,
    );
    expect_air_diagnostic(&handled, DiagnosticId::RecoveryTypeMismatch);

    // Per-arm form: the then arm completes with a number value, so the
    // recovery arm must resolve to the same value type.
    let then_catch = air_errors(
        r#"
@ radix lane "air"
functio e(bivalens bad) → signatus {
    si bad {
        redde 1
    } cape err { sit signatus z ← 0 } secus {
        redde 2
    }
}
"#,
    );
    expect_air_diagnostic(&then_catch, DiagnosticId::RecoveryTypeMismatch);
}

#[test]
fn air_lane_declines_in_catch_rethrow() {
    // A throw from inside the catch arm is a rethrow — Tier 2, fail-closed
    // with its own named cause (never silently treated as a recovered value).
    let errors = air_errors(
        r#"
@ radix lane "air"
functio f(bivalens bad) → signatus ⇥ textus {
    fac {
        si bad { iace "x" }
        redde 1
    } cape err {
        iace "rethrown"
    }
    redde 2
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::RethrowInRecovery);
}

#[test]
fn air_lane_declines_whole_loop_cape_under_loop_spectrum_causes() {
    // Loop keep-out: the containing form's own ruling applies — a cape on
    // guarded/range `itera` declines under the loop-spectrum cause, not as an
    // admitted handler.
    let guarded = air_errors(
        r#"
@ radix lane "air"
functio d(signatus n) → signatus {
    varia signatus total ← 0
    itera ∞ dum n ≻ 0 {
        total ← 1
    } cape err { redde 0 }
    redde total
}
"#,
    );
    expect_air_diagnostic(&guarded, DiagnosticId::ForLoopLoop);

    let itera = air_errors(
        r#"
@ radix lane "air"
functio e(signatus n) → signatus {
    varia signatus total ← 0
    itera ab 0‥4 sit i {
        total ← i
    } cape err { redde 0 }
    redde total
}
"#,
    );
    expect_air_diagnostic(&itera, DiagnosticId::ForLoopLoop);
}

#[test]
fn air_lane_iace_runtime_conversion_and_optional_chain_causes_unchanged() {
    let iace = air_errors(
        r#"
@ radix lane "air"
functio f(signatus x) → signatus ⇥ textus {
    si x ≺ 0 { iace "neg" }
    redde x
}
"#,
    );
    expect_air_diagnostic(&iace, DiagnosticId::Throw);

    let conversio = air_errors(
        r#"
@ radix lane "air"
functio g() → signatus {
    sit signatus v ← 1 ↦ signatus
    redde v
}
"#,
    );
    expect_air_diagnostic(&conversio, DiagnosticId::RuntimeConversion);

    let optional = air_errors(
        r#"
@ radix lane "air"
functio h() → signatus ∪ nihil {
    sit lista<signatus> xs ← [1, 2, 3]
    redde xs?[0]
}
"#,
    );
    expect_air_diagnostic(&optional, DiagnosticId::OptionalNullChain);
}

#[test]
fn air_unroll_scan_rejects_handled_in_iteration_body_impure() {
    // air_unroll fact pin (read-only): the unroll pass runs before
    // air_purity and its itera-body scan rejects `Handled` with causa
    // `impure` (CAUSA_IMPURE) — the decline surfaces as SEM059.itera_loop
    // with that causa, proving the unroll scan fired on the loop body.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio loop_with_handler() → f32 {
    sit f32 total ← 0.0
    itera ab 0‥4 sit i {
        fac {
            iace "boom"
        } cape err {
            redde 0.0
        }
    }
    redde total
}
"#,
    );

    let err = expect_air_diagnostic(&errors, DiagnosticId::ForLoopLoop);
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "causa" && arg.value == "impure"),
        "unrolled-loop body scan must reject Handled with causa impure: {:?}",
        err.args
    );
}

#[test]
fn air_lane_method_call_allowlist_keep_out_unchanged() {
    // air_unroll/allowlist fact pin (read-only): handler work adds no
    // `method_call` allowlist rows — a resolving method on a typed tensor
    // receiver still declines with the stable `method_call` cause. The probe
    // must typecheck (`foobar` would stack the decline on unknown_method,
    // which the purity gate now skips), so it names a real catalog method
    // that stays off the AIR allowlist.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio loss(tf32[2, 2] x) → signatus {
    redde x.longitudo()
}
"#,
    );

    let err = expect_air_diagnostic(&errors, DiagnosticId::MethodCall);
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "method" && arg.value == "longitudo"),
        "method_call decline must name the method: {:?}",
        err.args
    );
}

// ---------------------------------------------------------------------------
// ATH-3 (AIR Tier 0.5): recovery-arm conversion slice. A conversion with an
// inline `⊥` default resolves its failure inside its own expression —
// self-resolved union dataflow, admitted like a locally-resolved handler. A
// conversion without recovery is a boundary throw and keeps the
// `runtime_conversion` decline everywhere in v1 — including inside admitted
// handler regions — with a cause distinct from every handler cause.
// ---------------------------------------------------------------------------

#[test]
fn air_lane_bare_conversio_declines_inside_admitted_handler_region() {
    // OQ-THROW-SOURCE default: a no-recovery conversion stays out in v1 even
    // inside an admitted handler region, despite the base lane routing its
    // failure into the region's ErrorSink::Local channel. The region itself
    // admits; only the conversion declines, under its own named cause.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio in_region(textus s, bivalens bad) → signatus {
    fac {
        si bad { iace "x" }
        sit signatus v ← s ↦ signatus
        redde v
    } cape err { redde 1 }
}
"#,
    );

    expect_air_diagnostic(&errors, DiagnosticId::RuntimeConversion);
    for cause in [
        DiagnosticId::RecoverableHandler,
        DiagnosticId::RecoveryTypeMismatch,
        DiagnosticId::RethrowInRecovery,
    ] {
        assert!(
            !errors.iter().any(|err| err.diagnostic_id == Some(cause)),
            "handler cause {cause:?} must stay distinct from the conversion decline: {errors:?}"
        );
    }
}

#[test]
fn nested_range_clause_reaches_air_purity_checks() {
    let diagnostics = analyze(
        r#"
@ radix lane "air"
functio grid(signatus m, signatus n) → signatus {
    varia signatus total ← 0
    itera ab 0‥m, ab 0‥n sit i, j {
        total ← i
    }
    redde total
}
"#,
    );
    assert!(
        !diagnostics
            .iter()
            .any(|error| error.kind == SemanticErrorKind::LoweringError),
        "nested clauses must reach AIR checks without lowering refusal: {diagnostics:?}"
    );
    assert!(
        diagnostics
            .iter()
            .any(|error| error.kind == SemanticErrorKind::AirPurityViolation),
        "nested clauses must reach AIR checks: {diagnostics:?}"
    );
}

// ---------------------------------------------------------------------------
// design note: `air_purity` runs on HIR whose types are known-unreliable once
// typecheck has failed — the same reason `air_unroll` above it is skipped.
// A wrong decline must not stack on the real type error.
// ---------------------------------------------------------------------------

#[test]
fn suppresses_purity_declines_once_typecheck_has_failed() {
    // `x + flag` fails typecheck (tf32 + bivalens) and leaves the binary
    // expression error-typed, so the `prima` reduction source has no reliable
    // tensor shape. The purity gate must be skipped rather than read that
    // broken type and stack `reducta_first_unbounded_source` on the type
    // error — the same skip `air_unroll` above it already applies.
    let errors = analyze(
        r#"
@ radix lane "air"
functio pick(tf32[2, 2] x, bivalens flag) → fractus ∪ nihil {
    redde reducta via prima ex x + flag sit v { redde v ≻ 0.0 }
}
"#,
    );

    assert!(
        errors
            .iter()
            .any(|err| err.is_error() && err.kind != SemanticErrorKind::AirPurityViolation),
        "probe must carry a real typecheck error: {errors:?}"
    );
    assert!(
        !errors
            .iter()
            .any(|err| err.kind == SemanticErrorKind::AirPurityViolation),
        "purity gate must be skipped once typecheck failed: {errors:?}"
    );
}

// Ruling 25: an AIR-lane integer store must be proven to fit; there is no
// exemption and no store node.

#[test]
fn air_rejects_unproven_integer_store_with_its_own_issue() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio sum(signatus a, signatus b) → signatus {
    redde a + b
}
"#,
    );
    expect_air_diagnostic(&errors, DiagnosticId::AirStoreNotProven);
    expect_air_diagnostic(&errors, DiagnosticId::AirIntegerRangeUnproven);
    assert!(
        !errors.iter().any(
            |err| err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::RuntimeConversion)
        ),
        "an implicit store is not a runtime_conversion decline: {errors:?}"
    );
}

#[test]
fn air_rejects_narrowing_store_that_needs_a_check() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio narrow(i16 a, i16 b) → u8 {
    redde a - b
}
"#,
    );
    expect_air_diagnostic(&errors, DiagnosticId::AirStoreNotProven);
}

// air2: range facts that hold on every path prove bounded index arithmetic.

fn has_air_diagnostic(errors: &[crate::SemanticError], expected: DiagnosticId) -> bool {
    errors.iter().any(|err| err.diagnostic_id == Some(expected))
}

#[test]
fn air_admits_apud_coordinate_arithmetic_proven_by_tensor_dims() {
    // `iace` in the body is an unrelated keep-out; the range facts must not add
    // a range, store or loop-unroll decline.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio pick(tensor<f32, [4, 4]> x) → tensor<f32, [4, 4]> ⇥ textus {
    varia tensor<f32, [4, 4]> acc ← copy x
    itera ex x apud [i, j] sit cell {
        sit signatus idx ← i * 2 + j
        si idx ≻ 20 { iace "upper" }
        acc ← acc + x
    }
    redde acc
}
"#,
    );
    for expected in [
        DiagnosticId::AirIntegerRangeUnproven,
        DiagnosticId::AirStoreNotProven,
        DiagnosticId::ForLoopLoop,
    ] {
        assert!(
            !has_air_diagnostic(&errors, expected),
            "{expected:?}: {errors:?}"
        );
    }
}

#[test]
fn air_rejects_index_arithmetic_over_unbounded_operands() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio pick(signatus a, signatus b) → signatus {
    sit signatus idx ← a * 2 + b
    redde idx
}
"#,
    );
    expect_air_diagnostic(&errors, DiagnosticId::AirIntegerRangeUnproven);
}

#[test]
fn air_rejects_apud_arithmetic_over_symbolic_tensor_dims() {
    // A non-constant dimension gives no range fact: the coordinate stays
    // `numerus` and its arithmetic is unproven.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio pick(signatus n, signatus m) → signatus {
    itera ab 0‥n sit i {
        sit signatus k ← i * 2 + m
    }
    redde 0
}
"#,
    );
    assert!(
        has_air_diagnostic(&errors, DiagnosticId::AirIntegerRangeUnproven)
            || has_air_diagnostic(&errors, DiagnosticId::ForLoopLoop),
        "{errors:?}"
    );
}

#[test]
fn air_rejects_arithmetic_over_declared_numerus_binding_even_if_initializer_is_bounded() {
    // A declared `numerus` slot has the whole i64 range (ruling 12): no fact
    // survives the annotation.
    let errors = air_errors(
        r#"
@ radix lane "air"
functio pick(tensor<f32, [2, 2]> x) → tensor<f32, [2, 2]> {
    varia tensor<f32, [2, 2]> acc ← copy x
    itera ab 0‥16 sit i {
        sit signatus k ← i * 2 + 1
        sit signatus m ← k * k
        acc ← acc + x
    }
    redde acc
}
"#,
    );
    // The unproven store inside the loop body makes the unroll decline it.
    assert!(
        has_air_diagnostic(&errors, DiagnosticId::ForLoopLoop)
            || has_air_diagnostic(&errors, DiagnosticId::AirIntegerRangeUnproven),
        "{errors:?}"
    );
}

// ---------------------------------------------------------------------------
// `reducta via prima`: the first reduction admits on the AIR lane over a
// statically bounded source; every other reduction stays outside the subset.
// ---------------------------------------------------------------------------

/// A tensor whose extent is a runtime value cannot be written in a signature,
/// and a generic template is not an executable AIR body, so the unbounded
/// gate is proven on the classifier it calls.
#[test]
fn first_source_bound_classifier_declines_a_non_literal_extent() {
    use radix_hir::{HirExpression, HirExpressionKind, HirId};
    use radix_types::{IndexExpr, Primitive, TypeTable};

    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let literal = types.intern_index(IndexExpr::Literal(4));
    let bounded = types.tensor_with_shape(element, literal);
    let parameter = types.intern_index(IndexExpr::Param(radix_lexer::Symbol(0)));
    let unbounded = types.tensor_with_shape(element, parameter);
    let source = |ty| HirExpression {
        id: HirId(0),
        kind: HirExpressionKind::Empty,
        ty: Some(ty),
        span: radix_lexer::Span::new(0, 1),
    };
    assert!(super::air_unroll::first_source_is_bounded(
        &source(bounded),
        &types
    ));
    assert!(!super::air_unroll::first_source_is_bounded(
        &source(unbounded),
        &types
    ));
    assert!(!super::air_unroll::first_source_is_bounded(
        &source(element),
        &types
    ));
}

#[test]
fn other_reductions_stay_outside_the_air_subset() {
    let errors = air_errors(
        r#"
@ radix lane "air"
functio total(tf32[4] x) → fractus {
    redde reducta via summa ex x
}
"#,
    );
    expect_air_diagnostic(&errors, DiagnosticId::ReductionExpressionUnsupported);
}

fn imported_air_test_interface(mark_air: bool) -> crate::file_interface::FileInterface {
    use crate::SemanticParamMode;
    use crate::file_interface::{
        FileExport, FileExportKind, FileInterface, InterfaceCallable, InterfaceParam,
        InterfaceTypeSnapshot,
    };
    use radix_types::Primitive;

    let f32_snap = InterfaceTypeSnapshot::Primitive(Primitive::Float);
    let mut interface = FileInterface::new();
    interface.insert(FileExport {
        name: "act".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![InterfaceParam {
                ty: f32_snap.clone(),
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
                axis: false,
                has_default: false,
            }],
            ret: Box::new(f32_snap.clone()),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: false,
            is_static: false,
            eligibility: None,
            device: None,
        }),
    });
    interface.insert(FileExport {
        name: "comb".to_owned(),
        kind: FileExportKind::Function(InterfaceCallable {
            mutates_receiver: Some(false),
            type_params: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            params: vec![
                InterfaceParam {
                    ty: f32_snap.clone(),
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
                InterfaceParam {
                    ty: f32_snap.clone(),
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                    axis: false,
                    has_default: false,
                },
            ],
            ret: Box::new(f32_snap),
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: false,
            is_static: false,
            eligibility: None,
            device: None,
        }),
    });
    if mark_air {
        interface.air_callables.insert("act".to_owned());
        interface.air_callables.insert("comb".to_owned());
    }
    interface
}

fn run_air_with_import_interface(source: &str, mark_air: bool) -> Vec<SemanticError> {
    use crate::passes::visibility_annotation::VisibilityTier;
    use std::collections::BTreeMap;

    let interface = imported_air_test_interface(mark_air);
    let mut config = PassConfig::for_target(Target::MirClif);
    let exports = BTreeMap::from([
        ("act".to_owned(), VisibilityTier::Public),
        ("comb".to_owned(), VisibilityTier::Public),
    ]);
    config.namespace_exports = BTreeMap::from([
        ("nn".to_owned(), exports.clone()),
        ("./nn".to_owned(), exports),
    ]);
    config.file_interfaces = BTreeMap::from([
        ("nn".to_owned(), interface.clone()),
        ("./nn".to_owned(), interface),
    ]);
    let analyzed = crate::test_support::analyze_source_with_config_la(source, config);
    assert_no_typecheck_error(&analyzed.diagnostics);
    analyzed
        .diagnostics
        .iter()
        .filter(|err| !matches!(err.kind, SemanticErrorKind::Warning(_)) && !is_post_air_only(err))
        .cloned()
        .collect()
}

#[test]
fn air_lane_admits_imported_air_callable_via_namespace_selective_and_combine() {
    let errors = run_air_with_import_interface(
        r#"
importa ex "./nn" * ut nn
importa ex "./nn" sit { act, comb }

@ radix lane "air"
functio loss(tf32[2, 2] x, fractus a) → fractus {
    sit fractus y ← nn.act(a) + act(a)
    redde x.reducta(comb, y)
}
"#,
        true,
    );
    assert!(errors.is_empty(), "unexpected AIR errors: {errors:?}");
}

#[test]
fn air_lane_declines_imported_non_air_callable_via_namespace_and_selective() {
    let errors = run_air_with_import_interface(
        r#"
importa ex "./nn" * ut nn
importa ex "./nn" sit { act }

@ radix lane "air"
functio loss(fractus a) → fractus {
    redde nn.act(a) + act(a)
}
"#,
        false,
    );
    expect_air_diagnostic(&errors, DiagnosticId::NotAirCall);
    let non_air_count = errors
        .iter()
        .filter(|err| {
            err.kind == SemanticErrorKind::AirPurityViolation
                && err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::NotAirCall)
        })
        .count();
    assert_eq!(non_air_count, 2, "expected both calls rejected: {errors:?}");
}

#[test]
fn air_attention_does_not_admit_list_receiver() {
    let errors = analyze(
        r#"
@ radix lane "air"
functio invalid(lista<fractus> x) → lista<fractus> {
    redde x.attention<via causal>(x, x, 0.5)
}
"#,
    );
    assert!(
        errors
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::UnknownMethod)),
        "{errors:?}"
    );
}

#[test]
fn air_concat_checks_each_peer_and_rejects_other_namespace_methods() {
    let pure = air_errors(
        r#"
importa ex "norma:tensor" sit tensors
@ radix lane "air"
functio good(tf32[2] x) → tf32[4] {
    redde tensors.concat(axis 0, [x, x])
}
incipit { }
"#,
    );
    assert!(pure.is_empty(), "{pure:?}");
    let errors = air_errors(
        r#"
importa ex "norma:tensor" sit tensors
functio impure(tf32[2] x) → tf32[2] { redde x }
@ radix lane "air"
functio bad(tf32[2] x) → tf32[4] {
    redde tensors.concat(axis 0, [x, impure(x)])
}
@ radix lane "air"
functio other() → tf32[2] {
    redde tensors.creata<tf32[2]>(0.0)
}
incipit { }
"#,
    );
    let count = errors
        .iter()
        .filter(|error| error.diagnostic_id == Some(DiagnosticId::NotAirCall))
        .count();
    assert_eq!(count, 2, "{errors:?}");
}
