#![cfg(feature = "private-tests")]
//! Coverage for definite-assignment diagnostics.
//!
//! These tests prove that the pass rejects reads of uninitialized bindings,
//! enforces single-assignment for immutable (`fixum`/`sit`) deferred-init
//! bindings, and tracks initialization across branches (3a conservative
//! precision). Reassignment rules for `varia` and parameter modes are also
//! locked.

use crate::test_support::args_have_no_legacy_message;
use crate::{SemanticError, SemanticErrorKind};
use radix_diagnostics::DiagnosticId;

trait DefiniteAssignmentDiagnostic {
    fn has_kind_id(&self, kind: SemanticErrorKind, expected: DiagnosticId) -> bool;
    fn assert_boundary(&self);
}

impl DefiniteAssignmentDiagnostic for SemanticError {
    fn has_kind_id(&self, kind: SemanticErrorKind, expected: DiagnosticId) -> bool {
        self.kind == kind && self.diagnostic_id == Some(expected)
    }

    fn assert_boundary(&self) {
        assert!(
            args_have_no_legacy_message(&self.args),
            "migrated diagnostic should not choose prose at emit site"
        );
    }
}

fn expect_structured_error<'a, T: DefiniteAssignmentDiagnostic>(
    errors: &'a [T],
    kind: SemanticErrorKind,
    expected: DiagnosticId,
) -> &'a T {
    let err = errors
        .iter()
        .find(|err| err.has_kind_id(kind, expected))
        .expect("structured definite-assignment diagnostic");
    err.assert_boundary();
    err
}

#[test]
fn rejects_read_of_uninitialized_local() {
    let result = crate::test_support::analyze_source_la(
        r"
incipit {
    sit signatus value
    nota value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected uninitialized local read to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn allows_read_after_assignment() {
    let result = crate::test_support::analyze_source_la(
        r"
incipit {
    varia signatus value
    value ← 1
    nota value
}
",
    );
    assert!(result.is_ok());
}

#[test]
fn allows_sponte_parameter_read_without_body_assignment() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(signatus ∪ nihil value vel nulla) → signatus ∪ nihil {
    redde value
}
",
    );
    assert!(result.is_ok());
}

#[test]
fn rejects_read_before_assignment_in_branch() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens cond) → signatus {
    sit signatus value
    si cond {
        nota value
        value ← 1
    }
    redde 0
}
",
    );

    assert!(!result.is_ok(), "expected uninitialized read inside branch");
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_read_after_conditional_assignment() {
    // TARGET: a binding assigned on only one branch must not read as initialized
    // after the join. This is the soundness case 3a previously missed.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens cond) → signatus {
    varia signatus value
    si cond { value ← 1 }
    redde value
}
",
    );

    assert!(
        !result.is_ok(),
        "expected uninitialized read after conditional assignment"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn accepts_initialized_on_all_paths() {
    // TARGET: a binding assigned on both the then and else branches reads as
    // initialized after the join.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens cond) → signatus {
    varia signatus value
    si cond { value ← 1 } secus { value ← 2 }
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected read after all-paths assignment to pass: {errors:?}");
    }
}

#[test]
fn rejects_read_after_partial_discerne_assignment() {
    // EDGE: only one discerne arm assigns the binding; the join must degrade.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens flag) → signatus {
    varia signatus value
    discerne flag {
        casu verum { value ← 10 }
        casu falsum { tacet }
    }
    redde value
}
",
    );

    assert!(
        !result.is_ok(),
        "expected uninitialized read after partial discerne assignment"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn driver_accepts_initialized_local_with_initializer() {
    let result = crate::test_support::analyze_source_la(r"incipit { sit signatus n ← 1 nota n }");
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected initialized local to pass definite assignment: {errors:?}");
    }
}

#[test]
fn accepts_fixum_late_init_single_assignment() {
    // TARGET: `fixum` without an initializer may be assigned exactly once later,
    // then read. This is the deferred-init shape, unified with normal `fixum`.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens cond) → signatus {
    sit signatus value
    si cond { value ← 1 } secus { value ← 2 }
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected fixum late-init with single assignment to pass: {errors:?}");
    }
}

#[test]
fn rejects_second_assignment_to_fixum_with_initializer() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit signatus value ← 1
    value ← 2
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected second assignment to fixum to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn rejects_second_assignment_to_fixum_late_init() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit signatus value
    value ← 1
    value ← 2
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected second late assignment to fixum to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn accepts_varia_reassignment() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    varia signatus value ← 1
    value ← 2
    value ← 3
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected varia reassignment to pass: {errors:?}");
    }
}

#[test]
fn accepts_repoint_of_bare_parameter() {
    // A bare parameter is `ref` by default: the callee may re-point the name.
    // A write through it stays refused (see `rejects_field_write_through_bare_parameter`).
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(signatus value) → signatus {
    value ← 2
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected re-point of a bare parameter to pass: {errors:?}");
    }
}

#[test]
fn rejects_field_write_through_bare_parameter() {
    let result = crate::test_support::analyze_source_la(
        r"
genus Punctum { varia signatus x }
functio pick(Punctum p) → signatus {
    p.x ← 2
    redde p.x
}
",
    );
    assert!(
        !result.is_ok(),
        "expected a write through a bare parameter to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::AssignToImmutableBorrow,
        DiagnosticId::AssignToFromParameter,
    );
}

#[test]
fn accepts_in_parameter_reassignment() {
    // EDGE: `in` parameters are mutable (they lower to Rust `mut` bindings) and
    // may be reassigned freely, unlike owned/de/ex parameters.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(varia signatus value) → signatus {
    value ← value * 2
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected `in` parameter reassignment to pass: {errors:?}");
    }
}

#[test]
fn accepts_sit_deferred_init_single_assignment() {
    // TARGET: `sit x` (≡ `fixum _ x`) is the inferred deferred immutable. It may
    // be assigned exactly once later, then read.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens cond) → signatus {
    sit _ value
    si cond { value ← 1 } secus { value ← 2 }
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected sit deferred-init with single assignment to pass: {errors:?}");
    }
}

#[test]
fn rejects_second_assignment_to_sit_deferred_init() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit _ value
    value ← 1
    value ← 2
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected second assignment to sit deferred binding to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn rejects_read_before_fixum_late_init_assignment() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit signatus value
    nota value
    value ← 1
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected read before fixum late-init assignment to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_read_before_sit_deferred_init_assignment() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit _ value
    nota value
    value ← 1
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected read before sit deferred-init assignment to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_fixum_late_init_after_partial_branch_assignment() {
    // EDGE: fixum deferred init must be assigned on all paths before read.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens cond) → signatus {
    sit signatus value
    si cond { value ← 1 }
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected fixum late-init read after partial branch assignment to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_sit_deferred_init_after_partial_branch_assignment() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens cond) → signatus {
    sit _ value
    si cond { value ← 1 }
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected sit deferred-init read after partial branch assignment to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_second_assignment_to_sit_with_initializer() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit _ value ← 1
    value ← 2
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected second assignment to sit with initializer to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn rejects_postfix_increment_before_fixum_late_init() {
    // EDGE: postfix increment reads the binding first; deferred slots reject
    // that read before their single plain assignment.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit signatus total
    total ↑
    redde total
}
",
    );
    assert!(
        !result.is_ok(),
        "expected postfix increment before fixum late-init to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_second_postfix_increment_to_fixum_late_init() {
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit signatus total
    total ← 1
    total ↑
    redde total
}
",
    );
    assert!(
        !result.is_ok(),
        "expected second postfix increment to fixum late-init to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn accepts_fixum_late_init_assigned_inside_unbounded_iteration() {
    // EDGE: path-insensitive 3a treats an unbounded iteration body as having run once, so a
    // deferred fixum assigned inside the loop reads as initialized afterward.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick() → signatus {
    sit signatus value
    itera ∞ { value ← 1 }
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected fixum late-init assigned in iteration to pass 3a: {errors:?}");
    }
}

#[test]
fn driver_accepts_fixum_and_sit_deferred_init_in_incipit() {
    let result = crate::test_support::analyze_source_la(
        r"
incipit {
    sit signatus typed
    sit _ inferred
    typed ← 7
    inferred ← 8
    nota typed
    nota inferred
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected incipit deferred fixum/sit bindings to pass: {errors:?}");
    }
}

#[test]
fn rejects_read_after_nested_branch_partial_init() {
    // EDGE: nested branches where only the inner si assigns the binding.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens outer, bivalens inner) → signatus {
    sit signatus value
    si outer {
        si inner { value ← 1 }
    }
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected read after nested branch partial init to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn accepts_nested_all_paths_init() {
    // EDGE: nested branches with init on all paths.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens outer, bivalens inner) → signatus {
    varia signatus value
    si outer {
        si inner { value ← 1 } secus { value ← 2 }
    } secus { value ← 3 }
    redde value
}
",
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected nested all-paths init to pass: {errors:?}");
    }
}

// ── F-019: one-sided assigns across branch joins ──

#[test]
fn rejects_fixum_late_init_after_si_sin_partial_assignment() {
    // F-019 EDGE: fixum assigned in `si` branch only, not in `sin`;
    // the join must degrade to MaybeAssigned and reject the read.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens c1, bivalens c2) → signatus {
    sit signatus value
    si c1 { value ← 1 } sin c2 { tacet }
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected fixum read after si/sin partial assignment to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_fixum_late_init_after_sin_only_assignment() {
    // F-019 EDGE: fixum assigned only in `sin` branch, not in `si`;
    // the outer join must degrade to MaybeAssigned.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens c1, bivalens c2) → signatus {
    sit signatus value
    si c1 { tacet } sin c2 { value ← 1 }
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected fixum read after sin-only assignment to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_fixum_late_init_after_custodi_partial_assignment() {
    // F-019 EDGE: custodi guard section with one clause assigning and
    // another skipping; the sequential merge must degrade to MaybeAssigned.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens c1, bivalens c2) → signatus {
    sit signatus value
    custodi {
        si c1 ergo value ← 1
        si c2 ergo tacet
    }
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected fixum read after custodi partial assignment to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn rejects_varia_after_custodi_one_sided_assign() {
    // F-019 EDGE: varia declared without init, assigned in one custodi
    // clause only; the sequential merge must degrade.
    let result = crate::test_support::analyze_source_la(
        r"
functio pick(bivalens c1, bivalens c2) → signatus {
    varia signatus value
    custodi {
        si c1 ergo value ← 1
        si c2 ergo tacet
    }
    redde value
}
",
    );
    assert!(
        !result.is_ok(),
        "expected varia read after custodi one-sided assign to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn discerne_pattern_join_accepts_all_arms_initialized() {
    // F-019 regression: discerne arms with pattern bindings must not
    // introduce false positives — the fact that pattern bindings become
    // MaybeAssigned inside the join must not block reads of pre-existing
    // variables that are initialized on every arm.
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → bivalens {
    sit _ value
    value ← verum
    discerne value {
        casu verum { nota "a" }
        casu falsum { nota "b" }
        ceterum { nota "c" }
    }
    redde value
}
"#,
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected discerne with pre-initialized value to pass: {errors:?}");
    }
}

// ---- CDA-U5: `↤` stores through definite-assignment like `←` ----

#[test]
fn accepts_conversio_assign_single_fixum_late_init() {
    // NO-BYPASS (positive side): `↤` is a store, so a `fixum` deferred local
    // may receive its single value through `↤` exactly as through `←`.
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus ⇥ textus {
    sit signatus value
    value ↤ "7"
    redde value
}
"#,
    );
    if result.is_err() {
        let errors = result.diagnostics.clone();
        panic!("expected single conversio-assign to fixum to pass: {errors:?}");
    }
}

#[test]
fn rejects_conversio_assign_second_assignment_to_fixum() {
    // NO-BYPASS: a second store through `↤` is a second assignment to a
    // write-once binding, matching the ordinary-assignment rule.
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus {
    sit signatus value ← 1
    value ↤ "2"
    redde value
}
"#,
    );
    assert!(
        !result.is_ok(),
        "expected conversio-assign second assignment to fixum to be rejected"
    );
    let errors = result.diagnostics.clone();
    expect_structured_error(
        &errors,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

// ---- U5dccc092: `let`/`mut` loop binders are write-once ----
//
// A loop binder declared without `varia`/`mut` is a fixed (`sit`) name: it is
// written once per iteration by the loop itself, so a store through it is a
// second assignment and must be rejected. A `varia`/`mut` binder stays
// writable (it owns a mutable copy of the element).

#[test]
fn let_loop_binder_field_store_is_rejected() {
    crate::test_support::assert_rejects_with_id_la(
        r"
genus P { varia signatus x = 0 }
functio f(lista<P> ps) {
    itera ex ps sit q { q.x ← 7 }
}
",
        radix_diagnostics::DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn mut_loop_binder_field_store_stays_accepted() {
    crate::test_support::assert_accepts_la(
        r"
genus P { varia signatus x = 0 }
functio f(lista<P> ps) {
    itera ex ps varia q { q.x ← 7 }
}
",
    );
}

#[test]
fn let_loop_binder_rebind_is_rejected() {
    crate::test_support::assert_rejects_with_id_la(
        r"
functio f(lista<signatus> xs) {
    itera ex xs sit x { x ← x + 1 }
}
",
        radix_diagnostics::DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn let_lockstep_binder_store_is_rejected() {
    crate::test_support::assert_rejects_with_id_la(
        r"
functio f(lista<signatus> xs, lista<signatus> ys) {
    itera ex xs cum ys sit a cum b { a ← 1 }
}
",
        radix_diagnostics::DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn handled_assignment_exit_and_fallthrough() {
    let accepted = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus ⇥ textus {
    sit signatus value
    fac {
        value ← 1
    } cape err {
        iace "bad"
    }
    redde value
}
"#,
    );
    assert!(accepted.is_ok(), "{:?}", accepted.diagnostics);
    let rejected = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus {
    varia signatus value
    fac {
        value ← 1
    } cape err {
        nota err
    }
    redde value
}
"#,
    );
    expect_structured_error(
        &rejected.diagnostics,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn handled_assignment_catch_reads_incoming_state() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus {
    varia signatus value
    fac {
        value ← 1
    } cape err {
        nota value
        redde 0
    }
    redde value
}
"#,
    );
    expect_structured_error(
        &result.diagnostics,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn handled_assignment_conditional_catch_and_then_catch() {
    let rejected = crate::test_support::analyze_source_la(
        r#"
functio pick(bivalens cond) → signatus {
    varia signatus value
    si cond {
        value ← 1
    } cape err {
        nota err
    } secus {
        value ← 2
    }
    redde value
}
"#,
    );
    expect_structured_error(
        &rejected.diagnostics,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
    let accepted = crate::test_support::analyze_source_la(
        r#"
functio pick(bivalens cond) → signatus {
    varia signatus value
    si cond {
        value ← 1
    } cape err {
        redde 0
    } secus {
        value ← 2
    }
    redde value
}
"#,
    );
    assert!(accepted.is_ok(), "{:?}", accepted.diagnostics);
}

#[test]
fn handled_assignment_loop_jumps_and_partial_exit() {
    let accepted = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus {
    itera ∞ {
        varia signatus x
        fac { x ← 1 } cape err { perge }
        nota x
        varia signatus y
        fac { y ← 2 } cape err { rumpe }
        redde y
    }
    redde 0
}
"#,
    );
    assert!(accepted.is_ok(), "{:?}", accepted.diagnostics);
    let rejected = crate::test_support::analyze_source_la(
        r#"
functio pick(bivalens cond) → signatus {
    varia signatus value
    fac { value ← 1 } cape err {
        si cond { redde 0 }
    }
    redde value
}
"#,
    );
    expect_structured_error(
        &rejected.diagnostics,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn handled_assignment_both_fallthrough_paths_assign_mutable() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus {
    varia signatus value
    fac { value ← 1 } cape err { value ← 2 }
    redde value
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn handled_assignment_exhaustive_handler_exits() {
    let accepted = crate::test_support::analyze_source_la(
        r#"
functio pick(bivalens cond) → signatus {
    sit signatus value
    fac { value ← 1 } cape err {
        discerne cond {
            casu verum { redde 0 }
            casu falsum { redde 2 }
        }
    }
    redde value
}
"#,
    );
    assert!(accepted.is_ok(), "{:?}", accepted.diagnostics);
    let rejected = crate::test_support::analyze_source_la(
        r#"
functio pick(bivalens cond) → signatus {
    varia signatus value
    fac { value ← 1 } cape err {
        discerne cond {
            casu verum { redde 0 }
            casu falsum { tacet }
        }
    }
    redde value
}
"#,
    );
    expect_structured_error(
        &rejected.diagnostics,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn handled_assignment_panic_and_diverging_loop() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus {
    sit signatus x
    fac { x ← 1 } cape err { mori "bad" }
    sit signatus y
    fac { y ← 2 } cape err { itera ∞ { tacet } }
    redde x + y
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn handled_assignment_return_paths() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus ⇥ textus {
    fac { redde 1 } cape err { iace "bad" }
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn handled_assignment_rejects_possible_immutable_second_write() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick() → signatus {
    sit signatus value
    fac { value ← 1 } cape err { value ← 2 }
    redde value
}
"#,
    );
    expect_structured_error(
        &result.diagnostics,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn handled_assignment_loop_with_break_falls_through() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick(bivalens cond) → signatus {
    varia signatus value
    fac { value ← 1 } cape err {
        itera ∞ { si cond { rumpe } }
    }
    redde value
}
"#,
    );
    expect_structured_error(
        &result.diagnostics,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn handled_assignment_guarded_unbounded_loop_may_fall_through() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio pick(bivalens cond) → signatus {
    varia signatus value
    fac { value ← 1 } cape err {
        itera ∞ dum cond { tacet }
    }
    redde value
}
"#,
    );
    expect_structured_error(
        &result.diagnostics,
        SemanticErrorKind::UseBeforeInit,
        DiagnosticId::PossiblyUninitialized,
    );
}

#[test]
fn failable_promise_unbounded_iteration_has_no_zero_trip_exit() {
    let case = include_str!(
        "../../../../corpus/behavior/typecheck/accepts-failable-promise-infinite-loop/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let result = crate::test_support::analyze_source_la(source);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

#[test]
fn failable_promise_guarded_iteration_retains_zero_trip_diagnostic() {
    let case = include_str!(
        "../../../../corpus/behavior/typecheck/rejects-failable-promise-zero-trip/main.fab"
    );
    let source = case.split_once("+++ faber\n").unwrap().1;
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailablePromiseDropped)),
        "{:?}",
        result.diagnostics
    );
}

/// English `MirClif` configuration, matching the corpus case's declared locale and lane.
fn mir_clif_english() -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    config
}

/// A `copy`-initialized `mut` binding is mutable, so its element store is not a second write.
#[test]
fn copy_initialized_mutable_binding_accepts_element_store() {
    let corpus =
        include_str!("../../../../corpus/behavior/bounded-value/copy-independence/main.fab");
    let (source, declared_stdout) = corpus
        .split_once("+++ faber\n")
        .expect("corpus faber section")
        .1
        .split_once("\n+++ text stdout\n")
        .expect("corpus stdout section");
    let result = crate::test_support::analyze_source_with_config(source, mir_clif_english());
    assert!(
        result.is_ok(),
        "copy-initialized mut binding refused: {:?}",
        result.diagnostics
    );
    assert_eq!(
        declared_stdout, "1\n9\n",
        "the corpus stdout oracle pins the copied binding's independence"
    );
}

/// The refusal control: the same store through a genuinely immutable copied binding raises
/// `ImmutableSecondAssignment`.
#[test]
fn copy_initialized_immutable_binding_rejects_element_store() {
    let result = crate::test_support::analyze_source_with_config(
        r"
main {
    let list<signed, size 4> a ← [1, 2, 3, 4]
    let list<signed, size 4> b ← copy a
    b[0] ← 9
    print b[0]
}
",
        mir_clif_english(),
    );
    assert!(
        !result.is_ok(),
        "expected immutable copied binding store to be rejected"
    );
    expect_structured_error(
        &result.diagnostics,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

/// The copy-initialized `mut` binding stays mutable through a nested block, so the element store
/// is accepted there as well.
#[test]
fn copy_initialized_mutable_binding_accepts_nested_element_store() {
    let result = crate::test_support::analyze_source_with_config(
        r"
main {
    mut list<signed, size 4> a ← [1, 2, 3, 4]
    mut list<signed, size 4> b ← copy a
    if true {
        b[0] ← 9
    }
    print b[0]
}
",
        mir_clif_english(),
    );
    assert!(
        result.is_ok(),
        "nested element store refused: {:?}",
        result.diagnostics
    );
}

/// The neighbouring refusal: a whole rebind of a genuinely immutable copied binding is also a
/// second write, so it raises the same `ImmutableSecondAssignment` as an element store.
#[test]
fn copy_initialized_immutable_binding_rejects_whole_rebind() {
    let result = crate::test_support::analyze_source_with_config(
        r"
main {
    let list<signed, size 4> a ← [1, 2, 3, 4]
    let list<signed, size 4> b ← copy a
    b ← [5, 6, 7, 8]
    print b[0]
}
",
        mir_clif_english(),
    );
    assert!(
        !result.is_ok(),
        "expected immutable copied binding rebind to be rejected"
    );
    expect_structured_error(
        &result.diagnostics,
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::ImmutableSecondAssignment,
    );
}

#[test]
fn never_call_branch_needs_initialization_only_after_recovery() {
    for (handler, rejected) in [("", false), ("cape err { nota err }", true)] {
        let source = format!(
            "functio fail() → numquam ⇥ textus {{ iace \"stop\" }}
             functio choose(bivalens cond) → signatus ⇥ textus {{
                 sit signatus value
                 si cond {{ fail() }} {handler} secus {{ value ← 1 }}
                 redde value
             }}",
        );
        let result = crate::test_support::analyze_source_la(&source);
        if rejected {
            expect_structured_error(
                &result.diagnostics,
                SemanticErrorKind::UseBeforeInit,
                DiagnosticId::PossiblyUninitialized,
            );
        } else {
            assert!(result.is_ok(), "{:?}", result.diagnostics);
        }
    }
}
