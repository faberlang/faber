//! A diverging guard narrows the optional for the rest of the enclosing block
//!: `si x est nihil { <leave> }` leaves `x` non-null afterwards
//! whether the guard leaves by `redde`, `iace`, `perge` or `rumpe`. A guard
//! that can fall through must not narrow.
//!
//! Fixtures use the latin spellings; the unit-test harness compiles bare
//! source without the en-locale lex pack.

use crate::test_support;

fn loop_with_guard(guard: &str) -> String {
    format!(
        "functio f(lista<textus ∪ nihil> xs) → numerus {{\n    varia numerus total ← 0\n    itera ex xs sit x {{\n        {guard}\n        total ← total + x.longitudo()\n    }}\n    redde total\n}}"
    )
}

#[test]
fn continue_guard_narrows_loop_local() {
    test_support::assert_accepts_la(&loop_with_guard("si x est nihil { perge }"));
}

#[test]
fn break_guard_narrows_loop_local() {
    test_support::assert_accepts_la(&loop_with_guard("si x est nihil { rumpe }"));
}

#[test]
fn diverging_else_of_negated_test_narrows_the_rest() {
    // `x non est nihil { .. } secus { perge }`: the else edge leaves, so the
    // fallthrough carries the narrowed edge only.
    test_support::assert_accepts_la(&loop_with_guard(
        "si x non est nihil { total ← total + 1 } secus { perge }",
    ));
}

#[test]
fn continue_guard_narrows_null_equality_form() {
    test_support::assert_accepts_la(&loop_with_guard("si x ≡ nulla { perge }"));
}

#[test]
fn continue_guard_narrows_negated_null_equality_form() {
    test_support::assert_accepts_la(&loop_with_guard(
        "si x ≢ nulla { total ← total + 1 } secus { perge }",
    ));
}

#[test]
fn null_equality_guard_narrows_with_literal_on_the_left() {
    test_support::assert_accepts_la(&loop_with_guard("si nulla ≡ x { perge }"));
}

#[test]
fn non_diverging_loop_guard_does_not_narrow() {
    test_support::assert_rejects_with_id_la(
        &loop_with_guard("si x est nihil { total ← total + 1 }"),
        radix_diagnostics::DiagnosticId::OptionalReceiverRequiresChain,
    );
}

#[test]
fn conditionally_diverging_loop_guard_does_not_narrow() {
    test_support::assert_rejects_with_id_la(
        &loop_with_guard("si x est nihil { si total ≻ 3 { perge } }"),
        radix_diagnostics::DiagnosticId::OptionalReceiverRequiresChain,
    );
}
