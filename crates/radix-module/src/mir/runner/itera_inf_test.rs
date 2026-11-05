//! inf track U9: `itera ab` ranges with `inf` bounds on the MIR runner.
//!
//! An `inf` endpoint makes the binder (and the step) `inf` (rulings 35/43):
//! the walk runs exact past the 64-bit range, mixed bounds (an untyped
//! literal or a bounded integer against an `inf`) join to `inf`, and bounded
//! bounds keep their existing shapes.

use super::{BufferHost, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};

const U64_MAX_MINUS_1: &str = "18446744073709551614";

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirRust))
}

fn run_lines(name: &str, body: &str) -> Vec<String> {
    let source = format!("+++\nlocale = \"en\"\n+++\nmain {{\n{body}\n}}\n");
    let mut host = BufferHost::default();
    run_source(&session(), name, &source, &mut host)
        .unwrap_or_else(|error| panic!("{name} should run on the MIR runner: {error:?}"));
    host.stdout_lines
}

fn issues(name: &str, body: &str) -> Vec<String> {
    let source = format!("+++\nlocale = \"en\"\n+++\nmain {{\n{body}\n}}\n");
    let mut host = BufferHost::default();
    match run_source(&session(), name, &source, &mut host) {
        Ok(()) => Vec::new(),
        Err(super::RunSourceError::Frontend(diagnostics)) => diagnostics
            .iter()
            .filter(|diag| diag.is_error())
            .filter_map(|diag| diag.issue().map(str::to_owned))
            .collect(),
        Err(other) => panic!("{name}: unexpected failure {other:?}"),
    }
}

#[test]
fn the_binder_is_inf_so_the_walk_crosses_the_u64_boundary_exactly() {
    let body = format!(
        "let inf lo ← {U64_MAX_MINUS_1}\nlet inf hi ← 18446744073709551618\n\
         for range lo‥hi let m {{\nprint m + m\n}}"
    );
    let lines = run_lines("itera-inf-beyond-u64.fab", &body);
    assert_eq!(
        lines,
        [
            "36893488147419103228",
            "36893488147419103230",
            "36893488147419103232",
            "36893488147419103234",
        ]
    );
}

#[test]
fn a_descending_walk_and_a_stepped_inclusive_walk_cross_the_boundary() {
    let body = format!(
        "let inf lo ← {U64_MAX_MINUS_1}\nlet inf hi ← 18446744073709551618\n\
         for range hi‥lo let d {{\nprint d\n}}\n\
         for range lo…hi step 3 let s {{\nprint s\n}}"
    );
    let lines = run_lines("itera-inf-boundary-directions.fab", &body);
    assert_eq!(
        lines,
        [
            "18446744073709551618",
            "18446744073709551617",
            "18446744073709551616",
            "18446744073709551615",
            "18446744073709551614",
            "18446744073709551617",
        ]
    );
}

#[test]
fn a_bounded_range_binder_stays_bounded() {
    // Bounded bounds are unchanged: the binder is a plain bounded integer, so
    // it stores into an `int` slot without a narrowing...
    assert!(
        issues(
            "itera-bounded-binder.fab",
            "let int n ← 3\nfor range 0‥n let i {\nlet int x ← i\nprint x\n}",
        )
        .is_empty()
    );
}

#[test]
fn an_inf_binder_storing_into_a_bounded_slot_is_checked_at_run_time() {
    // The binder is `inf`, so a store into `u64` is a checked narrowing: the
    // last in-range value passes, the first beyond it traps.
    let source = "+++\nlocale = \"en\"\n+++\nmain {\n\
        let inf lo ← 18446744073709551615\nlet inf hi ← 18446744073709551618\n\
        for range lo‥hi let m {\nlet u64 x ← m\nprint x\n}\n}\n";
    let mut host = BufferHost::default();
    let outcome = run_source(&session(), "itera-inf-binder-store.fab", source, &mut host);
    assert!(
        matches!(outcome, Err(super::RunSourceError::Stepper(_))),
        "expected a run-time trap, got {outcome:?}"
    );
    assert_eq!(host.stdout_lines, ["18446744073709551615"]);
}

#[test]
fn materializing_an_inf_range_is_rejected_by_name() {
    // The interval helpers admit only the plain `numerus` bound today (the
    // same gate that rejects sized bounds); `intervallum<inf>` is not a
    // shipped type, so the materialize never reaches `IntervalMaterialize`.
    let found = issues(
        "itera-inf-materialize.fab",
        "let inf n ← 3\nlet list<inf> xs ← 0‥n ↦ list<inf>\nprint xs",
    );
    assert!(
        found
            .iter()
            .any(|issue| issue == "intervallum_helper_bound_unsupported"),
        "got {found:?}"
    );
}
