//! Range step law (operator ruling 2026-10-02): the step is a positive
//! stride, the bounds pick the direction, a zero or negative step is an
//! error (compile error for a literal, runtime trap otherwise), and a `varia`
//! range binder is a fresh per-iteration copy.

use super::{BufferHost, RunSourceError, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirRust))
}

fn program(body: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\nmain {{\n{body}\n}}\n")
}

fn run_lines(name: &str, body: &str) -> Vec<String> {
    let mut host = BufferHost::default();
    run_source(&session(), name, &program(body), &mut host)
        .unwrap_or_else(|error| panic!("{name} should run on the MIR runner: {error:?}"));
    host.stdout_lines
}

fn issues(name: &str, body: &str) -> Vec<String> {
    let mut host = BufferHost::default();
    match run_source(&session(), name, &program(body), &mut host) {
        Ok(()) => Vec::new(),
        Err(RunSourceError::Frontend(diagnostics)) => diagnostics
            .iter()
            .filter(|diag| diag.is_error())
            .filter_map(|diag| diag.issue().map(str::to_owned))
            .collect(),
        Err(other) => panic!("{name}: unexpected failure {other:?}"),
    }
}

#[test]
fn literal_zero_or_negative_step_is_a_compile_error() {
    for step in ["0", "-1", "-2"] {
        let found = issues(
            "range-step-literal.fab",
            &format!("for range 0‥4 step {step} let i {{\nprint i\n}}"),
        );
        assert_eq!(found, ["range_step_not_positive"], "step {step}");
    }
}

#[test]
fn literal_negative_step_is_rejected_on_a_range_product_too() {
    let found = issues(
        "range-step-product-literal.fab",
        "for range 10‥0 step -2, 1‥3 let i, j {\nprint i\n}",
    );
    assert_eq!(found, ["range_step_not_positive"]);
}

#[test]
fn computed_zero_step_traps_at_run_time() {
    let mut host = BufferHost::default();
    let source = program(
        "mut int s ← 1\nfor range 0‥2 step s let i {\nprint i\n}\ns ← 0\nfor range 0‥2 step s let j {\nprint j\n}",
    );
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        run_source(&session(), "range-step-trap.fab", &source, &mut host)
    }));
    assert!(outcome.is_err(), "a zero step must trap, not return");
    assert_eq!(host.stdout_lines, ["0", "1"]);
    assert!(host.last_abort.is_some(), "the trap must abort through the host");
}

#[test]
fn computed_negative_step_traps_at_run_time() {
    let mut host = BufferHost::default();
    let source = program("mut int s ← 2\ns ← s - 5\nfor range 0‥2 step s let i {\nprint i\n}\nprint \"unreached\"");
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        run_source(&session(), "range-step-negative-trap.fab", &source, &mut host)
    }));
    assert!(outcome.is_err(), "a negative step must trap, not return");
    assert!(host.stdout_lines.is_empty());
    assert!(host.last_abort.is_some());
}

