//! Range step law (operator ruling 2026-10-02): the step is a positive
//! stride, the bounds pick the direction, a zero or negative step is an
//! error (compile error for a literal, runtime trap otherwise), and a `varia`
//! range binder is a fresh per-iteration copy. The run-time traps and the
//! walking behavior are proved by the corpus cases under
//! `corpus/behavior/range-step/`; this file keeps the compile-time gates.

use super::{BufferHost, RunSourceError, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirRust))
}

fn program(body: &str) -> String {
    format!("+++\nlocale = \"en\"\n+++\nmain {{\n{body}\n}}\n")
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
fn nested_range_clause_is_refused_before_range_step_check() {
    let found = issues(
        "range-step-product-literal.fab",
        "for range 10‥0 step -2, range 1‥3 let i, j {\nprint i\n}",
    );
    assert_eq!(found, ["itera_nested_clause_unsupported"]);
}
