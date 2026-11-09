//! inf track U9: `itera ab` ranges with `inf` bounds on the MIR runner.
//!
//! An `inf` endpoint makes the binder (and the step) `inf` (rulings 35/43):
//! the walk runs exact past the 64-bit range, mixed bounds (an untyped
//! literal or a bounded integer against an `inf`) join to `inf`, and bounded
//! bounds keep their existing shapes. The running behavior is proved by the
//! corpus cases under `corpus/behavior/itera-inf/`; this file keeps the
//! compile-time gate that cannot be a run case.

use super::{BufferHost, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};

fn session() -> Session {
    Session::new(Config::default().with_target(Target::HirRust))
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
