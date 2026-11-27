//! A4/U9 proof: the MIR runner answers `@ ad` routes from the program's
//! static table (tier 1), then builtins, then the host, and fails closed.
//!
//! A plain handler answers one item then `done`; a cursor handler is a
//! cooperative task resumed once per consumed frame, so it interleaves with
//! its consumer; `fini` on an unread stream cancels it; the opener crosses as
//! a deep copy (D6.14); a failed handler sends an `error` terminal.

use super::{RunSourceError, RunnerError, run_source};
use crate::codegen::Target;
use crate::driver::{Config, Session};
use radix_mir_values::BufferHost;

fn run(name: &str, source: &str) -> Result<Vec<String>, Vec<RunnerError>> {
    let mut host = BufferHost::default();
    match run_source(
        &Session::new(Config::default().with_target(Target::HirRust)),
        name,
        source,
        &mut host,
    ) {
        Ok(()) => Ok(host.stdout_lines),
        Err(RunSourceError::Stepper(errors)) => Err(errors),
        Err(error) => panic!("{name} should reach the MIR runner: {error:?}"),
    }
}

fn run_error(name: &str, source: &str) -> RunnerError {
    let mut errors = run(name, source).expect_err("the run should fail");
    assert_eq!(errors.len(), 1, "one runner error expected: {errors:?}");
    errors.remove(0)
}

const DIVIDE: &str = r#"@ ad 'numeri:divide'
functio divide(numerus x) → numerus ⇥ textus {
    si x ≡ 0 { iace "nulla" }
    redde 10 / x
}
"#;

#[test]
fn failed_handler_error_terminal_fails_materialization() {
    let source = format!(
        r#"+++
locale = "la"
+++
{DIVIDE}
incipit {{
    nota ad 'numeri:divide' (0) ↦ numerus
}}
"#
    );
    let error = run_error("ad-serve-failable.fab", &source);
    assert_eq!(error.issue, "runner_channel_reply_conversion_failed");
}
