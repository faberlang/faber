//! d11-6 U5: exact integers, floor division, shifts, `¬`, store policies and
//! exact cross-family comparison, end to end through the MIR runner. Each test
//! names the ruling it pins; the values are the delivery spec's §4.4 probes.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn run(body: &str) -> (Vec<String>, Vec<(String, String)>) {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let source = format!("incipit {{\n{body}\n}}\n");
    let mut host = BufferHost::default();
    let errors = match run_source(&session, "exact.fab", &source, &mut host) {
        Ok(()) => Vec::new(),
        Err(RunSourceError::Stepper(errors)) => errors.into_iter().map(|e| (e.issue, e.message)).collect(),
        Err(other) => panic!("{body}: {other:?}"),
    };
    (host.stdout_lines, errors)
}

fn trap(body: &str) -> (Vec<String>, String, String) {
    let (out, errors) = run(body);
    let (issue, message) = errors
        .into_iter()
        .next()
        .unwrap_or_else(|| panic!("no trap: {body}"));
    (out, issue, message)
}

#[test]
fn inferred_slot_trap_names_the_source_expression() {
    // ruling 19(i): the message points at the inferring expression.
    let (_, _, message) = trap("varia u8 a ← 200\nvaria _ total ← a + 1\ntotal ← total + 100000");
    assert!(message.contains("inferred"), "{message}");
    assert!(message.contains("from `a + 1`"), "{message}");
    assert!(!message.contains("bytes"), "{message}");
}

