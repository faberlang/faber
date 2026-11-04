//! F9 ruling 30 (dec2) on the runner: an untyped constant beside a `d64`
//! operand, in a comparison, or in a `d64` slot joins by exact value, and a
//! decimal constant passed as a call argument lowers to a typed `d64` value.

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn run(source: &str) -> Vec<String> {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    let mut host = BufferHost::default();
    match run_source(&session, "dec.fab", source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(RunSourceError::Stepper(errors)) => panic!("{source}: {errors:?}"),
        Err(other) => panic!("{source}: {other:?}"),
    }
}

fn main_body(body: &str) -> Vec<String> {
    run(&format!("incipit {{\nvaria d64 d ← 4.2\n{body}\n}}\n"))
}

#[test]
fn decimal_constant_arithmetic_fills_a_d64_slot() {
    assert_eq!(run("incipit {\nsit d64 e ← 0.1 + 0.2\nnota e\n}\n"), ["0.3"]);
}

