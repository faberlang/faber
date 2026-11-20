//! Runner proofs for the pr4 print rule: inside a composite a `littera` (char)
//! prints single-quoted and every `ascii` / `ascii<N>` value prints
//! double-quoted (D10.5 makes `ascii<1>` a string, not the character type), so
//! the quotes follow the STATIC type, never the value's width. A top-level
//! scalar still prints its bare value (D2.8).

use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::{BufferHost, RunSourceError, run_source};

fn run_en(body: &str) -> Vec<String> {
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_dev_locale_root(),
    );
    let mut host = BufferHost::default();
    match run_source(&session, "test.fab", &source, &mut host) {
        Ok(()) => host.stdout_lines,
        Err(RunSourceError::Stepper(errors)) => panic!("runner failed: {errors:?}"),
        Err(RunSourceError::Frontend(diagnostics)) => panic!("frontend failed: {diagnostics:?}"),
        Err(RunSourceError::Mir(error)) => panic!("MIR lowering failed: {error:?}"),
    }
}

#[test]
fn interpolated_lists_quote_like_print() {
    let out = run_en(
        "main {
    let list<char> cs ← ['x']
    let list<ascii> us ← ['q']
    print \"§ §\"(cs, us)
}
",
    );
    assert_eq!(out, [r#"['x'] ["q"]"#]);
}
