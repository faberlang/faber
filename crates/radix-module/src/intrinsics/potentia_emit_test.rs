//! F9 ruling 28 and unit pot2: float `potentia` is IEEE `pow` on every source
//! backend, and integer `potentia` traps on a negative exponent.

use crate::codegen::Target;
use crate::driver::{Config, ModuleCompileRequest, Session};

const FLOAT_POW: &str = r"incipit {
    sit fractus b ← -8.0
    sit fractus r ← b.power(0.5)
    nota r
    nota 2.0.power(3.0)
}";

const FLOAT_LITERAL_POW: &str = r"incipit {
    sit fractus r ← 2.0.power(3.0)
    nota r
}";

fn compile(target: Target, source: &str) -> crate::Output {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default());
    assert!(result.success(), "compilation failed: {:?}", result.diagnostics);
    result.output.expect("output")
}

/// The `issue` diagnostic args a compile reports, for compile-reject pins.
fn issues(source: &str, target: Target) -> Vec<String> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default());
    result
        .diagnostics
        .iter()
        .flat_map(|diagnostic| {
            diagnostic
                .args
                .iter()
                .filter(|arg| arg.name == "issue")
                .map(|arg| arg.value.clone())
        })
        .collect()
}
