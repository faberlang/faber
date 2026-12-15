//! `target ⇇ value` through the HIR-backed source emitters: the Faber source
//! emitter prints it back (the `faber format` round trip); the remaining
//! source targets other than Rust, TypeScript, Go and Python fail closed
//! instead of emitting a wrong program; Rust emits the runtime's
//! `write_values` call, TypeScript and Python the carrier's `writeValues`, and
//! Go the carrier's `Impone` fill.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};

const SOURCE: &str = "functio double(tensor<f32, [2, 2]> source, varia tensor<f32, [2, 2]> out) → vacuum {
    out ⇇ source + source
}

incipit {
sit tensor<f32, [2, 2]> a ← [[1.0, 2.0], [3.0, 4.0]] ↦ tensor<f32, [2, 2]>
varia tensor<f32, [2, 2]> b ← [[0.0, 0.0], [0.0, 0.0]] ↦ tensor<f32, [2, 2]>
double(a, varia b)
}
";

fn compile(target: Target, source: &str) -> crate::CompileResult {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    crate::driver::compile(&session, "<test>", source, ModuleCompileRequest::default())
}

fn diagnostic_ids(result: &crate::CompileResult) -> Vec<Option<DiagnosticId>> {
    result
        .diagnostics
        .iter()
        .map(|diagnostic| diagnostic.diagnostic_id)
        .collect()
}

#[cfg(feature = "hir-faber")]
fn faber_text(source: &str) -> String {
    let result = compile(Target::HirFaber, source);
    assert!(result.output.is_some(), "faber emission failed: {:?}", result.diagnostics);
    match result.output {
        Some(crate::Output::Faber(output)) => output.code,
        _ => panic!("expected Faber output"),
    }
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_format_keeps_the_copy_into_and_is_idempotent() {
    let first = faber_text(SOURCE);
    assert!(
        first.contains("out ⇇ source + source"),
        "the copy-into survives re-emission:\n{first}"
    );
    assert_eq!(first.matches('⇇').count(), 1, "one glyph, no chain:\n{first}");
    let second = faber_text(&first);
    assert_eq!(first, second, "re-formatting the formatted source changes nothing");
}
