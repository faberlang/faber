//! BB-5R oracle: bounded `textus<N>` identity, scalar access, and D7 bridges.

use super::test_support::{
    analyze_and_get_diagnostics_la, compile_and_get_result_la, compile_for_target_and_get_result_la,
};
use crate::codegen::Target;

fn rust_code(result: crate::CompileResult) -> String {
    let Some(crate::Output::Rust(output)) = result.output else {
        panic!("expected Rust output");
    };
    output.code
}

#[test]
fn bounded_text_conversions_follow_d7() {
    let diagnostics = analyze_and_get_diagnostics_la(
        r"typus TextusOcto = textus<magnitudo 8>

functio bridges(textus<magnitudo 8> bounded, textus unbounded) → vacuum {
    sit textus widened ← bounded ↦ textus
    sit TextusOcto narrowed ← unbounded ↦ TextusOcto
    nota widened
    nota narrowed
}

incipit {
    nota 0
}",
    );
    assert!(
        !diagnostics.iter().any(crate::Diagnostic::is_error),
        "diagnostics: {diagnostics:?}"
    );
}
