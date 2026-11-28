//! SEM067 refuses closure captures of bounded-buffer places, including nested and projected uses.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config, issue};

const CAPTURE: &str = "bounded_buffer_capture";

fn analyze(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn capture_errors(source: &str) -> Vec<crate::SemanticError> {
    analyze(source)
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error() && issue(diagnostic) == Some(CAPTURE))
        .cloned()
        .collect()
}

fn assert_sem067(errors: &[crate::SemanticError]) {
    assert!(!errors.is_empty(), "expected SEM067 bounded_buffer_capture");
    for error in errors {
        assert_eq!(error.kind, SemanticErrorKind::BoundedBufferCapture);
        assert_eq!(issue(error), Some(CAPTURE));
        assert_eq!(crate::semantic_spec(error.kind).code, "SEM067");
        let help = crate::catalog_semantic::semantic_help(error.kind, &error.args)
            .expect("SEM067 has parameter-passing help");
        for choice in ["`copy`", "`own`", "`ref`", "closure parameter"] {
            assert!(help.contains(choice), "missing {choice:?} in help: {help}");
        }
    }
}

#[test]
fn direct_bounded_buffer_capture_is_sem067() {
    let errors = capture_errors(
        "main {\n    let list<int, size 4> values ← [1]\n    let () → int read ← () → int ∴ values[0]\n    print read()\n}\n",
    );
    assert_sem067(&errors);
}

#[test]
fn nested_closure_capture_is_sem067() {
    let errors = capture_errors(
        "main {\n    let list<int, size 4> values ← [1]\n    let () → void outer ← () → void ∴ do {\n        let () → int inner ← () → int ∴ values[0]\n        print inner()\n    }\n    outer()\n}\n",
    );
    assert_sem067(&errors);
    assert_eq!(
        errors.len(),
        2,
        "both nested capture sites must be diagnosed"
    );
}

#[test]
fn bounded_projection_capture_is_sem067() {
    let errors = capture_errors(
        "class Holder {\n    mut list<int, size 4> values\n}\nmain {\n    let Holder holder ← Holder { values = [1] }\n    let () → int read ← () → int ∴ holder.values[0]\n    print read()\n}\n",
    );
    assert_sem067(&errors);
}

#[test]
fn closure_local_and_parameter_bounded_buffers_are_not_outer_captures() {
    let result = analyze(
        "main {\n    let list<int, size 4> outside ← [9]\n    let list<int, size 4> local_reader ← [1]\n    let () → int local ← () → int ∴ do {\n        let list<int, size 4> local_values ← [2]\n        return local_values[0]\n    }\n    let list<int, size 4> parameter_reader ← [3]\n    let (list<int, size 4>) → int param ← (list<int, size 4> values) → int ∴ values[0]\n    print local() + param(parameter_reader) + outside[0]\n}\n",
    );
    let captures = result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error() && issue(diagnostic) == Some(CAPTURE))
        .collect::<Vec<_>>();
    assert!(
        captures.is_empty(),
        "unexpected capture diagnostic: {captures:?}"
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(crate::SemanticError::is_error),
        "the local and parameter control case must be well-typed: {:?}",
        result.diagnostics
    );
    assert!(
        !result.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error() && diagnostic.kind == SemanticErrorKind::BoundedBufferCapture
        }),
        "closure locals and parameters are not outer captures: {:?}",
        result.diagnostics
    );
}
