//! Guard: the shared refusal constructors separate a gap from a permanent refusal.
//!
//! WHY: the corpus summary classifies a refusal by whether its issue ends in
//! `_not_yet`, so `not_yet` and `impossible` must build distinguishable issues
//! and the suffix must never double.

use crate::{CodegenError, not_yet_issue};
use radix_diagnostics::DiagnosticArg;

fn issue_of(error: &CodegenError) -> String {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.clone())
        .expect("refusal carries an issue")
}

#[test]
fn not_yet_marks_the_issue_and_impossible_does_not() {
    for slug in [
        "go_type_unsupported",
        "swift_type_unsupported",
        "tensor_math_function_unsupported",
    ] {
        let gap = CodegenError::not_yet("declined", vec![DiagnosticArg::new("issue", slug)]);
        let never = CodegenError::impossible("declined", vec![DiagnosticArg::new("issue", slug)]);
        let gap_issue = issue_of(&gap);
        assert_eq!(gap_issue, format!("{slug}_not_yet"));
        assert_eq!(issue_of(&never), slug);
    }
}

#[test]
fn the_suffix_is_applied_once() {
    assert_eq!(
        not_yet_issue("rust_return_shape_unsupported"),
        "rust_return_shape_unsupported_not_yet"
    );
    assert_eq!(
        not_yet_issue("rust_return_shape_unsupported_not_yet"),
        "rust_return_shape_unsupported_not_yet"
    );
    let twice = CodegenError::not_yet(
        "declined",
        vec![DiagnosticArg::new("issue", "already_not_yet")],
    );
    assert_eq!(issue_of(&twice), "already_not_yet");
}

#[test]
fn not_yet_without_explicit_issue_still_carries_a_not_yet_issue() {
    let gap = CodegenError::not_yet("declined without explicit issue", Vec::new());
    assert_eq!(issue_of(&gap), "codegen_unsupported_not_yet");
}
