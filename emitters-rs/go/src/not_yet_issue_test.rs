//! Guard: this emitter's not-yet refusals name a gap by issue suffix.
//!
//! WHY: the corpus summary classifies a refusal by whether its issue ends in
//! `_not_yet`, so a not-yet refusal and an impossible refusal of the same
//! capability must not share an issue.

use radix_codegen_shared::CodegenError;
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
fn not_yet_issues_end_in_not_yet_and_impossible_issues_do_not() {
    for slug in [
        "go_type_unsupported",
        "go_copy_unsupported",
        "go_matrix_index_unsupported",
        "go_itera_campi_unsupported",
    ] {
        let gap =
            CodegenError::not_yet("not supported yet", vec![DiagnosticArg::new("issue", slug)]);
        let never =
            CodegenError::impossible("never supported", vec![DiagnosticArg::new("issue", slug)]);
        let gap_issue = issue_of(&gap);
        assert_eq!(gap_issue, format!("{slug}_not_yet"));
        assert_eq!(issue_of(&never), slug);
    }
}
