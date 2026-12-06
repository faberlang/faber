use super::*;

#[test]
fn parse_ceiling_error_uses_contract_text_and_english_operation() {
    let error = parse_digits_exhausted(Span::default());
    assert_eq!(error.arg("operation"), Some("text to inf"));
    assert_eq!(error.issue, RUNNER_ISSUE_INF_SIZE_EXHAUSTED);
}
