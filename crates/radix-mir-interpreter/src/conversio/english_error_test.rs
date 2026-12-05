use super::*;

#[test]
fn english_internal_detail_preserves_legacy_issue() {
    let span = Span::default();
    let new = internal_with_legacy_issue(
        span,
        "bounded list requires a literal capacity",
        "runner_bounded_lista_requires_a_literal_capacity".to_owned(),
    );
    assert_eq!(
        new.issue,
        "runner_bounded_lista_requires_a_literal_capacity"
    );
    assert_eq!(new.code, radix_mir_values::RUNNER_CODE_INTERNAL);
    assert_eq!(
        new.arg("detail"),
        Some("bounded list requires a literal capacity")
    );

    let carrier = "bad value";
    let issue =
        radix_mir_values::runner_issue(&format!("unsupported_conversio_to_lista_from_{carrier:?}"));
    let new = internal_with_legacy_issue(
        span,
        format!("unsupported conversion to list from {carrier:?}"),
        issue,
    );
    assert_eq!(
        new.issue,
        "runner_unsupported_conversio_to_lista_from_bad_value"
    );
}
