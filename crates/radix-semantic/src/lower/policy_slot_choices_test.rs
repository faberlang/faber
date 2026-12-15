use super::expr::{localized_policy_slot_choices, policy_slot_choices};
use radix_diagnostics::DiagnosticId;
use radix_lexer::KeywordId;

#[test]
fn policy_slot_choices_distinguish_scan_reduction_and_sort() {
    let (scan_arg, scan) = policy_slot_choices(DiagnosticId::ScanUnknownOperator);
    let (reduction_arg, reduction) = policy_slot_choices(DiagnosticId::ReductionUnknownOperator);
    let (sort_arg, sort) = policy_slot_choices(DiagnosticId::SortUnknownDirection);
    assert_eq!(scan_arg, "operators");
    assert_eq!(reduction_arg, "operators");
    assert_eq!(sort_arg, "directions");
    assert!(reduction.contains(&KeywordId::Argmaxima));
    assert!(reduction.contains(&KeywordId::Prima));
    assert!(!scan.contains(&KeywordId::Argmaxima));
    assert!(!scan.contains(&KeywordId::Prima));
    assert_eq!(sort, &[KeywordId::Ascendens, KeywordId::Descendens]);
    assert_eq!(
        localized_policy_slot_choices(None, sort),
        "ascendens, descendens"
    );
}
