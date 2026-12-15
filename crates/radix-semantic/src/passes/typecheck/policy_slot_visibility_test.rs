use crate::lower::expr::{localized_policy_slot_choices, policy_slot_choices};
use radix_diagnostics::DiagnosticId;
use radix_lexer::KeywordId;

#[test]
fn policy_slot_helpers_are_accessible_from_typecheck() {
    let (arg, choices) = policy_slot_choices(DiagnosticId::SortUnknownDirection);
    assert_eq!(arg, "directions");
    assert_eq!(choices, &[KeywordId::Ascendens, KeywordId::Descendens]);
    assert_eq!(
        localized_policy_slot_choices(None, choices),
        "ascendens, descendens"
    );

    let (arg, choices) = policy_slot_choices(DiagnosticId::ScanUnknownOperator);
    assert_eq!(arg, "operators");
    assert!(choices.contains(&KeywordId::Summa));
    assert!(!choices.contains(&KeywordId::Argmaxima));
}
