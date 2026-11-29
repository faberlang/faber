use super::CharClassification;
use std::collections::HashSet;

#[test]
fn char_classification_identities_are_distinct_and_round_trip() {
    use CharClassification::*;
    let predicates = [Digit, Letter, Space, Upper, Lower, Control, Ascii];
    assert_eq!(predicates.into_iter().collect::<HashSet<_>>().len(), 7);
    for predicate in predicates {
        let encoded = serde_json::to_string(&predicate).unwrap();
        assert_eq!(
            serde_json::from_str::<CharClassification>(&encoded).unwrap(),
            predicate
        );
    }
}
