//! Round-trip tests for typed annotation family and field-key identities.

use super::{AnnotationFamily, AnnotationFieldKey};
use std::collections::HashSet;

#[test]
fn annotation_family_round_trips_every_variant_uniquely() {
    let mut seen = HashSet::new();
    for &family in AnnotationFamily::ALL {
        let key = family.canonical_name();
        assert!(seen.insert(key), "duplicate AnnotationFamily key: {key}");
        assert_eq!(AnnotationFamily::from_canonical_name(key), Some(family));
        assert_eq!(family.at_label(), format!("@ {key}"));
        if let Some(keyword_id) = family.keyword_id() {
            assert_eq!(keyword_id.canonical_key(), key);
            assert_eq!(AnnotationFamily::from_keyword_id(keyword_id), Some(family));
        }
    }
    assert_eq!(
        AnnotationFamily::from_canonical_name("unknown_user_contract"),
        None
    );
}

#[test]
fn annotation_field_key_round_trips_every_variant_uniquely() {
    let mut seen = HashSet::new();
    for &field in AnnotationFieldKey::ALL {
        let key = field.canonical_name();
        assert!(seen.insert(key), "duplicate AnnotationFieldKey key: {key}");
        assert_eq!(AnnotationFieldKey::from_canonical_name(key), Some(field));
        if let Some(keyword_id) = field.keyword_id() {
            assert_eq!(keyword_id.canonical_key(), key);
        }
    }
    assert_eq!(
        AnnotationFieldKey::from_canonical_name("unknown_field"),
        None
    );
}

#[test]
fn target_field_key_has_keyword_identity() {
    assert_eq!(
        AnnotationFieldKey::Target.keyword_id(),
        Some(radix_lexer::KeywordId::Target)
    );
    assert_eq!(
        AnnotationFieldKey::from_canonical_name("target"),
        Some(AnnotationFieldKey::Target)
    );
    assert_eq!(AnnotationFieldKey::from_canonical_name("field"), None);
}

#[test]
fn compiler_record_field_identities_are_registered() {
    use radix_lexer::KeywordId;
    for (field, id) in [
        (AnnotationFieldKey::Binding, KeywordId::Binding),
        (AnnotationFieldKey::Param, KeywordId::Param),
        (AnnotationFieldKey::Allowed, KeywordId::Allowed),
        (AnnotationFieldKey::Method, KeywordId::Methodus),
        (AnnotationFieldKey::Template, KeywordId::Template),
        (AnnotationFieldKey::Route, KeywordId::Route),
        (AnnotationFieldKey::Role, KeywordId::Role),
        (AnnotationFieldKey::Tier, KeywordId::Tier),
        (AnnotationFieldKey::Since, KeywordId::Since),
        (AnnotationFieldKey::Note, KeywordId::Note),
        (AnnotationFieldKey::Replace, KeywordId::Replace),
        (AnnotationFieldKey::Retired, KeywordId::Retired),
        (AnnotationFieldKey::Reason, KeywordId::Ratio),
    ] {
        assert_eq!(field.keyword_id(), Some(id));
        assert_eq!(
            AnnotationFieldKey::from_canonical_name(id.canonical_key()),
            Some(field)
        );
        assert!(radix_lexer::lookup_keyword_spec(id.canonical_key()).is_some());
    }
}
