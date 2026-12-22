use super::{SWIFT_KEYWORDS, is_swift_keyword, swift_ident};
use std::borrow::Cow;

#[test]
fn every_keyword_is_backticked() {
    for keyword in SWIFT_KEYWORDS {
        assert!(is_swift_keyword(keyword), "{keyword} must be a keyword");
        assert_eq!(swift_ident(keyword), format!("`{keyword}`"));
    }
}

#[test]
fn keyword_table_has_no_duplicates() {
    let mut seen = std::collections::BTreeSet::new();
    for keyword in SWIFT_KEYWORDS {
        assert!(seen.insert(*keyword), "{keyword} listed twice");
    }
}

#[test]
fn non_keywords_are_borrowed_unchanged() {
    for name in ["x", "value", "In", "classy", "isValid", "_", "main"] {
        assert!(matches!(swift_ident(name), Cow::Borrowed(s) if s == name));
    }
}

#[test]
fn contextual_words_are_not_escaped() {
    for name in [
        "open", "get", "set", "willSet", "didSet", "final", "lazy", "weak", "async", "some", "any",
        "Type", "Protocol",
    ] {
        assert!(!is_swift_keyword(name), "{name} is contextual");
        assert_eq!(swift_ident(name), name);
    }
}
