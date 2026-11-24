//! Guard: a MIR-lowering refusal says in its issue whether it is a designed gap.

use super::*;
use radix_lexer::Span;

/// `not_yet` and `impossible` refuse the same form but must not share an issue:
/// only the not-yet form ends in `_not_yet`, and it ends with exactly one suffix.
#[test]
fn lowering_issue_suffix_follows_the_refusal_class() {
    let span = Span::default();
    let rows = [
        "test form",
        "a form with punctuation: dots and spaces",
        "a form with an already_trailing_underscore_",
    ];
    for what in rows {
        let not_yet = MirError::not_yet(span, what);
        let impossible = MirError::impossible(span, what);
        assert!(
            not_yet.issue.ends_with("_not_yet"),
            "not_yet({what}) issue must end in _not_yet: {}",
            not_yet.issue
        );
        assert!(
            !impossible.issue.ends_with("_not_yet"),
            "impossible({what}) issue must not end in _not_yet: {}",
            impossible.issue
        );
        assert_eq!(
            format!("{}_not_yet", impossible.issue),
            not_yet.issue,
            "the not-yet issue is the impossible issue plus one suffix ({what})"
        );
        assert_eq!(not_yet.span, impossible.span);
    }
}
