//! Guard: an AIR→MIR refusal names in its issue whether it is a designed gap.

use crate::to_mir_bridge::AirToMirError;
use radix_lexer::Span;

/// Only `not_yet` ends in `_not_yet`; `impossible` keeps the plain unsupported issue.
#[test]
fn bridge_issue_suffix_follows_the_refusal_class() {
    let span = Span::default();
    let not_yet = AirToMirError::not_yet(span, "test form");
    let impossible = AirToMirError::impossible(span, "test form");
    assert_eq!(not_yet.issue, "air_to_mir_unsupported_not_yet");
    assert_eq!(impossible.issue, "air_to_mir_unsupported");
    assert!(not_yet.issue.ends_with("_not_yet"));
    assert!(!impossible.issue.ends_with("_not_yet"));
    assert_eq!(not_yet.span, span);
}
