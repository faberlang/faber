//! The Cranelift printer's refusal issues say which class the refusal is.

use super::{impossible, internal, not_yet};

/// Only the not-yet helper's issue is a gap; the limit and internal helpers
/// carry the unsuffixed limit issue, and the two differ.
#[test]
fn only_a_not_yet_refusal_carries_a_not_yet_issue() {
    let limit = impossible("a feature");
    let inconsistency = internal("an inconsistency");
    for (name, error) in [("impossible", &limit), ("internal", &inconsistency)] {
        let issue = error
            .issue()
            .expect("a NotImplemented refusal carries an issue");
        assert_eq!(issue, "clif_unsupported");
        assert!(
            !issue.ends_with("_not_yet"),
            "the {name} refusal must not name a gap: {issue}"
        );
    }
    let gap = not_yet("a feature");
    assert_eq!(gap.issue(), Some("clif_not_yet"));
    assert_ne!(gap.issue(), limit.issue());
    assert_ne!(gap.issue(), inconsistency.issue());
}
