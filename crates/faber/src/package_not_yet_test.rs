//! Guard: a package refusal says in its issue whether it is a designed gap.

use radix::module::diagnostics::{Diagnostic, DiagnosticArg};

fn has_issue(diagnostic: &Diagnostic, issue: &str) -> bool {
    diagnostic
        .args
        .contains(&DiagnosticArg::new("issue", issue))
}

/// `package_not_yet` carries a stable `_not_yet` issue; `package_impossible`
/// stays issue-free so the two classes remain distinguishable.
#[test]
fn package_refusals_keep_their_refusal_class_in_the_issue() {
    let not_yet = crate::package_not_yet("a feature this build has not implemented");
    assert_eq!(not_yet.code, Some(crate::PACKAGE_DIAGNOSTIC_CODE));
    assert!(
        has_issue(&not_yet, "package_feature_not_yet"),
        "package_not_yet must carry its stable issue: {:?}",
        not_yet.args
    );

    let impossible = crate::package_impossible("a feature this build will never support");
    let impossible_issues: Vec<&str> = impossible
        .args
        .iter()
        .filter(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
        .collect();
    assert!(
        impossible_issues
            .iter()
            .all(|issue| !issue.ends_with("_not_yet")),
        "package_impossible must not claim a designed gap: {impossible_issues:?}"
    );
}
