//! Guard: a package refusal says in its DiagnosticId whether it is a designed gap.

use radix::module::diagnostics::DiagnosticId;

/// `package_not_yet` carries `PackageFeatureNotYet`; `package_impossible`
/// carries `PackageBuildFailed` so the two classes remain distinguishable.
#[test]
fn package_refusals_keep_their_refusal_class_in_the_issue() {
    let not_yet = crate::package_not_yet("a feature this build has not implemented");
    assert_eq!(
        not_yet.diagnostic_id,
        Some(DiagnosticId::PackageFeatureNotYet),
        "package_not_yet must carry PackageFeatureNotYet: {:?}",
        not_yet.args
    );

    let impossible = crate::package_impossible("a feature this build will never support");
    assert_eq!(
        impossible.diagnostic_id,
        Some(DiagnosticId::PackageBuildFailed),
        "package_impossible must not claim a designed gap: {:?}",
        impossible.diagnostic_id
    );
}
