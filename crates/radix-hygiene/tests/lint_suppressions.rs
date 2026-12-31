//! Production scopes that must stay free of local lint suppressions.

use std::path::PathBuf;

/// The extended tensor bridge must not introduce local exceptions to the lint policy.
/// Older conversion helpers have their own debt; they are deliberately outside this scope.
#[test]
fn extended_tensor_arithmetic_has_no_lint_suppressions() {
    // Cargo runs integration tests in the package directory. Avoid embedding the
    // build checkout's absolute path in binaries reused by a shared target cache.
    let path = PathBuf::from("../../crates/faber-cli-core/src/package/clif_device_lift.rs");
    let source = std::fs::read_to_string(path).expect("read tensor bridge");
    let (_, operators) = source
        .split_once("/// Apply one elementwise operator over a tensor")
        .expect("extended tensor operators");
    let (operators, _) = operators
        .split_once("/// Whether a lift operand carries float values.")
        .expect("end of extended tensor operators");
    assert!(
        has_no_lint_suppressions(operators),
        "tensor arithmetic and IEEE extrema must remain lint-clean without suppressions"
    );
}

fn has_no_lint_suppressions(source: &str) -> bool {
    !source.contains("#[allow(") && !source.contains("#[expect(")
}

#[test]
fn lint_suppression_guard_rejects_allow_and_expect() {
    assert!(has_no_lint_suppressions("fn clean() {}"));
    assert!(!has_no_lint_suppressions("#[allow(dead_code)]"));
    assert!(!has_no_lint_suppressions("#[expect(dead_code)]"));
}
