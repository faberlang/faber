//! Production scopes that must stay free of local lint suppressions.

use std::path::PathBuf;

/// The extended tensor bridge must not introduce local exceptions to the lint policy.
/// Older conversion helpers have their own debt; they are deliberately outside this scope.
#[test]
fn extended_tensor_arithmetic_has_no_lint_suppressions() {
    let path = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("manifest directory"))
        .join("../../crates/faber/src/package/clif_device_lift.rs");
    let source = std::fs::read_to_string(path).expect("read tensor bridge");
    let (_, operators) = source
        .split_once("/// Apply one elementwise operator over a tensor")
        .expect("extended tensor operators");
    let (operators, _) = operators
        .split_once("/// Whether a lift operand carries float values.")
        .expect("end of extended tensor operators");
    assert!(
        !operators.contains("#[allow(") && !operators.contains("#[expect("),
        "tensor arithmetic and IEEE extrema must remain lint-clean without suppressions"
    );
}
