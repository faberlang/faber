#![allow(clippy::absurd_extreme_comparisons)]

use radix_hygiene::{Budgets, ScanConfig, assert_budgets};
use std::path::Path;

fn config() -> ScanConfig {
    ScanConfig {
        source_roots: vec![Path::new(env!("CARGO_MANIFEST_DIR")).join("src")],
        exclude_path_suffixes: Vec::new(),
        subtract_self_expect: false,
        check_companion_convention: false,
    }
}

const BUDGETS: Budgets = Budgets {
    unwrap: 0,
    expect: 0,
    panic: 0,
    unreachable: 0,
    todo: 0,
    unimplemented: 0,
    let_underscore: 0,
    inline_test_modules: 0,
    test_attr_in_production: 0,
};

#[test]
fn production_hygiene_budgets() {
    let files = radix_hygiene::collect_production_files(&config());
    let counts = radix_hygiene::count_budgets(&files, config().subtract_self_expect);
    assert_budgets(counts, BUDGETS);
}

/// The extended tensor bridge must not introduce local exceptions to the lint policy.
/// Older conversion helpers have their own debt; they are deliberately outside this scope.
#[test]
fn extended_tensor_arithmetic_has_no_lint_suppressions() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/package/clif_device.rs");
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
