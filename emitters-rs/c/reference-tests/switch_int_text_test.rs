//! Pattern integer spellings (`HirLiteral::IntText`) route through the C
//! switch planner and label tests exactly like plain [`HirLiteral::Int`]: a
//! `case 0xFF` arm keeps the jump table and labels by magnitude, and a
//! negated binary arm negates the magnitude into its label, instead of
//! failing emission as an unsupported pattern class.

use crate::test_support::emitted;

#[test]
fn hex_and_negated_binary_case_values_label_the_jump_table() {
    // Pattern lowering retains `0xFF` / `-0b1` as authored spellings
    // (`HirLiteral::IntText`); the planner labels each arm by its magnitude,
    // so the C `switch` survives with `INT64_C` labels.
    let code = emitted(
        "main {\n    mut int n ← 0\n    n ← n + 1\n    switch n {\n        case 0xFF { n ← n + 1 }\n        case -0b1 { n ← n + 2 }\n        default { n ← n + 3 }\n    }\n}",
    );
    assert!(
        code.contains("switch ("),
        "an authored hex case value must keep the jump table:\n{code}"
    );
    assert!(
        code.contains("case INT64_C(255): {"),
        "`case 0xFF` must label its arm with the magnitude:\n{code}"
    );
    assert!(
        code.contains("case -INT64_C(1): {"),
        "`case -0b1` must negate the magnitude into the label:\n{code}"
    );
}
