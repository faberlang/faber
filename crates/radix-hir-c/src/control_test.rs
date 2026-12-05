//! Control flow in value and statement position: conditionals, `elif` chains,
//! do-while, increment, panic and assert, and comparisons of text and booleans.

use crate::test_support::emitted;

#[test]
fn a_switch_with_a_break_keeps_the_if_chain() {
    // A Faber break must leave the loop around the dispatch; inside a C
    // `switch` it would leave the switch instead, so the arm that holds one
    // keeps the whole statement on the chain.
    let code = emitted(
        "main {\n    mut int n ← 0\n    for ∞ while n ≺ 3 {\n        n ← n + 1\n        switch n {\n            case 2 { print \"two\" }\n            case 3 { break }\n            default { print \"other\" }\n        }\n    }\n    print n\n}",
    );
    assert!(!code.contains("switch ("), "{code}");
    assert!(
        code.contains("} else if (faber_t1 == INT64_C(3)) {"),
        "{code}"
    );
}
