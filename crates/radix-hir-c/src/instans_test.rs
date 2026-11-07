//! C emission for precision-aware instant conversion and comparison.

use crate::test_support::emitted;

#[test]
fn cross_precision_instant_comparisons_use_the_declared_coarse_precision() {
    let code = emitted(
        r#"
main {
    let value secondWire ← "1979-05-27T07:32:00Z"
    let value millisWire ← "1979-05-27T07:32:00.500Z"
    let instant whole ← secondWire ↦ instant
    let instant<ms> half ← millisWire ↦ instant<ms>
    let bool approx ← whole ≅ half
    let bool atMost ← whole ≤ half
    let bool atLeast ← whole ≥ half
    let bool distinct ← whole ≇ half
    print approx
    print atMost
    print atLeast
    print distinct
}
"#,
    );

    assert!(code.contains("faber_instans_from_valor("), "{code}");
    assert_eq!(code.matches("faber_instans_compare(").count(), 4, "{code}");
    assert!(code.contains("l_whole, 0, l_half, 1"), "{code}");
    assert!(code.contains("== 0)"), "{code}");
    assert!(code.contains("<= 0)"), "{code}");
    assert!(code.contains(">= 0)"), "{code}");
    assert!(code.contains("!= 0)"), "{code}");
}

#[test]
fn instant_display_is_refused_instead_of_printing_epoch_nanoseconds() {
    let construct = crate::test_support::rejected(
        "main {\n    let string wire ← \"1979-05-27T07:32:00Z\"\n    let instant when ← wire ↦ instant\n    print when\n}",
    );
    assert_eq!(construct, "printing an instant");
}
