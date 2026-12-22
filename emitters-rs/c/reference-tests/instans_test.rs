//! C emission for precision-aware instant conversion and comparison.

#[test]
fn unsupported_instant_conversions_keep_the_named_refusal() {
    let construct = crate::test_support::rejected(
        "main {\n    let instant when ← 0 ↦ instant\n    print when\n}",
    );
    assert_eq!(construct, "time instant type");
}

#[test]
fn instant_fields_keep_the_named_refusal() {
    let construct = crate::test_support::rejected(
        "class Persona {\n    mut instant born\n}\nmain {\n    print \"ready\"\n}",
    );
    assert_eq!(construct, "time instant type");
}

#[test]
fn instant_display_is_refused_instead_of_printing_epoch_nanoseconds() {
    let construct = crate::test_support::rejected(
        "main {\n    let string wire ← \"1979-05-27T07:32:00Z\"\n    let instant when ← wire ↦ instant\n    print when\n}",
    );
    assert_eq!(construct, "printing an instant");
}
