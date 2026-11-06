//! Regex carrier lowering and the intentionally separate matching boundary.

use crate::test_support::{inline, program, rejected_construct};

#[test]
fn literals_and_text_conversions_emit_regex_carriers() {
    let code = program(
        "regex_carrier.fab",
        &inline(
            r#"main {
    let regex literal ← regex /(?i)\d+/
    print literal
    let regex converted ← "\\d+" ↦ regex
    print converted
}"#,
        ),
    );
    assert!(code.contains("#include \"faber_regex.h\""), "{code}");
    assert!(
        code.contains(r#"faber_regex_literal(faber_a, "(\?i)\\d+", "")"#),
        "{code}"
    );
    assert!(
        code.contains("faber_regex_from_text(faber_a, faber_L"),
        "{code}"
    );
    assert!(code.contains("faber_regex_display("), "{code}");
}

#[test]
fn matching_remains_a_named_refusal() {
    assert_eq!(
        rejected_construct(
            "regex_operation.fab",
            "main { let bool matched ← regex /a/.matches(\"a\") }",
        ),
        "regex matching operation"
    );
}
