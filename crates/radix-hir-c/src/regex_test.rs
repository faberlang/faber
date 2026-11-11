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
fn failable_text_regex_conversion_uses_the_active_catch_channel() {
    let code = program(
        "regex_conversion_channel.fab",
        &inline(
            r#"fn verdict(string pattern) → string {
    do {
        pattern ↦ regex
        return "accepted"
    }
    catch err {
        return err
    }
}
main {
    print verdict("a(?=b)")
}"#,
        ),
    );
    assert!(
        code.contains("faber_regex_from_text(faber_a, p_pattern)"),
        "{code}"
    );
    assert!(code.contains("->error != NULL"), "{code}");
    assert!(code.contains("faber_regex_value"), "{code}");
    assert!(code.contains("faber_c"), "{code}");
    assert!(code.contains("goto faber_c"), "{code}");
}

#[test]
fn regex_operations_requiring_a_matcher_are_refused_by_name() {
    let construct =
        "regex matching (C runtime has no matcher; it only constructs regex pattern values)";
    for (name, source) in [
        (
            "regex_matching.fab",
            "main { let bool matched ← regex /a/.matches(\"a\") }",
        ),
        (
            "regex_find_all.fab",
            "main { let _ hits ← regex /a/.find_all(\"a\") }",
        ),
        (
            "regex_split.fab",
            "main { let list<string> pieces ← regex /,/.split(\"a,b\") }",
        ),
    ] {
        assert_eq!(rejected_construct(name, source), construct);
    }
}
