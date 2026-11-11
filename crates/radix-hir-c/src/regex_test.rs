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
fn regex_matching_finding_and_split_emit_runtime_calls() {
    let code = program(
        "regex_matching.fab",
        &inline(
            r#"main {
    let regex digits ← regex /\d+/
    print digits.matches("order 42")
    let _ found ← digits.find("order 42")
    print found!.text()
    let list<string> pieces ← digits.split("order 42")
    print pieces
}"#,
        ),
    );
    assert!(code.contains("faber_regex_matches("), "{code}");
    assert!(code.contains("faber_regex_find(faber_a,"), "{code}");
    assert!(code.contains("faber_regex_split(faber_a,"), "{code}");
}

#[test]
fn unsupported_regex_methods_remain_refused_by_name() {
    let construct = "regex operation requiring an unsupported matcher feature";
    assert_eq!(
        rejected_construct(
            "regex_replace.fab",
            "main { let string replaced ← regex /,/.replace(\"a,b\", \"-\") }",
        ),
        construct
    );
}
