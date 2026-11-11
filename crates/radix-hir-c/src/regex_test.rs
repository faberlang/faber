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
fn literal_regex_replace_uses_the_runtime_matcher() {
    let code = program(
        "regex_replace.fab",
        &inline(
            r#"main {
    let regex words ← "[a-z]+" ↦ regex
    print words.replace("ab cd", "x")
}"#,
        ),
    );
    assert!(code.contains("#include \"faber_regex.h\""), "{code}");
    assert!(code.contains("faber_regex_replace(faber_a"), "{code}");
}

#[test]
fn closure_regex_replace_emits_match_accessors() {
    let code = program(
        "regex_replace_closure.fab",
        &inline(
            r#"main {
    let regex pair ← "(?P<key>[a-z]+)=(?P<val>[0-9]+)" ↦ regex
    print pair.replace("x=1", _ m ∴ m.text() + m.group(1) coalesce "?" + m.named("val") coalesce "?")
}"#,
        ),
    );
    assert!(code.contains("faber_regex_replace_each(faber_a"), "{code}");
    assert!(code.contains("faber_match_text(faber_a"), "{code}");
    assert!(code.contains("faber_match_group(faber_a"), "{code}");
    assert!(code.contains("faber_match_named(faber_a"), "{code}");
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
    assert!(code.contains("faber_match_text(faber_a,"), "{code}");
}

#[test]
fn unsupported_regex_methods_remain_refused_by_name() {
    let construct =
        "regex operation requiring a matcher (C backend does not implement a regex matcher)";
    assert_eq!(
        rejected_construct(
            "regex_find_all.fab",
            "main { let list<match> found ← regex /a/.find_all(\"a\") }",
        ),
        construct
    );
}
