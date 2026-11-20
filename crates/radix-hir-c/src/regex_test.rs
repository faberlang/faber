//! Regex carrier lowering and the intentionally separate matching boundary.

use crate::test_support::{inline, program};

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
fn failable_regex_conversion_reports_scanner_errors_to_a_local_handler() {
    let output = crate::test_support::run_c(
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
    );
    assert_eq!(output, "lookahead: lookahead is not supported\n");
}

#[test]
fn failable_regex_conversion_propagates_scanner_errors_through_function_channels() {
    let output = crate::test_support::run_c(
        r#"fn compile_regex(string pattern) → regex ⇥ string {
    return pattern ↦ regex
}
main {
    do {
        let regex converted ← compile_regex("a(?=b)")
        print converted
    }
    catch err {
        print err
    }
}"#,
    );
    assert_eq!(output, "lookahead: lookahead is not supported\n");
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
fn consentit_emits_the_shared_regex_matcher() {
    let code = program(
        "regex_consentit.fab",
        r#"+++ toml
locale = "la"

+++ faber
incipit {
    sit regex digits ← "\\d+" ↦ regex
    nota digits.consentit("abc123")
    nota digits.consentit("abc")
}"#,
    );
    assert!(code.contains("#include \"faber_regex.h\""), "{code}");
    assert!(code.contains("faber_regex_matches("), "{code}");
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
fn find_all_emits_persistent_match_list_accessors() {
    let code = program(
        "regex_find_all.fab",
        &inline(
            r#"main {
    let regex words ← "[a-z]+" ↦ regex
    let _ hits ← words.find_all("a b")
    print hits.length()
    for from hits let hit {
        print hit.text()
        print hit.start()
        print hit.end()
    }
}"#,
        ),
    );
    assert!(code.contains("faber_regex_find_all(faber_a"), "{code}");
    assert!(code.contains("faber_regex_init_locale();"), "{code}");
    assert!(code.contains("faber_match *const l_hit"), "{code}");
    assert!(code.contains("faber_match_text(faber_a"), "{code}");
    assert!(code.contains("faber_match_start("), "{code}");
    assert!(code.contains("faber_match_end("), "{code}");
}
