//! Character lowering and UTF-8 string iteration tests.

use crate::test_support::{emitted, program};

#[test]
fn char_literals_comparisons_iteration_and_printing_use_unicode_scalars() {
    let code = emitted(
        "main {\n    mut char previous ← ' '\n    for from \"aÜz\" let c {\n        if c ≥ 'a' and c ≤ 'z' { print c }\n        previous ← c\n    }\n    print previous\n}",
    );
    assert!(code.contains("uint32_t l_previous"), "{code}");
    assert!(code.contains("faber_text_next(&faber_p"), "{code}");
    assert!(code.contains("UINT32_C(97)"), "{code}");
    assert!(
        code.contains("faber_char_text(faber_a, (uint32_t)(l_c))"),
        "{code}"
    );
}

#[test]
fn template_holes_render_chars_as_unicode_scalars() {
    let code = emitted("main {\n    let char c ← 'a'\n    print \"§0\"(c)\n}");
    assert!(
        code.contains("faber_char_text(faber_a, (uint32_t)(l_c))"),
        "{code}"
    );
}

#[test]
fn char_function_signatures_use_the_codepoint_cell() {
    let code = emitted("fn echo(char c) → char {\n    return c\n}\nmain {\n    print echo('a')\n}");
    assert!(code.contains("static uint32_t f_echo("), "{code}");
    assert!(code.contains("uint32_t p_c"), "{code}");
    assert!(code.contains("return p_c;"), "{code}");
    assert!(
        code.contains("faber_char_text(faber_a, (uint32_t)(f_echo("),
        "{code}"
    );
}

#[test]
fn utf8_char_fixture_emits_a_char_printer_call() {
    let code = program(
        "character_utf8.fab",
        include_str!("../tests/fixtures/run/character_utf8.fab"),
    );
    assert!(code.contains("faber_text_next"), "{code}");
    assert!(code.contains("faber_char_text"), "{code}");
}

#[test]
fn converting_a_char_to_text_encodes_its_unicode_scalar() {
    let code =
        emitted("main {\n    for from \"Ü\" let glyph {\n        print glyph ↦ string\n    }\n}");
    assert!(
        code.contains("faber_char_text(faber_a, (uint32_t)(l_glyph))"),
        "{code}"
    );
}
