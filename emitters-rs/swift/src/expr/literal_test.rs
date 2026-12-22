use super::*;
use crate::SwiftCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{HirLiteral, HirModule};
use radix_lexer::Interner;

// ---- SC-001 round-trip tests --------------------------------------------

// ── SC-008: ascii, bytes, regex literal tests ────────────────────────

// ascii helper — avoids repeating HirModule setup in each test
// bytes helper
// S08-1 pin: the backend must surface the canonical radix-lexer error
// variants (InvalidEscape / InvalidCharacter), not the removed local copies'
// spellings (EscapeInvalid / CharacterInvalid).
#[test]
fn ascii_invalid_escape_reports_canonical_lexer_variant() {
    let types = radix_types::TypeTable::new();
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    // Payload `a\q`: backslash followed by an escape the law rejects.
    let sym = interner.intern("a\\q");
    let literal = HirLiteral::Ascii(sym);
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), &types, interner);
    let mut writer = CodeWriter::new();
    let err = generate_literal(&codegen, &literal, &mut writer).unwrap_err();
    let arg = |name: &str| {
        err.args
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.value.as_str())
    };
    assert_eq!(arg("issue"), Some("swift_ascii_literal_invalid"));
    assert_eq!(
        arg("lexer_variant"),
        Some("InvalidEscape"),
        "expected canonical radix-lexer variant InvalidEscape: {err:?}"
    );
}

#[test]
fn bytes_invalid_hex_reports_canonical_lexer_variant() {
    let types = radix_types::TypeTable::new();
    let interner: &'static mut Interner = Box::leak(Box::new(Interner::new()));
    let sym = interner.intern("GG");
    let literal = HirLiteral::Bytes(sym);
    let hir = HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = SwiftCodegen::new(Box::leak(Box::new(hir)), &types, interner);
    let mut writer = CodeWriter::new();
    let err = generate_literal(&codegen, &literal, &mut writer).unwrap_err();
    let arg = |name: &str| {
        err.args
            .iter()
            .find(|a| a.name == name)
            .map(|a| a.value.as_str())
    };
    assert_eq!(arg("issue"), Some("swift_octeti_literal_invalid"));
    assert_eq!(
        arg("lexer_variant"),
        Some("InvalidCharacter"),
        "expected canonical radix-lexer variant InvalidCharacter: {err:?}"
    );
    assert_eq!(arg("character"), Some("G"));
}

#[test]
fn escape_swift_string_escapes_ascii_control_characters() {
    let escaped = escape_swift_string("a\x08b\x0Cc\x1Bd\x7Fe\n\r\t\0");
    assert_eq!(
        escaped,
        "\"a\\u{0008}b\\u{000C}c\\u{001B}d\\u{007F}e\\n\\r\\t\\0\""
    );
}

// ── scriptum template walker tests ─────────────────────────────────────
