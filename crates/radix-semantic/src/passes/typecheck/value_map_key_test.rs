//! G-01a: the bare `valor` ⇄ `tabula` conversions require a text key. A
//! non-text key type is refused by name in both directions, and a nested map
//! key is refused through the containing type, so the bare conversion is never
//! more generous than an `@ json` field's declared contract.
//!
//! Assertions are structured (`issue`), never rendered prose.

use crate::test_support;

#[test]
fn valor_to_map_with_int_key_is_rejected() {
    test_support::assert_rejects_with_id_la(
        "incipit {\n  sit valor v ← { \"a\": 1 } ↦ valor\n  sit tabula<signatus, textus> m ← v ↦ tabula<signatus, textus>\n}\n",
        radix_diagnostics::DiagnosticId::ConversionMapKeyNotString,
    );
}

#[test]
fn map_with_int_key_to_value_is_rejected() {
    test_support::assert_rejects_with_id_la(
        "incipit {\n  sit tabula<signatus, textus> m ← vacua\n  sit valor v ← m ↦ valor\n}\n",
        radix_diagnostics::DiagnosticId::ConversionMapKeyNotString,
    );
}

#[test]
fn valor_to_nested_map_with_int_key_is_rejected() {
    test_support::assert_rejects_with_id_la(
        "incipit {\n    sit valor v ← { \"a\": 1 } ↦ valor\n    sit lista<tabula<signatus, textus>> m ← v ↦ lista<tabula<signatus, textus>>\n}\n",
        radix_diagnostics::DiagnosticId::ConversionMapKeyNotString,
    );
}

#[test]
fn valor_to_map_with_text_key_checks() {
    test_support::assert_accepts_la(
        "incipit {\n    sit valor v ← { \"a\": 1 } ↦ valor\n    sit tabula<textus, signatus> m ← v ↦ tabula<textus, signatus>\n}\n",
    );
}
