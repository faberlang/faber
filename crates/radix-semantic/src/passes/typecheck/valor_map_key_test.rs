//! G-01a: the bare `valor` ⇄ `tabula` conversions require a text key. A
//! non-text key type is refused by name in both directions, and a nested map
//! key is refused through the containing type, so the bare conversion is never
//! more generous than an `@ json` field's declared contract.
//!
//! Assertions are structured (`issue`), never rendered prose.

use crate::test_support;

const MAP_KEY_NOT_TEXT: &str = "conversio_map_key_not_textus";

#[test]
fn valor_to_map_with_int_key_is_rejected() {
    test_support::assert_rejects_with_issue_la(
        "incipit {\n  sit valor v ← { \"a\": 1 } ↦ valor\n  sit tabula<numerus, textus> m ← v ↦ tabula<numerus, textus>\n}\n",
        MAP_KEY_NOT_TEXT,
    );
}

#[test]
fn map_with_int_key_to_value_is_rejected() {
    test_support::assert_rejects_with_issue_la(
        "incipit {\n  sit tabula<numerus, textus> m ← vacua\n  sit valor v ← m ↦ valor\n}\n",
        MAP_KEY_NOT_TEXT,
    );
}

#[test]
fn valor_to_nested_map_with_int_key_is_rejected() {
    test_support::assert_rejects_with_issue_la(
        "incipit {\n    sit valor v ← { \"a\": 1 } ↦ valor\n    sit lista<tabula<numerus, textus>> m ← v ↦ lista<tabula<numerus, textus>>\n}\n",
        MAP_KEY_NOT_TEXT,
    );
}

#[test]
fn valor_to_map_with_text_key_checks() {
    test_support::assert_accepts_la(
        "incipit {\n    sit valor v ← { \"a\": 1 } ↦ valor\n    sit tabula<textus, numerus> m ← v ↦ tabula<textus, numerus>\n}\n",
    );
}
