//! Regression tests for the TypeScript spelling of Faber text literals.

use super::{ts_string_literal, ts_text_literal};

#[test]
fn carriage_return_text_escape_is_spelled_as_a_javascript_escape() {
    // The lexer payload keeps `\r`; decoding turns it into a carriage return,
    // and the TypeScript spelling must escape that control character again.
    assert_eq!(ts_text_literal(r"cr[\r]x"), "\"cr[\\r]x\"");
    assert_eq!(ts_string_literal("cr[\r]x"), "\"cr[\\r]x\"");
}

#[test]
fn neighbouring_text_escapes_stay_distinct_from_carriage_return() {
    assert_eq!(ts_text_literal(r"a\nb\tc"), "\"a\\nb\\tc\"");
    assert_eq!(ts_text_literal(r#"a\\b\"c"#), "\"a\\\\b\\\"c\"");
}
