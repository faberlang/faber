//! Value equality, exact decimals, and strict rejection.

use super::{JsonValue, parse};

fn same(left: &str, right: &str) -> bool {
    parse(left).expect("left parses") == parse(right).expect("right parses")
}

#[test]
fn key_order_and_whitespace_do_not_matter_but_array_order_does() {
    assert!(same(
        r#"{"a":1,"b":[1,2]}"#,
        "{ \"b\" : [ 1 , 2 ] ,\n \"a\" : 1 }"
    ));
    assert!(!same("[1,2]", "[2,1]"));
    assert!(!same(r#"{"a":1}"#, r#"{"a":1,"b":null}"#));
}

#[test]
fn numbers_compare_by_exact_decimal_value() {
    for (left, right) in [
        ("1", "1.0"),
        ("1", "10e-1"),
        ("1.50", "1.5"),
        ("0", "-0"),
        ("0.0", "0e9"),
        ("120", "1.2E2"),
    ] {
        assert!(same(left, right), "{left} = {right}");
    }
    assert!(!same("0.1", "0.10000000000000001"));
    assert!(!same("1", "-1"));
    assert!(!same("9007199254740993", "9007199254740992"));
}

#[test]
fn strings_compare_after_escape_decoding() {
    assert!(same(r#""\u00e9\n""#, "\"é\\n\""));
    assert!(same(r#""\ud83d\ude00""#, "\"😀\""));
    assert_eq!(parse(r#""\/""#), Ok(JsonValue::String("/".to_owned())));
}

#[test]
fn rejects_invalid_documents() {
    for text in [
        "",
        "{",
        "[1,]",
        "{\"a\":1,}",
        "01",
        "1.",
        ".5",
        "1e",
        "1e-9223372036854775808",
        "+1",
        "tru",
        "\"a",
        "\"\\x\"",
        "\"\\ud83d\"",
        "\"tab\there\"",
        "1 2",
        "{\"a\":1,\"a\":2}",
        "NaN",
    ] {
        assert!(parse(text).is_err(), "{text:?} should be rejected");
    }
}

#[test]
fn deep_nesting_is_refused_not_overflowed() {
    let deep = format!("{}{}", "[".repeat(10_000), "]".repeat(10_000));
    assert!(parse(&deep).is_err());
    let fine = format!("{}{}", "[".repeat(100), "]".repeat(100));
    assert!(parse(&fine).is_ok());
}

#[test]
fn numbers_display_in_canonical_form() {
    let shown = |text: &str| match parse(text) {
        Ok(JsonValue::Number(number)) => number.to_string(),
        other => panic!("{text}: {other:?}"),
    };
    assert_eq!(shown("-1.50"), "-15e-1");
    assert_eq!(shown("1200"), "12e2");
    assert_eq!(shown("-0.0"), "0");
}

#[test]
fn json_lines_skip_blank_lines_and_name_the_bad_line() {
    let values = super::parse_lines("{\"a\":1}\n\n  \n[2]\n").expect("lines");
    assert_eq!(values.len(), 2);
    let (line, _) = super::parse_lines("1\n\nnope\n").expect_err("bad line");
    assert_eq!(line, 3);
}
