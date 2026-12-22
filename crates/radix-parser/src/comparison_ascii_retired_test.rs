//! ASCII `<` / `>` retired as comparison operators (TZ-2).
//!
//! Comparison is `≺ ≻ ≼ ≽`; `<` and `>` are generic delimiters only. An ASCII
//! one in comparison position records `PARSE030 comparison_ascii_retired`
//! (args `operator`, `glyph`) and still parses as the comparison so recovery
//! continues. Tests assert code, issue and args only, never prose.

use super::ParseResult;
use crate::test_support::parse_program_la;

const ID: radix_diagnostics::DiagnosticId = radix_diagnostics::DiagnosticId::ComparisonAsciiRetired;

fn parse_source(source: &str) -> ParseResult {
    parse_program_la(source)
}

/// The `(operator, glyph)` args of every retired-comparison error, in order.
fn retired(source: &str) -> Vec<(String, String)> {
    let result = parse_source(source);
    result
        .errors
        .iter()
        .filter(|err| err.diagnostic_id == Some(ID))
        .map(|err| {
            let arg = |name: &str| {
                err.args
                    .iter()
                    .find(|arg| arg.name == name)
                    .map(|arg| arg.value.clone())
                    .unwrap_or_default()
            };
            (arg("operator"), arg("glyph"))
        })
        .collect()
}

fn pair(op: &str, glyph: &str) -> (String, String) {
    (op.to_owned(), glyph.to_owned())
}

#[test]
fn ascii_less_than_is_rejected_in_if() {
    assert_eq!(
        retired("incipit { si a < b { nulla } }"),
        vec![pair("<", "≺")],
        "ascii `<` in an if condition"
    );
}

#[test]
fn ascii_greater_than_is_rejected_in_while() {
    assert_eq!(
        retired("incipit { itera ∞ dum a > b { nulla } }"),
        vec![pair(">", "≻")],
        "ascii `>` in a while condition"
    );
}

#[test]
fn chained_ascii_comparisons_all_report() {
    assert_eq!(
        retired("sit _ x ← a < b aut c > d"),
        vec![pair("<", "≺"), pair(">", "≻")]
    );
}

#[test]
fn glyph_comparisons_are_accepted() {
    for source in [
        "incipit { si a ≺ b { nulla } }",
        "incipit { itera ∞ donec a ≼ b { nulla } }",
        "incipit { si a ≼ b { nulla } }",
        "incipit { si a ≽ b { nulla } }",
        "sit _ x ← a ≺ b aut c ≻ d",
    ] {
        let result = parse_source(source);
        assert!(result.success(), "{source}: {:?}", result.errors);
    }
}

#[test]
fn generic_angle_brackets_are_untouched() {
    for source in [
        "sit lista<signatus> xs ← []",
        "sit tabula<textus, lista<signatus>> m ← {}",
        "sit _ n ← f<signatus>(x)",
    ] {
        assert!(retired(source).is_empty(), "{source}");
    }
}

#[test]
fn comparison_inside_a_generic_argument_list_still_reports() {
    // The comparison sits in the call's argument, not between the angle brackets.
    assert_eq!(
        retired("sit _ n ← f<signatus>(a < b)"),
        vec![pair("<", "≺")]
    );
    assert_eq!(
        retired("sit _ n ← f<signatus>(a > b)"),
        vec![pair(">", "≻")]
    );
}

#[test]
fn postfix_absolute_comparisons_use_unicode_glyphs() {
    for (ascii, glyph) in [("<", "≺"), (">", "≻")] {
        let source = format!("incipit {{ nota (value - expected).abs() {glyph} 0.000000000001 }}");
        let result = parse_source(&source);
        assert!(result.success(), "{source}: {:?}", result.errors);

        let retired_source =
            format!("incipit {{ nota (value - expected).abs() {ascii} 0.000000000001 }}");
        assert_eq!(retired(&retired_source), vec![pair(ascii, glyph)]);
    }
}
