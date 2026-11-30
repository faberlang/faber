//! `≤` (U+2264) and `≥` (U+2265) retired in comparison position in favor of
//! `≼` (U+227C) and `≽` (U+227D). A retired inclusive glyph records
//! `PARSE030 ordering_glyph_retired` (args `glyph`, `replacement`) and still
//! parses as the inclusive comparison so recovery continues. Tests assert
//! code, issue and args only.

use super::ParseResult;
use crate::test_support::parse_program_la;

const ISSUE: &str = "ordering_glyph_retired";

fn parse_source(source: &str) -> ParseResult {
    parse_program_la(source)
}

/// The `(glyph, replacement)` args of every retired-glyph error, in order.
fn retired(source: &str) -> Vec<(String, String)> {
    parse_source(source)
        .errors
        .iter()
        .filter(|err| {
            err.args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == ISSUE)
        })
        .map(|err| {
            let arg = |name: &str| {
                err.args
                    .iter()
                    .find(|arg| arg.name == name)
                    .map(|arg| arg.value.clone())
                    .unwrap_or_default()
            };
            (arg("glyph"), arg("replacement"))
        })
        .collect()
}

#[test]
fn retired_less_equal_glyph_names_the_replacement() {
    assert_eq!(
        retired("incipit { si a ≤ b { nulla } }"),
        vec![("≤".to_owned(), "≼".to_owned())]
    );
}

#[test]
fn retired_greater_equal_glyph_names_the_replacement() {
    assert_eq!(
        retired("incipit { si a ≥ b { nulla } }"),
        vec![("≥".to_owned(), "≽".to_owned())]
    );
}

#[test]
fn retired_ordering_diagnostics_identify_each_glyph_span() {
    let source = "incipit { si a ≤ b aut c ≥ d { nulla } }";
    let result = parse_source(source);
    assert_eq!(result.errors.len(), 2, "errors: {:?}", result.errors);
    for (error, (glyph, replacement)) in result.errors.iter().zip([("≤", "≼"), ("≥", "≽")])
    {
        assert_eq!(error.kind, crate::ParseErrorKind::ExpressionInvalid);
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            glyph
        );
        for (name, value) in [
            ("issue", ISSUE),
            ("glyph", glyph),
            ("replacement", replacement),
        ] {
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value)
            );
        }
    }
}

#[test]
fn every_retired_ordering_site_reports() {
    assert_eq!(retired("sit _ x ← a ≤ b aut c ≥ d").len(), 2);
}

#[test]
fn chained_retired_ordering_glyphs_each_report_and_recover() {
    let source = "incipit { si a ≤ b ≤ c { nulla } }";
    let result = parse_source(source);
    assert_eq!(retired(source).len(), 2);
    assert_eq!(result.errors.len(), 2, "errors: {:?}", result.errors);
}

#[test]
fn retired_ordering_glyph_recovers_as_inclusive_comparison() {
    let result = parse_source("incipit { si a ≤ b { nulla } }");
    assert_eq!(result.errors.len(), 1, "errors: {:?}", result.errors);
    assert_eq!(retired("incipit { si a ≤ b { nulla } }").len(), 1);
}

#[test]
fn inclusive_ordering_glyphs_are_accepted() {
    let result = parse_source("incipit { si a ≼ b { nulla } }");
    assert!(result.errors.is_empty(), "errors: {:?}", result.errors);
    let result = parse_source("incipit { si a ≽ b { nulla } }");
    assert!(result.errors.is_empty(), "errors: {:?}", result.errors);
}

#[test]
fn ascii_comparison_remains_retired_alongside_ordering() {
    let result = parse_source("incipit { si a < b { nulla } }");
    assert!(
        result.errors.iter().any(|err| err
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "comparison_ascii_retired")),
        "errors: {:?}",
        result.errors
    );
}
