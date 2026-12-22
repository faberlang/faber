//! Clean-break contract for the retired allocator surface (DECISIONS design note).
//!
//! `cura` (allocator scope statement) and `curata` (allocator-requirement
//! function modifier) were removed. Where either word appears in its old
//! grammar position the parser reports the named migration diagnostic
//! `allocator_surface_removed`, not a generic parse error. Elsewhere both
//! spellings are ordinary identifiers.

use crate::ParseErrorKind;
use crate::test_support::{ParseExpectation, assert_parse_error_matches_la, parse_ok_la};

#[test]
fn cura_statement_reports_allocator_surface_removed() {
    assert_parse_error_matches_la(
        r#"cura "arena" fixum _ alloc {}"#,
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::AllocatorSurfaceRemoved,
            &[("keyword", "cura")],
        ),
    );
    assert_parse_error_matches_la(
        r#"cura "arena" fixum _ alloc {}"#,
        ParseExpectation::Kind(ParseErrorKind::Unexpected),
    );
}

#[test]
fn nested_cura_statement_reports_allocator_surface_removed() {
    assert_parse_error_matches_la(
        "functio f() → signatus {\n    cura \"page\" fixum _ res { redde 1 } cape err { redde 0 }\n    redde 3\n}",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::AllocatorSurfaceRemoved,
            &[("keyword", "cura")],
        ),
    );
}

#[test]
fn curata_modifier_reports_allocator_surface_removed() {
    assert_parse_error_matches_la(
        r"functio greet(textus name) curata alloc ut a → textus { redde name }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::AllocatorSurfaceRemoved,
            &[("keyword", "curata")],
        ),
    );
}

#[test]
fn cura_and_curata_are_ordinary_identifiers_elsewhere() {
    let bindings = parse_ok_la("sit _ cura ← 5\nsit _ curata ← cura\n");
    assert_eq!(bindings.program.expect("program").statements.len(), 2);
    let function = parse_ok_la("functio cura(signatus curata) → signatus { redde curata }\n");
    assert_eq!(function.program.expect("program").statements.len(), 1);
}
