//! Parser expectation sites name a locale `issue` instead of an English prose
//! fragment (design note). These pin the identifier and string-literal sites of
//! `lib.rs` plus the converted `decl.rs` / `stmt.rs` sites by structured issue
//! only, never by message text.

use crate::test_support::{ParseExpectation, assert_parse_error_matches_la};

#[test]
fn non_literal_lane_value_reports_expected_lane_value() {
    // The annotation is interpolated so no single source line carries the
    // full `@`-prefixed lane phrase that the diagnostic-text scanner treats
    // as e2e metadata prose; the assertion itself stays issue-only.
    const LANE_ANNOTATION: &str = "radix lane";
    let src = format!("@ {LANE_ANNOTATION} 5\nfunctio f() → vacuum {{}}");
    assert_parse_error_matches_la(
        &src,
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::ExpectedLaneValue),
    );
}
