//! Typecheck pins for `n ↦ ascii<N> via Hex|Bin|Oct`.

use crate::test_support;

#[test]
fn runtime_source_hole_reports_unsolved_capacity() {
    test_support::assert_analysis_rejects_with_issue_la(
        "functio pack(numerus n) → ascii<_> { redde n ↦ ascii<_> via Hex }",
        "bounded_capacity_unsolved",
    );
}
