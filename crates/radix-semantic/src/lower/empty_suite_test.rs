//! A suite that holds no test case lowers to no items; it is not an
//! executable statement, so it must not report `unhandled_statement_kind`.

use crate::test_support::analyze_and_get_diagnostics_la;
use radix_diagnostics::DiagnosticId;

fn diagnostic_ids(source: &str) -> Vec<DiagnosticId> {
    analyze_and_get_diagnostics_la(source)
        .iter()
        .filter_map(|diag| diag.diagnostic_id)
        .collect()
}

#[test]
fn empty_probandum_suite_lowers_without_diagnostics() {
    let found = diagnostic_ids(r#"probandum "vacua" { }"#);
    assert!(
        found.is_empty(),
        "empty suite reported {found:?}, expected no diagnostics"
    );
}
