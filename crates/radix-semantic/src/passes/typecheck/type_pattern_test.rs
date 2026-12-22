//! N1 type-pattern grammar, arm narrowing, and scrutinee-directed selection.

use crate::test_support;
use radix_diagnostics::DiagnosticArg;

#[test]
fn alias_over_a_binding_pattern_naming_a_non_member_is_rejected() {
    // Retargeted: `casu x ut y` over a `numerus` used to bind
    // the scrutinee as `x` and alias it as `y`. A bare arm name now names a
    // member of the closed set or it is an error, so the pair never reaches
    // typechecking as a binding pattern.
    let result = test_support::analyze_source_la(
        r"functio probe(signatus n) → signatus {
    discerne n {
        casu x ut y { redde y }
    }
}",
    );
    assert!(!result.is_ok(), "{:?}", result.diagnostics);
    let diag = result
        .diagnostics
        .iter()
        .find(|diag| diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MatchArmNotMember))
        .unwrap_or_else(|| panic!("diagnostic not found: {:?}", result.diagnostics));
    assert!(diag.args.contains(&DiagnosticArg::new("name", "x")));
}
