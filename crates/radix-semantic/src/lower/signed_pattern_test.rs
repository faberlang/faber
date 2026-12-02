//! Signed and NaN literal patterns (DECISIONS D22.2, D22.3).
//!
//! Contract: a negated number literal is a legal pattern in `elige`, lowered
//! to `HirPattern::NegatedLiteral` over the unsigned magnitude and typed like
//! the literal it negates. `discerne` matches closed sets only (M2), so a
//! negated literal there is refused as `discerne_literal_arm_not_in_closed_set`.
//! A NaN pattern is rejected as SEM008 `nan_pattern` in `elige`; a named NaN
//! constant cannot reach a pattern because `elige` accepts only literals and
//! variants, and `discerne` treats a bare name as a binding.

use crate::test_support::{analyze_ok_la, assert_accepts_la, assert_rejects_with_id_la};
use radix_hir::{HirExpressionKind, HirLiteral, HirPattern, HirStatementKind};

/// First-arm head patterns of the first `discerne`/`elige` in the entry block.
fn entry_match_patterns(source: &str) -> Vec<HirPattern> {
    let fixture = analyze_ok_la(source);
    let hir = fixture.result.hir.as_ref().expect("hir");
    let entry = hir.entry.as_ref().expect("entry block");
    for stmt in &entry.statements {
        if let HirStatementKind::Expr(expr) = &stmt.kind
            && let HirExpressionKind::Match { arms, .. } = &expr.kind
        {
            return arms.iter().flat_map(|arm| arm.patterns.clone()).collect();
        }
    }
    panic!("no discerne/elige in entry block");
}

#[test]
fn match_accepts_negated_decimal_and_infinity_patterns() {
    let patterns = entry_match_patterns(
        "incipit {\n    sit fractus x ← -2.5\n    elige x {\n        casu -1.0 { tacet }\n        casu -2.5 { tacet }\n        casu -∞ { tacet }\n        ceterum { tacet }\n    }\n}",
    );
    assert!(matches!(
        patterns[0],
        HirPattern::NegatedLiteral(HirLiteral::FloatText { value, .. }) if value == 1.0
    ));
    assert!(matches!(
        patterns[2],
        HirPattern::NegatedLiteral(HirLiteral::Infinity)
    ));
}

#[test]
fn match_accepts_parenthesized_literal_case_values() {
    let patterns = entry_match_patterns(
        "incipit { elige 1 { casu (1), ((-2)) { tacet } ceterum { tacet } } }",
    );
    let HirPattern::Or(alternatives) = &patterns[0] else {
        panic!("expected comma alternatives");
    };
    assert!(matches!(
        alternatives[0],
        HirPattern::Literal(HirLiteral::Int(1))
    ));
    assert!(matches!(
        alternatives[1],
        HirPattern::NegatedLiteral(HirLiteral::Int(2))
    ));
}

#[test]
fn elige_parenthesized_boolean_comma_patterns() {
    let patterns =
        entry_match_patterns("incipit { elige verum { casu ((verum)), (falsum) { tacet } } }");
    let HirPattern::Or(alternatives) = &patterns[0] else {
        panic!("expected comma alternatives");
    };
    assert!(matches!(
        alternatives[0],
        HirPattern::Literal(HirLiteral::Bool(true))
    ));
    assert!(matches!(
        alternatives[1],
        HirPattern::Literal(HirLiteral::Bool(false))
    ));
}

#[test]
fn elige_parenthesized_variants_lower_as_comma_patterns() {
    let patterns = entry_match_patterns(
        "discretio C { a, b, c } incipit { elige C.a { casu (C.a), ((C.b)) { tacet } ceterum { tacet } } }",
    );
    let HirPattern::Or(alternatives) = &patterns[0] else {
        panic!("expected comma alternatives");
    };
    assert!(matches!(alternatives[0], HirPattern::Variant(_, _)));
    assert!(matches!(alternatives[1], HirPattern::Variant(_, _)));
}

#[test]
fn elige_parenthesized_non_variant_still_rejected() {
    assert_rejects_with_id_la(
        "incipit { sit numerus n ← 1 elige 1 { casu (n) { tacet } } }",
        radix_diagnostics::DiagnosticId::SwitchCaseValueShape,
    );
}

#[test]
fn elige_parenthesized_field_is_not_a_variant_pattern() {
    assert_rejects_with_id_la(
        "discretio C { a } genus P { varia numerus a } incipit { sit P p ← P { a = 1 } elige 1 { casu (p.a) { tacet } } }",
        radix_diagnostics::DiagnosticId::SwitchCaseValueShape,
    );
}

#[test]
fn elige_parenthesized_effectful_member_is_not_a_variant_pattern() {
    assert_rejects_with_id_la(
        "discretio C { a } genus P { varia numerus a } functio fac() → P { redde P { a = 1 } } incipit { elige 1 { casu (fac().a) { tacet } } }",
        radix_diagnostics::DiagnosticId::SwitchCaseValueShape,
    );
}

#[test]
fn match_parenthesized_nan_still_rejected() {
    assert_rejects_with_id_la(
        "incipit { elige 1.0 { casu (nonnumerus) { tacet } } }",
        radix_diagnostics::DiagnosticId::NanPattern,
    );
}

#[test]
fn match_parenthesized_shadowed_keyword_is_not_literal_pattern() {
    for candidate in ["(nonnumerus)", "(-nonnumerus)"] {
        assert_rejects_with_id_la(
            &format!(
                "incipit {{ sit fractus nonnumerus ← 1.0 elige 1.0 {{ casu {candidate} {{ tacet }} }} }}"
            ),
            radix_diagnostics::DiagnosticId::SwitchCaseValueShape,
        );
    }
}

#[test]
fn match_accepts_negated_number_case_values() {
    let patterns = entry_match_patterns(
        "incipit {\n    sit numerus n ← -1\n    elige n {\n        casu -1 { tacet }\n        casu 0 { tacet }\n        ceterum { tacet }\n    }\n}",
    );
    assert!(matches!(
        patterns[0],
        HirPattern::NegatedLiteral(HirLiteral::Int(1))
    ));
    assert_accepts_la(
        "incipit {\n    sit fractus x ← -∞\n    elige x {\n        casu -∞ { tacet }\n        casu -0.5 { tacet }\n        ceterum { tacet }\n    }\n}",
    );
}
