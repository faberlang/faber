//! Companion unit tests for equality, approximate/fuzzy equality, and enum ordering.

use crate::passes::typecheck::test_support::{
    analyze_source_la, assert_accepts_la, assert_rejects_with_issue_la,
};

#[test]
fn exact_equality_rejects_mismatched_numeric_widths_while_approx_admits_them() {
    assert_rejects_with_issue_la(
        "functio eq(i32 a, i64 b) → bivalens { redde a ≡ b }",
        "equality_exact_types_required",
    );
    assert_accepts_la("functio eq(i32 a, i64 b) → bivalens { redde a ≅ b }");
}

#[test]
fn fuzzy_equality_rejects_same_typed_non_numeric_operands() {
    assert_rejects_with_issue_la(
        "functio eq(textus a, textus b) → bivalens { redde a ≈ b }",
        "numeric_value_equality_operands_required",
    );
    assert_accepts_la("functio eq(textus a, textus b) → bivalens { redde a ≅ b }");
}

#[test]
fn promoted_equality_admits_cross_carrier_text_but_fuzzy_does_not() {
    assert_accepts_la("functio eq(textus a, ascii b) → bivalens { redde a ≅ b }");
    assert_accepts_la("functio eq(ascii a, textus b) → bivalens { redde a ≇ b }");
    assert_rejects_with_issue_la(
        "functio eq(textus a, ascii b) → bivalens { redde a ≈ b }",
        "numeric_value_equality_operands_required",
    );
    assert_rejects_with_issue_la(
        "functio eq(textus a, numerus b) → bivalens { redde a ≅ b }",
        "numeric_value_equality_operands_required",
    );
}

#[test]
fn ordo_ordering_records_declared_integer_discriminants_in_edge_policies() {
    let fixture = analyze_source_la(
        r#"
ordo Gradus {
    Parvus = 10,
    Medius,
    Magnus = 30
}

functio lesser(Gradus a, Gradus b) → bivalens {
    redde a ≺ b
}
"#,
    );
    assert!(
        fixture.is_ok(),
        "expected ordo ordering to typecheck: {:?}",
        fixture.diagnostics
    );
    let comparisons = &fixture.tensor_edge_policies.ordo_order.comparisons;
    assert_eq!(comparisons.len(), 1);
    let rows = comparisons
        .values()
        .next()
        .expect("recorded ordo order rows");
    let values: Vec<i64> = rows.iter().map(|(_, value)| *value).collect();
    assert_eq!(values, vec![10, 11, 30]);
}
