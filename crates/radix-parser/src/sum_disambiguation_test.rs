//! K3 parser pins: a `sum` operator word stays an ordinary identifier,
//! call, receiver, or intrinsic method outside the owned `reduce via` form.

use crate::test_support::parse_ok_la;

#[test]
fn sum_head_call_stays_ordinary() {
    let _ = parse_ok_la("functio addere(numerus a, numerus b) → numerus { summa(2, 3) }");
}

#[test]
fn non_head_sum_identifiers_stay_ordinary() {
    let _ = parse_ok_la("functio f() → numerus { sit numerus summa ← 2 redde summa }");
    // Known-good lambda spelling named `sum` (closure parameter position).
    let _ = parse_ok_la("sit _ summa ← functio (numerus a, numerus b) ∴ a + b");
    let _ = parse_ok_la("functio g(numerus summa) → numerus { redde summa }");
}

#[test]
fn legacy_reduction_heads_report_the_named_migration_issue() {
    for source in [
        "functio f(tensor<numerus, [4]> xs) → numerus { redde summa ex xs }",
        "functio f(tensor<numerus, [4]> xs) → numerus { redde maxima ex xs }",
        "functio f(tensor<numerus, [4]> xs) → numerus { redde minima ex xs vel 0 }",
    ] {
        crate::test_support::assert_parse_error_id_la(
            source,
            radix_diagnostics::DiagnosticId::ReductionLegacyHead,
        );
    }
}
