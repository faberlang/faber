#![cfg(feature = "private-tests")]
//! Typechecking laws for `<via V>` policy parameters in `reducta via`, `scan via`,
//! and `ordinata via` heads.

use crate::SemanticErrorKind;
use crate::test_support::{
    analyze_and_get_diagnostics_la, assert_accepts_la, assert_rejects_with_id_la,
};
use radix_diagnostics::DiagnosticId;

#[test]
fn via_param_reduce_accepts_numeric_and_predicate_templates_with_expected_type() {
    assert_accepts_la(
        r"
@ publica
functio fold_scalar<via Op>(tensor<f32, [4]> xs) → f32 {
    redde reducta via Op ex xs
}

@ publica
functio fold_bool_source<via Op>(tensor<bivalens, [4]> xs) → bivalens {
    redde reducta via Op ex xs
}

@ publica
functio fold_predicate_body<via Op>(tensor<f32, [4]> xs) → signatus {
    redde reducta via Op ex xs sit x { redde x ≻ 0.0 }
}

@ publica
functio fold_optional_expected<via Op>(tensor<f32, [4]> xs) → f32 ∪ nihil {
    redde reducta via Op ex xs
}

@ publica
functio fold_optional_then_coalesce<via Op>(tensor<f32, [4]> xs) → f32 {
    sit f32 ∪ nihil raw ← reducta via Op ex xs
    redde raw vel 0.0
}

@ publica
functio fold_rows_coalesce_each<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v } vel singula 0.0
}

@ publica
functio fold_rows<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<f32, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v }
}

@ publica
functio fold_rows_predicate<magnitudo R, magnitudo C, via Op>(tensor<f32, [R, C]> x) → tensor<bivalens, [R]> {
    redde reducta via Op ex x apud [r, c] pro r sit v { redde v ≻ 0.0 }
}

@ publica
functio fold_range_body<via Op>(signatus n) → signatus {
    redde reducta via Op ex 0 ‥ n sit k { redde k }
}

@ publica
functio fold_range_direct<via Op>(signatus n) → signatus {
    redde reducta via Op ex 0 ‥ n
}
",
    );
}

#[test]
fn via_param_reduce_without_expected_type_is_refused() {
    for source in [
        r"
@ publica
functio missing_local<via Op>(tensor<f32, [4]> xs) {
    sit _ out ← reducta via Op ex xs
}
",
        r"
@ publica
functio missing_stmt<via Op>(tensor<f32, [4]> xs) {
    reducta via Op ex xs
}
",
        r"
@ publica
functio missing_range<via Op>(signatus n) {
    sit _ out ← reducta via Op ex 0 ‥ n sit k { redde k }
}
",
    ] {
        let diagnostics = analyze_and_get_diagnostics_la(source);
        assert!(
            diagnostics.iter().any(|d| {
                d.kind == SemanticErrorKind::LoweringError
                    && d.diagnostic_id == Some(DiagnosticId::ReductionParamRequiresExpectedType)
            }),
            "expected ReductionParamRequiresExpectedType, got: {diagnostics:?}"
        );
    }
}

#[test]
fn via_param_scan_accepts_numeric_and_predicate_templates_with_expected_type() {
    assert_accepts_la(
        r"
@ publica
@ nucleum
functio scan_same<via Op>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v }
}

@ publica
@ nucleum
functio scan_widened<via Op>(tensor<i8, [4]> xs) → tensor<i64, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v }
}

@ publica
@ nucleum
functio scan_predicate_bool<via Op>(tensor<f32, [4]> xs) → tensor<bivalens, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v ≻ 0.0 }
}

@ publica
@ nucleum
functio scan_predicate_count<via Op>(tensor<f32, [4]> xs) → tensor<i32, [4]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v ≻ 0.0 }
}
",
    );
}

#[test]
fn via_param_scan_requires_expected_type_and_preserves_shape() {
    let missing_expected = r"
@ publica
@ nucleum
functio scan_inferred<via Op>(tensor<f32, [4]> xs) {
    sit _ out ← scan via Op ex xs apud [i] filum lane sit v { redde v }
}
";
    let diagnostics = analyze_and_get_diagnostics_la(missing_expected);
    assert!(
        diagnostics.iter().any(|d| {
            d.kind == SemanticErrorKind::LoweringError
                && d.diagnostic_id == Some(DiagnosticId::ReductionParamRequiresExpectedType)
        }),
        "expected ReductionParamRequiresExpectedType, got: {diagnostics:?}"
    );

    let shape_mismatch = r"
@ publica
@ nucleum
functio scan_wrong_shape<via Op>(tensor<f32, [4]> xs) → tensor<f32, [8]> {
    redde scan via Op ex xs apud [i] filum lane sit v { redde v }
}
";
    let mismatch_diagnostics = analyze_and_get_diagnostics_la(shape_mismatch);
    assert!(
        !mismatch_diagnostics.is_empty(),
        "scan shape mismatch should still be rejected when op is a policy param"
    );
    assert!(
        mismatch_diagnostics
            .iter()
            .all(|d| d.diagnostic_id != Some(DiagnosticId::ReductionParamRequiresExpectedType)),
        "concrete mismatched tensor shape should not report missing expected type: {mismatch_diagnostics:?}"
    );
}

#[test]
fn via_param_sort_accepts_keyless_and_keyed_templates() {
    assert_accepts_la(
        r"
genus Item {
    sit signatus score
}

@ publica
functio sort_plain<via Dir>(lista<signatus> xs) → lista<signatus> {
    redde ordinata via Dir ex xs
}

@ publica
functio sort_by_score<via Dir>(lista<Item> items) → lista<Item> {
    redde ordinata via Dir ex items sit x { redde x.score }
}
",
    );
}

#[test]
fn via_param_undeclared_and_concrete_scan_prima_still_reject() {
    assert_rejects_with_id_la(
        r"
@ publica
functio bad_reduce(tensor<f32, [4]> xs) → f32 {
    redde reducta via bogus ex xs
}
",
        DiagnosticId::ReductionUnknownOperator,
    );
    assert_rejects_with_id_la(
        r"
@ publica
@ nucleum
functio bad_scan(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via bogus ex xs apud [i] filum lane sit v { redde v }
}
",
        DiagnosticId::ScanUnknownOperator,
    );
    assert_rejects_with_id_la(
        r"
@ publica
functio bad_sort(lista<signatus> xs) → lista<signatus> {
    redde ordinata via bogus ex xs
}
",
        DiagnosticId::SortUnknownDirection,
    );
    assert_rejects_with_id_la(
        r"
@ publica
@ nucleum
functio scan_concrete_prima<via V>(tensor<f32, [4]> xs) → tensor<f32, [4]> {
    redde scan via prima ex xs apud [i] filum lane sit v { redde v }
}
",
        DiagnosticId::ScanOperatorUnsupported,
    );
}

/// The corpus case `scan/scan-rejects-unsupported-operator-names-and-missing-required-clauses-1`
/// declares E1052: under its `la` pack `argmax` is no operator word, so the parser admits it as a
/// policy parameter, and this pass refuses it because the enclosing function declares none.
#[test]
fn scan_corpus_fixture_with_an_undeclared_operator_word_reports_scan_unknown_operator() {
    let fixture = include_str!(
        "../../../../../corpus/behavior/scan/scan-rejects-unsupported-operator-names-and-missing-required-clauses-1/main.fab"
    );
    let source = fixture.split_once("+++ faber\n").expect("faber section").1;
    let parsed = radix_parser::parse(crate::test_support::lex_latin(source));
    assert!(parsed.errors.is_empty(), "{:?}", parsed.errors);

    let diagnostics = analyze_and_get_diagnostics_la(source);
    let codes: Vec<_> = diagnostics
        .iter()
        .filter(|err| err.is_error())
        .map(|err| {
            err.diagnostic_id
                .map_or_else(|| "?".to_owned(), |id| id.to_string())
        })
        .collect();
    assert_eq!(codes, vec!["E1052"], "{diagnostics:?}");
    assert_eq!(
        diagnostics[0].diagnostic_id,
        Some(DiagnosticId::ScanUnknownOperator)
    );
    let word = source.find("argmax").expect("operator word") as u32;
    assert_eq!(
        diagnostics[0].span,
        radix_lexer::Span::new(word, word + "argmax".len() as u32),
        "the operator word is blamed"
    );
}
