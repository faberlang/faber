#![cfg(feature = "private-tests")]
//! Companion unit tests for equality, approximate/fuzzy equality, and enum ordering.

use crate::passes::typecheck::test_support::{
    analyze_source_la, assert_accepts_la, assert_rejects_with_id_la,
};

#[test]
fn exact_equality_accepts_mismatched_integer_widths() {
    assert_accepts_la("functio eq(i32 a, i64 b) → bivalens { redde a ≡ b }");
    assert_accepts_la("functio eq(i32 a, i64 b) → bivalens { redde a ≅ b }");
}

#[test]
fn fuzzy_equality_rejects_same_typed_non_numeric_operands() {
    assert_rejects_with_id_la(
        "functio eq(textus a, textus b) → bivalens { redde a ≈ b }",
        radix_diagnostics::DiagnosticId::NumericValueEqualityOperandsRequired,
    );
    assert_accepts_la("functio eq(textus a, textus b) → bivalens { redde a ≅ b }");
}

#[test]
fn promoted_equality_admits_cross_carrier_text_but_fuzzy_does_not() {
    assert_accepts_la("functio eq(textus a, ascii b) → bivalens { redde a ≅ b }");
    assert_accepts_la("functio eq(ascii a, textus b) → bivalens { redde a ≇ b }");
    assert_rejects_with_id_la(
        "functio eq(textus a, ascii b) → bivalens { redde a ≈ b }",
        radix_diagnostics::DiagnosticId::NumericValueEqualityOperandsRequired,
    );
    assert_rejects_with_id_la(
        "functio eq(textus a, signatus b) → bivalens { redde a ≅ b }",
        radix_diagnostics::DiagnosticId::NumericValueEqualityOperandsRequired,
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

#[test]
fn equality_comparability_rejects_named_fields_but_not_identity() {
    let class = "genus Capsa { varia copia<signatus> res }\n";
    for op in ["≡", "≢"] {
        let source =
            format!("{class} functio eq(Capsa a, Capsa b) → bivalens {{ redde a {op} b }}");
        let result = analyze_source_la(&source);
        let args = &result.diagnostics;
        assert!(
            args.iter().any(|diag| {
                diag.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::EqualityFieldNotComparable)
                    && diag
                        .args
                        .iter()
                        .any(|arg| arg.name == "field" && arg.value == "res")
            }),
            "missing field diagnostic: {args:?}"
        );
    }
    assert_accepts_la(&format!(
        "{class} functio same(Capsa a) → bivalens {{ redde a ⊨ Capsa }}"
    ));
}

#[test]
fn equality_comparability_checks_specialized_generic_fields() {
    let declaration = "genus Capsa<T> { varia T res }\n";
    assert_rejects_with_id_la(
        &format!(
            "{declaration} functio eq(Capsa<copia<signatus>> a, Capsa<copia<signatus>> b) → bivalens {{ redde a ≡ b }}"
        ),
        radix_diagnostics::DiagnosticId::EqualityFieldNotComparable,
    );
    assert_accepts_la(&format!(
        "{declaration} functio eq(Capsa<signatus> a, Capsa<signatus> b) → bivalens {{ redde a ≢ b }}"
    ));
}

#[test]
fn equality_comparability_screens_union_payload_and_nested_class() {
    let source = "discretio Electio { Vacua, Plena { copia<signatus> res } }\n\
        genus Capsa { varia Electio value }\n\
        functio eq(Capsa a, Capsa b) → bivalens { redde a ≡ b }";
    assert_rejects_with_id_la(
        source,
        radix_diagnostics::DiagnosticId::EqualityFieldNotComparable,
    );
    let union = "discretio Electio { Vacua, Plena { copia<signatus> res } }\n\
        functio eq(Electio a, Electio b) → bivalens { redde a ≢ b }";
    assert_rejects_with_id_la(
        union,
        radix_diagnostics::DiagnosticId::EqualityFieldNotComparable,
    );
    assert_accepts_la(
        "discretio Electio { Vacua, Plena { signatus res } }\n\
        functio eq(Electio a, Electio b) → bivalens { redde a ≡ b }",
    );
}

#[test]
fn equality_comparability_checks_optional_records_and_preserves_nil_checks() {
    let class = "genus Capsa { varia copia<signatus> res }\n";
    assert_rejects_with_id_la(
        &format!(
            "{class} functio eq(Capsa ∪ nihil a, Capsa ∪ nihil b) → bivalens {{ redde a ≡ b }}"
        ),
        radix_diagnostics::DiagnosticId::EqualityFieldNotComparable,
    );
    assert_accepts_la(&format!(
        "{class} functio absent(Capsa ∪ nihil a) → bivalens {{ redde a ≡ nulla }}"
    ));
    assert_accepts_la(
        "genus Capsa { varia signatus res }\n\
        functio eq(Capsa ∪ nihil a, Capsa ∪ nihil b) → bivalens { redde a ≡ b }",
    );
}

#[test]
fn equality_comparability_rejects_deep_aliased_field() {
    let mut source = String::from("typus Level0 = copia<signatus>\n");
    for i in 1..=130 {
        source.push_str(&format!("typus Level{i} = lista<Level{}>\n", i - 1));
    }
    source.push_str("genus Capsa { varia Level130 res }\nfunctio eq(Capsa a, Capsa b) → bivalens { redde a ≢ b }");
    assert_rejects_with_id_la(
        &source,
        radix_diagnostics::DiagnosticId::EqualityFieldNotComparable,
    );
}

#[test]
fn equality_comparability_refuses_exhausted_walk_before_a_named_field() {
    // Each nullable layer is one `Option` node on the walk. 200 layers stay
    // inside the 256-node budget, so the comparable class admits; 260 exhaust
    // it while peeling wrappers, before the class's named field is reached.
    // The caller must reject that undecided walk even though it has no field
    // name to report.
    let source = |levels: usize| {
        let mut source =
            String::from("genus Capsa { varia signatus valor }\ntypus Level0 = Capsa\n");
        for i in 1..=levels {
            source.push_str(&format!("typus Level{i} = Level{} ∪ nihil\n", i - 1));
        }
        source.push_str(&format!(
            "functio eq(Level{levels} a, Level{levels} b) → bivalens {{ redde a ≡ b }}"
        ));
        source
    };
    assert_accepts_la(&source(200));
    let result = analyze_source_la(&source(260));
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::EqualityFieldNotComparable)
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "field" && arg.value == "?")
        }),
        "expected an unnamed comparability refusal: {:?}",
        result.diagnostics
    );
    let corpus = include_str!(
        "../../../../../../corpus/behavior/genus-equality/exhausted-walk-without-a-field-name-refuses-equality/main.fab"
    );
    let source = corpus
        .split_once("+++ faber\n")
        .expect("corpus faber section")
        .1;
    let result = crate::test_support::analyze_source_with_config(source, mir_clif_english());
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::EqualityFieldNotComparable)
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "field" && arg.value == "?")
        }),
        "corpus case must refuse the exhausted walk: {:?}",
        result.diagnostics
    );
}

#[test]
fn exact_integer_equality_accepts_policies_and_ranges_but_not_other_families() {
    for source in [
        "functio eq(saturatus<u8> a, modulus<u8> b) → bivalens { redde a ≡ b }",
        "functio eq(modulus<u8> a, saturatus<u16> b) → bivalens { redde a ≢ b }",
        "functio eq(saturatus<u8, 0 ‥ 200> a, u8 b) → bivalens { redde a ≡ b }",
    ] {
        assert_accepts_la(source);
    }
    for (source, id) in [
        (
            "functio eq(signatus a, d64 b) → bivalens { redde a ≡ b }",
            radix_diagnostics::DiagnosticId::EqualityExactTypesRequired,
        ),
        (
            "functio eq(b8 a, u8 b) → bivalens { redde a ≡ b }",
            radix_diagnostics::DiagnosticId::BitsOperandMismatch,
        ),
        (
            "functio eq(copy signatus a, signatus b) → bivalens { redde a ≡ b }",
            radix_diagnostics::DiagnosticId::ScalarAccessMarker,
        ),
    ] {
        assert_rejects_with_id_la(source, id);
    }
}

#[test]
fn equality_comparability_checks_anonymous_record_fields() {
    let config = || {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path("en"),
        )
        .expect("English locale");
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(pack);
        config
    };
    let corpus = include_str!(
        "../../../../../../corpus/behavior/genus-equality/record-with-non-comparable-field-refuses-equality/main.fab"
    );
    let source = corpus.split_once("+++ faber\n").unwrap().1;
    let result = crate::test_support::analyze_source_with_config(source, config());
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.diagnostic_id == Some(radix_diagnostics::DiagnosticId::EqualityFieldNotComparable)
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "field" && arg.value == "items")
        }),
        "{:?}",
        result.diagnostics
    );
    let good = source.replace("set<signed>", "signed").replace('≡', "≢");
    let result = crate::test_support::analyze_source_with_config(&good, config());
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}

/// English `MirClif` configuration, matching the corpus case's declared locale and lane.
fn mir_clif_english() -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    config
}

/// A non-unit upstream gradient reaches companions whose unused arguments are `void`.
#[test]
fn nonunit_upstream_gradient_corpus_analyzes_at_mir_clif() {
    let corpus = include_str!(
        "../../../../../../corpus/behavior/ad-activation/backward-nonunit-gradient/main.fab"
    );
    let (source, declared_stdout) = corpus
        .split_once("+++ faber\n")
        .expect("corpus faber section")
        .1
        .split_once("\n+++ text stdout\n")
        .expect("corpus stdout section");
    let result = crate::test_support::analyze_source_with_config(source, mir_clif_english());
    assert!(
        result.is_ok(),
        "non-unit upstream gradient corpus refused: {:?}",
        result.diagnostics
    );
    assert_eq!(
        declared_stdout, "1.0\n0.5\n0.25\n2.0\n0.0\n2.0\ntrue\n1.0\n",
        "the corpus stdout oracle still declares the doubled, non-unit gradients"
    );
}

/// The refusal control: `≡` still rejects a `void` operand, including two equal unit types.
#[test]
fn equality_with_void_operand_still_refuses() {
    for source in [
        "main {\n    print nil() ≡ 0.0\n}\nfn nil() → void { pass }\n",
        "main {\n    print nil() ≡ nil()\n}\nfn nil() → void { pass }\n",
        "main {\n    print 0.0 ≡ nil()\n}\nfn nil() → void { pass }\n",
    ] {
        let result = crate::test_support::analyze_source_with_config(source, mir_clif_english());
        assert!(
            !result.is_ok(),
            "expected void equality operand to be rejected: {source}"
        );
        assert!(
            result.diagnostics.iter().any(|diag| {
                diag.is_error()
                    && diag.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::EqualityExactTypesRequired)
            }),
            "expected an exact-equality type mismatch, got {:?}",
            result.diagnostics
        );
    }
}
