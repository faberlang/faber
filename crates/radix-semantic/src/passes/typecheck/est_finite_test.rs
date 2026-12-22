#![cfg(feature = "private-tests")]
//! Float classification methods (`.finite()`, `.infinite()`, `.nan()`) and retirement
//! of the former `is finite` value-class exception.

use crate::test_support;
use radix_diagnostics::DiagnosticId;
use radix_types::{Primitive, Type};

fn analyze_source_en(source: &str) -> test_support::AnalyzedFixture {
    let pack =
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(pack);
    test_support::analyze_source_with_config(source, config)
}

fn analyze_ok_en(source: &str) -> test_support::AnalyzedFixture {
    let unit = analyze_source_en(source);
    assert!(
        unit.success(),
        "expected en analysis to succeed: {:?}",
        unit.diagnostics
    );
    unit
}

#[test]
fn float_classification_methods_typecheck_across_float_widths_and_policies() {
    let unit = analyze_ok_en(
        r"fn classify(
    f16 a,
    bf16 b,
    f32 c,
    f64 d,
    float e,
    trapping<f32> f,
    saturating<f32> g
) → bool {
    let bool r1 ← a.finite() and a.infinite() and a.nan()
    let bool r2 ← b.finite() and b.infinite() and b.nan()
    let bool r3 ← c.finite() and c.infinite() and c.nan()
    let bool r4 ← d.finite() and d.infinite() and d.nan()
    let bool r5 ← e.finite() and e.infinite() and e.nan()
    let bool r6 ← f.finite() and f.infinite() and f.nan()
    let bool r7 ← g.finite() and g.infinite() and g.nan()
    return r1 and r2 and r3 and r4 and r5 and r6 and r7
}
main {
    let bool ok ← classify(1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    print ok
}
",
    );
    let tys = test_support::entry_local_tys(&unit);
    assert_eq!(tys.len(), 1);
    assert_eq!(unit.types.get(tys[0]), &Type::Primitive(Primitive::Bool));
}

#[test]
fn float_classification_methods_reject_integer_and_string_receivers() {
    for source in [
        "fn bad(signed x) → bool { return x.finite() }",
        "fn bad(signed x) → bool { return x.infinite() }",
        "fn bad(signed x) → bool { return x.nan() }",
        "fn bad(string x) → bool { return x.finite() }",
    ] {
        let result = analyze_source_en(source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownMethod)),
            "non-float receiver must report UnknownMethod for {source}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn is_finite_is_no_longer_a_float_value_class() {
    let en = analyze_source_en("fn old(f64 x) → bool { return x ⊨ finite }");
    assert!(
        en.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownType)),
        "retired `is finite` must report UnknownType: {:?}",
        en.diagnostics
    );

    let la = test_support::analyze_source_la("functio old(f64 x) → bivalens { redde x ⊨ finitus }");
    assert!(
        la.diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownType)),
        "retired `est finitus` must report UnknownType: {:?}",
        la.diagnostics
    );
}

#[test]
fn float_classification_corpus_parses_with_english_pack() {
    let case = include_str!(
        "../../../../../corpus/behavior/est-finite/every-ieee-value-class-in-f64-and-f32/main.fab"
    );
    let source = case
        .split("+++ faber\n")
        .nth(1)
        .unwrap()
        .split("+++ text stdout")
        .next()
        .unwrap();
    analyze_ok_en(source);
}
