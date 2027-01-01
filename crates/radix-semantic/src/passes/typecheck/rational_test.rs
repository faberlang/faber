//! Frontend semantic typechecking tests for host-only `rational` / `rationalis`.

use crate::PassConfig;
use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::{
    analyze_source_la, analyze_source_with_config, assert_accepts_la, assert_rejects_with_id_la,
};
use radix_diagnostics::DiagnosticId;
use radix_hir::{HirItemKind, HirStatementKind};
use radix_types::{NumericWidth, Primitive, Type};

fn analyze_source_en(source: &str) -> crate::test_support::AnalyzedFixture {
    let mut config = PassConfig::base();
    config.locale_pack =
        Some(LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("en pack"));
    analyze_source_with_config(source, config)
}

fn first_function_ret_ty(fixture: &crate::test_support::AnalyzedFixture) -> Type {
    let hir = fixture.hir.as_ref().expect("hir");
    let fun = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .expect("function");
    let body = fun.body.as_ref().expect("body");
    let ty = body
        .statements
        .iter()
        .find_map(|stmt| match &stmt.kind {
            HirStatementKind::Return(Some(expr)) => expr.ty,
            _ => None,
        })
        .or_else(|| body.expr.as_ref().and_then(|e| e.ty))
        .expect("return expr type");
    fixture.types.get(ty).clone()
}

#[test]
fn rational_braced_construction_and_readonly_components() {
    for source in [
        "functio f() → rationalis { redde rationalis { numerator ← 1, denominator ← 2 } }",
        "functio f() → rationalis { redde rationalis {} }",
        "functio f(i64 n, u64 d) → rationalis { redde rationalis { numerator ← n, denominator ← d } }",
        "functio f(inf n, inf d) → rationalis { redde rationalis { numerator ← n, denominator ← d } }",
        "functio f(rationalis r) → rationalis { redde rationalis { numerator ← 5 } ex r }",
        "functio f(rationalis r) → rationalis { redde rationalis { denominator ← 7 } ex r }",
        "functio f(rationalis r) → inf { redde r.numerator }",
        "functio f(rationalis r) → inf { redde r.denominator }",
    ] {
        assert_accepts_la(source);
    }

    // Verify component projection types resolve to exact `inf`.
    for proj in ["r.numerator", "r.denominator"] {
        let fixture =
            analyze_source_la(&format!("functio f(rationalis r) → inf {{ redde {proj} }}"));
        assert!(fixture.is_ok(), "{proj}: {:?}", fixture.diagnostics);
        assert_eq!(
            first_function_ret_ty(&fixture),
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf),
            "{proj}"
        );
    }

    // Verify English locale braced construction works as well.
    let en = analyze_source_en(
        "fn f(i64 n, i64 d) → rational { return rational { numerator ← n, denominator ← d } }",
    );
    assert!(en.is_ok(), "en: {:?}", en.diagnostics);

    // Invalid braced constructions.
    assert_rejects_with_id_la(
        "functio f() → rationalis { redde rationalis { numerator ← 1 } }",
        DiagnosticId::MissingRequiredStructField,
    );
    assert_rejects_with_id_la(
        "functio f() → rationalis { redde rationalis { numerator ← 1, denominator ← 2, extra ← 3 } }",
        DiagnosticId::UnknownField,
    );
    assert_rejects_with_id_la(
        "functio f() → rationalis { redde rationalis { numerator ← 1, numerator ← 2, denominator ← 3 } }",
        DiagnosticId::DuplicateDefinition,
    );
    assert_rejects_with_id_la(
        "functio f(f64 n) → rationalis { redde rationalis { numerator ← n, denominator ← 1 } }",
        DiagnosticId::FieldInitializerTypeMismatch,
    );
    assert_rejects_with_id_la(
        "functio f(d64 n) → rationalis { redde rationalis { numerator ← n, denominator ← 1 } }",
        DiagnosticId::FieldInitializerTypeMismatch,
    );
    assert_rejects_with_id_la(
        "functio f(i64 x) → rationalis { redde rationalis { numerator ← 1 } ex x }",
        DiagnosticId::FieldInitializerTypeMismatch,
    );

    // Read-only components refuse writes and unknown reads.
    assert_rejects_with_id_la(
        "functio f(rationalis r) → inf { redde r.other }",
        DiagnosticId::UnknownField,
    );
    assert_rejects_with_id_la(
        "functio f(varia rationalis r) → vacuum { r.numerator ← 2 }",
        DiagnosticId::AssignmentToConstField,
    );
    assert_rejects_with_id_la(
        "functio f(varia rationalis r) → vacuum { r.denominator ← 3 }",
        DiagnosticId::AssignmentToConstField,
    );
    assert_rejects_with_id_la(
        "functio f(varia rationalis r) → vacuum { r.other ← 3 }",
        DiagnosticId::UnknownField,
    );
}

#[test]
fn rational_operators_and_refused_families() {
    for source in [
        "functio f(rationalis a, rationalis b) → rationalis { redde a + b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a - b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a * b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a / b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a ÷ b }",
        "functio f(rationalis a) → rationalis { redde -a }",
    ] {
        assert_accepts_la(source);
    }

    // Invalid operator families refuse with `RationalOperatorRefused`.
    for source in [
        "functio f(rationalis a, rationalis b) → rationalis { redde a % b }",
        "functio f(rationalis a, i64 b) → rationalis { redde a % b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a ∧ b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a ∨ b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a ⊻ b }",
        "functio f(rationalis a) → rationalis { redde a ⇐ 1 }",
        "functio f(rationalis a) → rationalis { redde a ⇒ 1 }",
        "functio f(rationalis a) → rationalis { redde a ⇐ -1 }",
        "functio f(rationalis a) → rationalis { redde ∼a }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.coniuncta(b) }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.modulata(b) }",
        "functio f(rationalis a) → rationalis { redde a.sinistrata(1) }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::RationalOperatorRefused);
    }
}

#[test]
fn rational_methods_powers_and_rounding_glyphs() {
    for source in [
        "functio f(rationalis r) → rationalis { redde r.abs() }",
        "functio f(rationalis r) → rationalis { redde r.sign() }",
        "functio f(rationalis r) → rationalis { redde r.negativa() }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.addita(b) }",
        "functio f(rationalis a, i64 b) → rationalis { redde a.addita(b) }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.subtracta(b) }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.multiplicata(b) }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.divisa(b) }",
        // Integer exponentiation including negative exponents and variables.
        "functio f(rationalis r) → rationalis { redde r.power(0) }",
        "functio f(rationalis r) → rationalis { redde r.power(3) }",
        "functio f(rationalis r) → rationalis { redde r.power(-3) }",
        "functio f(rationalis r, i64 n) → rationalis { redde r.power(n) }",
        "functio f(rationalis r, inf n) → rationalis { redde r.power(n) }",
        // Rounding glyphs and method twins yield exact `inf`.
        "functio f(rationalis r) → inf { redde ⌊r⌋ }",
        "functio f(rationalis r) → inf { redde ⌈r⌉ }",
        "functio f(rationalis r) → inf { redde ⌊r⌉ }",
        "functio f(rationalis r) → inf { redde r.floor() }",
        "functio f(rationalis r) → inf { redde r.ceiling() }",
        "functio f(rationalis r) → inf { redde r.round() }",
        "functio f(rationalis r) → inf { redde r.truncate() }",
    ] {
        assert_accepts_la(source);
    }

    // Check rounding glyph return type is `inf`.
    for expr in ["⌊r⌋", "⌈r⌉", "⌊r⌉", "r.truncate()"] {
        let fixture =
            analyze_source_la(&format!("functio f(rationalis r) → inf {{ redde {expr} }}"));
        assert!(fixture.is_ok(), "{expr}: {:?}", fixture.diagnostics);
        assert_eq!(
            first_function_ret_ty(&fixture),
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf),
            "{expr}"
        );
    }

    // Invalid exponent types are rejected with a named diagnostic.
    for source in [
        "functio f(rationalis r, f64 e) → rationalis { redde r.power(e) }",
        "functio f(rationalis r, d64 e) → rationalis { redde r.power(e) }",
        "functio f(rationalis r, rationalis e) → rationalis { redde r.power(e) }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::SemanticArgumentTypeMismatch);
    }

    // Wrong arity on rounding/exact methods refuses.
    assert_rejects_with_id_la(
        "functio f(rationalis r) → inf { redde r.floor(1) }",
        DiagnosticId::WrongNumberOfArguments,
    );
    assert_rejects_with_id_la(
        "functio f(rationalis r) → rationalis { redde r.power() }",
        DiagnosticId::WrongNumberOfArguments,
    );
}

#[test]
fn rational_comparisons_extrema_and_reductions() {
    // Strict, relative, fuzzy, and ordering comparisons across families in both orders.
    for op in ["≡", "≢", "≅", "≇", "≈", "≉", "≺", "≻", "≼", "≽"] {
        for (lhs, rhs, decls) in [
            ("a", "b", "rationalis a, rationalis b"),
            ("r", "x", "rationalis r, i64 x"),
            ("x", "r", "rationalis r, i64 x"),
            ("r", "u", "rationalis r, u64 u"),
            ("u", "r", "rationalis r, u64 u"),
            ("r", "n", "rationalis r, inf n"),
            ("n", "r", "rationalis r, inf n"),
            ("r", "d", "rationalis r, d64 d"),
            ("d", "r", "rationalis r, d64 d"),
            ("r", "y", "rationalis r, f64 y"),
            ("y", "r", "rationalis r, f64 y"),
            ("r", "z", "rationalis r, f32 z"),
            ("z", "r", "rationalis r, f32 z"),
            ("r", "m", "rationalis r, modulus<u64> m"),
            ("m", "r", "rationalis r, modulus<u64> m"),
            ("r", "s", "rationalis r, saturatus<i64> s"),
            ("s", "r", "rationalis r, saturatus<i64> s"),
        ] {
            let source = format!("functio f({decls}) → bivalens {{ redde {lhs} {op} {rhs} }}");
            assert_accepts_la(&source);
        }
    }

    // Invalid non-numeric comparisons reject with named diagnostics.
    assert_rejects_with_id_la(
        "functio f(rationalis r, textus t) → bivalens { redde r ≡ t }",
        DiagnosticId::EqualityExactTypesRequired,
    );
    assert_rejects_with_id_la(
        "functio f(rationalis r, textus t) → bivalens { redde r ≅ t }",
        DiagnosticId::NumericValueEqualityOperandsRequired,
    );
    assert_rejects_with_id_la(
        "functio f(rationalis r, textus t) → bivalens { redde r ≈ t }",
        DiagnosticId::NumericValueEqualityOperandsRequired,
    );
    assert_rejects_with_id_la(
        "functio f(rationalis r, textus t) → bivalens { redde r ≺ t }",
        DiagnosticId::SemanticNumericOperandsRequired011,
    );

    // Extrema (`⊓`, `⊔`, `.minimus()`, `.maximus()`).
    for source in [
        "functio f(rationalis a, rationalis b) → rationalis { redde a ⊓ b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a ⊔ b }",
        "functio f(rationalis a, i64 b) → rationalis { redde a ⊓ b }",
        "functio f(rationalis a, i64 b) → rationalis { redde a ⊔ b }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.minimus(b) }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.maximus(b) }",
        "functio f(lista<rationalis> xs, rationalis bound) → lista<rationalis> { redde xs.minimus(bound) }",
        "functio f(lista<rationalis> xs, rationalis bound) → lista<rationalis> { redde xs.maximus(bound) }",
    ] {
        assert_accepts_la(source);
    }

    // Exact sum/product reductions and list sum/extrema indices.
    for source in [
        "functio f(lista<rationalis> xs) → rationalis { redde xs.summa() }",
        "functio f(rationalis r) → rationalis { redde reducta via summa ex 0 ‥ 3 sit i { redde r } }",
        "functio f(rationalis r) → rationalis { redde reducta via factum ex 0 ‥ 3 sit i { redde r } }",
        "functio f(rationalis r) → rationalis { redde reducta via maxima ex 0 ‥ 3 sit i { redde r } }",
        "functio f(rationalis r) → rationalis { redde reducta via minima ex 0 ‥ 3 sit i { redde r } }",
        "functio f(lista<rationalis> xs) → signatus ∪ nihil { redde xs.argminima() }",
        "functio f(lista<rationalis> xs) → signatus ∪ nihil { redde xs.argmaxima() }",
    ] {
        assert_accepts_la(source);
    }
}

#[test]
fn rational_conversions_and_explicit_rounding() {
    // Valid exact widening, binary-float lift, and explicit rounding conversions.
    for source in [
        "functio f(i64 x) → rationalis { redde x ↦ rationalis }",
        "functio f(u64 x) → rationalis { redde x ↦ rationalis }",
        "functio f(inf x) → rationalis { redde x ↦ rationalis }",
        "functio f(d64 x) → rationalis { redde x ↦ rationalis }",
        "functio f(f64 x, rationalis fallback) → rationalis { redde x ↦ rationalis ⊥ fallback }",
        "functio f(f64 x) → rationalis ⇥ textus { redde x ↦ rationalis }",
        "functio f(rationalis r) → rationalis { redde r ↦ rationalis }",
        "functio f(rationalis r) → inf { redde r ↦ inf via floor }",
        "functio f(rationalis r) → inf { redde r ↦ inf via ceil }",
        "functio f(rationalis r) → inf { redde r ↦ inf via trunc }",
        "functio f(rationalis r) → inf { redde r ↦ inf via half_even }",
        "functio f(rationalis r) → f64 { redde r ↦ f64 via half_even }",
        "functio f(rationalis r) → f32 { redde r ↦ f32 via floor }",
        "functio f(rationalis r) → f64 { redde r ↦ f64 via ceil }",
        "functio f(rationalis r) → f64 { redde r ↦ f64 via trunc }",
        "functio f(rationalis r) → i64 { redde r ↦ i64 via floor ⊥ 0 }",
        "functio f(rationalis r) → insignatus { redde r ↦ insignatus via trunc ⊥ 0 }",
        "functio f(rationalis r) → i32 ⇥ textus { redde r ↦ i32 via half_even }",
        "functio f(rationalis r) → d64 { redde r ↦ d64 via half_even ⊥ 0 }",
        "functio f(rationalis r) → modulus<u64> { redde r ↦ modulus<u64> via trunc }",
        "functio f(rationalis r) → saturatus<i64> { redde r ↦ saturatus<i64> via ceil }",
    ] {
        assert_accepts_la(source);
    }

    // Bare narrowing conversions without rounding hint refuse.
    for source in [
        "functio f(rationalis r) → i64 { redde r ↦ i64 }",
        "functio f(rationalis r) → i32 { redde r ↦ i32 }",
        "functio f(rationalis r) → inf { redde r ↦ inf }",
        "functio f(rationalis r) → f64 { redde r ↦ f64 }",
        "functio f(rationalis r) → f32 { redde r ↦ f32 }",
        "functio f(rationalis r) → d64 { redde r ↦ d64 }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::FloatToIntegerRequiresRounding);
    }

    // Implicit lossy narrowings (no `↦` conversion) refuse.
    assert_rejects_with_id_la(
        "functio f(rationalis r) → i64 { redde r }",
        DiagnosticId::ReturnTypeMismatch,
    );
    assert_rejects_with_id_la(
        "functio f(rationalis r) → f64 { redde r }",
        DiagnosticId::ReturnTypeMismatch,
    );

    // Invalid hints and unsupported pairings refuse with named diagnostics.
    assert_rejects_with_id_la(
        "functio f(rationalis r) → i64 { redde r ↦ i64 via le }",
        DiagnosticId::ConversionViaUnknownHint,
    );
    assert_rejects_with_id_la(
        "functio f(rationalis r) → bivalens { redde r ↦ bivalens }",
        DiagnosticId::UnsupportedConversion,
    );
    assert_rejects_with_id_la(
        "functio f(bivalens b) → rationalis { redde b ↦ rationalis }",
        DiagnosticId::UnsupportedConversion,
    );
    // Bounded integer rounding conversion without a handler refuses.
    assert_rejects_with_id_la(
        "functio f(rationalis r) → i64 { redde r ↦ i64 via floor }",
        DiagnosticId::FailableConversionRequiresHandler,
    );
}

#[test]
fn rational_one_arg_methods_match_scalar_argument_marker_contract() {
    fn error_diags(source: &str) -> Vec<(Option<DiagnosticId>, &str)> {
        let fixture = analyze_source_la(source);
        fixture
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| {
                (
                    d.diagnostic_id,
                    &source[d.span.start as usize..d.span.end as usize],
                )
            })
            .collect()
    }

    // Baseline scalar intrinsic contract on `i64.minimus(...)`.
    assert_eq!(
        error_diags("functio f(i64 a, i64 b) → i64 { redde a.minimus(varia b) }"),
        vec![(Some(DiagnosticId::CallMarkerOnReadOnly), "varia b")]
    );
    assert_eq!(
        error_diags("functio f(i64 a, i64 b) → i64 { redde a.minimus(copy b) }"),
        vec![(Some(DiagnosticId::ScalarAccessMarker), "b")]
    );
    assert_eq!(
        error_diags("functio f(i64 a, i64 b) → i64 { redde a.minimus(own b) }"),
        vec![(Some(DiagnosticId::OwnArgumentUnmarkedParameter), "b")]
    );

    // Ordinary rational peers (arithmetic and extrema).
    for method in [
        "addita",
        "subtracta",
        "multiplicata",
        "divisa",
        "minimus",
        "maximus",
    ] {
        let mut_src = format!(
            "functio f(rationalis a, rationalis b) → rationalis {{ redde a.{method}(varia b) }}"
        );
        assert_eq!(
            error_diags(&mut_src),
            vec![(Some(DiagnosticId::CallMarkerOnReadOnly), "varia b")],
            "{mut_src}"
        );
        let copy_src = format!(
            "functio f(rationalis a, rationalis b) → rationalis {{ redde a.{method}(copy b) }}"
        );
        assert_eq!(
            error_diags(&copy_src),
            vec![(Some(DiagnosticId::ScalarAccessMarker), "b")],
            "{copy_src}"
        );
        let own_src = format!(
            "functio f(rationalis a, rationalis b) → rationalis {{ redde a.{method}(own b) }}"
        );
        assert_eq!(
            error_diags(&own_src),
            vec![(Some(DiagnosticId::OwnArgumentUnmarkedParameter), "b")],
            "{own_src}"
        );
    }

    // Integer-widened rational peer arguments.
    assert_eq!(
        error_diags("functio f(rationalis a, i64 n) → rationalis { redde a.addita(varia n) }"),
        vec![(Some(DiagnosticId::CallMarkerOnReadOnly), "varia n")]
    );
    assert_eq!(
        error_diags("functio f(rationalis a, i64 n) → rationalis { redde a.addita(copy n) }"),
        vec![(Some(DiagnosticId::ScalarAccessMarker), "n")]
    );
    assert_eq!(
        error_diags("functio f(rationalis a, i64 n) → rationalis { redde a.addita(own n) }"),
        vec![(Some(DiagnosticId::OwnArgumentUnmarkedParameter), "n")]
    );

    // Integer exponent on `power` (parameter and constant literal).
    assert_eq!(
        error_diags("functio f(rationalis a, i64 n) → rationalis { redde a.power(varia n) }"),
        vec![(Some(DiagnosticId::CallMarkerOnReadOnly), "varia n")]
    );
    assert_eq!(
        error_diags("functio f(rationalis a, i64 n) → rationalis { redde a.power(copy n) }"),
        vec![(Some(DiagnosticId::ScalarAccessMarker), "n")]
    );
    assert_eq!(
        error_diags("functio f(rationalis a) → rationalis { redde a.power(copy 2) }"),
        vec![(Some(DiagnosticId::ScalarAccessMarker), "2")]
    );
    assert_eq!(
        error_diags("functio f(rationalis a, i64 n) → rationalis { redde a.power(own n) }"),
        vec![(Some(DiagnosticId::OwnArgumentUnmarkedParameter), "n")]
    );
    assert_eq!(
        error_diags(
            "functio f(rationalis a) → rationalis { varia i64 n ← 2\n sit rationalis c ← a.power(own n)\n redde c + n }"
        ),
        vec![(Some(DiagnosticId::UseAfterOwn), "n")]
    );

    // Optional `ref` read marker remains accepted on peers and exponents.
    for source in [
        "functio f(rationalis a, rationalis b) → rationalis { redde a.addita(de b) }",
        "functio f(rationalis a, i64 n) → rationalis { redde a.power(de n) }",
    ] {
        assert_accepts_la(source);
    }

    // Wrong arity on one-argument methods keeps `WrongNumberOfArguments`.
    for source in [
        "functio f(rationalis a) → rationalis { redde a.addita() }",
        "functio f(rationalis a, rationalis b) → rationalis { redde a.minimus(b, b) }",
        "functio f(rationalis a, i64 n) → rationalis { redde a.power(n, n) }",
    ] {
        assert_rejects_with_id_la(source, DiagnosticId::WrongNumberOfArguments);
    }
}
