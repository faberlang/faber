#![cfg(feature = "private-tests")]
//! prior work: a float or decimal does not convert to an integer bare.
//! The rounding is named with `via floor|ceil|half_even|trunc`; the hint is
//! refused on every other pairing.

use crate::test_support;

const REQUIRES: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding;
const UNKNOWN_HINT: radix_diagnostics::DiagnosticId =
    radix_diagnostics::DiagnosticId::ConversionViaUnknownHint;

const INTEGER_TARGETS: [&str; 12] = [
    "signatus",
    "i8",
    "i16",
    "i32",
    "i64",
    "u8",
    "u16",
    "u32",
    "u64",
    "modulus<u8>",
    "saturatus<u8>",
    "exactus<u8, 0‥8>",
];

#[test]
fn bare_float_to_every_integer_target_is_the_named_error() {
    for source in ["f64", "f32", "fractus"] {
        for target in INTEGER_TARGETS {
            test_support::assert_rejects_with_id_la(
                &format!("functio r({source} x) → {target} {{ redde x ↦ {target} }}"),
                radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding,
            );
        }
    }
}

#[test]
fn variable_f32_to_i64_requires_a_rounding_word() {
    test_support::assert_rejects_with_id_la(
        "functio r(f32 x) → i64 ⇥ textus { redde x ↦ i64 }",
        REQUIRES,
    );
    test_support::assert_accepts_la("functio r(f32 x) → i64 ⇥ textus { redde x ↦ i64 via trunc }");
}

#[test]
fn bare_decimal_to_every_integer_target_is_the_named_error() {
    for target in INTEGER_TARGETS {
        test_support::assert_rejects_with_id_la(
            &format!("functio r(d64 x) → {target} {{ redde x ↦ {target} }}"),
            radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding,
        );
    }
}

#[test]
fn named_error_help_names_the_glyphs_and_the_via_forms() {
    let result = test_support::analyze_source_la("functio r(f64 x) → i64 { redde x ↦ i64 }");
    let err = result
        .diagnostics
        .iter()
        .find(|e| {
            e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::FloatToIntegerRequiresRounding)
        })
        .expect("expected FloatToIntegerRequiresRounding diagnostic");
    let help =
        crate::catalog_semantic::semantic_help_for_id(err.diagnostic_id, err.kind, &err.args)
            .expect("catalog carries help for the rounding error");
    for needle in [
        "⌊x⌋",
        "⌈x⌉",
        "⌊x⌉",
        "via floor",
        "via ceil",
        "via half_even",
        "via trunc",
    ] {
        assert!(help.contains(needle), "help must name {needle}: {help}");
    }
}

#[test]
fn each_rounding_hint_is_accepted_on_float_to_integer() {
    for hint in ["floor", "ceil", "half_even", "trunc"] {
        for source in ["f64", "f32", "d64"] {
            test_support::assert_accepts_la(&format!(
                "functio r({source} x) → i64 ⇥ textus {{ redde x ↦ i64 via {hint} }}"
            ));
        }
    }
}

#[test]
fn rounding_hint_is_accepted_on_every_integer_target() {
    for target in INTEGER_TARGETS {
        test_support::assert_accepts_la(&format!(
            "functio r(f64 x) → {target} ⇥ textus {{ redde x ↦ {target} via floor }}"
        ));
        test_support::assert_accepts_la(&format!(
            "functio r(d64 x) → {target} ⇥ textus {{ redde x ↦ {target} via half_even }}"
        ));
    }
}

#[test]
fn rounding_hint_is_refused_off_the_float_to_integer_pairing() {
    for (param, target) in [
        ("i64 n", "i32"),
        ("textus s", "i64"),
        ("textus s", "f64"),
        ("i64 n", "f64"),
        ("f64 x", "f32"),
        ("d64 x", "f64"),
        ("f64 x", "d64"),
        ("i64 n", "d64"),
    ] {
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio r({param}) → {target} ⇥ textus {{ redde {} ↦ {target} via floor }}",
                param.split(' ').nth(1).unwrap()
            ),
            radix_diagnostics::DiagnosticId::ConversionViaUnknownHint,
        );
    }
}

/// prior work: a literal float is rounded by the `via` mode before the
/// static fit check, so `255.5 ↦ u8 via half_even` (256) is failable while
/// `255.5 ↦ u8 via floor` (255) is not. A literal that fits after rounding
/// needs no handler; one that does not is the failable-conversion diagnostic.
#[test]
fn literal_float_failability_follows_the_rounding_mode() {
    const MODES: [&str; 4] = ["floor", "ceil", "half_even", "trunc"];
    // Literal and its rounded value under floor, ceil, half_even, trunc.
    let rows: [(&str, [i128; 4]); 6] = [
        ("2.5", [2, 3, 2, 2]),
        ("3.5", [3, 4, 4, 3]),
        ("-2.5", [-3, -2, -2, -2]),
        ("-0.5", [-1, 0, 0, 0]),
        ("255.5", [255, 256, 256, 255]),
        ("256.0", [256, 256, 256, 256]),
    ];
    let targets: [(&str, i128, i128); 3] = [
        ("u8", 0, 255),
        ("i8", -128, 127),
        ("i32", i128::from(i32::MIN), i128::from(i32::MAX)),
    ];
    for (literal, rounded) in rows {
        for (mode, value) in MODES.iter().zip(rounded) {
            for (target, lo, hi) in targets {
                let source =
                    format!("functio r() → {target} {{ redde {literal} ↦ {target} via {mode} }}");
                if (lo..=hi).contains(&value) {
                    test_support::assert_accepts_la(&source);
                } else {
                    test_support::assert_rejects_with_id_la(
                        &source,
                        radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
                    );
                }
            }
        }
    }
}

#[test]
fn convert_assign_takes_the_rounding_hint_of_the_explicit_form() {
    // prior work: `a ↤ x via R ⊥ d` is `a ← x ↦ T via R ⊥ d`.
    for hint in ["floor", "ceil", "half_even", "trunc"] {
        test_support::assert_accepts_la(&format!(
            "functio r(f64 x) → i32 {{ sit i32 a ↤ x via {hint} ⊥ 0 redde a }}"
        ));
        test_support::assert_accepts_la(&format!(
            "functio r(f64 x) → i32 ⇥ textus {{ varia i32 a ← 0 a ↤ x via {hint} redde a }}"
        ));
    }
}

#[test]
fn rounding_row_verdict_covers_both_classifications() {
    use super::convert::rounding_conversion_issue;
    for from_real in [false, true] {
        for to_integer in [false, true] {
            let needs_rounding = from_real && to_integer;
            assert_eq!(
                rounding_conversion_issue(from_real, to_integer, false),
                needs_rounding.then_some(REQUIRES)
            );
            assert_eq!(
                rounding_conversion_issue(from_real, to_integer, true),
                (!needs_rounding).then_some(UNKNOWN_HINT)
            );
        }
    }
}

#[test]
fn symbolic_rounding_defers_only_the_policy_presence_check() {
    use crate::Primitive;
    use radix_lexer::{Interner, Span};
    use radix_target::Target;

    let mut interner = Interner::new();
    let policy = interner.intern(&radix_types::spell_explicit_policy("V"));
    let unknown = interner.intern("V");
    let floor = interner.intern("floor");
    let resolver = crate::Resolver::new();
    let mut types = crate::TypeTable::new();
    let real = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let integer = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let mut checker =
        super::TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    let span = Span::new(0, 1);
    assert_eq!(
        checker.check_rounding_conversion(real, integer, &[policy], span),
        Ok(true)
    );
    assert_eq!(
        checker.check_rounding_conversion(real, integer, &[unknown], span),
        Err(())
    );
    assert_eq!(
        checker.check_rounding_conversion(integer, integer, &[policy], span),
        Ok(false)
    );
    assert_eq!(
        checker.check_rounding_conversion(integer, integer, &[floor], span),
        Err(())
    );
}

fn kernel_rounding_diagnostics(statement: &str) -> Vec<crate::SemanticError> {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale pack"),
    );
    let source = format!(
        "@ kernel\n@ public\nfn rounding(tensor<f32, [4]> x, mut tensor<i32, [4]> integers) → void {{\n\
         for from x at [i] thread lane let v {{ {statement} }}\n}}\nmain {{}}"
    );
    test_support::analyze_source_with_config(&source, config)
        .result
        .diagnostics
}

#[test]
fn host_kernel_typed_rounding_conversion_requires_handler() {
    for method in ["round", "floor"] {
        let binding = format!("let f32 rounded ← v.{method}()");
        let handled = kernel_rounding_diagnostics(&format!(
            "{binding}\nintegers[[i]] ← rounded ↦ i32 via half_even ⊥ 0"
        ));
        assert!(handled.iter().all(|e| !e.is_error()), "{handled:?}");
        let unhandled = kernel_rounding_diagnostics(&format!(
            "{binding}\nintegers[[i]] ← rounded ↦ i32 via half_even"
        ));
        assert!(
            unhandled.iter().any(|e| e.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler)),
            "{unhandled:?}"
        );
    }
}

#[test]
fn host_kernel_direct_rounding_conversion_is_rejected() {
    for method in ["round", "floor"] {
        for recovery in ["", " ⊥ 0"] {
            let diagnostics = kernel_rounding_diagnostics(&format!(
                "integers[[i]] ← v.{method}() ↦ i32 via half_even{recovery}"
            ));
            assert!(
                diagnostics
                    .iter()
                    .any(|e| e.diagnostic_id == Some(UNKNOWN_HINT)),
                "{method}{recovery}: {diagnostics:?}"
            );
        }
    }
}

#[test]
fn scalar_rounding_corpus_analysis() {
    let corpus =
        include_str!("../../../../../corpus/behavior/host-kernel/scalar-rounding/main.fab");
    let source = corpus.split_once("+++ faber\n").unwrap().1;
    let source = source.split("\n+++ ").next().unwrap();
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("English locale"),
    );
    let result = test_support::analyze_source_with_config(source, config);
    assert!(result.is_ok(), "{:?}", result.diagnostics);
}
