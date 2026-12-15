//! Typecheck pins for the retired `via Bits` hint (prior work, ruling
//! 1dce2442 C3 ADDITION 1): every spelling is the named retirement
//! diagnostic, and the `bN` replacements type.

use crate::test_support;
use radix_diagnostics::DiagnosticId;

#[test]
fn via_bits_is_retired_for_every_pair() {
    for (param, ret, body) in [
        ("u32 n", "f32", "n ↦ f32 via Bits"),
        ("f32 x", "u32", "x ↦ u32 via Bits"),
        ("u64 n", "f64", "n ↦ f64 via Bits"),
        ("f64 x", "u64", "x ↦ u64 via Bits"),
        ("u16 n", "f16", "n ↦ f16 via Bits"),
        ("f16 x", "u16", "x ↦ u16 via Bits"),
        ("u16 n", "bf16", "n ↦ bf16 via Bits"),
        ("bf16 x", "u16", "x ↦ u16 via Bits"),
        ("u16 n", "f32", "n ↦ f32 via Bits"),
        ("u32 n", "f64", "n ↦ f64 via Bits"),
        ("d64 n", "f32", "n ↦ f32 via Bits"),
        ("inf a", "f32", "a ↦ f32 via Bits"),
    ] {
        test_support::assert_rejects_with_id_la(
            &format!("functio bits({param}) → {ret} {{ redde {body} }}"),
            radix_diagnostics::DiagnosticId::ConversionViaBitsRetired,
        );
    }
}

#[test]
fn retirement_help_names_the_bn_replacement() {
    let err = crate::SemanticError::from_id(
        DiagnosticId::ConversionViaBitsRetired,
        crate::error::SemanticErrorKind::ConversionInvalid,
        test_support::test_span(),
    );
    let help =
        crate::catalog_semantic::semantic_help_for_id(err.diagnostic_id, err.kind, &err.args)
            .expect("catalog carries help for the retirement");
    assert!(
        help.contains("↦ b32"),
        "help names the bN replacement: {help}"
    );
    assert!(
        help.contains("u16 ↦ b16 ↦ f16"),
        "help shows the number route: {help}"
    );
}

// --- CTR-02: channel contract for the builtin `Bits` rows ---
//
// A `↦ bN` reinterpretation is a total conversion: a bare `↦` in a failable
// function needs no inline recovery and composes no failure channel, whatever
// the alternate-exit payload. And a builtin row (no conversion function, hence no
// declared `⇥ E`) never admits failable-call propagation through the registry
// seam — the SEM010-shaped absence diagnostic is retained.

use super::TypeChecker;
use crate::scope::ConversionPair;
use crate::{FuncSig, NumericWidth, Primitive, Resolver, TypeTable};
use radix_lexer::{Interner, Span};
use radix_target::Target;

#[test]
fn bits_builtin_row_carries_no_declared_channel() {
    // A compiler-shipped builtin row has no conversion function and therefore
    // no declared `⇥ E` channel: the registry seam must not turn it into a
    // failable-call conversion.
    let mut types = TypeTable::new();
    let mut resolver = Resolver::new();
    let interner = Interner::new();
    let u32 = types.sized_numeric(Primitive::Int, NumericWidth::U32);
    let f32 = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    resolver
        .register_builtin_conversion(ConversionPair::new(u32, f32), Span::new(1, 2))
        .expect("builtin row enrollment");

    let mut checker = TypeChecker::new(&resolver, &mut types, Some(&interner), Target::HirRust);
    checker.body.error_sink = Some(super::ErrorSink::Function(f32));
    let vacuum = checker.vacuum_type();
    let sig = FuncSig {
        type_params: Vec::new(),
        params: Vec::new(),
        ret: vacuum,
        err: Some(u32),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let admitted = checker.reject_failable_call(&sig, crate::test_support::test_span());
    assert!(!admitted);
    assert_eq!(
        checker.expr_handoff.pending_conversion, None,
        "a builtin row must not select a conversion function"
    );
    let err = checker
        .errors
        .iter()
        .find(|diag| {
            diag.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::FailableCallConversionAbsent)
        })
        .expect("SEM010-shaped absence diagnostic retained");
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "source" && arg.value == "u32")
    );
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "destination" && arg.value == "f32")
    );
}

#[test]
fn conversio_unclaimed_hint_refusals_match_assignment() {
    for (hint, id) in [
        ("Bits", DiagnosticId::ConversionViaBitsRetired),
        ("unrecognized", DiagnosticId::ConversionViaUnknownHint),
    ] {
        for source in [
            format!("incipit {{ sit _ x ← 1 ↦ i32 via {hint} }}"),
            format!("incipit {{ varia i32 x ← 0\n x ↤ 1 via {hint} }}"),
        ] {
            test_support::assert_rejects_with_id_la(&source, id);
        }
    }
}

#[test]
fn conversion_via_rejects_unclaimed_and_non_policy_names() {
    for hint in ["Unknown", "T", "value", "V"] {
        for body in [
            format!("sit _ result ← value ↦ i32 via {hint}"),
            format!("varia i32 result ← 0\n result ↤ value via {hint}"),
        ] {
            let source = format!(
                "functio other<via V>() {{ }}\nfunctio test<T>(i32 value) {{ {body} }}\nincipit {{ }}"
            );
            let fixture = test_support::analyze_source_la(&source);
            let error = fixture
                .result
                .diagnostics
                .iter()
                .find(|error| {
                    error.diagnostic_id
                        == Some(radix_diagnostics::DiagnosticId::ConversionViaUnknownHint)
                })
                .expect("unclaimed conversion hint must be rejected");
            assert_eq!(error.kind, crate::SemanticErrorKind::ConversionInvalid);
            assert_eq!(
                &source[error.span.start as usize..error.span.end as usize],
                hint
            );
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "hint" && arg.value == hint)
            );
        }
    }
}

#[test]
fn conversion_via_reference_scope_rejections_name_the_authored_word() {
    for (case, hint, locale) in [
        (
            include_str!(
                "../../../../../corpus/reference/reject/conversion-via-type-value-en/main.fab"
            ),
            "T",
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/reject/conversion-via-scope-assign-en/main.fab"
            ),
            "V",
            "en",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/reject/conversion-via-type-value-la/main.fab"
            ),
            "T",
            "la",
        ),
        (
            include_str!(
                "../../../../../corpus/reference/reject/conversion-via-scope-assign-la/main.fab"
            ),
            "V",
            "la",
        ),
    ] {
        let source = case.split_once("+++ faber\n").unwrap().1;
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                locale,
            ))
            .unwrap(),
        );
        let fixture = test_support::analyze_source_with_config(source, config);
        let diagnostic = fixture
            .result
            .diagnostics
            .iter()
            .find(|diagnostic| {
                diagnostic.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::ConversionViaUnknownHint)
            })
            .unwrap_or_else(|| panic!("{locale} {hint}: {:?}", fixture.result.diagnostics));
        assert_eq!(diagnostic.kind, crate::SemanticErrorKind::ConversionInvalid);
        assert_eq!(
            &source[diagnostic.span.start as usize..diagnostic.span.end as usize],
            hint
        );
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "hint" && arg.value == hint)
        );
    }
}
