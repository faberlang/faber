//! Named refusal for bounded ASCII arguments that cannot widen into text slots.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};

fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

const ISSUE: &str = "bounded_ascii_requires_explicit_text_conversion";

fn assert_bounded_ascii_text_argument_rejected(source: &str) {
    let fixture = analyze_en(source);
    let diagnostic = fixture
        .result
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.kind == SemanticErrorKind::TypeMismatch
                && diagnostic.diagnostic_id
                    == Some(
                        radix_diagnostics::DiagnosticId::BoundedAsciiRequiresExplicitTextConversion,
                    )
        })
        .unwrap_or_else(|| {
            panic!(
                "missing named text-argument refusal: {:?}",
                fixture.result.diagnostics
            )
        });
    assert_eq!(crate::semantic_spec(diagnostic.kind).code, "SEM010");
}

#[test]
fn wide_bounded_ascii_method_argument_has_named_diagnostic() {
    assert_bounded_ascii_text_argument_rejected(
        "main {\n    let ascii<size 4> prefix ← 'wide'\n    print \"text\".starts_with(prefix)\n}\n",
    );
}

#[test]
fn wide_bounded_ascii_function_argument_has_named_diagnostic() {
    assert_bounded_ascii_text_argument_rejected(
        "fn accept(string value) {}\nmain {\n    let ascii<size 4> value ← 'wide'\n    accept(value)\n}\n",
    );
}

#[test]
fn diagnostic_issue_is_catalogued_in_every_embedded_locale_pack() {
    for locale in ["ar", "en", "hi", "la", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .unwrap_or_else(|error| panic!("{locale} locale pack failed to load: {error}"));
        let flat_code = radix_diagnostics::lookup_by_legacy("SEM010", Some(ISSUE))
            .expect("issue must be registered")
            .code();
        assert!(
            pack.diagnostics.contains_key(flat_code),
            "{locale} pack is missing {flat_code} (SEM010:{ISSUE})"
        );
    }
}

#[test]
fn one_character_ascii_still_widens_into_text_slots() {
    let fixture = analyze_en(
        "fn accept(string value) {}\nmain {\n    let ascii<size 1> one ← 'x'\n    accept(one)\n    print \"x\".starts_with(one)\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "unexpected diagnostics: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn wider_ascii_in_non_text_slots_keeps_the_general_argument_diagnostic() {
    let fixture = analyze_en(
        "fn accept(ascii<size 4> value) {}\nmain {\n    let ascii<size 4> one ← 'wide'\n    accept(one)\n}\n",
    );
    assert!(
        fixture.is_ok(),
        "unexpected diagnostics: {:?}",
        fixture.result.diagnostics
    );
}
