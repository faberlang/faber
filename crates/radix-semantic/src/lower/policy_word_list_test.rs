//! A store-policy word around a list is refused with its own issue in every
//! reader spelling.
//!
//! The parser classifies the built-in head from the active reader pack, so the
//! authored English `list<int>` and the canonical Latin `lista<numerus>` both
//! report `ranged_list_policy_word`; neither falls through to the policy word's
//! width-shape issue, which is reserved for a width argument that is not a list.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;
use radix_target::Target;

const EXPECTED: DiagnosticId = DiagnosticId::RangedListPolicyWord;

fn analyze(source: &str, locale: &str) -> AnalyzedFixture {
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
            .expect("installed locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn assert_policy_word_around_a_list(locale: &str, source: &str, shape: DiagnosticId) {
    let fixture = analyze(source, locale);
    let ids: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter_map(|diag| diag.diagnostic_id)
        .collect();
    assert!(
        ids.contains(&EXPECTED),
        "{locale} {source:?} should report {EXPECTED:?}: {ids:?}"
    );
    assert!(
        !ids.contains(&shape),
        "{locale} {source:?} should not report {shape:?}: {ids:?}"
    );
}

#[test]
fn english_saturating_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "en",
        "main {\n    let saturating<list<int>, 1 … 3> xs ← [1]\n    print xs\n}\n",
        DiagnosticId::SaturatingWordWidthShape,
    );
}

#[test]
fn english_trapping_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "en",
        "main {\n    let trapping<list<int>, 1 … 3> xs ← [1]\n    print xs\n}\n",
        DiagnosticId::TrappingWordWidthShape,
    );
}

#[test]
fn english_wrapping_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "en",
        "main {\n    let wrapping<list<int>, 1 … 3> xs ← [1]\n    print xs\n}\n",
        DiagnosticId::ModularWordWidthShape,
    );
}

#[test]
fn latin_saturatus_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "la",
        "incipit {\n    sit saturatus<lista<numerus>, 1 … 3> xs ← [1]\n    nota xs\n}\n",
        DiagnosticId::SaturatingWordWidthShape,
    );
}
