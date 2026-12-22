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
use std::path::PathBuf;

const EXPECTED: DiagnosticId = DiagnosticId::RangedListPolicyWord;

const REFERENCE_CASE: &str =
    "../../corpus/reference/reject/list-t-size-lo-dot-dot-hi/ranged-length-policy-word-reject.fab";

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

/// The reference reject exemplar the nightly runs, split into its header and
/// Faber source.
fn reference_case_sections() -> (String, String) {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(REFERENCE_CASE);
    let text = std::fs::read_to_string(&path).expect("read the reference reject case");
    let (header, source) = text
        .split_once("+++ faber")
        .expect("the case carries a Faber section");
    (header.to_string(), source.to_string())
}

/// The nightly's exemplar refuses with exactly the code its header declares,
/// so the reference suite's missing-token report cannot recur.
#[test]
fn reference_reject_case_emits_its_declared_code() {
    let (header, source) = reference_case_sections();
    let declared = header
        .lines()
        .find_map(|line| {
            line.trim()
                .strip_prefix("diagnostic")
                .and_then(|rest| rest.trim_start().strip_prefix('='))
                .map(|code| code.trim().trim_matches('"'))
        })
        .and_then(DiagnosticId::from_code)
        .expect("the case declares a diagnostic code");
    assert_eq!(
        declared, EXPECTED,
        "the case must declare the ranged-list policy-word code"
    );
    let fixture = analyze(&source, "en");
    let ids: Vec<_> = fixture
        .diagnostics
        .iter()
        .filter(|diag| diag.is_error())
        .filter_map(|diag| diag.diagnostic_id)
        .collect();
    assert_eq!(
        ids,
        vec![EXPECTED],
        "the case must refuse with exactly its declared code"
    );
}

#[test]
fn english_saturating_around_a_list_in_a_parameter_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "en",
        "fn take(saturating<list<signed>, 1 … 3> xs) → signed {\n    return 0\n}\nmain { print 1 }\n",
        DiagnosticId::SaturatingWordWidthShape,
    );
}

#[test]
fn english_saturating_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "en",
        "main {\n    let saturating<list<signed>, 1 … 3> xs ← [1]\n    print xs\n}\n",
        DiagnosticId::SaturatingWordWidthShape,
    );
}

#[test]
fn english_trapping_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "en",
        "main {\n    let trapping<list<signed>, 1 … 3> xs ← [1]\n    print xs\n}\n",
        DiagnosticId::TrappingWordWidthShape,
    );
}

#[test]
fn english_wrapping_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "en",
        "main {\n    let wrapping<list<signed>, 1 … 3> xs ← [1]\n    print xs\n}\n",
        DiagnosticId::ModularWordWidthShape,
    );
}

#[test]
fn latin_saturatus_around_a_list_names_the_list_issue() {
    assert_policy_word_around_a_list(
        "la",
        "incipit {\n    sit saturatus<lista<signatus>, 1 … 3> xs ← [1]\n    nota xs\n}\n",
        DiagnosticId::SaturatingWordWidthShape,
    );
}
