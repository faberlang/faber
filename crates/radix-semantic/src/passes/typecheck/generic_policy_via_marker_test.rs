#![cfg(feature = "private-tests")]
//! Regression tests for omitting `via` on concrete policy arguments at call sites.

use radix_diagnostics::DiagnosticId;

use crate::locale::{LocalePack, workspace_locale_pack_path};
use crate::test_support::AnalyzedFixture;

fn en_pack() -> LocalePack {
    LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("English locale pack")
}

fn en_pass_config() -> crate::PassConfig {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(en_pack());
    config
}

fn assert_via_marker_required_with_suggestion(
    fixture: &AnalyzedFixture,
    expected_suggestion: &str,
) {
    assert!(
        fixture.is_err(),
        "expected failure with ViaMarkerRequired, got diagnostics: {:?}",
        fixture.result.diagnostics
    );
    assert!(
        !fixture
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownTypeName)),
        "must not report UnknownTypeName (E0779), got: {:?}",
        fixture.result.diagnostics
    );
    let diag = fixture
        .result
        .diagnostics
        .iter()
        .find(|diag| diag.diagnostic_id == Some(DiagnosticId::ViaMarkerRequired))
        .unwrap_or_else(|| {
            panic!(
                "expected ViaMarkerRequired (E1575), got: {:?}",
                fixture.result.diagnostics
            )
        });
    let suggestion = diag
        .args
        .iter()
        .find(|arg| arg.name == "suggestion")
        .map(|arg| arg.value.as_str());
    assert_eq!(
        suggestion,
        Some(expected_suggestion),
        "expected suggestion `{expected_suggestion}`, got: {:?}",
        diag.args
    );
}

#[test]
fn unmarked_concrete_policy_member_in_named_domain_emits_e1575_with_suggestion() {
    let fixture = crate::test_support::analyze_source_with_config(
        r"enum Mode { Fast, Safe }

fn tag<via P ∈ Mode>(signed x) → signed {
    return x
}

main {
    let signed y ← tag<Fast>(7)
}",
        en_pass_config(),
    );
    assert_via_marker_required_with_suggestion(&fixture, "via Fast");
}

#[test]
fn unmarked_concrete_policy_covers_latin_listed_unrestricted_mixed_and_forward_calls() {
    let latin_named = crate::test_support::analyze_source_la(
        r"ordo Modus { Celer, Tutus }

functio tag<via P ∈ Modus>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag<Celer>(7)
}",
    );
    assert_via_marker_required_with_suggestion(&latin_named, "via Celer");

    let listed = crate::test_support::analyze_source_with_config(
        r"fn tag<via P ∈ [fast, safe]>(signed x) → signed {
    return x
}

main {
    let signed y ← tag<fast>(7)
}",
        en_pass_config(),
    );
    assert_via_marker_required_with_suggestion(&listed, "via fast");

    let unrestricted = crate::test_support::analyze_source_la(
        r"functio tag<via V>(signatus x) → signatus {
    redde x
}

incipit {
    sit signatus y ← tag<summa>(7)
}",
    );
    assert_via_marker_required_with_suggestion(&unrestricted, "via summa");

    let mixed_positional = crate::test_support::analyze_source_with_config(
        r"enum Mode { Fast, Safe }

fn mix<T, via P ∈ Mode>(T x) → T {
    return x
}

main {
    let signed y ← mix<signed, Fast>(7)
}",
        en_pass_config(),
    );
    assert_via_marker_required_with_suggestion(&mixed_positional, "via Fast");

    let mixed_inferred_type = crate::test_support::analyze_source_with_config(
        r"enum Mode { Fast, Safe }

fn mix<T, via P ∈ Mode>(T x) → T {
    return x
}

main {
    let signed y ← mix<Fast>(7)
}",
        en_pass_config(),
    );
    assert_via_marker_required_with_suggestion(&mixed_inferred_type, "via Fast");

    let mixed_size_and_policy = crate::test_support::analyze_source_with_config(
        r"enum Mode { Fast, Safe }

fn mix<size N, via P ∈ Mode>(signed x) → signed {
    return x
}

main {
    let signed y ← mix<size 4, Fast>(7)
}",
        en_pass_config(),
    );
    assert_via_marker_required_with_suggestion(&mixed_size_and_policy, "via Fast");

    let forward_declared = crate::test_support::analyze_source_with_config(
        r"enum Mode { Fast, Safe }

main {
    let signed y ← tag<Fast>(7)
}

fn tag<via P ∈ Mode>(signed x) → signed {
    return x
}",
        en_pass_config(),
    );
    assert_via_marker_required_with_suggestion(&forward_declared, "via Fast");

    let forwarded_param = crate::test_support::analyze_source_la(
        r"functio inner<via W>(signatus x) → signatus {
    redde x
}

functio outer<via V>(signatus x) → signatus {
    redde inner<V>(x)
}",
    );
    assert_via_marker_required_with_suggestion(&forwarded_param, "via V");
}

#[test]
fn typed_method_receivers_require_policy_marker() {
    let prefix = r"enum Mode { Fast, Safe }
class Picker {
    fn tag<via P ∈ Mode>(signed x) → signed { return x }
    fn id<T>(T x) → T { return x }
}
";
    for body in [
        "return picker.tag<Fast>(7)",
        "let Picker local ← picker\n    return local.tag<Fast>(7)",
    ] {
        let source = format!("{prefix}\nfn testIt(Picker picker) → signed {{ {body} }}");
        let fixture = crate::test_support::analyze_source_with_config(&source, en_pass_config());
        assert_via_marker_required_with_suggestion(&fixture, "via Fast");
    }
    let marked =
        format!("{prefix}\nfn testIt(Picker picker) → signed {{ return picker.tag<via Fast>(7) }}");
    let fixture = crate::test_support::analyze_source_with_config(&marked, en_pass_config());
    assert!(
        !fixture.is_err(),
        "marked call failed: {:?}",
        fixture.result.diagnostics
    );

    let shadowed = format!(
        "{prefix}\nclass Other {{ fn tag<T>(T x) → T {{ return x }} }}\nfn testIt(Picker picker, Other other) → signed {{ let Other picker ← other\n return picker.tag<Fast>(7) }}"
    );
    let fixture = crate::test_support::analyze_source_with_config(&shadowed, en_pass_config());
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownTypeName)),
        "shadowing must select the type-only method: {:?}",
        fixture.result.diagnostics
    );
    assert!(
        !fixture
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ViaMarkerRequired)),
        "shadowed parameter must not supply method metadata: {:?}",
        fixture.result.diagnostics
    );

    let unknown = format!(
        "{prefix}\nfn testIt(Picker picker) → signed {{ return picker.id<NoSuchType>(7) }}"
    );
    let fixture = crate::test_support::analyze_source_with_config(&unknown, en_pass_config());
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownTypeName)),
        "expected E0779: {:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn unknown_type_at_type_slot_still_reports_unknown_type_name() {
    let non_policy_callee = crate::test_support::analyze_source_with_config(
        r"enum Mode { Fast, Safe }

fn id<T>(T x) → T {
    return x
}

main {
    let signed y ← id<Fast>(7)
}",
        en_pass_config(),
    );
    assert!(
        non_policy_callee
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownTypeName)),
        "expected UnknownTypeName (E0779) for non-policy callee, got: {:?}",
        non_policy_callee.result.diagnostics
    );

    let unknown_type_before_policy = crate::test_support::analyze_source_with_config(
        r"enum Mode { Fast, Safe }

fn mix<T, via P ∈ Mode>(T x) → T {
    return x
}

main {
    let signed y ← mix<NoSuchType, via Fast>(7)
}",
        en_pass_config(),
    );
    assert!(
        unknown_type_before_policy
            .result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownTypeName)),
        "expected UnknownTypeName (E0779) at type slot, got: {:?}",
        unknown_type_before_policy.result.diagnostics
    );
}

#[test]
fn explicit_policy_argument_filling_the_slot_keeps_unknown_type_in_type_slot() {
    for explicit in ["via Safe", "via _"] {
        let source = format!(
            "enum Mode {{ Fast, Safe }}

fn mix<T, via P ∈ Mode>(T x) → T {{
    return x
}}

main {{
    let signed y ← mix<Fast, {explicit}>(7)
}}"
        );
        let fixture = crate::test_support::analyze_source_with_config(&source, en_pass_config());
        assert!(
            fixture
                .result
                .diagnostics
                .iter()
                .any(|diag| diag.diagnostic_id == Some(DiagnosticId::UnknownTypeName)),
            "expected UnknownTypeName (E0779) for `<Fast, {explicit}>`, got: {:?}",
            fixture.result.diagnostics
        );
        assert!(
            !fixture
                .result
                .diagnostics
                .iter()
                .any(|diag| diag.diagnostic_id == Some(DiagnosticId::ViaMarkerRequired)),
            "must not report ViaMarkerRequired (E1575) for `<Fast, {explicit}>`, got: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn unmarked_concrete_policy_keeps_e1575_before_an_omitted_or_empty_marker() {
    for call in ["mix<Fast>(7)", "mix<signed, Fast>(7)"] {
        let fixture = crate::test_support::analyze_source_with_config(
            &format!(
                "enum Mode {{ Fast, Safe }}

fn mix<T, via P ∈ Mode>(T x) → T {{
    return x
}}

main {{
    let signed y ← {call}
}}"
            ),
            en_pass_config(),
        );
        assert_via_marker_required_with_suggestion(&fixture, "via Fast");
    }
}

/// The behavior corpus case must parse cleanly and be refused by the semantic pass with
/// `E1575`; an authoring slip in its source (such as a trailing comma in the `enum` body,
/// which the grammar refuses with `E0175`) would hide the diagnostic the case pins.
#[test]
fn corpus_case_rejects_policy_generic_unmarked_concrete_via_en_reports_e1575() {
    let source = include_str!(
        "../../../../../corpus/behavior/generic-params/rejects-policy-generic-unmarked-concrete-via-en/main.fab"
    );
    let body = source
        .split_once("+++ faber\n")
        .expect("case has a faber section")
        .1
        .split("\n+++ ")
        .next()
        .unwrap();
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path("en")).expect("English locale pack");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(body, &pack));
    assert!(
        parsed.success(),
        "case source must parse without recovery: {:?}",
        parsed.errors
    );
    let mut config = crate::PassConfig::base();
    config.locale_pack = Some(pack);
    let result = crate::analyze(
        parsed.program.as_ref().expect("parsed program"),
        &config,
        &mut parsed.interner,
    );
    let fixture = AnalyzedFixture {
        result,
        interner: parsed.interner,
    };
    assert_via_marker_required_with_suggestion(&fixture, "via Fast");
}
