//! Builtin collection and text receivers reject unknown methods at check time
//!.
//!
//! A method call whose name is absent from the receiver's intrinsic table
//! must fail with `unknown_method`, not survive as an inferred result that
//! every emitter prints as a verbatim method call. Declared methods of user
//! genera and `ignotum` receivers stay permissive.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use radix_diagnostics::DiagnosticId;

fn analyze(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_unknown_method(source: &str) {
    let result = analyze(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnknownMethod)),
        "expected an `unknown_method` diagnostic, got: {:?} for {source}",
        result.diagnostics
    );
}

fn accepts(source: &str) {
    let result = analyze(source);
    assert!(
        result.is_ok(),
        "expected clean check, got: {:?} for {source}",
        result.diagnostics
    );
}

#[test]
fn char_classification_methods_are_boolean_receiver_methods() {
    accepts(
        "incipit {\n    sit ascii[1] c ← 'A'\n    nota c.digit()\n    nota c.letter()\n    nota c.space()\n    nota c.upper()\n    nota c.lower()\n    nota c.control()\n    nota c.ascii()\n}",
    );
}

#[test]
fn char_classification_rejects_wrong_receivers_and_arguments() {
    for (call, code, id) in [
        (
            "sit signatus n ← 1\n    nota n.digit()",
            "SEM004",
            DiagnosticId::UnknownMethod,
        ),
        (
            "sit ascii[1] c ← 'A'\n    nota c.digit(1)",
            "SEM004",
            DiagnosticId::UnknownMethod,
        ),
        (
            "sit ascii[1] c ← 'A'\n    nota c.digit<textus>()",
            "SEM011",
            DiagnosticId::IntrinsicMethodTypeArgs,
        ),
        (
            "sit ascii[1] c ← 'A'\n    nota c.upper(1)",
            "SEM004",
            DiagnosticId::UnknownMethod,
        ),
    ] {
        let source = format!("incipit {{\n    {call}\n}}");
        let result = analyze(&source);
        assert!(
            result.diagnostics.iter().any(|d| {
                crate::semantic_spec(d.kind).code == code && d.diagnostic_id == Some(id)
            }),
            "expected {code}:{id:?}, got {:?} for {source}",
            result.diagnostics
        );
    }
}

#[test]
fn list_unknown_methods_are_rejected() {
    for call in [
        "prepend(0)",
        "insert(0)",
        "pop()",
        "clear()",
        "frobnicate()",
    ] {
        rejects_unknown_method(&format!(
            "incipit {{\n    varia lista<signatus> xs ← [1, 2, 3]\n    xs.{call}\n    nota xs\n}}"
        ));
    }
    accepts(
        "incipit {\n    varia lista<signatus> xs ← [1, 2, 3]\n    xs.appende(4)\n    nota xs.longitudo()\n}",
    );
}

#[test]
fn map_unknown_method_is_rejected() {
    rejects_unknown_method(
        "incipit {\n    varia tabula<textus, signatus> m ← {\"a\": 1}\n    m.frobnicate(\"a\")\n    nota m\n}",
    );
}

#[test]
fn set_unknown_method_is_rejected() {
    rejects_unknown_method(
        "incipit {\n    varia copia<signatus> s ← vacua\n    s.frobnicate(1)\n    nota s\n}",
    );
    accepts("incipit {\n    varia copia<signatus> s ← vacua\n    s.adde(1)\n    nota s\n}");
}

#[test]
fn text_unknown_method_is_rejected() {
    rejects_unknown_method("incipit {\n    sit textus t ← \"abc\"\n    nota t.frobnicate()\n}");
}

#[test]
fn number_unknown_method_is_rejected() {
    rejects_unknown_method("incipit {\n    sit signatus n ← 1\n    nota n.frobnicate()\n}");
}

/// Analyze English source on the clif-jit route with the installed `en` pack.
///
/// The corpus fidelity fixture declares `locale = "en"`, so its surfaces come
/// from that pack rather than the Latin identities the fixtures above use.
fn analyze_en_clif(source: &str) -> crate::test_support::AnalyzedFixture {
    let path = crate::locale::workspace_locale_pack_path("en");
    let pack =
        crate::locale::LocalePack::from_toml_path(&path).expect("installed en pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    crate::test_support::analyze_source_with_config(source, config)
}

#[test]
fn char_classification_resolves_on_the_clif_route_in_english() {
    // Every method resolves on a 1-scalar variable receiver, including string[1]
    // built by fallible conversion and ascii[1] from a 1-byte literal.
    let result = analyze_en_clif(
        "main {\n    let string[1] converted ← \"٣\" ↦ string[1] ⊥ \"?\"\n    let ascii[1] widened ← '7'\n    print converted.digit()\n    print converted.letter()\n    print converted.space()\n    print converted.upper()\n    print converted.lower()\n    print converted.control()\n    print converted.ascii()\n    print widened.digit()\n    print widened.letter()\n    print widened.space()\n    print widened.upper()\n    print widened.lower()\n    print widened.control()\n    print widened.ascii()\n}",
    );
    assert!(
        result.is_ok(),
        "expected clean check, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn char_classification_multi_scalar_literal_receiver_is_rejected_on_the_clif_route() {
    // A multi-scalar literal receiver ('77' is ascii[2], "77" is string[2]) is not
    // a single scalar, so scalar classification methods are rejected.
    for source in [
        "main {\n    print '77'.letter()\n}",
        "main {\n    print \"77\".letter()\n}",
    ] {
        let result = analyze_en_clif(source);
        assert!(
            result.diagnostics.iter().any(|d| {
                crate::semantic_spec(d.kind).code == "SEM004"
                    && d.diagnostic_id == Some(DiagnosticId::UnknownMethod)
            }),
            "expected SEM004:unknown_method for {source}, got: {:?}",
            result.diagnostics
        );
    }
}
