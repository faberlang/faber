//! `list<string>.join(sep)` (la `lista<textus>.conglutina(sep)`) receiver and separator gates.

use radix_diagnostics::DiagnosticId;

/// Analyze source with the installed reader pack the case names.
fn analyze(locale: &str, source: &str) -> crate::test_support::AnalyzedFixture {
    let pack = crate::locale::LocalePack::from_toml_path(
        crate::locale::workspace_locale_pack_path(locale),
    )
    .expect("installed reader pack should load");
    let mut config = crate::PassConfig::for_target(radix_target::Target::MirClif);
    config.locale_pack = Some(pack);
    crate::test_support::analyze_source_with_config(source, config)
}

/// Each checked-in `corpus/behavior/conglutina` case judges through the production
/// analysis entry point: a pinned refusal reaches its code, and every accept
/// passes under the active reader spelling (`join` in en, `conglutina` in la).
#[test]
fn conglutina_corpus_cases_reach_their_pinned_codes_or_pass() {
    let suite =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/conglutina");
    let mut judged = 0usize;
    for entry in std::fs::read_dir(&suite).expect("conglutina corpus suite") {
        let dir = entry.expect("suite entry").path();
        if !dir.is_dir() {
            continue;
        }
        let text = std::fs::read_to_string(dir.join("main.fab")).expect("case source");
        let (header, rest) = text
            .split_once("+++ faber")
            .expect("a corpus case carries a +++ faber section");
        // The program section ends at the next `+++` boundary (stdout oracles),
        // which the section-peeling driver consumes and this walker must skip.
        let source = rest.split("\n+++").next().expect("a program section");
        let locale = header
            .lines()
            .find_map(|line| line.trim().strip_prefix("locale"))
            .map(|rest| rest.split('"').nth(1).expect("a locale value"))
            .unwrap_or("en");
        let pinned: Vec<&str> = header
            .lines()
            .find_map(|line| line.trim().strip_prefix("diagnostics"))
            .map(|rest| rest.split('"').skip(1).step_by(2).collect())
            .unwrap_or_default();
        let result = analyze(locale, source);
        if pinned.is_empty() {
            assert!(
                result.success(),
                "{} should pass under {locale}, got {:?}",
                dir.display(),
                result.diagnostics
            );
        } else {
            assert!(!result.success(), "{} should be refused", dir.display());
            for code in pinned {
                let expected = DiagnosticId::from_code(code)
                    .unwrap_or_else(|| panic!("unknown diagnostic code {code}"));
                assert!(
                    result
                        .diagnostics
                        .iter()
                        .any(|error| error.is_error() && error.diagnostic_id == Some(expected)),
                    "{} should report {code}, got {:?}",
                    dir.display(),
                    result.diagnostics
                );
            }
        }
        judged += 1;
    }
    assert_eq!(judged, 8, "the suite holds the eight join cases");
}

#[test]
fn join_locales_resolve_the_list_method_without_shadowing_add() {
    let join = radix_intrinsics::IntrinsicId::Join.canonical_key();
    for locale in [
        "ar", "de", "en", "es", "fr", "hi", "la", "pt-BR", "ru", "th-TH", "vi", "zh-Hans",
        "zh-Hant",
    ] {
        let pack = crate::locale::LocalePack::from_toml_path(
            crate::locale::workspace_locale_pack_path(locale),
        )
        .expect("installed reader pack");
        let spelling = pack.intrinsic_surface(join);
        assert_eq!(
            pack.intrinsic_canonical(radix_intrinsics::IntrinsicReceiver::List, spelling),
            Some(join),
            "{locale}"
        );
        assert_ne!(
            spelling,
            pack.intrinsic_surface(radix_intrinsics::IntrinsicId::Add.canonical_key()),
            "{locale}"
        );
    }
}

/// A bounded `string[N]` element is not an unbounded `textus` receiver; the
/// element gate must not admit the bounded family just because it holds text.
#[test]
fn conglutina_refuses_a_bounded_string_element_list() {
    let result = analyze(
        "en",
        "main {\n    let list<string[8]> pieces ← []\n    print pieces.join(\", \")\n}\n",
    );
    assert!(!result.success(), "bounded elements must be refused");
    assert!(
        result.diagnostics.iter().any(
            |error| error.is_error() && error.diagnostic_id == Some(DiagnosticId::TypeMismatch)
        ),
        "expected E0820, got {:?}",
        result.diagnostics
    );
}

/// A text receiver is not a list of text: the join row belongs to the list
/// family, so the method is simply not defined on `textus` there.
#[test]
fn conglutina_refuses_a_text_receiver_as_an_unknown_method() {
    let result = analyze(
        "en",
        "main {\n    let string s ← \"ab\"\n    print s.join(\", \")\n}\n",
    );
    assert!(!result.success(), "a text receiver must be refused");
    assert!(
        result
            .diagnostics
            .iter()
            .any(|error| error.is_error()
                && error.diagnostic_id == Some(DiagnosticId::UnknownMethod)),
        "expected an unknown-method refusal, got {:?}",
        result.diagnostics
    );
}
