//! Policy-word pins for the `x ↦ T via Policy` and `a ↤ x via Policy` surfaces (#2214).
//!
//! The ten conversion policy words (`le`, `be`, `hex`, `bin`, `oct`, `code`,
//! `floor`, `ceil`, `trunc`, `half_even`) are tokenless `[keywords]` rows across
//! all installed packs. The `locale_pack_completeness` prefix puts these
//! tests under `scripta/check-reader-pack-completeness`.

use crate::diagnostics::{Diagnostic, DiagnosticId};
use crate::locale::{LocalePack, installed_locale_registry};
use std::collections::BTreeMap;

/// The ten conversion policy words, by canonical key.
const POLICY_KEYS: &[&str] = &[
    "le",
    "be",
    "hex",
    "bin",
    "oct",
    "code",
    "floor",
    "ceil",
    "trunc",
    "half_even",
];

/// Load a pack's owned rows from the raw file (no `inherits` merge).
fn owned_installed_pack(locale: &str) -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    LocalePack::from_toml_str(&source)
        .unwrap_or_else(|err| panic!("installed {locale} pack should parse owned rows: {err:?}"))
}

fn keyword<'a>(pack: &'a LocalePack, locale: &str, key: &str) -> &'a str {
    pack.keywords
        .get(key)
        .unwrap_or_else(|| panic!("{locale} [keywords] is missing `{key}`"))
        .canonical
        .as_str()
}

#[test]
fn locale_pack_completeness_conversion_policy_words_exist_in_every_pack() {
    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        for &key in POLICY_KEYS {
            let spelling = keyword(&pack, locale, key);
            assert!(
                !spelling.is_empty(),
                "{locale}: [keywords] `{key}` must have a non-empty spelling"
            );
        }
    }
}

#[test]
fn locale_pack_completeness_conversion_policy_words_are_identity_in_en_and_la() {
    for locale in ["en", "la"] {
        let pack = owned_installed_pack(locale);
        for &key in POLICY_KEYS {
            assert_eq!(keyword(&pack, locale, key), key, "{locale}: `{key}` must be its own spelling");
        }
    }
}

#[test]
fn locale_pack_completeness_conversion_policy_words_are_distinct_within_each_pack() {
    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        let mut seen: BTreeMap<&str, &str> = BTreeMap::new();
        for &key in POLICY_KEYS {
            let spelling = keyword(&pack, locale, key);
            if let Some(other) = seen.insert(spelling, key) {
                panic!("{locale}: conversion policy words `{other}` and `{key}` share the spelling `{spelling}`");
            }
        }
        // Each policy word must also stay distinct from every other `[keywords]`
        // canonical or alias in that pack so keyword_latin_key never collides.
        for (other_key, binding) in &pack.keywords {
            if POLICY_KEYS.contains(&other_key.as_str()) {
                continue;
            }
            if let Some(&policy_key) = seen.get(binding.canonical.as_str()) {
                panic!(
                    "{locale}: conversion policy word `{policy_key}` collides with [keywords] `{other_key}` on spelling `{}`",
                    binding.canonical
                );
            }
            for alias in &binding.aliases {
                if let Some(&policy_key) = seen.get(alias.as_str()) {
                    panic!(
                        "{locale}: conversion policy word `{policy_key}` collides with [keywords] `{other_key}` alias `{alias}`"
                    );
                }
            }
        }
    }
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    haystack.match_indices(needle).any(|(start, _)| {
        let is_word = |ch: char| ch.is_alphanumeric() || ch == '_';
        !haystack[..start].chars().next_back().is_some_and(is_word)
            && !haystack[start + needle.len()..]
                .chars()
                .next()
                .is_some_and(is_word)
    })
}

fn diagnostic_row_field(pack: &LocalePack, locale: &str, id: DiagnosticId, field: &str) -> String {
    let diagnostic = Diagnostic::from_id_bridged(id)
        .with_arg("hint", "unknown_policy")
        .with_arg("source", "source_type")
        .with_arg("target", "target_type");
    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .unwrap_or_else(|err| panic!("{locale}: {id:?} failed to render: {err:?}"))
        .unwrap_or_else(|| panic!("{locale}: missing {id:?} diagnostic"));
    match field {
        "message" => rendered.message,
        "help" => rendered
            .help
            .unwrap_or_else(|| panic!("{locale}: missing {id:?} help")),
        _ => panic!("unexpected diagnostic field {field}"),
    }
}

#[test]
fn locale_pack_completeness_unknown_hint_help_names_policy_words_without_title_case() {
    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        let help = diagnostic_row_field(&pack, locale, DiagnosticId::ConversionViaUnknownHint, "help");
        for &key in POLICY_KEYS {
            let surface = keyword(&pack, locale, key);
            assert!(help.contains(surface), "{locale}: unknown hint help lacks `{key}`: {help:?}");
        }
        for retired in [
            "Le", "Be", "Hex", "Bin", "Oct", "Code", "Floor", "Ceil", "Trunc", "HalfEven",
        ] {
            assert!(
                !contains_ascii_word(&help, retired),
                "{locale}: unknown hint help contains `{retired}`: {help:?}"
            );
        }
    }
}

#[test]
fn locale_pack_completeness_conversion_policy_diagnostics_name_pack_spellings() {
    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        let via = keyword(&pack, locale, "via");
        let assert_no_stale_words = |label: &str, text: &str, keys: &[&str]| {
            if via != "via" {
                assert!(
                    !contains_ascii_word(text, "via"),
                    "{locale}: {label} still names Latin `via` instead of `{via}`: {text:?}"
                );
            }
            for &key in keys {
                let surface = keyword(&pack, locale, key);
                if surface != key {
                    assert!(
                        !contains_ascii_word(text, key),
                        "{locale}: {label} still names Latin `{key}` instead of `{surface}`: {text:?}"
                    );
                }
            }
        };

        let missing_help = diagnostic_row_field(&pack, locale, DiagnosticId::ConversionViaMissingHint, "help");
        assert!(
            missing_help.contains(via),
            "{locale}: missing_hint help lacks `{via}`: {missing_help:?}"
        );
        assert!(
            ["hex", "bin", "oct", "be", "le", "code"]
                .iter()
                .any(|key| missing_help.contains(&format!("{via} {}", keyword(&pack, locale, key)))),
            "{locale}: missing_hint help needs a localized example: {missing_help:?}"
        );
        assert_no_stale_words(
            "ConversionViaMissingHint.help",
            &missing_help,
            &["hex", "bin", "oct", "be", "le", "code"],
        );

        let unknown_help = diagnostic_row_field(&pack, locale, DiagnosticId::ConversionViaUnknownHint, "help");
        assert!(
            unknown_help.contains(via),
            "{locale}: unknown_hint help lacks `{via}`: {unknown_help:?}"
        );
        for &key in POLICY_KEYS {
            let surface = keyword(&pack, locale, key);
            assert!(
                unknown_help.contains(surface),
                "{locale}: ConversionViaUnknownHint help lacks `{key}` surface `{surface}`: {unknown_help:?}"
            );
        }
        assert_no_stale_words("ConversionViaUnknownHint.help", &unknown_help, POLICY_KEYS);

        let rounding_help = diagnostic_row_field(&pack, locale, DiagnosticId::FloatToIntegerRequiresRounding, "help");
        assert!(
            rounding_help.contains(via),
            "{locale}: rounding help lacks `{via}`: {rounding_help:?}"
        );
        for &key in &["floor", "ceil", "trunc", "half_even"] {
            let surface = keyword(&pack, locale, key);
            assert!(
                rounding_help.contains(surface),
                "{locale}: FloatToIntegerRequiresRounding help lacks `{key}` surface `{surface}`: {rounding_help:?}"
            );
        }
        assert_no_stale_words(
            "FloatToIntegerRequiresRounding.help",
            &rounding_help,
            &["floor", "ceil", "trunc", "half_even"],
        );

        for (id, keys) in [
            (DiagnosticId::ConversionHintTypeArgument, &["le", "hex", "code"][..]),
            (DiagnosticId::ConversionHintTailArgument, &["le"][..]),
            (DiagnosticId::BitsViaClauseNotAllowed, &[][..]),
            (DiagnosticId::BitsViaClauseRequired, &["le"][..]),
            (DiagnosticId::ListB8ToTensorRecordBigEndian, &["le"][..]),
            (DiagnosticId::CodeHintPairMismatch, &["code"][..]),
        ] {
            let help = diagnostic_row_field(&pack, locale, id, "help");
            assert!(help.contains(via), "{locale}: {id:?}.help lacks `{via}`: {help:?}");
            for &key in keys {
                let surface = keyword(&pack, locale, key);
                assert!(
                    help.contains(surface),
                    "{locale}: {id:?}.help lacks `{key}` surface `{surface}`: {help:?}"
                );
            }
            assert_no_stale_words(&format!("{id:?}.help"), &help, keys);
        }

        // This message describes the fixed byte layout rather than spelling a
        // policy clause; its help above provides the localized `via le` example.
        let record_message =
            diagnostic_row_field(&pack, locale, DiagnosticId::ListB8ToTensorRecordBigEndian, "message");
        assert_no_stale_words("ListB8ToTensorRecordBigEndian.message", &record_message, &["le", "be"]);

        for (id, keys) in [
            (DiagnosticId::ConversionViaMissingHint, &[][..]),
            (DiagnosticId::BitsViaClauseNotAllowed, &[][..]),
            (DiagnosticId::BitsViaClauseRequired, &["le", "be"][..]),
            (DiagnosticId::CodeHintPairMismatch, &["code"][..]),
            (DiagnosticId::ConversionViaBitsRetired, &[][..]),
        ] {
            let msg = diagnostic_row_field(&pack, locale, id, "message");
            assert!(msg.contains(via), "{locale}: {id:?}.message lacks `{via}`: {msg:?}");
            for &key in keys {
                let surface = keyword(&pack, locale, key);
                assert!(
                    msg.contains(surface),
                    "{locale}: {id:?}.message lacks `{key}` surface `{surface}`: {msg:?}"
                );
            }
            assert_no_stale_words(&format!("{id:?}.message"), &msg, keys);
        }
    }
}

#[test]
fn conversion_policy_diagnostics_render_from_checked_source() {
    use crate::driver::{AnalyzeRequest, Session, analyze_source};

    let session = Session::new(crate::Config::default().with_latin_locale());
    for (source, id) in [
        (
            "functio f(u16 n) → f32 { redde n ↦ f32 via Bits }",
            DiagnosticId::ConversionViaBitsRetired,
        ),
        (
            "functio f(lista<fractus> a) → lista<b64> { redde a ↦ lista<b64> via le }",
            DiagnosticId::BitsViaClauseNotAllowed,
        ),
        (
            "functio f(textus s) → u32 { redde s ↦ u32 via code }",
            DiagnosticId::CodeHintPairMismatch,
        ),
        (
            "functio f(textus s) → i32 { redde s ↦ i32 via Hexx }",
            DiagnosticId::ConversionViaUnknownHint,
        ),
    ] {
        let diagnostics = match analyze_source(&session, "policy.fab", source, AnalyzeRequest::default()) {
            Ok(unit) => unit.diagnostics,
            Err(diagnostics) => diagnostics,
        };
        let diagnostic = diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(id))
            .unwrap_or_else(|| panic!("{source}: missing {id:?}: {diagnostics:?}"));
        assert_eq!(diagnostic.code, Some(id.code()));
        if id == DiagnosticId::ConversionViaUnknownHint {
            assert!(
                diagnostic
                    .args
                    .iter()
                    .any(|a| a.name == "hint" && a.value == "Hexx")
            );
        }
        for locale in installed_locale_registry().all_ids() {
            let pack = owned_installed_pack(locale);
            let rendered = pack
                .render_diagnostic_text(diagnostic)
                .unwrap_or_else(|err| panic!("{locale}: {id:?}: {err:?}"))
                .expect("diagnostic row");
            let text = if id == DiagnosticId::ConversionViaBitsRetired {
                &rendered.message
            } else {
                rendered.help.as_ref().expect("help")
            };
            assert!(text.contains(keyword(&pack, locale, "via")), "{locale}: {text:?}");
            if id == DiagnosticId::CodeHintPairMismatch {
                for field in [&rendered.message, text] {
                    assert!(field.contains(keyword(&pack, locale, "code")), "{locale}: {field:?}");
                    assert!(field.contains(keyword(&pack, locale, "via")), "{locale}: {field:?}");
                }
            }
            if id == DiagnosticId::BitsViaClauseNotAllowed {
                let message = &rendered.message;
                assert!(message.contains(keyword(&pack, locale, "via")), "{locale}: {message:?}");
            }
            assert!(!text.contains("{via}") && !text.contains("{code}"), "{locale}: {text:?}");
        }
    }
}

#[test]
fn policy_word_boundaries_include_non_ascii_letters() {
    assert!(!contains_ascii_word("binário", "bin"));
    assert!(contains_ascii_word("`bin`", "bin"));
}
