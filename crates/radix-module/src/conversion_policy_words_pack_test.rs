//! Policy-word pins for the `x ↦ T via Policy` and `a ↤ x via Policy` surfaces (#2214).
//!
//! The ten conversion policy words (`le`, `be`, `hex`, `bin`, `oct`, `code`,
//! `floor`, `ceil`, `trunc`, `half_even`) are tokenless `[keywords]` rows across
//! all eight installed packs. The `locale_pack_completeness` prefix puts these
//! tests under `scripta/check-reader-pack-completeness`.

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
    let bytes = haystack.as_bytes();
    let needle_bytes = needle.as_bytes();
    let mut start = 0;
    while let Some(pos) = haystack[start..].find(needle) {
        let abs = start + pos;
        let left_ok = abs == 0 || !(bytes[abs - 1].is_ascii_alphanumeric() || bytes[abs - 1] == b'_');
        let end = abs + needle_bytes.len();
        let right_ok = end == bytes.len() || !(bytes[end].is_ascii_alphanumeric() || bytes[end] == b'_');
        if left_ok && right_ok {
            return true;
        }
        start = abs + needle_bytes.len();
    }
    false
}

fn owned_installed_pack_toml(locale: &str) -> toml::Value {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    toml::from_str(&source).unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"))
}

fn issue_row_field<'a>(pack: &'a toml::Value, locale: &str, code: &str, issue: &str, field: &str) -> &'a str {
    let flat = crate::diagnostics::lookup_by_legacy(code, Some(issue))
        .map(crate::diagnostics::DiagnosticId::code)
        .and_then(|flat_code| {
            pack.get("diagnostics")
                .and_then(|v| v.get(flat_code))
                .and_then(|v| v.get(field))
                .and_then(toml::Value::as_str)
        });
    flat.or_else(|| {
        pack.get("diagnostics")
            .and_then(|v| v.get(code))
            .and_then(|v| v.get("issues"))
            .and_then(|v| v.get(issue))
            .and_then(|v| v.get(field))
            .and_then(toml::Value::as_str)
    })
    .unwrap_or_else(|| panic!("{locale}: missing [diagnostics.{code}.issues.{issue}].{field}"))
}

#[test]
fn locale_pack_completeness_conversion_policy_diagnostics_name_pack_spellings() {
    for locale in installed_locale_registry().translated_ids() {
        let pack = owned_installed_pack(locale);
        let raw_pack = owned_installed_pack_toml(locale);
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

        let missing_help = issue_row_field(&raw_pack, locale, "PARSE030", "conversio_via_missing_hint", "help");
        assert!(
            missing_help.contains(via),
            "{locale}: missing_hint help lacks `{via}`: {missing_help:?}"
        );
        for &key in &["hex", "bin", "oct", "be", "le", "code"] {
            let surface = keyword(&pack, locale, key);
            assert!(
                missing_help.contains(surface),
                "{locale}: conversio_via_missing_hint help lacks `{key}` surface `{surface}`: {missing_help:?}"
            );
        }
        assert_no_stale_words(
            "PARSE030.conversio_via_missing_hint.help",
            missing_help,
            &["hex", "bin", "oct", "be", "le", "code"],
        );

        let unknown_help = issue_row_field(&raw_pack, locale, "SEM016", "conversio_via_unknown_hint", "help");
        assert!(
            unknown_help.contains(via),
            "{locale}: unknown_hint help lacks `{via}`: {unknown_help:?}"
        );
        for &key in POLICY_KEYS {
            let surface = keyword(&pack, locale, key);
            assert!(
                unknown_help.contains(surface),
                "{locale}: conversio_via_unknown_hint help lacks `{key}` surface `{surface}`: {unknown_help:?}"
            );
        }
        assert_no_stale_words("SEM016.conversio_via_unknown_hint.help", unknown_help, POLICY_KEYS);

        let rounding_help = issue_row_field(&raw_pack, locale, "SEM016", "float_to_integer_requires_rounding", "help");
        assert!(
            rounding_help.contains(via),
            "{locale}: rounding help lacks `{via}`: {rounding_help:?}"
        );
        for &key in &["floor", "ceil", "trunc", "half_even"] {
            let surface = keyword(&pack, locale, key);
            assert!(
                rounding_help.contains(surface),
                "{locale}: float_to_integer_requires_rounding help lacks `{key}` surface `{surface}`: {rounding_help:?}"
            );
        }
        assert_no_stale_words(
            "SEM016.float_to_integer_requires_rounding.help",
            rounding_help,
            &["floor", "ceil", "trunc", "half_even"],
        );

        for (code, issue, keys) in [
            ("PARSE030", "conversio_hint_type_argument", &["le", "hex", "code"][..]),
            ("PARSE030", "conversio_hint_tail_argument", &["le"][..]),
            ("SEM016", "bits_via_clause_required", &["le"][..]),
            ("SEM016", "list_b8_to_tensor_record_big_endian", &["le"][..]),
            ("SEM016", "code_hint_pair_mismatch", &["code"][..]),
        ] {
            let help = issue_row_field(&raw_pack, locale, code, issue, "help");
            assert!(help.contains(via), "{locale}: {code}.{issue}.help lacks `{via}`: {help:?}");
            for &key in keys {
                let surface = keyword(&pack, locale, key);
                assert!(
                    help.contains(surface),
                    "{locale}: {code}.{issue}.help lacks `{key}` surface `{surface}`: {help:?}"
                );
            }
            assert_no_stale_words(&format!("{code}.{issue}.help"), help, keys);
        }

        for (code, issue, keys) in [
            ("PARSE030", "conversio_via_missing_hint", &[][..]),
            ("SEM016", "bits_via_clause_not_allowed", &[][..]),
            ("SEM016", "bits_via_clause_required", &["le", "be"][..]),
            ("SEM016", "list_b8_to_tensor_record_big_endian", &["le", "be"][..]),
            ("SEM016", "code_hint_pair_mismatch", &["code"][..]),
            ("SEM016", "conversio_via_bits_retired", &[][..]),
        ] {
            let msg = issue_row_field(&raw_pack, locale, code, issue, "message");
            assert!(msg.contains(via), "{locale}: {code}.{issue}.message lacks `{via}`: {msg:?}");
            for &key in keys {
                let surface = keyword(&pack, locale, key);
                assert!(
                    msg.contains(surface),
                    "{locale}: {code}.{issue}.message lacks `{key}` surface `{surface}`: {msg:?}"
                );
            }
            assert_no_stale_words(&format!("{code}.{issue}.message"), msg, keys);
        }
    }
}
