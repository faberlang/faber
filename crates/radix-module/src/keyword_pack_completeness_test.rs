//! Completeness test for grammar keyword rows in installed reader packs.
//!
//! The lexer/parser own the `summa` expression's contextual heads by grammar
//! slot, so those identities are not yet part of the token registry. Keep
//! them in this gate alongside the registry rows until their lexer plumbing
//! is promoted to the shared keyword registry. Staged locale proposals use
//! explicit omission rows until every reader-pack spelling is installed.

use super::LocalePack;
use crate::lexer::{keyword_specs, lex_with_locale_pack};
use crate::parser::{ParseErrorKind, parse};
use radix_lexer::KeywordScope;
use std::collections::BTreeSet;

const CONTEXTUAL_SUMMA_KEYWORDS: &[&str] = &["summa", "filum"];

/// The `[keywords]` and `[types]` rows the translated packs may keep as
/// identities: English words and settled programming terms of art (operator
/// ruling 2026-10-27) plus the project's own name. Every other identity row
/// leaks a Latin spelling into a native-language source.
const TRANSLATED_KEPT_IDENTITY: &[&str] = &[
    "cli",
    "cursor",
    "scan", // English keywords.
    // Shared annotation families, directives and finite roles (`@ pipeline`,
    // `@ air`, `@ mir`, `@ verte`, shader stages, resource bindings, `@ meta`,
    // `@ alias`, `@ contract`): identity rows in every installed pack.
    "air",
    "mir",
    "hir-direct",
    "backward",
    "ordering",
    "closing",
    "sinking",
    "vertex_layout",
    "varying",
    "fragment_output",
    "pipeline",
    "resource_binding",
    "bound_resource_binding",
    "alias",
    "contract",
    "shader_contract",
    "meta",
    "target",
    "field", // The `@ annotation` attachment-slot key and target words are
    // English terms kept as identity rows in every pack (ruling prior work).
    // Compiler-owned annotation record keys (`@ cli` binding, `@ radix typus`,
    // `@ verte`, `@ ad`, shader-contract, `@ nucleum`, `@ faber deprecated`
    // and `@ nondum` slots) are identity rows in every installed pack (prior work,
    // prior work); the semantic-side
    // `installed_annotation_record_keys_and_foreign_surface_table_agree` pins
    // the same rows pack-wide.
    "binding",
    "param",
    "allowed",
    "methodus",
    "forma",
    "route",
    "role",
    "tier",
    "since",
    "note",
    "replace",
    "retired",
    "ratio",
    // Bisect bound policy words (`.biseca<via superior>`): every translated
    // pack ships the canonical spelling as a deliberate fallback because no
    // established short native term exists.
    "radix", // The project's own name, kept by default.
    "faber", // The language's own name, kept by default.
    "ascii",
    "regex",
    "json", // Settled programming terms of art.
    // Byte-order and radix conversion policy abbreviations kept as identity
    // in translated packs that have no established short native term
    // (`le`/`be` in ar/hi/th-TH/vi; `hex`/`bin`/`oct` in hi).
    "le",
    "be",
    "hex",
    "bin",
    "oct",
    // Tensor method policy words (operator ruling 2026-10-27) have no
    // established short native spelling, so every pack keeps the source
    // spelling as identity.
    "interleaved",
    "half",
    "full",
    "causal",
    "inferior",
    "superior",
    // Built-in fault union members: the family words use the shared source
    // spelling in every reader pack.
    "ConversioFault",
    "IndexFault",
    "MapFault",
    "RangeFault",
    "ArithmeticaFault",
];

// The registry retains `conversion` as an identity alias row
// (`KeywordScope::Alias`). The sealed English and Latin packs omit it, the six
// other packs localize it; `nihil` is the permanent `[types]` null-type word,
// so la owns no `[keywords]` row for it (design note). The intended omissions are the
// single list in `locale/pack-parity-baseline.toml` `[intended_omissions]`,
// shared by `scripta/check-locale-pack-parity` and read by `locale_test.rs`.

/// Load a pack's **owned** rows from the raw file (no `inherits` merge).
fn owned_installed_pack(locale: &str) -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    LocalePack::from_toml_str(&source)
        .unwrap_or_else(|err| panic!("installed {locale} pack should parse owned rows: {err:?}"))
}

/// Every parser-owned grammar keyword identity has a row in the core packs
/// (`en`, `la`). Translated packs defer newly added keywords to the periodic
/// localization sweep (`locale_sweep_translated_packs_cover_grammar_keyword_rows`).
#[test]
fn every_installed_pack_covers_grammar_keyword_rows() {
    let required: BTreeSet<&str> = keyword_specs()
        .iter()
        .filter(|spec| !matches!(spec.scope, KeywordScope::Alias { .. }))
        .map(|spec| spec.text)
        .chain(CONTEXTUAL_SUMMA_KEYWORDS.iter().copied())
        .collect();
    let mut missing = Vec::new();

    for locale in crate::locale::installed_locale_registry().core_ids() {
        let pack = owned_installed_pack(locale);
        for &key in &required {
            if !pack.keywords.contains_key(key)
                && !super::keyword_omissions_tests::is_allowed_keyword_row_omission(locale, "keyword", key)
            {
                missing.push(format!("{locale}:{key}"));
            }
        }
    }

    assert!(missing.is_empty(), "core packs are missing [keywords] rows: {missing:?}");
}

#[test]
#[ignore = "locale sweep gate; run with scripta/check-locale-sweep"]
fn locale_sweep_translated_packs_cover_grammar_keyword_rows() {
    let required: BTreeSet<&str> = keyword_specs()
        .iter()
        .filter(|spec| !matches!(spec.scope, KeywordScope::Alias { .. }))
        .map(|spec| spec.text)
        .chain(CONTEXTUAL_SUMMA_KEYWORDS.iter().copied())
        .collect();
    let mut missing = Vec::new();

    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let pack = owned_installed_pack(locale);
        for &key in &required {
            if !pack.keywords.contains_key(key)
                && !super::keyword_omissions_tests::is_allowed_keyword_row_omission(locale, "keyword", key)
            {
                missing.push(format!("{locale}:{key}"));
            }
        }
    }

    assert!(missing.is_empty(), "translated packs are missing [keywords] rows: {missing:?}");
}

/// Every identity row in a translated pack's `[keywords]` and `[types]` is one
/// of the enumerated English words or terms of art. A row whose surface equals
/// its canonical key (or re-lists it as an alias) still spells Latin in a
/// native-language source, so a translation that regresses is caught here.
#[test]
fn translated_pack_keyword_and_type_identity_rows_are_english_terms() {
    for &locale in &["ar", "hi", "th-TH", "vi", "zh-Hans", "zh-Hant"] {
        let pack = owned_installed_pack(locale);
        let mut leaked = BTreeSet::new();
        let mut note = |key: &str, canonical: &str, aliases: &[String]| {
            if (canonical == key || aliases.iter().any(|alias| alias == key))
                && !TRANSLATED_KEPT_IDENTITY.contains(&key)
            {
                leaked.insert(key.to_owned());
            }
        };
        for (key, binding) in &pack.keywords {
            note(key, &binding.canonical, &binding.aliases);
        }
        for (key, binding) in &pack.types {
            note(key, &binding.canonical, &binding.aliases);
        }
        assert!(
            leaked.is_empty(),
            "{locale} keeps the Latin spelling for {} keyword/type canonicals: {leaked:?}",
            leaked.len()
        );
    }
}

#[test]
fn english_convert_probe_is_rejected_by_the_installed_pack() {
    let pack = owned_installed_pack("en");
    let result = parse(lex_with_locale_pack("union Dest { @ convert Source {} Variant }", &pack));
    assert!(
        !result.success(),
        "English @ convert must not register a third Conversio arm: {:?}",
        result.errors
    );
}

#[test]
fn latin_conversion_probe_is_parse018_with_the_installed_pack() {
    let pack = owned_installed_pack("la");
    // RED (F1): d2dd1c871 declared the English alias in the Latin pack.
    assert!(
        !pack.keywords.contains_key("conversion"),
        "la must not declare the cross-locale `conversion` alias"
    );
    let result = parse(lex_with_locale_pack("discretio Dest { @ conversion Source {} Variant }", &pack));
    assert!(
        result.errors.iter().any(|error| {
            error.kind == ParseErrorKind::AnnotationInvalid
                && error.diagnostic_id == Some(crate::diagnostics::DiagnosticId::WrongLocaleAnnotation)
        }),
        "Latin @ conversion must produce PARSE018 facts: {:?}",
        result.errors
    );
}

#[test]
fn conversion_annotation_rows_follow_the_sealed_locale_surface() {
    for &(locale, expected_key, expected_surface) in
        &[("en", "conversio", "conversion"), ("la", "conversio", "conversio")]
    {
        let pack = owned_installed_pack(locale);
        assert_eq!(
            pack.keywords
                .get(expected_key)
                .map(|binding| binding.canonical.as_str()),
            Some(expected_surface),
            "{locale} must retain its sealed Conversio spelling {expected_surface:?}"
        );
        assert!(
            !pack.keywords.contains_key("conversion"),
            "{locale} must not declare the cross-locale `conversion` alias"
        );
    }
}

/// Per-section key-set drift between packs, naming both sets. `sections`
/// pairs a locale with the keys its pack owns for one table. A `[keywords]`
/// key intentionally omitted by a sealed or staged pack is not drift. The staged
/// English-only scatter intrinsic is likewise omitted from translated packs.
fn key_set_drift(section: &str, sections: &[(&str, BTreeSet<String>)]) -> Vec<String> {
    let union: BTreeSet<&String> = sections.iter().flat_map(|(_, keys)| keys).collect();
    let mut drift = Vec::new();
    for (locale, keys) in sections {
        let missing: Vec<&&String> = union
            .iter()
            .filter(|key| !keys.contains(**key))
            .filter(|key| {
                !(section == "keywords"
                    && super::keyword_omissions_tests::is_allowed_keyword_row_omission(locale, "keyword", key.as_str()))
                    && !(section == "intrinsics" && *locale != "en" && key.as_str() == "scatter")
            })
            .collect();
        if !missing.is_empty() {
            drift.push(format!(
                "[{section}] {locale} lacks {missing:?} (carries {} of {} union keys)",
                keys.len(),
                union.len()
            ));
        }
    }
    drift
}

/// The core packs (`en`, `la`) carry one key set per table (modulo the sealed
/// keyword omissions). Translated packs defer newly added keys to the periodic
/// localization sweep (`locale_sweep_installed_packs_carry_one_key_set_per_section`).
#[test]
fn installed_packs_carry_one_key_set_per_section() {
    let core_packs: Vec<(&str, LocalePack)> = crate::locale::installed_locale_registry()
        .core_ids()
        .into_iter()
        .map(|locale| (locale, owned_installed_pack(locale)))
        .collect();
    let keys = |select: &dyn Fn(&LocalePack) -> BTreeSet<String>| {
        core_packs
            .iter()
            .map(|(locale, pack)| (*locale, select(pack)))
            .collect::<Vec<_>>()
    };

    let mut drift = key_set_drift("keywords", &keys(&|p| p.keywords.keys().cloned().collect()));
    drift.extend(key_set_drift("types", &keys(&|p| p.types.keys().cloned().collect())));
    assert!(drift.is_empty(), "core locale pack key-set drift: {drift:#?}");

    // Scatter is localized in every translated pack: the row is owned,
    // but its surface must not be the Latin key.
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let pack = owned_installed_pack(locale);
        assert!(pack.intrinsics.contains_key("scatter"), "{locale} must own the `scatter` row");
        assert_ne!(
            pack.intrinsic_surface("scatter"),
            "scatter",
            "{locale} must not expose the staged Latin scatter spelling"
        );
    }

    let en = &core_packs
        .iter()
        .find(|(locale, _)| *locale == "en")
        .expect("en pack")
        .1;
    assert!(
        en.intrinsics.contains_key("approximata"),
        "en `approximata` row must be counted by the parity check"
    );
}

#[test]
#[ignore = "locale sweep gate; run with scripta/check-locale-sweep"]
fn locale_sweep_installed_packs_carry_one_key_set_per_section() {
    let packs: Vec<(&str, LocalePack)> = crate::locale::installed_locale_registry()
        .all_ids()
        .into_iter()
        .map(|locale| (locale, owned_installed_pack(locale)))
        .collect();
    let keys = |select: &dyn Fn(&LocalePack) -> BTreeSet<String>, skip_la: bool| {
        packs
            .iter()
            .filter(|(locale, _)| !(skip_la && *locale == "la"))
            .map(|(locale, pack)| (*locale, select(pack)))
            .collect::<Vec<_>>()
    };

    let mut drift = key_set_drift("keywords", &keys(&|p| p.keywords.keys().cloned().collect(), false));
    drift.extend(key_set_drift("types", &keys(&|p| p.types.keys().cloned().collect(), false)));
    drift.extend(key_set_drift(
        "intrinsics",
        &keys(&|p| p.intrinsics.keys().cloned().collect(), true),
    ));
    assert!(drift.is_empty(), "locale pack key-set drift: {drift:#?}");
}

#[test]
fn key_set_drift_names_the_pack_and_the_missing_keys() {
    let full: BTreeSet<String> = ["a", "b"].iter().map(|key| (*key).to_owned()).collect();
    let short: BTreeSet<String> = ["a"].iter().map(|key| (*key).to_owned()).collect();
    let drift = key_set_drift("keywords", &[("en", full), ("ar", short)]);
    assert_eq!(drift.len(), 1, "{drift:?}");
    assert!(drift[0].contains("ar lacks") && drift[0].contains("\"b\""), "{drift:?}");

    // Sealed and staged omissions are not drift; a pack missing the same key
    // without a declared omission still is.
    let with_conversion: BTreeSet<String> = ["a", "conversion"]
        .iter()
        .map(|key| (*key).to_owned())
        .collect();
    let without_conversion: BTreeSet<String> = ["a"].iter().map(|key| (*key).to_owned()).collect();
    let sealed = key_set_drift(
        "keywords",
        &[
            ("ar", with_conversion.clone()),
            ("en", without_conversion.clone()),
            ("la", without_conversion.clone()),
        ],
    );
    assert!(sealed.is_empty(), "{sealed:?}");
    let unsealed = key_set_drift("keywords", &[("ar", with_conversion), ("vi", without_conversion)]);
    assert_eq!(unsealed.len(), 1, "{unsealed:?}");
}
