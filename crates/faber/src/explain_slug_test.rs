use super::{assign_slugs, base_slug};
use crate::explain::{Entry, Kind, Registry, render_export_json, render_list_json};
use crate::explain_grammar::GrammarCatalog;
use std::collections::BTreeSet;

fn synthetic_entry(term: &str, kind: Kind, canonical: bool) -> Entry {
    Entry {
        slug: String::new(),
        term: term.to_owned(),
        kind,
        category: "test".to_owned(),
        canonical,
        summary: "Summary.".to_owned(),
        syntax: term.to_owned(),
        examples: Vec::new(),
        grammar: Vec::new(),
        production_ids: Vec::new(),
        grammar_rules: Vec::new(),
        aliases: Vec::new(),
        legacy: Vec::new(),
        canonical_term: (!canonical).then(|| "target".to_owned()),
        related: Vec::new(),
        explain_latex: None,
        body: "```fab\n1\n```".to_owned(),
    }
}

fn is_valid_flat_slug(slug: &str) -> bool {
    !slug.is_empty()
        && !slug.starts_with('-')
        && !slug.ends_with('-')
        && !slug.contains("--")
        && slug
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '-')
}

#[test]
fn base_slug_handles_words_glyphs_ascii_operators_and_unknown_fallbacks() {
    assert_eq!(base_slug("trap"), "trap");
    assert_eq!(base_slug("find_all"), "find-all");
    assert_eq!(base_slug("mut (function)"), "mut-function");
    assert_eq!(base_slug("range (loop)"), "range-loop");
    assert_eq!(base_slug("list<b8>"), "list-b8");
    assert_eq!(base_slug("modulus<u64>"), "modulus-u64");
    assert_eq!(
        base_slug("saturating<W, lo ‥ hi>"),
        "saturating-w-lo-range-hi"
    );
    assert_eq!(base_slug("Sink<T> ⇇ T"), "sink-t-transfer-t");

    assert_eq!(base_slug("↦"), "conversion");
    assert_eq!(base_slug("↤"), "conversion-assign");
    assert_eq!(base_slug("∷"), "ascription");
    assert_eq!(base_slug("‥"), "range");
    assert_eq!(base_slug("§"), "text-hole");
    assert_eq!(base_slug("⊺"), "transpose");
    assert_eq!(base_slug("π"), "pi");
    assert_eq!(base_slug("∏"), "product");
    assert_eq!(base_slug("∑"), "sum");
    assert_eq!(base_slug("⊚"), "circled-ring");
    assert_eq!(base_slug("⊛"), "circled-asterisk");
    assert_eq!(base_slug("⊜"), "circled-equals");
    assert_eq!(base_slug("⊨"), "satisfies");
    assert_eq!(base_slug("⊭"), "not-satisfies");
    assert_eq!(base_slug("⁇"), "coalesce-glyph");

    assert_eq!(base_slug("<"), "angle-open");
    assert_eq!(base_slug(">"), "angle-close");
    assert_eq!(base_slug("="), "equals");
    assert_eq!(base_slug("←"), "assign");
    assert_eq!(base_slug("@"), "annotation");
    assert_eq!(base_slug("?."), "question-dot");
    assert_eq!(base_slug("!["), "bang-bracket");

    // Unknown future glyph never fails or returns empty: falls back to codepoint tag.
    assert_eq!(base_slug("⊞"), "u229e");
    assert_eq!(base_slug("!="), "bang-equals");
}

#[test]
fn assign_slugs_disambiguates_collisions_without_failing() {
    let mut entries = vec![
        synthetic_entry("‥", Kind::Operator, true),
        synthetic_entry("range", Kind::Type, true),
        synthetic_entry("bits", Kind::Concept, true),
        synthetic_entry("Bits", Kind::Conversion, true),
        synthetic_entry("old_term", Kind::Legacy, false),
    ];

    assign_slugs(&mut entries);

    // Exact bare lowercase ASCII words win the bare slug; colliding entries get `-<kind>`.
    assert_eq!(entries[0].slug, "range-operator");
    assert_eq!(entries[1].slug, "range");
    assert_eq!(entries[2].slug, "bits");
    assert_eq!(entries[3].slug, "bits-conversion");
    assert!(entries[4].slug.is_empty());
}

#[test]
fn assign_slugs_handles_same_kind_collisions_with_numeric_suffix() {
    let mut entries = vec![
        synthetic_entry("foo_bar", Kind::Concept, true),
        synthetic_entry("foo-bar", Kind::Concept, true),
        synthetic_entry("foo bar", Kind::Concept, true),
    ];

    assign_slugs(&mut entries);

    let slugs: BTreeSet<&str> = entries.iter().map(|entry| entry.slug.as_str()).collect();
    assert_eq!(slugs.len(), 3);
    assert_eq!(entries[1].slug, "foo-bar");
    assert!(entries.iter().all(|entry| is_valid_flat_slug(&entry.slug)));
}

#[test]
fn embedded_english_registry_produces_unique_valid_flat_slugs_for_every_canonical_entry() {
    let registry = Registry::load_for_locale(Some("en")).expect("embedded en registry");
    let canonical: Vec<&Entry> = registry
        .entries()
        .iter()
        .filter(|entry| entry.canonical)
        .collect();
    assert!(!canonical.is_empty());

    let mut seen = BTreeSet::new();
    for entry in &canonical {
        assert!(
            is_valid_flat_slug(&entry.slug),
            "invalid slug {:?} for term {:?}",
            entry.slug,
            entry.term
        );
        assert!(
            seen.insert(entry.slug.as_str()),
            "duplicate slug {:?} on term {:?}",
            entry.slug,
            entry.term
        );
        // No embedded glyph should fall back to a raw uXXXX codepoint tag.
        assert!(
            !entry.slug.starts_with('u')
                || entry.slug.len() != 5
                || !entry.slug[1..].chars().all(|ch| ch.is_ascii_hexdigit()),
            "unmapped glyph fallback {:?} for term {:?}",
            entry.slug,
            entry.term
        );
    }

    // Spot-check key canonical slugs and the two known disambiguations.
    let by_term: std::collections::BTreeMap<&str, &str> = canonical
        .iter()
        .map(|entry| (entry.term.as_str(), entry.slug.as_str()))
        .collect();
    assert_eq!(by_term.get("trap").copied(), Some("trap"));
    assert_eq!(by_term.get("trapped").copied(), Some("trapped"));
    assert_eq!(by_term.get("↦").copied(), Some("conversion"));
    assert_eq!(by_term.get("∷").copied(), Some("ascription"));
    assert_eq!(by_term.get("range").copied(), Some("range"));
    assert_eq!(by_term.get("‥").copied(), Some("range-operator"));
    assert_eq!(by_term.get("bits").copied(), Some("bits"));
    assert_eq!(by_term.get("Bits").copied(), Some("bits-conversion"));

    // List JSON exposes every canonical slug.
    let list_json = render_list_json(&registry).expect("list json");
    let rows: Vec<serde_json::Value> = serde_json::from_str(&list_json).expect("valid json");
    assert_eq!(rows.len(), canonical.len());
    for row in &rows {
        let slug = row["slug"].as_str().expect("slug string in list json");
        assert!(is_valid_flat_slug(slug));
    }
}

#[test]
fn render_export_json_emits_version_locale_entries_redirects_and_grammar() {
    let registry = Registry::load_for_locale(Some("en")).expect("embedded en registry");
    let grammar = GrammarCatalog::for_locale(Some("en")).expect("embedded en grammar");
    let rendered = render_export_json(&registry, &grammar, "1.35.0").expect("export json");
    let value: serde_json::Value = serde_json::from_str(&rendered).expect("valid export json");

    assert_eq!(value["version"].as_str(), Some("1.35.0"));
    assert_eq!(value["locale"].as_str(), Some("en"));

    let entries = value["entries"].as_array().expect("entries array");
    let expected_canonical = registry.entries().iter().filter(|e| e.canonical).count();
    assert_eq!(entries.len(), expected_canonical);

    let trap = entries
        .iter()
        .find(|entry| entry["slug"].as_str() == Some("trap"))
        .expect("trap entry present");
    assert_eq!(trap["term"].as_str(), Some("trap"));
    assert!(trap["explain_latex"].is_string());
    let string = entries
        .iter()
        .find(|entry| entry["term"].as_str() == Some("string"))
        .expect("string entry");
    assert!(
        string["explain_latex"]
            .as_str()
            .expect("latex")
            .contains("\\subsection*{Model}")
    );
    assert!(
        trap["grammar_rules"]
            .as_array()
            .is_some_and(|rules| !rules.is_empty())
    );

    let redirects = value["redirects"].as_array().expect("redirects array");
    assert!(!redirects.is_empty());
    for redirect in redirects {
        assert!(redirect["term"].is_string());
        assert!(redirect["canonical_term"].is_string());
        let target_slug = redirect["canonical_slug"].as_str().expect("canonical_slug");
        assert!(is_valid_flat_slug(target_slug));
    }

    let grammar_rules = value["grammar"].as_array().expect("grammar array");
    assert_eq!(grammar_rules.len(), grammar.productions().len());
}
