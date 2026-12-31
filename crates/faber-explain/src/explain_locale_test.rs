use crate::explain::{Kind, Lookup, Registry};
use crate::explain_locale::{rewrite_prose, rewrite_words};
use faber_package::package::load_embedded_locale_pack;
use std::collections::BTreeMap;

fn registry_for(locale: &str) -> Registry {
    let pack = load_embedded_locale_pack(locale).expect("embedded pack");
    Registry::load_for_pack(&pack).expect("projected registry")
}

fn keyword_spelling(locale: &str, identity: &str) -> String {
    let pack = load_embedded_locale_pack(locale).expect("embedded pack");
    pack.keywords[identity].canonical.clone()
}

#[test]
fn en_registry_resolves_the_pack_spelling() {
    let registry = registry_for("en");
    for identity in ["functio", "si", "itera", "discerne"] {
        let spelling = keyword_spelling("en", identity);
        assert_ne!(spelling, identity, "{identity} should be renamed in en");
        assert!(
            matches!(registry.lookup(&spelling), Some(Lookup::Exact(entry)) if entry.term == spelling),
            "{spelling} (en spelling of {identity}) must resolve"
        );
    }
}

#[test]
fn en_registry_does_not_answer_to_the_latin_identity() {
    let registry = registry_for("en");
    assert!(registry.lookup("functio").is_none());
    assert_eq!(registry.spelling_of_identity("functio"), Some("fn"));
    assert_eq!(registry.spelling_of_identity("fn"), None);
}

#[test]
fn en_list_shows_no_renamed_identity_as_a_term() {
    let registry = registry_for("en");
    let pack = load_embedded_locale_pack("en").expect("embedded pack");
    for entry in registry.entries().iter().filter(|entry| entry.canonical) {
        let row = if entry.kind == Kind::Type {
            pack.types.get(&entry.term)
        } else {
            None
        };
        let keyword = pack.keywords.get(&entry.term);
        let renamed = row.is_some_and(|row| row.canonical != entry.term)
            || (row.is_none() && keyword.is_some_and(|row| row.canonical != entry.term));
        assert!(!renamed, "{} is a renamed Latin identity", entry.term);
    }
}

#[test]
fn en_list_is_sorted_by_the_spelling_shown() {
    let registry = registry_for("en");
    let terms = registry
        .entries()
        .iter()
        .map(|entry| entry.term.as_str())
        .collect::<Vec<_>>();
    let mut sorted = terms.clone();
    sorted.sort_unstable();
    assert_eq!(terms, sorted);
}

#[test]
fn la_registry_resolves_through_the_la_pack() {
    let identity = Registry::load().expect("identity registry");
    let la = registry_for("la");
    assert_eq!(identity.entries().len(), la.entries().len());
    assert!(matches!(
        la.lookup("functio"),
        Some(Lookup::Exact(entry)) if entry.term == "functio"
    ));
    assert!(la.lookup("fn").is_none());
    // Every identity answers to the spelling the la pack gives it, or the pack
    // names that spelling in the miss hint.
    for entry in identity
        .entries()
        .iter()
        .filter(|entry| entry.kind != Kind::Legacy)
    {
        assert!(
            la.lookup(&entry.term).is_some() || la.spelling_of_identity(&entry.term).is_some(),
            "{} must resolve in la",
            entry.term
        );
    }
}

#[test]
fn projection_keeps_every_entry_and_cross_reference() {
    let identity = Registry::load().expect("identity registry");
    let en = registry_for("en");
    assert_eq!(identity.entries().len(), en.entries().len());
    for entry in en.entries() {
        for related in &entry.related {
            assert!(
                en.lookup(related).is_some(),
                "{}: related {related} does not resolve in en",
                entry.term
            );
        }
    }
}

#[test]
fn shared_spelling_keeps_both_entries_reachable() {
    let registry = registry_for("en");
    // `varia` (binding) and `in` (parameter) are both `mut` in en.
    let bare = registry.lookup("mut").expect("bare mut");
    assert!(matches!(bare, Lookup::Exact(entry) if entry.category == "binding"));
    let qualified = registry.lookup("mut (function)").expect("qualified mut");
    assert!(matches!(qualified, Lookup::Exact(entry) if entry.category == "function"));
}

#[test]
fn explicit_locale_flag_selects_the_pack() {
    let la = Registry::load_for_locale(Some("la")).expect("la registry");
    assert!(la.lookup("functio").is_some());
    let en = Registry::load_for_locale(Some("en")).expect("en registry");
    assert!(en.lookup("fn").is_some());
    assert!(Registry::load_for_locale(Some("xx")).is_err());
    assert!(Registry::load_for_locale(Some("  ")).is_err());
}

#[test]
fn every_explain_example_in_the_help_resolves_in_en() {
    let registry = registry_for("en");
    let help = include_str!("../../faber-cli-core/help/faber-after-help.md");
    let mut checked = 0;
    for line in help.lines() {
        let Some(rest) = line.trim().strip_prefix("faber explain ") else {
            continue;
        };
        let term = rest
            .split_whitespace()
            .filter(|word| !word.starts_with("--"))
            .last();
        let flags = rest.split_whitespace().next().unwrap_or("");
        if flags == "--list"
            || flags == "--category"
            || flags == "--search"
            || flags == "--grammar"
            || flags == "--path"
        {
            continue;
        }
        let Some(term) = term else { continue };
        assert!(
            registry.lookup(term).is_some(),
            "help example `{line}` does not resolve in en"
        );
        checked += 1;
    }
    assert!(checked >= 3, "help should carry explain examples");
}

fn words() -> BTreeMap<String, String> {
    [
        ("itera", "for"),
        ("in", "mut"),
        ("functio", "fn"),
        ("ab", "range"),
    ]
    .into_iter()
    .map(|(key, value)| (key.to_owned(), value.to_owned()))
    .collect()
}

#[test]
fn prose_rewrites_backtick_spans_only() {
    let words = words();
    assert_eq!(
        rewrite_prose("Runs in an itera loop; `in` and `ab` mark it.", &words),
        "Runs in an itera loop; `mut` and `range` mark it."
    );
}

#[test]
fn prose_leaves_a_bare_english_word_that_is_an_identity_alone() {
    let mut words = words();
    words.insert("series".to_owned(), "row".to_owned());
    assert_eq!(
        rewrite_prose("A series of values; `series` is the identity.", &words),
        "A series of values; `row` is the identity."
    );
    // Every identity word in bare prose is untouched, whatever its length.
    assert_eq!(
        rewrite_prose("functio itera in ab series", &words),
        "functio itera in ab series"
    );
}

#[test]
fn prose_article_agrees_only_for_a_rewritten_span() {
    let words = words();
    assert_eq!(rewrite_prose("an `itera` loop", &words), "a `for` loop");
    assert_eq!(rewrite_prose("an itera loop", &words), "an itera loop");
}

#[test]
fn prose_with_an_unterminated_span_is_left_whole() {
    let words = words();
    assert_eq!(rewrite_prose("see `itera", &words), "see `itera");
}

#[test]
fn syntax_rewrites_every_word_on_word_boundaries() {
    let words = words();
    assert_eq!(
        rewrite_words("in <type> <name> functio_x functio", &words, 0),
        "mut <type> <name> functio_x fn"
    );
}

#[test]
fn article_follows_the_new_spelling() {
    let words = words();
    assert_eq!(
        rewrite_words("An itera and a ab", &words, 0),
        "A for and a range"
    );
    assert_eq!(rewrite_words("a in", &words, 0), "a mut");
    assert_eq!(rewrite_words("an ab", &words, 0), "a range");
}

#[test]
fn cross_locale_explanations_render_with_provenance() {
    let registry = registry_for("en");
    for (query, spelling) in [
        ("argumenta", "args"),
        ("textus", "string (type)"),
        ("proba", "test"),
        ("discretio", "union"),
        ("imperium", "command"),
        ("si", "if"),
    ] {
        assert!(
            registry.lookup(query).is_none(),
            "{query} must take the fallback path"
        );
        let lookup = registry
            .lookup_cross_locale(query)
            .expect("packs load")
            .expect(query);
        assert!(
            matches!(&lookup, Lookup::Exact(entry) if entry.term == spelling),
            "{query}: {lookup:?}"
        );
        let plain = registry.render_query(query, false).unwrap().unwrap();
        assert!(plain.starts_with(&format!(
            "Note: in locale 'en', '{query}' is spelled '{spelling}'.\n"
        )));
        assert_eq!(
            plain.lines().skip(1).collect::<Vec<_>>(),
            crate::explain::render_plain(&registry.lookup(spelling).unwrap())
                .lines()
                .collect::<Vec<_>>()
        );
        let json = registry.render_query(query, true).unwrap().unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert_eq!(value["resolved_from"], query);
        assert_eq!(value["locale"], "en");
        assert_eq!(value["entry"]["term"], spelling);
    }
    assert!(
        registry
            .lookup_cross_locale("no_such_term_xyzzy")
            .unwrap()
            .is_none()
    );
}

#[test]
fn cross_locale_english_spelling_resolves_in_latin() {
    let registry = registry_for("la");
    let lookup = registry.lookup_cross_locale("fn").unwrap().unwrap();
    assert!(matches!(lookup, Lookup::Exact(entry) if entry.term == "functio"));
}

#[test]
fn ambiguous_foreign_spelling_is_not_guessed() {
    use std::collections::BTreeSet;
    let identity = Registry::load().unwrap();
    let active = registry_for("en");
    let mut candidates: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for locale in faber_package::package::EMBEDDED_LOCALE_IDS {
        let projected = registry_for(locale);
        for entry in identity.entries().iter().filter(|entry| entry.canonical) {
            let spelling = projected
                .spelling_of_identity(&entry.term)
                .unwrap_or(&entry.term);
            candidates
                .entry(spelling.to_owned())
                .or_default()
                .insert(entry.term.clone());
        }
    }
    let (query, _) = candidates
        .iter()
        .find(|(query, identities)| identities.len() > 1 && active.lookup(query).is_none())
        .expect("embedded packs have an ambiguous foreign spelling");
    assert!(
        active.render_query(query, false).unwrap().is_none(),
        "must not guess for {query}"
    );
}

#[test]
fn direct_queries_keep_existing_rendering() {
    let registry = registry_for("en");
    for query in ["fn", "function", "==="] {
        let lookup = registry.lookup(query).unwrap();
        assert_eq!(
            registry.render_query(query, false).unwrap().unwrap(),
            crate::explain::render_plain(&lookup)
        );
        assert_eq!(
            registry.render_query(query, true).unwrap().unwrap(),
            crate::explain::render_json(&lookup).unwrap()
        );
    }
}

#[test]
fn latex_explain_section_is_preserved_verbatim_across_locale_projections() {
    let source = "+++ toml\nterm = \"capta\"\nexplains = [\"capta\"]\nkind = \"type\"\ncategory = \"error\"\nsummary = \"Reifies the error channel.\"\nsyntax = \"trapped<R, T>\"\nlocale = \"en\"\n\n+++ latex explain\nFor $v \\in \\mathbb{Z}$ and `itera`, $\\mathrm{capta}(R, T) = R \\sqcup T$.\n\n+++ faber\nmain {}\n";
    let pack = crate::reference::ReferencePack::from_sources(
        &[("type/trapped/trapped.fab", source)],
        "redirects = []\n",
    )
    .expect("pack");
    let en_pack = load_embedded_locale_pack("en").expect("en pack");
    let en = pack.build_registry_for(&en_pack).expect("en registry");
    let Some(Lookup::Exact(entry)) = en.lookup("trap") else {
        panic!("expected en lookup for trap");
    };
    assert_eq!(
        entry.explain_latex.as_deref(),
        Some("For $v \\in \\mathbb{Z}$ and `itera`, $\\mathrm{capta}(R, T) = R \\sqcup T$.")
    );
    let plain = crate::explain::render_plain(&Lookup::Exact(entry));
    assert!(plain.contains("capta(R, T) = R ⊔ T"));
}

#[test]
fn embedded_pilots_render_locale_projected_grammar_sections() {
    let en = registry_for("en");
    let trap = en.lookup("trap").expect("en trap");
    let trap_plain = crate::explain::render_plain(&trap);
    assert!(
        trap_plain.contains("GRAMMAR\n    capta_expr ::= 'trap' block_stmt\n"),
        "expected en GRAMMAR section:\n{trap_plain}"
    );
    let trap_json: serde_json::Value =
        serde_json::from_str(&crate::explain::render_json(&trap).expect("trap json"))
            .expect("valid json");
    assert_eq!(trap_json["grammar_rules"][0]["id"], "capta_expr");
    assert_eq!(trap_json["grammar_rules"][0]["rhs"], "'trap' block_stmt");

    let ranged = en
        .lookup("saturating<W, lo ‥ hi>")
        .expect("en ranged saturating");
    let ranged_plain = crate::explain::render_plain(&ranged);
    assert!(ranged_plain.contains("range_argument ::= range_bound range_glyph range_bound"));
    assert!(ranged_plain.contains("range_glyph    ::= '‥' | '…'"));
    assert!(ranged_plain.contains("'size'? IDENTIFIER"));

    let la = registry_for("la");
    let la_capta = la.lookup("capta").expect("la capta");
    let la_plain = crate::explain::render_plain(&la_capta);
    assert!(
        la_plain.contains("GRAMMAR\n    capta_expr ::= 'capta' block_stmt\n"),
        "expected la GRAMMAR section:\n{la_plain}"
    );
}
