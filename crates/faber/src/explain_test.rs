use crate::explain::{
    Lookup, Registry, render_json, render_list, render_list_json, render_plain, render_search,
};
use crate::reference::ReferencePack;
use serde::Deserialize;

fn disk_registry() -> Registry {
    Registry::load().expect("embedded registry")
}

/// True in the private workspace, false in the public export: the export's
/// path rules (scripta/export-public/paths.txt) leave out the private backend
/// crates, so their presence beside this crate tells the two trees apart.
pub(crate) fn private_workspace() -> bool {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../radix-hir-rust")
        .is_dir()
}

#[test]
fn disk_registry_resolves_core_terms() {
    let registry = disk_registry();
    assert!(registry.lookup("≡").is_some());
    assert!(registry.lookup("→").is_some());
    assert!(registry.lookup("proba").is_some());
}

#[test]
fn lookup_resolves_terms_aliases_and_legacy() {
    let registry = disk_registry();
    assert!(matches!(registry.lookup("≡"), Some(Lookup::Exact(entry)) if entry.term == "≡"));
    assert!(
        matches!(registry.lookup("function"), Some(Lookup::Alias { entry, .. }) if entry.term == "functio")
    );
    assert!(
        matches!(registry.lookup("=="), Some(Lookup::Legacy { canonical, .. }) if canonical.term == "≡")
    );
    assert!(
        matches!(registry.lookup("==="), Some(Lookup::Legacy { canonical, .. }) if canonical.term == "≡")
    );
    assert!(
        matches!(registry.lookup("!=="), Some(Lookup::Legacy { canonical, .. }) if canonical.term == "≢")
    );
}

#[test]
fn every_declared_term_resolves() {
    let manifest = load_index_manifest();
    let registry = disk_registry();

    assert_eq!(
        registry.entries().len(),
        manifest.canonical_terms.len() + manifest.legacy_terms.len()
    );

    for term in &manifest.canonical_terms {
        assert_canonical_term(&registry, term);
    }

    for (term, canonical_term) in &manifest.legacy_canonical {
        assert_legacy_term(&registry, term, canonical_term);
    }

    for term in &manifest.excluded_terms {
        assert!(
            registry.lookup(term).is_none(),
            "excluded term {term:?} unexpectedly has explain coverage"
        );
    }
}

#[test]
fn all_entries_validate() {
    let registry = disk_registry();
    let manifest = load_index_manifest();
    assert_eq!(
        registry.entries().len(),
        manifest.canonical_terms.len() + manifest.legacy_terms.len()
    );
    // The private workspace also pins the exact count (270 explained terms plus
    // 22 legacy redirects), so an exemplum dropped from both the registry and
    // the manifest still fails here. The public export strips private exempla,
    // so there only the check above applies.
    if private_workspace() {
        assert_eq!(registry.entries().len(), 292);
    }

    for entry in registry.entries() {
        assert_ne!(entry.term, "");
        assert_ne!(entry.category, "");
        assert_ne!(entry.syntax, "");
        assert_ne!(entry.summary, "");
        assert!(
            entry.body.contains("```fab"),
            "{} missing fab example",
            entry.term
        );
    }
}

#[test]
fn render_plain_includes_short_contract() {
    let registry = disk_registry();
    let lookup = registry.lookup("≡").expect("lookup equality");
    let rendered = render_plain(&lookup);
    assert!(rendered.contains("NAME"));
    assert!(rendered.contains("SYNTAX"));
    assert!(rendered.contains("DESCRIPTION"));
    assert!(rendered.contains("<expression> ≡ <expression>"));
    assert!(rendered.contains("operator / comparison"));
    assert!(rendered.contains("main"));
    assert!(rendered.contains("RELATED"));
}

#[test]
fn render_legacy_uses_distinct_layout() {
    let registry = disk_registry();
    let lookup = registry.lookup("===").expect("lookup legacy equality");
    let rendered = render_plain(&lookup);
    assert!(rendered.contains("STATUS"));
    assert!(rendered.contains("legacy"));
    assert!(rendered.contains("USE INSTEAD"));
    assert!(rendered.contains("est"));
    assert!(rendered.contains("not canonical Faber source"));
}

#[test]
fn search_returns_ranked_candidates() {
    let registry = disk_registry();
    let hits = registry.search("equality");
    assert_ne!(hits, [] as [crate::explain::SearchHit<'_>; 0]);
    assert!(hits.iter().any(|hit| hit.entry.term == "≡"));
    assert!(hits.iter().any(|hit| hit.entry.term == "est"));

    let rendered = render_search("equality", &hits);
    assert!(rendered.starts_with("Search: equality"));
    assert!(rendered.contains("≡"));
    assert!(rendered.contains("est"));
}

#[test]
fn render_json_is_valid() {
    let registry = disk_registry();
    let lookup = registry.lookup("≡").expect("lookup equality");
    let rendered = render_json(&lookup).expect("json renders");
    let value: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");
    assert_eq!(value["term"], "≡");
    assert_eq!(value["canonical"], true);
}

#[test]
fn render_json_carries_exemplum_grammar_ids() {
    let registry = disk_registry();
    let lookup = registry.lookup("ab").expect("lookup ab");
    let rendered = render_json(&lookup).expect("json renders");
    let value: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");
    let grammar = value["grammar"].as_array().expect("grammar array");
    let ids: Vec<&str> = grammar.iter().filter_map(|id| id.as_str()).collect();
    assert_eq!(ids.first(), Some(&"fab_file"));
    assert!(ids.contains(&"itera_stmt"));
    assert!(ids.contains(&"range_expr"));
}

#[test]
fn render_json_omits_grammar_when_entry_has_none() {
    let registry = disk_registry();
    // The legacy redirect entry has no exemplum, so it declares no grammar ids;
    // its canonical target still does.
    let lookup = registry.lookup("==").expect("lookup legacy equality");
    let rendered = render_json(&lookup).expect("json renders");
    let value: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");
    assert!(value["entry"].get("grammar").is_none());
    assert!(value["canonical"].get("grammar").is_some());
}

#[test]
fn render_list_json_matches_plain_list_rows() {
    let registry = disk_registry();
    let rendered = render_list_json(&registry).expect("list json renders");
    let rows: Vec<serde_json::Value> = serde_json::from_str(&rendered).expect("valid json array");
    let canonical = registry.entries().iter().filter(|e| e.canonical).count();
    assert_eq!(rows.len(), canonical);

    let plain = render_list(&registry);
    for row in &rows {
        for field in ["term", "kind", "category", "summary"] {
            assert!(row[field].is_string(), "row missing {field}: {row}");
        }
        let summary = row["summary"].as_str().expect("summary");
        assert!(plain.contains(summary), "plain list lacks {summary}");
    }
    // Plain list ignores --json: still the sectioned fixed-width text.
    assert!(plain.starts_with("KEYWORDS\n"));
}

#[derive(Debug, Deserialize)]
struct LegacyRedirectsFile {
    redirects: Vec<LegacyRedirectRow>,
}

#[derive(Debug, Deserialize)]
struct LegacyRedirectRow {
    term: String,
    canonical: String,
}

#[derive(Debug, Deserialize)]
struct ExcludedTermsFile {
    terms: Vec<String>,
}

fn load_index_manifest() -> IndexManifestView {
    let pack = ReferencePack::embedded().expect("embedded reference");
    let legacy: LegacyRedirectsFile = toml::from_str(include_str!(
        "../../../corpus/reference/legacy-redirects.toml"
    ))
    .expect("legacy redirects");
    let excluded: ExcludedTermsFile = toml::from_str(include_str!(
        "../../../corpus/reference/excluded-terms.toml"
    ))
    .expect("excluded terms");
    let legacy_canonical = legacy
        .redirects
        .iter()
        .map(|row| (row.term.clone(), row.canonical.clone()))
        .collect::<Vec<_>>();
    let legacy_terms = legacy_canonical
        .iter()
        .map(|(term, _)| term.clone())
        .collect();
    IndexManifestView {
        canonical_terms: pack
            .terms()
            .iter()
            .map(|record| record.term.clone())
            .collect(),
        legacy_terms,
        legacy_canonical,
        excluded_terms: excluded.terms,
    }
}

struct IndexManifestView {
    canonical_terms: Vec<String>,
    legacy_terms: Vec<String>,
    legacy_canonical: Vec<(String, String)>,
    excluded_terms: Vec<String>,
}

fn assert_canonical_term(registry: &Registry, term: &str) {
    match registry.lookup(term) {
        Some(Lookup::Exact(entry)) => assert_eq!(entry.term, term),
        other => panic!("expected canonical lookup for {term:?}, got {other:?}"),
    }
}

fn assert_legacy_term(registry: &Registry, term: &str, canonical_term: &str) {
    match registry.lookup(term) {
        Some(Lookup::Legacy {
            entry, canonical, ..
        }) => {
            assert_eq!(entry.term, term);
            assert!(!entry.canonical);
            assert_eq!(canonical.term, canonical_term);
        }
        other => panic!("expected legacy lookup for {term:?}, got {other:?}"),
    }
}

#[test]
fn search_empty_query_returns_empty() {
    let registry = disk_registry();
    let hits = registry.search("");
    assert_eq!(hits, [] as [crate::explain::SearchHit<'_>; 0]);
    let rendered = render_search("", &hits);
    assert!(rendered.starts_with("Search: "));
}

#[test]
fn lookup_nonexistent_term_returns_none() {
    let registry = disk_registry();
    assert!(registry.lookup("no_such_term_xyzzy").is_none());
    assert!(registry.lookup("").is_none());
}

#[test]
fn builtin_type_pages_cover_the_method_surface() {
    let registry = disk_registry();
    for (query, expected) in [
        ("string", "uppercase()"),
        ("char", "digit()"),
        ("list", "append(x)"),
        ("map", "put(k, v)"),
        ("set", "union(t)"),
        ("range", "step"),
    ] {
        let lookup = registry
            .lookup(query)
            .unwrap_or_else(|| panic!("{query} resolves"));
        let page = render_plain(&lookup);
        assert!(
            page.contains(expected),
            "{query} page lacks {expected}: {page}"
        );
    }
}

#[test]
fn member_queries_resolve_to_the_parent_type() {
    let registry = disk_registry();

    match registry
        .lookup("string.split()")
        .expect("member call query")
    {
        Lookup::Member {
            query,
            parent,
            method,
            documented,
        } => {
            assert_eq!(query, "string.split()");
            assert_eq!(parent.term, "string");
            assert_eq!(method, "split");
            assert!(documented, "the string page names split");
        }
        other => panic!("expected member lookup, got {other:?}"),
    }

    // A bare member query (no call parentheses) resolves the same way, here through the
    // `list` alias rather than an exact term.
    match registry.lookup("list.append").expect("bare member query") {
        Lookup::Member {
            parent,
            method,
            documented,
            ..
        } => {
            assert_eq!(parent.term, "lista");
            assert_eq!(method, "append");
            assert!(documented, "the lista page names append");
        }
        other => panic!("expected member lookup, got {other:?}"),
    }

    // A member the parent page never names still shows the parent, and says so.
    match registry
        .lookup("string.no_such_method()")
        .expect("unknown member still resolves to the parent")
    {
        Lookup::Member {
            parent, documented, ..
        } => {
            assert_eq!(parent.term, "string");
            assert!(!documented);
        }
        other => panic!("expected member lookup, got {other:?}"),
    }

    assert!(registry.lookup("nosuchtype.split()").is_none());
    assert!(registry.lookup("string.").is_none());
    assert!(registry.lookup(".split()").is_none());
}

#[test]
fn mainstream_prior_queries_resolve_to_a_page() {
    let registry = disk_registry();
    for (query, expected_term) in [
        ("len", "string"),
        ("size", "string"),
        ("upper", "string"),
        ("uppercase", "string"),
        ("toUpper", "string"),
        ("to_upper", "string"),
        ("concat", "string"),
        ("text", "string"),
        ("fs", "importa"),
        ("read_file", "importa"),
        ("norma", "importa"),
        ("console", "importa"),
        ("process", "importa"),
        ("eq", "≡"),
        ("none", "nihil"),
        ("null", "nulla"),
    ] {
        match registry.lookup(query) {
            Some(Lookup::Alias { entry, .. }) => {
                assert_eq!(entry.term, expected_term, "alias {query}")
            }
            other => panic!("expected alias for {query}, got {other:?}"),
        }
    }

    assert!(matches!(registry.lookup("+"), Some(Lookup::Exact(entry)) if entry.term == "+"));
}

#[test]
fn mainstream_prior_pages_carry_actionable_guidance() {
    let registry = disk_registry();

    let string_page = render_plain(&registry.lookup("len").expect("len resolves"));
    assert!(string_page.contains("length()"), "{string_page}");
    assert!(string_page.contains("uppercase()"), "{string_page}");

    let fs_page = render_plain(&registry.lookup("fs").expect("fs resolves"));
    assert!(fs_page.contains("faber doc norma"), "{fs_page}");

    let none_page = render_plain(&registry.lookup("none").expect("none resolves"));
    assert!(none_page.contains("nulla"), "{none_page}");

    let plus_page = render_plain(&registry.lookup("+").expect("+ resolves"));
    assert!(plus_page.contains("concatenat"), "{plus_page}");

    let eq_page = render_plain(&registry.lookup("eq").expect("eq resolves"));
    assert!(eq_page.contains("≡"), "{eq_page}");

    let size_disk = render_plain(
        &registry
            .lookup("size")
            .expect("size resolves in identity registry"),
    );
    assert!(size_disk.contains("length()"), "{size_disk}");
    assert!(size_disk.contains("size N"), "{size_disk}");

    let en_registry = Registry::load_for_locale(Some("en")).expect("en registry loads");
    let size_lookup = en_registry.lookup("size").expect("size resolves in en");
    let size_page = render_plain(&size_lookup);
    assert!(size_page.contains("length()"), "{size_page}");
    assert!(size_page.contains("size N"), "{size_page}");
}

#[test]
fn member_render_and_json_name_the_method() {
    let registry = disk_registry();
    let lookup = registry.lookup("string.split()").expect("member query");

    let page = render_plain(&lookup);
    assert!(page.contains("METHOD"), "{page}");
    assert!(page.contains("`split` is documented"), "{page}");

    let rendered = render_json(&lookup).expect("json renders");
    let value: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");
    assert_eq!(value["resolved_via"], "member");
    assert_eq!(value["query"], "string.split()");
    assert_eq!(value["method"], "split");
    assert_eq!(value["documented"], true);
    assert_eq!(value["entry"]["term"], "string");

    let unknown = registry
        .lookup("string.no_such_method()")
        .expect("member query");
    let page = render_plain(&unknown);
    assert!(page.contains("does not name `no_such_method`"), "{page}");

    for query in [
        "string.upper()",
        "string.len()",
        "string.join()",
        "char.uppercase()",
        "list.size()",
        "range.length()",
    ] {
        let lookup = registry.lookup(query).expect("member query");
        let method = query.split('.').nth(1).unwrap().trim_end_matches("()");
        let page = render_plain(&lookup);
        assert!(
            page.contains(&format!("does not name `{method}`")),
            "{query}: {page}"
        );
        let value: serde_json::Value =
            serde_json::from_str(&render_json(&lookup).unwrap()).unwrap();
        assert_eq!(value["documented"], false, "{query}");
    }
    for query in [
        "string.starts_with()",
        "string.replace()",
        "char.letter()",
        "list.filter()",
        "map.delete()",
        "set.difference_symmetric()",
    ] {
        let lookup = registry.lookup(query).expect("member query");
        let value: serde_json::Value =
            serde_json::from_str(&render_json(&lookup).unwrap()).unwrap();
        assert_eq!(value["documented"], true, "{query}");
    }

    for method in ["up", "case", "lengthy", "string"] {
        let query = format!("string.{method}()");
        let lookup = registry.lookup(&query).expect("member query");
        let page = render_plain(&lookup);
        assert!(
            page.contains(&format!("does not name `{method}`")),
            "{page}"
        );
        let json = render_json(&lookup).expect("json renders");
        let value: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(value["documented"], false, "{query}");
    }
}

#[test]
fn member_reference_matching_survives_reader_projection() {
    for locale in ["en", "la"] {
        let registry = Registry::load_for_locale(Some(locale)).expect("reader registry");
        for (query, expected) in [
            ("string.split()", true),
            ("string.upper()", false),
            ("string.len()", false),
        ] {
            let lookup = registry.lookup(query).expect("member query");
            let value: serde_json::Value =
                serde_json::from_str(&render_json(&lookup).unwrap()).unwrap();
            assert_eq!(value["documented"], expected, "{locale}: {query}");
        }
    }
}

#[test]
fn explain_is_alias_resolves_and_est_wording() {
    let registry = disk_registry();
    assert!(
        matches!(registry.lookup("is"), Some(Lookup::Alias { entry, .. }) if entry.term == "est")
    );
    let est = render_plain(&registry.lookup("est").expect("est resolves"));
    assert!(est.contains("is none"));
    assert!(!est.contains("est null"));
}

#[test]
fn wave2_aliases_unicode_lookalikes_and_norma_redirects_resolve() {
    let registry = Registry::load_for_locale(Some("en")).expect("en registry");

    for (alias, expected_term, expected_guidance) in [
        ("trim", "string", "trim()"),
        ("to_string", "string", "↦ string"),
        ("join", "list", "join(sep)"),
        ("remove_at", "list", "remove_first()"),
        ("delete", "map", "delete(k)"),
        ("cast", "↦", "↦"),
        ("try_parse", "↦", "try_parse"),
        ("fault", "trapped", "norma:fault"),
        ("main args", "args", "main args"),
    ] {
        let lookup = registry
            .lookup(alias)
            .unwrap_or_else(|| panic!("expected lookup for {alias}"));
        match &lookup {
            Lookup::Alias { entry, .. } => {
                assert_eq!(entry.term, expected_term, "alias {alias}")
            }
            other => panic!("expected alias for {alias}, got {other:?}"),
        }
        let rendered = render_plain(&lookup);
        assert!(
            rendered.contains(expected_guidance),
            "alias {alias} page should explain {expected_guidance:?}:\n{rendered}"
        );
    }

    assert!(matches!(
        registry.lookup("≠"),
        Some(Lookup::Legacy { canonical, .. }) if canonical.term == "≢"
    ));
    assert!(matches!(
        registry.lookup("⇔"),
        Some(Lookup::Legacy { canonical, .. }) if canonical.term == "≡"
    ));

    // Multi-word member fallback (`string split` -> `string.split`).
    assert!(matches!(
        registry.lookup("string split"),
        Some(Lookup::Member { parent, method, .. }) if parent.term == "string" && method == "split"
    ));

    // `norma:<module>` and `norma:<module>.<member>` redirect to `faber doc norma:<module>`.
    for query in [
        "norma:console",
        "norma:console.print",
        "norma:fs.read_file()",
    ] {
        let lookup = registry
            .lookup(query)
            .unwrap_or_else(|| panic!("expected norma redirect for {query}"));
        let plain = render_plain(&lookup);
        assert!(plain.contains("faber doc norma:"), "{query}: {plain}");
        let json = render_json(&lookup).expect("json renders");
        let value: serde_json::Value = serde_json::from_str(&json).expect("valid json");
        assert_eq!(value["resolved_via"], "norma_module");
    }
}

#[test]
fn english_explain_pages_strip_corpus_harness_boilerplate_and_latin_headers() {
    let registry = Registry::load_for_locale(Some("en")).expect("en registry");
    for term in ["public", "exit", "import"] {
        let rendered = registry
            .render_query(term, false)
            .expect("render")
            .unwrap_or_else(|| panic!("expected entry for {term}"));
        assert!(!rendered.contains("GRAMMAR:"), "{term}: {rendered}");
        assert!(!rendered.contains("EXPECTED OUTPUT:"), "{term}: {rendered}");
        assert!(!rendered.contains("BACKEND:"), "{term}: {rendered}");
        assert!(!rendered.contains("Harness compiles"), "{term}: {rendered}");
        assert!(
            !rendered.contains("Requires module layout:"),
            "{term}: {rendered}"
        );
    }
    let public_page = registry.render_query("public", false).unwrap().unwrap();
    assert!(!public_page.contains("publica —"), "{public_page}");
    let exit_page = registry.render_query("exit", false).unwrap().unwrap();
    assert!(!exit_page.contains("exitus —"), "{exit_page}");
    let import_page = registry.render_query("import", false).unwrap().unwrap();
    assert!(!import_page.contains("importa —"), "{import_page}");
}

#[test]
fn english_explain_strips_leading_dot_trailing_parens_and_folds_case() {
    let registry = Registry::load_for_locale(Some("en")).expect("en registry");
    for (query, expected_term, expected_guidance) in [
        (".substring", "string", "slice"),
        ("splitn", "string", "split"),
        ("join(", "list", "join"),
        ("TOUPPER", "string", "uppercase"),
        (".ToUpper(", "string", "uppercase"),
        ("Map", "map", "map<K, V>"),
        ("Result", "trapped", "⇥"),
        ("error", "trapped", "do"),
        ("get", "map", "get(k)"),
        ("unwrap_or", "coalesce", "coalesce"),
        ("?", "?.", "T ∪ none"),
    ] {
        let lookup = registry
            .lookup(query)
            .unwrap_or_else(|| panic!("expected lookup for {query}"));
        let term = match &lookup {
            Lookup::Exact(entry) | Lookup::Alias { entry, .. } => entry.term.as_str(),
            Lookup::Legacy { canonical, .. } => canonical.term.as_str(),
            other => panic!("unexpected lookup for {query}: {other:?}"),
        };
        assert_eq!(term, expected_term, "query {query}");
        let rendered = render_plain(&lookup);
        assert!(
            rendered.contains(expected_guidance),
            "query {query} page should mention {expected_guidance:?}:\n{rendered}"
        );
    }
}
