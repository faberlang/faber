use crate::embedded_corpus::*;

#[path = "../build_support/corpus_frontmatter.rs"]
mod build_corpus_frontmatter;

#[test]
fn embedded_corpus_index_loads_public_reference_entries() {
    let entries = index().expect("decode embedded corpus index");
    assert!(
        entries.len() >= 1900,
        "expected >= 1900 embedded entries, got {}",
        entries.len()
    );
    // Private kernel subtrees and sibling-data-file insere cases must not be embedded.
    for entry in entries {
        assert!(
            !entry.id.starts_with("reference/kernel/cuda/")
                && !entry.id.starts_with("reference/kernel/cross/")
                && !entry.id.starts_with("reference/kernel/circled-dot/")
                && !entry.id.starts_with("reference/kernel/middle-dot/")
                && !entry.id.starts_with("reference/kernel/circled-times/")
                && !entry.id.starts_with("reference/kernel/transpose/")
                && !entry.id.starts_with("reference/kernel/silu/"),
            "private kernel entry leaked into embedded corpus: {}",
            entry.id
        );
        assert!(
            entry.id != "reference/keyword/insere/insere.fab"
                && entry.id != "reference/operator-group/class-constant-read/read.fab"
                && entry.id != "reference/operator-group/insere/insere-local.fab",
            "sibling-data-file case should not be embedded: {}",
            entry.id
        );
        assert!(
            !entry.term.is_empty()
                && !entry.category.is_empty()
                && !entry.locale.is_empty()
                && !entry.summary.is_empty(),
            "embedded entry missing required search metadata: {}",
            entry.id
        );
        if !entry.is_package {
            assert!(
                !entry.grammar.is_empty(),
                "embedded file entry missing grammar metadata: {}",
                entry.id
            );
        }
    }
}

#[test]
fn embedded_corpus_excludes_reject_by_default_and_finds_both_diagnostic_forms() {
    let default_hits = search(None, &CorpusFilter::default(), Some("en")).expect("default search");
    assert!(!default_hits.is_empty());
    assert!(
        default_hits
            .iter()
            .all(|e| !e.is_reject && e.diagnostics.is_empty() && e.canonical),
        "default search must exclude reject, diagnostic, and non-canonical entries"
    );
    assert!(
        default_hits
            .iter()
            .all(|e| !e.id.starts_with("reference/reject/")
                && !e.kind.eq_ignore_ascii_case("reject")),
        "default search must not leak reject entries"
    );

    // Plural `diagnostics = [...]` form.
    let plural_filter = CorpusFilter {
        diagnostic: Some("E0297".to_owned()),
        ..Default::default()
    };
    let plural_hits = search(None, &plural_filter, Some("en")).expect("plural diag search");
    assert!(
        !plural_hits.is_empty(),
        "expected diagnostic E0297 hits in embedded corpus"
    );
    assert!(
        plural_hits
            .iter()
            .all(|e| e.is_reject && e.diagnostics.iter().any(|d| d == "E0297"))
    );

    // Singular `diagnostic = "..."` form.
    let singular_filter = CorpusFilter {
        diagnostic: Some("E1459".to_owned()),
        ..Default::default()
    };
    let singular_hits = search(None, &singular_filter, Some("en")).expect("singular diag search");
    assert!(
        !singular_hits.is_empty(),
        "expected singular diagnostic E1459 hits in embedded corpus"
    );
    assert!(
        singular_hits
            .iter()
            .all(|e| e.is_reject && e.diagnostics.iter().any(|d| d == "E1459"))
    );
}

#[test]
fn embedded_corpus_projects_locale_terms_for_english_search_and_display() {
    let en_proj = LocaleProjection::load(Some("en")).expect("load en projection");
    assert!(
        LocaleProjection::load(Some("la")).is_none(),
        "la is the canonical identity locale"
    );

    let type_filter = CorpusFilter {
        category: Some("type".to_owned()),
        ..Default::default()
    };
    let bool_hits = search(Some("bool"), &type_filter, Some("en")).expect("bool search");
    let bivalens = bool_hits
        .iter()
        .find(|e| e.term == "bivalens")
        .expect("English search for 'bool' should match canonical term 'bivalens'");
    assert_eq!(en_proj.term_for(bivalens), "bool");
    assert!(
        en_proj.summary_for(&bivalens.summary).contains("`bool`"),
        "English summary projection should rewrite `bivalens` to `bool`: {}",
        en_proj.summary_for(&bivalens.summary)
    );

    let term_filter = CorpusFilter {
        term: Some("bool".to_owned()),
        ..Default::default()
    };
    let term_hits = search(None, &term_filter, Some("en")).expect("term bool search");
    assert!(
        term_hits.iter().any(|e| e.term == "bivalens"),
        "--term bool in en locale should match canonical term 'bivalens'"
    );

    let fs_hits = search(
        Some("fs lege carpe hauri"),
        &CorpusFilter::default(),
        Some("en"),
    )
    .expect("fs search");
    let fs_entry = fs_hits
        .iter()
        .find(|e| e.term == "fs lege carpe hauri")
        .expect("the fs routes example");
    let displayed_term = en_proj.term_for(fs_entry);
    assert!(
        displayed_term.contains("read") && !displayed_term.contains("lege"),
        "composite terms should project `lege` to `read`: {displayed_term}"
    );
    let displayed_summary = en_proj.summary_for(&fs_entry.summary);
    assert!(
        displayed_summary.contains("read<string>") && !displayed_summary.contains("textus"),
        "bare summary identifiers should project: {displayed_summary}"
    );
}

#[test]
fn embedded_corpus_full_text_search_and_resolve_work() {
    let filter = CorpusFilter {
        category: Some("arithmetic".to_owned()),
        ..Default::default()
    };
    let hits = search(Some("print"), &filter, Some("en")).expect("arithmetic search");
    assert!(!hits.is_empty(), "expected arithmetic print hits");

    let first = hits[0];
    let resolved = resolve_entry(&first.id).expect("resolve by full id");
    assert_eq!(resolved.id, first.id);

    let source = read_source(resolved).expect("read embedded source");
    assert!(source.contains("+++"));
}

#[test]
fn embedded_corpus_textus_escapes_stdout_keeps_the_printed_carriage_return() {
    use radix::module::driver::{SectionFormat, SectionStream, split_frontmatter};

    let entry = resolve_entry("reference/literal/textus/escapes.fab")
        .expect("resolve the textus escapes entry from the embedded index");
    let source = read_source(entry).expect("read the embedded textus escapes source");
    let split = split_frontmatter(source).expect("split the embedded textus escapes source");
    let stdout = split
        .stream_sections()
        .into_iter()
        .find(|section| section.stream == SectionStream::Stdout)
        .expect("the textus escapes case carries an expected stdout section");
    assert_eq!(stdout.format, SectionFormat::Text);
    assert!(
        stdout
            .content
            .as_bytes()
            .windows(b"cr[\r]x".len())
            .any(|window| window == b"cr[\r]x"),
        "the embedded expected stdout lost the printed carriage return: {:?}",
        stdout.content
    );
    assert!(
        !stdout
            .content
            .as_bytes()
            .windows(b"cr[\n]".len())
            .any(|window| window == b"cr[\n]"),
        "the embedded expected stdout carries a bare LF where the program prints CR"
    );
}

#[test]
fn embedded_corpus_materializes_to_cache_dir() {
    let temp = tempfile::tempdir().expect("tempdir");
    let root = materialize_corpus_root_in(temp.path()).expect("materialize corpus");
    assert!(root.join(COMPLETE_MARKER).is_file());
    assert!(root.join("reference/corpus.toml").is_file());
    // Second call reuses the published directory.
    let root2 = materialize_corpus_root_in(temp.path()).expect("reuse materialized corpus");
    assert_eq!(root, root2);
}

#[test]
fn structural_grammar_validation_accepts_known_and_rejects_unknown_or_empty() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let known = build_corpus_frontmatter::load_known_grammar_ids(&repo_root);
    assert!(known.contains("fab_file"));
    assert!(known.contains("functio_decl"));

    let valid = vec!["fab_file".to_owned(), "functio_decl".to_owned()];
    build_corpus_frontmatter::validate_grammar_ids("reference/sample.fab", &valid, true, &known)
        .expect("known grammar productions should validate");

    let empty_err =
        build_corpus_frontmatter::validate_grammar_ids("reference/empty.fab", &[], true, &known)
            .expect_err("empty grammar list must be rejected for embed = true");
    assert!(empty_err.contains("non-empty grammar"));

    let invalid = vec!["fab_file".to_owned(), "nonexistent_prod_xyz".to_owned()];
    let unknown_err =
        build_corpus_frontmatter::validate_grammar_ids("reference/bad.fab", &invalid, true, &known)
            .expect_err("unknown grammar production must be rejected");
    assert!(unknown_err.contains("nonexistent_prod_xyz"));
}

#[test]
fn package_grammar_derivation_extracts_valid_productions() {
    let repo_root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let known = build_corpus_frontmatter::load_known_grammar_ids(&repo_root);
    let sources = vec![
        "import \"norma:clock\"\nclass Widget {}\nfn build() -> int { return 1 }\nmain { print build() }\n".to_owned(),
        "suite \"smoke\" {\n    test \"ok\" { assert true }\n}\n".to_owned(),
    ];
    let derived = build_corpus_frontmatter::derive_package_grammar(&sources, &known);
    assert!(derived.contains(&"fab_file".to_owned()));
    assert!(derived.contains(&"program".to_owned()));
    assert!(derived.contains(&"importa_decl".to_owned()));
    assert!(derived.contains(&"genus_decl".to_owned()));
    assert!(derived.contains(&"functio_decl".to_owned()));
    assert!(derived.contains(&"incipit_stmt".to_owned()));
    assert!(derived.contains(&"probandum_decl".to_owned()));
    assert!(derived.contains(&"proba_stmt".to_owned()));
    build_corpus_frontmatter::validate_grammar_ids("product/demo", &derived, true, &known)
        .expect("derived package grammar must validate against grammar.jsonl");
}

#[test]
fn embedded_corpus_search_accepts_multi_word_queries_in_any_order() {
    let filter = CorpusFilter::default();
    let forward = search(Some("string split"), &filter, Some("en")).expect("forward search");
    let reversed = search(Some("split string"), &filter, Some("en")).expect("reversed search");
    assert!(!forward.is_empty(), "multi-word search must return entries");
    assert!(
        forward
            .iter()
            .any(|entry| entry.id == "reference/keyword/textus/textus-transformationes.fab"),
        "string split should reach the text transformation example"
    );

    let mut forward_ids: Vec<&str> = forward.iter().map(|entry| entry.id.as_str()).collect();
    let mut reversed_ids: Vec<&str> = reversed.iter().map(|entry| entry.id.as_str()).collect();
    forward_ids.sort_unstable();
    reversed_ids.sort_unstable();
    assert_eq!(
        forward_ids, reversed_ids,
        "word order must not change the matched set"
    );
}

#[test]
fn embedded_corpus_search_ranks_phrase_matches_first() {
    let hits = search(
        Some("fs lege carpe hauri"),
        &CorpusFilter::default(),
        Some("en"),
    )
    .expect("phrase search");
    assert_eq!(
        hits.first().map(|entry| entry.id.as_str()),
        Some("reference/concept/fs-lege-carpe-hauri/solum-lege-generic.fab"),
        "the entry carrying the whole phrase must rank first"
    );
}

#[test]
fn embedded_corpus_search_common_english_queries_return_canonical_examples() {
    let cases = [
        (
            "split",
            "reference/keyword/textus/textus-transformationes.fab",
        ),
        ("join", "reference/concept/extende/methodi-extende.fab"),
        (
            "parse int",
            "reference/operator-group/conversion/conversion-trap.fab",
        ),
        (
            "read file",
            "reference/concept/fs-lege-carpe-hauri/solum-lege-generic.fab",
        ),
        (
            "write file",
            "reference/concept/fs-lege-carpe-hauri/solum-lege-generic.fab",
        ),
        (
            "uppercase",
            "reference/keyword/textus/textus-transformationes.fab",
        ),
        (
            "length",
            "reference/operator-group/list-t-size-lo-dot-dot-hi/ranged-length.fab",
        ),
        (
            "map iteration",
            "reference/keyword/itera/optional-binder.fab",
        ),
    ];
    for (query, expected) in cases {
        let hits = search(Some(query), &CorpusFilter::default(), Some("en"))
            .unwrap_or_else(|err| panic!("search {query}: {err}"));
        assert!(!hits.is_empty(), "search {query} returned no entries");
        assert!(
            hits.iter().any(|entry| entry.id == expected),
            "search {query} did not include {expected}; got {:?}",
            hits.iter()
                .map(|entry| entry.id.as_str())
                .collect::<Vec<_>>()
        );
    }
}

#[test]
fn embedded_corpus_search_finds_file_writes_and_map_loops() {
    for (query, id, source_fragment) in [
        (
            "write file",
            "reference/concept/fs-lege-carpe-hauri/solum-lege-generic.fab",
            "charta.write_file(textPath",
        ),
        (
            "map iteration",
            "reference/keyword/itera/optional-binder.fab",
            "let map<string, string> people ← { \"a\": \"A\", \"b\": \"B\" }\n\n    for ref people {",
        ),
    ] {
        let hits = search(Some(query), &CorpusFilter::default(), Some("en")).expect("search");
        let entry = hits
            .iter()
            .find(|entry| entry.id == id)
            .expect("relevant example");
        let source = read_source(entry).expect("embedded source");
        assert!(
            source.contains(source_fragment),
            "{id} must demonstrate {query}"
        );
    }
}
