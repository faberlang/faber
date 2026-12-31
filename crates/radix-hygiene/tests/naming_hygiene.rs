use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

const BUDGETS: &str = include_str!("naming_budgets.toml");
const ROWLESS_LATIN_STEMS: &[&str] = &[
    "octeti",
    "forma",
    "exemplum",
    "nativum",
    "proba",
    "assertio",
    // Additional rowless Latin words found in Rust identifiers.
    "causa",
    "exempla",
    "figura",
    "genera",
    "membrum",
    "nexum",
    "nuntius",
    "punctum",
    "signum",
    "structa",
    "activatio",
];

/// Crate that owns the Latin Zone lexical keyword/token registry and is exempt
/// from English Zone ratchets. Every other crate under `crates/` belongs to the
/// Entry Wall, English Zone, or Exit Projection Wall and is scanned.
const SEAM2_LATIN_ZONE_CRATE: &str = "radix-lexer";

/// Boundary roles classify counted literals; they do not exempt whole files.
const SEAM2_LATIN_BOUNDARY_FILES: &[(&str, &str)] = &[
    ("crates/radix-locale/src/lib.rs", "projection"),
    ("crates/radix-semantic/src/locale.rs", "projection"),
    ("crates/radix-intrinsics/src/registry.rs", "spec"),
    ("crates/radix-types/src/types.rs", "spec"),
    (
        "crates/radix-semantic-catalog/src/catalog_syntax.rs",
        "catalog",
    ),
    (
        "crates/radix-semantic-catalog/src/catalog_semantic.rs",
        "catalog",
    ),
    ("crates/radix-semantic-core/src/builtins/faults.rs", "spec"),
];

fn boundary_role(path: &str) -> Option<&'static str> {
    SEAM2_LATIN_BOUNDARY_FILES
        .iter()
        .find(|(file, _)| *file == path)
        .map(|(_, role)| *role)
}

fn count_zone_latin_inventory_matches(
    source: &str,
    path: &str,
    vocab: &BTreeSet<String>,
    types: &BTreeSet<String>,
) -> (usize, usize) {
    let count = rust_string_literals_with_spans(source)
        .iter()
        .filter(|(_, literal, _, _)| seam2_inventory_literal(literal, vocab, types))
        .count();
    if boundary_role(path).is_some() {
        (0, count)
    } else {
        (count, 0)
    }
}

// Composite labels are restricted to two tokens ending in a distinct Latin type.
fn seam2_inventory_literal(
    literal: &str,
    vocab: &BTreeSet<String>,
    types: &BTreeSet<String>,
) -> bool {
    if vocab.contains(literal) {
        return true;
    }
    let mut parts = literal.split_whitespace();
    matches!((parts.next(), parts.next(), parts.next()), (Some(_), Some(last), None) if types.contains(last))
}

fn seam2_latin_types(root: &Path, la_only: &BTreeSet<String>) -> BTreeSet<String> {
    pack_rows(&root.join("locale/la/pack.toml"))
        .into_iter()
        .filter_map(|(section, _, spelling)| {
            (section == "types" && la_only.contains(&spelling)).then_some(spelling)
        })
        .collect()
}

/// Latin words that are also product or compatibility names, so a fragment
/// match is not a leak. `proba` is the test-runner product name and the
/// `.proba` case extension (naming R5.3); excluding it from fragment stems
/// means a composite such as `"proba dispatch"` is not fragment-counted.
const SEAM2_LATIN_FRAGMENT_BOUNDARIES: &[&str] = &["proba"];

/// Entirely Latin enums that belong to a named projection boundary rather
/// than to English Zone naming. `FrameTypeKind` is owned by `locale.rs`, the
/// canonical source-projection table.
const SEAM2_LATIN_ENUM_BOUNDARIES: &[(&str, &str)] = &[
    ("crates/radix-locale/src/lib.rs", "FrameTypeKind"),
    ("crates/radix-semantic/src/locale.rs", "FrameTypeKind"),
];

/// Rowless Latin stems counted in English Zone `pub enum` variants.
///
/// Excludes `signum`, which is a universal mathematical term (`MirCollectionOp::Signum`).
const SEAM2_ROWLESS_ENUM_STEMS: &[&str] = &[
    "octeti",
    "forma",
    "exemplum",
    "nativum",
    "proba",
    "assertio",
    "causa",
    "exempla",
    "figura",
    "genera",
    "membrum",
    "nexum",
    "nuntius",
    "punctum",
    "structa",
    "activatio",
];

/// Short (< 4 chars) Latin construct heads that unambiguously identify Latin
/// enum variants in the English Zone (for example `Fac`, `FacBatch`, `De`, `Ex`, `Si`).
const SEAM2_SHORT_LATIN_VARIANTS: &[&str] =
    &["fac", "dum", "cum", "fer", "sit", "si", "ad", "de", "ex"];

#[test]
fn declaration_scan_covers_functions_types_modules_variants_and_test_names() {
    let source = r"
        mod rowless_module {
            fn emit_filum_sum() {}
            struct OctetiBuffer;
            enum Fixture {
                #[cfg(test)] LatinVariant { value: u8 },
                PlainVariant,
                TupleVariant(u8),
            }
            #[test]
            fn rowless_test_name() {}
        }
    ";
    let scrubbed = radix_hygiene::scrub_rust_source(source);
    let names = declaration_identifiers(&scrubbed);

    for expected in [
        "rowless_module",
        "emit_filum_sum",
        "OctetiBuffer",
        "Fixture",
        "LatinVariant",
        "PlainVariant",
        "TupleVariant",
        "rowless_test_name",
    ] {
        assert!(
            names.iter().any(|name| name == expected),
            "missing {expected}: {names:?}"
        );
    }
}

#[test]
fn spelling_matcher_uses_word_boundaries_and_omits_placeholders() {
    assert!(contains_words("emit_filum_thread", "filum"));
    assert!(contains_words("emitFilumThread", "thread"));
    assert!(!contains_words("emitfilumthread", "filum"));
    assert!(!contains_words(
        &without_placeholders("use {filum} in English"),
        "filum"
    ));
}

#[test]
fn workspace_identifiers_follow_naming_ratchets() {
    let root = workspace_root();
    let pairs = construct_spelling_pairs(&root);
    let identifiers = collect_workspace_identifiers(&root);
    assert!(
        !identifiers.is_empty(),
        "workspace Rust identifier scan found no declarations"
    );

    let identifier_words = identifiers
        .iter()
        .map(|name| words(name))
        .collect::<Vec<_>>();
    let pair_words = pairs
        .iter()
        .map(|(la, en)| (words(la), words(en)))
        .collect::<Vec<_>>();
    let mixed_pairs = identifier_words
        .iter()
        .filter(|identifier| {
            pair_words.iter().any(|(la, en)| {
                contains_sequence(identifier, la) && contains_sequence(identifier, en)
            })
        })
        .count();
    let rowless_words = ROWLESS_LATIN_STEMS
        .iter()
        .map(|stem| words(stem))
        .collect::<Vec<_>>();
    let rowless = identifier_words
        .iter()
        .filter(|identifier| {
            rowless_words
                .iter()
                .any(|stem| contains_sequence(identifier, stem))
        })
        .count();

    println!(
        "naming baselines: mixed_pair_identifiers={mixed_pairs}, rowless_latin_identifiers={rowless}"
    );
    if std::env::var_os("SEAM2_INVENTORY").is_some() {
        let mut files = Vec::new();
        collect_rust_files(&root, &mut files);
        files.sort();
        for path in files {
            let Ok(source) = fs::read_to_string(&path) else {
                continue;
            };
            let rel = relative_unix_path(&root, &path);
            let names = declaration_identifiers(&radix_hygiene::scrub_rust_source(&source));
            for (ordinal, name) in numbered_identifiers(&names) {
                let identifier = words(name);
                let matched_pairs: Vec<_> = pairs
                    .iter()
                    .zip(&pair_words)
                    .filter(|(_, (la, en))| {
                        contains_sequence(&identifier, la) && contains_sequence(&identifier, en)
                    })
                    .map(|((la, en), _)| format!("{la}={en}"))
                    .collect();
                if !matched_pairs.is_empty() {
                    println!(
                        "SEAM2\tidentifier-mixed\t{rel}\t{name}#{ordinal}\t{}",
                        matched_pairs.join(",")
                    );
                }
                let matched_stems: Vec<_> = ROWLESS_LATIN_STEMS
                    .iter()
                    .zip(&rowless_words)
                    .filter(|(_, stem)| contains_sequence(&identifier, stem))
                    .map(|(stem, _)| *stem)
                    .collect();
                if !matched_stems.is_empty() {
                    println!(
                        "SEAM2\tidentifier-rowless\t{rel}\t{name}#{ordinal}\t{}",
                        matched_stems.join(",")
                    );
                }
            }
        }
    }
    assert_ratchet("mixed_pair_identifiers", mixed_pairs, &root);
    assert_ratchet("rowless_latin_identifiers", rowless, &root);
}

// Short spellings are ambiguous in English; only explicitly reviewed ones are scanned.
fn message_spelling_is_scanned(spelling: &str) -> bool {
    spelling.chars().count() >= 5 || spelling == "ad"
}

#[test]
fn seam2_short_latin_message_spelling_is_matched_outside_placeholders() {
    let matches = |text: &str, spelling: &str| {
        message_spelling_is_scanned(spelling)
            && contains_words(&without_placeholders(text), spelling)
    };
    assert!(matches("ad is only valid in expression position", "ad"));
    assert!(!matches("{ad} is valid", "ad"));
    assert!(!matches("per step", "per"));
    assert!(!matches("non-negative", "non"));
    assert!(!matches("adding a value", "ad"));
}

#[test]
fn seam2_fragment_detector_matches_latin_words_inside_literals() {
    let root = workspace_root();
    let (la_only, _) = seam2_vocab(&root);
    let stems = seam2_literal_fragment_stems(&la_only);
    assert!(literal_contains_latin_word("ranged lista", &stems));
    assert!(!literal_contains_latin_word("ranged listing", &stems));
    assert!(!literal_contains_latin_word("per step", &stems));
    assert!(!literal_contains_latin_word("non-negative", &stems));
    assert!(!literal_contains_latin_word("signum", &stems));
    assert!(!literal_contains_latin_word("proba dispatch", &stems));
    // Ordinary English words that are also canonical Latin stems are counted,
    // not exempted: these are classified false positives in the budget.
    assert!(literal_contains_latin_word("genus layout", &stems));
    assert!(literal_contains_latin_word("valor payload", &stems));
}

#[test]
fn en_pack_messages_follow_latin_placeholder_ratchet() {
    let root = workspace_root();
    let pairs = construct_spelling_pairs(&root);
    let mut contaminated = Vec::new();
    let pack = root.join("locale/en/pack.toml");

    for (line_number, message) in pack_message_fields(&pack) {
        let outside_placeholders = without_placeholders(&message);
        let matched = pairs
            .iter()
            .map(|(la, _)| la)
            // Very short spellings (for example `non`, `per`, and `de`) are
            // ordinary English words too; matching them mechanically counts
            // unrelated English prose such as "non-negative". This conservative
            // inventory counts unambiguous Latin spellings of five or more
            // letters, plus reviewed short spellings, using whole-word boundaries.
            .filter(|spelling| message_spelling_is_scanned(spelling))
            .filter(|spelling| contains_words(&outside_placeholders, spelling))
            .cloned()
            .collect::<BTreeSet<_>>();
        if !matched.is_empty() {
            contaminated.push((line_number, matched));
        }
    }

    let observed = contaminated.len();
    println!("en_message_strings baseline: {observed}");
    let budget = budget("en_message_strings");
    assert!(
        observed <= budget,
        "en pack message/help ratchet exceeded: found {observed} strings, budget {budget}; replace hard-coded la spellings with placeholders. Lines and spellings: {contaminated:?}"
    );
    assert!(
        observed >= budget,
        "en pack message/help count fell to {observed} from budget {budget}; lower en_message_strings in crates/radix-hygiene/tests/naming_budgets.toml"
    );
}

#[test]
fn rust_built_catalog_syntax_strings_follow_latin_placeholder_ratchet() {
    let root = workspace_root();
    let pairs = construct_spelling_pairs(&root);
    let spellings: Vec<String> = pairs
        .iter()
        .map(|(la, _)| la.clone())
        // The same conservative inventory as the pack scan: unambiguous Latin
        // spellings of five or more letters and reviewed short spellings, whole-word boundaries.
        .filter(|spelling| message_spelling_is_scanned(spelling))
        .collect();
    let source =
        fs::read_to_string(root.join("crates/radix-semantic-catalog/src/catalog_syntax.rs"))
            .expect("catalog_syntax.rs is readable");

    let mut contaminated = Vec::new();
    for (line_number, literal) in rust_string_literals(&source) {
        // Issue ids and argument names are identifiers, not prose; every
        // user-visible message or help fragment contains a space.
        if !literal.contains(' ') {
            continue;
        }
        let outside_placeholders = without_placeholders(&literal);
        let matched = spellings
            .iter()
            .filter(|spelling| contains_words(&outside_placeholders, spelling))
            .cloned()
            .collect::<BTreeSet<_>>();
        if !matched.is_empty() {
            contaminated.push((line_number, matched));
        }
    }

    let observed = contaminated.len();
    println!("rust_catalog_syntax_strings baseline: {observed}");
    let budget = budget("rust_catalog_syntax_strings");
    assert!(
        observed <= budget,
        "Rust-built parser/lexer message text ratchet exceeded: found {observed} strings, budget {budget}; read the text as English and use plain words or pack placeholders. Lines and spellings: {contaminated:?}"
    );
    assert!(
        observed >= budget,
        "Rust-built parser/lexer message text count fell to {observed} from budget {budget}; lower rust_catalog_syntax_strings in crates/radix-hygiene/tests/naming_budgets.toml"
    );
}

#[test]
fn en_explain_text_follows_latin_placeholder_ratchet() {
    let root = workspace_root();
    let pairs = construct_spelling_pairs(&root);
    let spellings: Vec<String> = pairs
        .iter()
        .map(|(la, _)| la.clone())
        // The same conservative inventory as the pack scan: unambiguous Latin
        // spellings of five or more letters, whole-word boundaries.
        .filter(|spelling| spelling.chars().count() >= 5)
        .collect();
    let words = pack_words_map(&root);
    let reference = root.join("corpus/reference");

    let mut contaminated = Vec::new();
    for (path, fields, prose) in explaining_reference_entries(&reference) {
        // The explain projection rewrites every identifier word in syntax and
        // only backtick spans in summary/prose (`explain_locale`), so the en
        // surface is the projected text; bare Latin there is what renders.
        let mut scanned = Vec::new();
        if let Some(syntax) = fields.get("syntax") {
            scanned.push(("syntax".to_owned(), rewrite_words(syntax, &words)));
        }
        if let Some(summary) = fields.get("summary") {
            scanned.push(("summary".to_owned(), rewrite_prose(summary, &words)));
        }
        for line in &prose {
            scanned.push(("prose".to_owned(), rewrite_prose(line, &words)));
        }
        for (label, projected) in scanned {
            let matched = spellings
                .iter()
                .filter(|spelling| contains_words(&projected, spelling))
                .cloned()
                .collect::<BTreeSet<_>>();
            if !matched.is_empty() {
                contaminated.push((format!("{} {label}", path.display()), matched));
            }
        }
    }
    for (term, message) in redirect_messages(&reference.join("legacy-redirects.toml")) {
        let projected = rewrite_prose(&message, &words);
        let matched = spellings
            .iter()
            .filter(|spelling| contains_words(&projected, spelling))
            .cloned()
            .collect::<BTreeSet<_>>();
        if !matched.is_empty() {
            contaminated.push((format!("legacy redirect {term}"), matched));
        }
    }

    let observed = contaminated.len();
    println!("en_explain_strings baseline: {observed}");
    let budget = budget("en_explain_strings");
    assert!(
        observed <= budget,
        "en explain text ratchet exceeded: found {observed} strings, budget {budget}; read the text as English and backtick identity words the reader projection spells. Entries and spellings: {contaminated:?}"
    );
    assert!(
        observed >= budget,
        "en explain text count fell to {observed} from budget {budget}; lower en_explain_strings in crates/radix-hygiene/tests/naming_budgets.toml"
    );
}

#[test]
fn seam2_raw_string_scanner_matches_exact_latin_literals_only() {
    let root = workspace_root();
    let (la_only, _) = seam2_vocab(&root);
    let source = r##"
        fn probe(ch: char) -> bool {
            let quote = '"';
            let raw = r#"reducta"#;
            let raw_plain = r"lista";
            let bytes = b"reducta";
            let raw_bytes = br#"numerus"#;
            // "reducta" in line comment
            /* nested /* "numerus" */ "lista" */
            let prose = "use reducta here";
            let trig = "sin";
            let shared = "per";
            let hit1 = "reducta";
            let hit2 = "filtrata";
            ch == quote && !raw.is_empty() && !raw_plain.is_empty()
                && !bytes.is_empty() && !raw_bytes.is_empty()
                && !prose.is_empty() && trig != shared && hit1 != hit2
        }
    "##;
    let hits: Vec<String> = rust_string_literals(source)
        .into_iter()
        .map(|(_, literal)| literal)
        .filter(|literal| la_only.contains(literal))
        .collect();
    assert_eq!(
        hits,
        vec![
            "reducta".to_owned(),
            "lista".to_owned(),
            "reducta".to_owned(),
            "filtrata".to_owned(),
        ]
    );
}

#[test]
fn seam2_composite_literal_rule_flags_label_shapes() {
    let root = workspace_root();
    let (la_only, _) = seam2_vocab(&root);
    let types = seam2_latin_types(&root, &la_only);
    let stems = seam2_literal_fragment_stems(&la_only);
    assert!(literal_contains_latin_word("ranged lista", &stems));
    assert!(literal_contains_latin_word(
        "sermo host call after the banner",
        &stems
    ));
    assert!(literal_contains_latin_word("…a genus variable", &stems));
    assert!(literal_contains_latin_word(
        "args must be lista<textus>",
        &stems
    ));
    assert!(!literal_contains_latin_word("list", &stems));
    let source = r#"let a = "ranged lista"; let b = "geomean ratio";
        let c = "genus parameter binding"; let d = "args must be lista<textus>";
        let e = "sermo host call"; let f = "opaque genus"; let g = "lista";"#;
    let hits: Vec<_> = rust_string_literals(source)
        .into_iter()
        .map(|(_, literal)| literal)
        .filter(|literal| seam2_inventory_literal(literal, &la_only, &types))
        .collect();
    assert_eq!(hits, ["ranged lista", "geomean ratio", "lista"]);
    assert_eq!(
        count_zone_latin_inventory_matches(source, "crates/example/src/lib.rs", &la_only, &types),
        (3, 0)
    );
    assert_eq!(
        count_zone_latin_inventory_matches(
            source,
            "crates/radix-semantic/src/locale.rs",
            &la_only,
            &types
        ),
        (0, 3)
    );
}

#[test]
fn seam2_mixed_enum_detector_flags_mixed_and_ignores_uniform_enums() {
    let root = workspace_root();
    let (la_only, en_only) = seam2_vocab(&root);
    let la_stems = seam2_enum_latin_stems(&la_only);
    let source = r"
        pub enum FacModifier {
            None,
            Omnia,
            Batch,
            Machina,
            Idonea,
        }
        pub enum HirBreakableKind {
            Fac,
            FacOmnia,
            FacBatch,
        }
        pub(crate) enum FieldModifier {
            Fixum,
            Varia,
            Const,
        }
        pub enum PureEnglish {
            None,
            All,
            Batch,
            Device,
            Eligible,
        }
        enum PrivateOnly {
            Fixum,
            Const,
        }
    ";
    let scrubbed = radix_hygiene::scrub_rust_source(source);
    let flagged: Vec<String> = enum_declarations(&scrubbed)
        .into_iter()
        .filter(|(_, is_pub, _)| *is_pub)
        .filter(|(_, _, variants)| enum_mixes_latin_and_english(variants, &la_stems, &en_only))
        .map(|(name, _, _)| name)
        .collect();
    assert_eq!(
        flagged,
        vec![
            "FacModifier".to_owned(),
            "HirBreakableKind".to_owned(),
            "FieldModifier".to_owned(),
        ]
    );
}

#[test]
fn seam2_enum_declarations_expose_visibility_for_the_private_gate() {
    let source = r"
        pub enum PublicMixed {
            Fixum,
            Plain,
        }
        pub(crate) enum CrateMixed {
            Fixum,
            Plain,
        }
        enum PrivateMixed {
            Fixum,
            Plain,
        }
    ";
    let declarations: Vec<(String, bool)> = enum_declarations(source)
        .into_iter()
        .map(|(name, is_pub, _)| (name, is_pub))
        .collect();
    assert_eq!(
        declarations,
        vec![
            ("PublicMixed".to_owned(), true),
            ("CrateMixed".to_owned(), true),
            ("PrivateMixed".to_owned(), false),
        ]
    );
    let root = workspace_root();
    let (la_only, en_only) = seam2_vocab(&root);
    let la_stems = seam2_enum_latin_stems(&la_only);
    let private_mixed: Vec<String> = enum_declarations(source)
        .into_iter()
        .filter(|(_, is_pub, _)| !is_pub)
        .filter(|(_, _, variants)| enum_mixes_latin_and_english(variants, &la_stems, &en_only))
        .map(|(name, _, _)| name)
        .collect();
    assert_eq!(private_mixed, vec!["PrivateMixed".to_owned()]);
}

#[test]
fn seam2_inventory_identifies_uniform_latin_enums_without_flagging_english() {
    let latin = BTreeSet::from(["numerus".to_owned(), "fractus".to_owned()]);
    assert!(enum_is_latin_only_candidate(
        &["Numerus".into(), "Fractus".into()],
        &latin
    ));
    assert!(!enum_is_latin_only_candidate(
        &["Numerus".into(), "Float".into()],
        &latin
    ));
    assert!(!enum_is_latin_only_candidate(
        &["Int".into(), "Float".into()],
        &latin
    ));
    assert!(!enum_is_latin_only_candidate(&[], &latin));
}

#[test]
fn seam2_inventory_distinguishes_wire_tags_from_unclassified_literals() {
    assert_eq!(
        literal_inventory_category(None, "    #[serde(rename = \"octeti\")]"),
        "literal-wire-tag"
    );
    assert_eq!(
        literal_inventory_category(None, "    match key { \"octeti\" => {} }"),
        "literal-candidate"
    );
    assert_eq!(
        literal_inventory_category(Some("spec"), "    #[serde(rename = \"octeti\")]"),
        "literal-boundary-spec"
    );
}

#[test]
fn seam2_inventory_classifies_each_literal_occurrence() {
    let source = r#"#[serde(rename = "octeti")] match key { "octeti" => "runtime" }"#;
    let spans = rust_string_literals_with_spans(source);
    assert_eq!(
        literal_occurrence_categories(source, &spans, None),
        ["literal-wire-tag", "literal-candidate", "literal-candidate"]
    );
    assert_eq!(
        literal_occurrence_categories(source, &spans, Some("spec")),
        ["literal-boundary-spec"; 3]
    );
    let source = "é #[serde(rename = r#\"octeti\"#)] match key { \"octeti\" => {} }";
    let spans = rust_string_literals_with_spans(source);
    assert_eq!(
        literal_occurrence_categories(source, &spans, None),
        ["literal-wire-tag", "literal-candidate"]
    );
}

#[test]
fn seam2_boundary_counts_and_export_ratchet() {
    let vocab = BTreeSet::from(["lista".to_owned()]);
    let source = r#"let x = "lista"; let y = "other";"#;
    let path = "crates/radix-semantic-catalog/src/catalog_syntax.rs";
    assert_eq!(
        count_zone_latin_inventory_matches(source, path, &vocab, &vocab),
        (0, 1)
    );
    assert_eq!(
        literal_inventory_category(boundary_role(path), ""),
        "literal-boundary-catalog"
    );
    assert_eq!(
        count_zone_latin_inventory_matches(source, "crates/example/src/lib.rs", &vocab, &vocab),
        (1, 0)
    );
    assert_eq!(
        literal_inventory_category(boundary_role("crates/radix-semantic/src/locale.rs"), ""),
        "literal-boundary-projection"
    );
    let root = Path::new("nonexistent-public-export-root");
    let floor = budget("mixed_pair_identifiers_public_floor");
    let ceiling = budget("mixed_pair_identifiers");
    assert_ratchet("mixed_pair_identifiers", floor, root);
    assert!(
        std::panic::catch_unwind(|| assert_ratchet("mixed_pair_identifiers", floor - 1, root))
            .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| assert_ratchet("mixed_pair_identifiers", ceiling + 1, root))
            .is_err()
    );
}

#[test]
fn seam2_inventory_numbers_repeated_literals_on_the_same_line() {
    let literals = rust_string_literals("let x = (\"same\", \"same\", \"other\");");
    assert_eq!(
        numbered_literals(&literals),
        vec![(1, 1, "same"), (1, 2, "same"), (1, 1, "other")]
    );
}

#[test]
fn seam2_inventory_numbers_repeated_declarations_within_a_file() {
    let names = vec![
        "PerStep".to_owned(),
        "Other".to_owned(),
        "PerStep".to_owned(),
    ];
    assert_eq!(
        numbered_identifiers(&names),
        vec![(1, "PerStep"), (1, "Other"), (2, "PerStep")]
    );
}

#[test]
fn seam2_ratchet_enforces_public_budget_as_ceiling_and_floor() {
    let public_root = Path::new("nonexistent-public-export-root");
    let public_budget = budget("mixed_language_enums_public");
    assert_seam2_ratchet("mixed_language_enums", public_budget, public_root, "test");
    let over = std::panic::catch_unwind(|| {
        assert_seam2_ratchet(
            "mixed_language_enums",
            public_budget + 1,
            public_root,
            "test",
        );
    });
    assert!(
        over.is_err(),
        "public export Seam 2 ratchet must reject counts above *_public"
    );
    let under = std::panic::catch_unwind(|| {
        assert_seam2_ratchet(
            "mixed_language_enums",
            public_budget.saturating_sub(1),
            public_root,
            "test",
        );
    });
    assert!(
        under.is_err(),
        "public export Seam 2 ratchet must require lowering *_public when count falls"
    );
}

#[test]
fn seam2_gates_publish_exact_private_and_public_budgets() {
    for name in [
        "zone_latin_string_literals",
        "zone_latin_boundary_literals",
        "zone_latin_literal_fragments",
        "mixed_language_enums",
        "mixed_language_enums_private",
        "latin_only_enums",
    ] {
        let private = budget(name);
        let public = budget(&format!("{name}_public"));
        assert!(
            private > 0 && public > 0,
            "{name} must ratchet measured private and public counts, not seed zero"
        );
        assert!(
            !BUDGETS.contains(&format!("{name}_public_floor")),
            "{name} uses an exact *_public budget; a seeded *_public_floor would be unbounded above"
        );
    }
}

#[test]
fn english_zone_latin_string_literals_follow_seam2_ratchet() {
    let root = workspace_root();
    let (la_only, _) = seam2_vocab(&root);
    let types = seam2_latin_types(&root, &la_only);
    let files = collect_english_zone_production_rust_files(&root);
    assert!(
        !files.is_empty(),
        "Seam 2 English Zone scan found no production Rust files"
    );

    let mut per_file: BTreeMap<String, usize> = BTreeMap::new();
    let mut observed = 0_usize;
    let mut boundary_observed = 0_usize;
    for path in files {
        let rel = relative_unix_path(&root, &path);
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let spans = rust_string_literals_with_spans(&source);
        if std::env::var_os("SEAM2_INVENTORY").is_some() {
            let mut occurrences = BTreeMap::new();
            let categories = literal_occurrence_categories(&source, &spans, boundary_role(&rel));
            for ((line, literal, _, _), category) in spans.iter().zip(categories) {
                if seam2_inventory_literal(literal, &la_only, &types) {
                    let ordinal = occurrences
                        .entry((*line, literal.as_str()))
                        .or_insert(0_usize);
                    *ordinal += 1;
                    println!("SEAM2\t{category}\t{rel}:{line}#{ordinal}\t{literal}");
                }
            }
        }
        let (count, boundary_count) =
            count_zone_latin_inventory_matches(&source, &rel, &la_only, &types);
        boundary_observed += boundary_count;
        if count > 0 {
            observed += count;
            per_file.insert(rel, count);
        }
    }

    println!("zone_latin_boundary_literals baseline: {boundary_observed}");
    assert_seam2_ratchet(
        "zone_latin_boundary_literals",
        boundary_observed,
        &root,
        "keep projection, spec and catalog boundary literals at their measured private and public counts",
    );
    println!("zone_latin_string_literals baseline: {observed}");
    let mut ranked: Vec<(String, usize)> = per_file.into_iter().collect();
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let preview: Vec<_> = ranked.into_iter().take(15).collect();
    assert_seam2_ratchet(
        "zone_latin_string_literals",
        observed,
        &root,
        &format!(
            "replace raw Latin string literals with typed identities (KeywordId / BuiltinType / AnnotationKey / IntrinsicId) per skills/faberlang/references/naming.md. Top files: {preview:?}"
        ),
    );
}

#[test]
fn english_zone_latin_literal_fragments_follow_seam2_ratchet() {
    let root = workspace_root();
    let (la_only, _) = seam2_vocab(&root);
    let stems = seam2_literal_fragment_stems(&la_only);
    let files = collect_english_zone_production_rust_files(&root);
    assert!(
        !files.is_empty(),
        "Seam 2 English Zone fragment scan found no production Rust files"
    );

    let mut observed = 0_usize;
    for path in files {
        let rel = relative_unix_path(&root, &path);
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let spans = rust_string_literals_with_spans(&source);
        let categories = literal_occurrence_categories(&source, &spans, boundary_role(&rel));
        let mut occurrences: BTreeMap<(usize, &str), usize> = BTreeMap::new();
        for ((line, literal, _, _), category) in spans.iter().zip(categories) {
            let ordinal = occurrences
                .entry((*line, literal.as_str()))
                .or_insert(0_usize);
            *ordinal += 1;
            if la_only.contains(literal) {
                continue;
            }
            let matched = literal_latin_words(literal, &stems);
            if matched.is_empty() {
                continue;
            }
            if std::env::var_os("SEAM2_INVENTORY").is_some() {
                println!(
                    "SEAM2\tliteral-fragment\t{rel}:{line}#{ordinal}\t{category}\t{literal}\t{}",
                    matched.join(",")
                );
            }
            observed += 1;
        }
    }

    println!("zone_latin_literal_fragments baseline: {observed}");
    assert_seam2_ratchet(
        "zone_latin_literal_fragments",
        observed,
        &root,
        "remove Latin words embedded in English literals; keep the private and public counts exact",
    );
}

fn numbered_literals(literals: &[(usize, String)]) -> Vec<(usize, usize, &str)> {
    let mut occurrences: BTreeMap<(usize, &str), usize> = BTreeMap::new();
    literals
        .iter()
        .map(|(line, literal)| {
            let ordinal = occurrences.entry((*line, literal.as_str())).or_default();
            *ordinal += 1;
            (*line, *ordinal, literal.as_str())
        })
        .collect()
}

fn numbered_identifiers(names: &[String]) -> Vec<(usize, &str)> {
    let mut occurrences: BTreeMap<&str, usize> = BTreeMap::new();
    names
        .iter()
        .map(|name| {
            let ordinal = occurrences.entry(name.as_str()).or_default();
            *ordinal += 1;
            (*ordinal, name.as_str())
        })
        .collect()
}

fn literal_occurrence_categories(
    source: &str,
    spans: &[(usize, String, usize, usize)],
    role: Option<&'static str>,
) -> Vec<&'static str> {
    let mut previous_end = 0;
    spans
        .iter()
        .map(|(_, _, start, end)| {
            let line_start = source[..*start].rfind('\n').map_or(0, |pos| pos + 1);
            let category =
                literal_inventory_category(role, &source[previous_end.max(line_start)..*start]);
            previous_end = *end;
            category
        })
        .collect()
}

/// Reporting classification only: wire tags are still included in the ratchet.
fn literal_inventory_category(role: Option<&'static str>, source_line: &str) -> &'static str {
    if let Some(role) = role {
        match role {
            "projection" => "literal-boundary-projection",
            "spec" => "literal-boundary-spec",
            "catalog" => "literal-boundary-catalog",
            _ => panic!("unknown boundary role: {role}"),
        }
    } else if source_line.contains("#[serde(") && source_line.contains("rename") {
        "literal-wire-tag"
    } else {
        "literal-candidate"
    }
}

#[test]
fn english_zone_pub_enums_follow_mixed_language_ratchet() {
    let root = workspace_root();
    let (la_only, en_only) = seam2_vocab(&root);
    let la_stems = seam2_enum_latin_stems(&la_only);
    let files = collect_english_zone_production_rust_files(&root);
    assert!(
        !files.is_empty(),
        "Seam 2 enum scan found no production Rust files"
    );

    let mut mixed = Vec::new();
    for path in files {
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let scrubbed = radix_hygiene::scrub_rust_source(&source);
        let rel = relative_unix_path(&root, &path);
        for (name, is_pub, variants) in enum_declarations(&scrubbed) {
            if !is_pub {
                continue;
            }
            if enum_mixes_latin_and_english(&variants, &la_stems, &en_only) {
                mixed.push(format!("{rel}:{name}"));
                if std::env::var_os("SEAM2_INVENTORY").is_some() {
                    println!("SEAM2\tenum-mixed\t{rel}\t{name}::{}", variants.join(","));
                }
            }
        }
    }

    let observed = mixed.len();
    println!("mixed_language_enums baseline: {observed}");
    assert_seam2_ratchet(
        "mixed_language_enums",
        observed,
        &root,
        &format!(
            "keep every English Zone pub enum uniformly English per skills/faberlang/references/naming.md. Offending enums: {mixed:?}"
        ),
    );
}

#[test]
fn english_zone_private_enums_follow_mixed_language_ratchet() {
    let root = workspace_root();
    let (la_only, en_only) = seam2_vocab(&root);
    let la_stems = seam2_enum_latin_stems(&la_only);
    let files = collect_english_zone_production_rust_files(&root);
    assert!(
        !files.is_empty(),
        "Seam 2 private enum scan found no production Rust files"
    );

    let mut mixed = Vec::new();
    for path in files {
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let scrubbed = radix_hygiene::scrub_rust_source(&source);
        let rel = relative_unix_path(&root, &path);
        for (name, is_pub, variants) in enum_declarations(&scrubbed) {
            if is_pub || !enum_mixes_latin_and_english(&variants, &la_stems, &en_only) {
                continue;
            }
            mixed.push(format!("{rel}:{name}"));
            if std::env::var_os("SEAM2_INVENTORY").is_some() {
                println!(
                    "SEAM2\tenum-mixed-private\t{rel}\t{name}::{}",
                    variants.join(",")
                );
            }
        }
    }

    let observed = mixed.len();
    println!("mixed_language_enums_private baseline: {observed}");
    assert_seam2_ratchet(
        "mixed_language_enums_private",
        observed,
        &root,
        "keep every English Zone private enum uniformly English per skills/faberlang/references/naming.md",
    );
}

#[test]
fn english_zone_latin_only_enums_follow_seam2_ratchet() {
    let root = workspace_root();
    let (la_only, _) = seam2_vocab(&root);
    let la_stems = seam2_enum_latin_stems(&la_only);
    let files = collect_english_zone_production_rust_files(&root);
    assert!(
        !files.is_empty(),
        "Seam 2 latin-only enum scan found no production Rust files"
    );

    let mut candidates = Vec::new();
    for path in files {
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let scrubbed = radix_hygiene::scrub_rust_source(&source);
        let rel = relative_unix_path(&root, &path);
        for (name, _is_pub, variants) in enum_declarations(&scrubbed) {
            if !enum_is_latin_only_candidate(&variants, &la_stems) {
                continue;
            }
            if SEAM2_LATIN_ENUM_BOUNDARIES.contains(&(rel.as_str(), name.as_str())) {
                continue;
            }
            candidates.push(format!("{rel}:{name}"));
            if std::env::var_os("SEAM2_INVENTORY").is_some() {
                println!(
                    "SEAM2\tenum-latin-only\t{rel}\t{name}::{}",
                    variants.join(",")
                );
            }
        }
    }

    let observed = candidates.len();
    println!("latin_only_enums baseline: {observed}");
    assert_seam2_ratchet(
        "latin_only_enums",
        observed,
        &root,
        "give entirely Latin enums an English identity or a named boundary; keep both counts exact",
    );
}

/// The identity-word to reader-spelling map the explain projection builds from
/// the en pack: keyword then type rows whose spelling differs from the
/// identity, restricted to ASCII identifier-like keys (types last so they win;
/// intrinsic-only rows are deliberately excluded from running-text edits).
fn pack_words_map(root: &Path) -> BTreeMap<String, String> {
    let rows = pack_rows(&root.join("locale/en/pack.toml"));
    let mut words = BTreeMap::new();
    for section in ["keywords", "types"] {
        for (row_section, key, spelling) in &rows {
            if row_section != section || key == spelling {
                continue;
            }
            if key.is_empty()
                || !key
                    .chars()
                    .all(|ch| ch.is_ascii_alphanumeric() || ch == '_')
            {
                continue;
            }
            words.insert(key.clone(), spelling.clone());
        }
    }
    words
}

/// Port of `explain_locale::rewrite_words`: replace each maximal ASCII
/// alphanumeric/underscore word found in the map. Replacement text is appended
/// once, not rescanned.
fn rewrite_words(text: &str, words: &BTreeMap<String, String>) -> String {
    let mut out = String::with_capacity(text.len());
    let mut word = String::new();
    for ch in text.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            word.push(ch);
        } else {
            flush_word(&word, words, &mut out);
            word.clear();
            out.push(ch);
        }
    }
    flush_word(&word, words, &mut out);
    out
}

fn flush_word(word: &str, words: &BTreeMap<String, String>, out: &mut String) {
    if word.is_empty() {
        return;
    }
    match words.get(word) {
        Some(spelling) => out.push_str(spelling),
        None => out.push_str(word),
    }
}

/// Port of `explain_locale::rewrite_prose`: rewrite only the words inside
/// paired backtick spans; bare prose words render exactly as written. Article
/// agreement is presentation-only and does not affect word identity.
fn rewrite_prose(text: &str, words: &BTreeMap<String, String>) -> String {
    let mut segments = text.split('`');
    let mut out = String::with_capacity(text.len());
    if let Some(first) = segments.next() {
        out.push_str(first);
    }
    let rest: Vec<&str> = segments.collect();
    for (index, segment) in rest.iter().enumerate() {
        let is_span = index % 2 == 0 && index + 1 < rest.len();
        if is_span {
            out.push('`');
            out.push_str(&rewrite_words(segment, words));
            out.push('`');
        } else if index % 2 == 0 {
            out.push('`');
            out.push_str(segment);
        } else {
            out.push_str(segment);
        }
    }
    out
}

/// Every embedded reference exemplum, in directory order: `.fab` files under
/// `corpus/reference` whose frontmatter declares `explains = [...]` (the build
/// script's embedding rule), with their frontmatter string fields and the
/// leading blank/`#` prose lines of the `fab` fence.
fn explaining_reference_entries(
    dir: &Path,
) -> Vec<(PathBuf, BTreeMap<String, String>, Vec<String>)> {
    let mut list: Vec<_> = fs::read_dir(dir)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", dir.display()))
        .map(|entry| entry.expect("readable directory entry").path())
        .collect();
    list.sort();
    let mut entries = Vec::new();
    for path in list {
        if path.is_dir() {
            entries.extend(explaining_reference_entries(&path));
            continue;
        }
        if path.extension().is_none_or(|ext| ext != "fab") {
            continue;
        }
        let content = fs::read_to_string(&path)
            .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
        let mut lines = content.lines();
        if !matches!(lines.next(), Some("+++" | "+++ toml")) {
            continue;
        }
        let mut fields = BTreeMap::new();
        let mut explains = false;
        let mut frontmatter_end = None;
        for (offset, line) in lines.by_ref().enumerate() {
            if line.starts_with("+++") {
                frontmatter_end = Some(offset);
                break;
            }
            if line.starts_with("explains =") {
                explains = true;
            }
            if let Some((key, value)) = line.split_once('=')
                && let Some(value) = parse_toml_string(value.trim())
            {
                fields.insert(key.trim().to_owned(), value);
            }
        }
        if !explains {
            continue;
        }
        // Leading blank/`#` lines after the fab fence are the prose the
        // renderer shows as DESCRIPTION; everything after them is source.
        let mut prose = Vec::new();
        if let Some(start) = frontmatter_end {
            for line in content.lines().skip(start + 1) {
                let trimmed = line.trim();
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    prose.push(line.to_owned());
                } else {
                    break;
                }
            }
        }
        entries.push((path, fields, prose));
    }
    entries
}

/// The `(term, message)` rows of `legacy-redirects.toml`. A message becomes the
/// legacy entry's summary prose, so the projection and this scan treat it like
/// a summary.
fn redirect_messages(path: &Path) -> Vec<(String, String)> {
    let content = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let mut term = String::new();
    let mut messages = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("term = ") {
            if let Some(value) = parse_toml_string(rest.trim()) {
                term = value;
            }
        } else if let Some(rest) = trimmed.strip_prefix("message = ")
            && let Some(value) = parse_toml_string(rest.trim())
        {
            messages.push((term.clone(), value));
        }
    }
    messages
}

/// Extract the contents of ordinary `"…"` and raw `r"…"` / `r#"…"#` string literals
/// with their starting line numbers.
///
/// Byte strings (`b"…"`, `br#"…"#`) and `char` literals (`'"'`) are skipped cleanly
/// so their quotes never desynchronize the scan.
fn rust_string_literals(source: &str) -> Vec<(usize, String)> {
    rust_string_literals_with_spans(source)
        .into_iter()
        .map(|(line, literal, _, _)| (line, literal))
        .collect()
}

#[derive(Clone)]
struct PositionedChars<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
    offset: usize,
}

impl Iterator for PositionedChars<'_> {
    type Item = char;
    fn next(&mut self) -> Option<char> {
        let ch = self.chars.next()?;
        self.offset += ch.len_utf8();
        Some(ch)
    }
}

impl PositionedChars<'_> {
    fn peek(&mut self) -> Option<&char> {
        self.chars.peek()
    }
}

fn rust_string_literals_with_spans(source: &str) -> Vec<(usize, String, usize, usize)> {
    let mut literals = Vec::new();
    let mut line = 1;
    let mut chars = PositionedChars {
        chars: source.chars().peekable(),
        offset: 0,
    };
    let mut in_string = false;
    let mut in_line_comment = false;
    let mut block_comment_depth = 0_usize;
    let mut prev_ident = false;
    let mut current = String::new();
    let mut start_line = 1;
    let mut start_offset = 0;
    while let Some(ch) = chars.next() {
        let offset = chars.offset - ch.len_utf8();
        if ch == '\n' {
            line += 1;
            in_line_comment = false;
        }
        if in_line_comment {
            continue;
        }
        if block_comment_depth > 0 {
            if ch == '/' && chars.peek() == Some(&'*') {
                chars.next();
                block_comment_depth += 1;
            } else if ch == '*' && chars.peek() == Some(&'/') {
                chars.next();
                block_comment_depth -= 1;
            }
            continue;
        }
        if in_string {
            match ch {
                '"' => {
                    literals.push((
                        start_line,
                        std::mem::take(&mut current),
                        start_offset,
                        chars.offset,
                    ));
                    in_string = false;
                    prev_ident = false;
                }
                '\\' => {
                    if let Some(escaped) = chars.next() {
                        if escaped == '\n' {
                            line += 1;
                        }
                        current.push('\\');
                        current.push(escaped);
                    }
                }
                _ => current.push(ch),
            }
            continue;
        }
        let was_ident = prev_ident;
        prev_ident = ch.is_ascii_alphanumeric() || ch == '_';
        match ch {
            '/' if chars.peek() == Some(&'/') => {
                chars.next();
                in_line_comment = true;
                prev_ident = false;
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                block_comment_depth = 1;
                prev_ident = false;
            }
            '"' => {
                in_string = true;
                start_line = line;
                start_offset = offset;
                prev_ident = false;
            }
            '\'' => {
                skip_char_literal(&mut chars, &mut line);
                prev_ident = false;
            }
            'b' if !was_ident && chars.peek() == Some(&'"') => {
                chars.next();
                skip_quoted_literal(&mut chars, &mut line);
                prev_ident = false;
            }
            'b' if !was_ident && chars.peek() == Some(&'r') => {
                let mut lookahead = chars.clone();
                lookahead.next();
                if matches!(lookahead.peek(), Some(&'"' | &'#')) {
                    chars.next();
                    let _ = read_raw_string(&mut chars, &mut line);
                    prev_ident = false;
                }
            }
            'r' if !was_ident && matches!(chars.peek(), Some(&'"' | &'#')) => {
                let raw_start = line;
                if let Some(content) = read_raw_string(&mut chars, &mut line) {
                    literals.push((raw_start, content, offset, chars.offset));
                    prev_ident = false;
                }
            }
            _ => {}
        }
    }
    literals
}

fn skip_quoted_literal(chars: &mut PositionedChars<'_>, line: &mut usize) {
    while let Some(c) = chars.next() {
        if c == '\n' {
            *line += 1;
        } else if c == '\\' {
            if let Some(escaped) = chars.next()
                && escaped == '\n'
            {
                *line += 1;
            }
        } else if c == '"' {
            return;
        }
    }
}

fn skip_char_literal(chars: &mut PositionedChars<'_>, line: &mut usize) {
    let mut lookahead = chars.clone();
    let Some(first) = lookahead.next() else {
        return;
    };
    let is_char_literal = match first {
        '\\' => true,
        c if c != '\'' && c != '\n' => lookahead.next() == Some('\''),
        _ => false,
    };
    if !is_char_literal {
        return;
    }
    while let Some(c) = chars.next() {
        if c == '\n' {
            *line += 1;
            return;
        }
        if c == '\\' {
            if let Some(escaped) = chars.next()
                && escaped == '\n'
            {
                *line += 1;
            }
        } else if c == '\'' {
            return;
        }
    }
}

fn read_raw_string(chars: &mut PositionedChars<'_>, line: &mut usize) -> Option<String> {
    let mut lookahead = chars.clone();
    let mut hashes = 0_usize;
    while lookahead.peek() == Some(&'#') {
        lookahead.next();
        hashes += 1;
    }
    if lookahead.peek() != Some(&'"') {
        return None;
    }
    for _ in 0..=hashes {
        chars.next();
    }
    let mut closing = String::from("\"");
    for _ in 0..hashes {
        closing.push('#');
    }
    let mut content = String::new();
    for c in chars.by_ref() {
        if c == '\n' {
            *line += 1;
        }
        content.push(c);
        if content.ends_with(&closing) {
            let trimmed_len = content.len() - closing.len();
            content.truncate(trimmed_len);
            return Some(content);
        }
    }
    Some(content)
}

fn workspace_root() -> PathBuf {
    radix_hygiene::workspace_root().expect("locate the workspace for the ratchet")
}

fn budget(name: &str) -> usize {
    BUDGETS
        .lines()
        .filter_map(|line| line.split_once('='))
        .find_map(|(key, value)| {
            (key.trim() == name).then(|| {
                value
                    .trim()
                    .parse()
                    .unwrap_or_else(|_| panic!("invalid {name} value in naming_budgets.toml"))
            })
        })
        .unwrap_or_else(|| panic!("missing {name} in naming_budgets.toml"))
}

fn assert_ratchet(name: &str, observed: usize, root: &Path) {
    let ceiling = budget(name);
    assert!(
        observed <= ceiling,
        "{name} ratchet exceeded: found {observed}, budget {ceiling}; use the internal English spelling and remove rowless Latin words"
    );

    // radix-device-metal is private-only and omitted by the public export, so its
    // presence distinguishes the private workspace from the exported tree.
    if root.join("device/radix-device-metal").is_dir() {
        assert!(
            observed >= ceiling,
            "{name} count fell to {observed} from budget {ceiling}; lower {name} in crates/radix-hygiene/tests/naming_budgets.toml"
        );
    } else {
        let public_floor = budget(&format!("{name}_public_floor"));
        assert!(
            observed >= public_floor,
            "{name} count fell to {observed} from public-export floor {public_floor}; update {name}_public_floor in crates/radix-hygiene/tests/naming_budgets.toml"
        );
    }
}

fn construct_spelling_pairs(root: &Path) -> Vec<(String, String)> {
    let la = pack_rows(&root.join("locale/la/pack.toml"));
    let en = pack_rows(&root.join("locale/en/pack.toml"));
    let mut pairs = BTreeSet::new();
    for (section, key, la_spelling) in la {
        if !matches!(section.as_str(), "keywords" | "types" | "intrinsics") {
            continue;
        }
        if let Some((_, _, en_spelling)) = en
            .iter()
            .find(|(en_section, en_key, _)| en_section == &section && en_key == &key)
            && la_spelling != *en_spelling
        {
            pairs.insert((la_spelling, en_spelling.clone()));
        }
    }
    pairs.into_iter().collect()
}

fn pack_rows(path: &Path) -> Vec<(String, String, String)> {
    let content = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let mut section = String::new();
    let mut rows = Vec::new();
    for line in content.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            trimmed[1..trimmed.len() - 1].clone_into(&mut section);
        } else if let Some((key, value)) = trimmed.split_once('=')
            && let Some(value) = parse_toml_string(value.trim())
        {
            rows.push((section.clone(), key.trim().to_owned(), value));
        }
    }
    rows
}

fn pack_message_fields(path: &Path) -> Vec<(usize, String)> {
    let content = fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("cannot read {}: {error}", path.display()));
    let mut section = String::new();
    let mut messages = Vec::new();
    for (index, line) in content.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            trimmed[1..trimmed.len() - 1].clone_into(&mut section);
        } else if section.starts_with("diagnostics.")
            && let Some((key, value)) = trimmed.split_once('=')
            && matches!(key.trim(), "message" | "help")
            && let Some(value) = parse_toml_string(value.trim())
        {
            messages.push((index + 1, value));
        }
    }
    messages
}

/// Parse the single-line TOML basic/literal strings used for pack rows and templates.
fn parse_toml_string(value: &str) -> Option<String> {
    let quote = value.chars().next()?;
    if quote != '"' && quote != '\'' {
        return None;
    }
    let mut chars = value[quote.len_utf8()..].chars();
    let mut result = String::new();
    while let Some(ch) = chars.next() {
        if ch == quote {
            return Some(result);
        }
        if quote == '"' && ch == '\\' {
            let escaped = chars.next()?;
            result.push(match escaped {
                'n' => '\n',
                'r' => '\r',
                't' => '\t',
                'b' => '\u{0008}',
                'f' => '\u{000c}',
                other => other,
            });
        } else {
            result.push(ch);
        }
    }
    None
}

fn without_placeholders(text: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut in_placeholder = false;
    for ch in text.chars() {
        match ch {
            '{' if !in_placeholder => in_placeholder = true,
            '}' if in_placeholder => in_placeholder = false,
            _ if !in_placeholder => result.push(ch),
            _ => {}
        }
    }
    result
}

/// Match a spelling as underscore/camel-case-delimited identifier words or prose words.
fn contains_words(text: &str, spelling: &str) -> bool {
    contains_sequence(&words(text), &words(spelling))
}

fn contains_sequence(text: &[String], spelling: &[String]) -> bool {
    !spelling.is_empty()
        && text
            .windows(spelling.len())
            .any(|window| window == spelling)
}

fn words(text: &str) -> Vec<String> {
    let chars = text.chars().collect::<Vec<_>>();
    let mut result = Vec::new();
    let mut word = String::new();
    for (index, ch) in chars.iter().copied().enumerate() {
        if !ch.is_ascii_alphanumeric() {
            if !word.is_empty() {
                result.push(word.to_ascii_lowercase());
                word.clear();
            }
            continue;
        }
        if ch.is_ascii_uppercase() && !word.is_empty() {
            let previous = chars[index - 1];
            let next_is_lower = chars.get(index + 1).is_some_and(char::is_ascii_lowercase);
            if previous.is_ascii_lowercase()
                || previous.is_ascii_digit()
                || (previous.is_ascii_uppercase() && next_is_lower)
            {
                result.push(word.to_ascii_lowercase());
                word.clear();
            }
        }
        word.push(ch);
    }
    if !word.is_empty() {
        result.push(word.to_ascii_lowercase());
    }
    result
}

#[derive(Debug)]
struct Token {
    text: String,
    identifier: bool,
}

fn collect_workspace_identifiers(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    collect_rust_files(root, &mut files);
    files.sort();
    let mut identifiers = Vec::new();
    for path in files {
        let Ok(source) = fs::read_to_string(&path) else {
            continue;
        };
        let scrubbed = radix_hygiene::scrub_rust_source(&source);
        identifiers.extend(declaration_identifiers(&scrubbed));
    }
    identifiers
}

fn collect_rust_files(directory: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            if path.file_name().is_some_and(|name| {
                matches!(
                    name.to_str(),
                    Some(".git" | "target" | ".claude" | ".codex")
                )
            }) {
                continue;
            }
            collect_rust_files(&path, files);
        } else if path.extension().is_some_and(|extension| extension == "rs") {
            files.push(path);
        }
    }
}

fn declaration_identifiers(source: &str) -> Vec<String> {
    let tokens = rust_tokens(source);
    let mut result = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        let next = tokens.get(index + 1);
        if matches!(
            token.text.as_str(),
            "fn" | "mod" | "struct" | "enum" | "union" | "trait" | "type"
        ) && let Some(name) = next.filter(|token| token.identifier)
        {
            result.push(name.text.clone());
        }
        if token.text == "enum" {
            result.extend(enum_variants(&tokens, index));
        }
    }
    result
}

fn enum_variants(tokens: &[Token], enum_index: usize) -> Vec<String> {
    let Some(open) = tokens
        .iter()
        .enumerate()
        .skip(enum_index + 2)
        .find_map(|(index, token)| (token.text == "{").then_some(index))
    else {
        return Vec::new();
    };
    let mut depth = 1_usize;
    let mut segment_start = open + 1;
    let mut variants = Vec::new();
    for index in open + 1..tokens.len() {
        match tokens[index].text.as_str() {
            "{" | "(" | "[" => depth += 1,
            "}" => {
                depth -= 1;
                if depth == 0 {
                    if let Some(name) = first_variant_name(&tokens[segment_start..index]) {
                        variants.push(name);
                    }
                    return variants;
                }
            }
            ")" | "]" => depth = depth.saturating_sub(1),
            "," if depth == 1 => {
                if let Some(name) = first_variant_name(&tokens[segment_start..index]) {
                    variants.push(name);
                }
                segment_start = index + 1;
            }
            _ => {}
        }
    }
    variants
}

fn first_variant_name(segment: &[Token]) -> Option<String> {
    let mut index = 0;
    while index < segment.len() {
        if segment[index].text == "#"
            && segment
                .get(index + 1)
                .is_some_and(|token| token.text == "[")
        {
            index += 2;
            let mut depth = 1_usize;
            while index < segment.len() && depth > 0 {
                match segment[index].text.as_str() {
                    "[" => depth += 1,
                    "]" => depth -= 1,
                    _ => {}
                }
                index += 1;
            }
        } else if segment[index].identifier {
            return Some(segment[index].text.clone());
        } else {
            index += 1;
        }
    }
    None
}

fn rust_tokens(source: &str) -> Vec<Token> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index].is_ascii_whitespace() {
            index += 1;
        } else if bytes[index].is_ascii_alphabetic() || bytes[index] == b'_' {
            let start = index;
            index += 1;
            while index < bytes.len()
                && (bytes[index].is_ascii_alphanumeric() || bytes[index] == b'_')
            {
                index += 1;
            }
            tokens.push(Token {
                text: source[start..index].to_owned(),
                identifier: true,
            });
        } else if bytes[index].is_ascii() {
            tokens.push(Token {
                text: char::from(bytes[index]).to_string(),
                identifier: false,
            });
            index += 1;
        } else {
            // UTF-8 punctuation and glyphs are irrelevant to Rust declaration names or braces.
            index += 1;
        }
    }
    tokens
}

/// Build the Seam 2 `(la_only, en_only)` construct vocabularies from the `la` and `en` packs.
///
/// Combines `[keywords]` and `[types]` from both packs with `[intrinsics]` from `en/pack.toml`
/// (where each row's key is the canonical Latin spelling and its value is the English spelling).
/// Spellings shared across both locales and universal mathematical terms (`sin`) are excluded.
fn seam2_vocab(root: &Path) -> (BTreeSet<String>, BTreeSet<String>) {
    let la_rows = pack_rows(&root.join("locale/la/pack.toml"));
    let en_rows = pack_rows(&root.join("locale/en/pack.toml"));
    let mut all_la = BTreeSet::new();
    let mut all_en = BTreeSet::new();
    let mut distinct_la = BTreeSet::new();
    let mut distinct_en = BTreeSet::new();

    for (section, key, la_spelling) in &la_rows {
        if !matches!(section.as_str(), "keywords" | "types") {
            continue;
        }
        if let Some((_, _, en_spelling)) = en_rows
            .iter()
            .find(|(en_section, en_key, _)| en_section == section && en_key == key)
        {
            all_la.insert(la_spelling.clone());
            // The identity annotation key `ratio` must not erase the translated type
            // of the same name from the existing type-literal inventory.
            let translated_type = key == "ratio"
                && section == "keywords"
                && la_spelling == en_spelling
                && en_rows
                    .iter()
                    .any(|(s, k, value)| s == "types" && k == key && value != key);
            if !translated_type {
                all_en.insert(en_spelling.clone());
            }
            if la_spelling != en_spelling {
                distinct_la.insert(la_spelling.clone());
                distinct_en.insert(en_spelling.clone());
            }
        }
    }

    for (section, key, en_spelling) in &en_rows {
        if section != "intrinsics" {
            continue;
        }
        all_la.insert(key.clone());
        all_en.insert(en_spelling.clone());
        if key != en_spelling {
            distinct_la.insert(key.clone());
            distinct_en.insert(en_spelling.clone());
        }
    }

    let la_only = distinct_la
        .into_iter()
        .filter(|spelling| !all_en.contains(spelling) && spelling != "sin")
        .collect();
    let en_only = distinct_en
        .into_iter()
        .filter(|spelling| !all_la.contains(spelling))
        .collect();
    (la_only, en_only)
}

fn seam2_enum_latin_stems(la_only: &BTreeSet<String>) -> BTreeSet<String> {
    let mut stems = la_only.clone();
    for stem in SEAM2_ROWLESS_ENUM_STEMS {
        stems.insert((*stem).to_owned());
    }
    stems
}

/// Latin words that can be matched inside a larger string literal: a canonical
/// spelling that is a single delimited word of at least five characters.
/// Shorter spellings (`per`, `non`, `de`) collide with ordinary English, and
/// explicit product/compatibility names stay out of the fragment vocabulary.
fn seam2_literal_fragment_stems(la_only: &BTreeSet<String>) -> BTreeSet<String> {
    la_only
        .iter()
        .filter_map(|spelling| {
            let parts = words(spelling);
            (parts.len() == 1).then(|| parts[0].clone())
        })
        .filter(|word| word.chars().count() >= 5)
        .filter(|word| !SEAM2_LATIN_FRAGMENT_BOUNDARIES.contains(&word.as_str()))
        .collect()
}

fn literal_latin_words(text: &str, stems: &BTreeSet<String>) -> Vec<String> {
    let mut matched = BTreeSet::new();
    for word in words(text) {
        if stems.contains(&word) {
            matched.insert(word);
        }
    }
    matched.into_iter().collect()
}

fn literal_contains_latin_word(text: &str, stems: &BTreeSet<String>) -> bool {
    !literal_latin_words(text, stems).is_empty()
}

fn assert_seam2_ratchet(name: &str, observed: usize, root: &Path, guidance: &str) {
    // radix-device-metal is private-only and omitted by the public export, so its
    // presence distinguishes the private workspace from the exported tree.
    let (key, expected) = if root.join("device/radix-device-metal").is_dir() {
        (name.to_owned(), budget(name))
    } else {
        let public_key = format!("{name}_public");
        let public_budget = budget(&public_key);
        (public_key, public_budget)
    };
    assert!(
        observed <= expected,
        "{key} ratchet exceeded: found {observed}, budget {expected}; {guidance}"
    );
    assert!(
        observed >= expected,
        "{key} count fell to {observed} from budget {expected}; lower {key} in crates/radix-hygiene/tests/naming_budgets.toml"
    );
}

fn collect_english_zone_production_rust_files(root: &Path) -> Vec<PathBuf> {
    let mut crate_dirs = Vec::new();
    for top in ["crates", "device"] {
        let dir = root.join(top);
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        crate_dirs.extend(entries.flatten().map(|entry| entry.path()).filter(|path| {
            path.is_dir()
                && path
                    .file_name()
                    .and_then(|name| name.to_str())
                    .is_some_and(|name| name != SEAM2_LATIN_ZONE_CRATE)
        }));
    }
    crate_dirs.sort();
    let mut files = Vec::new();
    for crate_dir in crate_dirs {
        collect_production_rust_files_in(&crate_dir.join("src"), &mut files);
    }
    files.sort();
    files
}

fn collect_production_rust_files_in(directory: &Path, files: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(directory) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(file_type) = entry.file_type() else {
            continue;
        };
        if file_type.is_symlink() {
            continue;
        }
        if file_type.is_dir() {
            if path
                .file_name()
                .and_then(|name| name.to_str())
                .is_some_and(|name| matches!(name, "tests" | "benches" | "examples"))
            {
                continue;
            }
            collect_production_rust_files_in(&path, files);
        } else if path.extension().is_some_and(|ext| ext == "rs")
            && !is_non_production_rust_file(&path)
        {
            files.push(path);
        }
    }
}

fn is_non_production_rust_file(path: &Path) -> bool {
    path.file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| {
            name.ends_with("_test.rs")
                || name.ends_with("_tests.rs")
                || matches!(name, "tests.rs" | "test_support.rs")
        })
}

fn relative_unix_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|component| component.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

fn enum_declarations(source: &str) -> Vec<(String, bool, Vec<String>)> {
    let tokens = rust_tokens(source);
    let mut result = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.text != "enum" {
            continue;
        }
        let Some(name) = tokens.get(index + 1).filter(|token| token.identifier) else {
            continue;
        };
        result.push((
            name.text.clone(),
            enum_is_pub(&tokens, index),
            enum_variants(&tokens, index),
        ));
    }
    result
}

fn enum_is_pub(tokens: &[Token], enum_index: usize) -> bool {
    let Some(before) = enum_index.checked_sub(1) else {
        return false;
    };
    if tokens[before].text == ")" {
        let mut depth = 1_usize;
        let mut index = before;
        while index > 0 {
            index -= 1;
            match tokens[index].text.as_str() {
                ")" => depth += 1,
                "(" => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                _ => {}
            }
        }
        if index == 0 {
            return false;
        }
        return tokens[index - 1].text == "pub";
    }
    tokens[before].text == "pub"
}

fn enum_mixes_latin_and_english(
    variants: &[String],
    la_stems: &BTreeSet<String>,
    en_only: &BTreeSet<String>,
) -> bool {
    let mut has_latin_variant = false;
    let mut has_non_latin_variant = false;
    for variant in variants {
        let is_latin = variant_has_latin_stem(variant, la_stems);
        if is_latin {
            has_latin_variant = true;
            if variant_has_english_only_stem(variant, en_only) {
                return true;
            }
        } else {
            has_non_latin_variant = true;
        }
    }
    has_latin_variant && has_non_latin_variant
}

fn enum_is_latin_only_candidate(variants: &[String], la_stems: &BTreeSet<String>) -> bool {
    !variants.is_empty()
        && variants
            .iter()
            .all(|variant| variant_has_latin_stem(variant, la_stems))
}

fn variant_has_latin_stem(variant: &str, la_stems: &BTreeSet<String>) -> bool {
    let split = words(variant);
    if split.is_empty() {
        return false;
    }
    let joined = split.join("_");
    if la_stems.contains(&joined) {
        return true;
    }
    for (index, word) in split.iter().enumerate() {
        if word.len() >= 4 && la_stems.contains(word) {
            return true;
        }
        if index == 0 && SEAM2_SHORT_LATIN_VARIANTS.contains(&word.as_str()) {
            return true;
        }
    }
    false
}

fn variant_has_english_only_stem(variant: &str, en_only: &BTreeSet<String>) -> bool {
    words(variant)
        .iter()
        .any(|word| word.len() >= 3 && en_only.contains(word))
}
