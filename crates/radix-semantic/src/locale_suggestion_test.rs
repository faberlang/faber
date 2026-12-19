use super::*;

fn reader_pack(id: &str) -> LocalePack {
    LocalePack::from_toml_path(format!(
        "{}/../../locale/{id}/pack.toml",
        env!("CARGO_MANIFEST_DIR")
    ))
    .unwrap_or_else(|err| panic!("load reader pack `{id}`: {err:?}"))
}

#[test]
fn accent_and_width_variants_suggest_the_keyword() {
    let en = reader_pack("en");
    assert_eq!(
        en.keyword_suggestion("\u{ff57}\u{ff48}\u{ff49}\u{ff4c}\u{ff45}")
            .as_deref(),
        Some("while")
    );
    let la = reader_pack("la");
    assert_eq!(la.keyword_suggestion("d\u{fc}m").as_deref(), Some("dum"));
    let pt = reader_pack("pt-BR");
    assert_eq!(pt.keyword_suggestion("funcao").as_deref(), Some("função"));
}

#[test]
fn latin_registry_pack_suggests_only_fold_matches() {
    let la = latin_locale_pack();
    assert_eq!(la.keyword_suggestion("d\u{fc}m").as_deref(), Some("dum"));
    assert_eq!(la.keyword_suggestion("dun"), None);
}

#[test]
fn typos_are_not_guessed() {
    let en = reader_pack("en");
    for typo in ["whlie", "wihle", "retrun", "retorn", "clas", "w\u{e9}hile"] {
        assert_eq!(
            en.keyword_suggestion(typo),
            None,
            "`{typo}` is not an accent/width variant of any keyword"
        );
    }
    let la = reader_pack("la");
    assert_eq!(la.keyword_suggestion("dun"), None);
}

#[test]
fn short_backend_identifiers_draw_no_suggestion() {
    let en = reader_pack("en");
    for ident in [
        "id", "sub", "out", "req", "res", "get", "set", "len", "ok", "on", "os", "fs", "db", "io",
        "x", "inf", "sin", "exp", "status", "suite", "zzzzzzzz", "",
    ] {
        assert_eq!(
            en.keyword_suggestion(ident),
            None,
            "ordinary identifier `{ident}` must not draw a keyword suggestion"
        );
    }
}

#[test]
fn retired_declaration_keyword_is_never_suggested() {
    // `generis` is a live modifier but its declaration shape is refused
    // (`E0319` / `E0320`), so no spelling may be proposed for it.
    let en = reader_pack("en");
    for ident in [
        "static",
        "st\u{e1}tic",
        "\u{ff53}\u{ff54}\u{ff41}\u{ff54}\u{ff49}\u{ff43}",
    ] {
        assert_eq!(
            en.keyword_suggestion(ident),
            None,
            "`{ident}` must not suggest the retired declaration word"
        );
    }
    let la = reader_pack("la");
    for ident in ["generis", "g\u{e9}neris"] {
        assert_eq!(
            la.keyword_suggestion(ident),
            None,
            "`{ident}` must not suggest the retired declaration word"
        );
    }
}

#[test]
fn retired_membership_keywords_are_never_suggested() {
    for (locale, inputs) in [
        (
            "en",
            &["between", "betw\u{e9}en", "within", "w\u{ed}thin"][..],
        ),
        ("la", &["inter", "\u{ed}nter", "intra"][..]),
    ] {
        let pack = reader_pack(locale);
        for input in inputs {
            assert_eq!(
                pack.keyword_suggestion(input),
                None,
                "{locale} `{input}` must not suggest a retired membership keyword"
            );
        }
    }
}

#[test]
fn suggestion_key_folds_width_and_accents() {
    assert_eq!(suggestion_key("d\u{fc}m"), "dum");
    assert_eq!(suggestion_key("w\u{e9}hile"), "wehile");
    assert_eq!(
        suggestion_key("\u{ff57}\u{ff48}\u{ff49}\u{ff4c}\u{ff45}"),
        "while"
    );
    assert_eq!(suggestion_key("caf\u{e9}_name"), "cafe_name");
    assert_eq!(suggestion_key("plain"), "plain");
}

#[test]
fn latin_scaffold_carries_word_type_rows() {
    let pack = latin_locale_pack();
    assert_eq!(pack.type_latin_key("modulus_t"), Some("modulus"));
    assert_eq!(pack.type_latin_key("saturatus"), Some("saturatus"));
    assert_eq!(pack.type_latin_key("exactus"), Some("exactus"));
    assert_eq!(pack.type_surface(TypeBindingKind::ModularWord), "modulus_t");
    assert_eq!(
        pack.type_surface(TypeBindingKind::SaturatingWord),
        "saturatus"
    );
}

#[test]
fn duplicate_library_member_surface_is_rejected_in_owner_scope() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
kind = "function"
canonical = "summa"
surface = "sum"

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
kind = "function"
canonical = "differentia"
surface = "sum"

[llm]
system_prompt_snippet = "emit English reader-locale Faber"
exemplars = ["salve-munde.en.fab"]
"#,
    )
    .expect_err("duplicate scope surface should fail validation");
    let LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation errors");
    };
    assert!(issues.iter().any(|issue| matches!(
        issue,
        LocalePackIssue::DuplicateLibraryMemberSurface { owner: None, surface, .. }
            if surface == "sum"
    )));
}

#[test]
fn formatted_load_error_names_its_validation_issues() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"

[keywords]
ante = "exclusive"
scan_exclusive = { canonical = "other", aliases = ["exclusive"] }

[llm]
system_prompt_snippet = "prompt"
exemplars = ["example"]
"#,
    )
    .expect_err("an unequal canonical does not sanction the duplicate");
    let formatted = format_locale_pack_load_error(&err);
    assert!(
        formatted.starts_with("reader pack validation failed ("),
        "summary line first: {formatted}"
    );
    assert!(
        formatted.contains("DuplicateSpelling"),
        "issue names follow the summary: {formatted}"
    );
}

#[test]
fn pack_load_error_reports_validation_details() {
    let err = LocalePackLoadError::Validation(vec![LocalePackIssue::MissingLlmExemplar {
        path: "missing.fab".to_string(),
    }]);
    let details = format_locale_pack_load_error(&err);
    assert!(details.contains("MissingLlmExemplar"));
    assert!(details.contains("missing.fab"));
}

#[test]
fn bundled_reader_packs_validate() {
    for id in crate::locale::installed_locale_registry().all_ids() {
        reader_pack(id);
    }
}
