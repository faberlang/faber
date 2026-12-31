use crate::diagnostic_explain::{
    is_diagnostic_query, list_diagnostics_in_pack, list_embedded_diagnostics,
    lookup_diagnostic_in_pack, lookup_embedded_diagnostic, render_code_list_json,
    render_code_list_plain, render_json, render_plain,
};
use radix::module::locale::LocalePack;

fn synthetic_pack() -> LocalePack {
    LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0820]
message = "CODE_MSG"
help = "CODE_HELP"

[diagnostics.E0900]
message = "ISSUE_MSG"
help = "ISSUE_HELP"

[llm]
system_prompt_snippet = "emit test Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("synthetic pack should validate")
}

#[test]
fn diagnostic_query_parser_accepts_flat_and_fault_codes_only() {
    assert!(is_diagnostic_query("E0001"));
    assert!(is_diagnostic_query("W0001"));
    assert!(is_diagnostic_query("I0001"));
    assert!(is_diagnostic_query("ERR001"));
    assert!(!is_diagnostic_query("functio"));
    assert!(!is_diagnostic_query("SEM010"));
    assert!(!is_diagnostic_query(
        "SEM010.initializer_annotation_mismatch"
    ));
    assert!(!is_diagnostic_query("WARN001"));
    assert!(!is_diagnostic_query("E0001."));
    assert!(!is_diagnostic_query("e0001"));
}

#[test]
fn diagnostic_lookup_selects_exact_flat_row() {
    let pack = synthetic_pack();
    let explanation =
        lookup_diagnostic_in_pack("E0900", &pack).expect("flat row E0900 should resolve");

    assert_eq!(explanation.code, "E0900");
    assert_eq!(explanation.locale, "la-test");
    assert_eq!(explanation.message, "ISSUE_MSG");
    assert_eq!(explanation.help.as_deref(), Some("ISSUE_HELP"));
}

#[test]
fn diagnostic_lookup_uses_code_row_for_flat_query() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("E0820", &pack).expect("code row should resolve");

    assert_eq!(explanation.lookup_key(), "E0820");
    assert_eq!(explanation.message, "CODE_MSG");
    assert_eq!(explanation.help.as_deref(), Some("CODE_HELP"));
}

#[test]
fn diagnostic_lookup_rejects_dot_issue_queries() {
    let pack = synthetic_pack();

    assert!(lookup_diagnostic_in_pack("E0820.no_such_issue", &pack).is_none());
    assert!(lookup_diagnostic_in_pack("SEM010.no_such_issue", &pack).is_none());
}

#[test]
fn embedded_e1980_explains_retired_int_and_signed_unsigned_choice() {
    let explanation = lookup_embedded_diagnostic("E1980", Some("en"))
        .expect("diagnostic lookup")
        .expect("E1980 explanation");
    assert_eq!(explanation.locale, "en");
    assert_eq!(
        explanation.message,
        "the integer type spelling `<spelling>` is retired"
    );
    let help = explanation.help.as_deref().expect("E1980 help");
    for fragment in [
        "signed",
        "unsigned",
        "counts, sizes, and extents",
        "int",
        "width",
        "trapping",
        "wrapping",
        "saturating",
    ] {
        assert!(
            help.contains(fragment),
            "E1980 help missing {fragment:?}: {help}"
        );
    }
}

#[test]
fn embedded_default_pack_resolves_flat_diagnostic_structurally() {
    let explanation = lookup_embedded_diagnostic("E0900", None)
        .expect("embedded lookup should not fail")
        .expect("embedded E0900 should resolve");

    assert_eq!(explanation.code, "E0900");
    assert_eq!(explanation.locale, "en");
    assert_ne!(explanation.message, "");
    assert!(
        explanation
            .help
            .as_deref()
            .is_some_and(|help| !help.is_empty())
    );
}

#[test]
fn embedded_nonlatin_pack_resolves_flat_diagnostic_structurally() {
    let explanation = lookup_embedded_diagnostic("E0900", Some("zh-Hans"))
        .expect("embedded lookup should not fail")
        .expect("embedded E0900 should resolve");

    assert_eq!(explanation.code, "E0900");
    assert_eq!(explanation.locale, "zh-Hans");
    assert_ne!(explanation.message, "");
}

#[test]
fn embedded_default_pack_resolves_homoglyph_did_you_mean() {
    let explanation = lookup_embedded_diagnostic("E0079", None)
        .expect("embedded lookup should not fail")
        .expect("E0079 (HomoglyphDidYouMean) should resolve in the default pack");

    assert_eq!(explanation.code, "E0079");
    assert!(
        explanation.message.contains("did you mean"),
        "explanation must carry the did-you-mean prose: {:?}",
        explanation.message
    );
}

#[test]
fn diagnostic_plain_render_exposes_lookup_contract() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("E0900", &pack).expect("E0900 row should resolve");
    let rendered = render_plain(&explanation);

    assert!(rendered.contains("Faber Diagnostic Reference"));
    assert!(rendered.contains("E0900"));
    assert!(rendered.contains("MESSAGE"));
    assert!(rendered.contains("ISSUE_MSG"));
    assert!(rendered.contains("HELP"));
    assert!(rendered.contains("ISSUE_HELP"));
    assert!(rendered.contains("READER LOCALE"));
}

#[test]
fn diagnostic_json_render_preserves_code_and_locale() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("E0900", &pack).expect("E0900 row should resolve");
    let rendered = render_json(&explanation).expect("json render");
    let json: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");

    assert_eq!(json["code"], "E0900");
    assert!(json.get("issue").is_none());
    assert_eq!(json["locale"], "la-test");
    assert_eq!(json["message"], "ISSUE_MSG");
}

#[test]
fn diagnostic_query_parser_rejects_invalid_formats() {
    assert!(!is_diagnostic_query(""));
    assert!(!is_diagnostic_query("..."));
    assert!(!is_diagnostic_query("E0820."));
    assert!(!is_diagnostic_query(".initializer"));
}

#[test]
fn non_existent_code_returns_none_from_lookup() {
    let pack = synthetic_pack();
    assert!(lookup_diagnostic_in_pack("NOEXIST", &pack).is_none());
    assert!(lookup_diagnostic_in_pack("E9999", &pack).is_none());
}

#[test]
fn diagnostic_plain_render_includes_code_and_message() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("E0820", &pack).expect("code row should resolve");
    let rendered = render_plain(&explanation);

    assert!(rendered.contains("E0820"));
    assert!(rendered.contains("CODE_MSG"));
    assert!(rendered.contains("CODE_HELP"));
    assert!(rendered.contains("Faber Diagnostic Reference"));
}

#[test]
fn diagnostic_json_render_for_code_only_includes_all_fields() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("E0820", &pack).expect("code row should resolve");
    let rendered = render_json(&explanation).expect("json render");
    let json: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");

    assert_eq!(json["code"], "E0820");
    assert!(json.get("issue").is_none());
    assert_eq!(json["locale"], "la-test");
    assert_eq!(json["message"], "CODE_MSG");
    assert_eq!(json["help"], "CODE_HELP");
}

#[test]
fn missing_embedded_locale_pack_fails_closed() {
    let err = lookup_embedded_diagnostic("E0503", Some("zz"))
        .expect_err("unknown locale must fail closed");
    let message = &err.message;
    assert!(
        message.contains("failed to load reader locale 'zz'"),
        "unexpected message: {message}"
    );
    assert!(
        message.contains("no embedded reader pack"),
        "error must name the embedded source: {message}"
    );
    assert!(
        message.contains("next action"),
        "error must carry one next action: {message}"
    );
    assert!(
        !message.contains("reinstall"),
        "reinstall-the-dev-kit path is deleted: {message}"
    );
    assert!(
        !message.contains("share/faber"),
        "installed pack path is deleted: {message}"
    );
}

#[test]
fn embedded_english_pack_resolves_diagnostic_code() {
    let explanation = lookup_embedded_diagnostic("E0503", Some("en"))
        .expect("diagnostic lookup")
        .expect("E0503 explanation");
    assert_eq!(explanation.locale, "en");
    assert_eq!(explanation.code, "E0503");
}

#[test]
fn empty_diagnostics_locale_is_rejected() {
    let err = lookup_embedded_diagnostic("E0503", Some("   ")).expect_err("empty locale must fail");
    assert!(err.message.contains("--locale must not be empty"));
}

#[test]
fn flat_codes_resolve_directly_reject_dot_issues_and_list_cleanly() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-flat-test"
fallback = ["en"]

[diagnostics.E0001]
message = "orphaned kernel `{function}`"
help = "export `{function}` or call it"

[diagnostics.W0001]
message = "keyword-like spelling `{spelling}`"

[diagnostics.I0001]
message = "kernel `{kernel}` runs serialized"

[diagnostics.ERR001]
message = "file not found"

[llm]
system_prompt_snippet = "emit test Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("flat pack validates");

    assert!(is_diagnostic_query("E0001"));
    assert!(is_diagnostic_query("W0001"));
    assert!(is_diagnostic_query("I0001"));
    assert!(is_diagnostic_query("ERR001"));
    // Flat `[EWI]nnnn` codes have no `.issue` sub-rows.
    assert!(!is_diagnostic_query("E0001.some_issue"));
    assert!(!is_diagnostic_query("W0001.some_issue"));

    let e0001 = lookup_diagnostic_in_pack("E0001", &pack).expect("E0001 resolves");
    assert_eq!(e0001.code, "E0001");
    assert_eq!(e0001.message, "orphaned kernel `<function>`");
    assert_eq!(
        e0001.help.as_deref(),
        Some("export `<function>` or call it")
    );
    assert_eq!(e0001.site_fields, vec!["function"]);
    assert!(render_plain(&e0001).contains("E0001(7)"));
    let json = render_json(&e0001).expect("E0001 JSON");
    assert!(json.contains("\"code\": \"E0001\""));
    assert!(!json.contains("\"issue\""));

    // Runtime ERR001 continues resolving cleanly alongside flat codes.
    let err001 = lookup_diagnostic_in_pack("ERR001", &pack).expect("ERR001 resolves");
    assert_eq!(err001.code, "ERR001");
    assert_eq!(err001.message, "file not found");

    // Listing codes sorts ascending and attaches central-registry severities for `[EWI]nnnn`.
    let list = list_diagnostics_in_pack(&pack);
    assert_eq!(list.locale, "en-flat-test");
    let listed_codes = list
        .codes
        .iter()
        .map(|row| (row.code.as_str(), row.severity, row.has_help))
        .collect::<Vec<_>>();
    assert_eq!(
        listed_codes,
        vec![
            ("E0001", Some("error"), true),
            ("ERR001", None, false),
            ("I0001", Some("info"), false),
            ("W0001", Some("warning"), false),
        ]
    );

    let plain_list = render_code_list_plain(&list);
    assert!(plain_list.contains("4 entries, locale: en-flat-test"));
    assert!(plain_list.contains("E0001"));
    assert!(plain_list.contains("orphaned kernel `<function>`"));

    let json_list = render_code_list_json(&list).expect("code list JSON");
    assert!(json_list.contains("\"severity\": \"error\""));
    assert!(!json_list.contains("\"issue_count\""));

    // Embedded pack listing works out of the box for both default (`en`) and explicit locales.
    let embedded = list_embedded_diagnostics(Some("en")).expect("embedded en code list");
    assert_eq!(embedded.locale, "en");
    assert!(!embedded.codes.is_empty());
}

#[test]
fn reference_pages_spell_pack_words_and_mark_site_fields() {
    // E1511 (return outside a function) is the catalog row the issue quotes: the help carries a
    // word placeholder the pack can spell, and the message carries fields only a live diagnostic
    // fills.
    let explanation = lookup_embedded_diagnostic("E1511", None)
        .expect("embedded lookup should not fail")
        .expect("embedded E1511 should resolve");

    assert_eq!(explanation.message, "<keyword> outside <context>");
    assert_eq!(
        explanation.help.as_deref(),
        Some("use `return` inside a function")
    );
    assert_eq!(explanation.site_fields, vec!["keyword", "context"]);

    let rendered = render_plain(&explanation);
    assert!(rendered.contains("MESSAGE\n    <keyword> outside <context>"));
    assert!(rendered.contains("HELP\n    use `return` inside a function"));
    assert!(rendered.contains("SITE FIELDS"));
    assert!(rendered.contains("<keyword>, <context>: supplied where the diagnostic is reported"));
    assert!(!rendered.contains("{redde}"));
    assert!(!rendered.contains("{keyword}"));
    assert!(!rendered.contains("{context}"));

    let json = render_json(&explanation).expect("E1511 JSON");
    assert!(json.contains("use `return` inside a function"));
    assert!(!json.contains("{redde}"));
    assert!(!json.contains("site_fields"));

    // The `--codes` list uses the same reader-facing message, so it cannot leak template braces.
    let list = list_embedded_diagnostics(Some("en")).expect("embedded en code list");
    let row = list
        .codes
        .iter()
        .find(|row| row.code == "E1511")
        .expect("E1511 must be listed");
    assert_eq!(row.message, "<keyword> outside <context>");
}

#[test]
fn reference_text_omits_unresolved_optionals_and_keeps_literal_braces() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en-ref-test"
fallback = ["en"]

[keywords]
redde = "return"

[diagnostics.E0902]
message = "argument {position}{?binding| (`|`)} is not writable"
help = "keep {?redde|the |} statement; {{braces} stay literal and `{redde}` is spelled"

[llm]
system_prompt_snippet = "emit test Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("reference pack validates");

    let explanation = lookup_diagnostic_in_pack("E0902", &pack).expect("E0902 resolves");

    assert_eq!(explanation.message, "argument <position> is not writable");
    assert_eq!(
        explanation.help.as_deref(),
        Some("keep the return statement; {braces} stay literal and `return` is spelled")
    );
    assert_eq!(explanation.site_fields, vec!["position"]);

    let rendered = render_plain(&explanation);
    assert!(rendered.contains("<position>: supplied where the diagnostic is reported"));
    assert!(!rendered.contains("{position}"));
    assert!(!rendered.contains("{binding}"));
}

#[test]
fn every_embedded_english_row_renders_without_pack_word_placeholders() {
    let pack = crate::package::load_embedded_locale_pack("en").expect("embedded en pack loads");
    let names = pack
        .keywords
        .keys()
        .chain(pack.types.keys())
        .chain(pack.intrinsics.keys())
        .map(|name| format!("{{{name}}}"))
        .collect::<Vec<_>>();

    for code in pack.diagnostics.keys() {
        let explanation = lookup_diagnostic_in_pack(code, &pack).expect("row resolves");
        let texts = [
            Some(explanation.message.as_str()),
            explanation.help.as_deref(),
        ];
        for text in texts.into_iter().flatten() {
            for placeholder in &names {
                assert!(
                    !text.contains(placeholder.as_str()),
                    "{code} leaves {placeholder} in {text:?}"
                );
            }
        }
    }
}
