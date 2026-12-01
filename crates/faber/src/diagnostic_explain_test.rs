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

[diagnostics.SEM010]
message = "CODE_MSG"
help = "CODE_HELP"

[diagnostics.SEM010.issues.initializer_annotation_mismatch]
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
fn diagnostic_query_parser_accepts_code_and_issue_keys() {
    assert!(is_diagnostic_query("SEM010"));
    assert!(is_diagnostic_query(
        "SEM010.initializer_annotation_mismatch"
    ));
    assert!(is_diagnostic_query("WARN001"));
    assert!(!is_diagnostic_query("functio"));
    assert!(!is_diagnostic_query("SEM010."));
    assert!(!is_diagnostic_query(
        "sem010.initializer_annotation_mismatch"
    ));
}

#[test]
fn diagnostic_lookup_selects_issue_row_before_code_row() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("SEM010.initializer_annotation_mismatch", &pack)
        .expect("issue row should resolve");

    assert_eq!(explanation.code, "SEM010");
    assert_eq!(
        explanation.issue.as_deref(),
        Some("initializer_annotation_mismatch")
    );
    assert_eq!(explanation.locale, "la-test");
    assert_eq!(explanation.message, "ISSUE_MSG");
    assert_eq!(explanation.help.as_deref(), Some("ISSUE_HELP"));
}

#[test]
fn diagnostic_lookup_uses_code_row_for_code_only_query() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("SEM010", &pack).expect("code row should resolve");

    assert_eq!(explanation.lookup_key(), "SEM010");
    assert_eq!(explanation.message, "CODE_MSG");
    assert_eq!(explanation.help.as_deref(), Some("CODE_HELP"));
}

#[test]
fn diagnostic_lookup_does_not_fallback_to_code_row_for_missing_issue() {
    let pack = synthetic_pack();

    assert!(lookup_diagnostic_in_pack("SEM010.no_such_issue", &pack).is_none());
}

#[test]
fn embedded_default_pack_resolves_diagnostic_issue_structurally() {
    let explanation = lookup_embedded_diagnostic("SEM010.initializer_annotation_mismatch", None)
        .expect("embedded lookup should not fail")
        .expect("embedded issue should resolve");

    assert_eq!(explanation.code, "SEM010");
    assert_eq!(
        explanation.issue.as_deref(),
        Some("initializer_annotation_mismatch")
    );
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
fn embedded_nonlatin_pack_resolves_diagnostic_issue_structurally() {
    let explanation =
        lookup_embedded_diagnostic("SEM010.initializer_annotation_mismatch", Some("zh-Hans"))
            .expect("embedded lookup should not fail")
            .expect("embedded issue should resolve");

    assert_eq!(explanation.code, "SEM010");
    assert_eq!(
        explanation.issue.as_deref(),
        Some("initializer_annotation_mismatch")
    );
    assert_eq!(explanation.locale, "zh-Hans");
    assert_ne!(explanation.message, "");
}

#[test]
fn embedded_default_pack_resolves_lex004_homoglyph_did_you_mean() {
    let explanation = lookup_embedded_diagnostic("LEX004.homoglyph_did_you_mean", None)
        .expect("embedded lookup should not fail")
        .expect("LEX004.homoglyph_did_you_mean should resolve in the default pack");

    assert_eq!(explanation.code, "LEX004");
    assert_eq!(explanation.issue.as_deref(), Some("homoglyph_did_you_mean"));
    assert!(
        explanation.message.contains("did you mean"),
        "explanation must carry the did-you-mean prose: {:?}",
        explanation.message
    );
}

#[test]
fn diagnostic_plain_render_exposes_lookup_contract() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("SEM010.initializer_annotation_mismatch", &pack)
        .expect("issue row should resolve");
    let rendered = render_plain(&explanation);

    assert!(rendered.contains("Faber Diagnostic Reference"));
    assert!(rendered.contains("SEM010.initializer_annotation_mismatch"));
    assert!(rendered.contains("MESSAGE"));
    assert!(rendered.contains("ISSUE_MSG"));
    assert!(rendered.contains("HELP"));
    assert!(rendered.contains("ISSUE_HELP"));
    assert!(rendered.contains("READER LOCALE"));
}

#[test]
fn diagnostic_json_render_preserves_code_issue_and_locale() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("SEM010.initializer_annotation_mismatch", &pack)
        .expect("issue row should resolve");
    let rendered = render_json(&explanation).expect("json render");
    let json: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");

    assert_eq!(json["code"], "SEM010");
    assert_eq!(json["issue"], "initializer_annotation_mismatch");
    assert_eq!(json["locale"], "la-test");
    assert_eq!(json["message"], "ISSUE_MSG");
}

#[test]
fn diagnostic_query_parser_rejects_invalid_formats() {
    assert!(!is_diagnostic_query(""));
    assert!(!is_diagnostic_query("..."));
    assert!(!is_diagnostic_query("SEM010."));
    assert!(!is_diagnostic_query(".initializer"));
}

#[test]
fn non_existent_code_returns_none_from_lookup() {
    let pack = synthetic_pack();
    assert!(lookup_diagnostic_in_pack("NOEXIST", &pack).is_none());
    assert!(lookup_diagnostic_in_pack("SEM010.no_such_issue", &pack).is_none());
}

#[test]
fn diagnostic_plain_render_includes_code_and_message() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("SEM010", &pack).expect("code row should resolve");
    let rendered = render_plain(&explanation);

    assert!(rendered.contains("SEM010"));
    assert!(rendered.contains("CODE_MSG"));
    assert!(rendered.contains("CODE_HELP"));
    assert!(rendered.contains("Faber Diagnostic Reference"));
}

#[test]
fn diagnostic_json_render_for_code_only_includes_all_fields() {
    let pack = synthetic_pack();
    let explanation = lookup_diagnostic_in_pack("SEM010", &pack).expect("code row should resolve");
    let rendered = render_json(&explanation).expect("json render");
    let json: serde_json::Value = serde_json::from_str(&rendered).expect("valid json");

    assert_eq!(json["code"], "SEM010");
    assert!(json["issue"].is_null());
    assert_eq!(json["locale"], "la-test");
    assert_eq!(json["message"], "CODE_MSG");
    assert_eq!(json["help"], "CODE_HELP");
}

#[test]
fn missing_embedded_locale_pack_fails_closed() {
    let err = lookup_embedded_diagnostic("SEM001", Some("zz"))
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
    let explanation = lookup_embedded_diagnostic("SEM001", Some("en"))
        .expect("diagnostic lookup")
        .expect("SEM001 explanation");
    assert_eq!(explanation.locale, "en");
    assert_eq!(explanation.code, "SEM001");
}

#[test]
fn empty_diagnostics_locale_is_rejected() {
    let err =
        lookup_embedded_diagnostic("SEM001", Some("   ")).expect_err("empty locale must fail");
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
    assert_eq!(e0001.issue, None);
    assert_eq!(e0001.message, "orphaned kernel `{function}`");
    assert_eq!(
        e0001.help.as_deref(),
        Some("export `{function}` or call it")
    );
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
        .map(|row| {
            (
                row.code.as_str(),
                row.severity,
                row.has_help,
                row.issue_count,
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(
        listed_codes,
        vec![
            ("E0001", Some("error"), true, 0),
            ("ERR001", None, false, 0),
            ("I0001", Some("info"), false, 0),
            ("W0001", Some("warning"), false, 0),
        ]
    );

    let plain_list = render_code_list_plain(&list);
    assert!(plain_list.contains("4 entries, locale: en-flat-test"));
    assert!(plain_list.contains("E0001"));
    assert!(plain_list.contains("orphaned kernel `{function}`"));

    let json_list = render_code_list_json(&list).expect("code list JSON");
    assert!(json_list.contains("\"severity\": \"error\""));
    assert!(!json_list.contains("\"issue_count\""));

    // Embedded pack listing works out of the box for both default (`en`) and explicit locales.
    let embedded = list_embedded_diagnostics(Some("en")).expect("embedded en code list");
    assert_eq!(embedded.locale, "en");
    assert!(!embedded.codes.is_empty());
}
