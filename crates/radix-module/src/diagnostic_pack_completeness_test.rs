//! Completeness gate for issue keys selected by the syntax and semantic
//! diagnostic catalogs.
//!
//! The catalog renderers use exhaustive matches over issue strings rather
//! than a separate issue registry. This test reads those match patterns and
//! checks that the English and Latin packs own each selected issue key. The
//! source catalogs are included so adding a new match arm without a pack row
//! fails the gate. Selected translated packs must also own the base and issue
//! message/help fields for the newer diagnostic families below.

use super::{LocalePack, installed_locale_registry};
use radix_diagnostics::DiagnosticArg;
use radix_semantic::catalog_semantic::semantic_help;
use radix_semantic::error::SemanticErrorKind;
use std::collections::BTreeSet;

const SEMANTIC_CATALOG: &str = include_str!("../../radix-semantic/src/catalog_semantic.rs");
const SYNTAX_CATALOG: &str = include_str!("../../radix-semantic/src/catalog_syntax.rs");
const GAS001_ISSUES: &[&str] = &[
    "generic_air_instance_provider_missing",
    "generic_air_library_import_missing",
];
const SEM008_ISSUES: &[&str] = &["callable_posture_conflict", "comment_without_owner"];
/// SEM064 issues raised by build-time evaluation, outside the catalog `match`.
const SEM064_ISSUES: &[&str] = &["praefixum_import_unavailable"];
/// Defined diagnostic families; every catalogued code is checked separately below.
const REQUESTED_DIAGNOSTIC_CODES: &[&str] = &[
    "LOCALE003",
    "SEM060",
    "SEM061",
    "SEM062",
    "SEM063",
    "SEM064",
    "WARN018",
    "WARN019",
    "WARN021",
    "WARN022",
    "WARN023",
    "WARN025",
    "WARN026",
    "WARN027",
    "WARN028",
    "WARN029",
    "WARN030",
    "WARN031",
    "WARN032",
    "WARN033",
    "WARN037",
    "WARN038",
    "WARN039",
    "WARN040",
    "WARN041",
];

fn owned_installed_pack(locale: &str) -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    LocalePack::from_toml_str(&source)
        .unwrap_or_else(|err| panic!("installed {locale} pack should parse owned rows: {err:?}"))
}

fn starts_issue_match(line: &str) -> bool {
    line.contains("match arg_value(args, \"issue\")")
        || line.contains("match issue {")
        || line.contains("match issue? {")
}

fn brace_delta_outside_strings_and_comments(line: &str) -> isize {
    let mut delta = 0;
    let mut in_string = false;
    let mut escaped = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        if ch == '/' && chars.peek() == Some(&'/') {
            break;
        }
        match ch {
            '"' => in_string = true,
            '{' => delta += 1,
            '}' => delta -= 1,
            _ => {}
        }
    }
    delta
}

fn arm_pattern_before_arrow(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut in_string = false;
    let mut escaped = false;
    let mut i = 0;
    while i + 1 < bytes.len() {
        let byte = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if byte == b'\\' {
                escaped = true;
            } else if byte == b'"' {
                in_string = false;
            }
        } else if byte == b'/' && bytes[i + 1] == b'/' {
            return None;
        } else if byte == b'"' {
            in_string = true;
        } else if byte == b'=' && bytes[i + 1] == b'>' {
            return Some(&line[..i]);
        }
        i += 1;
    }
    None
}

fn identifier_literals(pattern: &str) -> impl Iterator<Item = String> + '_ {
    let bytes = pattern.as_bytes();
    let mut values = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] != b'"' {
            i += 1;
            continue;
        }
        i += 1;
        let start = i;
        let mut escaped = false;
        while i < bytes.len() {
            if escaped {
                escaped = false;
            } else if bytes[i] == b'\\' {
                escaped = true;
            } else if bytes[i] == b'"' {
                let value = &pattern[start..i];
                if !value.is_empty()
                    && value
                        .bytes()
                        .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_')
                {
                    values.push(value.to_owned());
                }
                i += 1;
                break;
            }
            i += 1;
        }
    }
    values.into_iter()
}

fn catalog_issue_keys(source: &str) -> BTreeSet<String> {
    let mut issues = BTreeSet::new();
    let mut in_issue_match = false;
    let mut depth = 0isize;

    for line in source.lines() {
        if !in_issue_match && starts_issue_match(line) {
            in_issue_match = true;
            depth = 0;
        }
        if !in_issue_match {
            continue;
        }

        if depth == 1
            && let Some(pattern) = arm_pattern_before_arrow(line)
        {
            issues.extend(identifier_literals(pattern));
        }

        depth += brace_delta_outside_strings_and_comments(line);
        if depth <= 0 {
            in_issue_match = false;
            depth = 0;
        }
    }

    issues
}

fn issue_families(pack: &LocalePack, issue: &str) -> BTreeSet<String> {
    pack.diagnostics
        .iter()
        .filter(|(_, family)| family.issues.contains_key(issue))
        .map(|(code, _)| code.clone())
        .collect()
}

fn all_pack_issue_keys(pack: &LocalePack) -> BTreeSet<String> {
    pack.diagnostics
        .values()
        .flat_map(|family| family.issues.keys().cloned())
        .collect()
}

fn installed_issue_row_has_message_and_help(locale: &str, issue: &str) -> bool {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    let pack: toml::Value =
        toml::from_str(&source).unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
    pack.get("diagnostics")
        .and_then(|diagnostics| diagnostics.get("SEM008"))
        .and_then(|family| family.get("issues"))
        .and_then(|issues| issues.get(issue))
        .is_some_and(|row| row.get("message").is_some() && row.get("help").is_some())
}

#[test]
fn en_and_la_cover_every_catalog_issue_key() {
    let mut catalog_issues = catalog_issue_keys(SEMANTIC_CATALOG);
    catalog_issues.extend(catalog_issue_keys(SYNTAX_CATALOG));
    catalog_issues.insert(radix_lexer::HOMOGLYPH_ISSUE.to_owned());
    catalog_issues.extend(SEM008_ISSUES.iter().map(|issue| (*issue).to_owned()));
    catalog_issues.extend(SEM064_ISSUES.iter().map(|issue| (*issue).to_owned()));
    catalog_issues.extend(GAS001_ISSUES.iter().map(|issue| (*issue).to_owned()));

    let en = owned_installed_pack("en");
    let la = owned_installed_pack("la");
    for (locale, pack) in [("en", &en), ("la", &la)] {
        let present = all_pack_issue_keys(pack);
        let missing: BTreeSet<String> = catalog_issues
            .iter()
            .filter(|issue| !present.contains(*issue))
            .cloned()
            .collect();
        assert!(missing.is_empty(), "{locale} pack has no row for catalog issues: {missing:?}");
    }

    for issue in &catalog_issues {
        assert_eq!(
            issue_families(&en, issue),
            issue_families(&la, issue),
            "en and la must keep {issue} under the same diagnostic code"
        );
    }
}

#[test]
fn gas001_is_a_catalogued_diagnostic_code() {
    assert!(
        radix_semantic::all_diagnostic_specs()
            .iter()
            .any(|spec| spec.code == "GAS001"),
        "GAS001 must be included in the diagnostic catalog"
    );

    for locale in ["en", "la"] {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let source =
            std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
        let pack: toml::Value = toml::from_str(&source)
            .unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
        let gas001 = pack
            .get("diagnostics")
            .and_then(|diagnostics| diagnostics.get("GAS001"))
            .unwrap_or_else(|| panic!("{locale} needs its own GAS001 family"));
        assert!(
            gas001
                .get("message")
                .and_then(toml::Value::as_str)
                .is_some(),
            "{locale} GAS001 needs a base message"
        );
        for issue in GAS001_ISSUES {
            let row = gas001
                .get("issues")
                .and_then(|issues| issues.get(*issue))
                .unwrap_or_else(|| panic!("{locale} needs GAS001.issues.{issue}"));
            for field in ["message", "help"] {
                assert!(
                    row.get(field)
                        .and_then(toml::Value::as_str)
                        .is_some_and(|text| !text.trim().is_empty()),
                    "{locale} GAS001.{issue} needs a nonempty {field}"
                );
            }
        }
    }
}

#[test]
fn sem008_comment_and_callable_posture_rows_exist_in_every_installed_pack() {
    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        let sem008 = pack.diagnostics.get("SEM008").expect("SEM008 family row");
        for &issue in SEM008_ISSUES {
            assert!(sem008.issues.contains_key(issue), "{locale} is missing SEM008.{issue}");
            assert!(
                installed_issue_row_has_message_and_help(locale, issue),
                "{locale} SEM008.{issue} needs message and help fields"
            );
        }
    }
}

#[test]
fn en_pack_has_base_message_for_every_catalogued_diagnostic_code() {
    let path = crate::locale::workspace_locale_pack_path("en");
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed en pack: {err:?}"));
    let en: toml::Value =
        toml::from_str(&source).unwrap_or_else(|err| panic!("installed en pack should be valid TOML: {err:?}"));
    let missing = radix_semantic::all_diagnostic_specs()
        .into_iter()
        .filter(|spec| {
            en.get("diagnostics")
                .and_then(|diagnostics| diagnostics.get(spec.code))
                .and_then(|row| row.get("message"))
                .and_then(toml::Value::as_str)
                .is_none_or(|message| message.trim().is_empty())
        })
        .map(|spec| spec.code)
        .collect::<Vec<_>>();

    assert!(
        missing.is_empty(),
        "English pack needs nonempty base messages for diagnostic codes: {}",
        missing.join(", ")
    );
}

#[test]
fn locale_pack_completeness_translated_packs_own_requested_diagnostic_rows() {
    let en = owned_installed_pack("en");
    // Inspect every raw installed document: parsing LocalePack permits implicit
    // parents, and loading with fallbacks would hide missing translated rows.
    for locale in installed_locale_registry().all_ids() {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let source =
            std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
        let pack: toml::Value = toml::from_str(&source)
            .unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
        for &code in REQUESTED_DIAGNOSTIC_CODES {
            let english = en
                .diagnostics
                .get(code)
                .unwrap_or_else(|| panic!("en needs {code}"));
            let family = pack
                .get("diagnostics")
                .and_then(|diagnostics| diagnostics.get(code))
                .unwrap_or_else(|| panic!("{locale} needs its own {code} family"));
            let issues = std::iter::once(None).chain(english.issues.keys().map(|issue| Some(issue.as_str())));
            for issue in issues {
                let row = match issue {
                    None => family,
                    Some(issue) => family
                        .get("issues")
                        .and_then(|issues| issues.get(issue))
                        .unwrap_or_else(|| panic!("{locale} needs its own {code}.issues.{issue} row")),
                };
                for field in ["message", "help"] {
                    assert!(
                        row.get(field)
                            .and_then(toml::Value::as_str)
                            .is_some_and(|text| !text.trim().is_empty()),
                        "{locale} {code} issue {issue:?} needs its own nonempty {field} field"
                    );
                }
            }
        }
    }
}

fn installed_cell(locale: &str, code: &str, issue: &str, field: &str) -> String {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    let pack: toml::Value =
        toml::from_str(&source).unwrap_or_else(|err| panic!("installed {locale} pack should be valid TOML: {err:?}"));
    pack.get("diagnostics")
        .and_then(|diagnostics| diagnostics.get(code))
        .and_then(|family| family.get("issues"))
        .and_then(|issues| issues.get(issue))
        .and_then(|row| row.get(field))
        .and_then(toml::Value::as_str)
        .unwrap_or_else(|| panic!("{locale} {code}.{issue}.{field} must be a string cell"))
        .to_owned()
}

#[test]
fn no_installed_pack_string_uses_retired_width_generic_forms() {
    for locale in installed_locale_registry().all_ids() {
        let path = crate::locale::workspace_locale_pack_path(locale);
        let source =
            std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
        for form in ["numerus<", "int<", "float<", "fractus<"] {
            assert!(
                !source.contains(form),
                "{locale} pack must not contain the retired width form {form}"
            );
        }
    }
}

#[test]
fn en_via_bits_retired_help_equals_the_catalog_help() {
    let catalog = semantic_help(
        SemanticErrorKind::ConversionInvalid,
        &[DiagnosticArg::new("issue", "conversio_via_bits_retired")],
    )
    .expect("catalog carries help for conversio_via_bits_retired");
    assert_eq!(installed_cell("en", "SEM016", "conversio_via_bits_retired", "help"), catalog);
}

#[test]
fn sem011_rope_issue_rows_exist_and_render_in_every_installed_pack() {
    const ROPE_ISSUES: &[&str] = &["rope_dim_required", "rope_generic_arity", "rope_value_arity"];

    for locale in installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        let sem011 = pack.diagnostics.get("SEM011").expect("SEM011 family row");
        for &issue in ROPE_ISSUES {
            assert!(sem011.issues.contains_key(issue), "{locale} is missing SEM011.{issue}");
            assert!(
                !installed_cell(locale, "SEM011", issue, "message")
                    .trim()
                    .is_empty(),
                "{locale} SEM011.{issue} needs a nonempty message"
            );
            assert!(
                !installed_cell(locale, "SEM011", issue, "help")
                    .trim()
                    .is_empty(),
                "{locale} SEM011.{issue} needs a nonempty help"
            );

            let diagnostic = radix_diagnostics::Diagnostic::error("placeholder")
                .with_phase(radix_diagnostics::DiagnosticPhase::Analysis)
                .with_code("SEM011")
                .with_arg("issue", issue);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} SEM011.{issue} failed to render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} SEM011.{issue} rendered None"));
            let radix_semantic::locale::RenderedDiagnosticText { message: rendered_body, help: rendered_hint } =
                rendered;
            assert!(
                !rendered_body.trim().is_empty() && !rendered_body.contains('{'),
                "{locale} SEM011.{issue} rendered invalid body: {rendered_body:?}"
            );
            let rendered_hint = rendered_hint.unwrap_or_else(|| panic!("{locale} SEM011.{issue} rendered no hint"));
            assert!(
                !rendered_hint.trim().is_empty() && !rendered_hint.contains('{'),
                "{locale} SEM011.{issue} rendered invalid hint: {rendered_hint:?}"
            );
        }
    }
}

#[test]
fn locale_pack_completeness_dot_glyph_retired() {
    for locale in installed_locale_registry().all_ids() {
        let message = installed_cell(locale, "PARSE030", "dot_glyph_retired", "message");
        let help = installed_cell(locale, "PARSE030", "dot_glyph_retired", "help");
        for arg in ["{glyph}", "{replacement}"] {
            assert!(message.contains(arg), "{locale}: message lacks {arg}");
            assert!(help.contains(arg), "{locale}: help lacks {arg}");
        }
        for point in ["U+00B7", "U+22C5"] {
            assert!(help.contains(point), "{locale}: help lacks {point}");
        }
    }
}
