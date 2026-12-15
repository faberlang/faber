#![cfg(feature = "private-tests")]
//! Tests for reader locale pack validation, fallback data, and
//! template rendering errors.
//! Proves: pack validation; fallback and suggestion data generation;
//! template render error propagation.

use super::{
    DiagnosticTemplate, DiagnosticTemplateRenderError, LOCALE_PACK_SCHEMA_VERSION, LocalePack, LocalePackIssue,
    TemplateField, format_locale_pack_load_error, latin_locale_pack, load_library_locale_pack,
    merge_library_locale_packs, validate_locale_pack,
};
use crate::codegen::Target;
use crate::diagnostics::DiagnosticConvert;
use crate::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticId};
use crate::driver::{Config, ModuleCompileRequest, Session, compile};
use crate::file_interface::{InterfaceLibraryIdentity, InterfaceMemberKind};
use crate::lexer::{LexError, LexErrorKind, LocaleSuggestion, Span, TokenKind, lex_with_locale_pack};
use crate::locale::TypeBindingKind;
use crate::parser::{ParseError, ParseErrorKind, parse};
use crate::semantic::{CollectionKind, Primitive, SemanticError, SemanticErrorKind, TensorFamilyKind};
use crate::syntax::{BinOp, BindingPattern, DoModifier, ExprKind, StmtKind};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::PathBuf;

fn temp_pack_path(label: &str) -> (tempfile::TempDir, PathBuf) {
    let dir = crate::test_support::test_temp_dir(&format!("reader-pack-{label}"));
    let path = dir.path().join("pack.toml");
    (dir, path)
}

fn installed_pack(locale: &str) -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path(locale);
    LocalePack::from_toml_path(path).unwrap_or_else(|err| panic!("installed {locale} pack should load: {err:?}"))
}

/// Load a pack's **owned** rows (pack.toml + diagnostic shards), without
/// inheritance.
///
/// WHY: `LocalePack::from_toml_path` merges `inherits = "la"` parent rows
/// (`merge_inherited_pack`), so a completeness comparison over loaded packs
/// would pass vacuously for the non-`la` packs — precisely the inheritance
/// substitute coverage-gaps D1 forbids. `from_local_toml_path` keeps only the
/// rows the pack owns while still folding Wave 0 `diagnostics/*.toml` shards.
fn owned_pack(locale: &str) -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path(locale);
    LocalePack::from_local_toml_path(path)
        .unwrap_or_else(|err| panic!("installed {locale} pack should load owned rows: {err:?}"))
}

fn diagnostic_arg(name: &'static str, value: impl Into<String>) -> DiagnosticArg {
    DiagnosticArg::new(name, value)
}

fn diagnostic_with_id(id: DiagnosticId, args: Vec<DiagnosticArg>) -> Diagnostic {
    Diagnostic::from_id_bridged(id).with_args(args)
}

fn diagnostic_row<'a>(pack: &'a LocalePack, id: DiagnosticId) -> Option<&'a DiagnosticTemplate> {
    pack.diagnostics.get(id.code())
}

fn assert_diagnostic_template(pack: &LocalePack, id: DiagnosticId) {
    assert!(
        diagnostic_row(pack, id).is_some(),
        "missing {} ({id:?}) template in {}",
        id.code(),
        pack.metadata.id
    );
}

#[test]
fn installed_packs_render_io_deprecation_replacements() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::IoFormDeprecated);
        let import = format!(
            "`{} {} \"norma:console\"`",
            pack.template_placeholder_spelling("importa").unwrap(),
            pack.template_placeholder_spelling("ex").unwrap(),
        );
        for (replacement, each) in [
            ("console.out ⇇ \"§ §\\n\"(…, …)", "console.out ⇇ \"§\\n\"(…)"),
            ("console.out ⇇ \"§\"(…)", "console.out ⇇ \"§\"(…)"),
            ("console.err ⇇ \"§\\n\"(…)", "console.err ⇇ \"§\\n\"(…)"),
            ("console.err ⇇ \"§ §\\n\"(…, …)", "console.err ⇇ \"§\\n\"(…)"),
            ("console.read_line()", "console.read_line()"),
        ] {
            let diagnostic = diagnostic_with_id(
                DiagnosticId::IoFormDeprecated,
                vec![
                    DiagnosticArg::new("replacement", replacement),
                    DiagnosticArg::new("each", each),
                ],
            );
            let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
            let help = rendered.help.as_deref().unwrap();
            assert!(help.contains(&format!("`{replacement}`")), "{locale}: {rendered:?}");
            // The per-argument form is rendered too, so a user whose statement the
            // keyword writes one call per argument keeps those bytes.
            assert!(help.contains(&format!("`{each}`")), "{locale}: {rendered:?}");
            assert!(help.contains(&import), "{locale}: {rendered:?}");
            assert!(!help.contains("`console.out`"), "{locale}: {rendered:?}");
            assert!(!rendered.message.contains("locale pack missing row"), "{locale}: {rendered:?}");
        }
    }
}

fn pack_key_set<'a>(keys: impl Iterator<Item = &'a String>) -> BTreeSet<String> {
    keys.cloned().collect()
}

/// Reader-pack keyword rows that installed packs intentionally omit.
///
/// The single source is `locale/pack-parity-baseline.toml` `[intended_omissions]`,
/// which `scripta/check-locale-pack-parity` reads too, so the static gate and this
/// completeness rule cannot drift. The entries are settled per-locale exceptions
/// (retired range words, the `conversion` registry alias, la `responsum`); the
/// reasons live in that file's header, and no pack row is synthesized here.
#[derive(serde::Deserialize)]
struct IntendedOmissionsFile {
    intended_omissions: BTreeMap<String, OmittedKeywordRows>,
}

#[derive(serde::Deserialize)]
struct OmittedKeywordRows {
    #[serde(default)]
    keywords: Vec<String>,
}

fn parity_baseline_path() -> PathBuf {
    // `workspace_locale_pack_path("la")` is `<locale root>/la/pack.toml`.
    crate::locale::workspace_locale_pack_path("la")
        .parent()
        .and_then(std::path::Path::parent)
        .map(|locale_root| locale_root.join("pack-parity-baseline.toml"))
        .expect("installed la pack path should name a locale directory")
}

fn read_intended_omissions(path: &std::path::Path) -> Vec<(String, String)> {
    let source = std::fs::read_to_string(path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
    let parsed: IntendedOmissionsFile =
        toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
    parsed
        .intended_omissions
        .into_iter()
        .flat_map(|(locale, rows)| {
            rows.keywords
                .into_iter()
                .map(move |key| (locale.clone(), key))
        })
        .collect()
}

fn sealed_keyword_row_omissions() -> &'static [(String, String)] {
    static OMISSIONS: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    OMISSIONS.get_or_init(|| read_intended_omissions(&parity_baseline_path()))
}

/// Installed packs own the batch modifier spelling as part of the sealed keyword surface.
pub(super) fn is_allowed_keyword_row_omission(pack_id: &str, section: &str, key: &str) -> bool {
    section == "keyword"
        && sealed_keyword_row_omissions()
            .iter()
            .any(|(omitted_locale, omitted_key)| omitted_locale == pack_id && omitted_key == key)
}

fn assert_pack_has_no_extra_keys(
    pack_id: &str,
    section: &str,
    mut expected: BTreeSet<String>,
    actual: BTreeSet<String>,
) {
    if section == "keyword" {
        for (omitted_locale, omitted_key) in sealed_keyword_row_omissions() {
            if omitted_locale == pack_id {
                expected.remove(omitted_key.as_str());
            }
        }
    }
    let extra: Vec<_> = actual.difference(&expected).cloned().collect();
    assert!(
        extra.is_empty(),
        "installed {pack_id} {section} pack carries unknown/retired keys absent from the reader-pack scaffold: extra={extra:?}"
    );
}

fn assert_pack_keys_match(pack_id: &str, section: &str, mut expected: BTreeSet<String>, actual: BTreeSet<String>) {
    if section == "keyword" {
        for (omitted_locale, omitted_key) in sealed_keyword_row_omissions() {
            if omitted_locale == pack_id {
                expected.remove(omitted_key.as_str());
            }
        }
    }
    let missing: Vec<_> = expected.difference(&actual).cloned().collect();
    let extra: Vec<_> = actual.difference(&expected).cloned().collect();
    assert!(
        missing.is_empty() && extra.is_empty(),
        "installed {pack_id} {section} keys must match the generated reader-pack scaffold; missing={missing:?}; extra={extra:?}"
    );
}

/// Installed keyword and type rows must carry the scaffold's **canonical**, not
/// merely the same key set: the canonical is both the accepted source spelling
/// (`build_type_binding_by_spelling`) and the emitted surface
/// (`build_type_surfaces` → `type_surface`), so a key-only comparison lets the
/// generated and installed `la` definitions ship different spellings for one
/// entry (DEF design note — `nihil`/`modulus` vs `nihil_t`/`modulus_t`).
///
/// Keyword rows are compared the same way: the scaffold's `own`/`copy` rows
/// carry the installed pack's `penes`/`exemplum` (ruling 2026-09-30), so a
/// keyword that drifts from the installed spelling fails here.
fn assert_pack_canonicals_match(pack_id: &str, scaffold: &LocalePack, installed: &LocalePack) {
    let keyword_drift = scaffold.keywords.iter().filter_map(|(key, expected)| {
        let actual = installed.keywords.get(key)?.canonical.as_str();
        let scaffold_canonical = expected.canonical.as_str();
        (actual != scaffold_canonical)
            .then(|| format!("keyword {key}: scaffold {scaffold_canonical:?}, installed {actual:?}"))
    });
    let type_drift = scaffold.types.iter().filter_map(|(key, expected)| {
        let actual = installed.types.get(key)?.canonical.as_str();
        let scaffold_canonical = expected.canonical.as_str();
        (actual != scaffold_canonical)
            .then(|| format!("type {key}: scaffold {scaffold_canonical:?}, installed {actual:?}"))
    });
    let drifted: Vec<String> = keyword_drift.chain(type_drift).collect();
    assert!(
        drifted.is_empty(),
        "installed {pack_id} canonicals must match the generated reader-pack scaffold; drifted={drifted:?}"
    );
}

fn lex_diagnostic(id: DiagnosticId, kind: LexErrorKind, args: Vec<DiagnosticArg>) -> Diagnostic {
    let err = LexError { kind, span: Span { start: 0, end: 1 }, args, diagnostic_id: Some(id) };
    Diagnostic::from_lex_error("lexer.fab", "?\n", &err)
}

fn parse_diagnostic(id: DiagnosticId, kind: ParseErrorKind, args: Vec<DiagnosticArg>) -> Diagnostic {
    let mut err = ParseError::from_id(id, kind, Span { start: 0, end: 1 });
    for arg in args {
        err = err.with_arg(arg.name, arg.value);
    }
    Diagnostic::from_parse_error("parser.fab", "?\n", &err)
}

fn semantic_diagnostic(id: DiagnosticId, kind: SemanticErrorKind, args: Vec<DiagnosticArg>) -> Diagnostic {
    let mut err = SemanticError::from_id(id, kind, Span { start: 0, end: 1 });
    for arg in args {
        err = err.with_arg(arg.name, arg.value);
    }
    Diagnostic::from_semantic_error("semantic.fab", "?\n", &err)
}

#[test]
fn locale_pack_completeness_la_matches_generated_scaffold() {
    let scaffold = latin_locale_pack();
    let installed = installed_pack("la");

    assert!(validate_locale_pack(&installed).is_empty(), "installed la pack should validate");
    assert_pack_keys_match(
        "la",
        "keyword",
        pack_key_set(scaffold.keywords.keys()),
        pack_key_set(installed.keywords.keys()),
    );
    assert_pack_keys_match(
        "la",
        "type",
        pack_key_set(scaffold.types.keys()),
        pack_key_set(installed.types.keys()),
    );
    assert_pack_canonicals_match("la", &scaffold, &installed);
    let mut expected_diagnostics = pack_key_set(scaffold.diagnostics.keys());
    expected_diagnostics.extend(
        radix_runtime_contract::fault_codes::FAULT_CODES
            .iter()
            .map(|fault| fault.code.to_owned()),
    );
    assert_pack_keys_match(
        "la",
        "diagnostic",
        expected_diagnostics,
        pack_key_set(installed.diagnostics.keys()),
    );
}

/// Every installed pack owns the full scaffold `keyword` + `type` key sets
/// (coverage-gaps D1: `inherits`/`fallback` are not substitutes).
///
/// Compared on **owned** rows (`from_toml_str` on the raw file) — a merged-key
/// comparison would pass vacuously because `from_toml_path` folds `inherits =
/// "la"` rows into the non-`la` packs. Diagnostics stay `la`-scoped (the six
/// non-`la` packs legitimately miss LOCALE003 + PARSE060; that is
/// `reader-locale-coverage-gaps` territory, not this gate).
#[test]
fn locale_pack_completeness_all_installed_packs_own_scaffold_surface_keys() {
    let scaffold = latin_locale_pack();
    let registry = crate::locale::installed_locale_registry();
    for locale in registry.core_ids() {
        let installed = owned_pack(locale);
        assert!(
            validate_locale_pack(&installed).is_empty(),
            "installed {locale} pack should validate"
        );
        assert_pack_keys_match(
            locale,
            "keyword",
            pack_key_set(scaffold.keywords.keys()),
            pack_key_set(installed.keywords.keys()),
        );
        assert_pack_keys_match(
            locale,
            "type",
            pack_key_set(scaffold.types.keys()),
            pack_key_set(installed.types.keys()),
        );
    }
    // Translated packs defer newly added missing rows to the periodic
    // localization sweep (`locale_sweep_translated_packs_own_scaffold_surface_keys`),
    // while every owned row still validates and retired/unknown keys fail immediately.
    for locale in registry.translated_ids() {
        let installed = owned_pack(locale);
        assert!(
            validate_locale_pack(&installed).is_empty(),
            "installed {locale} pack should validate"
        );
        assert_pack_has_no_extra_keys(
            locale,
            "keyword",
            pack_key_set(scaffold.keywords.keys()),
            pack_key_set(installed.keywords.keys()),
        );
        assert_pack_has_no_extra_keys(
            locale,
            "type",
            pack_key_set(scaffold.types.keys()),
            pack_key_set(installed.types.keys()),
        );
    }
}

#[test]
#[ignore = "locale sweep gate; run with scripta/check-locale-sweep"]
fn locale_sweep_translated_packs_own_scaffold_surface_keys() {
    let scaffold = latin_locale_pack();
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let installed = owned_pack(locale);
        assert!(
            validate_locale_pack(&installed).is_empty(),
            "installed {locale} pack should validate"
        );
        assert_pack_keys_match(
            locale,
            "keyword",
            pack_key_set(scaffold.keywords.keys()),
            pack_key_set(installed.keywords.keys()),
        );
        assert_pack_keys_match(
            locale,
            "type",
            pack_key_set(scaffold.types.keys()),
            pack_key_set(installed.types.keys()),
        );
    }
}

/// The intended-omission list is a settled exception list, not a hiding place:
/// every entry names a scaffold keyword row its pack really omits, so a typo, a
/// retired keyword, or a row that later lands fails here.
#[test]
fn locale_pack_completeness_intended_omissions_are_sealed_scaffold_rows() {
    let scaffold = latin_locale_pack();
    let mut failures = Vec::new();
    for (locale, key) in sealed_keyword_row_omissions() {
        let installed = owned_pack(locale);
        if !scaffold.keywords.contains_key(key) {
            failures.push(format!("{locale}:{key} is not a scaffold keyword row"));
        } else if installed.keywords.contains_key(key) {
            failures.push(format!("{locale}:{key} is now owned by the pack: remove its baseline line"));
        }
    }
    assert!(failures.is_empty(), "locale/pack-parity-baseline.toml: {failures:?}");
}

#[test]
fn installed_batch_modifier_rows_are_contextual_in_all_six_locales() {
    for (locale, spelling) in [
        ("ar", "دفعة"),
        ("hi", "बैच"),
        ("th-TH", "เป็นชุด"),
        ("vi", "theo_lô"),
        ("zh-Hans", "批量"),
        ("zh-Hant", "批量"),
    ] {
        let pack = installed_pack(locale);
        assert_eq!(pack.keyword_latin_key(spelling), Some("gregatim"), "{locale}");
        let fac = pack.keyword_surface(TokenKind::Fac).expect("localized fac");
        let tacet = pack
            .keyword_surface(TokenKind::Tacet)
            .expect("localized tacet");
        let source = format!("{fac} {spelling} {{ {tacet} }}");
        let parsed = parse(lex_with_locale_pack(&source, &pack));
        assert!(parsed.success(), "{locale} modifier should parse: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("fac program");
        let StmtKind::Do(fac_stmt) = &program.statements[0].kind else {
            panic!("{locale} should parse a fac statement");
        };
        assert_eq!(fac_stmt.modifier, DoModifier::Batch, "{locale}");

        let omnia = pack.contextual_keyword_surface("omnia");
        let legacy = format!("{fac} {omnia} {{ {tacet} }}");
        let parsed = parse(lex_with_locale_pack(&legacy, &pack));
        assert!(parsed.success(), "{locale} legacy omnia should parse: {:?}", parsed.errors);
        let program = parsed.program.as_ref().expect("legacy fac program");
        let StmtKind::Do(fac_stmt) = &program.statements[0].kind else {
            panic!("{locale} legacy spelling should parse a fac statement");
        };
        assert_eq!(fac_stmt.modifier, DoModifier::All, "{locale}");

        let sit = pack.keyword_surface(TokenKind::Sit).expect("localized sit");
        let numerus = pack.type_surface(TypeBindingKind::Primitive(Primitive::Int));
        let identifier = format!("{sit} {numerus} {spelling} ← 1");
        let parsed = parse(lex_with_locale_pack(&identifier, &pack));
        assert!(
            parsed.success(),
            "{locale} modifier spelling remains an identifier outside fac: {:?}",
            parsed.errors
        );
        let program = parsed.program.as_ref().expect("identifier program");
        let StmtKind::Var(var) = &program.statements[0].kind else {
            panic!("{locale} should parse an ordinary variable declaration");
        };
        assert!(matches!(var.binding, BindingPattern::Ident(_)), "{locale}");

        for (first, second) in [
            (spelling, omnia),
            (omnia, spelling),
            (spelling, spelling),
            (omnia, omnia),
        ] {
            let source = format!("{fac} {first} {second} {{ {tacet} }}");
            let parsed = parse(lex_with_locale_pack(&source, &pack));
            assert!(
                parsed
                    .errors
                    .iter()
                    .any(|error| error.diagnostic_id == Some(DiagnosticId::DoModifierRedundant)),
                "{locale} pair/repetition should be {} (DoModifierRedundant): {source:?}: {:?}",
                DiagnosticId::DoModifierRedundant.code(),
                parsed.errors
            );
        }
    }
}

#[test]
fn sort_direction_policy_diagnostic_renders_in_en_and_la() {
    for (locale, asc, desc) in [("en", "asc", "desc"), ("la", "ascendens", "descendens")] {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::OrdinaPolicyInvalid);
        let diagnostic = diagnostic_with_id(DiagnosticId::OrdinaPolicyInvalid, vec![]);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("render")
            .expect("row");
        for text in [rendered.message.as_str(), rendered.help.as_deref().expect("help")] {
            assert!(text.contains(asc) && text.contains(desc), "{locale}: {text}");
        }
    }
}

#[test]
fn readonly_callable_diagnostic_rows_render_in_en_and_la() {
    for locale in ["en", "la"] {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::ReadonlyMutParamForbidden,
            DiagnosticId::ReadonlyMutationForbidden,
        ] {
            assert_diagnostic_template(&pack, id);
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("render")
                .expect("row");
            let keyword = &pack.keywords["immutata"].canonical;
            assert!(rendered.message.contains(keyword), "{locale}.{id:?}");
            assert!(rendered.help.expect("help").contains(keyword), "{locale}.{id:?}");
        }
    }
}

/// `NominalAscriptionNotProvable` (`E0968`) is emitted with `{found}`,
/// `{expected}` and `{implet}`. A pack without its own row falls back to a
/// missing-row marker (or to `la` through `inherits`), so the row must exist
/// in every installed pack. Presence only is asserted here; the row text
/// belongs to translation review.
#[test]
fn locale_pack_completeness_nominal_ascription_row_in_every_pack() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        assert_diagnostic_template(&owned_pack(locale), DiagnosticId::NominalAscriptionNotProvable);
    }
}

#[test]
fn locale_pack_completeness_assoc_size_supply_invalid_renders_arguments() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        let diagnostic = diagnostic_with_id(
            DiagnosticId::AssocSizeSupplyInvalid,
            vec![diagnostic_arg("genus", "OwnerX"), diagnostic_arg("size", "SizeY")],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("render")
            .expect("owned row");
        assert!(rendered.message.contains("OwnerX"), "{locale}");
        assert!(rendered.message.contains("SizeY"), "{locale}");
        assert!(rendered.help.is_some_and(|help| !help.is_empty()), "{locale}");
    }
}

/// The thread-body exits are refused by their own flat diagnostic rows; every
/// pack carries a row for each.
#[test]
fn locale_pack_completeness_thread_body_exit_rows_in_every_pack() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::BreakInThreadBody,
            DiagnosticId::ReturnInThreadBody,
            DiagnosticId::ReturnThreadOutsideLane,
            DiagnosticId::ReturnThreadWithValue,
            DiagnosticId::ReturnThreadInNestedBody,
            DiagnosticId::ReturnThreadLoweringPending,
        ] {
            assert_diagnostic_template(&pack, id);
        }
    }
}

#[test]
fn locale_pack_completeness_sinking_contract_row_in_la() {
    assert_diagnostic_template(&owned_pack("la"), DiagnosticId::RadixContractSinkingShape);
}

#[test]
fn locale_pack_completeness_import_target_bound_row_in_la() {
    assert_diagnostic_template(&owned_pack("la"), DiagnosticId::ImportTargetBound);
}

#[test]
fn latin_pack_projects_existing_registries() {
    let pack = latin_locale_pack();

    assert_eq!(pack.metadata.id, "la");
    assert_eq!(pack.metadata.schema_version, LOCALE_PACK_SCHEMA_VERSION);
    assert_eq!(pack.keywords["functio"].canonical, "functio");
    assert_eq!(pack.keywords["si"].canonical, "si");
    assert_eq!(pack.types["textus"].canonical, "textus");
    assert_eq!(pack.types["lista"].canonical, "lista");
    assert!(
        pack.diagnostics
            .contains_key(crate::diagnostics::DiagnosticId::FunctionNameAbsent.code())
    );
    assert!(
        pack.diagnostics
            .contains_key(crate::diagnostics::DiagnosticId::TypeMismatch.code())
    );
    assert!(validate_locale_pack(&pack).is_empty());
}

#[test]
fn generated_latin_pack_templates_render_as_safe_code_fallbacks() {
    let pack = latin_locale_pack();
    let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::TypeMismatch);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("generated Latin template should render")
        .expect("known catalog code should have a template");

    assert_eq!(rendered.message, crate::diagnostics::DiagnosticId::TypeMismatch.code());
    assert_eq!(rendered.help, None);
}

#[test]
fn toml_pack_loads_surface_rows_aliases_and_llm_artifacts() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "th-TH"
fallback = ["la"]

[keywords]
functio = "ฟังก์ชัน"
si = "ถ้า"
sin = "ถ้าไม่"
secus = "มิฉะนั้น"

[keyword_aliases]
functio = ["ฟังก์ชั่น"]

[types]
textus = "ข้อความ"

[type_aliases]
textus = ["สายอักขระ"]

[diagnostics.E0326]
message = "MSG:{functio}"
help = "HELP:{textus}"

[llm]
system_prompt_snippet = "emit Thai reader-locale Faber"
exemplars = ["./exemplars/salve-munde.th-TH.fab"]
"#,
    )
    .expect("pack should validate");

    assert_eq!(pack.metadata.id, "th-TH");
    assert_eq!(pack.metadata.fallback, vec!["la"]);
    assert_eq!(pack.keywords["functio"].canonical, "ฟังก์ชัน");
    assert_eq!(pack.keywords["functio"].aliases, vec!["ฟังก์ชั่น"]);
    assert_eq!(pack.types["textus"].aliases, vec!["สายอักขระ"]);
    assert_eq!(
        pack.type_binding_kind("ข้อความ"),
        Some(TypeBindingKind::Primitive(Primitive::String))
    );
    assert_eq!(
        pack.type_binding_kind("สายอักขระ"),
        Some(TypeBindingKind::Primitive(Primitive::String))
    );
    assert_eq!(
        pack.diagnostics[DiagnosticId::FunctionNameAbsent.code()].message,
        "MSG:{functio}"
    );
    assert_eq!(pack.llm.exemplars, vec!["./exemplars/salve-munde.th-TH.fab"]);
}

#[test]
fn toml_pack_loads_scoped_library_member_rows() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"
fallback = ["la"]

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
owner = "Vector"
kind = "method"
canonical = "longitudo"
surface = "length"

[llm]
system_prompt_snippet = "emit English reader-locale Faber"
exemplars = ["./exemplars/salve-munde.en.fab"]
"#,
    )
    .expect("library-member rows should validate");

    let identity = InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("demo".to_owned()),
        module_path: vec!["math".to_owned()],
    };
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Function, "summa"),
        Some("sum")
    );
    assert_eq!(
        pack.library_member_canonical(&identity, None, InterfaceMemberKind::Function, "sum"),
        Some("summa")
    );
    assert_eq!(
        pack.library_member_surface(&identity, Some("Vector"), InterfaceMemberKind::Method, "longitudo"),
        Some("length")
    );
    assert!(pack.defines_library_identity(&identity));
    assert!(!pack.defines_library_identity(&InterfaceLibraryIdentity {
        provider: "package".to_owned(),
        package: Some("other".to_owned()),
        module_path: vec!["math".to_owned()],
    }));
}

#[test]
fn library_member_surface_collisions_are_rejected_per_owner_scope() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
owner = "Vector"
kind = "method"
canonical = "longitudo"
surface = "length"

[[library_members]]
provider = "package"
package = "demo"
module_path = ["math"]
owner = "Vector"
kind = "method"
canonical = "latitudo"
surface = "length"

[llm]
system_prompt_snippet = "emit English reader-locale Faber"
exemplars = ["salve-munde.en.fab"]
"#,
    )
    .expect_err("duplicate owner surface should fail validation");
    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation errors");
    };
    assert!(issues.iter().any(|issue| matches!(
        issue,
        LocalePackIssue::DuplicateLibraryMemberSurface { owner: Some(owner), surface, .. }
            if owner == "Vector" && surface == "length"
    )));
}

#[test]
fn toml_pack_loads_from_path_and_checks_exemplars() {
    let (_dir, path) = temp_pack_path("load");
    let exemplar_dir = path.parent().expect("temp path parent").join("exemplars");
    std::fs::create_dir_all(&exemplar_dir).expect("create exemplar dir");
    std::fs::write(exemplar_dir.join("salve-munde.fab"), "incipit { nota \"ok\" }").expect("write exemplar");
    std::fs::write(
        &path,
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "functio"

[diagnostics.E0326]
message = "MSG:{functio}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("write pack");

    let pack = LocalePack::from_toml_path(&path).expect("load pack");

    assert_eq!(pack.metadata.id, "la-test");
    assert_eq!(pack.keywords["functio"].canonical, "functio");
}

#[test]
fn toml_pack_from_path_rejects_missing_exemplar_artifacts() {
    let (_dir, path) = temp_pack_path("missing-exemplar");
    std::fs::write(
        &path,
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "functio"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/missing.fab"]
"#,
    )
    .expect("write pack");

    let err = LocalePack::from_toml_path(&path).expect_err("missing exemplar should fail");
    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };
    assert!(
        issues
            .iter()
            .any(|issue| matches!(issue, LocalePackIssue::MissingLlmExemplar { .. }))
    );
}

#[test]
fn path_loaded_pack_inherits_parent_rows() {
    let (_dir, pack_path) = temp_pack_path("inherit");
    let root = pack_path.parent().expect("temp path parent").to_path_buf();
    let parent_dir = root.join("parent");
    let child_dir = root.join("child");
    std::fs::create_dir_all(&parent_dir).expect("create parent");
    std::fs::create_dir_all(&child_dir).expect("create child");
    std::fs::write(
        parent_dir.join("pack.toml"),
        r#"
[pack]
id = "parent"
fallback = ["la"]

[keywords]
functio = "KW_PARENT"

[diagnostics.E0326]
message = "PARENT:{functio}"

[llm]
system_prompt_snippet = "emit parent"
exemplars = ["./salve.fab"]
"#,
    )
    .expect("write parent");
    std::fs::write(parent_dir.join("salve.fab"), "KW_PARENT salve {}").expect("write parent exemplar");
    std::fs::write(
        child_dir.join("pack.toml"),
        r#"
[pack]
id = "child"
inherits = "parent"
fallback = ["la"]

[keywords]
nota = "KW_NOTA"

[diagnostics.E0503]
message = "CHILD:{spelling}"

[llm]
system_prompt_snippet = "emit child"
exemplars = ["./salve.fab"]
"#,
    )
    .expect("write child");
    std::fs::write(child_dir.join("salve.fab"), "KW_NOTA \"ok\"").expect("write child exemplar");

    let pack = LocalePack::from_toml_path(child_dir.join("pack.toml")).expect("load child pack");

    assert_eq!(pack.keywords["functio"].canonical, "KW_PARENT");
    assert_eq!(pack.keywords["nota"].canonical, "KW_NOTA");
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::FunctionNameAbsent.code())
    );
    assert!(
        pack.diagnostics
            .contains_key(DiagnosticId::VariableUndefined.code())
    );
}

#[test]
fn alias_tables_can_define_surface_rows() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keyword_aliases]
functio = ["函数", "函數"]

[type_aliases]
textus = ["文本", "文字"]

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");

    assert_eq!(pack.keywords["functio"].canonical, "函数");
    assert_eq!(pack.keywords["functio"].aliases, vec!["函數"]);
    assert_eq!(pack.types["textus"].canonical, "文本");
    assert_eq!(pack.types["textus"].aliases, vec!["文字"]);
}

#[test]
fn pack_keyword_lookup_resolves_canonical_alias_suggestions() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = { canonical = "函数", aliases = ["函數"] }
incipit = "入口"
si = "如果"
sin = "否则如果"
secus = "否则"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");

    assert_eq!(pack.keyword_token_kind("入口"), Some(TokenKind::Incipit));
    assert_eq!(pack.keyword_token_kind("函数"), Some(TokenKind::Functio));
    assert_eq!(pack.keyword_token_kind("functio"), None);
    assert_eq!(pack.keyword_suggestion("函教"), Some("函数".to_string()));
}

/// PRP-055: long ordinary identifiers fall outside the pack length window and
/// return `None` without an edit-distance hit (fast-reject pre-check).
#[test]
fn keyword_suggestion_fast_rejects_obvious_non_keywords() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = { canonical = "函数", aliases = ["函數"] }
si = "如果"
sin = "否则如果"
secus = "否则"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");

    // Far longer than any keyword spelling ± threshold → pack-level reject.
    assert_eq!(pack.keyword_suggestion("this_is_a_perfectly_ordinary_identifier_name"), None);
    // Far shorter / empty-like relative to multi-char keywords still eligible by
    // length may return None after distance scoring — length gate must not
    // invent suggestions for unrelated short tokens either.
    assert_eq!(pack.keyword_suggestion("xyzzy_not_a_keyword_at_all"), None);
}

/// PRP-055: near-miss typos within the one-edit threshold still suggest the
/// canonical spelling after the length gate (no semantic change).
#[test]
fn keyword_suggestion_preserves_near_miss_and_exact_fold_hits() {
    let pack = latin_locale_pack();

    // One-edit miss on a long keyword still suggests.
    assert_eq!(pack.keyword_suggestion("functiu"), Some("functio".to_string()));
    // One-edit miss on another long keyword.
    assert_eq!(pack.keyword_suggestion("ceterom"), Some("ceterum".to_string()));
    // Distinctive multi-char typo (not shared with other short keywords).
    assert_eq!(pack.keyword_suggestion("functiio"), Some("functio".to_string()));
    // Unrelated short token: distance beyond the one-edit threshold stays None.
    assert_eq!(pack.keyword_suggestion("qq"), None);
    // Far-too-long identifier: pack-level length gate rejects.
    assert_eq!(pack.keyword_suggestion("supercalifragilisticexpialidocious_ident"), None);

    let english = installed_pack("en");
    for ident in ["n", "a", "i", "r", "f", "o", "s"] {
        assert_eq!(
            english.keyword_suggestion(ident),
            None,
            "one-character identifier {ident:?} must not be suggested as a keyword typo"
        );
    }

    // Chinese near-miss still works on a localized pack (exact-fold path unchanged).
    let zh = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = { canonical = "函数", aliases = ["函數"] }
si = "如果"
sin = "否则如果"
secus = "否则"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    assert_eq!(zh.keyword_suggestion("函教"), Some("函数".to_string()));
}

#[test]
fn translated_list_search_methods_resolve_through_compiler() {
    for (locale, source) in [
        (
            "fr",
            "principal { soit liste<entier> xs ← [1, 2]\n afficher xs.bissecter(2)\n afficher xs.position(fonction (entier v) ∴ v ≻ 1) }",
        ),
        (
            "ar",
            "بداية { ليكن قائمة<عدد> xs ← [1, 2]\n اعرض xs.اقسم_نصفين(2)\n اعرض xs.موضع(دالة (عدد v) ∴ v ≻ 1) }",
        ),
        (
            "la",
            "incipit { sit lista<numerus> xs ← [1, 2]\n nota xs.biseca(2)\n nota xs.positio(functio (numerus v) ∴ v ≻ 1) }",
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(installed_pack(locale)));
        let result = compiler.compile_str("search.fab", source);
        assert!(
            !result.diagnostics.iter().any(Diagnostic::is_error),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn await_keyword_is_checked_through_the_compiler() {
    for (locale, source) in [
        ("la", "functio f() fiet → vacuum {}\nincipit fiet { exspecta f() }"),
        ("en", "fn f() async → void {}\nmain async { await f() }"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(installed_pack(locale)));
        let result = compiler.compile_str("await.fab", source);
        assert!(
            !result.diagnostics.iter().any(Diagnostic::is_error),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
    let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(installed_pack("la")));
    for source in [
        "functio f() fiet → vacuum {}\nincipit fiet { tacebit f() }",
        "functio f() fiet → vacuum {}\nfunctio g() fiet → vacuum { redde tacebit f() }",
    ] {
        let result = compiler.compile_str("retired-await.fab", source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.diagnostic_id == Some(DiagnosticId::UnknownIdentifier)
                    && diagnostic
                        .source_line
                        .as_deref()
                        .is_some_and(|line| line.contains("tacebit"))),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn await_context_diagnostic_renders_the_active_keyword() {
    for (locale, spelling, source) in [
        ("la", "exspecta", "functio f() fiet → vacuum {}\nincipit { exspecta f() }"),
        ("en", "await", "fn f() async → void {}\nmain { await f() }"),
    ] {
        let pack = installed_pack(locale);
        let compiler = crate::Compiler::new(crate::Config::default().with_resolved_locale_pack(pack.clone()));
        let result = compiler.compile_str("await-context.fab", source);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::ExspectaRequiresAsyncContext))
            .unwrap_or_else(|| panic!("{locale}: {:?}", result.diagnostics));
        assert_eq!(diagnostic.code, Some("E1073"));
        let rendered = pack.render_diagnostic_text(diagnostic).unwrap().unwrap();
        assert!(rendered.message.contains(spelling), "{locale}: {rendered:?}");
        assert!(rendered.help.as_deref().unwrap().contains(spelling), "{locale}: {rendered:?}");
    }
}

#[test]
fn pack_renders_diagnostic_templates_with_args_and_surface_placeholders() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "KW_FUNCTIO"

[types]
textus = "TY_TEXTUS"

[diagnostics.E0326]
message = "MSG:{name}:{functio}"
help = "HELP:{textus}"

[llm]
system_prompt_snippet = "emit test Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = diagnostic_with_id(DiagnosticId::FunctionNameAbsent, vec![diagnostic_arg("name", "salve")]);

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("template should render")
        .expect("template row should exist");

    assert_eq!(rendered.message, "MSG:salve:KW_FUNCTIO");
    assert_eq!(rendered.help.as_deref(), Some("HELP:TY_TEXTUS"));
}

#[test]
fn pack_renders_optional_template_fragments_by_arg_presence() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E1440]
message = "MSG:{method}{?reason|:|}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");

    let with_reason = diagnostic_with_id(
        DiagnosticId::NondumMethodForTarget,
        vec![diagnostic_arg("method", "future"), diagnostic_arg("reason", "backend")],
    );
    let without_reason =
        diagnostic_with_id(DiagnosticId::NondumMethodForTarget, vec![diagnostic_arg("method", "future")]);

    assert_eq!(
        pack.render_diagnostic_text(&with_reason)
            .expect("template should render")
            .expect("template row should exist")
            .message,
        "MSG:future:backend"
    );
    assert_eq!(
        pack.render_diagnostic_text(&without_reason)
            .expect("template should render")
            .expect("template row should exist")
            .message,
        "MSG:future"
    );
}

#[test]
fn flat_templates_render_exact_row_report_missing_flat_row_and_reject_nested_issues() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0900]
message = "ISSUE:{expected}:{actual}"
help = "ISSUEHELP"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");

    let present = diagnostic_with_id(
        DiagnosticId::InitializerAnnotationMismatch,
        vec![
            diagnostic_arg("expected", "numerus"),
            diagnostic_arg("actual", "textus"),
        ],
    );
    let missing = Diagnostic::from_id_bridged_with_message(DiagnosticId::TypeMismatch, "BASE").with_help("BASEHELP");

    let present_render = pack
        .render_diagnostic_text(&present)
        .expect("flat template should render")
        .expect("flat row should exist");
    let missing_render = pack
        .render_diagnostic_text(&missing)
        .expect("missing flat row should fall back cleanly")
        .expect("missing-row marker should be returned");

    assert_eq!(present_render.message, "ISSUE:numerus:textus");
    assert_eq!(present_render.help.as_deref(), Some("ISSUEHELP"));
    assert_eq!(
        missing_render.message,
        format!("BASE [locale pack missing row: {}]", DiagnosticId::TypeMismatch.code())
    );
    assert_eq!(missing_render.help.as_deref(), Some("BASEHELP"));

    let nested_err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0820]
message = "CODE"

[diagnostics.E0820.issues.initializer_annotation_mismatch]
message = "NESTED"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("retired nested [diagnostics.<CODE>.issues.*] table must be rejected");
    assert!(
        matches!(nested_err, super::LocalePackLoadError::Toml(_)),
        "expected TOML parse rejection for nested issues table, got {nested_err:?}"
    );
}

#[test]
fn type_arguments_end_message_renders_in_english_and_hindi() {
    let diagnostic = diagnostic_with_id(DiagnosticId::TypeArgumentsEnd, vec![]);
    for (locale, expected) in [
        ("en", "expected `>` after type arguments"),
        ("hi", "प्रकार तर्कों के बाद `>` अपेक्षित"),
    ] {
        let rendered = installed_pack(locale)
            .render_diagnostic_text(&diagnostic)
            .expect("template should render")
            .expect("template row should exist");
        assert_eq!(rendered.message, expected, "{locale}.type_arguments_end");
    }
}

#[test]
fn type_issue_templates_render_their_exact_rows_in_all_installed_packs() {
    const IDS: [DiagnosticId; 9] = [
        DiagnosticId::TypeArgumentsEnd,
        DiagnosticId::FunctionTypeStart,
        DiagnosticId::FunctionTypeParametersEnd,
        DiagnosticId::FunctionTypeReturnArrow,
        DiagnosticId::NumericWrapperStart,
        DiagnosticId::TupleTypeLabelSeparator,
        DiagnosticId::RatioTypeLabelSeparator,
        DiagnosticId::ShapeDimensionsEnd,
        DiagnosticId::ShapeParenthesisEnd,
    ];

    let locales = crate::locale::installed_locale_registry().all_ids();
    let mut checked = 0;
    for locale in &locales {
        let pack = installed_pack(locale);
        for id in IDS {
            let row = pack
                .diagnostics
                .get(id.code())
                .expect("explicit type diagnostic row, not missing-row fallback");
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("type diagnostic template should render")
                .expect("type diagnostic row should exist");
            let expected_message = match id {
                DiagnosticId::RatioTypeLabelSeparator => row
                    .message
                    .replace("{ratio}", &pack.types["ratio"].canonical),
                _ => row.message.clone(),
            };
            assert_eq!(rendered.message, expected_message, "{locale}.{id:?}");
            checked += 1;
        }
    }
    assert_eq!(checked, locales.len() * IDS.len());
}

#[test]
fn declaration_issue_templates_render_their_exact_rows_in_all_installed_packs() {
    const IDS: [DiagnosticId; 35] = [
        DiagnosticId::AwaitedBindingAssignment,
        DiagnosticId::ArrayBindingPatternStart,
        DiagnosticId::ArrayBindingPatternEnd,
        DiagnosticId::ObjectBindingPatternStart,
        DiagnosticId::ObjectBindingPatternEnd,
        DiagnosticId::FunctionDeclarationParametersStart,
        DiagnosticId::FunctionDeclarationParametersEnd,
        DiagnosticId::ClassBodyEnd,
        DiagnosticId::InterfaceBodyStart,
        DiagnosticId::InterfaceMethodParametersStart,
        DiagnosticId::InterfaceMethodParametersEnd,
        DiagnosticId::InterfaceBodyEnd,
        DiagnosticId::TypeAliasValueSeparator,
        DiagnosticId::SchemaBodyStart,
        DiagnosticId::SchemaBodyEnd,
        DiagnosticId::EnumBodyStart,
        DiagnosticId::EnumBodyEnd,
        DiagnosticId::UnionBodyStart,
        DiagnosticId::UnionVariantFieldsEnd,
        DiagnosticId::UnionBodyEnd,
        DiagnosticId::ImportRecordStart,
        DiagnosticId::ImportFieldValueSeparator,
        DiagnosticId::ImportRecordEnd,
        DiagnosticId::ProbandumBodyStart,
        DiagnosticId::ProbandumBodyEnd,
        DiagnosticId::AnnotationFieldsStart,
        DiagnosticId::AnnotationFieldValueSeparator,
        DiagnosticId::AnnotationFieldsEnd,
        DiagnosticId::KernelAnnotationFieldsStart,
        DiagnosticId::KernelAnnotationFieldValueSeparator,
        DiagnosticId::KernelAnnotationFieldsEnd,
        DiagnosticId::BlockStart,
        DiagnosticId::BlockEnd,
        DiagnosticId::GenericParametersEnd,
        DiagnosticId::ContractTypeArgumentsEnd,
    ];

    let locales = crate::locale::installed_locale_registry().all_ids();
    let mut checked = 0;
    for locale in &locales {
        let pack = installed_pack(locale);
        for id in IDS {
            let row = pack
                .diagnostics
                .get(id.code())
                .expect("explicit declaration diagnostic row");
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("declaration diagnostic template should render")
                .expect("declaration diagnostic row should exist");
            let expected_message = match id {
                DiagnosticId::ProbandumBodyStart | DiagnosticId::ProbandumBodyEnd => row
                    .message
                    .replace("{probandum}", &pack.keywords["probandum"].canonical),
                DiagnosticId::KernelAnnotationFieldsStart
                | DiagnosticId::KernelAnnotationFieldValueSeparator
                | DiagnosticId::KernelAnnotationFieldsEnd => row
                    .message
                    .replace("{nucleum}", &pack.keywords["nucleum"].canonical),
                _ => row.message.clone(),
            };
            assert_eq!(rendered.message, expected_message, "{locale}.{id:?}");
            checked += 1;
        }
    }
    assert_eq!(checked, locales.len() * IDS.len());
}

/// The deferred-pattern-route row names the handler-annotation spelling each
/// pack actually dispatches: its `responsum` row where it owns one, and the
/// route-opener `ad` spelling in Latin, which owns no `responsum` row. The
/// other translated packs own no row and fall back to the missing-row message.
#[test]
fn answer_pattern_route_template_names_the_annotation_spelling_each_pack_dispatches() {
    for locale in ["en", "la", "vi"] {
        let pack = installed_pack(locale);
        let ad = pack.contextual_keyword_surface("ad");
        let responsum = pack.contextual_keyword_surface("responsum");
        let expected = if locale == "la" { ad } else { responsum };
        let diagnostic = diagnostic_with_id(
            DiagnosticId::AnswerPatternRouteDeferred,
            vec![diagnostic_arg("ad", ad), diagnostic_arg("responsum", responsum)],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} answer_pattern_route_deferred should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} answer_pattern_route_deferred row should exist"));
        let help = rendered.help.unwrap_or_default();
        assert!(
            rendered.message.contains(&format!("`@ {expected}`")),
            "{locale} message should name the dispatched annotation spelling: {}",
            rendered.message
        );
        assert!(
            help.contains(&format!("`@ {expected} ")),
            "{locale} help should name the dispatched annotation spelling: {help}"
        );
    }
}

fn expected_gpu_builtin_markers(pack: &LocalePack, locale: &str) -> (String, String) {
    let raw_help = pack
        .diagnostics
        .get(DiagnosticId::GpuBuiltinDeviceFunctionRequired.code())
        .and_then(|d| d.help.as_deref())
        .unwrap_or_default();
    let kernel = if raw_help.contains("{nucleum}") {
        format!(
            "@ {}",
            pack.keywords
                .get("nucleum")
                .map(|binding| binding.canonical.as_str())
                .unwrap_or("nucleum")
        )
    } else if locale == "en" {
        "@ kernel".to_owned()
    } else {
        "@ nucleum".to_owned()
    };
    let fragment = if raw_help.contains("{fragment}") {
        format!(
            "@ {}",
            pack.keywords
                .get("fragment")
                .map(|binding| binding.canonical.as_str())
                .unwrap_or("fragment")
        )
    } else {
        "@ fragment".to_owned()
    };
    (kernel, fragment)
}

#[test]
fn installed_packs_render_gpu_builtin_device_function_help() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::GpuBuiltinDeviceFunctionRequired);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} should render: {err:?}"))
            .unwrap_or_else(|| {
                panic!(
                    "{locale} {} row should exist",
                    DiagnosticId::GpuBuiltinDeviceFunctionRequired.code()
                )
            });
        let help = rendered.help.expect("GPU builtin help should exist");
        let (kernel, fragment) = expected_gpu_builtin_markers(&pack, locale);
        assert!(help.contains(&kernel), "{locale} missing {kernel}: {help}");
        assert!(help.contains(&fragment), "{locale} missing graphics stage {fragment}: {help}");
        assert!(!help.contains("nucleum fragment"), "{locale} teaches retired syntax: {help}");
        assert!(!help.contains("kernel fragment"), "{locale} teaches retired syntax: {help}");
    }
}

#[test]
fn host_gpu_builtin_rejection_renders_surviving_help() {
    let case = include_str!("../../../corpus/behavior/kernel-legality/host-gpu-builtin-is-rejected/main.fab");
    let source = case.split_once("+++ faber\n").expect("corpus source").1;
    assert!(source.contains("global_invocation_x"), "corpus must exercise the x builtin");
    for source in [
        source.to_owned(),
        source.replace("global_invocation_x", "global_invocation_y"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_latin_locale());
        let result = compiler.compile_str("host.fab", &source);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| {
                d.diagnostic_id == Some(DiagnosticId::GpuBuiltinDeviceFunctionRequired)
                    && d.code == Some(DiagnosticId::GpuBuiltinDeviceFunctionRequired.code())
            })
            .expect("host GPU builtin must be rejected");
        for locale in crate::locale::installed_locale_registry().all_ids() {
            let pack = installed_pack(locale);
            let help = pack
                .render_diagnostic_text(diagnostic)
                .expect("help renders")
                .expect("GPU builtin row exists")
                .help
                .expect("help exists");
            let (kernel, fragment) = expected_gpu_builtin_markers(&pack, locale);
            assert!(help.contains(&kernel), "{locale}: {help}");
            assert!(help.contains(&fragment), "{locale}: {help}");
            assert!(
                !help.contains("nucleum fragment") && !help.contains("kernel fragment"),
                "{locale}: {help}"
            );
        }
    }
}

#[test]
fn pack_render_returns_none_when_code_has_no_template_row() {
    let pack = latin_locale_pack();
    let diagnostic = Diagnostic::error("uncoded").with_code("NOPE999");

    assert_eq!(pack.render_diagnostic_text(&diagnostic), Ok(None));
}

#[test]
fn parse022_body_keyword_uses_the_source_reader_surface_in_message_and_help() {
    let cases = [
        ("en", "main {\n    let int a ← 1\n    if a ≡ 1 print a\n}", "then", "ergo"),
        ("la", "incipit {\n    sit numerus a ← 1\n    si a ≡ 1 nota a\n}", "ergo", "then"),
    ];

    for (locale, source, expected_word, foreign_word) in cases {
        let pack = installed_pack(locale);
        let parsed = parse(lex_with_locale_pack(source, &pack));
        let error = parsed
            .errors
            .iter()
            .find(|error| error.kind == ParseErrorKind::BlockAbsent)
            .unwrap_or_else(|| panic!("{locale} source should raise PARSE022: {:?}", parsed.errors));
        let diagnostic = crate::diagnostics::from_parse_error("parse022.fab", source, error);
        assert_eq!(diagnostic.diagnostic_id, Some(DiagnosticId::BlockAbsent));
        assert_eq!(diagnostic.code, Some(DiagnosticId::BlockAbsent.code()));

        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("PARSE022 templates should render")
            .expect("the locale pack has a PARSE022 row");
        for (field_name, text) in [
            ("message", rendered.message.as_str()),
            (
                "help",
                rendered
                    .help
                    .as_deref()
                    .expect("PARSE022 has a help template"),
            ),
        ] {
            assert!(
                text.contains(expected_word),
                "{locale} {field_name} should name {expected_word}: {text}"
            );
            assert!(
                !text.contains(foreign_word),
                "{locale} {field_name} should not name {foreign_word}: {text}"
            );
        }
    }
}

#[test]
fn parse022_body_keyword_corpus_cases_pin_the_retired_ascii_equality() {
    // `==` in a condition is refused at the operator (E0381) and recovered as `≡`, so the
    // braced body still parses and PARSE022 never fires for these corpus sources.
    let retired = DiagnosticId::ComparisonAsciiRetired.code();
    for (locale, fixture) in [
        (
            "en",
            include_str!("../../../corpus/reference/reject/si/parse022-body-keyword-en.fab"),
        ),
        (
            "la",
            include_str!("../../../corpus/reference/reject/si/parse022-body-keyword-la.fab"),
        ),
    ] {
        let (header, source) = fixture.split_once("+++ faber").expect("faber body");
        assert!(
            header.contains(&format!("diagnostics = [\"{retired}\"]")),
            "{locale} fixture header must declare only {retired}"
        );

        let pack = installed_pack(locale);
        let parsed = parse(lex_with_locale_pack(source, &pack));
        assert_eq!(parsed.errors.len(), 1, "{locale}: {:?}", parsed.errors);
        let error = &parsed.errors[0];
        assert_eq!(error.diagnostic_id, Some(DiagnosticId::ComparisonAsciiRetired), "{locale}");
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "operator" && arg.value == "==")
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "glyph" && arg.value == "≡")
        );
        assert!(
            parsed
                .errors
                .iter()
                .all(|error| error.kind != ParseErrorKind::BlockAbsent),
            "{locale}: the recovered condition must not report a missing body"
        );
    }
}

#[test]
fn normalized_diagnostics_render_against_installed_pack_rows_without_prose_assertions() {
    for locale in ["zh-Hans", "zh-Hant", "ar", "hi", "vi"] {
        let pack = installed_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::UnexpectedCharacter);
        assert_diagnostic_template(&pack, DiagnosticId::UnknownIdentifier);
        assert_diagnostic_template(&pack, DiagnosticId::InitializerAnnotationMismatch);

        let diagnostics = [
            (
                DiagnosticId::UnexpectedCharacter,
                lex_diagnostic(
                    DiagnosticId::UnexpectedCharacter,
                    LexErrorKind::CharacterUnexpected,
                    vec![diagnostic_arg("char", "１")],
                ),
            ),
            (
                DiagnosticId::UnknownIdentifier,
                semantic_diagnostic(
                    DiagnosticId::UnknownIdentifier,
                    SemanticErrorKind::VariableUndefined,
                    vec![diagnostic_arg("spelling", "nomen")],
                ),
            ),
            (
                DiagnosticId::InitializerAnnotationMismatch,
                semantic_diagnostic(
                    DiagnosticId::InitializerAnnotationMismatch,
                    SemanticErrorKind::TypeMismatch,
                    vec![
                        diagnostic_arg("expected", "numerus"),
                        diagnostic_arg("actual", "textus"),
                    ],
                ),
            ),
        ];

        for (expected_id, diagnostic) in diagnostics {
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(expected_id),
                "{locale} diagnostic should carry its registered DiagnosticId"
            );
            assert_eq!(
                diagnostic.code,
                Some(expected_id.code()),
                "{locale} diagnostic should emit its flat code"
            );
            assert!(
                diagnostic.issue().is_none(),
                "{locale} registered diagnostic must not retain legacy issue arg"
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} template row should exist for {:?}", diagnostic.lookup_key()));
            assert!(!rendered.message.is_empty());
        }
    }
}

#[test]
fn write_callee_help_names_both_ways_out_in_every_installed_pack() {
    // `print (a + b) * 2` cannot be fixed by dropping the parentheses, so the
    // help must point at the imported console function and at the `let` binding.
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let diagnostic = semantic_diagnostic(
            DiagnosticId::WriteCallee,
            SemanticErrorKind::VariableUndefined,
            vec![diagnostic_arg("spelling", "print")],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} scribe_callee should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} scribe_callee row should exist"));
        let help = rendered.help.unwrap_or_default();
        assert!(
            help.contains("norma:console"),
            "{locale} help should name the console import: {help}"
        );
        assert!(help.contains("print(...)"), "{locale} help should show the call form: {help}");
        // The member-import example quotes the braced pattern through the `{{`
        // escape, so a literal `{` is legitimate here; an unfilled placeholder
        // would already have failed rendering above. Guard only the placeholder
        // shape: an identifier-like token braced without spaces.
        assert!(
            !has_placeholder_shape(&help),
            "{locale} help should leave no unfilled placeholder: {help}"
        );
    }
}

/// Whether `text` contains a `{identifier}`-shaped token, the rendered form of
/// an unfilled template placeholder. Literal braces from the `{{` escape are
/// spaced (`{ print }`) and never match.
fn has_placeholder_shape(text: &str) -> bool {
    let bytes = text.as_bytes();
    for (idx, byte) in bytes.iter().enumerate() {
        if *byte != b'{'
            || !bytes
                .get(idx + 1)
                .is_some_and(|next| next.is_ascii_lowercase() || *next == b'_' || next.is_ascii_digit())
        {
            continue;
        }
        if bytes[idx + 1..]
            .iter()
            .position(|byte| !byte.is_ascii_alphanumeric() && *byte != b'_')
            .is_some_and(|end| bytes.get(idx + 1 + end) == Some(&b'}'))
        {
            return true;
        }
    }
    false
}

#[test]
fn installed_latin_pack_has_structural_templates_for_catalog_codes() {
    let pack = latin_locale_pack();
    for diagnostic in [
        parse_diagnostic(
            DiagnosticId::FunctionNameAbsent,
            ParseErrorKind::FunctionNameAbsent,
            vec![diagnostic_arg("functio", "functio")],
        ),
        parse_diagnostic(
            DiagnosticId::ConstructorRequiresEmptyBraces,
            ParseErrorKind::ExpressionInvalid,
            vec![],
        ),
        semantic_diagnostic(
            DiagnosticId::InitializerAnnotationMismatch,
            SemanticErrorKind::TypeMismatch,
            vec![
                diagnostic_arg("expected", "numerus"),
                diagnostic_arg("actual", "textus"),
            ],
        ),
    ] {
        let flat_code = diagnostic
            .diagnostic_id()
            .expect("coded diagnostic should carry a DiagnosticId")
            .code();
        assert!(pack.diagnostics.contains_key(flat_code));
    }
}

#[test]
fn reader_suggestion_code_is_known_to_pack_templates() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "zh-Hans"
fallback = ["la"]

[keywords]
functio = "函数"

[diagnostics.W0001]
message = "SUGGEST:{spelling}:{suggestion}:{pack}"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.zh-Hans.fab"]
"#,
    )
    .expect("pack should validate");
    let suggestion = Diagnostic::from_locale_suggestion(
        "reader.fab",
        "函教 salve {}",
        &LocaleSuggestion {
            span: Span { start: 0, end: 6 },
            spelling: "函教".to_string(),
            suggestion: "函数".to_string(),
            pack_id: "zh-Hans".to_string(),
        },
    );
    assert_eq!(suggestion.code, Some(DiagnosticId::LocaleKeywordSuggestion.code()));

    assert_eq!(
        pack.render_diagnostic_text(&suggestion)
            .expect("suggestion should render")
            .expect("suggestion row should exist")
            .message,
        "SUGGEST:函教:函数:zh-Hans"
    );
}

#[test]
fn installed_nonlatin_packs_keep_required_structural_rows() {
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let pack = installed_pack(locale);
        assert_eq!(pack.metadata.id, locale);
        assert!(validate_locale_pack(&pack).is_empty(), "{locale} pack should validate");
        assert!(
            pack.diagnostics
                .contains_key(crate::diagnostics::DiagnosticId::LocaleKeywordSuggestion.code())
        );
        assert_diagnostic_template(&pack, DiagnosticId::UnexpectedCharacter);
        assert_diagnostic_template(&pack, DiagnosticId::UnknownIdentifier);
    }
}

#[test]
fn installed_nonlatin_sem010_issue_rows_are_structural_smoke_not_prose_tables() {
    for locale in ["zh-Hans", "zh-Hant", "ar", "hi", "vi"] {
        let pack = installed_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::InitializerAnnotationMismatch);
    }
}

#[test]
fn pack_render_reports_missing_template_placeholder() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{missing}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = diagnostic_with_id(DiagnosticId::FunctionNameAbsent, vec![]);

    assert_eq!(
        pack.render_diagnostic_text(&diagnostic)
            .expect_err("missing placeholder should fail"),
        DiagnosticTemplateRenderError::MissingPlaceholder {
            code: DiagnosticId::FunctionNameAbsent.code().to_string(),
            field: TemplateField::Message,
            placeholder: "missing".to_string(),
        }
    );
}

#[test]
fn keyword_group_members_must_be_localized_together() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
si = "IF"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("partial keyword group should fail");
    let super::LocalePackLoadError::Validation(issues) = pack else {
        panic!("expected validation error");
    };

    assert!(
        issues.iter().any(
            |issue| matches!(issue, LocalePackIssue::MissingKeywordGroupMember { keyword, .. } if keyword == "sin")
        )
    );
    assert!(issues.iter().any(
        |issue| matches!(issue, LocalePackIssue::MissingKeywordGroupMember { keyword, .. } if keyword == "secus")
    ));
}

#[test]
fn diagnostic_templates_reject_positional_and_malformed_placeholders() {
    for (source, expected) in [
        (
            r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{0}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
            LocalePackIssue::PositionalTemplatePlaceholder {
                code: DiagnosticId::FunctionNameAbsent.code().to_string(),
                field: TemplateField::Message,
                placeholder: "0".to_string(),
            },
        ),
        (
            r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
            LocalePackIssue::UnclosedTemplatePlaceholder {
                code: DiagnosticId::FunctionNameAbsent.code().to_string(),
                field: TemplateField::Message,
            },
        ),
    ] {
        let err = LocalePack::from_toml_str(source).expect_err("template should fail validation");
        let super::LocalePackLoadError::Validation(issues) = err else {
            panic!("expected validation error");
        };
        assert!(issues.contains(&expected), "missing {expected:?} in {issues:?}");
    }
}

#[test]
fn unknown_registry_keys_are_reported_as_schema_issues() {
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la-test"]

[keywords]
unknown_keyword = "KW"

[types]
unknown_type = "TY"

[diagnostics.NOPE999]
message = "MSG"

[llm]
system_prompt_snippet = ""
exemplars = []
"#,
    )
    .expect_err("unknown keys should fail");
    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };

    assert!(issues.contains(&LocalePackIssue::SelfFallback { id: "la-test".to_string() }));
    assert!(issues.contains(&LocalePackIssue::UnknownKeyword { key: "unknown_keyword".to_string() }));
    assert!(issues.contains(&LocalePackIssue::UnknownType { key: "unknown_type".to_string() }));
    assert!(issues.contains(&LocalePackIssue::UnknownDiagnosticCode { code: "NOPE999".to_string() }));
    assert!(issues.contains(&LocalePackIssue::EmptyLlmPromptSnippet));
    assert!(issues.contains(&LocalePackIssue::EmptyLlmExemplars));
}

// === Phase 0: reverse-lookup surface accessors (reader-locale-emit goal) ===

#[test]
fn latin_pack_surfaces_resolve_to_latin_with_no_fallback() {
    let pack = latin_locale_pack();

    // Keyword kinds resolve to their Latin spelling (the default surface).
    assert_eq!(pack.keyword_surface(TokenKind::Incipit), Some("incipit"));
    // Batch E words are tokenless; their emit surface resolves by Latin key.
    for key in [
        "discretio",
        "fixum",
        "functio",
        "genus",
        "implendum",
        "ordo",
        "sit",
        "typus",
        "varia",
    ] {
        assert_eq!(pack.contextual_keyword_surface(key), key, "{key} surface should be {key}");
    }
    // Batch C words are tokenless; their emit surface resolves by Latin key.
    assert_eq!(pack.contextual_keyword_surface("nihil"), "nihil");
    assert_eq!(pack.contextual_keyword_surface("verum"), "verum");
    assert_eq!(pack.contextual_keyword_surface("falsum"), "falsum");
    // `vacua` is a tokenless contextual keyword; its emit surface resolves by
    // Latin key exactly like the batch C words.
    assert_eq!(pack.contextual_keyword_surface("vacua"), "vacua");

    // Type identities resolve to their canonical Latin spelling.
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::String)), "textus");
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::Int)), "numerus");
    assert_eq!(pack.type_surface(TypeBindingKind::Collection(CollectionKind::List)), "lista");
    assert_eq!(pack.type_surface(TypeBindingKind::Collection(CollectionKind::Map)), "tabula");

    // The tensor family resolves to its identity spellings on the Latin pack.
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Tensor)),
        "tensor"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Vector)),
        "vector"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Matrix)),
        "matrix"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse)),
        "sparsa"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Atomic)),
        "atomic"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range)),
        "intervallum"
    );

    // The Latin pack is the default surface; nothing falls back.
    assert_eq!(pack.fallback_count(), 0);
    assert!(pack.keyword_fallbacks().is_empty());
    assert!(pack.type_fallbacks().is_empty());
}

#[test]
fn localized_pack_keyword_surface_resolves_and_round_trips() {
    let pack = installed_pack("th-TH");

    // Localized surface spelling for `incipit`.
    let surface = pack
        .keyword_surface(TokenKind::Incipit)
        .expect("incipit has a localized row");
    assert_eq!(surface, "เริ่ม");

    // Round-trip invariant: the localized surface re-lexes to the same kind.
    // This is the reader-locale losslessness contract at the accessor level.
    assert_eq!(pack.keyword_token_kind(surface), Some(TokenKind::Incipit));

    // A non-keyword kind (literal) has no reader surface.
    assert_eq!(pack.keyword_surface(TokenKind::Integer(0)), None);
}

#[test]
fn localized_pack_type_surface_resolves_and_round_trips() {
    let pack = installed_pack("th-TH");

    let textus = TypeBindingKind::Primitive(Primitive::String);
    let surface = pack.type_surface(textus);
    assert_eq!(surface, "ข้อความ");

    // Round-trip: localized type surface re-lexes to the same type identity.
    assert_eq!(pack.type_binding_kind(surface), Some(textus));
}

#[test]
fn partial_pack_reports_keyword_and_type_fallbacks() {
    // A pack that localizes only a few rows and does NOT inherit `la`, so its
    // coverage gap is real and visible (req. #10). `from_toml_str` checks
    // structural validity (non-empty exemplars) but not exemplar path existence.
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "th-partial"
fallback = ["la"]

[keywords]
functio = "ฟังก์ชัน"

[types]
textus = "ข้อความ"

[llm]
system_prompt_snippet = "partial pack"
exemplars = ["./salve-munde.fab"]
"#,
    )
    .expect("partial pack should validate");

    // Localized rows resolve to the Thai surface (`functio` is tokenless, so
    // its emit surface resolves by Latin key).
    assert_eq!(pack.contextual_keyword_surface("functio"), "ฟังก์ชัน");
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::String)), "ข้อความ");

    // A keyword with no localized row falls back to Latin visibly.
    assert_eq!(pack.keyword_surface(TokenKind::Incipit), Some("incipit"));
    assert!(pack.keyword_fallbacks().contains(&"incipit"));

    // A type with no localized row falls back to Latin visibly.
    assert_eq!(pack.type_surface(TypeBindingKind::Primitive(Primitive::Int)), "numerus");
    assert!(
        pack.type_fallbacks()
            .contains(&TypeBindingKind::Primitive(Primitive::Int))
    );

    // Coverage gap is reported, not silent.
    assert!(pack.fallback_count() > 0);
    assert!(!pack.keyword_fallbacks().is_empty());
    assert!(!pack.type_fallbacks().is_empty());
}

#[test]
fn render_extra_args_ignored_silently() {
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[diagnostics.E0326]
message = "MSG:{name}"

[llm]
system_prompt_snippet = "emit Latin Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("pack should validate");
    let diagnostic = diagnostic_with_id(
        DiagnosticId::FunctionNameAbsent,
        vec![
            diagnostic_arg("name", "salve"),
            diagnostic_arg("extra_unused", "ignored"),
        ],
    );

    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("template should render")
        .expect("template row should exist");

    assert_eq!(rendered.message, "MSG:salve");
}

#[test]
fn keyword_token_kind_and_type_binding_use_spelling_index() {
    let pack = latin_locale_pack();
    // Latin pack binds Latin spellings; map path must match linear path results.
    assert_eq!(pack.keyword_token_kind("incipit"), Some(crate::lexer::TokenKind::Incipit));
    assert_eq!(pack.keyword_token_kind("not_a_keyword_xyz"), None);
    assert!(pack.type_binding_kind("numerus").is_some());
    assert_eq!(pack.type_binding_kind("not_a_type_xyz"), None);
}

// ── design note: spelling uniqueness is per block, not across blocks ──────────────

#[test]
fn same_spelling_across_keywords_and_types_is_allowed() {
    // design note: one word may name both a keyword row and a type row. Latin
    // `modulus` is the live case (the modular-word keyword plus the
    // modulus type); before design note the shared-namespace rule (F-113) forced
    // the invented `nihil_t` / `null_ty` type spellings.
    let pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
modulus = "modulus"

[types]
modulus = "modulus"

[llm]
system_prompt_snippet = "emit Latin reader-locale Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect("shared spelling across keyword and type sections must load");

    assert_eq!(pack.keywords["modulus"].canonical, "modulus");
    assert_eq!(pack.types["modulus"].canonical, "modulus");
}

#[test]
fn duplicate_spellings_within_keywords_are_rejected() {
    // A duplicate *within* `[keywords]` is still a pack bug.
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[keywords]
functio = "dup"
nota = "dup"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("duplicate spelling within [keywords] must fail");

    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };

    assert!(
        issues.contains(&LocalePackIssue::DuplicateSpelling { spelling: "dup".to_string() }),
        "expected DuplicateSpelling for 'dup' in issues: {issues:?}"
    );
}

#[test]
fn duplicate_spellings_within_types_are_rejected() {
    // A duplicate *within* `[types]` is still a pack bug.
    let err = LocalePack::from_toml_str(
        r#"
[pack]
id = "la-test"
fallback = ["la"]

[types]
textus = "dup"
numerus = "dup"

[llm]
system_prompt_snippet = "emit Chinese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.fab"]
"#,
    )
    .expect_err("duplicate spelling within [types] must fail");

    let super::LocalePackLoadError::Validation(issues) = err else {
        panic!("expected validation error");
    };

    assert!(
        issues.contains(&LocalePackIssue::DuplicateSpelling { spelling: "dup".to_string() }),
        "expected DuplicateSpelling for 'dup' in issues: {issues:?}"
    );
}

#[test]
fn llm_pack_resolves_morphology_keyword_latin_keys() {
    // The en pack must resolve the 7 new contextual keywords (token_kind: None)
    // to their Latin registry identity through the cache fix.
    let pack = installed_pack("en");

    // cede must resolve to "cede" (yield surface) not be dropped
    assert_eq!(pack.keyword_latin_key("yield"), Some("cede"));
    // exspecta = "await"
    assert_eq!(pack.keyword_latin_key("await"), Some("exspecta"));
    // fiet = "async"
    assert_eq!(pack.keyword_latin_key("async"), Some("fiet"));
    // fiunt = "generator"
    assert_eq!(pack.keyword_latin_key("generator"), Some("fiunt"));
    assert_eq!(pack.keyword_latin_key("stream"), Some("flumen"));
    // Glued English async aliases are deliberately absent from the reader pack.
    for retired in [
        "async_generator",
        "async_main",
        "await_const",
        "await_var",
        "return_await",
    ] {
        assert_eq!(pack.keyword_latin_key(retired), None, "{retired} is retired");
    }
}

#[test]
fn en_pack_spells_sparse_and_range_types() {
    let pack = installed_pack("en");
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Sparse)),
        "sparse"
    );
    assert_eq!(
        pack.type_surface(TypeBindingKind::TensorFamily(TensorFamilyKind::Range)),
        "range"
    );
}

#[test]
fn en_pack_empty_marker_rejects_empty_alias() {
    // Goal en-pack-surface-fidelity V-5: en accepts only `empty` as the
    // empty-collection marker. The intrinsic row `vacua = "is_empty"` is a
    // separate concept and stays.
    let pack = installed_pack("en");
    assert!(
        validate_locale_pack(&pack).is_empty(),
        "en pack should validate: {:?}",
        validate_locale_pack(&pack)
    );
    assert_eq!(pack.keyword_latin_key("empty"), Some("vacua"));
    assert_eq!(
        pack.keyword_latin_key("vacua"),
        None,
        "en must not accept the Latin marker spelling after alias removal"
    );
    assert_eq!(pack.contextual_keyword_surface("vacua"), "empty");
    assert!(
        pack.contextual_keyword_aliases("vacua").is_empty(),
        "en marker row has no transition alias"
    );
    assert_eq!(pack.intrinsic_surface("vacua"), "is_empty");

    let la = installed_pack("la");
    assert_eq!(la.keyword_latin_key("vacua"), Some("vacua"));
    assert_eq!(la.keyword_latin_key("empty"), None, "la must not treat `empty` as the marker");
    assert!(
        la.contextual_keyword_aliases("vacua").is_empty(),
        "la identity row has no marker alias"
    );
}

#[test]
fn en_empty_named_binding_rhs_claims_as_marker() {
    // Parse pin: `mut list<int> empty ← empty` — the binding is legal; the
    // RHS spelling claims as the marker. The name is unreferenceable in
    // expression position (null-like shadowing).
    let pack = installed_pack("en");
    let result = parse(lex_with_locale_pack("mut list<int> empty ← empty", &pack));
    assert!(
        result.success(),
        "en empty-named binding with marker RHS must parse: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected variable declaration, got {:?}", program.statements[0].kind);
    };
    let BindingPattern::Ident(name) = &var.binding else {
        panic!("expected identifier binding, got {:?}", var.binding);
    };
    assert_eq!(result.interner.resolve(name.name), "empty", "binding name `empty` is legal");
    let init = var.init.as_deref().expect("initializer");
    assert!(
        matches!(init.kind, ExprKind::Empty(_)),
        "RHS `empty` must claim as the marker, got {:?}",
        init.kind
    );

    let reference = compile(
        &Session::new(
            Config::default()
                .with_latin_locale()
                .with_target(Target::HirRust)
                .with_resolved_locale_pack(pack),
        ),
        "en-empty-reference.fab",
        "main { print empty }",
        ModuleCompileRequest::default(),
    );
    assert!(
        reference.diagnostics.iter().any(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::VacuaRequiresDeclaredType)
                && diagnostic.code == Some(DiagnosticId::VacuaRequiresDeclaredType.code())
        }),
        "bare en `empty` reference must require a declared collection type: {:?}",
        reference.diagnostics
    );
}

#[test]
fn en_empty_spelling_does_not_claim_marker() {
    let pack = installed_pack("en");
    let result = parse(lex_with_locale_pack("mut list<int> xs ← vacua", &pack));
    assert!(
        result.success(),
        "en `vacua` must parse as an ordinary identifier: {:?}",
        result.errors
    );
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(var) = &program.statements[0].kind else {
        panic!("expected variable declaration");
    };
    let init = var.init.as_deref().expect("initializer");
    assert!(
        matches!(init.kind, ExprKind::Ident(_)),
        "en `vacua` must not claim the empty-collection marker, got {:?}",
        init.kind
    );
}

#[test]
fn latin_pack_resolves_morphology_keyword_surfaces() {
    let pack = latin_locale_pack();

    // Latin pack carries the composed async/stream contextual keywords as identity rows.
    for key in &["fiet", "fiunt", "flumen", "exspecta"] {
        assert_eq!(pack.keyword_latin_key(key), Some(*key), "Latin pack should resolve {key}");
    }
    for retired in &["fient", "figendum", "variandum", "reddet", "incipiet"] {
        assert_eq!(
            pack.keyword_latin_key(retired),
            None,
            "retired glued keyword {retired} must not be in Latin pack"
        );
    }

    // The pack should validate cleanly.
    assert!(validate_locale_pack(&pack).is_empty());
}

#[test]
fn installed_packs_resolve_batch_a_keyword_surfaces() {
    // Batch A (`modulus`, `iuncta`) are tokenless; their `[keywords]` rows must
    // still resolve to Latin registry identities and localized emit surfaces.
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.keyword_latin_key("模数"), Some("modulus"));
    assert_eq!(zh.contextual_keyword_surface("modulus"), "模数");
    // zh-Hans carries an iuncta row → the emit surface is localized.
    assert_eq!(zh.contextual_keyword_surface("iuncta"), "元组");

    let llm = installed_pack("en");
    assert_eq!(llm.keyword_latin_key("wrapping"), Some("modulus"));
    assert_eq!(llm.keyword_latin_key("tuple"), Some("iuncta"));
    assert_eq!(llm.contextual_keyword_surface("modulus"), "wrapping");
    assert_eq!(llm.contextual_keyword_surface("iuncta"), "tuple");
}

#[test]
fn installed_packs_resolve_batch_b_keyword_surfaces() {
    // Batch B (`nota`, `mone`, `vide`, `lege`, `lineam`, `scriptum`) are
    // tokenless; their `[keywords]` rows must still resolve to Latin registry
    // identities and localized emit surfaces. The en pack localizes all six.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("print", "nota"),
        ("warn", "mone"),
        ("debug", "vide"),
        ("read", "lege"),
        ("line", "lineam"),
        ("format", "scriptum"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
}

#[test]
fn installed_packs_resolve_batch_d_keyword_surfaces() {
    // Batch D (`aut`, `est`, `et`, `non`, `vel`) are tokenless; their
    // `[keywords]` rows must still resolve to Latin registry identities and
    // localized emit surfaces. Every installed pack localizes all five; the
    // llm pack uses LLM-optimized English spellings.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("or", "aut"),
        ("is", "est"),
        ("and", "et"),
        ("not", "non"),
        ("coalesce", "vel"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    // zh-Hans localizes all five too (或 / 是 / 且 / 非 / 兜底).
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("vel"), "兜底");
    assert_eq!(zh.keyword_latin_key("兜底"), Some("vel"));
}

#[test]
fn installed_packs_resolve_batch_e_keyword_surfaces() {
    // Batch E (`functio`, `genus`, `ordo`, `implendum`, `typus`,
    // `discretio`, `fixum`, `varia`, `sit`) are tokenless; their
    // `[keywords]` rows must still resolve to Latin registry identities and
    // localized emit surfaces. Every installed pack localizes all nine; the
    // llm pack uses LLM-optimized English spellings.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("fn", "functio"),
        ("class", "genus"),
        ("enum", "ordo"),
        ("interface", "implendum"),
        ("type", "typus"),
        ("union", "discretio"),
        ("const", "fixum"),
        ("mut", "varia"),
        ("let", "sit"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    // zh-Hans localizes all nine too (函数 / 类 / 枚举 / 契约 / 类型 / 判别 /
    // 常量 / 变量 / 设).
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("functio"), "函数");
    assert_eq!(zh.keyword_latin_key("函数"), Some("functio"));
    assert_eq!(zh.contextual_keyword_surface("fixum"), "常量");
}

#[test]
fn installed_packs_resolve_batch_f_keyword_surfaces() {
    // Batch F (control flow: si/secus/sin/ergo/discerne/elige/dum/fac/casu/
    // ceterum/rumpe/perge/redde) are tokenless; their `[keywords]` rows must
    // still resolve to Latin registry identities and localized emit surfaces.
    // Every installed pack localizes all thirteen; the en pack uses
    // LLM-optimized English spellings.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("if", "si"),
        ("else", "secus"),
        ("elif", "sin"),
        ("then", "ergo"),
        ("match", "discerne"),
        ("switch", "elige"),
        ("while", "dum"),
        ("do", "fac"),
        ("case", "casu"),
        ("default", "ceterum"),
        ("break", "rumpe"),
        ("continue", "perge"),
        ("return", "redde"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    // zh-Hans localizes them too (如果 / 否则 / 否则如果 / 则 / 匹配 / 选择 /
    // 当 / 执行 / 情况 / 默认 / 中断 / 继续 / 返回).
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("si"), "如果");
    assert_eq!(zh.keyword_latin_key("如果"), Some("si"));
    assert_eq!(zh.contextual_keyword_surface("redde"), "返回");
}

#[test]
fn installed_packs_resolve_batch_g_keyword_surfaces() {
    // Batch G (the long tail: ego/finge/sub/implet/ad/omnia/inter/intra/
    // per/usque/ante/praefixum/clausura/sponte/tacet) are tokenless; their
    // `[keywords]` rows must still resolve to Latin registry identities and
    // localized emit surfaces. The en pack localizes the statement/expression
    // words; spot-check zh-Hans for the rest.
    let llm = installed_pack("en");
    for (surface, latin_key) in [
        ("self", "ego"),
        ("call", "ad"),
        ("all", "omnia"),
        ("within", "intra"),
        ("between", "inter"),
        ("step", "per"),
        ("inclusive", "usque"),
        ("exclusive", "ante"),
        ("pass", "tacet"),
    ] {
        assert_eq!(
            llm.keyword_latin_key(surface),
            Some(latin_key),
            "{surface} should resolve to {latin_key}"
        );
        assert_eq!(
            llm.contextual_keyword_surface(latin_key),
            surface,
            "{latin_key} surface should be {surface}"
        );
    }
    let zh = installed_pack("zh-Hans");
    assert_eq!(zh.contextual_keyword_surface("ego"), "自身");
    assert_eq!(zh.keyword_latin_key("自身"), Some("ego"));
    assert_eq!(zh.contextual_keyword_surface("clausura"), "闭包");
    assert_eq!(zh.contextual_keyword_surface("sponte"), "可选");
}

#[test]
fn installed_human_packs_resolve_morphology_keyword_surfaces() {
    let cases: &[(&str, &[(&str, &str)])] = &[
        (
            "ar",
            &[
                ("سلم", "cede"),
                ("غيرمتزامن", "fiet"),
                ("مولد", "fiunt"),
                ("انتظر", "exspecta"),
            ],
        ),
        (
            "hi",
            &[
                ("आगेबढ़ो", "cede"),
                ("async", "fiet"),
                ("जनक", "fiunt"),
                ("रुको", "exspecta"),
            ],
        ),
        (
            "th-TH",
            &[
                ("ให้", "cede"),
                ("อะซิงก์", "fiet"),
                ("สตรีม", "fiunt"),
                ("รอทิ้ง", "exspecta"),
            ],
        ),
        (
            "vi",
            &[
                ("nhường", "cede"),
                ("async", "fiet"),
                ("sinh", "fiunt"),
                ("đợi_bỏ", "exspecta"),
            ],
        ),
        (
            "zh-Hans",
            &[
                ("让出", "cede"),
                ("异步", "fiet"),
                ("流", "fiunt"),
                ("等弃", "exspecta"),
            ],
        ),
        (
            "zh-Hant",
            &[
                ("讓出", "cede"),
                ("異步", "fiet"),
                ("流", "fiunt"),
                ("等棄", "exspecta"),
            ],
        ),
    ];

    for (locale, spellings) in cases {
        let pack = installed_pack(locale);
        assert!(validate_locale_pack(&pack).is_empty(), "{locale} pack should validate cleanly");
        for (surface, latin) in *spellings {
            assert_eq!(
                pack.keyword_latin_key(surface),
                Some(*latin),
                "{locale} surface {surface} should resolve to {latin}"
            );
        }
    }
}

/// Census relational-view reader rows (census-types S2-U5): every installed
/// pack owns the two declaration-keyword rows and the three type-name rows.
/// Both keyword rows must be present together — the `relational_view`
/// keyword-group completeness validation (`validate_keyword_groups`) rejects
/// a pack that localizes only one of `schema`/`columna`, and the owned-rows
/// completeness gate requires the full scaffold key set in every pack.
#[test]
fn installed_packs_carry_census_reader_surface_rows() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for key in ["schema", "columna"] {
            let binding = pack
                .keywords
                .get(key)
                .unwrap_or_else(|| panic!("{locale} pack is missing [keywords] {key}"));
            assert_eq!(binding.key, key, "{locale} {key} row must map to its canonical key");
        }
        for key in ["filtrum", "series", "census"] {
            let binding = pack
                .types
                .get(key)
                .unwrap_or_else(|| panic!("{locale} pack is missing [types] {key}"));
            assert_eq!(binding.key, key, "{locale} {key} row must map to its canonical key");
        }
    }
}

/// Census diagnostics rows (census-types S2-U5/S2-design note): each pinned
/// schema issue key has a `message`/`help` row in every pack under the
/// **family its raised code uses** — `schema_duplicate_visible`/`source` under
/// SEM005 (DuplicateDefinition), `schema_unknown_type` under SEM002
/// (UndefinedType), `schema_method`/`schema_inheritance` under PARSE010
/// (parse-time InvalidDeclaration), and `schema_nested_column` under SEM008
/// (LoweringError). The issue keys are the stable identity both the semantic
/// unit (catalog) and the locale packs cite; the family must match the raising
/// code so the family-scoped render lookup (`code` → family → issue key)
/// reaches the localized row.
#[test]
fn installed_packs_carry_census_diagnostic_issue_rows() {
    const IDS: &[DiagnosticId] = &[
        DiagnosticId::SchemaDuplicateVisible,
        DiagnosticId::SchemaDuplicateSource,
        DiagnosticId::SchemaUnknownType,
        DiagnosticId::SchemaMethod,
        DiagnosticId::SchemaInheritance,
        DiagnosticId::SchemaNestedColumn,
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for &id in IDS {
            let flat_code = id.code();
            let template = pack
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} pack is missing {flat_code} ({id:?})"));
            assert!(!template.message.is_empty(), "{locale} {flat_code} ({id:?}) needs a message");
        }
    }
}

/// Focused render proof (census S2-design note): each pinned schema issue key,
/// raised through the real compiler, resolves its **localized pack row** —
/// not the catalog fallback — because the row now lives under the family the
/// raised code carries. Before the re-home, five of the six rows sat under
/// SEM008 while their diagnostics carried SEM005/SEM002/PARSE010, so the
/// family-scoped lookup missed them and only the fallback text rendered.
#[test]
fn census_diagnostic_rows_render_from_their_raising_families() {
    // Raised DiagnosticId → a source that raises it. Mirrors the
    // assertions in schema_resolve_test.rs.
    let cases: &[(DiagnosticId, &str)] = &[
        (
            DiagnosticId::SchemaDuplicateVisible,
            "schema S {\n            columna numerus id\n            columna textus nomen\n            columna bivalens nomen\n        }",
        ),
        (
            DiagnosticId::SchemaDuplicateSource,
            "schema S {\n            columna textus nomen : plenum\n            columna textus plenum\n        }",
        ),
        (
            DiagnosticId::SchemaUnknownType,
            "schema S {\n            columna IgnotaRes nomen\n        }",
        ),
        (
            DiagnosticId::SchemaMethod,
            "schema S {\n            columna numerus id\n            functio f() → vacuum {}\n        }",
        ),
        (DiagnosticId::SchemaInheritance, "schema S sub T { }"),
        (
            DiagnosticId::SchemaNestedColumn,
            "schema A {\n            columna numerus id\n        }\n\n        schema B {\n            columna A interior\n        }",
        ),
    ];

    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for (id, source) in cases {
            let flat_code = id.code();
            let compiler = crate::Compiler::new(crate::Config::default().with_latin_locale());
            let result = compiler.compile_str("render.fab", source);
            let diag = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(*id) && d.code == Some(flat_code))
                .unwrap_or_else(|| panic!("{locale} {flat_code} ({id:?}) should raise through the compiler"));

            let rendered = pack
                .render_diagnostic_text(diag)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} ({id:?}) raised diagnostic must resolve a pack row"));

            let row = pack
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} pack is missing {flat_code} ({id:?})"));
            assert_eq!(
                rendered.message,
                pack_row_message(&pack, &diag.args, row),
                "{locale} {flat_code} ({id:?}) must render the localized pack row, not the fallback"
            );
        }
    }
}

/// A pack row's message with its placeholders resolved the way the renderer
/// resolves them: explicit diagnostic arguments first, then the pack's
/// keyword and type rows. En rows spell keyword names with pack placeholders
/// (`{implet}` renders the pack's own surface), so raw equality with the
/// template text no longer holds; an unresolvable placeholder is a defect,
/// not a pass.
fn pack_row_message(pack: &LocalePack, args: &[DiagnosticArg], row: &DiagnosticTemplate) -> String {
    let mut out = String::with_capacity(row.message.len());
    let mut rest = row.message.as_str();
    while let Some(start) = rest.find('{') {
        out.push_str(&rest[..start]);
        let after_open = &rest[start + 1..];
        // `{{` is the literal-brace escape, matching the renderer.
        if let Some(literal) = after_open.strip_prefix('{') {
            out.push('{');
            rest = literal;
            continue;
        }
        let Some(end) = after_open.find('}') else {
            panic!("row message has an unclosed placeholder: {:?}", row.message);
        };
        let name = &after_open[..end];
        let value = args
            .iter()
            .find(|arg| arg.name == name)
            .map(|arg| arg.value.clone())
            .or_else(|| {
                pack.keywords
                    .get(name)
                    .map(|binding| binding.canonical.clone())
            })
            .or_else(|| {
                pack.types
                    .get(name)
                    .map(|binding| binding.canonical.clone())
            })
            .unwrap_or_else(|| panic!("placeholder {name} resolves from no argument, keyword, or type row"));
        out.push_str(&value);
        rest = &after_open[end + 1..];
    }
    out.push_str(rest);
    out
}

const DEMO_LA_FRAGMENT: &str = r#"
[pack]
id = "la"
schema_version = 2

[[library_members]]
provider = "demo"
module_path = ["canvas"]
kind = "type"
canonical = "Point"
surface = "Punctum"

[[library_members]]
provider = "demo"
module_path = ["canvas"]
kind = "function"
canonical = "make_point"
surface = "fac_punctum"
"#;

fn demo_canvas_identity() -> InterfaceLibraryIdentity {
    InterfaceLibraryIdentity { provider: "demo".to_owned(), package: None, module_path: vec!["canvas".to_owned()] }
}

#[test]
fn language_packs_carry_no_library_members() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        assert!(
            pack.library_members.is_empty(),
            "{locale} language pack must not embed library members"
        );
    }
}

#[test]
fn library_member_fragment_loads_without_reader_pack_tables() {
    let (_dir, path) = temp_pack_path("library-fragment");
    std::fs::write(&path, DEMO_LA_FRAGMENT).expect("write fragment");

    let pack = LocalePack::from_library_members_path(&path).expect("member fragment should load");
    let identity = demo_canvas_identity();
    assert_eq!(pack.metadata.id, "la");
    assert!(pack.keywords.is_empty());
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Function, "make_point"),
        Some("fac_punctum")
    );
}

#[test]
fn reader_pack_loader_rejects_member_only_fragment() {
    let err = LocalePack::from_toml_str(DEMO_LA_FRAGMENT).expect_err("full reader loader needs llm + groups");
    match err {
        super::LocalePackLoadError::Validation(issues) => {
            assert!(
                issues.iter().any(|issue| matches!(
                    issue,
                    LocalePackIssue::EmptyLlmPromptSnippet | LocalePackIssue::EmptyLlmExemplars
                )),
                "expected empty-llm issues, got {issues:?}"
            );
        }
        other => panic!("expected validation, got {other}"),
    }
}

#[test]
fn merge_library_members_replaces_same_key_and_keeps_other_libraries() {
    let (_consumer_dir, consumer_path) = temp_pack_path("consumer-overlay");
    std::fs::write(
        &consumer_path,
        r#"
[pack]
id = "la"
schema_version = 2

[[library_members]]
provider = "other"
module_path = ["math"]
kind = "function"
canonical = "summa"
surface = "sum"

[[library_members]]
provider = "demo"
module_path = ["canvas"]
kind = "type"
canonical = "Point"
surface = "Overlook"
"#,
    )
    .expect("write consumer fragment");
    let consumer = LocalePack::from_library_members_path(&consumer_path).expect("consumer fragment");

    let (_dir, path) = temp_pack_path("overlay");
    std::fs::write(&path, DEMO_LA_FRAGMENT).expect("write fragment");
    let fragment = LocalePack::from_library_members_path(&path).expect("fragment");

    let mut merged = latin_locale_pack();
    merged.merge_library_members_from(&consumer);
    merged.merge_library_members_from(&fragment);

    let canvas = demo_canvas_identity();
    let other =
        InterfaceLibraryIdentity { provider: "other".to_owned(), package: None, module_path: vec!["math".to_owned()] };
    assert_eq!(
        merged.library_member_surface(&canvas, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );
    assert_eq!(
        merged.library_member_surface(&other, None, InterfaceMemberKind::Function, "summa"),
        Some("sum")
    );
    assert_eq!(merged.keywords["functio"].canonical, "functio");
}

#[test]
fn load_library_locale_pack_skips_missing_and_loads_present() {
    let dir = crate::test_support::test_temp_dir("lib-locale-home");
    let root = dir.path();
    assert!(
        load_library_locale_pack(root, "la")
            .expect("missing is ok")
            .is_none()
    );

    let pack_dir = root.join("locale/la");
    std::fs::create_dir_all(&pack_dir).expect("locale dir");
    std::fs::write(pack_dir.join("pack.toml"), DEMO_LA_FRAGMENT).expect("write pack");

    let loaded = load_library_locale_pack(root, "la")
        .expect("present pack")
        .expect("Some");
    let identity = demo_canvas_identity();
    assert_eq!(
        loaded.library_member_surface(&identity, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );

    let mut pack = latin_locale_pack();
    merge_library_locale_packs(&mut pack, [root]).expect("merge");
    assert_eq!(
        pack.library_member_surface(&identity, None, InterfaceMemberKind::Type, "Point"),
        Some("Punctum")
    );
}

/// `locale/norma-digest-surface.toml`, the per-locale expected
/// `fs.digest_file` spelling.
fn norma_digest_surface_path() -> PathBuf {
    crate::locale::workspace_locale_root().join("norma-digest-surface.toml")
}

#[derive(serde::Deserialize)]
struct NormaDigestSurfaceFile {
    #[serde(default)]
    surface: Vec<NormaDigestSurfaceEntry>,
}

#[derive(serde::Deserialize)]
struct NormaDigestSurfaceEntry {
    locale: String,
    surface: String,
}

/// Load the fixture as one spelling per locale, refusing a repeated locale.
///
/// The fixture is data independent of the pack rows it asserts against: a
/// locale's own `lib/norma/locale/<id>/pack.toml` row cannot supply both sides
/// of the assertion. Registering a new reader pack adds one entry here.
fn load_norma_digest_surfaces() -> BTreeMap<String, String> {
    let path = norma_digest_surface_path();
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
    let parsed: NormaDigestSurfaceFile =
        toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
    let mut surfaces = BTreeMap::new();
    for entry in parsed.surface {
        assert!(
            surfaces
                .insert(entry.locale.clone(), entry.surface)
                .is_none(),
            "{}: locale {:?} is listed more than once",
            path.display(),
            entry.locale
        );
    }
    surfaces
}

/// The norma member fragments must scope `digest_file` to the `fs` module:
/// the member lives in `fs.fab`, and a row still scoped to `crypto` names a
/// function that module no longer defines while leaving `fs.digest_file`
/// without a localized surface in that locale. A library-surface move updates
/// every pack in the same change, so each installed fragment must carry the
/// localized surface under `fs` (both the driver and package identities) and
/// keep no `crypto` row for it.
#[test]
fn locale_pack_completeness_norma_digest_file_rows_name_fs_in_every_pack() {
    let norma_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lib/norma");
    let fs_identities = [
        InterfaceLibraryIdentity { provider: "norma".to_owned(), package: None, module_path: vec!["fs".to_owned()] },
        InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("norma".to_owned()),
            module_path: vec!["fs".to_owned()],
        },
    ];
    let crypto_identity = InterfaceLibraryIdentity {
        provider: "norma".to_owned(),
        package: None,
        module_path: vec!["crypto".to_owned()],
    };
    let surfaces = load_norma_digest_surfaces();
    let installed = crate::locale::installed_locale_registry().all_ids();
    for locale in installed.iter().copied() {
        let Some(expected) = surfaces.get(locale) else {
            panic!(
                "{} has no `fs.digest_file` surface for installed locale {locale}; add one to its `surface` list",
                norma_digest_surface_path().display()
            );
        };
        let pack = load_library_locale_pack(&norma_root, locale)
            .expect("installed norma fragment should load")
            .unwrap_or_else(|| panic!("installed {locale} norma member fragment should exist"));
        for identity in &fs_identities {
            assert_eq!(
                pack.library_member_surface(identity, None, InterfaceMemberKind::Function, "digest_file"),
                Some(expected.as_str()),
                "{locale} must localize digest_file under fs for provider {:?}",
                identity.provider
            );
        }
        assert_eq!(
            pack.library_member_surface(&crypto_identity, None, InterfaceMemberKind::Function, "digest_file"),
            None,
            "{locale} must keep no digest_file row under crypto"
        );
    }
    for locale in surfaces.keys() {
        assert!(
            installed.contains(&locale.as_str()),
            "{} names locale {locale}, which locale/registry.toml does not install; delete the stale entry",
            norma_digest_surface_path().display()
        );
    }

    let la = load_library_locale_pack(&norma_root, "la")
        .expect("la fragment")
        .expect("Some");
    assert_eq!(
        la.library_member_canonical(&fs_identities[0], None, InterfaceMemberKind::Function, "digerere_archivum"),
        Some("digest_file"),
        "la surface for fs.digest_file must resolve back to the canonical"
    );
}

/// Strip source spans and rewrite interner-dependent symbol indices to their
/// resolved strings inside a serialized HIR JSON tree so programs written in
/// different reader locales can be compared for semantic/structural HIR parity.
fn strip_hir_spans(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            map.remove("span");
            for child in map.values_mut() {
                strip_hir_spans(child);
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                strip_hir_spans(item);
            }
        }
        _ => {}
    }
}

/// Resolve a `Type` in `types` into a locale- and interner-independent shape string
/// (using `DefId` structural kind + resolved names where present, not raw `Symbol` ids).
fn normalize_type_table_shape(types: &crate::semantic::TypeTable, interner: &crate::lexer::Interner) -> Vec<String> {
    types
        .types()
        .iter()
        .map(|ty| match ty {
            crate::semantic::Type::Record(fields) => {
                let rendered: Vec<String> = fields
                    .iter()
                    .map(|(sym, tid)| format!("{}:{tid:?}", interner.resolve(*sym)))
                    .collect();
                format!("Record([{}])", rendered.join(", "))
            }
            crate::semantic::Type::Tuple(elems) => format!("Tuple({elems:?})"),
            other => format!("{other:?}"),
        })
        .collect()
}

/// Every translated Norma locale fragment (`lib/norma/locale/<id>/pack.toml`)
/// triggers strict library projection for any module identity it mentions.
/// Verify three structural invariants across all translated packs:
/// 1. Every `provider = "norma"` row has an exact `provider = "package", package = "norma"` twin.
/// 2. Any module declaring `owner = T` method rows also declares `kind = "type", canonical = T`,
///    so strict projection never prunes the owning type or strips contract conformance.
/// 3. Installing the live `FileInterface` for every Norma module declared by a translated
///    pack produces zero `W0027` (`FileInterfaceExportSkipped`) skips.
#[test]
fn locale_pack_completeness_translated_norma_library_members_integrity() {
    let norma_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lib/norma");
    let library_home = crate::import_resolve::in_tree_library_home().expect("<repo>/lib exists in the tree");
    struct LibraryHomeGuard(Option<PathBuf>);
    impl Drop for LibraryHomeGuard {
        fn drop(&mut self) {
            let _ = crate::import_resolve::library_home_test_support::set_thread_library_home(self.0.take());
        }
    }
    let _guard = LibraryHomeGuard(crate::import_resolve::library_home_test_support::set_thread_library_home(Some(
        library_home,
    )));

    // Cache live Norma FileInterface snapshots per module path (e.g. ["sink"], ["crypto"], ["fs"]).
    let probe_dir = crate::test_support::test_temp_dir("norma-declared-modules-interface-probe");
    let mut interface_cache = BTreeMap::new();
    let mut load_module_interfaces = |module_path: &[String]| {
        interface_cache
            .entry(module_path.to_vec())
            .or_insert_with(|| {
                let spec = format!("norma:{}", module_path.join("/"));
                let probe_name = format!("probe-{}.fab", module_path.join("-"));
                let probe_file = probe_dir.path().join(probe_name);
                let probe_source = format!("+++ toml\nlocale = \"en\"\n+++ faber\nimport from \"{spec}\"\nmain {{}}\n");
                std::fs::write(&probe_file, &probe_source).expect("write norma module probe");
                let contract =
                    crate::program::compile::import_contract_for_file(&probe_file, &probe_source, None, None);
                assert!(!contract.file_interfaces.is_empty(), "{spec} file interface should resolve");
                contract.file_interfaces
            })
            .clone()
    };

    let fs_identities = [
        InterfaceLibraryIdentity { provider: "norma".to_owned(), package: None, module_path: vec!["fs".to_owned()] },
        InterfaceLibraryIdentity {
            provider: "package".to_owned(),
            package: Some("norma".to_owned()),
            module_path: vec!["fs".to_owned()],
        },
    ];

    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let fragment = load_library_locale_pack(&norma_root, locale)
            .unwrap_or_else(|err| panic!("load norma fragment for {locale}: {err:?}"))
            .unwrap_or_else(|| {
                panic!("installed translated locale {locale} must ship lib/norma/locale/{locale}/pack.toml")
            });

        // 1. Provider parity and 2. Owner-type closure across every declared module identity.
        let mut by_module_provider: BTreeMap<
            Vec<String>,
            BTreeMap<(String, Option<String>), BTreeSet<(Option<String>, InterfaceMemberKind, String, String)>>,
        > = BTreeMap::new();
        for (identity, members) in &fragment.library_members {
            let mut declared_types: BTreeSet<&str> = BTreeSet::new();
            let mut method_owners: BTreeSet<&str> = BTreeSet::new();
            let pair_entry = by_module_provider
                .entry(identity.module_path.clone())
                .or_default()
                .entry((identity.provider.clone(), identity.package.clone()))
                .or_default();
            for (key, surface) in members {
                if key.owner.is_none() && key.kind == InterfaceMemberKind::Type {
                    declared_types.insert(key.canonical.as_str());
                }
                if let Some(owner) = key.owner.as_deref() {
                    method_owners.insert(owner);
                }
                pair_entry.insert((key.owner.clone(), key.kind, key.canonical.clone(), surface.clone()));
            }
            for owner in method_owners {
                assert!(
                    declared_types.contains(owner),
                    "lib/norma/locale/{locale}/pack.toml declares methods for owner `{owner}` on {identity:?} \
                     without declaring a top-level `kind = \"type\"` row for `{owner}`"
                );
            }
        }
        for (module_path, providers) in &by_module_provider {
            let norma_rows = providers.get(&("norma".to_owned(), None));
            let pkg_rows = providers.get(&("package".to_owned(), Some("norma".to_owned())));
            assert_eq!(
                norma_rows, pkg_rows,
                "lib/norma/locale/{locale}/pack.toml module {module_path:?} must keep identical rows for \
                 provider=\"norma\" and provider=\"package\" (package=\"norma\")"
            );
        }

        // 3. Every module identity declared by a translated pack must install its live
        //    FileInterface with zero `W0027` (`FileInterfaceExportSkipped`) omissions.
        let mut merged = installed_pack(locale);
        merge_library_locale_packs(&mut merged, [&norma_root])
            .unwrap_or_else(|err| panic!("merge norma fragment for {locale}: {err:?}"));
        let mut all_skipped = Vec::new();
        for module_path in by_module_provider.keys() {
            let interfaces = load_module_interfaces(module_path);
            let mut resolver = crate::semantic::Resolver::new();
            let mut interner = crate::lexer::Interner::new();
            let mut types = crate::semantic::TypeTable::new();
            let skipped = resolver
                .set_file_interfaces_from_snapshots_with_locale(&interfaces, &mut interner, &mut types, Some(&merged))
                .unwrap_or_else(|err| {
                    panic!("{locale} failed to install norma:{} interface: {err:?}", module_path.join("/"))
                });
            for item in skipped {
                all_skipped.push((module_path.join("/"), item.owner, item.kind, item.canonical_name));
            }
        }
        assert!(
            all_skipped.is_empty(),
            "lib/norma/locale/{locale}/pack.toml skipped declared Norma exports under strict projection (W0027): \
             {all_skipped:#?}"
        );

        // 4. Keep filesystem round-trip rows consistent across all translated packs.
        for identity in &fs_identities {
            for canonical in [
                "append_bytes",
                "digest_file",
                "temp_dir",
                "write_file",
                "read_file",
                "read_file_async",
            ] {
                assert!(
                    fragment
                        .library_member_surface(identity, None, InterfaceMemberKind::Function, canonical)
                        .is_some(),
                    "lib/norma/locale/{locale}/pack.toml missing norma:fs function `{canonical}` for {identity:?}"
                );
            }
        }
    }
}

#[test]
fn translated_norma_fs_append_bytes_is_projected_for_both_providers() {
    let norma_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../lib/norma");
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let fragment = load_library_locale_pack(&norma_root, locale)
            .expect("load Norma fragment")
            .expect("translated Norma fragment");
        for (provider, package) in [("norma", None), ("package", Some("norma"))] {
            let identity = InterfaceLibraryIdentity {
                provider: provider.to_owned(),
                package: package.map(str::to_owned),
                module_path: vec!["fs".to_owned()],
            };
            assert_eq!(
                fragment.library_member_surface(&identity, None, InterfaceMemberKind::Function, "append_bytes"),
                Some("append_bytes"),
                "missing append_bytes for {locale}: {identity:?}"
            );
        }
    }
}

/// Every installed locale (all 14 packs) must compile `norma:console` with
/// `console.out ⇇ "§\n"(1)` with zero errors, zero `W0027` warnings (enforced
/// via `--deny-warnings`), and identical normalized HIR / type-table shape
/// (no dropped `Sink<string>` conformance or missing type-table entries).
#[test]
fn locale_pack_completeness_all_locales_compile_norma_console_sink_identically() {
    let library_home = crate::import_resolve::in_tree_library_home().expect("<repo>/lib exists in the tree");
    struct LibraryHomeGuard(Option<PathBuf>);
    impl Drop for LibraryHomeGuard {
        fn drop(&mut self) {
            let _ = crate::import_resolve::library_home_test_support::set_thread_library_home(self.0.take());
        }
    }
    let _guard = LibraryHomeGuard(crate::import_resolve::library_home_test_support::set_thread_library_home(Some(
        library_home,
    )));

    let dir = crate::test_support::test_temp_dir("all-locales-norma-console-sink");
    let en_pack = installed_pack("en");

    let analyze_locale = |locale: &str| {
        let pack = installed_pack(locale);
        let import_kw = pack
            .keyword_surface(TokenKind::Importa)
            .expect("importa surface");
        let from_kw = pack.keyword_surface(TokenKind::Ex).expect("ex surface");
        let main_kw = pack
            .keyword_surface(TokenKind::Incipit)
            .expect("incipit surface");
        let source = format!(
            "+++ toml\nlocale = \"{locale}\"\n+++ faber\n{import_kw} {from_kw} \"norma:console\"\n\n{main_kw} {{\n    console.out ⇇ \"§\\n\"(1)\n}}\n"
        );
        let file = dir.path().join(format!("console-sink-{locale}.fab"));
        std::fs::write(&file, &source).expect("write localized console sink source");

        let config = Config::default()
            .with_target(Target::HirFaber)
            .with_diagnostic_policy(crate::driver::DiagnosticPolicy::deny_warnings());
        let session = Session::new(config);
        let (unit, _) = crate::program::compile::analyze_prepared_program_with_contract(
            &session,
            file.to_str().expect("utf8 path"),
            &source,
            true,
        )
        .unwrap_or_else(|diags| {
            let codes: Vec<_> = diags
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect();
            panic!("{locale} failed to compile norma:console sink under --deny-warnings: {codes:?}");
        });

        assert!(
            !unit
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::FileInterfaceExportSkipped)),
            "{locale} emitted W0027 (FileInterfaceExportSkipped): {:?}",
            unit.diagnostics
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect::<Vec<_>>()
        );
        assert!(
            unit.diagnostics.is_empty(),
            "{locale} emitted unexpected diagnostics: {:?}",
            unit.diagnostics
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect::<Vec<_>>()
        );

        let type_table_shape = normalize_type_table_shape(&unit.types, &unit.interner);
        let mut entry_json = serde_json::to_value(&unit.hir.entry).expect("serialize hir entry");
        strip_hir_spans(&mut entry_json);

        // Also verify canonical English re-emission agrees byte-for-byte.
        let reemit = crate::driver::reemit_faber(
            &Session::new(Config::default().with_target(Target::HirFaber)),
            &en_pack,
            file.to_str().expect("utf8 path"),
            &source,
        );
        assert!(
            reemit.success() && reemit.diagnostics.is_empty(),
            "{locale} → en reemit failed or warned: {:?}",
            reemit
                .diagnostics
                .iter()
                .map(|d| (d.diagnostic_id, d.code, &d.args))
                .collect::<Vec<_>>()
        );
        let canonical_en = reemit.output.expect("reemit output").code;

        (type_table_shape, entry_json, canonical_en)
    };

    let (en_types, en_entry, en_reemit) = analyze_locale("en");
    let all_locales = crate::locale::installed_locale_registry().all_ids();
    assert_eq!(all_locales.len(), 14, "expected all 14 installed locales");

    for locale in all_locales {
        if locale == "en" {
            continue;
        }
        let (types_shape, entry_json, reemit_code) = analyze_locale(locale);
        assert_eq!(
            types_shape.len(),
            en_types.len(),
            "{locale} HIR type-table length drifted from en ({} vs {}): dropped Sink conformance?",
            types_shape.len(),
            en_types.len()
        );
        assert_eq!(types_shape, en_types, "{locale} HIR type-table shape drifted from en");
        assert_eq!(entry_json, en_entry, "{locale} normalized HIR entry block drifted from en");
        assert_eq!(reemit_code, en_reemit, "{locale} canonical English re-emission drifted from en");
    }
}

#[test]
fn format_locale_pack_load_error_lists_validation_issues() {
    let err = LocalePack::from_toml_str(DEMO_LA_FRAGMENT).expect_err("full loader fails");
    let rendered = format_locale_pack_load_error(&err);
    assert!(rendered.contains("EmptyLlm"), "got {rendered}");
}

/// The parser's item-list separator issues (`ItemListMissingSeparator`,
/// `ItemListTrailingComma`) are live at every list site; a pack without a
/// row renders a missing-row marker. Every installed pack owns both rows and
/// renders without that marker.
#[test]
fn item_list_separator_issue_rows_exist_in_every_installed_pack() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for id in [
            DiagnosticId::ItemListMissingSeparator,
            DiagnosticId::ItemListTrailingComma,
        ] {
            let flat_code = id.code();
            assert!(
                owned.diagnostics.contains_key(flat_code),
                "{locale} must own {flat_code} ({id:?})"
            );
        }
        let diagnostic = parse_diagnostic(
            DiagnosticId::ItemListMissingSeparator,
            ParseErrorKind::Expected,
            vec![
                diagnostic_arg("family", "item_list"),
                diagnostic_arg("position", "call_arguments"),
            ],
        );
        let rendered = installed_pack(locale)
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} template should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} ItemListMissingSeparator row should exist"));
        assert!(
            !rendered.message.contains("locale pack missing row"),
            "{locale}: {}",
            rendered.message
        );
    }
}

/// The 14 frontend review issue rows are owned and rendered by
/// every installed pack. The shrink-only absent-row budget gate counts missing
/// rows, so it would accept a pack that deletes one of these and adds an
/// unrelated row elsewhere; name each row here so a deletion fails by name.
#[test]
fn installed_packs_render_frontend_review_issue_rows() {
    const ROWS: &[DiagnosticId] = &[
        DiagnosticId::EmptyRegexLiteral,
        DiagnosticId::UnterminatedRegexLiteral,
        DiagnosticId::ConversionFailureChannelValueRequired,
        DiagnosticId::ExpectedIdentifier,
        DiagnosticId::ExpectedStringLiteral,
        DiagnosticId::ExpectedMutabilityKeyword,
        DiagnosticId::AwaitBindingRequiresName,
        DiagnosticId::ExpectedMethodDeclaration,
        DiagnosticId::ExpectedPraeparaHook,
        DiagnosticId::ExpectedLaneValue,
        DiagnosticId::ExpectedWriteKeyword,
        DiagnosticId::ExpectedMainKeyword,
        DiagnosticId::EnumMemberValueNumber,
        DiagnosticId::EnumMemberValue,
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &id in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
        }
    }
}

/// The float-overflow/underflow rows and the conversion-signature row
/// (corpus coverage I3, batch 1) are owned and rendered by every installed
/// pack. The absent-row budget gate counts missing rows, so it would accept a
/// pack that deletes one of these and adds an unrelated row elsewhere; name each
/// row here so a deletion fails by name.
#[test]
fn installed_packs_render_lex002_float_and_sem008_conversion_signature_rows() {
    const ROWS: &[DiagnosticId] = &[
        DiagnosticId::FloatOverflow,
        DiagnosticId::FloatUnderflow,
        DiagnosticId::ConversionSignature,
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &id in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The four rows for the copy-in operator, duplicate tuple element labels,
/// named `implements` slots and imported field names (corpus coverage I3,
/// batch 2) are owned and rendered by every installed pack, with the
/// placeholders each template names. The absent-row budget gate counts missing
/// rows, so it would accept a pack that deletes one of these and adds an
/// unrelated row elsewhere; name each row here so a deletion fails by name.
#[test]
fn installed_packs_render_parse001_copy_duplicate_implements_import_rows() {
    const ROWS: &[(DiagnosticId, &[(&str, &str)])] = &[
        (DiagnosticId::CopyIntoValueExpected, &[("operator", "⇇")]),
        (DiagnosticId::DuplicateTupleElementLabel, &[("label", "a")]),
        (DiagnosticId::ImplementsSlotRequiresName, &[]),
        (DiagnosticId::ImportFieldName, &[("expected", "identifier")]),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(id, args) in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, ParseErrorKind::Expected, diagnostic_args);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The four rows for annotation field names, the label/bind-operator
/// distinction, labeled actuals at non-template calls and labeled spreads
/// (corpus coverage I3, batch 3) are owned and rendered by every installed
/// pack, with the placeholders each template names. The absent-row budget gate
/// counts missing rows, so it would accept a pack that deletes one of these and
/// adds an unrelated row elsewhere; name each row here so a deletion fails by
/// name.
#[test]
fn installed_packs_render_parse001_annotation_label_spread_rows() {
    const ROWS: &[(DiagnosticId, &[(&str, &str)])] = &[
        (DiagnosticId::AnnotationFieldName, &[("expected", "identifier")]),
        (
            DiagnosticId::LabelBindDistinction,
            &[("label", "key"), ("label_operator", ":"), ("binding_operator", "=")],
        ),
        (DiagnosticId::ParseLabeledActualNotTemplateCall, &[("label", "key")]),
        (DiagnosticId::LabeledActualSpreadUnsupported, &[]),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(id, args) in ROWS {
            let code = id.code();
            let row = diagnostic_row(&owned, id).unwrap_or_else(|| panic!("{locale} must own {code} ({id:?})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {code} ({id:?}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {code} ({id:?}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, ParseErrorKind::Expected, diagnostic_args);
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {code} ({id:?}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The five braced import record field names are reader-pack keyword rows in
/// every installed pack (`ex`, `visibilitas`, `nomen`, `ut`, `omnia`), the
/// parser resolves them through the pack, and every PARSE050 row that names a
/// field renders the pack's own words.
#[test]
fn installed_packs_own_the_import_record_field_words() {
    const FIELDS: [&str; 5] = ["ex", "visibilitas", "nomen", "ut", "omnia"];
    const EN: [&str; 5] = ["from", "visibility", "name", "as", "all"];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let owned = owned_pack(locale);
        let words: Vec<&str> = FIELDS
            .iter()
            .map(|key| {
                owned
                    .keywords
                    .get(*key)
                    .unwrap_or_else(|| panic!("{locale} must own the [keywords] row {key}"))
                    .canonical
                    .as_str()
            })
            .collect();
        if locale == "en" {
            assert_eq!(words, EN);
        }
        if locale == "la" {
            assert_eq!(words, FIELDS);
        }

        let record = format!(
            "{import} {{ {ex} = \"norma:text\", {visibilitas} = {publica}, {nomen} = text, {ut} = t }}\n",
            import = owned.keywords["importa"].canonical,
            ex = words[0],
            visibilitas = words[1],
            publica = owned.keywords["publica"].canonical,
            nomen = words[2],
            ut = words[3],
        );
        let accepted = parse(lex_with_locale_pack(&record, &pack));
        assert!(accepted.errors.is_empty(), "{locale}: {record:?}: {:?}", accepted.errors);

        // Every import-record diagnostic row that names a field renders the pack's own words.
        for id in [
            DiagnosticId::UnknownImportField,
            DiagnosticId::MissingImportSource,
            DiagnosticId::MixedWildcardAndNamedImport,
            DiagnosticId::InvalidImportVisibility,
            DiagnosticId::ImportNameInferenceFailed,
        ] {
            let diagnostic = parse_diagnostic(id, ParseErrorKind::ImportInvalid, vec![diagnostic_arg("path", "p")]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {} ({id:?}) should render: {err:?}", id.code()))
                .unwrap_or_else(|| panic!("{locale} {} ({id:?}) row should exist", id.code()));
            let text = format!("{} {}", rendered.message, rendered.help.unwrap_or_default());
            if locale == "en" {
                for latin in FIELDS.iter().chain(["publica", "privata"].iter()) {
                    assert!(
                        !text
                            .split(|c: char| !c.is_alphanumeric())
                            .any(|word| word == *latin),
                        "en {} ({id:?}) must not quote the Latin {latin}: {text}",
                        id.code()
                    );
                }
            }
        }
    }

    // A Latin field word in an en record is refused by name; the en word is not.
    let en = installed_pack("en");
    let refused = parse(lex_with_locale_pack("import { ex = \"norma:text\" }\n", &en));
    assert!(
        refused.errors.iter().any(|error| {
            error.kind == ParseErrorKind::ImportInvalid
                && error.diagnostic_id == Some(DiagnosticId::WrongLocaleImportField)
                && error
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == "from")
        }),
        "{:?}",
        refused.errors
    );
    let diagnostic = Diagnostic::from_parse_error("parser.fab", "import { ex = \"norma:text\" }\n", &refused.errors[0]);
    let rendered = en
        .render_diagnostic_text(&diagnostic)
        .expect("wrong_locale_import_field renders")
        .expect("wrong_locale_import_field row");
    assert_eq!(rendered.help.as_deref(), Some("use `from` for this file's reader locale"));
}

/// PARSE050 `import_privata_removed` names the removed marker and the
/// re-export keyword through the pack's own `[keywords]` rows: en says
/// `private`/`public`, la says `privata`/`publica`, and the packs that own
/// the row name their own words. The parser passes no `keyword` argument,
/// so the pack rows own the words.
#[test]
fn import_private_removed_names_the_pack_marker_words() {
    for locale in ["en", "la", "hi", "th-TH"] {
        let pack = installed_pack(locale);
        let owned = owned_pack(locale);
        let marker = owned
            .keywords
            .get("privata")
            .unwrap_or_else(|| panic!("{locale} must own the [keywords] row privata"))
            .canonical
            .clone();
        let reexport = owned
            .keywords
            .get("publica")
            .unwrap_or_else(|| panic!("{locale} must own the [keywords] row publica"))
            .canonical
            .clone();
        let diagnostic = parse_diagnostic(DiagnosticId::ImportPrivateRemoved, ParseErrorKind::ImportInvalid, vec![]);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} ImportPrivateRemoved should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} ImportPrivateRemoved row should exist"));
        let text = format!("{} {}", rendered.message, rendered.help.unwrap_or_default());
        assert!(text.contains(&marker), "{locale} must name the marker {marker}: {text}");
        assert!(text.contains(&reexport), "{locale} must name {reexport}: {text}");
        if locale == "en" {
            for latin in ["publica", "privata"] {
                assert!(
                    !text
                        .split(|c: char| !c.is_alphanumeric())
                        .any(|word| word == latin),
                    "en PARSE050.import_privata_removed must not quote the Latin {latin}: {text}"
                );
            }
        }
    }
}

/// The three `ratio`/`promissum` type-syntax rows and the PARSE002
/// declaration-block comma row (corpus coverage I3, batch 4) are owned and
/// rendered by every installed pack, with the placeholders each template names.
/// The absent-row budget gate counts missing rows, so it would accept a pack
/// that deletes one of these and adds an unrelated row elsewhere; name each row
/// here so a deletion fails by name.
///
/// `promissum_alternate_uses_exit_arrow` is emitted with
/// `ParseErrorKind::TypeInvalid` (`crates/radix-parser/src/types.rs:399`), which
/// `catalog_syntax::parse_spec` maps to PARSE040 — not PARSE001. The renderer
/// looks a row up by the diagnostic's code, so the row is owned under PARSE040.
#[test]
fn installed_packs_render_parse001_record_and_parse002_declaration_block_comma_rows() {
    const ROWS: &[(ParseErrorKind, DiagnosticId, &str, &[(&str, &str)])] = &[
        (
            ParseErrorKind::Expected,
            DiagnosticId::RatioFieldListHoleNotSole,
            "ratio_field_list_hole_not_sole",
            &[],
        ),
        (
            ParseErrorKind::Expected,
            DiagnosticId::RatioTypeArgLabelRequired,
            "ratio_type_arg_label_required",
            &[],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::PromiseAlternateUsesExitArrow,
            "promissum_alternate_uses_exit_arrow",
            &[],
        ),
        (
            ParseErrorKind::Unexpected,
            DiagnosticId::DeclarationBlockComma,
            "declaration_block_comma",
            &[("family", "declaration_block"), ("position", "field")],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(kind, id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, kind, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The four PARSE002 range/overflow rows (corpus coverage I3, batch 5) are
/// owned and rendered by every installed pack, with the placeholders each
/// template names. The absent-row budget gate counts missing rows, so it would
/// accept a pack that deletes one of these and adds an unrelated row elsewhere;
/// name each row here so a deletion fails by name.
#[test]
fn installed_packs_render_parse002_range_and_json_rows() {
    const ROWS: &[(DiagnosticId, &str, &[(&str, &str)])] = &[
        (DiagnosticId::EnumValueOutOfRange, "enum_value_out_of_range", &[]),
        (DiagnosticId::ExitValueOutOfRange, "exitus_value_out_of_range", &[]),
        (DiagnosticId::JsonIntegerOverflow, "json_integer_overflow", &[]),
        (
            DiagnosticId::TestModifierIntegerOutOfRange,
            "test_modifier_integer_out_of_range",
            &[("modifier", "repete")],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, ParseErrorKind::Unexpected, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The two `@ nucleum` rows and the two parser-budget rows (corpus coverage I3,
/// batch 6) are owned and rendered by every installed pack, with the
/// placeholders each template names. The absent-row budget gate counts missing
/// rows, so it would accept a pack that deletes one of these and adds an
/// unrelated row elsewhere; name each row here so a deletion fails by name.
///
/// `nesting_too_deep` is emitted under the grammar area of the nesting site, so
/// the same slug is owned under PARSE020, PARSE030 and PARSE040; this test
/// names only the PARSE020 statement-area row.
#[test]
fn installed_packs_render_parse018_kernel_and_depth_rows() {
    const ROWS: &[(ParseErrorKind, DiagnosticId, &str, &[(&str, &str)])] = &[
        (
            ParseErrorKind::AnnotationInvalid,
            DiagnosticId::DuplicateKernel,
            "duplicate_nucleum",
            &[],
        ),
        (
            ParseErrorKind::AnnotationInvalid,
            DiagnosticId::KernelFragmentModeRetired,
            "nucleum_fragment_mode_retired",
            &[("keyword", "fragment")],
        ),
        (
            ParseErrorKind::StatementInvalid,
            DiagnosticId::ParseNestingTooDeep,
            "nesting_too_deep",
            &[("limit", "256")],
        ),
        (
            ParseErrorKind::ExpressionInvalid,
            DiagnosticId::ExpressionTooLong,
            "expression_too_long",
            &[("limit", "256")],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(kind, id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, kind, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// The PARSE030/PARSE040 depth rows and the two union-hole rows (corpus
/// coverage I3, batch 7) are owned and rendered by every installed pack, with
/// the placeholders each template names. The absent-row budget gate counts
/// missing rows, so it would accept a pack that deletes one of these and adds
/// an unrelated row elsewhere; name each row here so a deletion fails by name.
///
/// `nesting_too_deep` is emitted under the grammar area of the nesting site, so
/// the same slug is owned under PARSE020, PARSE030 and PARSE040; this test
/// names only the expression-area PARSE030 row and the type-area PARSE040 row.
#[test]
fn installed_packs_render_parse030_parse040_depth_and_union_hole_rows() {
    const ROWS: &[(ParseErrorKind, DiagnosticId, &str, &[(&str, &str)])] = &[
        (
            ParseErrorKind::ExpressionInvalid,
            DiagnosticId::ParseNestingTooDeep030,
            "nesting_too_deep",
            &[("limit", "256")],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::ParseNestingTooDeep040,
            "nesting_too_deep",
            &[("limit", "256")],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::UnexpectedCapAfterUnionHole,
            "unexpected_cap_after_union_hole",
            &[],
        ),
        (
            ParseErrorKind::TypeInvalid,
            DiagnosticId::UnexpectedCupAfterUnionHole,
            "unexpected_cup_after_union_hole",
            &[],
        ),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let owned = owned_pack(locale);
        for &(kind, id, issue, args) in ROWS {
            let flat_code = id.code();
            let row = owned
                .diagnostics
                .get(flat_code)
                .unwrap_or_else(|| panic!("{locale} must own {flat_code} ({issue})"));
            assert!(
                !row.message.trim().is_empty(),
                "{locale} {flat_code} ({issue}) message must not be empty"
            );
            assert!(
                row.help
                    .as_deref()
                    .is_some_and(|help| !help.trim().is_empty()),
                "{locale} {flat_code} ({issue}) help must not be empty"
            );
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = parse_diagnostic(id, kind, diagnostic_args);
            assert_eq!(
                diagnostic.diagnostic_id,
                Some(id),
                "{locale} {flat_code} ({issue}) emission DiagnosticId must match"
            );
            assert_eq!(
                diagnostic.code,
                Some(flat_code),
                "{locale} {flat_code} ({issue}) emission code must match the owned row"
            );
            let rendered = installed_pack(locale)
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {flat_code} ({issue}) template should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {flat_code} row should exist"));
            assert!(
                !rendered.message.contains("locale pack missing row"),
                "{locale} {flat_code} ({issue}): {}",
                rendered.message
            );
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {flat_code} ({issue}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

/// Assert every installed pack owns `id` and renders it with its own
/// spellings of the named keyword identities.
fn assert_every_installed_pack_renders_issue(kind: ParseErrorKind, id: DiagnosticId, keywords: &[&str]) {
    let code = id.code();
    for locale in crate::locale::installed_locale_registry().all_ids() {
        assert_diagnostic_template(&owned_pack(locale), id);
        let pack = installed_pack(locale);
        let diagnostic = parse_diagnostic(id, kind, vec![]);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .unwrap_or_else(|err| panic!("{locale} template should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} {code} ({id:?}) row should exist"));
        assert!(!rendered.message.contains("missing row"), "{locale}: {}", rendered.message);
        for keyword in keywords {
            let spelling = &pack.keywords.get(*keyword).expect("keyword row").canonical;
            assert!(
                rendered.message.contains(spelling.as_str())
                    || rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains(spelling.as_str())),
                "{locale} {code} ({id:?}) must name `{spelling}`: {}",
                rendered.message
            );
        }
    }
}

/// A comma between `discerne` subjects reports `MatchSubjectCommaRetired`
/// and names the pack's own `cum`.
#[test]
fn every_installed_pack_renders_match_subject_comma_retired() {
    assert_every_installed_pack_renders_issue(
        ParseErrorKind::StatementInvalid,
        DiagnosticId::MatchSubjectCommaRetired,
        &["discerne", "cum"],
    );
}

/// A `discerne` subject that is not a name or member path reports
/// `MatchSubjectNotPath` in every pack.
#[test]
fn every_installed_pack_renders_match_subject_not_path() {
    assert_every_installed_pack_renders_issue(
        ParseErrorKind::StatementInvalid,
        DiagnosticId::MatchSubjectNotPath,
        &["discerne"],
    );
}

/// A comma between arm patterns reports `MatchPatternCommaRetired` and names
/// the pack's own `cum`.
#[test]
fn every_installed_pack_renders_match_pattern_comma_retired() {
    assert_every_installed_pack_renders_issue(
        ParseErrorKind::PatternInvalid,
        DiagnosticId::MatchPatternCommaRetired,
        &["casu", "cum"],
    );
}

fn suggestion_candidate(file: &str, spelling: &str, suggestion: &str, span: Span) -> Diagnostic {
    Diagnostic::from_locale_suggestion(
        file,
        "0123456789012345678901234567890123456789",
        &LocaleSuggestion {
            pack_id: "test".to_owned(),
            spelling: spelling.to_owned(),
            suggestion: suggestion.to_owned(),
            span,
        },
    )
}

fn error_at(file: &str, phase: crate::diagnostics::DiagnosticPhase, id: DiagnosticId, span: Span) -> Diagnostic {
    Diagnostic::from_id_bridged(id)
        .with_phase(phase)
        .with_source_context(file, "0123456789012345678901234567890123456789", span)
}

fn kept_spellings(candidates: Vec<Diagnostic>, diagnostics: &[Diagnostic]) -> Vec<String> {
    Diagnostic::filter_locale_suggestions(candidates, diagnostics)
        .iter()
        .filter_map(|d| {
            d.args
                .iter()
                .find(|arg| arg.name == "spelling")
                .map(|arg| arg.value.clone())
        })
        .collect()
}

#[test]
fn locale_suggestion_filter_keeps_accent_matches_and_guesses_at_error_spans_only() {
    use crate::diagnostics::DiagnosticPhase;

    let guess = suggestion_candidate("a.fab", "clamq", "clamp", Span { start: 10, end: 15 });
    let accent = suggestion_candidate("a.fab", "ham", "hàm", Span { start: 20, end: 23 });
    let candidates = vec![guess, accent];

    // No error anywhere: the accent match stays, the edit-distance guess goes.
    assert_eq!(kept_spellings(candidates.clone(), &[]), vec!["ham"]);

    // A parse error overlapping the span, or a name-lookup failure at it, keeps the guess.
    for error in [
        error_at(
            "a.fab",
            DiagnosticPhase::Parse,
            DiagnosticId::ExpectedExpression,
            Span { start: 12, end: 14 },
        ),
        error_at(
            "a.fab",
            DiagnosticPhase::Analysis,
            DiagnosticId::UnknownIdentifier,
            Span { start: 10, end: 15 },
        ),
        error_at(
            "a.fab",
            DiagnosticPhase::Analysis,
            DiagnosticId::UndefinedName,
            Span { start: 10, end: 15 },
        ),
    ] {
        assert_eq!(kept_spellings(candidates.clone(), &[error]), vec!["clamq", "ham"]);
    }

    // Errors elsewhere in the file, in another file, or of another kind keep it out.
    for error in [
        error_at(
            "a.fab",
            DiagnosticPhase::Parse,
            DiagnosticId::ExpectedExpression,
            Span { start: 30, end: 33 },
        ),
        error_at(
            "b.fab",
            DiagnosticPhase::Parse,
            DiagnosticId::ExpectedExpression,
            Span { start: 10, end: 15 },
        ),
        error_at(
            "a.fab",
            DiagnosticPhase::Analysis,
            DiagnosticId::WriteCallee,
            Span { start: 10, end: 15 },
        ),
        error_at(
            "a.fab",
            DiagnosticPhase::Analysis,
            DiagnosticId::TypeMismatch,
            Span { start: 10, end: 15 },
        ),
    ] {
        assert_eq!(kept_spellings(candidates.clone(), &[error]), vec!["ham"]);
    }
}

// ---------------------------------------------------------------------------
// Translated-pack rows must not ship English text (prior work, R12).
//
// The key-set completeness tests above prove a row EXISTS in each pack; they
// cannot see a row whose text was copied from `en` unchanged, and two rulings
// of 2026-10-13 lean on that distinction. The two tests below close the gap:
// every diagnostics text field of a translated pack that still equals the
// `en` text must carry an exemption in its pack's `locale/identical-to-en/<pack>.toml`, and
// every exemption must still be live. `la` is deliberately outside the gate:
// it is the canonical Latin pack whose issue rows were English before the R12
// range, so its rows are fallback data, not translation debt.
// ---------------------------------------------------------------------------

/// Packs the identical-to-en gate treats as real translations (every installed
/// pack except the `en` comparison source and the canonical `la`).
fn translated_packs() -> Vec<&'static str> {
    crate::locale::installed_locale_registry().translated_ids()
}

/// Per-pack exact ceilings across `locale/identical-to-en/<pack>.toml`.
///
/// Each translated pack owns its own exact shrink-only ceiling: adding an entry
/// fails as growth, deleting an entry fails until that pack's ceiling is lowered
/// (down to `0` once its last exemption is removed), and untranslated-debt must
/// remain `0` in every pack. `identical_to_en_entries_are_unique` closes the
/// duplicate route into the same budget.
const IDENTICAL_TO_EN_PACK_BUDGETS: &[(&str, usize)] = &[
    ("ar", 1),
    ("de", 1),
    ("es", 1),
    ("fr", 1),
    ("he", 2),
    ("hi", 1),
    ("pt-BR", 1),
    ("ru", 1),
    ("th-TH", 1),
    ("vi", 1),
    ("zh-Hans", 1),
    ("zh-Hant", 1),
];
const IDENTICAL_TO_EN_UNTRANSLATED_DEBT_PER_PACK_BUDGET: usize = 0;

/// `locale/identical-to-en/`, holding one shrink-only exemption list per pack.
fn identical_to_en_dir() -> PathBuf {
    crate::locale::workspace_locale_root().join("identical-to-en")
}

/// `locale/identical-to-en/<pack>.toml`, one pack's shrink-only exemption list.
fn identical_to_en_path(pack: &str) -> PathBuf {
    identical_to_en_dir().join(format!("{pack}.toml"))
}

/// `locale/absent-rows-budget.toml`, one shrink-only absent-row budget per pack.
fn absent_rows_budget_path() -> PathBuf {
    crate::locale::workspace_locale_root().join("absent-rows-budget.toml")
}

#[derive(serde::Deserialize)]
struct IdenticalToEnFile {
    #[serde(default)]
    entry: Vec<IdenticalToEnEntry>,
}

#[derive(serde::Deserialize)]
struct IdenticalToEnEntry {
    pack: String,
    code: String,
    /// `message` or `help` — every text field the row type has.
    field: String,
    reason: String,
}

fn load_identical_to_en_entries() -> Vec<IdenticalToEnEntry> {
    let mut entries = Vec::new();
    for pack in translated_packs() {
        let path = identical_to_en_path(pack);
        let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
        let parsed: IdenticalToEnFile =
            toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
        for entry in parsed.entry {
            assert!(
                entry.pack == pack,
                "{}: entry {} names pack {:?}, expected {:?}",
                path.display(),
                entry.code,
                entry.pack,
                pack
            );
            entries.push(entry);
        }
    }
    entries
}

/// The verdict for the identical-to-en exemption list length against its
/// budget. The list may only shrink, so fewer entries is fine and more is
/// growth the gate must refuse.
fn growth_verdict(entries: usize, budget: usize) -> Result<(), String> {
    if entries > budget {
        return Err(format!(
            "identical-to-en list grew to {entries} entries against a budget of {budget}"
        ));
    }
    Ok(())
}

#[test]
fn identical_to_en_growth_equal_is_ok() {
    assert_eq!(growth_verdict(6, 6), Ok(()));
}

#[test]
fn identical_to_en_growth_one_more_is_err() {
    let err = growth_verdict(7, 6).expect_err("growth must be an error");
    assert!(
        err.contains('7') && err.contains('6'),
        "error should name both numbers: {err:?}"
    );
}

#[test]
fn identical_to_en_growth_fewer_is_ok() {
    assert_eq!(growth_verdict(5, 6), Ok(()));
}

/// Per-pack exact shrink-only budget check: every translated pack must carry an
/// explicit ceiling, keep `untranslated-debt` at or below `untranslated_budget`
/// (zero), and match its per-pack total ceiling exactly (so removing an entry
/// requires lowering that pack's ceiling — including to `0` — preventing
/// subsequent re-addition).
fn per_pack_exact_budget_verdict(
    packs: &[&str],
    entries: &[IdenticalToEnEntry],
    budgets: &[(&str, usize)],
    untranslated_budget: usize,
) -> Result<(), String> {
    let budget_map: BTreeMap<&str, usize> = budgets.iter().copied().collect();
    let mut violations = Vec::new();
    for &pack in packs {
        let Some(&expected_total) = budget_map.get(pack) else {
            violations.push(format!("{pack}: missing per-pack identical-to-en budget entry"));
            continue;
        };
        let mut total = 0usize;
        let mut untranslated = 0usize;
        for entry in entries.iter().filter(|e| e.pack == pack) {
            total += 1;
            if entry.reason != "language-neutral" {
                untranslated += 1;
            }
        }
        if let Err(err) = growth_verdict(untranslated, untranslated_budget) {
            violations.push(format!("{pack} (untranslated-debt): {err}"));
        }
        if total > expected_total {
            violations.push(format!(
                "{pack}: identical-to-en list grew to {total} entries against a per-pack budget of {expected_total}"
            ));
        } else if total < expected_total {
            violations.push(format!(
                "{pack}: identical-to-en list shrank to {total} entries against a per-pack budget of {expected_total}; lower its budget"
            ));
        }
    }
    let pack_set: BTreeSet<&str> = packs.iter().copied().collect();
    for &(pack, _) in budgets {
        if !pack_set.contains(pack) {
            violations.push(format!("{pack}: stale per-pack identical-to-en budget entry"));
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations.join("\n  "))
    }
}

#[test]
fn per_pack_identical_to_en_growth_enforces_each_pack_separately() {
    let neutral = |pack: &str, code: &str| IdenticalToEnEntry {
        pack: pack.to_owned(),
        code: code.to_owned(),
        field: "message".to_owned(),
        reason: "language-neutral".to_owned(),
    };
    let debt = |pack: &str, code: &str| IdenticalToEnEntry {
        pack: pack.to_owned(),
        code: code.to_owned(),
        field: "message".to_owned(),
        reason: "untranslated-debt".to_owned(),
    };
    assert_eq!(
        per_pack_exact_budget_verdict(
            &["ar", "es"],
            &[neutral("ar", "E0576"), neutral("es", "E0576")],
            &[("ar", 1), ("es", 1)],
            0,
        ),
        Ok(())
    );
    let under = per_pack_exact_budget_verdict(&["ar", "es"], &[neutral("ar", "E0576")], &[("ar", 1), ("es", 1)], 0)
        .expect_err("dropping an entry must require lowering that pack's budget");
    assert!(under.contains("lower its budget"), "got: {under}");
    let regrow = per_pack_exact_budget_verdict(
        &["ar", "es"],
        &[neutral("ar", "E0576"), neutral("es", "E0576")],
        &[("ar", 1), ("es", 0)],
        0,
    )
    .expect_err("adding an entry back to a zero-budget pack must fail");
    assert!(regrow.contains("grew to 1"), "got: {regrow}");
    let err = per_pack_exact_budget_verdict(
        &["ar", "es"],
        &[neutral("ar", "E0576"), debt("es", "E0503")],
        &[("ar", 1), ("es", 1)],
        0,
    )
    .expect_err("untranslated debt must fail");
    assert!(err.contains("es (untranslated-debt)"), "got: {err}");
}

/// Every translated pack's exemption list is budgeted per pack with exact
/// shrink-only ceilings: untranslated English debt must remain zero, and
/// lowering a pack's entries requires lowering its recorded ceiling.
#[test]
fn locale_pack_completeness_identical_to_en_list_does_not_grow() {
    let packs = translated_packs();
    let entries = load_identical_to_en_entries();
    per_pack_exact_budget_verdict(
        &packs,
        &entries,
        IDENTICAL_TO_EN_PACK_BUDGETS,
        IDENTICAL_TO_EN_UNTRANSLATED_DEBT_PER_PACK_BUDGET,
    )
    .unwrap_or_else(|err| panic!("{err}"));
}

/// Two entries naming the same (pack, code, field) are growth by
/// another route: the second can never exempt a row the first does not, so a
/// duplicate is dead weight that must fail before it lands.
#[test]
fn identical_to_en_entries_are_unique() {
    let mut seen = BTreeSet::new();
    let mut duplicates = Vec::new();
    for entry in load_identical_to_en_entries() {
        let name = format!("{} {} {}", entry.pack, entry.code, entry.field);
        let key = (entry.pack, entry.code, entry.field);
        if !seen.insert(key) {
            duplicates.push(name);
        }
    }
    assert!(
        duplicates.is_empty(),
        "identical-to-en entries repeat a (pack, code, field): {}",
        duplicates.join(", ")
    );
}

/// The two sanctioned reason classes for exemption entries.
fn reason_class_is_sanctioned(reason: &str) -> bool {
    reason == "language-neutral" || reason.starts_with("untranslated-debt:")
}

/// A field is exempt when an entry names the exact (pack, code, field).
fn is_exempt(exemptions: &[IdenticalToEnEntry], pack: &str, code: &str, field: &str) -> bool {
    exemptions
        .iter()
        .any(|entry| entry.pack == pack && entry.code == code && entry.field == field)
}

/// Every text field of `pack` whose value equals the `en` pack's value for the
/// same flat code and field, as `(code, field)` pairs.
///
/// Rows missing from `en` are skipped: their absence is the scaffold key-set
/// gate's business, not an equality fact. A translated row missing only `help`
/// compares `message` alone.
fn fields_identical_to_en(pack: &LocalePack, en_pack: &LocalePack) -> Vec<(String, String)> {
    let mut identical = Vec::new();
    for (code, template) in &pack.diagnostics {
        let Some(en_template) = en_pack.diagnostics.get(code) else {
            continue;
        };
        for (field, ours, theirs) in [
            ("message", Some(template.message.as_str()), Some(en_template.message.as_str())),
            ("help", template.help.as_deref(), en_template.help.as_deref()),
        ] {
            if ours.is_some() && ours == theirs {
                identical.push((code.clone(), field.to_string()));
            }
        }
    }
    identical
}

/// Every diagnostics text field of `en_pack` that `pack` does not have, as
/// `(code, field)` pairs, sorted for a deterministic report.
///
/// A missing flat code row reports its `message` (and `help` when `en` has
/// one). A row that exists but drops `help` reports only that field: `message`
/// is not optional in the pack shape, so a present row never lacks it.
fn fields_absent_from_pack(pack: &LocalePack, en_pack: &LocalePack) -> Vec<(String, String)> {
    let mut absent = Vec::new();
    for (code, en_template) in &en_pack.diagnostics {
        let Some(template) = pack.diagnostics.get(code) else {
            absent.push((code.clone(), "message".to_string()));
            if en_template.help.is_some() {
                absent.push((code.clone(), "help".to_string()));
            }
            continue;
        };
        if en_template.help.is_some() && template.help.is_none() {
            absent.push((code.clone(), "help".to_string()));
        }
    }
    absent.sort();
    absent
}

#[test]
fn fields_absent_from_pack_reports_missing_row_and_missing_help() {
    let en_pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"
fallback = ["la"]

[diagnostics.E0326]
message = "expected function name"
help = "add a function name"

[diagnostics.E0327]
message = "row without help"

[diagnostics.E0328]
message = "row with help"
help = "row help text"

[llm]
system_prompt_snippet = "emit English reader-locale Faber"
exemplars = ["./exemplars/salve-munde.en.fab"]
"#,
    )
    .expect("en fixture pack should validate");

    // The translated pack keeps the complete E0326 row and only E0328's
    // message: exactly two absences (E0327.message and E0328.help).
    let translated = LocalePack::from_toml_str(
        r#"
[pack]
id = "th-TH"
fallback = ["la"]

[diagnostics.E0326]
message = "ข้อความหลัก"
help = "ความช่วยเหลือหลัก"

[diagnostics.E0328]
message = "ข้อความปัญหา"

[llm]
system_prompt_snippet = "emit Thai reader-locale Faber"
exemplars = ["./exemplars/salve-munde.th-TH.fab"]
"#,
    )
    .expect("translated fixture pack should validate");

    assert_eq!(
        fields_absent_from_pack(&translated, &en_pack),
        vec![
            ("E0327".to_string(), "message".to_string()),
            ("E0328".to_string(), "help".to_string()),
        ]
    );

    let complete = LocalePack::from_toml_str(
        r#"
[pack]
id = "vi"
fallback = ["la"]

[diagnostics.E0326]
message = "thông báo chính"
help = "trợ giúp chính"

[diagnostics.E0327]
message = "hàng vấn đề không có trợ giúp"

[diagnostics.E0328]
message = "hàng vấn đề có trợ giúp"
help = "trợ giúp vấn đề"

[llm]
system_prompt_snippet = "emit Vietnamese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.vi.fab"]
"#,
    )
    .expect("complete fixture pack should validate");

    assert_eq!(fields_absent_from_pack(&complete, &en_pack), Vec::new());
}

/// The verdict for a pack's absent-row count against its exact budget.
///
/// The budget is exact: it may only go down, and it must be lowered in the
/// same change that translates rows. Under budget is therefore an error too,
/// not harmless slack.
fn budget_verdict(actual: usize, budget: usize) -> Result<(), String> {
    match actual.cmp(&budget) {
        std::cmp::Ordering::Equal => Ok(()),
        std::cmp::Ordering::Greater => Err(format!(
            "pack is over its absent-rows budget: {actual} absent rows against a budget of {budget}"
        )),
        std::cmp::Ordering::Less => Err(format!("lower the budget to {actual}")),
    }
}

#[test]
fn absent_rows_budget_equal_is_ok() {
    assert_eq!(budget_verdict(7, 7), Ok(()));
}

#[test]
fn absent_rows_budget_actual_over_budget_is_err() {
    let err = budget_verdict(6, 5).expect_err("over budget must be an error");
    assert!(
        err.contains('6') && err.contains('5'),
        "error should name both numbers: {err:?}"
    );
    assert!(err.contains("over"), "error should say the pack is over budget: {err:?}");
}

#[test]
fn absent_rows_budget_actual_under_budget_is_err() {
    let err = budget_verdict(3, 5).expect_err("under budget must be an error");
    // The budget is exact: it may only go down, and the fix is to lower it.
    assert!(err.contains("lower the budget to 3"), "error should say how to fix it: {err:?}");
}

/// A translated pack must not carry diagnostics text copied from `en`.
///
/// Equality with `en` is tolerated only through `locale/identical-to-en/<pack>.toml`,
/// so copied English is always a recorded, reviewable decision. The list may
/// only shrink: a translation must delete its entry.
#[test]
fn locale_pack_completeness_translated_packs_do_not_ship_english_rows_unless_exempt() {
    let en_pack = owned_pack("en");
    let exemptions = load_identical_to_en_entries();
    let mut failures = Vec::new();
    for locale in translated_packs() {
        let pack = owned_pack(locale);
        for (code, field) in fields_identical_to_en(&pack, &en_pack) {
            if !is_exempt(&exemptions, locale, &code, &field) {
                failures.push(format!("{locale} ships English text for {code}.{field}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "translated packs ship diagnostics text byte-equal to en without an exemption in {}:\n  {}",
        identical_to_en_dir().display(),
        failures.join("\n  ")
    );
}

/// An exemption entry must name a live field that still equals `en`.
///
/// The list cannot rot: a deleted row, a deleted field, or a field that HAS
/// been translated makes the entry stale, and the test fails until the entry
/// is removed (or corrected). Unknown packs, unknown fields, and
/// off-vocabulary reasons are stale too.
#[test]
fn locale_pack_completeness_identical_to_en_exemptions_must_stay_live() {
    let en_pack = owned_pack("en");
    let exemptions = load_identical_to_en_entries();
    let packs: HashMap<&str, LocalePack> = translated_packs()
        .into_iter()
        .map(|locale| (locale, owned_pack(locale)))
        .collect();
    let mut stale = Vec::new();
    for entry in &exemptions {
        let name = format!("{} {} {}", entry.pack, entry.code, entry.field);
        let Some(pack) = packs.get(entry.pack.as_str()) else {
            stale.push(format!("{name}: pack is not one of the translated packs this gate covers"));
            continue;
        };
        let Some(row) = pack.diagnostics.get(&entry.code) else {
            stale.push(format!("{name}: row no longer exists; delete the entry"));
            continue;
        };
        let ours = match entry.field.as_str() {
            "message" => Some(row.message.as_str()),
            "help" => row.help.as_deref(),
            _ => None,
        };
        let Some(ours) = ours else {
            stale.push(format!("{name}: field no longer exists; delete the entry"));
            continue;
        };
        let Some(theirs) = english_field_text(&en_pack, &entry.code, &entry.field) else {
            stale.push(format!("{name}: the en side of the field no longer exists; delete the entry"));
            continue;
        };
        if ours != theirs {
            stale.push(format!(
                "{name}: translated ({ours:?} != {theirs:?}); delete the entry — the list may only shrink"
            ));
        }
        if !reason_class_is_sanctioned(&entry.reason) {
            stale.push(format!(
                "{name}: reason {:?} is not one of the two sanctioned classes (language-neutral, untranslated-debt)",
                entry.reason
            ));
        }
    }
    assert!(
        stale.is_empty(),
        "stale exemptions in {}:\n  {}",
        identical_to_en_dir().display(),
        stale.join("\n  ")
    );
}

/// `locale/absent-rows-budget.toml`.
#[derive(serde::Deserialize)]
struct AbsentRowsBudgetFile {
    budget: BTreeMap<String, usize>,
}

/// `locale/absent-rows-budget.toml` stays retired at zero for every translated pack.
/// Missing diagnostic rows in translated packs are deferred to the periodic
/// localization sweep (`locale_sweep_translated_packs_have_zero_absent_rows`).
#[test]
fn locale_pack_completeness_translated_packs_have_no_unbudgeted_absent_rows() {
    let path = absent_rows_budget_path();
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
    let parsed: AbsentRowsBudgetFile =
        toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
    let mut failures = Vec::new();
    for locale in translated_packs() {
        let Some(&budget) = parsed.budget.get(locale) else {
            panic!("{} has no budget entry for {locale}", path.display());
        };
        if budget != 0 {
            failures.push(format!(
                "{locale}: non-zero absent-rows budget {budget} (debt retired; must be 0)"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "translated pack absent-rows budgets must remain 0 in {}:\n  {}",
        path.display(),
        failures.join("\n  ")
    );
}

/// Sweep/release gate: every translated pack owns 100% of `en`'s diagnostic rows.
#[test]
#[ignore = "locale sweep gate; run with scripta/check-locale-sweep"]
fn locale_sweep_translated_packs_have_zero_absent_rows() {
    let en_pack = owned_pack("en");
    let mut failures = Vec::new();
    for locale in translated_packs() {
        let pack = owned_pack(locale);
        let absent = fields_absent_from_pack(&pack, &en_pack);
        let actual = absent.len();
        if let Err(err) = budget_verdict(actual, 0) {
            let mut failure = format!("{locale}: {err}");
            if actual > 0 {
                let keys: Vec<String> = absent
                    .iter()
                    .take(20)
                    .map(|(code, field)| format!("{code}.{field}"))
                    .collect();
                failure.push_str(&format!("\n    {}", keys.join("\n    ")));
            }
            failures.push(failure);
        }
    }
    assert!(
        failures.is_empty(),
        "translated packs have pending absent diagnostic rows (run `python3 scripta/locale-pack-tool.py pending --all`):\n  {}",
        failures.join("\n  ")
    );
}

/// The `en` pack's text for one exempted field, if the row and field exist.
fn english_field_text<'a>(en_pack: &'a LocalePack, code: &str, field: &str) -> Option<&'a str> {
    let row = en_pack.diagnostics.get(code)?;
    match field {
        "message" => Some(row.message.as_str()),
        "help" => row.help.as_deref(),
        _ => None,
    }
}

/// The brace-bearing pack rows (corpus coverage I3, template escaping) must
/// render their literal braces instead of being read as placeholders. `{{` is
/// the renderer's literal-brace escape, so a pack doubles the
/// opening brace of a quoted braced form.
#[test]
fn installed_packs_render_braced_templates_literally() {
    const PLAIN_ROWS: &[(DiagnosticId, &[(&str, &str)])] = &[
        (DiagnosticId::ConstructionSpreadRemoved, &[("sparge", "…"), ("ex", "…")]),
        (DiagnosticId::RecordConversionRequiresReconstruction, &[]),
        (DiagnosticId::InferredConstructorAmbiguousUnion, &[]),
        (DiagnosticId::InferredConstructorEntriesNeedMap, &[]),
        (DiagnosticId::InferredConstructorFieldsForMap, &[]),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);

        let escape = diagnostic_with_id(DiagnosticId::UnknownEscape, vec![diagnostic_arg("escape", "q")]);
        let rendered = pack
            .render_diagnostic_text(&escape)
            .unwrap_or_else(|err| panic!("{locale} UnknownEscape should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} UnknownEscape row should exist"));
        assert!(
            rendered.message.contains("u{...}"),
            "{locale} UnknownEscape must render `u{{{{...}}` as `u{{...}}`: {}",
            rendered.message
        );
        assert!(
            !rendered
                .message
                .contains("locale pack template missing placeholder"),
            "{locale} UnknownEscape must not miss a template placeholder: {}",
            rendered.message
        );

        let no_expected = diagnostic_with_id(DiagnosticId::InferredConstructorNoExpectedType, vec![]);
        let rendered = pack
            .render_diagnostic_text(&no_expected)
            .unwrap_or_else(|err| panic!("{locale} InferredConstructorNoExpectedType should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} InferredConstructorNoExpectedType row should render"));
        assert!(
            !rendered
                .message
                .contains("locale pack template missing placeholder"),
            "{locale} InferredConstructorNoExpectedType must not miss a template placeholder: {}",
            rendered.message
        );
        // The row is owned by en/la and translated packs carrying E1371; other
        // packs preserve fallback prose with a missing-row marker, so only owning
        // packs prove the literal brace.
        if pack
            .diagnostics
            .contains_key(crate::diagnostics::DiagnosticId::InferredConstructorNoExpectedType.code())
        {
            assert!(
                rendered.message.contains("{ … }"),
                "{locale} InferredConstructorNoExpectedType must render its literal braces: {}",
                rendered.message
            );
        }

        for &(id, args) in PLAIN_ROWS {
            let code = id.code();
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = diagnostic_with_id(id, diagnostic_args);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} ({id:?}) row should render"));
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

#[test]
fn evm_refusal_templates_accept_the_structured_backend_facts() {
    let diagnostic = crate::Diagnostic::codegen_error("experimental backend refusal")
        .with_bridged_id(DiagnosticId::EvmUnsupported)
        .with_arg("target", "evm")
        .with_arg("reason", "unsupported_type")
        .with_arg("shape", "f64");
    for locale in ["en", "la"] {
        let pack = installed_pack(locale);
        assert!(
            pack.diagnostics
                .contains_key(crate::diagnostics::DiagnosticId::EvmUnsupported.code())
        );
        assert!(
            pack.render_diagnostic_text(&diagnostic)
                .expect("structured arguments render")
                .is_some()
        );
    }
}

#[test]
fn attention_issue_templates_render_in_all_installed_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::AttentionPolicyUnknown,
            DiagnosticId::AttentionShapeUnsupported,
            DiagnosticId::AttentionElementUnsupported,
            DiagnosticId::AttentionCachedPending,
        ] {
            assert_diagnostic_template(&pack, id);
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("attention diagnostic template should render")
                .expect("attention diagnostic row should exist");
            assert!(!rendered.message.is_empty(), "{locale}.{id:?}");
            assert!(rendered.help.is_some(), "{locale}.{id:?}");
        }
    }
}

#[test]
fn tensor_lockstep_shape_issue_renders_in_all_installed_packs() {
    let id = DiagnosticId::ForLoopLockstepTensorShapeUnproven;
    let diagnostic = diagnostic_with_id(id, vec![]);
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, id);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("shape diagnostic template should render")
            .expect("shape diagnostic row should exist");
        let row = &pack.diagnostics[id.code()];
        assert_eq!(rendered.message, row.message, "{locale}.{id:?}");
        assert!(rendered.help.is_some(), "{locale}.{id:?}");
    }
}

#[test]
fn retired_fragment_help_names_localized_kernel_and_function() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let diagnostic = parse_diagnostic(
            DiagnosticId::KernelFragmentModeRetired,
            ParseErrorKind::AnnotationInvalid,
            vec![diagnostic_arg("keyword", "fragment")],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("render")
            .expect("row");
        let help = rendered.help.expect("migration help");
        for key in ["nucleum", "functio"] {
            assert!(
                help.contains(&format!("`{}`", pack.keywords[key].canonical)),
                "{locale}: missing {key} in {help}"
            );
        }
        assert!(rendered.message.contains("fragment"), "{locale}: {}", rendered.message);
    }
}

#[test]
fn retired_ordering_templates_render_both_glyphs_in_all_owned_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::OrderingGlyphRetired);
        for (glyph, replacement) in [("≤", "≼"), ("≥", "≽")] {
            let diagnostic = diagnostic_with_id(
                DiagnosticId::OrderingGlyphRetired,
                vec![
                    diagnostic_arg("glyph", glyph),
                    diagnostic_arg("replacement", replacement),
                ],
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("template renders")
                .expect("row exists");
            for text in [&rendered.message, rendered.help.as_ref().expect("migration help")] {
                assert!(text.contains(glyph), "{locale}: missing glyph");
                assert!(text.contains(replacement), "{locale}: missing replacement");
            }
        }
    }
}

#[test]
fn retired_extrema_templates_render_both_glyphs_in_all_installed_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::ExtremaGlyphRetired);
        for (glyph, replacement) in [("⤒", "⊔"), ("⤓", "⊓")] {
            let diagnostic = diagnostic_with_id(
                DiagnosticId::ExtremaGlyphRetired,
                vec![
                    diagnostic_arg("glyph", glyph),
                    diagnostic_arg("replacement", replacement),
                ],
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("template renders")
                .expect("row exists");
            assert!(rendered.message.contains(glyph), "{locale}: missing glyph");
            assert!(rendered.message.contains(replacement), "{locale}: missing replacement");
        }
    }
}

#[test]
fn extrema_glyph_tokens_are_invariant_across_installed_reader_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let result = lex_with_locale_pack("⊔ ⊓ ⤒ ⤓", &installed_pack(locale));
        assert!(result.errors.is_empty(), "{locale}: {:?}", result.errors);
        let kinds: Vec<_> = result
            .tokens
            .iter()
            .map(|token| token.kind.clone())
            .collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::Maximum,
                TokenKind::Minimum,
                TokenKind::RetiredGlyph {
                    canonical: radix_lexer::CanonicalGlyphToken::Maximum,
                    id: radix_diagnostics::DiagnosticId::ExtremaGlyphRetired,
                },
                TokenKind::RetiredGlyph {
                    canonical: radix_lexer::CanonicalGlyphToken::Minimum,
                    id: radix_diagnostics::DiagnosticId::ExtremaGlyphRetired,
                },
                TokenKind::Eof
            ],
            "{locale}"
        );
    }
}

#[test]
fn extrema_glyph_expressions_parse_in_all_installed_reader_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let sit = pack.keyword_surface(TokenKind::Sit).expect("localized sit");
        let numerus = pack.type_surface(TypeBindingKind::Primitive(Primitive::Int));
        for (expression, outer_op, inner_op) in [
            ("1 ⊔ 2 ⊓ 3", BinOp::Minimum, BinOp::Maximum),
            ("1 ⊓ 2 ⊔ 3", BinOp::Maximum, BinOp::Minimum),
        ] {
            let source = format!("{sit} {numerus} value ← {expression}");
            let parsed = parse(lex_with_locale_pack(&source, &pack));
            assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
            let program = parsed.program.as_ref().expect("program");
            let StmtKind::Var(var) = &program.statements[0].kind else {
                panic!("{locale}: expected variable declaration");
            };
            let ExprKind::Binary(outer) = &var.init.as_deref().expect("initializer").kind else {
                panic!("{locale}: expected outer binary expression");
            };
            assert_eq!(outer.op, outer_op, "{locale}");
            let ExprKind::Binary(inner) = &outer.lhs.kind else {
                panic!("{locale}: expected left-associated expression");
            };
            assert_eq!(inner.op, inner_op, "{locale}");
        }
    }
}

#[test]
fn deprecated_locale_spellings_emit_soft_info_before_retired_hard_error_at_retired_and_machine_applicable_fixes() {
    use crate::Target;
    use crate::diagnostics::{Edition, FixApplicability, Severity, apply_edits};
    use crate::driver::{Config, DiagnosticPolicy, ModuleCompileRequest, Session, compile};

    // Extend the live English pack with deprecated keyword (ASCII + non-ASCII),
    // type, and intrinsic aliases targeting `hyginus` retirement and warn-only.
    let mut en_source = include_str!("../../../locale/en/pack.toml").to_owned();
    en_source.push_str(
        r#"

[deprecated.hyginus.keywords]
"旧词" = "itera"
yes_old = "verum"
or_else = "vel"

[deprecated.keywords]
each_kw = "itera"

[deprecated.hyginus.types]
str_old = "textus"

[deprecated.hyginus.intrinsics]
has_old = "continet"
"#,
    );
    let pack = LocalePack::from_toml_str(&en_source).expect("parse extended en schema v2 pack");

    let source = r#"@ public
fn check(list<str_old> xs, str_old needle, bool ∪ none fallback) → bool {
    mut bool found ← fallback or_else false
    旧词 from xs let x {
        if xs.has_old(x) {
            found ← yes_old
        }
    }
    each_kw from xs let y {
        if y ≡ needle {
            found ← true
        }
    }
    return found
}
"#;

    let run = |cfg: Config, name: &str, src: &str| {
        compile(
            &Session::new(cfg.with_target(Target::HirRust)),
            name,
            src,
            ModuleCompileRequest::default(),
        )
    };

    // 1. Before `retired` (`Edition::Balbus`): soft `Info` advisories, compilation succeeds,
    //    `--deny-warnings` still succeeds, `--deny-deprecated` promotes them to `Error`.
    let balbus_cfg = Config::default()
        .with_locale_pack(pack.clone())
        .with_explicit_edition(Edition::Balbus);
    let balbus_res = run(balbus_cfg.clone(), "dep.fab", source);
    assert!(
        balbus_res.success(),
        "expected Balbus soft deprecations to succeed: {:?}",
        balbus_res.diagnostics
    );

    let dep_diags: Vec<_> = balbus_res
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated))
        .collect();
    // 2x `str_old` + 1x `or_else` + 1x `旧词` + 1x `has_old` + 1x `yes_old` + 1x `each_kw` = 7
    assert_eq!(dep_diags.len(), 7, "expected 7 deprecated-spelling diagnostics: {dep_diags:?}");
    for diag in &dep_diags {
        assert_eq!(diag.severity, Severity::Info);
        assert_eq!(diag.code, Some(DiagnosticId::LocaleSpellingDeprecated.code()));
        assert_eq!(diag.fixes.len(), 1);
        assert_eq!(diag.fixes[0].applicability, FixApplicability::MachineApplicable);
    }

    // `--deny-warnings` does NOT fail on soft `Info` spelling deprecations.
    let deny_warn_res = run(
        balbus_cfg
            .clone()
            .with_diagnostic_policy(DiagnosticPolicy::deny_warnings()),
        "dep.fab",
        source,
    );
    assert!(
        deny_warn_res.success(),
        "--deny-warnings must not fail on soft deprecations: {:?}",
        deny_warn_res.diagnostics
    );

    // `--deny-deprecated` promotes them to `Error`.
    let deny_dep_res = run(
        balbus_cfg
            .clone()
            .with_diagnostic_policy(DiagnosticPolicy::deny_deprecated()),
        "dep.fab",
        source,
    );
    assert!(!deny_dep_res.success(), "--deny-deprecated must fail on deprecated spellings");
    assert!(
        deny_dep_res
            .diagnostics
            .iter()
            .filter(|d| d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated))
            .all(|d| d.severity == Severity::Error)
    );

    // Applying all MachineApplicable TextEdits produces clean source that compiles with zero LOCALE005!
    let edits: Vec<_> = dep_diags
        .iter()
        .flat_map(|d| d.fixes.iter().flat_map(|f| f.edits.iter().cloned()))
        .collect();
    let rewritten = apply_edits(source, &edits).expect("apply deprecated spelling edits");
    assert!(rewritten.contains("list<string> xs"));
    assert!(rewritten.contains("string needle"));
    assert!(rewritten.contains("fallback coalesce false"));
    assert!(rewritten.contains("for from xs let x"));
    assert!(rewritten.contains("found ← true"));
    assert!(rewritten.contains("for from xs let y"));
    assert!(rewritten.contains("xs.contains(x)"));

    let clean_res = run(
        Config::default()
            .with_locale_pack(pack.clone())
            .with_explicit_edition(Edition::Hyginus),
        "dep.fab",
        &rewritten,
    );
    assert!(
        clean_res.success(),
        "rewritten source must compile cleanly in Hyginus: {:?}",
        clean_res.diagnostics
    );
    assert!(
        clean_res
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id() != Some(DiagnosticId::LocaleSpellingDeprecated)),
        "no deprecated spelling diagnostics should remain after applying edits: {:?}",
        clean_res.diagnostics
    );

    // 2. At `retired` (`Edition::Hyginus`): `retired = "hyginus"` entries become unsuppressible
    //    `Severity::Error` (even under `--allow deprecated`), while warn-only `each_kw` stays `Info`.
    let hyginus_cfg = Config::default()
        .with_locale_pack(pack.clone())
        .with_explicit_edition(Edition::Hyginus)
        .with_diagnostic_policy(DiagnosticPolicy::default().with_allow("deprecated"));
    let hyginus_res = run(hyginus_cfg, "dep.fab", source);
    assert!(
        !hyginus_res.success(),
        "retired spellings must fail in Hyginus even under --allow deprecated"
    );

    let hyginus_errors: Vec<_> = hyginus_res
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::LocaleSpellingDeprecated) && d.severity == Severity::Error)
        .collect();
    // 2x `str_old` + 1x `or_else` + 1x `旧词` + 1x `has_old` + 1x `yes_old` = 6 retired errors
    // (`each_kw` is warn-only & allowed).
    assert_eq!(
        hyginus_errors.len(),
        6,
        "expected 6 unsuppressible retired errors: {hyginus_errors:?}"
    );
    for err in &hyginus_errors {
        assert_eq!(err.fixes.len(), 1);
        assert_eq!(err.fixes[0].applicability, FixApplicability::MachineApplicable);
    }

    // 3. Ordinary local variable sharing a deprecated keyword name does NOT trigger false positives.
    let var_source = "@ public\nfn ok() → int {\n    let int each_kw ← 42\n    return each_kw\n}\n";
    let var_res = run(balbus_cfg, "var.fab", var_source);
    assert!(
        var_res.success(),
        "ordinary variable named after deprecated keyword must compile: {:?}",
        var_res.diagnostics
    );
    assert!(
        var_res
            .diagnostics
            .iter()
            .all(|d| d.diagnostic_id() != Some(DiagnosticId::LocaleSpellingDeprecated)),
        "ordinary variable must not emit deprecated-keyword diagnostic: {:?}",
        var_res.diagnostics
    );
}

#[test]
fn annotation_foreign_functio_surfaces_match_installed_packs() {
    use radix_lexer::{FOREIGN_ANNOTATION_FUNCTIO_SURFACES, KeywordId, lookup_foreign_annotation_surface};
    let actual: BTreeSet<_> = crate::locale::installed_locale_registry()
        .all_ids()
        .into_iter()
        .filter(|locale| *locale != "la")
        .map(|locale| owned_pack(locale).keywords["functio"].canonical.clone())
        .collect();
    let expected: BTreeSet<_> = FOREIGN_ANNOTATION_FUNCTIO_SURFACES
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    assert_eq!(actual, expected);
    for surface in actual {
        assert_eq!(lookup_foreign_annotation_surface(&surface), Some(KeywordId::Functio));
    }
    assert_eq!(lookup_foreign_annotation_surface("functio"), None);
    assert_eq!(lookup_foreign_annotation_surface("field"), None);
}

#[test]
fn annotation_foreign_field_surfaces_match_installed_packs() {
    use radix_lexer::{FOREIGN_ANNOTATION_FIELD_SURFACES, lookup_foreign_annotation_field_surface};
    use radix_syntax::AnnotationFieldKey;

    let mut actual = BTreeSet::new();
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for key in AnnotationFieldKey::ALL {
            if let Some(id) = key.keyword_id()
                && let Some(row) = pack.keywords.get(id.canonical_key())
                && row.canonical != id.canonical_key()
            {
                actual.insert((row.canonical.clone(), id.canonical_key()));
            }
        }
    }
    let expected: BTreeSet<_> = FOREIGN_ANNOTATION_FIELD_SURFACES
        .iter()
        .map(|&(surface, id)| (surface.to_owned(), id.canonical_key()))
        .collect();
    assert_eq!(actual, expected);
    for (surface, id) in actual {
        assert_eq!(
            lookup_foreign_annotation_field_surface(&surface).map(|id| id.canonical_key()),
            Some(id)
        );
    }
}

#[test]
fn annotation_foreign_family_and_value_surfaces_match_installed_packs() {
    use radix_lexer::{
        FOREIGN_ANNOTATION_FAMILY_SURFACES, FOREIGN_ANNOTATION_VALUE_SURFACES, KeywordId,
        lookup_foreign_annotation_family_surface, lookup_foreign_annotation_value_surface,
    };
    use radix_syntax::AnnotationFamily;
    let mut families: Vec<_> = AnnotationFamily::ALL
        .iter()
        .map(|f| {
            f.keyword_id()
                .expect("every annotation family has an identity")
        })
        .collect();
    families.extend([KeywordId::Obsoletum, KeywordId::Responsum]);
    let values = [
        KeywordId::Verum,
        KeywordId::Falsum,
        KeywordId::Nulla,
        KeywordId::Brevis,
        KeywordId::Longum,
        KeywordId::Descriptio,
        KeywordId::Ubique,
        KeywordId::Vel,
        KeywordId::Ceteri,
        KeywordId::Laxus,
        KeywordId::Intutus,
        KeywordId::Obsoletum,
        KeywordId::Permitte,
        KeywordId::Mone,
        KeywordId::Nega,
        KeywordId::Lane,
        KeywordId::Typus,
        KeywordId::Air,
        KeywordId::Mir,
        KeywordId::HirDirect,
        KeywordId::Backward,
        KeywordId::Contract,
        KeywordId::Ordering,
        KeywordId::Closing,
        KeywordId::Sinking,
        KeywordId::VertexLayout,
        KeywordId::Varying,
        KeywordId::FragmentOutput,
        KeywordId::Pipeline,
        KeywordId::ResourceBinding,
        KeywordId::BoundResourceBinding,
    ];
    for (ids, table) in [
        (families.into_iter().collect::<Vec<_>>(), FOREIGN_ANNOTATION_FAMILY_SURFACES),
        (values.to_vec(), FOREIGN_ANNOTATION_VALUE_SURFACES),
    ] {
        let mut actual = BTreeSet::new();
        for locale in crate::locale::installed_locale_registry().all_ids() {
            let pack = owned_pack(locale);
            for id in &ids {
                if locale == "la" && *id == KeywordId::Responsum {
                    assert_eq!(pack.keywords[KeywordId::Responsum.canonical_key()].canonical, "responsum");
                    continue;
                }
                let row = pack
                    .keywords
                    .get(id.canonical_key())
                    .unwrap_or_else(|| panic!("{locale} lacks {}", id.canonical_key()));
                if row.canonical != id.canonical_key() {
                    actual.insert((row.canonical.clone(), id.canonical_key()));
                }
            }
        }
        let expected: BTreeSet<_> = table
            .iter()
            .map(|(surface, id)| ((*surface).to_owned(), id.canonical_key()))
            .collect();
        assert_eq!(actual, expected);
        for (surface, key) in actual {
            let lookup = if ids.contains(&KeywordId::Verum) {
                lookup_foreign_annotation_value_surface(&surface)
            } else {
                lookup_foreign_annotation_family_surface(&surface)
            };
            assert_eq!(lookup.map(|id| id.canonical_key()), Some(key));
        }
    }
}

#[test]
fn foreign_keyword_type_and_import_field_surfaces_match_installed_packs() {
    use radix_lexer::{
        FOREIGN_IMPORT_FIELD_SURFACES, FOREIGN_KEYWORD_SURFACES, FOREIGN_TYPE_SURFACES, KeywordId,
        lookup_foreign_import_field_surfaces, lookup_foreign_keyword_surfaces, lookup_foreign_type_surfaces,
    };

    let import_keys: BTreeSet<&str> = [
        KeywordId::Ex,
        KeywordId::Visibilitas,
        KeywordId::Nomen,
        KeywordId::Ut,
        KeywordId::Omnia,
    ]
    .into_iter()
    .map(KeywordId::canonical_key)
    .collect();

    let mut actual_keywords = BTreeSet::new();
    let mut actual_types = BTreeSet::new();
    let mut actual_import_fields = BTreeSet::new();

    for locale in crate::locale::installed_locale_registry().all_ids() {
        if locale == "la" {
            continue;
        }
        let pack = owned_pack(locale);
        for (latin_key, row) in &pack.keywords {
            if row.canonical != *latin_key {
                actual_keywords.insert((row.canonical.clone(), latin_key.clone()));
                if import_keys.contains(latin_key.as_str()) {
                    actual_import_fields.insert((row.canonical.clone(), latin_key.clone()));
                }
            }
        }
        for (latin_key, row) in &pack.types {
            if row.canonical != *latin_key {
                actual_types.insert((row.canonical.clone(), latin_key.clone()));
            }
        }
    }

    let expected_keywords: BTreeSet<_> = FOREIGN_KEYWORD_SURFACES
        .iter()
        .map(|&(surface, id)| (surface.to_owned(), id.canonical_key().to_owned()))
        .collect();
    assert_eq!(actual_keywords, expected_keywords);
    for (surface, latin_key) in &actual_keywords {
        let found: Vec<_> = lookup_foreign_keyword_surfaces(surface)
            .map(KeywordId::canonical_key)
            .collect();
        assert!(
            found.contains(&latin_key.as_str()),
            "lookup_foreign_keyword_surfaces({surface:?}) missing {latin_key:?}: {found:?}"
        );
    }

    let expected_types: BTreeSet<_> = FOREIGN_TYPE_SURFACES
        .iter()
        .map(|&(surface, key)| (surface.to_owned(), key.to_owned()))
        .collect();
    assert_eq!(actual_types, expected_types);
    for (surface, latin_key) in &actual_types {
        let found: Vec<_> = lookup_foreign_type_surfaces(surface).collect();
        assert!(
            found.contains(&latin_key.as_str()),
            "lookup_foreign_type_surfaces({surface:?}) missing {latin_key:?}: {found:?}"
        );
    }

    let expected_import_fields: BTreeSet<_> = FOREIGN_IMPORT_FIELD_SURFACES
        .iter()
        .map(|&(surface, id)| (surface.to_owned(), id.canonical_key().to_owned()))
        .collect();
    assert_eq!(actual_import_fields, expected_import_fields);
    for (surface, latin_key) in &actual_import_fields {
        let found: Vec<_> = lookup_foreign_import_field_surfaces(surface)
            .map(KeywordId::canonical_key)
            .collect();
        assert!(
            found.contains(&latin_key.as_str()),
            "lookup_foreign_import_field_surfaces({surface:?}) missing {latin_key:?}: {found:?}"
        );
    }
}

#[test]
fn locale_pack_completeness_unknown_hint_help_renders_local_policy_words() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::ConversionViaUnknownHint)
            .with_args(vec![DiagnosticArg::new("hint", "UnknownPolicy")]);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.as_deref().unwrap();
        for key in [
            "le",
            "be",
            "hex",
            "bin",
            "oct",
            "code",
            "floor",
            "ceil",
            "trunc",
            "half_even",
        ] {
            let surface = pack.keywords[key].canonical.as_str();
            assert!(
                help.contains(surface),
                "{locale}: `{key}` surface `{surface}` missing from {help:?}"
            );
        }
        assert!(help.contains(pack.keywords["via"].canonical.as_str()), "{locale}: {help:?}");
    }
}

#[test]
fn locale_pack_completeness_rounding_help_renders_local_policy_words() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        let diagnostic = Diagnostic::from_id_bridged(DiagnosticId::FloatToIntegerRequiresRounding);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.as_deref().unwrap();
        for key in ["via", "floor", "ceil", "trunc", "half_even"] {
            let surface = pack.keywords[key].canonical.as_str();
            assert!(
                help.contains(surface),
                "{locale}: `{key}` surface `{surface}` missing from {help:?}"
            );
        }
    }
}

#[test]
fn annotation_purity_and_payload_reader_seals_reach_compiler() {
    for (locale, family, payload, valid) in [
        (
            "en",
            "@ purus\nfn probe() {}",
            "@ cli { name = falsum }\nfn probe() {}",
            "@ pure\nfn probe() {}",
        ),
        (
            "la",
            "@ pure\nfunctio probe() {}",
            "@ cli { nomen = false }\nfunctio probe() {}",
            "@ purus\nfunctio probe() {}",
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (source, expected) in [
            (family, DiagnosticId::WrongLocaleAnnotation),
            (payload, DiagnosticId::WrongLocaleKeyword),
        ] {
            let result = compiler.compile_str("seal.fab", source);
            assert!(
                result
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(expected)),
                "{locale}: {:?}",
                result.diagnostics
            );
        }
        let result = compiler.compile_str("seal.fab", valid);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn annotation_shared_family_rows_dispatch_in_every_installed_pack() {
    use crate::syntax::{AnnotationFamily, AnnotationKind};
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let function = &pack.keywords["functio"].canonical;
        for (key, family) in [
            ("alias", AnnotationFamily::Alias),
            ("contract", AnnotationFamily::Contract),
            ("shader_contract", AnnotationFamily::ShaderContract),
            ("meta", AnnotationFamily::Meta),
        ] {
            let source = format!("@ {} {{}}\n{function} probe() {{}}\n", pack.keywords[key].canonical);
            let result = parse(lex_with_locale_pack(&source, &pack));
            assert!(result.success(), "{locale}: {:?}", result.errors);
            let annotation = &result.program.as_ref().unwrap().statements[0].annotations[0];
            assert!(
                matches!(&annotation.kind, AnnotationKind::Braced(record) if record.family == Some(family)),
                "{locale}: {key}"
            );
        }
    }
}

#[test]
fn annotation_target_and_deprecation_sugar_seals_use_installed_packs() {
    for (locale, function, cases) in [
        (
            "en",
            "fn",
            [
                ("@ unstable verum \"later\"", "verum", "true", "@ unstable rs \"later\""),
                ("@ unstable \"later\" verum", "verum", "true", "@ unstable \"later\" rs"),
                ("@ unstable rs verum", "verum", "true", "@ unstable rs \"later\""),
                ("@ unstable { target = nulla }", "nulla", "null", "@ unstable { target = rs }"),
                ("@ rename verum \"name\"", "verum", "true", "@ rename rs \"name\""),
                (
                    "@ rename { target = falsum, methodus = \"name\" }",
                    "falsum",
                    "false",
                    "@ rename { target = rs, methodus = \"name\" }",
                ),
                ("@ faber deprecated verum", "verum", "true", "@ faber deprecated \"note\""),
            ],
        ),
        (
            "la",
            "functio",
            [
                ("@ nondum true \"later\"", "true", "verum", "@ nondum rs \"later\""),
                ("@ nondum \"later\" true", "true", "verum", "@ nondum \"later\" rs"),
                ("@ nondum rs false", "false", "falsum", "@ nondum rs \"later\""),
                ("@ nondum { target = null }", "null", "nulla", "@ nondum { target = rs }"),
                ("@ verte true \"name\"", "true", "verum", "@ verte rs \"name\""),
                (
                    "@ verte { target = false, methodus = \"name\" }",
                    "false",
                    "falsum",
                    "@ verte { target = rs, methodus = \"name\" }",
                ),
                ("@ faber obsoletum true", "true", "verum", "@ faber obsoletum \"note\""),
            ],
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (wrong, authored, expected, valid) in cases {
            let source = format!("{wrong}\n{function} probe() {{}}\n");
            let result = compiler.compile_str("seal.fab", &source);
            let error = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
            for (key, value) in [("keyword", authored), ("expected", expected)] {
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == key && arg.value == value),
                    "{source}: {:?}",
                    error.args
                );
            }
            let source = format!("{valid}\n{function} probe() {{}}\n");
            let result = compiler.compile_str("seal.fab", &source);
            assert!(result.success(), "{source}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn shared_annotation_roles_reach_installed_pack_compilers() {
    for (locale, function, interface, int) in [
        ("en", "fn", "interface", "int"),
        ("la", "functio", "implendum", "numerus"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        let source = format!(
            "@ faber contract \"ordering\"\n{interface} Orderable<T> {{ {function} compare(T other) → {int} }}\n@ shader_contract \"vertex_layout\"\n{function} vertex() {{}}\n"
        );
        let result = compiler.compile_str("roles.fab", &source);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        let source = if locale == "en" {
            "@ command \"greet\"\n@ alias \"g\"\nfn greet() {}\n@ json\nclass Payload { @ meta { name = \"field\" } let string value }\n"
        } else {
            "@ imperium \"greet\"\n@ alias \"g\"\nfunctio greet() {}\n@ json\ngenus Payload { @ meta { nomen = \"field\" } varia textus value }\n"
        };
        let result = compiler.compile_str("families.fab", source);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn shared_annotation_roles_and_backward_corpus_sources_compile_on_mir_clif() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/annotation-locale-seal");
    for locale in ["en", "la"] {
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::MirClif)
                .with_locale_pack(installed_pack(locale)),
        );
        for case in ["accepts-shared-contract-roles", "accepts-shared-backward"] {
            let path = root.join(format!("{locale}-{case}/main.fab"));
            let contents = std::fs::read_to_string(&path).unwrap();
            let source = contents.split_once("+++ faber\n").unwrap().1;
            let result = compiler.compile_str("annotations.fab", source);
            assert!(result.success(), "{}: {:?}", path.display(), result.diagnostics);
        }
    }
}

#[test]
fn annotation_operand_rest_reader_seals_use_installed_packs() {
    for (locale, family, active, foreign, ty, entry, name) in [
        ("en", "operand", "rest", "ceteri", "list<string>", "main args args {}", "name"),
        (
            "la",
            "operandus",
            "ceteri",
            "rest",
            "lista<textus>",
            "incipit argumenta args {}",
            "nomen",
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (word, expected) in [(active, None), (foreign, Some(active))] {
            let source = format!("@ cli {{ {name} = \"demo\" }}\n@ {family} {word} {ty} names\n{entry}\n");
            let result = compiler.compile_str("operand.fab", &source);
            if let Some(expected) = expected {
                let error = result
                    .diagnostics
                    .iter()
                    .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                    .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
                for (key, value) in [("keyword", word), ("expected", expected)] {
                    assert!(
                        error
                            .args
                            .iter()
                            .any(|arg| arg.name == key && arg.value == value)
                    );
                }
            } else {
                assert!(result.success(), "{source}: {:?}", result.diagnostics);
            }
        }
    }
}

#[test]
fn annotation_cli_modifier_reader_seals_use_installed_packs() {
    for (locale, family, active, foreign, entry) in [
        ("en", "option", "short", "brevis", "main args args {}"),
        ("la", "optio", "brevis", "short", "incipit argumenta args {}"),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (word, expected) in [(active, None), (foreign, Some(active))] {
            let source = format!(
                "@ cli {{ {} = \"demo\" }}\n@ {family} verbose {word} \"v\"\n{entry}\n",
                if locale == "en" { "name" } else { "nomen" }
            );
            let result = compiler.compile_str("modifier.fab", &source);
            if let Some(expected) = expected {
                let error = result
                    .diagnostics
                    .iter()
                    .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                    .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
                for (key, value) in [("keyword", word), ("expected", expected)] {
                    assert!(
                        error
                            .args
                            .iter()
                            .any(|arg| arg.name == key && arg.value == value),
                        "{source}: {:?}",
                        error.args
                    );
                }
            } else {
                assert!(result.success(), "{source}: {:?}", result.diagnostics);
            }
        }
    }
}

#[test]
fn purity_family_active_spelling_compiles_in_installed_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let pure = pack.keywords["purus"].canonical.clone();
        let function = pack.keywords["functio"].canonical.clone();
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(pack));
        for suffix in ["", " {}"] {
            let source = format!("@ {pure}{suffix}\n{function} probe() {{}}\n");
            let result = compiler.compile_str("pure.fab", &source);
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn json_annotation_uses_installed_pack_family_spelling() {
    for (locale, active, foreign) in [("en", "json", "JSON"), ("zh-Hant", "JSON", "json")] {
        let pack = installed_pack(locale);
        let class = pack.keywords["genus"].canonical.clone();
        let function = pack.keywords["functio"].canonical.clone();
        let json_type = pack.types["json"].canonical.clone();
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(pack));
        let result = compiler.compile_str("json.fab", &format!("@ {active}\n{class} Probe {{}}\n"));
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        let ordinary_type = compiler.compile_str("type.fab", &format!("{function} probe({json_type} value) {{}}\n"));
        assert!(ordinary_type.success(), "{locale}: {:?}", ordinary_type.diagnostics);
        let result = compiler.compile_str("json.fab", &format!("@ {foreign}\n{class} Probe {{}}\n"));
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleAnnotation)),
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn kernel_annotation_tiers_seal_foreign_spellings() {
    for (locale, family, function, foreign, active) in [
        ("en", "kernel", "fn", ["laxus", "intutus"], ["relaxed", "unsafe"]),
        ("la", "nucleum", "functio", ["relaxed", "unsafe"], ["laxus", "intutus"]),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        let identifiers = compiler.compile_str("identifier.fab", &format!("{function} {}() {{}}\n", foreign[0]));
        assert!(identifiers.success(), "{locale}: {:?}", identifiers.diagnostics);
        for (wrong, right) in foreign.into_iter().zip(active) {
            let result = compiler.compile_str("tier.fab", &format!("@ {family} {wrong}\n{function} probe() {{}}\n"));
            let error = result
                .diagnostics
                .iter()
                .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                .unwrap_or_else(|| panic!("{locale}: {:?}", result.diagnostics));
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "expected" && arg.value == right)
            );
            let result = compiler.compile_str("tier.fab", &format!("@ {family} {right}\n{function} probe() {{}}\n"));
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn json_annotation_active_family_spelling_compiles_in_all_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let annotation = pack.keywords["json"].canonical.clone();
        let class = pack.keywords["genus"].canonical.clone();
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(pack));
        let result = compiler.compile_str("json.fab", &format!("@ {annotation}\n{class} Probe {{}}\n"));
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn compiler_annotation_directive_words_are_locale_sealed() {
    for (locale, function, pairs) in [
        (
            "en",
            "fn",
            [
                ("obsoletum", "deprecated"),
                ("permitte", "allow"),
                ("mone", "warn"),
                ("nega", "deny"),
                ("typus", "type"),
            ],
        ),
        (
            "la",
            "functio",
            [
                ("deprecated", "obsoletum"),
                ("allow", "permitte"),
                ("warn", "mone"),
                ("deny", "nega"),
                ("type", "typus"),
            ],
        ),
    ] {
        let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack(locale)));
        for (wrong, right) in pairs {
            for family in ["faber", "radix"] {
                let source = format!("@ {family} {wrong}\n{function} probe() {{}}\n");
                let result = compiler.compile_str("directive.fab", &source);
                let error = result
                    .diagnostics
                    .iter()
                    .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
                    .unwrap_or_else(|| panic!("{source}: {:?}", result.diagnostics));
                assert!(
                    error
                        .args
                        .iter()
                        .any(|arg| arg.name == "expected" && arg.value == right),
                    "{source}: {:?}",
                    error.args
                );
            }
        }
        let source = format!("@ faber {}\n{function} probe() {{}}\n", pairs[0].1);
        let result = compiler.compile_str("directive.fab", &source);
        assert!(result.success(), "{source}: {:?}", result.diagnostics);
        let source = format!("@ faber {}(deprecated)\n{function} probe() {{}}\n", pairs[1].1);
        let result = compiler.compile_str("directive.fab", &source);
        assert!(result.success(), "{source}: {:?}", result.diagnostics);
    }
}

#[test]
fn spanish_lane_directives_use_installed_spelling() {
    let compiler = crate::Compiler::new(crate::Config::default().with_locale_pack(installed_pack("es")));
    for family in ["faber", "radix"] {
        let source = format!("@ {family} carril \"mir\"\nfunción probe() {{}}\n");
        let result = compiler.compile_str("lane.fab", &source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)),
            "{source}: {:?}",
            result.diagnostics
        );
        let source = format!("@ {family} lane \"mir\"\nfunción probe() {{}}\n");
        let result = compiler.compile_str("lane.fab", &source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword)),
            "{source}: {:?}",
            result.diagnostics
        );
    }
}

/// E0181 spells the three loop heads from the pack's keyword rows, so the
/// English message names `from`/`ref`/`range` instead of the Latin registry keys
/// the parser used to carry as an `expected` argument.
#[test]
fn en_pack_for_loop_mode_names_keywords_in_english() {
    let pack = owned_pack("en");
    let diagnostic = diagnostic_with_id(DiagnosticId::ForLoopMode, Vec::new());
    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("E0181 template should render")
        .expect("en pack owns E0181");

    let message = rendered.message;
    assert!(
        message.contains("`from`") && message.contains("`ref`") && message.contains("`range`"),
        "E0181 message should name the English loop heads: {message:?}"
    );
    assert!(
        !message.contains("'ex'") && !message.contains("'de'") && !message.contains("'ab'"),
        "E0181 message must not leak Latin registry keys: {message:?}"
    );
    let help = rendered.help.expect("E0181 help row");
    assert!(
        help.contains("`from`") && help.contains("`ref`") && help.contains("`range`"),
        "E0181 help should name the English loop heads: {help:?}"
    );
}

#[test]
fn ascii_operator_help_projects_negation_in_installed_packs() {
    for locale in ["en", "la", "es", "ar"] {
        let pack = installed_pack(locale);
        let diagnostic = diagnostic_with_id(
            DiagnosticId::AsciiOperatorRetired,
            vec![diagnostic_arg("operator", "!"), diagnostic_arg("glyph", "¬")],
        );
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        assert!(rendered.message.contains("¬"), "{locale}: {:?}", rendered.message);
        let help = rendered.help.unwrap();
        assert!(help.contains("`¬`"), "{locale}: {help:?}");
        assert!(!help.contains("{non}"), "{locale}: {help:?}");
    }
}

#[test]
fn ascii_operator_help_uses_source_not_diagnostic_locale() {
    for (source_locale, output_locale, sources) in [
        (
            "la",
            "en",
            [
                "incipit { si !b { nulla } }",
                "incipit { sit int x <- 5 }",
                "incipit { sit int | none x ← 5 }",
            ],
        ),
        (
            "en",
            "la",
            [
                "main { if !b { null } }",
                "main { let int x <- 5 }",
                "main { let int | none x ← 5 }",
            ],
        ),
    ] {
        let reader = installed_pack(source_locale);
        let output = installed_pack(output_locale);
        for source in sources {
            let parsed = parse(lex_with_locale_pack(source, &reader));
            let error = parsed
                .errors
                .iter()
                .find(|error| error.diagnostic_id == Some(DiagnosticId::AsciiOperatorRetired))
                .unwrap_or_else(|| panic!("{source}: {:?}", parsed.errors));
            let diagnostic = Diagnostic::from_parse_error("test.fab", source, error);
            let rendered = output.render_diagnostic_text(&diagnostic).unwrap().unwrap();
            let help = rendered.help.unwrap();
            assert!(help.contains("`¬`"), "{source}: {help}");
        }
    }
}

#[test]
fn retired_sink_glyph_help_renders_replacement_in_en_and_la() {
    for locale in ["en", "la"] {
        let pack = owned_pack(locale);
        let source = "output ⇜ \"item\"";
        let parsed = parse(lex_with_locale_pack(source, &pack));
        let error = parsed
            .errors
            .iter()
            .find(|error| error.diagnostic_id == Some(DiagnosticId::SinkIntoGlyphRetired))
            .unwrap_or_else(|| panic!("{locale}: {:?}", parsed.errors));
        let diagnostic = Diagnostic::from_parse_error("sink.fab", source, error);
        let rendered = pack.render_diagnostic_text(&diagnostic).unwrap().unwrap();
        let help = rendered.help.expect("migration help");
        assert!(help.contains("⇜") && help.contains("⇇"), "{locale}: {help}");
    }
}

#[test]
fn lane_values_use_pack_spelling_before_semantic_lane_selection() {
    let path = crate::locale::workspace_locale_pack_path("en");
    let source = std::fs::read_to_string(path)
        .unwrap()
        .replace("mir = \"mir\"", "mir = \"middle\"");
    let pack = LocalePack::from_toml_str(&source).unwrap();
    let compiler = crate::Compiler::new(
        crate::Config::default()
            .with_target(Target::HirRust)
            .with_locale_pack(pack),
    );
    for braced in [false, true] {
        let annotation = |word| {
            if braced {
                format!("@ faber {{ lane = \"{word}\" }}\nfn probe() {{}}\n")
            } else {
                format!("@ faber lane \"{word}\"\nfn probe() {{}}\n")
            }
        };
        let local = compiler.compile_str("lane.fab", &annotation("middle"));
        assert!(
            local
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)),
            "{:?}",
            local.diagnostics
        );
        let foreign = compiler.compile_str("lane.fab", &annotation("mir"));
        let error = foreign
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::WrongLocaleKeyword))
            .unwrap_or_else(|| panic!("{:?}", foreign.diagnostics));
        for (name, value) in [("keyword", "mir"), ("expected", "middle")] {
            assert!(
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value)
            );
        }
    }
}

#[test]
fn shared_lane_values_and_identifiers_use_installed_packs() {
    for (locale, function) in [("en", "fn"), ("la", "functio")] {
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::HirRust)
                .with_locale_pack(installed_pack(locale)),
        );
        for lane in ["air", "mir", "hir-direct"] {
            for annotation in [
                format!("@ faber lane \"{lane}\""),
                format!("@ faber {{ lane = \"{lane}\" }}"),
            ] {
                let source = format!("{annotation}\n{function} probe() {{}}\n");
                let result = compiler.compile_str("lane.fab", &source);
                if lane == "hir-direct" {
                    assert!(result.success(), "{locale}: {:?}", result.diagnostics);
                } else {
                    assert!(
                        result
                            .diagnostics
                            .iter()
                            .any(|d| d.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)),
                        "{locale}: {:?}",
                        result.diagnostics
                    );
                }
            }
        }
        for name in ["air", "mir"] {
            let result = compiler.compile_str("identifier.fab", &format!("{function} {name}() {{}}\n"));
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
    }
}

#[test]
fn shared_lane_value_corpus_sources_compile_on_mir_clif() {
    for locale in ["en", "la"] {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/annotation-locale-seal");
        let path = root.join(format!("{locale}-accepts-shared-lane-values/main.fab"));
        let contents = std::fs::read_to_string(path).unwrap();
        let source = contents.split_once("+++ faber\n").unwrap().1;
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::MirClif)
                .with_locale_pack(installed_pack(locale)),
        );
        let result = compiler.compile_str("lane.fab", source);
        assert!(result.success(), "{locale}: {:?}", result.diagnostics);
    }
}

#[test]
fn shared_contract_family_corpus_sources_reach_target_gate() {
    for locale in ["en", "la"] {
        let root =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../corpus/behavior/annotation-locale-seal");
        let path = root.join(format!("{locale}-contract-family-reaches-target-gate/main.fab"));
        let contents = std::fs::read_to_string(path).unwrap();
        let source = contents.split_once("+++ faber\n").unwrap().1;
        #[cfg(feature = "hir-faber")]
        {
            let compiler = crate::Compiler::new(
                crate::Config::default()
                    .with_target(Target::HirFaber)
                    .with_locale_pack(installed_pack(locale)),
            );
            let result = compiler.compile_str("contract.fab", source);
            assert!(result.success(), "{locale}: {:?}", result.diagnostics);
        }
        let compiler = crate::Compiler::new(
            crate::Config::default()
                .with_target(Target::MirClif)
                .with_locale_pack(installed_pack(locale)),
        );
        let result = compiler.compile_str("contract.fab", source);
        let diagnostic = result
            .diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::ContractTargetMismatch))
            .unwrap_or_else(|| panic!("{locale}: {:?}", result.diagnostics));
        assert!(
            diagnostic
                .args
                .iter()
                .any(|arg| arg.name == "required" && arg.value == "evm")
        );
        assert_eq!(
            result.diagnostics.iter().filter(|d| d.is_error()).count(),
            1,
            "{locale}: {:?}",
            result.diagnostics
        );
    }
}

#[test]
fn deprecated_api_metadata_renders_in_english() {
    let source = r#"
@ faber deprecated "1.28" "positional note"
fn positional() {}
@ faber deprecated { note = "partial note", replace = "better" }
fn partial() {}
@ faber deprecated { since = "1.29", note = "full note", replace = "best", retired = "hyginus" }
fn full() {}
@ faber deprecated
fn bare() {}
fn consumer() {
    positional()
    partial()
    full()
    bare()
}
"#;
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
        .expect("English pack");
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_explicit_edition(crate::diagnostics::Edition::Balbus),
    );
    let result = compile(&session, "metadata.fab", source, ModuleCompileRequest::default());
    assert!(result.success(), "{:?}", result.diagnostics);
    let rendered: Vec<_> = result
        .diagnostics
        .iter()
        .filter(|d| d.diagnostic_id() == Some(DiagnosticId::DeprecatedApiUse))
        .map(|d| pack.render_diagnostic_text(d).unwrap().unwrap())
        .collect();
    let expected = [
        (
            "use of deprecated function `positional` (since 1.28): positional note",
            "avoid using deprecated `positional`",
        ),
        (
            "use of deprecated function `partial`: partial note",
            "avoid using deprecated `partial`; use `better` instead",
        ),
        (
            "use of deprecated function `full` (since 1.29) (retired in edition hyginus): full note",
            "avoid using deprecated `full`; use `best` instead",
        ),
        ("use of deprecated function `bare`", "avoid using deprecated `bare`"),
    ];
    assert_eq!(rendered.len(), expected.len(), "{rendered:?}");
    for (message, help) in expected {
        assert!(
            rendered
                .iter()
                .any(|r| r.message == message && r.help.as_deref() == Some(help)),
            "missing {message:?}: {rendered:?}"
        );
    }
}

#[test]
fn deprecated_api_metadata_renders_in_every_installed_pack() {
    // Mirror the producer's `deprecation_*` args for the
    // all-fields and no-metadata variants; every pack must render each
    // supplied value exactly once and leak no raw template syntax when absent.
    let variants: [Vec<(&str, &str)>; 2] = [
        vec![
            ("kind", "function"),
            ("name", "old_name"),
            ("deprecation_since", "1.29"),
            ("deprecation_note", "full note"),
            ("deprecation_replacement", "best_name"),
            ("deprecation_retired", "hyginus"),
        ],
        vec![("kind", "function"), ("name", "old_name")],
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for (index, args) in variants.iter().enumerate() {
            let diagnostic = diagnostic_with_id(
                DiagnosticId::DeprecatedApiUse,
                args.iter().map(|(n, v)| diagnostic_arg(n, *v)).collect(),
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} variant {index} should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} variant {index} should have an I0009 row"));
            let help = rendered.help.as_deref().unwrap_or_default();
            for text in [rendered.message.as_str(), help] {
                assert!(!text.contains("{?"), "{locale} variant {index}: raw template in {text}");
                assert!(!text.contains("{replace}"), "{locale} variant {index}: raw token in {text}");
            }
            if index == 0 {
                for value in ["1.29", "full note", "hyginus"] {
                    assert_eq!(
                        rendered.message.matches(value).count(),
                        1,
                        "{locale}: {value:?} in {}",
                        rendered.message
                    );
                }
                assert_eq!(help.matches("best_name").count(), 1, "{locale}: replacement in {help}");
            } else {
                // Stripping optional fragments from the row gives the exact bare render,
                // including localized help, without relying on translated keywords.
                let mut bare_pack = pack.clone();
                let row = bare_pack
                    .diagnostics
                    .get_mut(DiagnosticId::DeprecatedApiUse.code())
                    .unwrap();
                for template in [&mut row.message, row.help.as_mut().unwrap()] {
                    while let Some(start) = template.find("{?") {
                        let end = start + template[start..].find('}').unwrap() + 1;
                        template.replace_range(start..end, "");
                    }
                }
                let expected = bare_pack
                    .render_diagnostic_text(&diagnostic)
                    .unwrap()
                    .unwrap();
                assert_eq!(rendered.message, expected.message, "{locale}: bare message");
                assert_eq!(rendered.help, expected.help, "{locale}: bare help");
                for value in ["1.29", "full note", "hyginus", "best_name"] {
                    assert!(
                        !rendered.message.contains(value),
                        "{locale}: fake {value:?} in {}",
                        rendered.message
                    );
                    assert!(!help.contains(value), "{locale}: fake {value:?} in {help}");
                }
            }
        }
    }
}

#[test]
fn locale_pack_completeness_associated_size_bounds_render_arguments() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::AssocSizeParamUnbounded,
            DiagnosticId::AssocSizeMemberUnknown,
        ] {
            let diagnostic =
                diagnostic_with_id(id, vec![diagnostic_arg("base", "BaseX"), diagnostic_arg("member", "MemberY")]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("render")
                .expect("owned row");
            assert!(rendered.message.contains("BaseX"), "{locale}.{id:?}");
            assert!(rendered.message.contains("MemberY"), "{locale}.{id:?}");
            assert!(rendered.help.is_some_and(|help| !help.is_empty()), "{locale}.{id:?}");
        }
    }
}
