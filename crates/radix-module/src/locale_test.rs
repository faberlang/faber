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

#[path = "locale_test/library_test.rs"]
mod library_test;
#[path = "locale_test/pack_test.rs"]
mod pack_test;
#[path = "locale_test/surface_test.rs"]
mod surface_test;
#[path = "locale_test/translation_test.rs"]
mod translation_test;
