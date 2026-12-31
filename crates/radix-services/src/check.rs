//! Single-source semantic checking with normalized diagnostics and recovery policy.
//!
//! Accept raw source, its diagnostic name, optional reader/import context, and a
//! permissive-check flag. Peel frontmatter, resolve the reader, lex/parse, analyze
//! CLI annotations, then run semantic analysis without code generation. Parser
//! recovery can retain independent items for more diagnostics, but parse errors
//! always make the check fail. Common checking does not select a backend;
//! callers may explicitly request backend-dependent semantic refusals.
//! Permissive mode downgrades only the semantic kinds
//! selected by `SemanticErrorKind::is_permissive_check_downgrade`.
//!
//! An existing file name enables import-contract discovery, which can read
//! providers, manifests, and library locale packs; other names keep an empty
//! import context. Locale resolution may use the configured root/product loader.
//! There is no output-file writing, program execution, terminal printing, or
//! process exit here. Diagnostics use the peeled body for phase spans/locations.
//! Returned success is check policy, not emitted-output or MIR-lowerability proof;
//! callers apply warning-denial policy separately. All semantic arenas and
//! partial HIR are discarded, including on permissive success; this result
//! cannot be used as an analyzed-module token. `driver::analyze_source` is
//! the adjacent API for consumers that need a coherent analyzed module.

use crate::diagnostics::DiagnosticConvert;
use crate::driver::MISSING_PARSE_PROGRAM_MESSAGE;

/// Summary text paired with a structured issue/count, not a replacement for each finding.
const PERMISSIVE_DOWNGRADE_MESSAGE: &str =
    "permissive mode downgraded unresolved/import-driven semantic errors";

/// Semantic-only counts after permissive policy, excluding earlier phase failures.
struct CheckErrorTally {
    /// Error diagnostics that still block acceptance after allowed downgrades.
    fatal_errors: usize,
    /// Selected semantic diagnostics converted to warnings, for the summary note.
    downgraded: usize,
}

/// Opt an existing or overlay-backed file name into discovery without rereading
/// the consumer text.
///
/// Metadata failures and directories are treated like synthetic names, not
/// reported as source-load errors. This probe does not canonicalize path aliases.
fn source_path_for_import_contract(
    name: &str,
    config: &crate::driver::Config,
) -> Option<std::path::PathBuf> {
    let path = std::path::PathBuf::from(name);
    if path.is_file() || config.overlay_source_for(&path).is_some() {
        Some(path)
    } else {
        None
    }
}
/// Fault-tolerant inspection of the `+++ faber test` section of a dual-section
/// `.fab` document (one carrying both a program body and a `+++ faber test` body).
pub struct CheckedTestSectionInspection {
    /// Byte offset where the authored `+++ faber test` content starts in the raw file.
    pub byte_offset: u32,
    /// Byte length of the authored `+++ faber test` content (excluding any
    /// synthesized self-import line appended for semantic checking).
    pub content_len: usize,
    /// Specifier of the synthesized selective self-import binding the sibling
    /// program's `@ public` items into the test section, when present.
    pub self_import_specifier: Option<String>,
    /// Full fault-tolerant inspection of the `+++ faber test` section.
    pub inspection: Box<CheckedDocumentInspection>,
}

/// Check-policy decision, diagnostics, and fault-tolerant AST/semantic artifacts
/// retained for editor and language-server inspection.
///
/// Even when parsing recovers from errors or semantic analysis fails with typecheck
/// or post-typecheck errors, any surviving `program`, `interner`, and `semantic`
/// artifacts (HIR, `TypeTable`, `Resolver`, `HirPresentation`, callable facts) are
/// returned so hover, document symbols, and navigation degrade gracefully.
/// Consumers must inspect `success` (and `diagnostics`) rather than treating
/// `semantic.is_some()` as proof that the document checked clean.
pub struct CheckedDocumentInspection {
    /// Ordered normalized diagnostics, matching [`CheckDiagnosticsResult::diagnostics`].
    pub diagnostics: Vec<crate::diagnostics::Diagnostic>,
    /// Whether lex/parse/CLI and strict common semantic checking accepted the input.
    pub success: bool,
    /// Reader locale pack selected for this document (explicit, frontmatter, or default).
    pub locale_pack: Option<crate::locale::LocalePack>,
    /// Parsed syntax tree, including recovered items when parsing hit errors.
    pub program: Option<crate::syntax::Program>,
    /// Interner owning all symbols in `program` and `semantic`.
    pub interner: Option<crate::lexer::Interner>,
    /// Semantic analysis output (may carry partial HIR and type tables on errors).
    pub semantic: Option<crate::semantic::SemanticResult>,
    /// Resolved provider file paths keyed by import binding and authored import path
    /// (populated when import discovery is enabled).
    pub resolved_imports: std::collections::BTreeMap<String, std::path::PathBuf>,
    /// Sibling `+++ faber test` section inspection when the source is a dual-section
    /// document carrying both a program body and a test section.
    pub test_section: Option<Box<CheckedTestSectionInspection>>,
}

/// Captured optional inspection payload threaded out of `check_source_deferring_locale`.
#[derive(Default)]
struct CapturedInspection {
    edition: crate::diagnostics::Edition,
    locale_pack: Option<crate::locale::LocalePack>,
    program: Option<crate::syntax::Program>,
    interner: Option<crate::lexer::Interner>,
    semantic: Option<crate::semantic::SemanticResult>,
    resolved_imports: std::collections::BTreeMap<String, std::path::PathBuf>,
}

/// Check-policy decision and diagnostics accumulated before the service stopped.
///
/// Failure may include diagnostics from recovered syntax and later semantics;
/// this carrier contains neither HIR nor generated output. The fields are
/// independent once returned: promoting diagnostics after checking does not
/// recompute `success`, so callers must also inspect the final severities.
#[derive(Debug)]
pub struct CheckDiagnosticsResult {
    /// Ordered normalized diagnostics, possibly empty or warning-only on success.
    /// Locale advisories may be hoisted; this is not a source-position sort.
    pub diagnostics: Vec<crate::diagnostics::Diagnostic>,

    /// Whether lex/parse/CLI and the selected semantic check policy accept input.
    /// Permissive mode can accept downgraded unresolved/import-related errors.
    /// This does not include the caller's subsequent warning-denial policy.
    pub success: bool,
}

/// Check one raw source using the default locale configuration and no path templates.
///
/// `name` is diagnostic identity and, when it names an existing file, the base
/// for import discovery. `source` is still the supplied text, not reread input.
/// `permissive` allows selected semantic downgrades, never lex/parse recovery
/// acceptance. Failures return `success == false` with diagnostics; no output
/// is printed and no program or target toolchain is run.
#[must_use]
pub fn check_diagnostics_for_source(
    name: &str,
    source: &str,
    permissive: bool,
) -> CheckDiagnosticsResult {
    check_diagnostics_for_source_with_locale_pack(name, source, permissive, None, None)
}

/// Check one source with an optional explicit reader pack and import-path templates.
///
/// `code_pack == None` lets frontmatter/default reader policy select the pack;
/// `templates == None` leaves semantic import templates unset. A supplied pack
/// overrides the document's locale declaration. Uses the default driver config
/// for pack loading; use `check_diagnostics_for_source_with_config` for a product
/// loader/root. Returns load and phase failures as diagnostics, not process exit.
#[must_use]
pub fn check_diagnostics_for_source_with_locale_pack(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
) -> CheckDiagnosticsResult {
    check_diagnostics_for_source_with_config(
        name,
        source,
        permissive,
        code_pack,
        templates,
        &crate::driver::Config::default(),
    )
}

/// Run single-file check under a caller-owned locale policy.
///
/// `locale_config` carries the language-pack root and product loader a
/// declared frontmatter locale resolves through (`faber`
/// installs its embedded reader packs here, so an installed binary checks a
/// declared locale with no workspace `locale/` tree beside it).
///
/// Reader precedence is `code_pack`, an explicit configured pack, frontmatter,
/// a configured default pack, then the product default. An unresolvable declared
/// locale fails rather than silently reading another surface. `templates` is
/// cloned into the consumer's semantic/import context; `None` leaves its
/// semantic templates unset. The config also accompanies import discovery, but
/// its build target does not qualify the consumer. Common checking never infers
/// a backend from imports or implicitly selects Rust. Use
/// `check_diagnostics_for_source_with_backend` for backend-dependent refusals.
///
/// Source-load, locale, lexing, CLI, import-locale, and semantic failures return
/// diagnostics in the result. Recovered parse errors remain fatal even if the
/// surviving items analyze successfully. Locale suggestions are filtered against
/// the final errors and `LOCALE002` advisories are deduplicated. No warning-denial
/// policy or code emission is applied; an existing `name` can cause filesystem
/// reads during import discovery.
#[must_use]
pub fn check_diagnostics_for_source_with_config(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
    locale_config: &crate::driver::Config,
) -> CheckDiagnosticsResult {
    check_diagnostics_for_source_with_backend(
        name,
        source,
        permissive,
        code_pack,
        templates,
        locale_config,
        None,
    )
}

/// Check common semantics for one raw source with import discovery enabled
/// (honoring `locale_config.source_overlay`, `templates`, and library homes),
/// retaining fault-tolerant AST, semantic, and resolved-import artifacts for
/// multi-file IDE inspection.
#[must_use]
pub fn inspect_diagnostics_for_source_with_config(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
    locale_config: &crate::driver::Config,
) -> CheckedDocumentInspection {
    inspect_diagnostics_internal(
        name,
        source,
        permissive,
        code_pack,
        templates,
        locale_config,
        true,
    )
}

/// Check common semantics for one raw source without filesystem import discovery,
/// retaining fault-tolerant AST and semantic analysis artifacts for editor inspection.
///
/// Mirrors [`check_diagnostics_for_source_without_discovery`] in diagnostics and
/// success policy while returning the resolved reader `LocalePack`, parsed `Program`,
/// `Interner`, and `SemanticResult` (including partial HIR, `TypeTable`, `Resolver`,
/// and `HirPresentation` when semantic errors occur).
#[must_use]
pub fn inspect_diagnostics_for_source_without_discovery(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
    locale_config: &crate::driver::Config,
) -> CheckedDocumentInspection {
    inspect_diagnostics_internal(
        name,
        source,
        permissive,
        code_pack,
        templates,
        locale_config,
        false,
    )
}

/// Shared option bundle threaded through internal single-source check helpers.
#[derive(Clone, Copy)]
struct CheckOptions<'a> {
    permissive: bool,
    code_pack: Option<&'a crate::locale::LocalePack>,
    templates: Option<&'a std::collections::BTreeMap<String, String>>,
    locale_config: &'a crate::driver::Config,
    backend: Option<crate::codegen::Target>,
    discover_imports: bool,
    extra_contract: Option<&'a crate::driver::ModuleImportContract>,
}

fn inspect_diagnostics_internal(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
    locale_config: &crate::driver::Config,
    discover_imports: bool,
) -> CheckedDocumentInspection {
    let options = CheckOptions {
        permissive,
        code_pack,
        templates,
        locale_config,
        backend: None,
        discover_imports,
        extra_contract: None,
    };
    let mut captured = CapturedInspection::default();
    let result = check_diagnostics_for_source_internal(name, source, options, Some(&mut captured));
    let test_section = inspect_dual_test_section(name, source, options, &captured);
    CheckedDocumentInspection {
        diagnostics: result.diagnostics,
        success: result.success,
        locale_pack: captured.locale_pack,
        program: captured.program,
        interner: captured.interner,
        semantic: captured.semantic,
        resolved_imports: captured.resolved_imports,
        test_section,
    }
}

/// Inspect the `+++ faber test` section of a dual-section `.fab` document against
/// the sibling program's exported/declared surface.
fn inspect_dual_test_section(
    name: &str,
    source: &str,
    options: CheckOptions<'_>,
    program_capture: &CapturedInspection,
) -> Option<Box<CheckedTestSectionInspection>> {
    let split = crate::driver::split_frontmatter(source).ok()?;
    if !split.has_program || split.is_test_only() {
        return None;
    }
    let test = split.test?;
    let authored_len = test.content.len();

    let (test_body, self_import_specifier, extra_contract) =
        build_dual_test_section_contract(test.content, program_capture);

    let wrapped = if let Some(fm) = split.frontmatter_text {
        format!("+++ toml\n{fm}\n+++ faber\n{test_body}")
    } else {
        test_body
    };

    let test_options = CheckOptions {
        extra_contract: extra_contract.as_ref(),
        ..options
    };
    let mut test_captured = CapturedInspection::default();
    let mut test_result = check_diagnostics_for_source_internal(
        name,
        &wrapped,
        test_options,
        Some(&mut test_captured),
    );

    // Filter out any diagnostic originating inside the appended synthesized self-import line.
    let authored_len_u32 = u32::try_from(authored_len).unwrap_or(u32::MAX);
    test_result
        .diagnostics
        .retain(|diag| diag.span.is_none_or(|span| span.start < authored_len_u32));

    let test_success = !test_result
        .diagnostics
        .iter()
        .any(crate::diagnostics::Diagnostic::is_error)
        && test_result.success;

    Some(Box::new(CheckedTestSectionInspection {
        byte_offset: test.byte_offset,
        content_len: authored_len,
        self_import_specifier,
        inspection: Box::new(CheckedDocumentInspection {
            diagnostics: test_result.diagnostics,
            success: test_success,
            locale_pack: test_captured.locale_pack,
            program: test_captured.program,
            interner: test_captured.interner,
            semantic: test_captured.semantic,
            resolved_imports: test_captured.resolved_imports,
            test_section: None,
        }),
    }))
}

fn build_dual_test_section_contract(
    test_content: &str,
    program_capture: &CapturedInspection,
) -> (
    String,
    Option<String>,
    Option<crate::driver::ModuleImportContract>,
) {
    let (Some(program), Some(interner)) = (&program_capture.program, &program_capture.interner)
    else {
        let test_contract = crate::driver::ModuleImportContract {
            is_test_section: true,
            ..Default::default()
        };
        return (test_content.to_owned(), None, Some(test_contract));
    };
    let pack = program_capture.locale_pack.as_ref();
    let interface = crate::program::compile::file_interface_for_program_with_locale(
        program, interner, None, pack,
    );
    let exports_map = crate::program::program_export_surface(program, interner);
    let declarations_map = crate::program::program_declaration_surface(program, interner);

    let keyword_pack = pack.map(|p| p as &dyn crate::lexer::KeywordPack);
    let lexed_test = crate::lexer::lex_with_options(
        test_content,
        keyword_pack,
        crate::lexer::LexOptions {
            edition: program_capture.edition,
        },
    );
    let parsed_test = crate::parser::parse_with_options(
        lexed_test,
        crate::parser::ParseOptions {
            allow_bodyless_functions: false,
            edition: program_capture.edition,
        },
    );
    let (test_declared, test_imported) = match parsed_test.program.as_ref() {
        Some(test_program) => (
            crate::program::program_declaration_surface(test_program, &parsed_test.interner),
            dual_test_import_bound_names(test_program, &parsed_test.interner),
        ),
        None => (
            std::collections::BTreeMap::new(),
            std::collections::BTreeSet::new(),
        ),
    };

    let nameable = |ident: &str| -> bool {
        match pack {
            Some(pack) => crate::lexer::KeywordPack::keyword_latin_key(pack, ident).is_none(),
            None => crate::lexer::keyword_token_kind(ident).is_none(),
        }
    };
    let mut exported_names: Vec<String> = exports_map
        .iter()
        .filter(|(name, tier)| {
            **tier == crate::semantic::passes::visibility_annotation::VisibilityTier::Public
                && !test_declared.contains_key(name.as_str())
                && !test_imported.contains(name.as_str())
                && nameable(name)
        })
        .map(|(name, _)| name.clone())
        .collect();
    exported_names.sort();

    let specifier = fresh_dual_test_specifier(test_content);
    let mut contract = crate::driver::ModuleImportContract::default();
    contract
        .file_interfaces
        .insert(specifier.clone(), interface);
    contract
        .namespace_exports
        .insert(specifier.clone(), exports_map);
    contract
        .namespace_declarations
        .insert(specifier.clone(), declarations_map);
    contract.namespace_seams.insert(specifier.clone(), true);
    contract.self_test_import = Some(specifier.clone());
    contract.is_test_section = true;

    let mut source_with_import = test_content.to_owned();
    let synthesized_specifier = if exported_names.is_empty() {
        None
    } else {
        let kw = |kind: crate::lexer::TokenKind| -> String {
            let fallback = crate::lexer::keyword_spelling_for_token(&kind).unwrap_or("");
            pack.and_then(|p| p.keyword_surface(kind))
                .unwrap_or(fallback)
                .to_owned()
        };
        if !source_with_import.ends_with('\n') {
            source_with_import.push('\n');
        }
        source_with_import.push_str(&format!(
            "{} {} \"{specifier}\" {} {{ {} }}\n",
            kw(crate::lexer::TokenKind::Importa),
            kw(crate::lexer::TokenKind::Ex),
            kw(crate::lexer::TokenKind::Sit),
            exported_names.join(", "),
        ));
        Some(specifier)
    };

    (source_with_import, synthesized_specifier, Some(contract))
}

fn dual_test_import_bound_names(
    program: &crate::syntax::Program,
    interner: &crate::lexer::Interner,
) -> std::collections::BTreeSet<String> {
    let mut names = std::collections::BTreeSet::new();
    for stmt in &program.statements {
        let crate::syntax::StmtKind::Import(decl) = &stmt.kind else {
            continue;
        };
        match &decl.kind {
            crate::syntax::ImportKind::Named { name, alias, .. } => {
                names.insert(
                    interner
                        .resolve(alias.as_ref().unwrap_or(name).name)
                        .to_owned(),
                );
            }
            crate::syntax::ImportKind::Selective { members } => {
                for member in members {
                    names.insert(
                        interner
                            .resolve(member.alias.as_ref().unwrap_or(&member.name).name)
                            .to_owned(),
                    );
                }
            }
            crate::syntax::ImportKind::Wildcard { .. } => {}
        }
    }
    names
}

fn fresh_dual_test_specifier(test_content: &str) -> String {
    const PREFIX: &str = "./__faber_ide_self_test_program__";
    if !test_content.contains(PREFIX) {
        return PREFIX.to_owned();
    }
    let mut idx = 1usize;
    loop {
        let candidate = format!("{PREFIX}_{idx}");
        if !test_content.contains(&candidate) {
            return candidate;
        }
        idx += 1;
    }
}

/// Check common semantics for one raw source without filesystem import discovery.
///
/// Matches [`check_diagnostics_for_source_with_config`], except `name` is used strictly
/// as a diagnostic label and never probed on the filesystem for sibling or package
/// import contracts. Intended for in-memory editor/LSP checks that must operate only on
/// the supplied document snapshot.
#[must_use]
pub fn check_diagnostics_for_source_without_discovery(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
    locale_config: &crate::driver::Config,
) -> CheckDiagnosticsResult {
    check_diagnostics_for_source_internal(
        name,
        source,
        CheckOptions {
            permissive,
            code_pack,
            templates,
            locale_config,
            backend: None,
            discover_imports: false,
            extra_contract: None,
        },
        None,
    )
}

/// Check common semantics and optionally qualify backend-dependent checks.
///
/// `backend == None` has the same contract as `check_diagnostics_for_source_with_config`.
/// `Some(target)` explicitly enables native-import binding, target-tagged source availability,
/// resource-capability checks, and the legacy Rust borrow policy when applicable.
/// FHIR keeps its existing artifact policy, including deferred native-import binding.
/// The target is never inferred from source or taken from `locale_config.target`.
/// Locale/import discovery and permissive policy otherwise match common checking.
/// This semantic-only qualification emits no code and does not prove backend
/// availability, MIR lowerability, or successful target-toolchain compilation.
/// Device-helper inference follows `locale_config.device_mode` in either mode.
///
/// # Errors
///
/// Load/reader/lex/CLI failures stop checking and return `success == false`.
/// Recovered parse errors always fail, though surviving items can add semantic
/// diagnostics. In strict mode semantic success requires HIR and access facts
/// with no errors; permissive mode may accept without those results when no
/// non-downgradable semantic error remains. Diagnostics explain the selected
/// policy; callers still own warnings-as-errors handling.
#[must_use]
pub fn check_diagnostics_for_source_with_backend(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
    locale_config: &crate::driver::Config,
    backend: Option<crate::codegen::Target>,
) -> CheckDiagnosticsResult {
    check_diagnostics_for_source_internal(
        name,
        source,
        CheckOptions {
            permissive,
            code_pack,
            templates,
            locale_config,
            backend,
            discover_imports: true,
            extra_contract: None,
        },
        None,
    )
}

fn check_diagnostics_for_source_internal(
    name: &str,
    source: &str,
    options: CheckOptions<'_>,
    mut capture: Option<&mut CapturedInspection>,
) -> CheckDiagnosticsResult {
    if let Ok(split) = crate::driver::split_frontmatter(source)
        && split.is_test_only()
        && let Some(test) = split.test
    {
        // Preserve the frontmatter and line positions while presenting the test body as code.
        let mut test_source = source[..test.byte_offset as usize].to_owned();
        if let Some(marker) = test_source.rfind("+++ faber test") {
            test_source.replace_range(marker..marker + "+++ faber test".len(), "+++ faber");
        }
        test_source.push_str(test.content);
        let mut test_contract = options.extra_contract.cloned().unwrap_or_default();
        test_contract.is_test_section = true;
        let test_options = CheckOptions {
            extra_contract: Some(&test_contract),
            ..options
        };
        let mut result =
            check_diagnostics_for_source_internal(name, &test_source, test_options, capture);
        // The checker reports body-relative lines; test bodies start after their marker.
        // Leave imported and source-free diagnostics in their own coordinate systems.
        let offset = u32::try_from(
            source[..test.byte_offset as usize]
                .bytes()
                .filter(|&b| b == b'\n')
                .count(),
        )
        .unwrap_or(u32::MAX);
        for diagnostic in &mut result.diagnostics {
            if diagnostic.file == name
                && diagnostic.source_line.is_some()
                && let Some(line) = &mut diagnostic.line
            {
                *line = line.saturating_add(offset);
            }
        }
        return result;
    }
    // Reader-locale suggestions follow the check diagnostics.
    let mut locale_candidates = Vec::new();
    let mut result = check_source_deferring_locale(
        name,
        source,
        options,
        &mut locale_candidates,
        capture.as_deref_mut(),
    );
    result.diagnostics.extend(locale_candidates);
    // WHY: a failed check of a source with no declared locale is the case where
    // a wrong-locale read hides behind unknown-identifier errors. The note is
    // advisory only; it never changes the locale the source was read in. A
    // reader the caller supplied (`code_pack` or an explicit session pack, the
    // same precedence reader selection honors) chose its surface on purpose,
    // so a comparison against the default read has nothing to recommend.
    let reader_chosen = options.code_pack.is_some()
        || (options.locale_config.locale_pack_explicit
            && options.locale_config.locale_pack.is_some());
    if !result.success && !reader_chosen && !source_declares_locale(name, source) {
        let body =
            crate::driver::peel_raw_source(name, source).map_or(source, |peeled| peeled.body);
        if let Some(note) =
            crate::driver::latin_source_reads_as_other_locale(options.locale_config, name, body)
        {
            result.diagnostics.insert(0, note);
        }
    }
    result.diagnostics = normalize_locale002_notes(result.diagnostics);
    result
}

/// Keep one LOCALE002 note per file and hoist those notes ahead of the other
/// diagnostics. Relative order is preserved within kept notes and within all
/// other records. Deduplication keys on `Diagnostic::file`, so records without
/// a file share one bucket; the first `LOCALE002` in each bucket wins. Empty
/// input returns an empty vector. Severity is not otherwise changed.
///
/// WHY: the wrong-locale reading explains the very errors it hides behind, so
/// it must be reported once, first; a second keyword-level LOCALE002 for the
/// same file repeats the reading instead of adding a fact, so it is dropped.
#[must_use]
pub fn normalize_locale002_notes(
    diagnostics: Vec<crate::diagnostics::Diagnostic>,
) -> Vec<crate::diagnostics::Diagnostic> {
    let mut notes = Vec::new();
    let mut rest = Vec::new();
    let mut noted_files = std::collections::BTreeSet::new();
    for diagnostic in diagnostics {
        let is_locale_note = matches!(
            diagnostic.diagnostic_id(),
            Some(
                crate::diagnostics::DiagnosticId::LocaleKeywordSuggestion
                    | crate::diagnostics::DiagnosticId::SourceReadsAsOtherLocale
            )
        ) || diagnostic.code == Some("LOCALE002");
        if is_locale_note {
            if noted_files.insert(diagnostic.file.clone()) {
                notes.push(diagnostic);
            }
        } else {
            rest.push(diagnostic);
        }
    }
    notes.extend(rest);
    notes
}

/// Whether valid peeled frontmatter contains a `locale` key, even of the wrong type.
///
/// Returns false for absent frontmatter, an absent key, or a peeling/TOML error.
/// It does not require a string value or resolve/load the declared pack.
///
/// WHY: the wrong-locale advisory may only claim the source "has no declared
/// locale" when that is true. Callers that assemble diagnostics outside this
/// service use the same peel to suppress the note for declared sources.
/// Declaration is a frontmatter fact only — it does not depend on the
/// declared pack being loadable from any root or loader.
#[must_use]
pub fn source_declares_locale(name: &str, source: &str) -> bool {
    crate::driver::peel_raw_source(name, source).is_ok_and(|peeled| {
        peeled
            .frontmatter
            .as_ref()
            .is_some_and(|frontmatter| frontmatter.locale_result().is_some())
    })
}

/// Run the phase pipeline while deferring locale suggestions to the outer wrapper.
///
/// Lex/load failures stop immediately; recovered parse items can still produce
/// semantic diagnostics. `locale_candidates` is advisory output the outer
/// wrapper appends after the check diagnostics, not part of the success tally.
fn check_source_deferring_locale(
    name: &str,
    source: &str,
    options: CheckOptions<'_>,
    locale_candidates: &mut Vec<crate::diagnostics::Diagnostic>,
    capture: Option<&mut CapturedInspection>,
) -> CheckDiagnosticsResult {
    let CheckOptions {
        permissive,
        code_pack,
        templates,
        locale_config,
        backend,
        discover_imports,
        extra_contract,
    } = options;
    let mut diagnostics = Vec::new();
    let peeled = match crate::driver::peel_raw_source(name, source) {
        Ok(peeled) => peeled,
        Err(error) => {
            diagnostics.push(crate::driver::source_load_diagnostic(name, &error));
            return CheckDiagnosticsResult {
                diagnostics,
                success: false,
            };
        }
    };
    diagnostics.extend(crate::driver::section_warning_diagnostics(
        name,
        &peeled.warnings,
    ));
    let body = peeled.body;

    // Honor the source's `+++ locale = "…" +++` frontmatter when no explicit
    // pack won, mirroring the analysis driver (`resolve_peeled_lex_pack`): a
    // caller-supplied pack or an explicit config pack wins over the
    // declaration, the declaration itself wins over the session default, and
    // the no-locale default is `en`. Discovery and semantic intrinsic lookup
    // must see that same surface rather than reinterpret a successfully parsed
    // source with different keyword or member spellings. A declared locale
    // that cannot be resolved under `locale_config` fails with LOCALE003 —
    // never a silent read in another surface.
    let explicit_session_pack = locale_config
        .locale_pack_explicit
        .then(|| locale_config.locale_pack.clone())
        .flatten();
    let declared_pack = match code_pack.map(ToOwned::to_owned).or(explicit_session_pack) {
        Some(pack) => Some(pack),
        None => match crate::program::compile::frontmatter_locale_pack_from_frontmatter(
            locale_config,
            peeled.frontmatter.as_ref(),
        ) {
            Ok(pack) => pack,
            Err(diagnostic) => {
                diagnostics.push(*diagnostic);
                return CheckDiagnosticsResult {
                    diagnostics,
                    success: false,
                };
            }
        },
    };
    let mut resolved_pack = match declared_pack.or_else(|| locale_config.locale_pack.clone()) {
        Some(pack) => Some(pack),
        None => match crate::driver::default_code_pack(locale_config) {
            Ok(pack) => Some(pack),
            Err(diagnostic) => {
                diagnostics.push(*diagnostic);
                return CheckDiagnosticsResult {
                    diagnostics,
                    success: false,
                };
            }
        },
    };

    if crate::driver::check_peeled_faber_version_for_config(
        locale_config,
        &peeled,
        name,
        &mut diagnostics,
    )
    .is_err()
    {
        return CheckDiagnosticsResult {
            diagnostics,
            success: false,
        };
    }

    let Ok(edition) = crate::driver::resolve_peeled_edition_for_config(
        locale_config,
        &peeled,
        name,
        &mut diagnostics,
    ) else {
        return CheckDiagnosticsResult {
            diagnostics,
            success: false,
        };
    };
    let Ok(route_aliases) = crate::driver::resolve_peeled_route_aliases_for_config(
        locale_config,
        &peeled,
        name,
        &mut diagnostics,
    ) else {
        return CheckDiagnosticsResult {
            diagnostics,
            success: false,
        };
    };

    let lex_result = crate::lexer::lex_with_options(
        body,
        resolved_pack
            .as_ref()
            .map(|pack| pack as &dyn crate::lexer::KeywordPack),
        crate::lexer::LexOptions { edition },
    );
    collect_locale_diagnostics(&mut diagnostics, locale_candidates, name, body, &lex_result);
    if !lex_result.success() {
        collect_lex_diagnostics(&mut diagnostics, name, body, &lex_result.errors);
        return CheckDiagnosticsResult {
            diagnostics,
            success: false,
        };
    }

    let parse_result = crate::parser::parse_with_options(
        lex_result,
        crate::parser::ParseOptions {
            allow_bodyless_functions: false,
            edition,
        },
    );
    let had_parse_errors = !parse_result.success();
    if had_parse_errors {
        collect_parse_diagnostics(&mut diagnostics, name, body, &parse_result.errors);
    }
    let mut had_retired_spelling_errors = false;
    for dep in &parse_result.deprecated_spellings {
        let diag =
            crate::diagnostics::Diagnostic::from_deprecated_spelling(name, body, edition, dep);
        if diag.is_error() {
            had_retired_spelling_errors = true;
        }
        diagnostics.push(diag);
    }
    for span in &parse_result.deprecated_radix_annotations {
        let diag = crate::diagnostics::Diagnostic::from_deprecated_radix_annotation(
            name, body, edition, *span,
        );
        if diag.is_error() {
            had_retired_spelling_errors = true;
        }
        diagnostics.push(diag);
    }
    for dep in &parse_result.syntax_deprecations {
        diagnostics.push(crate::diagnostics::Diagnostic::from_syntax_deprecation(
            name, body, dep,
        ));
    }
    let parse_error_spans: Vec<crate::lexer::Span> =
        parse_result.errors.iter().map(|err| err.span).collect();
    let Some((mut program, mut interner)) =
        parsed_check_program(parse_result, &mut diagnostics, name)
    else {
        return CheckDiagnosticsResult {
            diagnostics,
            success: false,
        };
    };
    // When the parser recovered a partial AST, drop cascade-corrupted items
    // and continue semantic analysis on the remainder so parse diagnostics
    // and the recovered items' semantic diagnostics co-report in one pass.
    if had_parse_errors {
        program = crate::driver::recovered_program_items(program, &parse_error_spans);
    }

    let cli_analysis = crate::cli::analyze(&program, &interner);
    collect_cli_diagnostics(&mut diagnostics, name, body, &cli_analysis.errors);
    // Parse-phase diagnostics already collected must not stop analysis here;
    // CLI-analysis errors still do.
    if diagnostics
        .iter()
        .any(|diag| diag.is_error() && diag.phase != crate::diagnostics::DiagnosticPhase::Parse)
    {
        if let Some(capture) = capture {
            capture.locale_pack = resolved_pack;
            capture.program = Some(program);
            capture.interner = Some(interner);
        }
        return CheckDiagnosticsResult {
            diagnostics,
            success: false,
        };
    }

    let mut pass_config = backend.map_or_else(
        crate::semantic::PassConfig::for_checking,
        crate::semantic::PassConfig::for_target,
    );
    pass_config.edition = edition;
    pass_config.route_aliases = route_aliases;
    pass_config.source_text = Some(std::sync::Arc::from(body));
    // The single-source check assembles its own pass config; carry the caller's advisory budgets
    // across so a CLI override is not replaced by the baked defaults here.
    pass_config.complexity_budget = locale_config.complexity_budget;
    pass_config.kernel_complexity_budget = locale_config.kernel_complexity_budget;
    pass_config.header_comment_budget = locale_config.header_comment_budget;
    // Import templates are caller-owned context: file discovery must use the
    // same expansion policy as semantic path validation, not config defaults.
    pass_config.import_path_templates = templates.cloned();
    let explicit_bindings = locale_config.has_explicit_target_bindings();
    pass_config.annotation_bindings = if explicit_bindings {
        locale_config
            .target_bindings
            .annotations
            .iter()
            .map(|(route, symbol)| {
                (
                    route.clone(),
                    std::collections::BTreeSet::from([symbol.clone()]),
                )
            })
            .collect()
    } else {
        locale_config.lint_annotation_bindings.clone()
    };
    let mut captured_resolved_imports = std::collections::BTreeMap::new();
    let mut self_import_discovered_interface = None;
    if discover_imports && let Some(path) = source_path_for_import_contract(name, locale_config) {
        let contract = crate::program::compile::import_contract_for_file_with_config(
            &path,
            source,
            resolved_pack.as_ref(),
            templates,
            locale_config,
        );
        if extra_contract
            .and_then(|e| e.self_test_import.as_ref())
            .is_some()
        {
            let canonical_self = std::fs::canonicalize(&path).unwrap_or_else(|_| path.clone());
            for (binding, target_path) in &contract.resolved_import_paths {
                let canonical_target =
                    std::fs::canonicalize(target_path).unwrap_or_else(|_| target_path.clone());
                if canonical_target == canonical_self
                    && let Some(iface) = contract.file_interfaces.get(binding)
                    && iface.identity.is_some()
                {
                    self_import_discovered_interface = Some(iface.clone());
                    break;
                }
            }
        }
        captured_resolved_imports = contract.resolved_import_paths;
        if let Some(pack) = resolved_pack.as_mut()
            && let Err(err) =
                crate::locale::merge_library_locale_packs(pack, &contract.library_package_roots)
        {
            diagnostics.push(
                crate::diagnostics::Diagnostic::from_id_bridged_with_message(
                    crate::diagnostics::DiagnosticId::LibraryLocalePackLoadFailed,
                    format!(
                        "failed to load library locale pack: {}",
                        crate::locale::format_locale_pack_load_error(&err)
                    ),
                )
                .with_phase(crate::diagnostics::DiagnosticPhase::Lex)
                .with_file(name.to_owned()),
            );
            return CheckDiagnosticsResult {
                diagnostics,
                success: false,
            };
        }
        // Binding-keyed semantic import tables must use the provider's declared
        // region name, not the parser's provisional path-segment default.
        crate::program::apply_default_import_names(
            &mut program,
            &mut interner,
            &contract.default_import_names,
        );
        pass_config.namespace_exports = contract.namespace_exports;
        pass_config.namespace_seams = contract.namespace_seams;
        pass_config.namespace_declarations = contract.namespace_declarations;
        pass_config.file_interfaces = contract.file_interfaces;
        for (route, symbols) in crate::program::compile::load_library_annotation_bindings_for_config(
            locale_config,
            &contract.library_package_roots,
            backend,
        ) {
            pass_config
                .annotation_bindings
                .entry(route)
                .or_default()
                .extend(symbols);
        }
    }
    if let Some(extra) = extra_contract {
        for (binding, exports) in &extra.namespace_exports {
            pass_config
                .namespace_exports
                .entry(binding.clone())
                .or_insert_with(|| exports.clone());
        }
        for (binding, same_pkg) in &extra.namespace_seams {
            pass_config
                .namespace_seams
                .entry(binding.clone())
                .or_insert(*same_pkg);
        }
        for (binding, decls) in &extra.namespace_declarations {
            pass_config
                .namespace_declarations
                .entry(binding.clone())
                .or_insert_with(|| decls.clone());
        }
        for (binding, interface) in &extra.file_interfaces {
            let effective_interface = if extra.self_test_import.as_deref() == Some(binding.as_str())
                && let Some(discovered) = self_import_discovered_interface.as_ref()
            {
                discovered
            } else {
                interface
            };
            pass_config
                .file_interfaces
                .entry(binding.clone())
                .or_insert_with(|| effective_interface.clone());
        }
        if pass_config.self_test_import.is_none() {
            pass_config
                .self_test_import
                .clone_from(&extra.self_test_import);
        }
        pass_config.is_test_section |= extra.is_test_section || extra.self_test_import.is_some();
    }
    // Forward the merged reader after discovery so imported and local
    // intrinsic spellings resolve through one semantic surface.
    pass_config.locale_pack.clone_from(&resolved_pack);
    // The compilation policy reaches the typed passes: every device mode
    // admits proved local helpers through the same seam the AIR advisory
    // report and the analysis driver use (PassConfig::infer_kernel_helpers).
    pass_config.infer_kernel_helpers = locale_config.device_mode.infers_local_kernel_helpers();
    let semantic_result = crate::semantic::analyze_with_cli(
        &program,
        &pass_config,
        &mut interner,
        cli_analysis.program.as_ref(),
    );

    let report = collect_semantic_check_diagnostics(
        &mut diagnostics,
        name,
        body,
        &semantic_result.diagnostics,
        permissive,
    );

    if let Some(hir) = &semantic_result.hir {
        let mut routes = std::collections::BTreeSet::new();
        for item in &hir.items {
            for annotation in &item.annotations {
                if let Some(route) = annotation.ad_route(&interner) {
                    routes.insert(interner.resolve(route).to_owned());
                }
            }
        }
        for interface in pass_config.file_interfaces.values() {
            routes.extend(interface.routes.keys().cloned());
        }
        diagnostics.extend(single_source_unknown_routes(
            hir, &interner, &routes, name, body,
        ));
    }

    if permissive && report.downgraded > 0 {
        push_permissive_downgrade_diagnostic(&mut diagnostics, name, report.downgraded);
    }

    crate::driver::apply_diagnostic_policy_with_scopes(
        &mut diagnostics,
        &locale_config.diagnostic_policy,
        &semantic_result.scoped_policies,
    );

    let success = !had_parse_errors
        && !had_retired_spelling_errors
        && !diagnostics
            .iter()
            .any(crate::diagnostics::Diagnostic::is_error)
        && (semantic_result.success() || (permissive && report.fatal_errors == 0));

    if let Some(capture) = capture {
        capture.edition = edition;
        capture.locale_pack = resolved_pack;
        capture.program = Some(program);
        capture.interner = Some(interner);
        capture.semantic = Some(semantic_result);
        capture.resolved_imports = captured_resolved_imports;
    }

    CheckDiagnosticsResult {
        // Parse errors and retired-spelling errors are not downgradable, so a
        // recovered parse can never check clean even when recovered items'
        // semantic analysis succeeds.
        success,
        diagnostics,
    }
}

/// Keep deferred locale suggestions separate from immediate mixed-script advisories.
fn collect_locale_diagnostics(
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    locale_candidates: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
    source: &str,
    lex_result: &crate::lexer::LexResult,
) {
    locale_candidates.extend(lex_result.locale_suggestions.iter().map(|suggestion| {
        crate::diagnostics::Diagnostic::from_locale_suggestion(name, source, suggestion)
    }));
    diagnostics.extend(lex_result.mixed_script_advisories.iter().map(|advisory| {
        crate::diagnostics::Diagnostic::from_mixed_script_advisory(name, source, advisory)
    }));
    diagnostics.extend(
        lex_result.advisories.iter().map(|advisory| {
            crate::diagnostics::Diagnostic::from_lex_advisory(name, source, advisory)
        }),
    );
}

/// Convert lexer errors against the same peeled body that supplied their spans.
fn collect_lex_diagnostics(
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
    source: &str,
    errors: &[crate::lexer::LexError],
) {
    diagnostics.extend(
        errors
            .iter()
            .map(|err| crate::diagnostics::Diagnostic::from_lex_error(name, source, err)),
    );
}

/// Retain parser diagnostics even when independent recovered items will be analyzed.
fn collect_parse_diagnostics(
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
    source: &str,
    errors: &[crate::parser::ParseError],
) {
    diagnostics.extend(
        errors
            .iter()
            .map(|err| crate::diagnostics::Diagnostic::from_parse_error(name, source, err)),
    );
}

/// Extract recovered syntax with its interner or report a missing-program invariant failure.
///
/// A missing AST is an internal diagnostic, not permission to check an empty program.
fn parsed_check_program(
    parse_result: crate::parser::ParseResult,
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
) -> Option<(crate::syntax::Program, crate::lexer::Interner)> {
    let crate::parser::ParseResult {
        program, interner, ..
    } = parse_result;
    let Some(program) = program else {
        diagnostics.push(
            crate::diagnostics::Diagnostic::from_id_bridged_with_message(
                crate::diagnostics::DiagnosticId::ParseResultMissingProgram,
                MISSING_PARSE_PROGRAM_MESSAGE,
            )
            .with_phase(crate::diagnostics::DiagnosticPhase::Parse)
            .with_file(name.to_owned()),
        );
        return None;
    };

    Some((program, interner))
}

/// Normalize CLI-annotation failures before later semantic analysis.
fn collect_cli_diagnostics(
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
    source: &str,
    errors: &[crate::semantic::SemanticError],
) {
    diagnostics.extend(
        errors
            .iter()
            .map(|err| crate::diagnostics::Diagnostic::from_semantic_error(name, source, err)),
    );
}

/// Convert semantic diagnostics while counting errors not excused by permissive policy.
///
/// Consult the semantic kind, not localized wording, to decide which records can
/// become warnings. Parse and CLI errors never pass through this downgrade path.
fn collect_semantic_check_diagnostics(
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
    source: &str,
    errors: &[crate::semantic::SemanticError],
    permissive: bool,
) -> CheckErrorTally {
    let mut fatal_errors = 0usize;
    let mut downgraded = 0usize;
    for err in errors {
        let downgraded_error = permissive && err.kind.is_permissive_check_downgrade();
        let mut diagnostic = crate::diagnostics::Diagnostic::from_semantic_error(name, source, err);
        if downgraded_error {
            diagnostic = diagnostic.with_severity(crate::diagnostics::Severity::Warning);
            downgraded += 1;
        } else if err.is_error() {
            fatal_errors += 1;
        }
        diagnostics.push(diagnostic);
    }

    CheckErrorTally {
        fatal_errors,
        downgraded,
    }
}

/// Make policy-induced acceptance visible with a tool warning and a structured count.
fn push_permissive_downgrade_diagnostic(
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
    downgraded: usize,
) {
    diagnostics.push(
        crate::diagnostics::Diagnostic::from_id_bridged_with_message(
            crate::diagnostics::DiagnosticId::PermissiveSemanticErrorsDowngraded,
            PERMISSIVE_DOWNGRADE_MESSAGE,
        )
        .with_phase(crate::diagnostics::DiagnosticPhase::Tool)
        .with_arg("count", downgraded.to_string())
        .with_file(name.to_owned()),
    );
}

/// Resolve calls for the single-source checking adapter using its import contract.
fn single_source_unknown_routes(
    hir: &radix_hir::HirModule,
    interner: &crate::lexer::Interner,
    routes: &std::collections::BTreeSet<String>,
    file: &str,
    body: &str,
) -> Vec<crate::diagnostics::Diagnostic> {
    use radix_hir::visit::{HirVisitor, walk_expr};
    struct Calls<'a> {
        interner: &'a crate::lexer::Interner,
        routes: &'a std::collections::BTreeSet<String>,
        file: &'a str,
        body: &'a str,
        errors: Vec<crate::diagnostics::Diagnostic>,
    }
    impl HirVisitor for Calls<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Route { route, .. } = &expr.kind {
                let name = self.interner.resolve(*route);
                // Lowering has already expanded aliases; a remaining bare namespace
                // is diagnosed by the semantic route pass instead.
                if !self.routes.contains(name)
                    && !(crate::semantic::passes::routes::ad_route_shape_is_valid(name)
                        && crate::semantic::passes::routes::expand_route(name, &Default::default())
                            .is_err())
                    && !crate::semantic::passes::routes::ad_route_is_reserved(name)
                    && !faber_leaf_routes::is_route(name)
                {
                    self.errors.push(
                        crate::diagnostics::Diagnostic::from_id_bridged_with_message(
                            crate::diagnostics::DiagnosticId::UnknownCallRoute,
                            format!("unknown call route `{name}`"),
                        )
                        .with_phase(crate::diagnostics::DiagnosticPhase::Resolve)
                        .with_arg("route", name)
                        .with_source_context(self.file, self.body, expr.span),
                    );
                }
            }
            walk_expr(self, expr);
        }
    }
    let mut calls = Calls {
        interner,
        routes,
        file,
        body,
        errors: Vec::new(),
    };
    calls.visit_program(hir);
    calls.errors
}
