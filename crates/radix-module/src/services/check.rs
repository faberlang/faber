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
const PERMISSIVE_DOWNGRADE_MESSAGE: &str = "permissive mode downgraded unresolved/import-driven semantic errors";

/// Semantic-only counts after permissive policy, excluding earlier phase failures.
struct CheckErrorTally {
    /// Error diagnostics that still block acceptance after allowed downgrades.
    fatal_errors: usize,
    /// Selected semantic diagnostics converted to warnings, for the summary note.
    downgraded: usize,
}

/// Opt an existing file name into discovery without rereading the consumer text.
///
/// Metadata failures and directories are treated like synthetic names, not
/// reported as source-load errors. This probe does not canonicalize path aliases.
fn source_path_for_import_contract(name: &str) -> Option<std::path::PathBuf> {
    let path = std::path::PathBuf::from(name);
    if path.is_file() { Some(path) } else { None }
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
pub fn check_diagnostics_for_source(name: &str, source: &str, permissive: bool) -> CheckDiagnosticsResult {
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
    check_diagnostics_for_source_with_backend(name, source, permissive, code_pack, templates, locale_config, None)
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
    // Reader-locale suggestions wait until the check result is known: an
    // edit-distance guess is shown only where an error sits at its span.
    let mut locale_candidates = Vec::new();
    let mut result = check_source_deferring_locale(
        name,
        source,
        permissive,
        code_pack,
        templates,
        locale_config,
        backend,
        &mut locale_candidates,
    );
    let kept = crate::diagnostics::Diagnostic::filter_locale_suggestions(locale_candidates, &result.diagnostics);
    result.diagnostics.extend(kept);
    // WHY: a failed check of a source with no declared locale is the case where
    // a wrong-locale read hides behind unknown-identifier errors. The note is
    // advisory only; it never changes the locale the source was read in.
    if !result.success && code_pack.is_none() && !source_declares_locale(name, source) {
        let body = crate::driver::peel_raw_source(name, source).map_or(source, |peeled| peeled.body);
        if let Some(note) = crate::driver::latin_source_reads_as_other_locale(locale_config, name, body) {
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

/// Run the phase pipeline while deferring suggestions until error spans are known.
///
/// Lex/load failures stop immediately; recovered parse items can still produce
/// semantic diagnostics. `locale_candidates` is advisory output to be filtered
/// by the outer wrapper, not part of the success tally.
fn check_source_deferring_locale(
    name: &str,
    source: &str,
    permissive: bool,
    code_pack: Option<&crate::locale::LocalePack>,
    templates: Option<&std::collections::BTreeMap<String, String>>,
    locale_config: &crate::driver::Config,
    backend: Option<crate::codegen::Target>,
    locale_candidates: &mut Vec<crate::diagnostics::Diagnostic>,
) -> CheckDiagnosticsResult {
    let mut diagnostics = Vec::new();
    let peeled = match crate::driver::peel_raw_source(name, source) {
        Ok(peeled) => peeled,
        Err(error) => {
            diagnostics.push(crate::driver::source_load_diagnostic(name, &error));
            return CheckDiagnosticsResult { diagnostics, success: false };
        }
    };
    diagnostics.extend(crate::driver::section_warning_diagnostics(name, &peeled.warnings));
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
                return CheckDiagnosticsResult { diagnostics, success: false };
            }
        },
    };
    let mut resolved_pack = match declared_pack.or_else(|| locale_config.locale_pack.clone()) {
        Some(pack) => Some(pack),
        None => match crate::driver::default_code_pack(locale_config) {
            Ok(pack) => Some(pack),
            Err(diagnostic) => {
                diagnostics.push(*diagnostic);
                return CheckDiagnosticsResult { diagnostics, success: false };
            }
        },
    };

    if crate::driver::check_peeled_faber_version_for_config(locale_config, &peeled, name, &mut diagnostics).is_err() {
        return CheckDiagnosticsResult { diagnostics, success: false };
    }

    let Ok(edition) = crate::driver::resolve_peeled_edition_for_config(locale_config, &peeled, name, &mut diagnostics)
    else {
        return CheckDiagnosticsResult { diagnostics, success: false };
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
        return CheckDiagnosticsResult { diagnostics, success: false };
    }

    let parse_result = crate::parser::parse_with_options(
        lex_result,
        crate::parser::ParseOptions { allow_bodyless_functions: false, edition },
    );
    let had_parse_errors = !parse_result.success();
    if had_parse_errors {
        collect_parse_diagnostics(&mut diagnostics, name, body, &parse_result.errors);
    }
    let mut had_retired_spelling_errors = false;
    for dep in &parse_result.deprecated_spellings {
        let diag = crate::diagnostics::Diagnostic::from_deprecated_spelling(name, body, edition, dep);
        if diag.is_error() {
            had_retired_spelling_errors = true;
        }
        diagnostics.push(diag);
    }
    for span in &parse_result.deprecated_radix_annotations {
        let diag = crate::diagnostics::Diagnostic::from_deprecated_radix_annotation(name, body, edition, *span);
        if diag.is_error() {
            had_retired_spelling_errors = true;
        }
        diagnostics.push(diag);
    }
    for dep in &parse_result.syntax_deprecations {
        diagnostics.push(crate::diagnostics::Diagnostic::from_syntax_deprecation(name, body, dep));
    }
    let parse_error_spans: Vec<crate::lexer::Span> = parse_result.errors.iter().map(|err| err.span).collect();
    let Some((mut program, mut interner)) = parsed_check_program(parse_result, &mut diagnostics, name) else {
        return CheckDiagnosticsResult { diagnostics, success: false };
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
        return CheckDiagnosticsResult { diagnostics, success: false };
    }

    let mut pass_config = backend.map_or_else(
        crate::semantic::PassConfig::for_checking,
        crate::semantic::PassConfig::for_target,
    );
    pass_config.edition = edition;
    // Import templates are caller-owned context: file discovery must use the
    // same expansion policy as semantic path validation, not config defaults.
    pass_config.import_path_templates = templates.cloned();
    let explicit_bindings = locale_config.has_explicit_target_bindings();
    pass_config.annotation_bindings = if explicit_bindings {
        locale_config
            .target_bindings
            .annotations
            .iter()
            .map(|(route, symbol)| (route.clone(), std::collections::BTreeSet::from([symbol.clone()])))
            .collect()
    } else {
        locale_config.lint_annotation_bindings.clone()
    };
    if let Some(path) = source_path_for_import_contract(name) {
        let contract = crate::program::compile::import_contract_for_file_with_config(
            &path,
            source,
            resolved_pack.as_ref(),
            templates,
            locale_config,
        );
        if let Some(pack) = resolved_pack.as_mut()
            && let Err(err) = crate::locale::merge_library_locale_packs(pack, &contract.library_package_roots)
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
            return CheckDiagnosticsResult { diagnostics, success: false };
        }
        // Binding-keyed semantic import tables must use the provider's declared
        // region name, not the parser's provisional path-segment default.
        crate::program::apply_default_import_names(&mut program, &mut interner, &contract.default_import_names);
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
    // Forward the merged reader after discovery so imported and local
    // intrinsic spellings resolve through one semantic surface.
    pass_config.locale_pack.clone_from(&resolved_pack);
    // The compilation policy reaches the typed passes: every device mode
    // admits proved local helpers through the same seam the AIR advisory
    // report and the analysis driver use (PassConfig::infer_kernel_helpers).
    pass_config.infer_kernel_helpers = locale_config.device_mode.infers_local_kernel_helpers();
    let semantic_result =
        crate::semantic::analyze_with_cli(&program, &pass_config, &mut interner, cli_analysis.program.as_ref());

    let report =
        collect_semantic_check_diagnostics(&mut diagnostics, name, body, &semantic_result.diagnostics, permissive);

    if permissive && report.downgraded > 0 {
        push_permissive_downgrade_diagnostic(&mut diagnostics, name, report.downgraded);
    }

    crate::driver::apply_diagnostic_policy_with_scopes(
        &mut diagnostics,
        &locale_config.diagnostic_policy,
        &semantic_result.scoped_policies,
    );

    CheckDiagnosticsResult {
        // Parse errors and retired-spelling errors are not downgradable, so a
        // recovered parse can never check clean even when recovered items'
        // semantic analysis succeeds.
        success: !had_parse_errors
            && !had_retired_spelling_errors
            && !diagnostics
                .iter()
                .any(crate::diagnostics::Diagnostic::is_error)
            && (semantic_result.success() || (permissive && report.fatal_errors == 0)),
        diagnostics,
    }
}

/// Keep speculative locale suggestions separate from unconditional mixed-script advisories.
fn collect_locale_diagnostics(
    diagnostics: &mut Vec<crate::diagnostics::Diagnostic>,
    locale_candidates: &mut Vec<crate::diagnostics::Diagnostic>,
    name: &str,
    source: &str,
    lex_result: &crate::lexer::LexResult,
) {
    locale_candidates.extend(
        lex_result
            .locale_suggestions
            .iter()
            .map(|suggestion| crate::diagnostics::Diagnostic::from_locale_suggestion(name, source, suggestion)),
    );
    diagnostics.extend(
        lex_result
            .mixed_script_advisories
            .iter()
            .map(|advisory| crate::diagnostics::Diagnostic::from_mixed_script_advisory(name, source, advisory)),
    );
    diagnostics.extend(
        lex_result
            .advisories
            .iter()
            .map(|advisory| crate::diagnostics::Diagnostic::from_lex_advisory(name, source, advisory)),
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
    let crate::parser::ParseResult { program, interner, .. } = parse_result;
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

    CheckErrorTally { fatal_errors, downgraded }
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
