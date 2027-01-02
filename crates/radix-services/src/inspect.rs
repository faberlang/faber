//! Source-phase inspection payloads, separate from product printing and exit policy.
//!
//! Lex and parse return token or syntax summaries, with opt-in recursive AST inspection.
//! HIR inspection runs collection/resolution prerequisites and lowering, not
//! typechecking or the full analyzed-module pipeline. CLI inspection reports
//! annotation analysis. With `mir-core`, MIR inspection instead performs full
//! driver analysis and HIR-to-MIR lowering/validation before producing a dump.
//! None of these routes executes the program or a target compiler.
//!
//! Inputs are whole source documents with a diagnostic name and reader policy.
//! `SourceFile` peels frontmatter; spans and displayed positions here refer to
//! its body. Lex/parse JSON also records the raw document's body byte offset.
//! HIR IDs and symbols remain local to the matching module/interner. Summaries
//! and presentation subsets are debug output, not FHIR/FMIR serialization.
//!
//! Source/locale and prerequisite failures return error lines without a payload;
//! failures in the inspected phase can instead appear inside JSON. Callers must
//! inspect `success`, not merely whether `errors` is empty. Locale loading and
//! on-disk import discovery may read files; no artifact is written, terminal
//! output printed, or process exited. Product adapters consume these values.
//! Reader selection for lex/parse/HIR/CLI inspection honors declared frontmatter
//! before a configured pack, even an explicit one; the analyzed MIR route uses
//! the driver's override policy instead. These are distinct observation paths.

use super::json::{
    annotation_json, cli_analysis_json, diagnostic_error_json, escape_json, frontmatter_json,
    leading_trivia_json, presentation_json,
};
use crate::diagnostics::DiagnosticConvert;
use std::fmt::Write;

/// Inspection output and phase status, independent of any terminal/exit policy.
///
/// Failures in the inspected phase may still produce JSON with its own error
/// array; prerequisite failures instead populate `errors` and leave `text` empty.
/// An empty outer error list therefore does not imply success.
#[derive(Debug)]
pub struct SourceInspection {
    /// Rendered JSON payload, including inspected-phase diagnostics, or empty
    /// when preparation/prerequisites failed before a payload could be built.
    pub text: String,
    /// Whether this inspection's phases succeeded, not full compilation status.
    /// In particular, successful HIR inspection does not prove typechecking.
    pub success: bool,
    /// Human-readable prerequisite/load failures outside the JSON payload.
    /// Empty when phase errors are embedded in `text`, including on failure.
    pub errors: Vec<String>,
}

/// Peel inline raw text while retaining its diagnostic name and body-relative index.
pub(super) fn source_file(
    name: impl Into<String>,
    source: String,
) -> Result<crate::driver::SourceFile, String> {
    crate::driver::SourceFile::inline(name, source).map_err(|error| error.to_string())
}

/// Render a body-relative byte offset as a one-based byte line/column location.
fn format_location(source_file: &crate::driver::SourceFile, offset: u32) -> String {
    let (line, column) = source_file.offset_to_line_col(offset);
    format!("{}:{}:{}", source_file.name.as_str(), line, column)
}

/// Use file identity alone when a diagnostic has no primary span.
pub(super) fn format_optional_location(
    source_file: &crate::driver::SourceFile,
    span: Option<crate::lexer::Span>,
) -> String {
    match span {
        Some(span) => format_location(source_file, span.start),
        None => source_file.name.clone(),
    }
}

/// Use the shared diagnostic converter rather than lexer debug wording.
/// Normalize a lexer error through the shared diagnostic converter.
fn lex_error_diagnostic(
    source_file: &crate::driver::SourceFile,
    err: &crate::lexer::LexError,
) -> crate::diagnostics::Diagnostic {
    crate::diagnostics::Diagnostic::from_lex_error(&source_file.name, &source_file.content, err)
}

/// Normalize a parser error through the shared diagnostic converter with peeled-body spans.
fn parse_error_diagnostic(
    source_file: &crate::driver::SourceFile,
    err: &crate::parser::ParseError,
) -> crate::diagnostics::Diagnostic {
    crate::diagnostics::Diagnostic::from_parse_error(&source_file.name, &source_file.content, err)
}

/// Bridge lowering's structured arguments through semantic diagnostic normalization.
/// The inspected error retains its own span; no typecheck result is fabricated.
fn lower_error_diagnostic(
    source_file: &crate::driver::SourceFile,
    err: &crate::hir::LowerError,
) -> crate::diagnostics::Diagnostic {
    let mut semantic_error = crate::semantic::SemanticError::structured(
        crate::semantic::SemanticErrorKind::LoweringError,
        err.span,
    );
    semantic_error.diagnostic_id = err.diagnostic_id;
    semantic_error.args.extend(err.args.clone());
    crate::diagnostics::Diagnostic::from_semantic_error(
        &source_file.name,
        &source_file.content,
        &semantic_error,
    )
}

/// Render prerequisite semantic failures without exporting resolver-owned objects.
fn semantic_error_message(
    source_file: &crate::driver::SourceFile,
    err: &crate::semantic::SemanticError,
) -> String {
    crate::diagnostics::Diagnostic::from_semantic_error(
        &source_file.name,
        &source_file.content,
        err,
    )
    .message
}

/// Tokenize raw source under the default reader policy and return inspection JSON.
///
/// The payload includes token kinds, body-relative byte spans, and identifier
/// spellings/reader keyword identities. Lexer errors stay in the JSON and set
/// `success` false; source-load or locale failures instead return outer error
/// lines with empty text. This route does not parse or resolve imports.
#[must_use]
pub fn lex_inspection_for_source(name: &str, source: &str) -> SourceInspection {
    lex_inspection_for_source_with_config(name, source, &crate::driver::Config::default())
}

/// [`lex_inspection_for_source`] under a caller-owned locale policy: the
/// frontmatter locale resolves through `locale_config`'s root and product
/// loader, so a product binary inspects a declared locale with no workspace
/// `locale/` tree beside it.
///
/// A declared locale takes precedence over `locale_config.locale_pack` here;
/// without a declaration the configured pack or default code pack is used.
/// Only reader-loading policy is consumed, not target/warning configuration.
/// Failure placement and token/span meanings match the default-config route.
#[must_use]
pub fn lex_inspection_for_source_with_config(
    name: &str,
    source: &str,
    locale_config: &crate::driver::Config,
) -> SourceInspection {
    let source_file = match source_file(name.to_owned(), source.to_owned()) {
        Ok(file) => file,
        Err(error) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors: vec![error],
            };
        }
    };
    let result = match lex_reader_surface(&source_file, locale_config) {
        Ok(result) => result,
        Err(error) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors: vec![error],
            };
        }
    };
    SourceInspection {
        text: lex_json(&source_file, &result),
        success: result.success(),
        errors: Vec::new(),
    }
}

/// Lex the peeled body under its frontmatter reader locale; absent frontmatter
/// falls back to the session pack, then the no-locale default. A declared locale
/// that cannot be resolved under `locale_config` is an error — never a silent
/// read in another surface.
fn lex_reader_surface(
    source_file: &crate::driver::SourceFile,
    locale_config: &crate::driver::Config,
) -> Result<crate::lexer::LexResult, String> {
    let declared = crate::program::compile::frontmatter_locale_pack_from_frontmatter(
        locale_config,
        source_file.frontmatter.as_ref(),
    )
    .map_err(|diagnostic| format!("error: {}", diagnostic.message))?;
    let pack = match declared.or_else(|| locale_config.locale_pack.clone()) {
        Some(pack) => pack,
        None => crate::driver::default_code_pack(locale_config)
            .map_err(|diagnostic| diagnostic.message)?,
    };
    Ok(crate::lexer::lex_with_locale_pack(
        source_file.content.as_str(),
        &pack,
    ))
}

/// Include lexer errors in the inspected payload, not the outer prerequisite list.
/// The interner and keyword identities come from this exact lex result.
fn lex_json(source_file: &crate::driver::SourceFile, result: &crate::lexer::LexResult) -> String {
    let mut out = String::new();
    writeln!(out, "{{").ok();
    writeln!(out, "  \"file\": \"{}\",", escape_json(&source_file.name)).ok();
    writeln!(
        out,
        "  \"frontmatter\": {},",
        frontmatter_json(source_file.frontmatter.as_ref())
    )
    .ok();
    writeln!(
        out,
        "  \"body_byte_offset\": {},",
        source_file.body_byte_offset
    )
    .ok();
    writeln!(out, "  \"success\": {},", result.success()).ok();
    writeln!(out, "  \"tokens\": [").ok();
    for (i, token) in result.tokens.iter().enumerate() {
        let comma = if i + 1 < result.tokens.len() { "," } else { "" };
        writeln!(
            out,
            "    {{ \"kind\": \"{}\", \"span\": [{}, {}]{} }}{}",
            escape_json(&token_kind_display(&token.kind)),
            token.span.start,
            token.span.end,
            ident_fields_json(result, &token.kind),
            comma
        )
        .ok();
    }
    writeln!(out, "  ],").ok();
    writeln!(out, "  \"errors\": [").ok();
    for (i, err) in result.errors.iter().enumerate() {
        let comma = if i + 1 < result.errors.len() { "," } else { "" };
        let diagnostic = lex_error_diagnostic(source_file, err);
        writeln!(
            out,
            "    {}{}",
            diagnostic_error_json(&diagnostic, err.span),
            comma
        )
        .ok();
    }
    writeln!(out, "  ]").ok();
    writeln!(out, "}}").ok();
    out
}

/// Identifier spelling and, when the parser may claim it as a keyword, its
/// Latin registry identity. Keywords lex as identifiers on every surface, so
/// this is the locale-normalized view of the token stream.
fn ident_fields_json(result: &crate::lexer::LexResult, kind: &crate::lexer::TokenKind) -> String {
    let crate::lexer::TokenKind::Ident(symbol) = kind else {
        return String::new();
    };
    let text = result.interner.resolve(*symbol);
    let mut fields = format!(", \"text\": \"{}\"", escape_json(text));
    if let Some(latin) = result.reader_keyword_latin_keys.get(text) {
        write!(fields, ", \"keyword\": \"{}\"", escape_json(latin)).ok();
    }
    fields
}

/// Bound token debug labels for readable inspection, not for round-trip parsing.
fn token_kind_display(kind: &crate::lexer::TokenKind) -> String {
    let kind = format!("{kind:?}");
    if kind.len() > 60 {
        let end = kind
            .char_indices()
            .take_while(|(index, _)| *index <= 57)
            .last()
            .map_or(0, |(index, _)| index);
        format!("{}...", &kind[..end])
    } else {
        kind
    }
}

/// Parse raw source under the default reader policy and return a top-level AST summary.
///
/// Lex failures prevent parsing and return outer error lines with empty text.
/// Parse failures return JSON with errors and any recovered AST summary, setting
/// `success` false. This is not a recursive AST serialization or semantic check.
#[must_use]
pub fn parse_inspection_for_source(name: &str, source: &str) -> SourceInspection {
    parse_inspection_for_source_with_config(name, source, &crate::driver::Config::default())
}

/// [`parse_inspection_for_source`] under a caller-owned locale policy (see
/// [`lex_inspection_for_source_with_config`]).
///
/// Uses frontmatter, then the configured/default reader; target and warning
/// settings do not turn inspection into compilation. Lex/load failures are
/// outer errors; parser recovery and parser errors are represented in JSON.
#[must_use]
pub fn parse_inspection_for_source_with_config(
    name: &str,
    source: &str,
    locale_config: &crate::driver::Config,
) -> SourceInspection {
    inspect_parse(name, source, locale_config, false)
}

/// Like [`parse_inspection_for_source_with_config`], with the complete parsed
/// program in `ast`. The tree shape follows compiler internals and may change.
#[must_use]
pub fn full_parse_inspection_for_source_with_config(
    name: &str,
    source: &str,
    locale_config: &crate::driver::Config,
) -> SourceInspection {
    inspect_parse(name, source, locale_config, true)
}

fn inspect_parse(
    name: &str,
    source: &str,
    locale_config: &crate::driver::Config,
    full: bool,
) -> SourceInspection {
    let source_file = match source_file(name.to_owned(), source.to_owned()) {
        Ok(file) => file,
        Err(error) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors: vec![error],
            };
        }
    };
    let lex_result = match lex_reader_surface(&source_file, locale_config) {
        Ok(result) => result,
        Err(error) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors: vec![error],
            };
        }
    };
    if !lex_result.success() {
        return SourceInspection {
            text: String::new(),
            success: false,
            errors: lexer_error_lines(&source_file, &lex_result.errors),
        };
    }
    let parse_result = crate::parser::parse(lex_result);
    match parse_json(&source_file, &parse_result, full) {
        Ok(text) => SourceInspection {
            text,
            success: parse_result.success(),
            errors: Vec::new(),
        },
        Err(error) => SourceInspection {
            text: String::new(),
            success: false,
            errors: vec![format!("{name}: cannot serialize parsed syntax: {error}")],
        },
    }
}

/// Preserve recovered syntax summaries alongside parse errors for inspection.
fn parse_json(
    source_file: &crate::driver::SourceFile,
    parse_result: &crate::parser::ParseResult,
    full: bool,
) -> serde_json::Result<String> {
    let mut out = String::new();
    writeln!(out, "{{").ok();
    writeln!(out, "  \"file\": \"{}\",", escape_json(&source_file.name)).ok();
    writeln!(
        out,
        "  \"frontmatter\": {},",
        frontmatter_json(source_file.frontmatter.as_ref())
    )
    .ok();
    writeln!(
        out,
        "  \"body_byte_offset\": {},",
        source_file.body_byte_offset
    )
    .ok();
    writeln!(out, "  \"success\": {},", parse_result.success()).ok();
    if let Some(program) = &parse_result.program {
        writeln!(out, "  \"statements\": {},", program.statements.len()).ok();
        if full {
            let tree = super::ast_json::render(program, &parse_result.interner)?;
            writeln!(out, "  \"ast\": {tree},").ok();
        } else {
            write_parse_ast_json(&mut out, program, &parse_result.interner);
        }
    } else {
        writeln!(out, "  \"ast\": null,").ok();
    }
    writeln!(out, "  \"errors\": [").ok();
    for (i, err) in parse_result.errors.iter().enumerate() {
        let comma = if i + 1 < parse_result.errors.len() {
            ","
        } else {
            ""
        };
        let diagnostic = parse_error_diagnostic(source_file, err);
        writeln!(
            out,
            "    {}{}",
            diagnostic_error_json(&diagnostic, err.span),
            comma
        )
        .ok();
    }
    writeln!(out, "  ]").ok();
    writeln!(out, "}}").ok();
    Ok(out)
}

/// Render statement IDs, variant labels, spans, trivia, and annotation kinds.
/// Deliberately omit recursive children and semantic facts: these are AST summaries.
fn write_parse_ast_json(
    out: &mut String,
    program: &crate::syntax::Program,
    interner: &crate::lexer::Interner,
) {
    writeln!(out, "  \"ast\": [").ok();
    for (i, stmt) in program.statements.iter().enumerate() {
        let comma = if i + 1 < program.statements.len() {
            ","
        } else {
            ""
        };
        let kind = format!("{:?}", stmt.kind);
        writeln!(
            out,
            "    {{ \"id\": {}, \"kind\": \"{}\", \"span\": [{}, {}], \"leading_trivia\": [{}], \"annotations\": [{}] }}{}",
            stmt.id,
            debug_variant_name(&kind),
            stmt.span.start,
            stmt.span.end,
            leading_trivia_json(&stmt.leading_trivia, interner),
            annotation_json(&stmt.annotations),
            comma
        ).ok();
    }
    writeln!(out, "  ],").ok();
}

/// Lower parsed source to a HIR summary without typechecking or code generation.
///
/// Uses default reader configuration. Existing file names enable program-layer
/// import discovery; synthetic names keep an empty contract. Parse, collection,
/// import-installation, and resolution failures return outer error lines without
/// JSON. Lowering diagnostics remain in the payload; errors make `success` false.
#[must_use]
pub fn hir_inspection_for_source(name: &str, source: &str) -> SourceInspection {
    hir_inspection_for_source_with_config(name, source, &crate::driver::Config::default())
}

/// [`hir_inspection_for_source`] under a caller-owned locale policy (see
/// [`lex_inspection_for_source_with_config`]); the session the import
/// contract walk mints carries the same root and loader.
///
/// The contract's inferred names are applied before collection. Imported
/// interfaces are remapped into the fresh resolver/type arena before resolution;
/// lowering consumes that coherent state and returns presentation with HIR.
/// This path does not install the full driver's CLI/annotation/typecheck context:
/// a successful summary is not an analyzed-module or backend-admission proof.
/// Load/prerequisite failures return outer errors; lowering failures stay in JSON.
#[must_use]
pub fn hir_inspection_for_source_with_config(
    name: &str,
    source: &str,
    locale_config: &crate::driver::Config,
) -> SourceInspection {
    let source_file = match source_file(name.to_owned(), source.to_owned()) {
        Ok(file) => file,
        Err(error) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors: vec![error],
            };
        }
    };
    let (mut program, mut interner) = match parse_inspect_program(&source_file, locale_config) {
        Ok(parsed) => parsed,
        Err(errors) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors,
            };
        }
    };
    // Imports resolve as check does: the program layer discovers the import
    // contract for an on-disk source (in-memory names keep an empty one).
    let session = crate::driver::Session::new(locale_config.clone());
    let prepared = match crate::program::prepare_program_module_for_name(
        &source_file.name,
        source,
        &session,
    ) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors: vec![format!("error: {}", diagnostic.message)],
            };
        }
    };
    let contract = prepared.contract;
    crate::program::apply_default_import_names(
        &mut program,
        &mut interner,
        &contract.default_import_names,
    );
    let (mut resolver, mut types) = match prepare_hir_prerequisites(
        &source_file,
        &program,
        &mut interner,
        &contract,
        locale_config,
    ) {
        Ok(ready) => ready,
        Err(errors) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors,
            };
        }
    };
    let (lowered, errors) = crate::hir::lower(crate::hir::LowerRequest {
        program: &program,
        resolver: &mut resolver,
        types: &mut types,
        interner: &mut interner,
        cli_program: None,
        locale_pack: None,
        annotation_contracts: None,
    });
    SourceInspection {
        text: hir_inspection_json(
            &source_file,
            &lowered.hir,
            Some(&lowered.presentation),
            &interner,
            &errors,
        ),
        success: hir_lowering_succeeded(&errors),
        errors: Vec::new(),
    }
}

fn hir_lowering_succeeded(diagnostics: &[crate::hir::LowerError]) -> bool {
    diagnostics.iter().all(|diagnostic| {
        matches!(
            diagnostic.kind,
            crate::semantic::SemanticErrorKind::Warning(_)
        )
    })
}

/// Format an already-loaded HIR module as an inspection summary without validating it.
///
/// `interner`, `hir`, and any `presentation` must belong to the same module;
/// `source_file` must describe the body addressed by their spans. `None`
/// presentation is rendered as JSON `null`, not reconstructed from HIR. The
/// output includes top-level item identities/kinds/spans and a presentation
/// subset, not function bodies, expression types, or a serializable artifact.
///
/// `errors` are lowering diagnostics from that run. The JSON success flag is
/// false only for error diagnostics, not evidence of typecheck or target acceptance.
/// An empty HIR item list is a valid summary, including for entry-only modules;
/// the entry block itself is not dumped. No arena or ID coherence is checked.
///
/// # Panics
///
/// Panics if a presentation comment symbol is out of range for `interner`.
#[must_use]
pub fn hir_inspection_json(
    source_file: &crate::driver::SourceFile,
    hir: &crate::hir::HirModule,
    presentation: Option<&radix_hir::HirPresentation>,
    interner: &crate::lexer::Interner,
    errors: &[crate::hir::LowerError],
) -> String {
    let mut out = String::new();
    writeln!(out, "{{").ok();
    writeln!(out, "  \"file\": \"{}\",", escape_json(&source_file.name)).ok();
    writeln!(
        out,
        "  \"frontmatter\": {},",
        frontmatter_json(source_file.frontmatter.as_ref())
    )
    .ok();
    writeln!(out, "  \"success\": {},", hir_lowering_succeeded(errors)).ok();
    writeln!(out, "  \"items\": {},", hir.items.len()).ok();
    match presentation {
        Some(presentation) => {
            writeln!(
                out,
                "  \"presentation\": {},",
                presentation_json(presentation, interner)
            )
            .ok();
        }
        None => {
            writeln!(out, "  \"presentation\": null,").ok();
        }
    }
    writeln!(out, "  \"hir\": [").ok();
    for (i, item) in hir.items.iter().enumerate() {
        let comma = if i + 1 < hir.items.len() { "," } else { "" };
        let kind = format!("{:?}", item.kind);
        writeln!(
            out,
            "    {{ \"id\": {:?}, \"def_id\": {:?}, \"kind\": \"{}\", \"span\": [{}, {}] }}{}",
            item.id.0,
            item.def_id.0,
            debug_variant_name(&kind),
            item.span.start,
            item.span.end,
            comma
        )
        .ok();
    }
    writeln!(out, "  ],").ok();
    writeln!(out, "  \"errors\": [").ok();
    for (i, err) in errors.iter().enumerate() {
        let comma = if i + 1 < errors.len() { "," } else { "" };
        let diagnostic = lower_error_diagnostic(source_file, err);
        writeln!(
            out,
            "    {}{}",
            diagnostic_error_json(&diagnostic, err.span),
            comma
        )
        .ok();
    }
    writeln!(out, "  ]").ok();
    writeln!(out, "}}").ok();
    out
}

/// Analyze raw source, lower to validated MIR, and return its canonical S-expression section.
///
/// Uses the default driver config with the development locale root. Existing
/// file names enable import discovery; no program is executed and no persisted
/// artifact is loaded. Unlike HIR inspection, this runs the analyzed route.
///
/// # Errors
///
/// Returns source-load, import-preparation, analysis, MIR-lowering, or validation
/// failures as human-readable lines, with no partial document.
#[cfg(feature = "mir-core")]
pub fn mir_output_for_source(name: &str, raw_source: &str) -> Result<String, Vec<String>> {
    mir_output_for_source_with_config(
        name,
        raw_source,
        crate::driver::Config::default().with_dev_locale_root(),
    )
}

/// [`mir_output_for_source`] under a caller-chosen driver config, so the
/// product CLI can read the source in its default reader locale (a file's own
/// frontmatter `locale` participates in the driver's reader policy).
///
/// The prepared session and import contract travel together into analysis.
/// Success returns an IR-only section containing validated MIR, not FMIR bytes or executable
/// output. Lowering options use defaults except that helper inference follows
/// the prepared session's eligible device mode. Analysis warnings are not included
/// in a successful document. Locale/import preparation may read files.
///
/// # Errors
///
/// Returns load/preparation/analysis failures and unsupported or invalid MIR as
/// formatted error lines. No partial document is returned and no program is run.
#[cfg(feature = "mir-core")]
pub fn mir_output_for_source_with_config(
    name: &str,
    raw_source: &str,
    config: crate::driver::Config,
) -> Result<String, Vec<String>> {
    mir_output_for_source_with_arena(name, raw_source, config, false)
}

/// Emit canonical validated MIR with an optional self-contained validation arena.
///
/// # Errors
/// Returns source, analysis, lowering, validation, or serialization failures.
#[cfg(feature = "mir-core")]
pub fn mir_output_for_source_with_arena(
    name: &str,
    raw_source: &str,
    config: crate::driver::Config,
    arena: bool,
) -> Result<String, Vec<String>> {
    let source_file =
        source_file(name.to_owned(), raw_source.to_owned()).map_err(|error| vec![error])?;
    let session = crate::driver::Session::new(config);
    let prepared = match crate::program::prepare_program_module_for_name(
        &source_file.name,
        raw_source,
        &session,
    ) {
        Ok(prepared) => prepared,
        Err(diagnostic) => {
            return Err(format_mir_frontend_diagnostics(
                &source_file,
                vec![*diagnostic],
            ));
        }
    };

    let mut analysis = match crate::driver::analyze_source(
        &prepared.session,
        &source_file.name,
        raw_source,
        crate::driver::AnalyzeRequest {
            cli_program: None,
            contract: prepared.contract,
        },
    ) {
        Ok(analysis) => analysis,
        Err(diagnostics) => return Err(format_mir_frontend_diagnostics(&source_file, diagnostics)),
    };

    let options = crate::mir::MirLoweringOptions {
        reduction_labeled_coordinates: std::sync::Arc::new(
            analysis.presentation.loops.labeled_coordinates.clone(),
        ),
        reduction_group_key_candidates: std::sync::Arc::new(
            analysis.presentation.loops.group_key_candidates.clone(),
        ),
        ..crate::mir::MirLoweringOptions::canonical()
    };
    if arena {
        crate::mir::prepare_mir_lowering_interner(&mut analysis.interner);
        let lowered =
            crate::driver::lower_mir_with_options_for_target(&mut analysis, false, options)
                .map_err(|error| vec![format!("error: {}", error.message)])?;
        return radix_mir::sexp::serde_codec::encode_arena_document(
            lowered.validated.program(),
            lowered.validated.validation(),
        )
        .map(|document| format!("+++ sexp mir\n{document}\n"))
        .map_err(|error| vec![format!("error: {error}")]);
    }
    match crate::mir::lower_analyzed_unit(analysis.application_view(), options) {
        Ok(lowered) => radix_mir::sexp::serde_codec::encode_document(lowered.validated.program())
            .map(|document| format!("+++ sexp mir\n{document}\n"))
            .map_err(|error| vec![format!("error: {error}")]),
        Err(errors) => Err(format_mir_errors(&source_file, errors)),
    }
}

/// Retain catalog lookup keys and primary locations when MIR preparation fails.
#[cfg(feature = "mir-core")]
pub(super) fn format_mir_frontend_diagnostics(
    source_file: &crate::driver::SourceFile,
    diagnostics: Vec<crate::diagnostics::Diagnostic>,
) -> Vec<String> {
    diagnostics
        .into_iter()
        .map(|diagnostic| {
            let prefix = if diagnostic.is_error() {
                "error"
            } else {
                "warning"
            };
            let label = diagnostic
                .lookup_key()
                .map(|key| format!("[{key}]"))
                .unwrap_or_default();
            format!(
                "{prefix}{label}: {}: {}",
                format_optional_location(source_file, diagnostic.span),
                diagnostic.message
            )
        })
        .collect()
}

/// Render lowering/validation failures at their primary body-relative spans.
#[cfg(feature = "mir-core")]
fn format_mir_errors(
    source_file: &crate::driver::SourceFile,
    errors: Vec<crate::mir::MirError>,
) -> Vec<String> {
    errors
        .into_iter()
        .map(|err| {
            format!(
                "error: {}: {}",
                format_location(source_file, err.span.start),
                err.message
            )
        })
        .collect()
}

/// Parse and analyze CLI annotations, returning normalized command-model JSON.
///
/// Uses the default reader policy, without typechecking or executing commands.
/// Load/lex/parse failures return outer errors and empty text. Annotation-analysis
/// errors stay in the JSON and make `success` false; a non-CLI source can succeed
/// with a null program and `not-cli` mode.
#[must_use]
pub fn cli_ir_inspection_for_source(name: &str, source: &str) -> SourceInspection {
    cli_ir_inspection_for_source_with_config(name, source, &crate::driver::Config::default())
}

/// [`cli_ir_inspection_for_source`] under a caller-owned locale policy (see
/// [`lex_inspection_for_source_with_config`]).
///
/// Only reader loading is configured here; no import graph or backend is run.
/// Failure placement and the valid non-CLI/null-program case match the
/// default-config annotation inspection route.
#[must_use]
pub fn cli_ir_inspection_for_source_with_config(
    name: &str,
    source: &str,
    locale_config: &crate::driver::Config,
) -> SourceInspection {
    let source_file = match source_file(name.to_owned(), source.to_owned()) {
        Ok(file) => file,
        Err(error) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors: vec![error],
            };
        }
    };
    let (program, interner) = match parse_inspect_program(&source_file, locale_config) {
        Ok(parsed) => parsed,
        Err(errors) => {
            return SourceInspection {
                text: String::new(),
                success: false,
                errors,
            };
        }
    };
    let cli_analysis = crate::cli::analyze(&program, &interner);
    SourceInspection {
        text: format!("{}\n", cli_analysis_json(&cli_analysis)),
        success: cli_analysis.errors.is_empty(),
        errors: Vec::new(),
    }
}

/// Require a clean parsed AST plus its exact interner for HIR/CLI prerequisites.
/// Unlike parse inspection itself, consumers here must not analyze recovery ASTs.
fn parse_inspect_program(
    source_file: &crate::driver::SourceFile,
    locale_config: &crate::driver::Config,
) -> Result<(crate::syntax::Program, crate::lexer::Interner), Vec<String>> {
    let lex_result = lex_reader_surface(source_file, locale_config).map_err(|error| vec![error])?;
    if !lex_result.success() {
        return Err(lexer_error_lines(source_file, &lex_result.errors));
    }
    let parse_result = crate::parser::parse(lex_result);
    if !parse_result.success() {
        return Err(parser_error_lines(source_file, &parse_result.errors));
    }
    let crate::parser::ParseResult {
        program, interner, ..
    } = parse_result;
    let Some(program) = program else {
        return Err(vec![format!(
            "internal error: {}",
            crate::driver::MISSING_PARSE_PROGRAM_MESSAGE
        )]);
    };
    Ok((program, interner))
}

/// Keep only the prefix before a tuple-style debug payload, when present.
/// This is a debug label heuristic, not a stable representation tag extractor.
fn debug_variant_name(debug: &str) -> &str {
    if let Some((variant, _)) = debug.split_once('(') {
        variant
    } else {
        debug
    }
}

/// Group prerequisite lexer errors with locations outside the inspected payload.
fn lexer_error_lines(
    source_file: &crate::driver::SourceFile,
    errors: &[crate::lexer::LexError],
) -> Vec<String> {
    let mut lines = vec!["lexer errors:".to_owned()];
    for err in errors {
        lines.push(format!(
            "  {}: {}",
            format_location(source_file, err.span.start),
            lex_error_diagnostic(source_file, err).message
        ));
    }
    lines
}

/// Group prerequisite parser errors without exposing a partial AST to later phases.
fn parser_error_lines(
    source_file: &crate::driver::SourceFile,
    errors: &[crate::parser::ParseError],
) -> Vec<String> {
    let mut lines = vec!["parser errors:".to_owned()];
    for err in errors {
        lines.push(format!(
            "  {}: {}",
            format_location(source_file, err.span.start),
            parse_error_diagnostic(source_file, err).message
        ));
    }
    lines
}

/// Build the resolver/type arenas needed by raw HIR lowering, stopping on errors.
///
/// Builtins precede collection; imported snapshots install after local
/// declarations and before resolution so external IDs/types are remapped into
/// the same arenas. This is intentionally not full driver semantic analysis:
/// companion predeclaration, locale type registration, CLI context, and the
/// later analyses are not reproduced here. Only a declared frontmatter pack
/// is supplied for interface projection; skipped exports are not reported,
/// while a hard installation error refuses the inspection.
fn prepare_hir_prerequisites(
    source_file: &crate::driver::SourceFile,
    program: &crate::syntax::Program,
    interner: &mut crate::lexer::Interner,
    contract: &crate::driver::ModuleImportContract,
    locale_config: &crate::driver::Config,
) -> Result<(crate::semantic::Resolver, crate::semantic::TypeTable), Vec<String>> {
    let mut resolver = crate::semantic::Resolver::new();
    let mut types = crate::semantic::TypeTable::new();
    crate::builtins::register(&mut resolver, &mut types, interner);
    crate::builtins::register_frame_types_if_needed(
        program,
        &mut resolver,
        &mut types,
        interner,
        None,
    );
    resolver.set_namespace_exports_from_strings(&contract.namespace_exports, interner);
    resolver.set_namespace_seams_from_strings(&contract.namespace_seams, interner);
    resolver.set_namespace_declarations_from_strings(&contract.namespace_declarations, interner);

    if let Err(errors) =
        crate::semantic::passes::collect::collect(program, &mut resolver, &mut types)
    {
        let mut lines = vec!["collection errors:".to_owned()];
        for err in errors {
            lines.push(format!(
                "  {:?}: {}",
                err.kind,
                semantic_error_message(source_file, &err)
            ));
        }
        return Err(lines);
    }
    // Import bindings install after collection (as in the full pipeline) and
    // with a declared frontmatter reader pack when present. A hard remapping
    // failure must stop resolution; individual unsupported exports can instead
    // be omitted by the snapshot installer.
    let pack = crate::program::compile::frontmatter_locale_pack_from_frontmatter(
        locale_config,
        source_file.frontmatter.as_ref(),
    )
    .ok()
    .flatten();
    resolver.load_math_word_spellings(pack.as_ref(), interner);
    if let Err(error) = resolver.set_file_interfaces_from_snapshots_with_locale(
        &contract.file_interfaces,
        interner,
        &mut types,
        pack.as_ref(),
    ) {
        return Err(vec![format!(
            "import errors:\n  file interface install failed: {error:?}"
        )]);
    }
    if let Err(errors) =
        crate::semantic::passes::resolve::resolve(program, &mut resolver, interner, &mut types)
    {
        let mut lines = vec!["resolution errors:".to_owned()];
        for err in errors {
            lines.push(format!(
                "  {:?}: {}",
                err.kind,
                semantic_error_message(source_file, &err)
            ));
        }
        return Err(lines);
    }
    Ok((resolver, types))
}

#[cfg(test)]
#[path = "inspect_test.rs"]
mod tests;
