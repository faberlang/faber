//! Convert phase-owned errors and lexer advisories into owned diagnostic transport values.
//!
//! The driver supplies a display filename, the exact source body used by the phase, and its
//! byte-relative error spans. Conversion copies typed identities and named arguments, assigns a
//! catalog code and phase, and captures a physical line number and source-line prefix. Spans are
//! retained verbatim even if source lookup clamps their starts; conversion is not span validation.
//! No interner or type arena is retained by the returned diagnostics.
//!
//! These adapters live above `radix-diagnostics` because that transport crate must not depend on
//! lexer, parser, or semantic phase implementations. Catalog lookup lives in `radix-semantic`;
//! `super::render` consumes the resulting diagnostics. Conversion performs no localization, I/O,
//! printing, or warning promotion. The driver owns frontmatter coordinate adjustment and severity
//! policy. Locale candidates need a separate filter after the caller's relevant errors are known;
//! syntax-only consumers and full-analysis consumers can therefore keep different candidates.

use crate::lexer::{DeprecatedSpellingUse, LexError, LocaleSuggestion, MixedScriptAdvisory};
use crate::parser::ParseError;
use crate::semantic::SemanticError;
use radix_diagnostics::{
    Diagnostic, DiagnosticArg, DiagnosticId, DiagnosticPhase, PhaseErrorKind, Severity, diagnostic_identity,
};
use radix_semantic::catalog_semantic;
use radix_semantic::catalog_syntax;

/// Attach a central-registry [`DiagnosticId`] and emit its flat `[EWI]nnnn` code
/// and identity message with no legacy `"issue"` argument.
fn attach_diagnostic_id(mut diag: Diagnostic, explicit: Option<DiagnosticId>, _code: &str) -> Diagnostic {
    match explicit {
        Some(id) => {
            let flat = id.code();
            diag.diagnostic_id = Some(id);
            diag.code = Some(flat);
            diag.message = flat.to_owned();
            diag.args.retain(|arg| arg.name != "issue");
            diag
        }
        None => diag,
    }
}

/// Normalize a lexer error using the diagnostic code catalog.
///
/// Preserves the typed `LexErrorKind`, named arguments, and original byte span; the result is
/// always an error in the lex phase. `source` must be the text against which the span was made,
/// and `file` is a display identity, not a path to open. Source-line lookup clamps offsets, but
/// the stored span is not repaired. The result has present line/snippet fields even for empty
/// source; long snippets are clipped by `radix_diagnostics::get_line_at_offset`. The message is
/// a code/issue identity, not the catalog's English prose. No localization or I/O occurs.
#[must_use]
pub fn convert_from_lex_error(file: &str, source: &str, err: &LexError) -> Diagnostic {
    let spec = catalog_syntax::lex_spec(err.kind);
    let diag = Diagnostic::error(diagnostic_identity(spec.code, &err.args))
        .with_phase(DiagnosticPhase::Lex)
        .with_code(spec.code)
        .with_lex_kind(err.kind)
        .with_args(err.args.clone())
        .with_source_context(file, source, err.span);
    attach_diagnostic_id(diag, err.diagnostic_id, spec.code)
}

/// Normalize a reader-locale spelling suggestion into a non-fatal tool-phase warning.
///
/// Carries pack, spelling, and replacement facts under `LOCALE002`, with context from `source`
/// at the suggestion's byte span. Supply the same source body used by the lexer. There is no
/// typed phase-error kind or `issue` argument on this warning. This does not decide whether a
/// guess is appropriate; pass candidates through `DiagnosticConvert::filter_locale_suggestions`.
/// Its initial severity is a warning, but later driver policy may promote it.
#[must_use]
pub fn convert_from_locale_suggestion(file: &str, source: &str, suggestion: &LocaleSuggestion) -> Diagnostic {
    Diagnostic::from_id_bridged(DiagnosticId::LocaleKeywordSuggestion)
        .with_phase(DiagnosticPhase::Tool)
        .with_args(vec![
            DiagnosticArg::new("pack", suggestion.pack_id.clone()),
            DiagnosticArg::new("spelling", suggestion.spelling.clone()),
            DiagnosticArg::new("suggestion", suggestion.suggestion.clone()),
        ])
        .with_source_context(file, source, suggestion.span)
}

/// Keep the LOCALE002 candidates that may be shown, given the file's other diagnostics.
///
/// This is the single filter for every consumption site of the lexer's
/// reader-locale suggestions. A candidate is kept when either:
///
/// - it is an accent/width match (phase 1): the folded spelling equals the
///   folded suggestion, so the source is the keyword in a variant form; or
/// - it is an edit-distance guess (phase 2) and an error in the same file
///   overlaps its span: a parse error, or a name-lookup failure
///   (`SEM001:unknown_identifier`, `SEM008:undefined_name`).
///
/// Supply only locale-suggestion candidates with their spelling arguments. The function does
/// not check candidate codes: any candidate whose two spellings fold equally passes. Other
/// candidates need spans on both sides and exact equality of the file strings, including
/// matching empty filenames. Equal spans match, including equal empty spans; otherwise each
/// start must precede the other end. Thus an empty span strictly inside a nonempty span also
/// matches, but merely touching endpoints do not.
/// Candidate order and duplicates are preserved; empty input returns an empty vector.
///
/// This suppresses edit-distance guesses on accepted identifiers while retaining suggestions
/// at rejected syntax or unknown names. Only errors already present in `diagnostics` can support
/// a guess: run this after the relevant parse/name checks, using the same coordinate origin on
/// both sides. Warning promotion or permissive downgrades can change which diagnostics qualify.
/// No edit-distance calculation, code validation, or mutation of supporting diagnostics occurs.
#[must_use]
pub fn convert_filter_locale_suggestions(candidates: Vec<Diagnostic>, diagnostics: &[Diagnostic]) -> Vec<Diagnostic> {
    candidates
        .into_iter()
        .filter(|candidate| is_accent_match(candidate) || is_at_error_span(candidate, diagnostics))
        .collect()
}

/// Compare normalized spelling keys, not edit distance, to recognize variant keyword forms.
fn is_accent_match(candidate: &Diagnostic) -> bool {
    match (
        radix_semantic::arg_value(&candidate.args, "spelling"),
        radix_semantic::arg_value(&candidate.args, "suggestion"),
    ) {
        (Some(spelling), Some(suggestion)) => {
            radix_semantic::locale::suggestion_key(spelling) == radix_semantic::locale::suggestion_key(suggestion)
        }
        _ => false,
    }
}

/// Require matching file identities so an unrelated module cannot authorize a spelling guess.
fn is_at_error_span(candidate: &Diagnostic, diagnostics: &[Diagnostic]) -> bool {
    let Some(span) = candidate.span else {
        return false;
    };
    diagnostics.iter().any(|other| {
        other.file == candidate.file
            && is_suggestion_error(other)
            && other
                .span
                .is_some_and(|other_span| spans_overlap(span, other_span))
    })
}

/// Allow syntax failures and unknown-name errors only; arbitrary type errors are not evidence
/// that the candidate was intended as a keyword.
fn is_suggestion_error(diagnostic: &Diagnostic) -> bool {
    if !diagnostic.is_error() {
        return false;
    }
    if diagnostic.phase == DiagnosticPhase::Analysis
        && matches!(
            diagnostic.diagnostic_id(),
            Some(DiagnosticId::UnknownIdentifier | DiagnosticId::UndefinedName)
        )
    {
        return true;
    }
    match (diagnostic.phase, diagnostic.code) {
        (DiagnosticPhase::Parse, _) => true,
        (DiagnosticPhase::Analysis, Some("SEM001")) => {
            radix_semantic::arg_value(&diagnostic.args, "issue") == Some("unknown_identifier")
        }
        (DiagnosticPhase::Analysis, Some("SEM008")) => {
            radix_semantic::arg_value(&diagnostic.args, "issue") == Some("undefined_name")
        }
        _ => false,
    }
}

/// Match equal spans, including zero-width ones; strict endpoint comparisons also admit an empty
/// span inside a nonempty one. Do not require nonempty intersection: parser errors can be points.
fn spans_overlap(left: radix_diagnostics::Span, right: radix_diagnostics::Span) -> bool {
    left == right || (left.start < right.end && right.start < left.end)
}

/// Normalize a mixed-script identifier advisory into a non-fatal tool-phase warning.
///
/// Carries the identifier and comma-separated script names under `LOCALE004`, without a typed
/// phase-error kind or `issue` argument. Supply the lexer's source body for byte-span context;
/// no script detection is repeated and no suggestion filter is applied here. Later warning
/// policy may still promote the warning to an error.
#[must_use]
pub fn convert_from_mixed_script_advisory(file: &str, source: &str, advisory: &MixedScriptAdvisory) -> Diagnostic {
    Diagnostic::from_id_bridged(DiagnosticId::MixedScriptIdentifier)
        .with_phase(DiagnosticPhase::Tool)
        .with_args(vec![
            DiagnosticArg::new("identifier", advisory.spelling.clone()),
            DiagnosticArg::new("scripts", advisory.scripts.join(", ")),
        ])
        .with_source_context(file, source, advisory.span)
}

/// Normalize a claimed deprecated keyword or type spelling into `LOCALE005` / `I0008`
/// with a localized `MachineApplicable` `TextEdit`.
///
/// When `edition >= retired`, produces an unsuppressible `Severity::Error`; otherwise
/// produces a soft `Severity::Info` advisory governed by `DiagnosticPolicy`.
#[must_use]
pub fn convert_from_deprecated_spelling(
    file: &str,
    source: &str,
    edition: super::Edition,
    use_site: &DeprecatedSpellingUse,
) -> Diagnostic {
    let is_retired = use_site.retired.is_some_and(|r| edition >= r);
    let mut diag = Diagnostic::from_id_bridged(DiagnosticId::LocaleSpellingDeprecated)
        .with_phase(DiagnosticPhase::Parse)
        .with_arg("kind", use_site.kind.as_str())
        .with_arg("alias", use_site.alias.clone())
        .with_arg("replacement", use_site.replacement.clone())
        .with_source_context(file, source, use_site.span)
        .with_fix(super::DiagnosticFix::single(
            super::FixApplicability::MachineApplicable,
            use_site.span,
            use_site.replacement.clone(),
        ));
    if let Some(retired) = use_site.retired {
        diag = diag.with_arg("retired", retired.name());
    }
    if is_retired {
        diag.severity = Severity::Error;
    }
    diag
}

/// Normalize a deprecated `@ radix` annotation head (`I0010` / `WARN044`) with a
/// `MachineApplicable` `TextEdit` replacing `radix` → `faber`.
///
/// Soft `Severity::Info` in `balbus`; unsuppressible `Severity::Error` in `hyginus`.
#[must_use]
pub fn convert_from_deprecated_radix_annotation(
    file: &str,
    source: &str,
    edition: super::Edition,
    span: crate::lexer::Span,
) -> Diagnostic {
    let is_retired = edition >= super::Edition::Hyginus;
    let mut diag = Diagnostic::from_id_bridged(DiagnosticId::RadixAnnotationDeprecated)
        .with_phase(DiagnosticPhase::Parse)
        .with_arg("replacement", "faber")
        .with_arg("retired", super::Edition::Hyginus.name())
        .with_source_context(file, source, span)
        .with_fix(super::DiagnosticFix::single(
            super::FixApplicability::MachineApplicable,
            span,
            "faber".to_owned(),
        ));
    if is_retired {
        diag.severity = Severity::Error;
    }
    diag
}

/// Normalize a pre-retirement [`crate::lexer::LexAdvisory`] into a soft `Severity::Info`
/// diagnostic carrying its `MachineApplicable` fix-it.
#[must_use]
pub fn convert_from_lex_advisory(file: &str, source: &str, advisory: &crate::lexer::LexAdvisory) -> Diagnostic {
    match advisory {
        crate::lexer::LexAdvisory::DeprecatedGlyph { id, glyph, replacement, span } => {
            let mut diag = Diagnostic::from_id_bridged(*id)
                .with_phase(DiagnosticPhase::Lex)
                .with_arg("glyph", glyph.to_string())
                .with_arg("replacement", *replacement)
                .with_source_context(file, source, *span)
                .with_fix(advisory.fix());
            diag.severity = Severity::Info;
            diag
        }
    }
}

/// Normalize a non-fatal parser syntax advisory, preserving its identity, arguments and fixes.
/// Edition-gated deprecations are informational; unindented postfix continuations are warnings.
#[must_use]
pub fn convert_from_syntax_deprecation(file: &str, source: &str, err: &ParseError) -> Diagnostic {
    let mut diag = convert_from_parse_error(file, source, err);
    diag.severity = if err.diagnostic_id == Some(DiagnosticId::UnindentedPostfixContinuation) {
        Severity::Warning
    } else {
        Severity::Info
    };
    diag
}

/// Normalize a parser error using the diagnostic code catalog.
///
/// A retained `PhaseErrorKind::Lex` in `ParseError::error_kind` takes precedence over `err.kind`:
/// its lexer kind selects the catalog code and the output has lex rather than parse phase.
/// Without that retained identity, even `ParseErrorKind::LexError` uses the parser catalog;
/// the converter does not reconstruct a lexer kind from text. Both paths copy arguments and
/// retain the original byte span.
///
/// `file` is a display name and `source` must match the parser's span coordinate system.
/// Conversion returns an error diagnostic without printing or localizing it; direct lexer
/// conversion through `convert_from_lex_error` avoids the parser bridge when possible.
#[must_use]
pub fn convert_from_parse_error(file: &str, source: &str, err: &ParseError) -> Diagnostic {
    if let Some(PhaseErrorKind::Lex(kind)) = err.error_kind {
        let spec = catalog_syntax::lex_spec(kind);
        let mut diag = Diagnostic::error(diagnostic_identity(spec.code, &err.args))
            .with_phase(DiagnosticPhase::Lex)
            .with_code(spec.code)
            .with_lex_kind(kind)
            .with_args(err.args.clone())
            .with_source_context(file, source, err.span);
        for fix in &err.fixes {
            diag = diag.with_fix(fix.clone());
        }
        return attach_diagnostic_id(diag, err.diagnostic_id, spec.code);
    }
    let spec = catalog_syntax::parse_spec(err.kind);
    let mut diag = Diagnostic::error(diagnostic_identity(spec.code, &err.args))
        .with_phase(DiagnosticPhase::Parse)
        .with_code(spec.code)
        .with_parse_kind(err.kind)
        .with_args(err.args.clone())
        .with_source_context(file, source, err.span);
    for fix in &err.fixes {
        diag = diag.with_fix(fix.clone());
    }
    attach_diagnostic_id(diag, err.diagnostic_id, spec.code)
}

/// Normalize a semantic error while preserving its error-versus-warning classification.
///
/// The semantic kind selects the catalog code and remains available as typed identity; all
/// named arguments and the byte span are copied into an analysis-phase diagnostic. Supply the
/// phase's exact source body for line context. Only `SemanticErrorKind::Warning` produces warning
/// severity; all other kinds produce errors. The message contains the code/issue identity, and
/// no help is synthesized. This does not apply the session's deny policy or perform I/O.
#[must_use]
pub fn convert_from_semantic_error(file: &str, source: &str, err: &SemanticError) -> Diagnostic {
    let is_deprecated_spelling = err.diagnostic_id == Some(DiagnosticId::LocaleSpellingDeprecated);
    let is_soft_deprecation = is_deprecated_spelling
        || err
            .diagnostic_id
            .is_some_and(|id| id.entry().severity == Severity::Info);
    let severity = if err.is_error() {
        Severity::Error
    } else if is_soft_deprecation {
        Severity::Info
    } else {
        Severity::Warning
    };

    let spec = if is_deprecated_spelling {
        radix_diagnostics::locale_spelling_deprecated_spec()
    } else {
        catalog_semantic::semantic_spec(err.kind)
    };

    let mut diag = Diagnostic::new(severity, diagnostic_identity(spec.code, &err.args))
        .with_phase(DiagnosticPhase::Analysis)
        .with_code(spec.code)
        .with_semantic_kind(err.kind)
        .with_args(err.args.clone())
        .with_source_context(file, source, err.span);
    for fix in &err.fixes {
        diag = diag.with_fix(fix.clone());
    }
    let id = err.diagnostic_id.or(diag.diagnostic_id());
    attach_diagnostic_id(diag, id, spec.code)
}

/// Associated conversion API implemented for `Diagnostic`.
///
/// Import this trait to call `Diagnostic::from_lex_error` and its siblings. The implementation
/// delegates to the free converters without additional policy. In each source-taking method,
/// spans belong to the supplied source body and filenames are display identities, not reads.
/// All methods return owned data, do no I/O, and leave localization and warning policy to callers.
/// They do not reject malformed spans or missing template arguments.
pub trait DiagnosticConvert {
    /// Produce the catalog-coded lex error described by `convert_from_lex_error`.
    fn from_lex_error(file: &str, source: &str, err: &LexError) -> Diagnostic;

    /// Produce a `LOCALE002` warning candidate; filtering remains a separate operation.
    fn from_locale_suggestion(file: &str, source: &str, suggestion: &LocaleSuggestion) -> Diagnostic;

    /// Produce a `LOCALE004` warning carrying spelling and scripts without repeating detection.
    fn from_mixed_script_advisory(file: &str, source: &str, advisory: &MixedScriptAdvisory) -> Diagnostic;

    /// Produce a `LOCALE005` / `I0008` diagnostic and fix-it for a deprecated keyword or type spelling.
    fn from_deprecated_spelling(
        file: &str,
        source: &str,
        edition: super::Edition,
        use_site: &DeprecatedSpellingUse,
    ) -> Diagnostic;

    /// Produce an `I0010` / `WARN044` diagnostic and fix-it for a deprecated `@ radix` annotation.
    fn from_deprecated_radix_annotation(
        file: &str,
        source: &str,
        edition: super::Edition,
        span: crate::lexer::Span,
    ) -> Diagnostic;

    /// Produce a soft advisory diagnostic and fix-it for a [`crate::lexer::LexAdvisory`].
    fn from_lex_advisory(file: &str, source: &str, advisory: &crate::lexer::LexAdvisory) -> Diagnostic;

    /// Produce a soft advisory diagnostic for a pre-retirement parser syntax deprecation.
    fn from_syntax_deprecation(file: &str, source: &str, err: &ParseError) -> Diagnostic;

    /// Keep variant-spelling candidates or guesses overlapping eligible errors in the same file.
    ///
    /// Preserves order and duplicates; absent spans cannot authorize an edit-distance guess.
    /// Supply only locale-suggestion candidates, as their codes are not checked.
    fn filter_locale_suggestions(candidates: Vec<Diagnostic>, diagnostics: &[Diagnostic]) -> Vec<Diagnostic>;

    /// Produce a parse error, or a lex error when the parser retained a typed lexer failure.
    fn from_parse_error(file: &str, source: &str, err: &ParseError) -> Diagnostic;

    /// Produce an analysis-phase diagnostic with the semantic error or warning severity intact.
    fn from_semantic_error(file: &str, source: &str, err: &SemanticError) -> Diagnostic;
}

impl DiagnosticConvert for Diagnostic {
    fn from_lex_error(file: &str, source: &str, err: &LexError) -> Diagnostic {
        convert_from_lex_error(file, source, err)
    }

    fn from_locale_suggestion(file: &str, source: &str, suggestion: &LocaleSuggestion) -> Diagnostic {
        convert_from_locale_suggestion(file, source, suggestion)
    }

    fn from_mixed_script_advisory(file: &str, source: &str, advisory: &MixedScriptAdvisory) -> Diagnostic {
        convert_from_mixed_script_advisory(file, source, advisory)
    }

    fn from_deprecated_spelling(
        file: &str,
        source: &str,
        edition: super::Edition,
        use_site: &DeprecatedSpellingUse,
    ) -> Diagnostic {
        convert_from_deprecated_spelling(file, source, edition, use_site)
    }

    fn from_deprecated_radix_annotation(
        file: &str,
        source: &str,
        edition: super::Edition,
        span: crate::lexer::Span,
    ) -> Diagnostic {
        convert_from_deprecated_radix_annotation(file, source, edition, span)
    }

    fn from_lex_advisory(file: &str, source: &str, advisory: &crate::lexer::LexAdvisory) -> Diagnostic {
        convert_from_lex_advisory(file, source, advisory)
    }

    fn from_syntax_deprecation(file: &str, source: &str, err: &ParseError) -> Diagnostic {
        convert_from_syntax_deprecation(file, source, err)
    }

    fn filter_locale_suggestions(candidates: Vec<Diagnostic>, diagnostics: &[Diagnostic]) -> Vec<Diagnostic> {
        convert_filter_locale_suggestions(candidates, diagnostics)
    }

    fn from_parse_error(file: &str, source: &str, err: &ParseError) -> Diagnostic {
        convert_from_parse_error(file, source, err)
    }

    fn from_semantic_error(file: &str, source: &str, err: &SemanticError) -> Diagnostic {
        convert_from_semantic_error(file, source, err)
    }
}

#[cfg(test)]
#[path = "convert_test.rs"]
mod tests;
