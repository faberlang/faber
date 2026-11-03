//! Convert package MIR preparation, lowering, validation, and runner failures into diagnostics.
//!
//! Constructors preserve the package code `PKG001`; lowering/validation adapters also mark the MIR
//! phase and carry named issues when nonempty. `driver`, `lower`, and `image` choose when failures
//! stop their operation. Rendering and process exit belong to callers, not this module.
//!
//! Span-bearing adapters expect body-relative byte offsets into the supplied unit's source. They
//! reread UTF-8 files and peel frontmatter to attach raw-file spans and physical lines. Read
//! failure keeps the original span without a line; peeling failure assumes zero body offset. A
//! default span means no location. Source freshness is not checked against the analyzed snapshot:
//! callers must keep files unchanged if they require matching excerpts. Validation only bounds-checks
//! the shifted start, so a location is not proof of source-file provenance after merging. Runner
//! conversion retains message and exit class, not the runner's original issue/span/arguments. No
//! constructor writes files or emits output. `Diagnostic::with_source_context` supplies excerpts;
//! `radix_module::diagnostics` renders the resulting diagnostic values.

use super::{Diagnostic, DiagnosticPhase, Path, RunnerError};
use radix_mir_lower::lower::MirError;
use radix_module::lexer::Span;

/// Construct a file-scoped package error for MIR-related callers.
///
/// Returns error severity, the default tool phase, code `PKG001`, and the path's display spelling.
/// The path is not read, normalized, or required to exist; empty messages are retained. Despite the
/// name, no MIR phase, issue, span, or source line is assigned here. The caller may enrich or
/// render the owned value.
pub fn mir_diag(path: &Path, message: impl Into<String>) -> Diagnostic {
    crate::package_diagnostic_error(message).with_file(path.display().to_string())
}

/// Construct a package error explicitly attributed to MIR lowering or validation.
///
/// Adds the MIR phase to `mir_diag` without reading source, assigning an issue, or emitting output.
pub(super) fn mir_lowering_diag(path: &Path, message: impl Into<String>) -> Diagnostic {
    mir_diag(path, message).with_phase(DiagnosticPhase::Mir)
}

/// Convert one lowering error, retaining its message, optional issue, and definition byte range.
///
/// A nonempty issue becomes an `issue` argument. A definition span is stored unchanged as decimal
/// `definition_start`/`definition_end` arguments, without source lookup or frontmatter adjustment.
/// These are named facts, not a rendered secondary source label, and carry no definition filename.
/// A default primary span leaves the diagnostic spanless and avoids file I/O. Otherwise a readable
/// source supplies the body offset, physical line, and source line; an unreadable source retains
/// the original body-relative span without line context. Primary-span bounds/provenance are not
/// checked here: the caller must supply a span for `path` whose shifted offsets fit `u32`.
/// Source-context extraction can clamp an invalid start for its excerpt while retaining the
/// out-of-bounds span; receiving line context is not a validity check.
///
/// # Panics
/// Shifting a nondefault span can panic on `u32` overflow when overflow checks are enabled.
pub(super) fn mir_error_diag(path: &Path, error: MirError) -> Diagnostic {
    let mut diagnostic = mir_lowering_diag(path, error.message);
    if !error.issue.is_empty() {
        diagnostic = diagnostic.with_arg("issue", error.issue);
    }
    if let Some(definition) = error.definition_span {
        diagnostic = diagnostic
            .with_arg("definition_start", definition.start.to_string())
            .with_arg("definition_end", definition.end.to_string());
    }
    if error.span == Span::default() {
        return diagnostic;
    }
    match read_unit_source(path) {
        Some((source, offset)) => diagnostic.with_source_context(
            &path.display().to_string(),
            &source,
            shift_span(error.span, offset),
        ),
        None => diagnostic.with_span(error.span),
    }
}

/// Read raw UTF-8 source and find the byte offset of the body seen by the lexer.
///
/// Returns `None` on any read/UTF-8 failure. A peeling error still returns the raw text with offset
/// zero rather than adding a second diagnostic while reporting the original MIR failure. With valid
/// frontmatter, the offset lets body-relative MIR spans index the physical file. The raw text is a
/// fresh read for each conversion, not the source buffer retained by an earlier compiler phase.
fn read_unit_source(path: &Path) -> Option<(String, u32)> {
    let raw = std::fs::read_to_string(path).ok()?;
    let offset = radix_module::driver::peel_raw_source(&path.display().to_string(), &raw)
        .ok()
        .map_or(0, |peeled| peeled.body_byte_offset);
    Some((raw, offset))
}

/// Translate a body-relative byte range into raw-file coordinates without changing its length.
///
/// The caller must ensure both sums fit `u32`; ordinary addition can panic on overflow when
/// overflow checks are enabled. This does not check range order, UTF-8 boundaries, or file length.
fn shift_span(span: Span, offset: u32) -> Span {
    Span::new(span.start + offset, span.end + offset)
}

/// Convert a validation failure without inventing a source line beyond the supplied file.
///
/// Preserves a nonempty issue and treats a default span as no location, avoiding I/O in that case.
/// For readable source, attaches a shifted span/physical line only when its start is at or before
/// EOF. A start beyond EOF instead becomes the unshifted decimal `span_start`/`span_end` arguments,
/// leaving span and line unset. If reading fails, retains the original span without line context.
///
/// The EOF guard exists because merged MIR can carry another module's span, but it checks neither
/// file identity nor the end offset. In-range foreign spans can still be attributed to `path`.
/// Callers must ensure shifted offsets fit `u32`; this adapter does not validate malformed ranges.
///
/// # Panics
/// The start-bound check and span shift use ordinary `u32` addition, which can panic on overflow
/// when overflow checks are enabled, before any out-of-file fallback is possible.
pub(super) fn mir_validation_diag(path: &Path, error: radix_mir::MirValidationError) -> Diagnostic {
    let mut diagnostic = mir_lowering_diag(path, error.message);
    if !error.issue.is_empty() {
        diagnostic = diagnostic.with_arg("issue", error.issue);
    }
    if error.span == Span::default() {
        return diagnostic;
    }
    match read_unit_source(path) {
        Some((source, offset)) if ((error.span.start + offset) as usize) <= source.len() => {
            diagnostic.with_source_context(
                &path.display().to_string(),
                &source,
                shift_span(error.span, offset),
            )
        }
        // Preserve the original coordinates as facts rather than letting source extraction clamp
        // a foreign span to this file's last line. In-range spans still lack an origin-file check.
        Some(_) => diagnostic
            .with_arg("span_start", error.span.start.to_string())
            .with_arg("span_end", error.span.end.to_string()),
        None => diagnostic.with_span(error.span),
    }
}

/// Construct a file-scoped package error with a caller-selected static issue key.
///
/// Like `mir_diag`, this adds no MIR phase, span, line, I/O, or rendering. The issue is stored even
/// when empty; callers should supply a meaningful key for structured diagnostic consumers.
pub(super) fn mir_issue_diag(
    path: &Path,
    issue: &'static str,
    message: impl Into<String>,
) -> Diagnostic {
    mir_diag(path, message).with_arg("issue", issue)
}

/// Convert runner failures to package errors in input order, preserving the process-exit class.
///
/// Each diagnostic carries the message, supplied file, package code, and decimal `exit_status`
/// computed before consuming the runner error. The original runner code, issue, span, and named
/// arguments are not copied; no MIR phase or source context is added. Empty input yields no
/// diagnostics. This function does not invoke the host, render errors, or exit the process.
pub(super) fn runner_diagnostics(path: &Path, errors: Vec<RunnerError>) -> Vec<Diagnostic> {
    errors
        .into_iter()
        .map(|error| {
            // Classify before moving the message: exit_status reads structured code/fault facts
            // that this package-level conversion otherwise drops, not localized message wording.
            let status = error.exit_status().to_string();
            mir_diag(path, error.message).with_arg("exit_status", status)
        })
        .collect()
}
