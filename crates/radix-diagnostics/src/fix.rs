//! Structured source edits attached to diagnostics for automated migration and tooling.
//!
//! Producers attach one or more [`DiagnosticFix`] records to a [`crate::Diagnostic`] when a
//! finding has a concrete source-level rewrite. Each [`TextEdit`] carries a half-open byte
//! [`Span`] in the diagnostic's source buffer and replacement UTF-8 text already projected to the
//! file's active reader locale.
//!
//! Construction does not inspect source text, sort edits, or reject overlaps: validation and
//! splicing are explicit, pure operations ([`validate_edits`], [`apply_edits`], and the matching
//! methods on [`DiagnosticFix`]). No filesystem, locale-pack, or terminal I/O occurs here.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::Span;

/// Confidence level governing whether tooling may apply a [`DiagnosticFix`] automatically.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FixApplicability {
    /// Safe for unattended application by `faber migrate --write` or IDE quick-fixes.
    MachineApplicable,

    /// Plausible rewrite that may change edge-case behavior and needs opt-in or manual review.
    MaybeIncorrect,

    /// Sketch containing placeholders for human or IDE guidance; must never be auto-applied.
    HasPlaceholders,
}

impl FixApplicability {
    /// Return whether automated tooling may apply this fix without manual review.
    #[must_use]
    pub const fn is_machine_applicable(self) -> bool {
        matches!(self, Self::MachineApplicable)
    }

    /// Stable lowercase label for deterministic diagnostic rendering.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::MachineApplicable => "machine-applicable",
            Self::MaybeIncorrect => "maybe-incorrect",
            Self::HasPlaceholders => "has-placeholders",
        }
    }
}

/// One byte-range replacement in a diagnostic's associated source buffer.
///
/// An empty span (`start == end`) represents an insertion at `start`. An empty `replacement`
/// represents a deletion of `span`. Producers must keep coordinates relative to the same buffer
/// and origin as the owning [`crate::Diagnostic::span`] and keep `replacement` localized to the
/// file's active reader pack.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TextEdit {
    /// Half-open byte range to replace in the associated source buffer.
    pub span: Span,

    /// UTF-8 replacement text projected to the file's active reader locale.
    pub replacement: String,
}

impl TextEdit {
    /// Construct a byte-range edit without validating bounds against a source buffer.
    #[must_use]
    pub fn new(span: Span, replacement: impl Into<String>) -> Self {
        Self {
            span,
            replacement: replacement.into(),
        }
    }
}

/// Failure returned when validating or applying a batch of [`TextEdit`] records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FixValidationError {
    /// The edit list is empty; there is nothing to apply.
    Empty,

    /// An edit carries a reversed span (`start > end`).
    ReversedSpan {
        /// Zero-based position of the invalid edit in the input slice.
        index: usize,
        /// The reversed span as supplied.
        span: Span,
    },

    /// Two edits overlap or share the same starting byte offset ambiguously.
    OverlappingEdits {
        /// Earlier span in sorted byte order.
        first: Span,
        /// Later span in sorted byte order that conflicts with `first`.
        second: Span,
    },

    /// An edit's end byte exceeds the length of the target source buffer.
    OutOfBounds {
        /// The out-of-bounds span.
        span: Span,
        /// Byte length of the target source buffer.
        len: usize,
    },

    /// An edit's start or end byte falls inside a multibyte UTF-8 scalar.
    NonCharBoundary {
        /// The span with a non-boundary byte offset.
        span: Span,
    },
}

impl fmt::Display for FixValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Empty => f.write_str("diagnostic fix contains no edits"),
            Self::ReversedSpan { index, span } => {
                write!(
                    f,
                    "diagnostic edit #{index} has reversed span {}..{}",
                    span.start, span.end
                )
            }
            Self::OverlappingEdits { first, second } => {
                write!(
                    f,
                    "diagnostic edits overlap: {}..{} and {}..{}",
                    first.start, first.end, second.start, second.end
                )
            }
            Self::OutOfBounds { span, len } => {
                write!(
                    f,
                    "diagnostic edit span {}..{} exceeds source length {len}",
                    span.start, span.end
                )
            }
            Self::NonCharBoundary { span } => {
                write!(
                    f,
                    "diagnostic edit span {}..{} is not on a UTF-8 character boundary",
                    span.start, span.end
                )
            }
        }
    }
}

impl std::error::Error for FixValidationError {}

/// A coherent set of [`TextEdit`] replacements proposed for one diagnostic.
///
/// All edits within a fix are applied together as a single atomic rewrite. Construction preserves
/// caller order without validating spans; call [`Self::validate`], [`Self::validate_against`], or
/// [`Self::apply`] before mutating source text.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticFix {
    /// Whether tooling may apply this fix automatically or must gate it behind review.
    pub applicability: FixApplicability,

    /// Edits comprising this fix; must be non-empty and non-overlapping to apply cleanly.
    pub edits: Vec<TextEdit>,
}

impl DiagnosticFix {
    /// Construct a fix from an applicability tier and edit list without validating spans.
    #[must_use]
    pub fn new(applicability: FixApplicability, edits: Vec<TextEdit>) -> Self {
        Self {
            applicability,
            edits,
        }
    }

    /// Construct a [`FixApplicability::MachineApplicable`] fix from a list of edits.
    #[must_use]
    pub fn machine_applicable(edits: Vec<TextEdit>) -> Self {
        Self::new(FixApplicability::MachineApplicable, edits)
    }

    /// Construct a single-edit fix for `span` with the supplied applicability and replacement.
    #[must_use]
    pub fn single(
        applicability: FixApplicability,
        span: Span,
        replacement: impl Into<String>,
    ) -> Self {
        Self::new(applicability, vec![TextEdit::new(span, replacement)])
    }

    /// Return whether this fix is marked [`FixApplicability::MachineApplicable`].
    #[must_use]
    pub const fn is_machine_applicable(&self) -> bool {
        self.applicability.is_machine_applicable()
    }

    /// Verify that this fix has at least one edit and that all spans are ordered and disjoint.
    ///
    /// Does not inspect a source buffer; use [`Self::validate_against`] to also check source
    /// length and UTF-8 scalar boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`FixValidationError::Empty`], [`FixValidationError::ReversedSpan`], or
    /// [`FixValidationError::OverlappingEdits`] if the edit set cannot be unambiguously ordered.
    pub fn validate(&self) -> Result<(), FixValidationError> {
        validate_edits(&self.edits).map(|_| ())
    }

    /// Verify that all edits are well-formed, disjoint, in bounds, and on UTF-8 boundaries.
    ///
    /// # Errors
    ///
    /// Returns [`FixValidationError`] for empty, reversed, overlapping, out-of-bounds, or
    /// non-UTF-8-boundary edits.
    pub fn validate_against(&self, source: &str) -> Result<(), FixValidationError> {
        validate_edits_against(source, &self.edits).map(|_| ())
    }

    /// Validate and apply all edits in this fix to `source`, returning the rewritten string.
    ///
    /// Input edits need not be pre-sorted; valid disjoint edits are applied in ascending byte
    /// order. Fails closed without partial mutation when validation fails.
    ///
    /// # Errors
    ///
    /// Returns [`FixValidationError`] if validation against `source` fails.
    pub fn apply(&self, source: &str) -> Result<String, FixValidationError> {
        apply_edits(source, &self.edits)
    }
}

/// Validate a batch of edits for non-emptiness, ordered spans, and non-overlap.
///
/// Returns the input indices sorted in ascending `(span.start, span.end)` order so callers can
/// splice in one linear pass without cloning edit strings. Two edits conflict when the later edit
/// starts strictly before the earlier edit ends, or when both share the exact same start byte
/// (for example two insertions at the same offset, or an insertion at the start of a replacement).
/// Adjacent edits (`first.end == second.start` with `first.start < second.start`) are admitted.
///
/// # Errors
///
/// Returns [`FixValidationError::Empty`], [`FixValidationError::ReversedSpan`], or
/// [`FixValidationError::OverlappingEdits`].
pub fn validate_edits(edits: &[TextEdit]) -> Result<Vec<usize>, FixValidationError> {
    if edits.is_empty() {
        return Err(FixValidationError::Empty);
    }

    for (index, edit) in edits.iter().enumerate() {
        if edit.span.start > edit.span.end {
            return Err(FixValidationError::ReversedSpan {
                index,
                span: edit.span,
            });
        }
    }

    let mut order: Vec<usize> = (0..edits.len()).collect();
    order.sort_by_key(|&i| (edits[i].span.start, edits[i].span.end));

    for pair in order.windows(2) {
        let first = edits[pair[0]].span;
        let second = edits[pair[1]].span;
        if second.start < first.end || first.start == second.start {
            return Err(FixValidationError::OverlappingEdits { first, second });
        }
    }

    Ok(order)
}

/// Validate edits for structural disjointness plus source bounds and UTF-8 scalar boundaries.
fn validate_edits_against(
    source: &str,
    edits: &[TextEdit],
) -> Result<Vec<usize>, FixValidationError> {
    let order = validate_edits(edits)?;
    let len = source.len();
    for &index in &order {
        let span = edits[index].span;
        let start = span.start as usize;
        let end = span.end as usize;
        if end > len {
            return Err(FixValidationError::OutOfBounds { span, len });
        }
        if !source.is_char_boundary(start) || !source.is_char_boundary(end) {
            return Err(FixValidationError::NonCharBoundary { span });
        }
    }
    Ok(order)
}

/// Validate and apply a batch of disjoint edits to `source`, returning the rewritten text.
///
/// Edits may arrive in any order (for example collected across multiple diagnostics for one file).
/// Returns an error without allocating partial output if any edit is reversed, overlapping,
/// out of bounds, or splits a multibyte UTF-8 scalar.
///
/// # Errors
///
/// Returns [`FixValidationError`] when the edit batch is empty or cannot be safely spliced.
pub fn apply_edits(source: &str, edits: &[TextEdit]) -> Result<String, FixValidationError> {
    let order = validate_edits_against(source, edits)?;

    let mut rewritten = String::with_capacity(source.len());
    let mut cursor = 0usize;
    for index in order {
        let edit = &edits[index];
        let start = edit.span.start as usize;
        let end = edit.span.end as usize;
        rewritten.push_str(&source[cursor..start]);
        rewritten.push_str(&edit.replacement);
        cursor = end;
    }
    rewritten.push_str(&source[cursor..]);
    Ok(rewritten)
}
