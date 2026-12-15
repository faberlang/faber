//! UTF-8 byte-offset to UTF-16 LSP position/range translation over [`radix_ide::source`].

use crate::protocol::{Position, Range};
use radix_ide::source::{
    TextSpan, Utf16Position, apply_utf16_edit, body_span_to_raw, diagnostic_raw_span,
    raw_byte_to_body,
};
use radix_module::diagnostics::{Diagnostic, Span};

pub use radix_ide::source::BodyCoordinates;

/// LSP-typed wrapper over [`radix_ide::LineIndex`].
#[derive(Debug, Clone)]
pub struct LineIndex<'a> {
    inner: radix_ide::LineIndex<'a>,
}

impl<'a> LineIndex<'a> {
    /// Build a line index over `source`, recognizing LF (`\n`), CRLF (`\r\n`), and CR (`\r`).
    #[must_use]
    pub fn new(source: &'a str) -> Self {
        Self {
            inner: radix_ide::LineIndex::new(source),
        }
    }

    /// Total number of logical lines in the indexed document (at least 1).
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.inner.line_count()
    }

    /// Convert a raw UTF-8 byte offset into a zero-based UTF-16 LSP [`Position`].
    #[must_use]
    pub fn position_at_byte(&self, byte_offset: usize) -> Position {
        from_utf16(self.inner.utf16_position_at_byte(byte_offset))
    }

    /// Convert a zero-based UTF-16 LSP [`Position`] back into a raw UTF-8 byte offset.
    #[must_use]
    pub fn byte_at_position(&self, position: Position) -> Option<usize> {
        self.inner.byte_at_utf16_position(to_utf16(position))
    }

    /// Borrow the underlying protocol-neutral line index.
    #[must_use]
    pub(crate) fn as_ide(&self) -> &radix_ide::LineIndex<'a> {
        &self.inner
    }
}

/// Convert a raw-document [`TextSpan`] into a zero-based UTF-16 LSP [`Range`].
#[must_use]
pub fn range_for_text_span(index: &LineIndex<'_>, span: TextSpan) -> Range {
    Range {
        start: index.position_at_byte(span.start),
        end: index.position_at_byte(span.end),
    }
}

/// Convert a body-relative compiler [`Span`] into a zero-based UTF-16 LSP [`Range`].
#[must_use]
pub fn range_for_body_span(
    index: &LineIndex<'_>,
    coords: Option<BodyCoordinates>,
    span: Span,
) -> Range {
    range_for_text_span(index, body_span_to_raw(coords, span))
}

/// Convert a zero-based UTF-16 LSP [`Position`] into a body-relative UTF-8 byte offset.
#[must_use]
pub fn body_byte_at_position(
    index: &LineIndex<'_>,
    coords: Option<BodyCoordinates>,
    position: Position,
) -> Option<u32> {
    let raw_byte = index.byte_at_position(position)?;
    raw_byte_to_body(coords, raw_byte)
}

/// Translate one compiler [`Diagnostic`] into a zero-based UTF-16 LSP [`Range`].
#[must_use]
pub fn range_for_diagnostic(
    index: &LineIndex<'_>,
    coords: Option<BodyCoordinates>,
    diag: &Diagnostic,
) -> Range {
    let raw_span = diagnostic_raw_span(index.as_ide(), coords, diag);
    range_for_text_span(index, raw_span)
}

/// Apply one incremental UTF-16 ranged edit to `source`.
#[must_use]
pub fn apply_range_edit(source: &str, range: Range, replacement: &str) -> Option<String> {
    apply_utf16_edit(
        source,
        to_utf16(range.start),
        to_utf16(range.end),
        replacement,
    )
}

const fn to_utf16(pos: Position) -> Utf16Position {
    Utf16Position {
        line: pos.line,
        character: pos.character,
    }
}

const fn from_utf16(pos: Utf16Position) -> Position {
    Position {
        line: pos.line,
        character: pos.character,
    }
}
