//! Frontmatter-aware source coordinates and line/column mapping.
//!
//! Compiler diagnostics and HIR/AST nodes report half-open UTF-8 byte spans
//! relative to the peeled Faber body (`PeeledSource::body`). This module maps
//! body spans to raw-document byte spans (`TextSpan`) and converts between raw
//! byte offsets, zero-based UTF-16 coordinates ([`Utf16Position`] for LSP), and
//! one-based Unicode scalar coordinates ([`LineCol`] for MCP and human output).

use radix_module::diagnostics::{Diagnostic, Span, nearest_char_boundary};
use radix_module::driver::{peel_raw_source, split_frontmatter};

/// Half-open UTF-8 byte span inside a raw `.fab` document snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TextSpan {
    /// Inclusive start byte offset in the raw document.
    pub start: usize,
    /// Exclusive end byte offset in the raw document.
    pub end: usize,
}

impl TextSpan {
    /// Create a normalized half-open raw byte span (`end >= start`).
    #[must_use]
    pub fn new(start: usize, end: usize) -> Self {
        Self {
            start,
            end: end.max(start),
        }
    }
}

/// Zero-based line and UTF-16 code-unit column (LSP coordinate system).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf16Position {
    /// Zero-based line index.
    pub line: u32,
    /// Zero-based UTF-16 code-unit offset within the line.
    pub character: u32,
}

/// One-based line and Unicode scalar column (human / MCP coordinate system).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LineCol {
    /// One-based line number (`>= 1`).
    pub line: u32,
    /// One-based Unicode scalar column within the line (`>= 1`).
    pub column: u32,
}

impl Default for LineCol {
    fn default() -> Self {
        Self { line: 1, column: 1 }
    }
}

/// Peeled body coordinates within a raw `.fab` document snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BodyCoordinates {
    /// Byte offset where the peeled body begins in the raw document.
    pub body_byte_offset: u32,
    /// Byte length of the peeled body slice.
    pub body_len: usize,
}

impl BodyCoordinates {
    /// Compute body coordinates for `raw_source`, accounting for `+++` frontmatter
    /// and test-only `+++ faber test` documents.
    ///
    /// Returns `None` when frontmatter peeling fails (in which case diagnostics are
    /// spanless frontmatter failures indexed directly against raw source lines).
    #[must_use]
    pub fn from_raw_source(name: &str, raw_source: &str) -> Option<Self> {
        if let Ok(split) = split_frontmatter(raw_source)
            && split.is_test_only()
            && let Some(test) = split.test
        {
            return Some(Self {
                body_byte_offset: test.byte_offset,
                body_len: test.content.len(),
            });
        }
        peel_raw_source(name, raw_source).ok().map(|peeled| Self {
            body_byte_offset: peeled.body_byte_offset,
            body_len: peeled.body.len(),
        })
    }
}

/// Line-start index for one raw UTF-8 document snapshot.
#[derive(Debug, Clone)]
pub struct LineIndex<'a> {
    source: &'a str,
    line_starts: Vec<usize>,
}

impl<'a> LineIndex<'a> {
    /// Build a line index over `source`, recognizing LF (`\n`), CRLF (`\r\n`), and CR (`\r`).
    #[must_use]
    pub fn new(source: &'a str) -> Self {
        let mut line_starts = vec![0];
        let bytes = source.as_bytes();
        let mut idx = 0;
        while idx < bytes.len() {
            match bytes[idx] {
                b'\n' => {
                    idx += 1;
                    line_starts.push(idx);
                }
                b'\r' => {
                    if bytes.get(idx + 1) == Some(&b'\n') {
                        idx += 2;
                    } else {
                        idx += 1;
                    }
                    line_starts.push(idx);
                }
                _ => idx += 1,
            }
        }
        Self {
            source,
            line_starts,
        }
    }

    /// Total number of logical lines in the indexed document (at least 1).
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.line_starts.len()
    }

    /// Borrow the text of zero-based `line_idx`, excluding its trailing line ending.
    #[must_use]
    pub fn line_text(&self, line_idx: usize) -> Option<&'a str> {
        let (start, end) = self.line_content_bounds(line_idx)?;
        Some(&self.source[start..end])
    }

    /// Byte offset where zero-based `line_idx` begins, if in bounds.
    #[must_use]
    pub fn line_start_byte(&self, line_idx: usize) -> Option<usize> {
        self.line_starts.get(line_idx).copied()
    }

    /// Byte range of line `line_idx` excluding its trailing line terminator (`\r`, `\n`, `\r\n`).
    fn line_content_bounds(&self, line_idx: usize) -> Option<(usize, usize)> {
        let start = *self.line_starts.get(line_idx)?;
        let raw_end = self
            .line_starts
            .get(line_idx + 1)
            .copied()
            .unwrap_or(self.source.len());
        let slice = &self.source[start..raw_end];
        let trimmed_len = slice.trim_end_matches(['\r', '\n']).len();
        Some((start, start + trimmed_len))
    }

    /// Convert a raw UTF-8 byte offset into a zero-based UTF-16 [`Utf16Position`].
    ///
    /// Out-of-bounds or mid-scalar offsets clamp safely to the nearest valid UTF-8
    /// boundary within the document. Offsets landing inside a CRLF separator clamp
    /// to the end of the preceding line content.
    #[must_use]
    pub fn utf16_position_at_byte(&self, byte_offset: usize) -> Utf16Position {
        let clamped = nearest_char_boundary(self.source, byte_offset.min(self.source.len()));
        let line_idx = match self.line_starts.binary_search(&clamped) {
            Ok(exact) => exact,
            Err(insert_pos) => insert_pos.saturating_sub(1),
        };
        let Some((line_start, line_content_end)) = self.line_content_bounds(line_idx) else {
            return Utf16Position::default();
        };
        let effective = clamped.min(line_content_end);
        let prefix = &self.source[line_start..effective];
        let utf16_col: usize = prefix.chars().map(char::len_utf16).sum();
        Utf16Position {
            line: u32::try_from(line_idx).unwrap_or(u32::MAX),
            character: u32::try_from(utf16_col).unwrap_or(u32::MAX),
        }
    }

    /// Convert a zero-based UTF-16 [`Utf16Position`] back into a raw UTF-8 byte offset.
    ///
    /// Returns `None` if `position.line` is past the end of the document.
    #[must_use]
    pub fn byte_at_utf16_position(&self, position: Utf16Position) -> Option<usize> {
        let line_idx = usize::try_from(position.line).ok()?;
        let (line_start, line_content_end) = self.line_content_bounds(line_idx)?;
        let line_text = &self.source[line_start..line_content_end];
        let target_utf16 = usize::try_from(position.character).ok()?;
        let mut seen_utf16 = 0;
        for (byte_idx, ch) in line_text.char_indices() {
            if seen_utf16 >= target_utf16 {
                return Some(line_start + byte_idx);
            }
            seen_utf16 += ch.len_utf16();
        }
        Some(line_content_end)
    }

    /// Convert a raw UTF-8 byte offset into a one-based [`LineCol`].
    #[must_use]
    pub fn line_col_at_byte(&self, byte_offset: usize) -> LineCol {
        let clamped = nearest_char_boundary(self.source, byte_offset.min(self.source.len()));
        let line_idx = match self.line_starts.binary_search(&clamped) {
            Ok(exact) => exact,
            Err(insert_pos) => insert_pos.saturating_sub(1),
        };
        let Some((line_start, line_content_end)) = self.line_content_bounds(line_idx) else {
            return LineCol::default();
        };
        let effective = clamped.min(line_content_end);
        let char_col = self.source[line_start..effective].chars().count();
        LineCol {
            line: u32::try_from(line_idx.saturating_add(1)).unwrap_or(u32::MAX),
            column: u32::try_from(char_col.saturating_add(1)).unwrap_or(u32::MAX),
        }
    }

    /// Convert a one-based [`LineCol`] into a raw UTF-8 byte offset.
    ///
    /// Returns `None` when `line == 0`, `column == 0`, or `line` is past EOF.
    #[must_use]
    pub fn byte_at_line_col(&self, position: LineCol) -> Option<usize> {
        let line_idx = usize::try_from(position.line.checked_sub(1)?).ok()?;
        let target_col = usize::try_from(position.column.checked_sub(1)?).ok()?;
        let (line_start, line_content_end) = self.line_content_bounds(line_idx)?;
        let line_text = &self.source[line_start..line_content_end];
        for (seen, (byte_idx, _)) in line_text.char_indices().enumerate() {
            if seen >= target_col {
                return Some(line_start + byte_idx);
            }
        }
        Some(line_content_end)
    }
}

/// Reuses the previous UTF-16 prefix when querying offsets in order.
pub(crate) struct Utf16Cursor<'i, 'a> {
    index: &'i LineIndex<'a>,
    line: usize,
    byte: usize,
    column: usize,
}

#[cfg(test)]
thread_local! {
    pub(crate) static UTF16_VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<'i, 'a> Utf16Cursor<'i, 'a> {
    pub(crate) fn new(index: &'i LineIndex<'a>) -> Self {
        Self {
            index,
            line: 0,
            byte: 0,
            column: 0,
        }
    }

    pub(crate) fn position(&mut self, offset: usize) -> Utf16Position {
        let index = self.index;
        let clamped = nearest_char_boundary(index.source, offset.min(index.source.len()));
        let line = match index.line_starts.binary_search(&clamped) {
            Ok(exact) => exact,
            Err(insert) => insert.saturating_sub(1),
        };
        let Some((start, end)) = index.line_content_bounds(line) else {
            return Utf16Position {
                line: line as u32,
                character: 0,
            };
        };
        let effective = clamped.min(end);
        if line != self.line || effective < self.byte {
            self.line = line;
            self.byte = start;
            self.column = 0;
        }
        for ch in index.source[self.byte..effective].chars() {
            #[cfg(test)]
            UTF16_VISITS.with(|visits| visits.set(visits.get() + 1));
            self.column += ch.len_utf16();
        }
        self.byte = effective;
        Utf16Position {
            line: u32::try_from(line).unwrap_or(u32::MAX),
            character: u32::try_from(self.column).unwrap_or(u32::MAX),
        }
    }
}

/// Map a body-relative compiler [`Span`] into a raw-document [`TextSpan`].
#[must_use]
pub fn body_span_to_raw(coords: Option<BodyCoordinates>, span: Span) -> TextSpan {
    let raw_start = usize::try_from(span.start).unwrap_or(usize::MAX);
    let raw_end = usize::try_from(span.end)
        .unwrap_or(usize::MAX)
        .max(raw_start);
    if let Some(coords) = coords {
        let offset = usize::try_from(coords.body_byte_offset).unwrap_or(usize::MAX);
        let body_start = raw_start.min(coords.body_len);
        let body_end = raw_end.min(coords.body_len).max(body_start);
        TextSpan::new(
            offset.saturating_add(body_start),
            offset.saturating_add(body_end),
        )
    } else {
        TextSpan::new(raw_start, raw_end)
    }
}

/// Map a raw-document UTF-8 byte offset into a body-relative offset suitable
/// for querying compiler spans.
///
/// Returns `None` when the offset falls outside the peeled body (for example
/// inside `+++ toml` frontmatter or trailing non-Faber sections).
#[must_use]
pub fn raw_byte_to_body(coords: Option<BodyCoordinates>, raw_byte: usize) -> Option<u32> {
    let body_byte = if let Some(coords) = coords {
        let offset = usize::try_from(coords.body_byte_offset).ok()?;
        let body_end = offset.checked_add(coords.body_len)?;
        if raw_byte < offset || raw_byte > body_end {
            return None;
        }
        raw_byte - offset
    } else {
        raw_byte
    };
    u32::try_from(body_byte).ok()
}

/// Resolve one compiler [`Diagnostic`] into a raw-document [`TextSpan`].
///
/// - When `diag.span` is present, maps the body span through `coords`.
/// - When `diag.span` is absent, maps a valid one-based `diag.line` to a
///   zero-width span at column 0 of that raw line; otherwise returns `0..0`.
#[must_use]
pub fn diagnostic_raw_span(
    index: &LineIndex<'_>,
    coords: Option<BodyCoordinates>,
    diag: &Diagnostic,
) -> TextSpan {
    if let Some(span) = diag.span {
        return body_span_to_raw(coords, span);
    }

    if let Some(line_one_based) = diag.line
        && line_one_based >= 1
        && let Ok(line_idx) = usize::try_from(line_one_based - 1)
        && let Some(line_start) = index.line_start_byte(line_idx)
    {
        return TextSpan::new(line_start, line_start);
    }

    TextSpan::default()
}

/// Apply one incremental UTF-16 ranged edit to `source`.
///
/// Returns `None` if `start > end` or either position lies past EOF.
#[must_use]
pub fn apply_utf16_edit(
    source: &str,
    start: Utf16Position,
    end: Utf16Position,
    replacement: &str,
) -> Option<String> {
    let index = LineIndex::new(source);
    let start_byte = index.byte_at_utf16_position(start)?;
    let end_byte = index.byte_at_utf16_position(end)?;
    if start_byte > end_byte {
        return None;
    }
    let mut updated =
        String::with_capacity(source.len() - (end_byte - start_byte) + replacement.len());
    updated.push_str(&source[..start_byte]);
    updated.push_str(replacement);
    updated.push_str(&source[end_byte..]);
    Some(updated)
}
