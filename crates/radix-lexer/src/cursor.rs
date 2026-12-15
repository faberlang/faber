//! UTF-8 traversal and byte-coordinate tracking for the token scanner.
//!
//! A cursor borrows one source buffer, advances by Unicode scalars, and exposes
//! original-source slices without allocation. Token classification, normalization,
//! line tracking, interning, and diagnostics belong to `scan.rs`; this module
//! only supplies positions from which the scanner constructs token spans.
//!
//! Callers must keep source length within `u32::MAX` bytes; this module does not
//! check the limit. Within it, `pos` is the next scalar's byte offset (source
//! length at EOF), and `chars` always iterates `source[pos..]`. Slices require
//! ordered, in-bounds UTF-8 boundaries. Misuse can panic rather than emit a
//! lexical error. Traversal mutates only this cursor and performs no I/O.
//!
//! Lookahead clones the standard `Chars` iterator instead of maintaining a
//! side buffer. One- and two-scalar lookahead thus cannot desynchronize the
//! stored position from the iterator used for consumption.

use std::str::Chars;

// =============================================================================
// CORE TYPE
// =============================================================================

/// Position-aware scalar cursor borrowing one immutable UTF-8 source buffer.
///
/// Positions count bytes, not characters or display columns, and stay on UTF-8
/// boundaries when the source fits in `u32::MAX` bytes. All consuming helpers
/// use [`Cursor::advance`]; lookahead leaves both position and iterator unchanged.
/// Borrowed slices have the source's lifetime, not the cursor borrow's lifetime.
pub struct Cursor<'a> {
    source: &'a str,
    chars: Chars<'a>,
    pos: u32,
}

impl<'a> Cursor<'a> {
    /// Start at byte zero, borrowing `source` without allocation or length validation.
    ///
    /// The caller must supply at most `u32::MAX` bytes so later advances remain
    /// representable. Empty input starts at EOF.
    #[must_use]
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            chars: source.chars(),
            pos: 0,
        }
    }

    /// Byte offset of the next scalar, or source length at EOF.
    ///
    /// Valid as a boundary for [`Cursor::slice`] on this source. Compact token
    /// spans use `u32`, so callers must enforce the source-length limit.
    #[must_use]
    pub fn pos(&self) -> u32 {
        self.pos
    }

    /// Observe the next scalar without consumption; `None` means EOF.
    #[must_use]
    pub fn peek(&self) -> Option<char> {
        self.chars.clone().next()
    }

    /// Observe the second remaining scalar without consuming either.
    ///
    /// Returns `None` if fewer than two scalars remain. This lets scanners
    /// distinguish short compound tokens and float starts without rewinding.
    #[must_use]
    pub fn peek_next(&self) -> Option<char> {
        let mut iter = self.chars.clone();
        iter.next();
        iter.next()
    }

    /// Consume one scalar and increase the byte position by its UTF-8 width.
    ///
    /// Returns `None` at EOF without changing position. With a source no longer
    /// than `u32::MAX` bytes, the new position is always a valid slice boundary.
    ///
    /// # Panics
    ///
    /// Advancing beyond the `u32` position range panics when overflow checks
    /// are enabled; callers must respect the source-length precondition.
    #[allow(clippy::cast_possible_truncation)]
    pub fn advance(&mut self) -> Option<char> {
        let c = self.chars.next()?;
        self.pos += c.len_utf8() as u32;
        Some(c)
    }

    /// Consume one scalar if it equals `expected`, returning whether it matched.
    ///
    /// A mismatch or EOF returns `false` and leaves the cursor unchanged.
    pub fn eat(&mut self, expected: char) -> bool {
        if self.peek() == Some(expected) {
            self.advance();
            true
        } else {
            false
        }
    }

    /// Consume the longest remaining prefix accepted by `predicate`.
    ///
    /// The first rejected scalar stays unread; EOF stops without calling the
    /// predicate. Position updates use [`Cursor::advance`], as for single steps.
    pub fn eat_while(&mut self, predicate: impl Fn(char) -> bool) {
        while self.peek().is_some_and(&predicate) {
            self.advance();
        }
    }

    /// Whether no scalars remain; this observation does not advance the cursor.
    #[must_use]
    pub fn is_eof(&self) -> bool {
        self.peek().is_none()
    }

    /// Borrow the half-open original-source byte range `start..end`.
    ///
    /// Offsets must be ordered, in bounds, and on UTF-8 boundaries in this
    /// buffer. They need not precede the current position. Equal valid offsets
    /// return an empty slice. No text is copied or normalized.
    ///
    /// # Panics
    ///
    /// Panics for reversed, out-of-bounds, or non-boundary offsets. Debug
    /// assertions explain ordering and boundary misuse; Rust string indexing
    /// enforces these checks in release builds too.
    #[must_use]
    pub fn slice(&self, start: u32, end: u32) -> &'a str {
        debug_assert!(start <= end, "invalid cursor slice: start > end");
        debug_assert!(
            self.source.is_char_boundary(start as usize)
                && self.source.is_char_boundary(end as usize),
            "cursor slice offsets must be UTF-8 boundaries"
        );
        &self.source[start as usize..end as usize]
    }

    /// Borrow the unconsumed suffix, empty at EOF, with the source's lifetime.
    ///
    /// No scanner path consumes the suffix as a whole; cursor tests use it to
    /// observe remaining input, so it stays out of production builds. No
    /// allocation or mutation occurs; the cursor's position supplies the
    /// UTF-8 boundary as long as its source-length precondition was respected.
    #[cfg(test)]
    fn rest(&self) -> &'a str {
        &self.source[self.pos as usize..]
    }
}

#[cfg(test)]
#[path = "cursor_test.rs"]
mod tests;
