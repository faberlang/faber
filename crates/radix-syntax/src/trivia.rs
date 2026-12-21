//! Retained line comments and line breaks at syntax boundaries.
//!
//! The parser copies lexer trivia into `leading_trivia` lists on statements
//! and declarations, or into `end_trivia` lists held by programs, executable
//! blocks, and class/schema declaration bodies before their consuming `}` or
//! EOF. An empty list means no trivia was retained at that boundary, not an
//! absent AST node.
//! This module defines payloads only; attachment and completeness checks belong
//! to `radix-parser`, and conversion to HIR presentation belongs to
//! `radix-semantic` lowering in `lower/mod.rs`.
//!
//! Symbols require the originating lexer interner; spans require its source
//! buffer. Construction does not check either association, emit diagnostics, or
//! perform I/O. These records do not preserve general whitespace or indentation.

use radix_lexer::{Span, Symbol};

/// One retained lexer trivia token in an attachment list's source order.
///
/// The enclosing AST field determines ownership: a leading list attaches to the
/// following construct, whereas an end list attaches to the structural boundary.
/// Newlines are separate entries, so blank lines remain distinguishable.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum Trivia {
    /// A `#` comment token; any terminating line break is a separate entry.
    CommentLine(CommentLine),
    /// One lexer line-break token, including consecutive breaks on blank lines.
    Newline(Newline),
}

/// A single `#` line comment, with payload and source extent kept separately.
///
/// The lexer removes the marker and trims trailing whitespace from the interned
/// text. `#` is the only comment form and only opens a logical line: a mid-line
/// `#` after code is a lexical error, so every retained comment is line-leading
/// trivia. Use the span and original source when the exact token bytes matter.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct CommentLine {
    /// Payload after `#`, without the line break, resolved by the lexer interner.
    ///
    /// The lexer applies `trim_end` without Unicode normalization. Leading space
    /// before non-whitespace text is retained; an empty payload is a valid comment.
    pub text: Symbol,
    /// Half-open source byte range including `#` and any trimmed trailing space,
    /// but excluding the terminating line break.
    pub span: Span,
}

/// One explicit line-break token from the lexer.
///
/// LF, CRLF, and bare CR each produce one token. The span retains the consumed
/// byte extent even though the token does not distinguish their spellings.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub struct Newline {
    /// Half-open range of the line break: two bytes for CRLF, one for LF or CR.
    pub span: Span,
}
