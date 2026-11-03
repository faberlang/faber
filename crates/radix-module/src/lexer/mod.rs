//! Module-facing tokenization API and lexer integration tests.
//!
//! `radix-lexer` owns scanning, tokens, spans, symbols, and literal decoding. It accepts loaded
//! UTF-8 text and returns tokens with their matching interner, reader-identity tables, and
//! lexical diagnostics; callers retain that companion state for the parser. Spans are byte
//! ranges in the input, identifiers are normalized, and literal payloads are not. Source bodies
//! must fit the lexer's `u32` coordinates; this adapter adds no size check or source loading.
//!
//! Pack-aware scanning consumes `KeywordPack`, implemented by `LocalePack` in `crate::locale`.
//! Keyword words remain identifiers until the parser claims grammar slots. EOF is retained even
//! on lexical failure, so tokens alone do not prove acceptance. The driver stops on lexical
//! errors before parsing; re-exporting the API does not alter recovery or perform I/O.

/// Scanner, token, literal, and reader-surface contracts owned by `radix-lexer`.
pub use radix_lexer::*;

// Driver-dependent fixtures stay above the standalone lexer in the dependency graph.
#[cfg(test)]
#[path = "scan_residual_test.rs"]
mod scan_residual_test;

/// Stable scanner issue identity, also exposed for parser diagnostic assertions.
pub use radix_lexer::INLINE_COMMENT_ISSUE;
