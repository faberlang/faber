//! Stable module-driver access to token-to-syntax parsing in `radix-parser`.
//!
//! The re-exported `parse` and `parse_with_options` consume intact lexer results: source-ordered,
//! EOF-terminated tokens, their interner, and reader keyword/type identity tables. They return
//! untyped syntax, structured diagnostics, and the interner extended with parser-created names.
//! Symbols remain local to that interner; spans retain the lexer's source-body byte coordinates.
//! Source loading and frontmatter removal must happen before lexing, not in this adapter.
//!
//! Lexical errors yield no program; syntax recovery and resource-budget exhaustion can leave a
//! partial tree. `ParseResult::success` proves only that a tree exists without parse errors, not
//! that resolution or typing succeeded. Lexer advisories are not carried into the parse result;
//! callers that need them must retain them before consuming lexer output. Direct `Parser::new`
//! construction also omits reader maps and lexical diagnostics. Token/interner coherence is
//! trusted, not checked: manually inconsistent input can panic rather than return diagnostics.
//!
//! This adapter owns only re-exports and tests of parser-to-driver diagnostic conversion. Grammar,
//! recovery, and budgets belong to the parser implementation. Parsing performs no file access,
//! process execution, or diagnostic rendering. `driver` owns front-end continuation and source
//! context; `radix-semantic` owns the following collection, resolution, and HIR-lowering phases.

/// Parser types, structured errors, declaration options, and resource limits from `radix-parser`.
///
/// Re-exporting preserves the owning API's input invariants and recovery behavior; in particular,
/// a present `ParseResult::program` is not permission to emit code from recovered syntax.
pub use radix_parser::*;

#[cfg(test)]
#[path = "integration_test.rs"]
mod integration_test;
