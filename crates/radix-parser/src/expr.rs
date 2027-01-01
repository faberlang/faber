//! Expression parsing from lexer tokens to untyped `radix_syntax` trees.
//!
//! Owns precedence, postfix chains, primary expressions, constructor disambiguation,
//! closure syntax, and the constant JSON island. `lib.rs` owns the shared `Parser`,
//! token navigation, resource budgets, node allocation, and statement recovery;
//! `types.rs` owns type and generic-argument grammar, while `stmt.rs` owns blocks,
//! statement-only forms, and shared collection clauses. Name resolution, AST-to-HIR
//! lowering, typechecking, and evaluation belong to `radix-semantic`, not this file.
//!
//! Entry points require an initialized `Parser` over an EOF-terminated lexer stream,
//! with its matching interner and reader keyword/type maps. Lookahead skips trivia;
//! a few contextual suffixes inspect raw newlines to avoid capturing the next statement.
//! Successful parses consume one expression or helper production and leave the caller's
//! delimiter or continuation unconsumed unless the helper explicitly owns it. Expressions carry
//! parser-local node IDs and source-byte spans; interned names and literal payloads
//! must travel with the same interner. No semantic type arena is required or produced.
//!
//! Precedence is encoded by calls from assignment down to primaries, with loops for
//! left-associative binary folds and postfix chains. Assignment recurses on its right
//! operand. The conditional tier parses the `ubi … ergo … secus …` prefix and the
//! retained `✓`/`✗` glyphs but rejects nested conditionals, using the parser's
//! conditional-ID side table. Construction forms preserve authored
//! type holes and literal-form markers for later checking rather than inferring types.
//!
//! Malformed syntax returns a structured `ParseError`; selected migration cases append
//! diagnostics and still construct a tree so recovery can continue. An `Ok` expression
//! alone therefore does not certify an error-free parse. Enclosing statement/program
//! parsers collect errors and synchronize. Depth and fold budgets fail closed through
//! the same error channel, and exhaustion stops further descent. Local speculation
//! restores position, node allocation, recorded errors, and conditional entries, but
//! does not undo interning; only a discarded `speculate` alternative also puts back
//! the fold count and budget state. Temporary expression-context and
//! conversion-postfix settings are restored on error as well as success. Parsing
//! constructs data only: even input, embed, and build-time forms
//! here do not read files, perform input, launch tools, or execute the source.
//!
//! The crate's `parse` and `parse_with_options` return the optional syntax program,
//! diagnostics, and interner. Follow `radix-semantic/src/lower/expr.rs` for AST-to-HIR
//! lowering and `radix-semantic/src/passes/typecheck/` for checks required before MIR
//! lowering or backend consumption.

#[path = "expr_closure.rs"]
mod closure;

use super::stmt::{LoopBinders, LoopClauses};
use super::{ParseError, ParseErrorKind, Parser};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordOwner, KeywordScope, Span, Symbol, TokenKind, lookup_keyword_spec};
#[allow(clippy::wildcard_imports)]
use radix_syntax::*;
use std::collections::HashSet;

#[path = "expr_range.rs"]
mod range;

#[path = "expr_conditional.rs"]
mod conditional;

/// Internal method spelling used to carry the source-only `⊺` suffix through syntax.
///
/// Parser construction interns this name once; postfix parsing emits a member call
/// with no arguments. Semantic lowering preserves the marker and records the authored
/// glyph for presentation; typechecking validates operand shape and rewrites the
/// method to the transpose intrinsic. This is not a user-facing method declaration.
pub(super) const GLYPH_TRANSPOSE_METHOD: &str = "__faber_glyph_transpose";

/// Internal method spelling used to carry the source-only `ⅈ` suffix through syntax.
///
/// Parser construction interns this name once; postfix parsing emits a member call
/// with no arguments. Semantic lowering preserves the marker and records the authored
/// glyph for presentation; typechecking validates the operand and returns `complex<T>`,
/// and MIR lowering constructs the rotated complex value directly.
pub(super) const GLYPH_IMAGINARY_METHOD: &str = "__faber_glyph_imaginary";

/// Internal method spelling used to carry postfix superscript integer powers (`x²`, `r⁻¹`)
/// through syntax.
///
/// Parser construction interns this name once; postfix parsing emits a single-argument
/// member call carrying the signed/unsigned integer literal. Semantic lowering rewrites
/// this marker to the canonical `power` method name and records `HirExprMarkKind::Glyph`
/// so typechecking, lowering, and backends share `.power(n)` while Faber re-emission
/// preserves the authored superscript spelling.
pub(super) const GLYPH_POWER_METHOD: &str = "__faber_glyph_power";

/// Select which syntax node wraps a payload after a combined postfix token.
#[derive(Clone, Copy)]
enum PostfixFamily {
    /// A `?`-prefixed member, index, or call; null handling is checked later.
    Optional,
    /// A `!`-prefixed member, index, or call that asserts a non-null payload.
    NonNull,
}

/// Select the grammar after the already-recognized optional or non-null opener.
#[derive(Clone, Copy)]
enum PostfixPayload {
    /// A member name; there is no closing delimiter.
    Member,
    /// One expression followed by `]`.
    Index,
    /// An argument list followed by `)`; template labels are not admitted.
    Call,
}

mod arguments;
mod collections;
mod postfix;
mod precedence;
mod primary;

#[cfg(test)]
#[path = "expr_test.rs"]
mod tests;

#[cfg(test)]
#[path = "coalesce_glyph_test.rs"]
mod coalesce_glyph_test;
