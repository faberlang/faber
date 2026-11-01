//! Stable module-driver access to the recursive-descent parser in `radix-parser`.
//!
//! The re-exported `parse` APIs consume lexer output, including its reader identities and
//! interner, and return untyped syntax plus diagnostics and the same symbol namespace. Lexical
//! errors yield no program; recoverable parse errors can leave a tree, so callers must inspect
//! diagnostics rather than treating `Some(program)` as successful analysis. Direct `Parser`
//! construction requires an EOF-terminated token stream with its matching interner.
//!
//! This adapter owns only the re-export and driver-facing integration tests: it adds no grammar,
//! recovery policy, file access, or diagnostic rendering. Source preparation and continuation
//! policy live in `driver`; collection, resolution, and HIR lowering follow in `radix-semantic`.

/// Parser API owned by `radix-parser`, including syntax results, recovery errors, and limits.
pub use radix_parser::*;

#[cfg(test)]
#[path = "integration_test.rs"]
mod integration_test;
