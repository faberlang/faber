//! Stable module-compiler path for the untyped syntax API owned by `radix-syntax`.
//!
//! This facade adds no nodes, validation, diagnostics, or I/O. The parser produces these trees;
//! semantic collection, resolution, and AST-to-HIR lowering consume them. Keep a tree with its
//! lexer interner and source context: symbols are interner-local, spans are byte ranges, and syntax
//! node IDs are not semantic definition IDs. A tree retained after parser recovery is not proof of
//! valid source or successful typechecking. Node and traversal contracts live in `radix-syntax`.

/// Re-export the syntax owner's nodes, trivia, annotation views, spans, and traversal helpers.
pub use radix_syntax::*;
