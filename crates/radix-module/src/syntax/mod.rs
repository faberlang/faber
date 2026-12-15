//! Compatibility view of the untyped syntax model owned by `radix-syntax`.
//!
//! The parser produces these nodes; semantic collection, resolution, and HIR lowering consume
//! them. Keep a tree with its lexer interner and source context: symbols and syntax node IDs are
//! local to that parse, and spans are byte ranges. A recovered tree is not proof of validity.
//! This module adds no transformations, diagnostics, or I/O; definitions and traversal contracts
//! remain in `radix-syntax`, not in the driver or HIR model.
//!
//! `Visitor` and its walkers cover selected syntax, not every AST child; use the owning crate's
//! traversal contract and handle depth-limit reports before treating a scan as complete. Retained
//! trivia describes authored text and must not be mistaken for semantic facts.

/// Re-export the source-shaped nodes, trivia, annotation views, spans, and traversal API unchanged.
/// These are the same types as `radix-syntax`, not driver-owned wrappers or HIR nodes. Annotation
/// views inspect syntax shape only; successful extraction does not establish semantic validity.
pub use radix_syntax::*;
