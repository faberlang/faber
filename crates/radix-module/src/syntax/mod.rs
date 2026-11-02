//! Compatibility view of the untyped syntax model owned by `radix-syntax`.
//!
//! The parser produces these nodes; semantic collection, resolution, and HIR lowering consume
//! them. Keep a tree with its lexer interner and source context: symbols and syntax node IDs are
//! local to that parse, and spans are byte ranges. A recovered tree is not proof of validity.
//! This module adds no transformations, diagnostics, or I/O; definitions and traversal contracts
//! remain in `radix-syntax`, not in the driver or HIR model.

/// Re-export the source-shaped nodes, trivia, annotation views, spans, and traversal API unchanged.
pub use radix_syntax::*;
