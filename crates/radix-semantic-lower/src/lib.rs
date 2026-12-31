//! AST collection, name resolution, and AST-to-HIR lowering for Radix.

pub(crate) use radix_semantic_core::*;

pub mod deprecated_io;
pub mod lower;
pub mod passes;
