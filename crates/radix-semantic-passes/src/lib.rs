//! Post-typecheck host, lint, numeric, constant, and arena semantic passes for Radix.

pub(crate) use radix_semantic_core::locale::LocalePack;
pub(crate) use radix_semantic_core::*;
pub(crate) use radix_semantic_lower::lower;

pub mod passes;
