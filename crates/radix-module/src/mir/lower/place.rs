//! Test host for addressable-expression and nullable-place lowering.
//!
//! `radix_mir_lower::lower::place` owns projection construction using the function builder's
//! bindings, analyzed types, interner, and proven-index facts. Place construction may emit
//! temporaries and CFG operations; failure does not roll those back, and deferred writebacks
//! must be completed by the calling lowerer. This test-only adapter forwards the implementation
//! and parent test scope without executing those operations or validating the result. Expression
//! dispatch and final error rejection remain with `radix-mir-lower`.

/// Forward the implementation surface owned by `radix_mir_lower::lower::place`.
pub use radix_mir_lower::lower::place::*;

// Companion tests share the parent construction scope through `super::*`.
/// Parent test scope; these names do not introduce another lowering context.
pub use super::*;

#[cfg(test)]
#[path = "place_test.rs"]
mod tests;
