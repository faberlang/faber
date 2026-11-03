//! Test host for analyzed-expression lowering, not an independent expression dispatcher.
//!
//! The visitor in `radix_mir_lower::lower::expr` maps typed HIR into function-local operands
//! and builder mutations. Missing facts or unsupported forms accumulate lowering errors;
//! `None` can also represent intentional divergence, so an operand alone does not certify an
//! open CFG frontier. This adapter forwards the visitor and parent test scope without changing
//! that contract. The parent includes it only for tests; production lowering and final MIR
//! validation remain in `radix-mir-lower`.
//!
//! Canonical HIR symbols and analyzed conversion routes are inputs, not names to resolve again.
//! Visitor failure can leave emitted builder state behind; the enclosing lowerer must reject its
//! errors rather than expose a partial function. Runtime operations are represented, not executed,
//! and cross-block results require storage instead of a predecessor's block-local value ID.

/// Forward the implementation surface owned by `radix_mir_lower::lower::expr`.
pub use radix_mir_lower::lower::expr::*;

// Companion tests share the parent construction scope through `super::*`.
/// Parent test scope; these names do not introduce another lowering context.
pub use super::*;
/// HIR call-argument carrier used to construct visitor fixtures.
pub use radix_hir::HirCallArg;

#[cfg(test)]
#[path = "expr_test.rs"]
mod tests;
