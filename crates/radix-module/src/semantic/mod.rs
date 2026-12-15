//! Semantic-analysis facade over `radix-semantic`.
//!
//! The semantic crate owns collection, resolution, AST-to-HIR lowering,
//! typechecking, and post-typecheck facts. Its `analyze_with_cli` coordinator
//! consumes parsed syntax with its interner and pass/import context; the module
//! driver packages successful HIR, arenas, and side tables for downstream use.
//! Re-exporting those APIs does not strengthen their partial-result or failure
//! contracts: HIR presence alone is not successful analysis. `SemanticResult`
//! acceptance requires HIR, access facts, and no error diagnostics; warnings
//! alone are allowed, and driver/target qualification is a separate boundary.
//! Symbols and arena IDs still belong to their originating run: these facade
//! paths do not convert, copy, or globally reidentify semantic state.
//!
//! This file adds no production analysis or I/O. Driver/codegen integration
//! tests live here because they depend on the downstream compiler; in test
//! builds the local `passes` registry also hosts those tests. Outside test
//! builds, `passes` comes directly from the semantic crate's public re-export.

/// Runnable numeric/tensor type-system assertions, separate from semantic pass execution.
pub use crate::tensor_goal_gate;
/// Semantic types and operations; `radix_semantic` owns their contracts and phase order.
pub use radix_semantic::*;

#[cfg(test)]
#[path = "g2_policy_test.rs"]
mod g2_policy_test;

#[cfg(test)]
#[path = "def_id_closure_emit_test.rs"]
mod def_id_closure_emit_test;

#[cfg(test)]
#[path = "pipeline_remainder_test.rs"]
mod pipeline_remainder_test;

/// Test-build pass facade and integration-test registry.
#[cfg(test)]
#[path = "passes/mod.rs"]
pub mod passes;
