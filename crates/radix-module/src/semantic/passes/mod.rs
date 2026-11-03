//! Test-build facade for semantic passes and module-level import proofs.
//!
//! Production pass implementations and execution order belong to
//! `radix-semantic`, especially `analyze_with_cli`; this file does not schedule
//! passes or certify analysis. Its re-exports preserve pass paths for tests,
//! while local suites exercise import seams, privacy, and typecheck-to-codegen
//! behavior through the module driver. Fixtures and assertions own any effects
//! and failures; loading this registry itself performs no work. Re-exported
//! passes keep their AST/HIR, resolver, type-arena, and interner preconditions;
//! this facade supplies neither missing context nor a different error policy.

/// Pass APIs owned by `radix_semantic::passes`, with their original contracts.
pub use radix_semantic::passes::*;

#[cfg(test)]
#[path = "import_seam_test.rs"]
mod import_seam_test;

#[cfg(test)]
#[path = "member_privacy_seam_test.rs"]
mod member_privacy_seam_test;

/// Driver-backed typechecking integration suites, not the production typechecker.
///
/// This local test module does not expose the semantic crate's private pass.
#[cfg(test)]
#[path = "typecheck/mod.rs"]
pub mod typecheck;
