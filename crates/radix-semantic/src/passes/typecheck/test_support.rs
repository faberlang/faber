//! Compatibility import path for the shared semantic test fixtures.
//!
//! Included only under `cfg(test)` by the typechecker. All implementations and
//! contracts live in `crate::test_support`: fixtures carry their analysis interner,
//! parse failures become semantic diagnostics, and assertion helpers may panic.
//! Those helpers run parsing and semantic analysis, not code emission or execution;
//! the Latin variants load a locale pack from disk. Success permits warnings and requires
//! the semantic result's HIR and access facts, rather than merely an empty diagnostic list.
//! This module adds no state or behavior: the glob re-export preserves the original fixture
//! types and helper implementations, so tests using either path can exchange fixtures directly.

/// Shared fixture, analysis, and diagnostic-assertion APIs from `crate::test_support`.
///
/// This is an import alias, not a wrapper that changes reader, target, or diagnostic policy.
/// Refer to the original helper's contract for partial results, filesystem effects, and panics.
pub use crate::test_support::*;
