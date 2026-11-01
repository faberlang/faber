//! Compatibility import path for the shared semantic test fixtures.
//!
//! Included only under `cfg(test)` by the typechecker. All implementations and
//! contracts live in `crate::test_support`: fixtures carry their analysis interner,
//! parse failures become semantic diagnostics, and assertion helpers may panic.
//! Those helpers run parsing and semantic analysis, not code emission or execution;
//! the Latin variants load a locale pack from disk. This module adds no state or
//! behavior, and keeps nested tests on the same fixture implementation.

/// Shared fixture, analysis, and diagnostic-assertion APIs from `crate::test_support`.
pub use crate::test_support::*;
