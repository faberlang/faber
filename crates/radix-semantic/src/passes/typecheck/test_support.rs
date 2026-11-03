//! Typechecker-local import path for the shared semantic test fixtures.
//!
//! `typecheck::mod` includes this module only under `cfg(test)`. The glob re-export
//! owns no fixture implementation, state, or policy: `crate::test_support` owns parsing,
//! semantic analysis, and structured diagnostic assertions. Both paths expose the same
//! fixture types, including partial analysis results and their matching interners.
//!
//! Helpers consume raw source, not driver-prepared frontmatter or discovered imports;
//! target selection configures analysis, not backend emission or execution. Success
//! requires HIR and access facts with no errors, but permits warnings. Assertions panic
//! on unmet expectations, and Latin-reader wrappers load a locale pack from disk.
//! Individual helpers document parser/pack panics and which diagnostic facts they compare;
//! importing them here adds no I/O, error conversion, or stronger acceptance guarantee.

/// Re-export fixture, analysis, and diagnostic-assertion APIs from `crate::test_support`.
///
/// This is an import alias, not a wrapper: partial results, interner identity, reader/target
/// policy, filesystem effects, and panic conditions are unchanged. Use the owning helper's
/// contract to distinguish issue-only assertions from exact diagnostic-argument comparisons.
pub use crate::test_support::*;
