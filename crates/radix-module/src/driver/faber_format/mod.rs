//! Checked Faber source re-emission for formatting and locale conversion.
//!
//! Available with `hir-faber`. The `compile` module joins source preparation,
//! semantic analysis, and the `radix-hir-faber` emitter; it keeps the input reader
//! pack separate from the output pack. Emission consumes coherent analyzed HIR,
//! type and symbol arenas, and presentation witnesses, not raw HIR alone.
//!
//! `reemit_faber` re-analyzes its output and checks authored forms, canonical HIR
//! fingerprints, and parsed construct counts before returning source. Failures
//! return diagnostics without output. The lower-level `emit_from_analyzed` does
//! not perform those round-trip checks and uses empty presentation data.
//!
//! `meaning` owns fingerprint comparison; `test_gate` adds reparsing and
//! idempotency assertions. Source preparation and analysis can read locale packs,
//! imports, manifests, and embedded files. This layer returns text in memory;
//! writing files and choosing command-line policy belong to `faber`.

/// Analysis, HIR re-emission, and fail-closed round-trip validation.
pub mod compile;
mod meaning;
/// Reusable syntax and idempotency checks for Faber re-emission tests.
pub mod test_gate;

/// Re-emission entry points and result carrier, defined in `compile`.
pub use compile::{FaberReemitResult, emit_from_analyzed, reemit_faber};
