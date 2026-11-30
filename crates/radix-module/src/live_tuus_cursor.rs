//! Module-facing direct live-cursor provenance queries and their integration tests.
//!
//! `radix_semantic::live_receive_cursor` recognizes canonical `tuus<T>.cursor()` calls and collects
//! local-definition-to-payload-type maps. Supply typed HIR, the registered receiver definition,
//! a symbol resolver, and the type arena from one analysis. Missing facts are nonmatches, not
//! diagnostics; invalid traversed IDs or a panicking resolver can still panic.
//!
//! These are direct-provenance queries, not alias/dataflow or escape proofs. The semantic
//! live-cursor escape pass checks permitted uses. Re-exports add no mutation, I/O, or runtime
//! cursor creation; the broad semantic export also preserves the companion tests' construction
//! scope rather than introducing another semantic implementation.

/// Read-only provenance queries owned by `radix_semantic::live_receive_cursor`.
pub use radix_semantic::live_receive_cursor::*;
/// Semantic types and construction APIs owned by `radix-semantic`, also used by local tests.
pub use radix_semantic::*;

#[cfg(test)]
#[path = "live_tuus_cursor_test.rs"]
mod tests;
