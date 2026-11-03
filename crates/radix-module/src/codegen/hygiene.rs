//! Shared generated-name policy, re-exported from `radix-codegen-shared::hygiene`.
//!
//! Formatting helpers only derive spellings from caller-owned IDs; they do not
//! reserve names or check collisions. Some families share a pattern, so distinct
//! helper functions do not imply disjoint namespaces. `TempScope` instead reserves
//! supplied user names, fixed scratch names, and prior allocations for one function.
//! Callers must supply every live user spelling and keep scope-local keys consistent.
//!
//! A `(kind, key)` is allocator identity, not an automatically remapped HIR ID.
//! Repeated requests in one scope reuse the spelling; fresh allocations depend on
//! request order. Cloned scopes copy reservations but do not share later changes.
//! The shared allocator has no fallible exhaustion result: its `u32` counter can
//! panic on overflow with overflow checks enabled.
//!
//! This module adds no global state, diagnostics, I/O, or target-specific policy.
//! Name catalogs and backend lexical-scope management remain with the emitter.

#![allow(unused_imports, clippy::wildcard_imports)]
/// Canonical scratch spellings, formatting functions, and `TempScope` from the
/// shared hygiene module. Re-exporting them does not add reservations or change
/// their allocation, collision, or overflow contracts.
pub use radix_codegen_shared::hygiene::*;

#[cfg(test)]
#[path = "hygiene_test.rs"]
mod tests;
