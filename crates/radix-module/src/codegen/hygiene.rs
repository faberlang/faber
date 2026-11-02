//! Shared generated-name policy, re-exported from `radix-codegen-shared::hygiene`.
//!
//! Formatting helpers only derive spellings from caller-owned IDs; they do not
//! reserve names or check collisions. `TempScope` instead reserves supplied user
//! names, fixed scratch names, and prior allocations for one function. Callers must
//! supply every live user spelling and keep scope-local keys consistent.
//!
//! The shared implementation owns allocation state and exhaustion behavior; this
//! module adds no global state, diagnostics, I/O, or target-specific policy. Name
//! catalogs and backend lexical-scope management remain with the emitter.

#![allow(unused_imports, clippy::wildcard_imports)]
/// Canonical scratch spellings and `TempScope`; contracts live in the shared hygiene module.
pub use radix_codegen_shared::hygiene::*;

#[cfg(test)]
#[path = "hygiene_test.rs"]
mod tests;
