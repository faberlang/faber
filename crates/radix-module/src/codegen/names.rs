//! Compatibility path for the shared HIR declaration-name catalog.
//!
//! Re-exports `radix_codegen_shared::names`; collection, missing-definition errors,
//! binding prefixes, and display tokens are implemented there. Catalogs require HIR
//! and an interner from the same analysis; they do not resolve imports or sanitize
//! target identifiers. External names must be registered in that same identity space;
//! an absent definition is a lookup error, not an invitation to resolve by spelling.
//!
//! This module adds no state, validation, diagnostics, or I/O. Target emitters choose
//! final spellings after consulting the shared catalog; `crate::codegen::hygiene`
//! separately exposes scratch-name allocation and collision policy.

#![allow(unused_imports, clippy::wildcard_imports)]
/// Shared catalog and binding-name API; contracts belong to `radix_codegen_shared::names`.
pub use radix_codegen_shared::names::*;
