//! Shared IR wire-protocol helpers built on top of [`radix_sexp`].
//!
//! This crate owns the tier-independent wire substrate shared by AIR, MIR, LIR, and HIR:
//! - [`features`]: canonical semantic feature-tag grammar, ordering, and admission checks.
//! - [`envelope`]: legacy `(schema N)` and Format-2 `(format F R)` + `(requires (...))`
//!   envelopes plus shared named-field extraction.
//! - [`record`]: Format-2 keyed-record schemas, builders, views, and bounded validation.
//! - [`bfab`]: BFAB v1 packed TOC `tier_schema_version` and fixed `item_index` header checks.
//!
//! It depends solely on [`radix_sexp`] and carries no IR types, diagnostics, or filesystem policy.

/// BFAB v1 packed tier version and fixed `item_index` header/requires verification.
pub mod bfab;
/// Legacy `(schema N)` and Format-2 `(format F R)` envelopes plus named-field extraction.
pub mod envelope;
/// Canonical feature-tag validation, normalization, and `requires` admission checks.
pub mod features;
/// Format-2 keyed-record builder, view, schema, and bounded tree validation.
pub mod record;
