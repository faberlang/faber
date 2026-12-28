//! Module-facing reader-pack schema, loading, projection, and diagnostic templates.
//!
//! `radix_semantic::locale` owns the re-exported rows and lookup caches. Text loaders validate
//! one document; file loaders also resolve non-Latin inheritance and check exemplar files.
//! Image reconstruction checks revisions but trusts previously validated rows. Product/driver
//! policy selects a pack; this adapter does not select a reader or diagnostic locale.
//!
//! Constructed packs carry their own lookup data, not module-local symbols or type IDs. Keep
//! spelling rows and derived caches coherent: direct mutation of public rows does not rebuild
//! private caches. Missing emit spellings can fall back to Latin without authorizing Latin
//! source input. Load errors are returned as data; loaders can read files and cache construction
//! rebuilds derived lookup tables. Template rendering returns text without emitting it;
//! this adapter adds no effects, file writes, or subprocesses. The lexer consumes `KeywordPack`;
//! semantic analysis and Faber re-emission consume the corresponding identity and spelling
//! projections.

/// Reader-pack records, validation, loaders, images, and projections owned by `radix-semantic`.
pub use radix_semantic::locale::*;

#[cfg(test)]
#[path = "locale_test.rs"]
mod tests;

#[cfg(test)]
#[path = "locale_intrinsics_test.rs"]
mod intrinsics_tests;

#[cfg(test)]
#[path = "intrinsic_pack_completeness_test.rs"]
mod completeness_tests;

#[cfg(test)]
#[path = "keyword_pack_completeness_test.rs"]
mod keyword_completeness_tests;

#[cfg(test)]
#[path = "diagnostic_pack_completeness_test.rs"]
mod diagnostic_completeness_tests;

#[cfg(test)]
#[path = "locale_norma_sexp_test.rs"]
mod norma_sexp_tests;

#[cfg(test)]
#[path = "keyword_omissions_test.rs"]
mod keyword_omissions_tests;
