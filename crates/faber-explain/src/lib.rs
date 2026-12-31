//! Reference registry, diagnostic explain lookup, EBNF grammar catalog, and embedded
//! opt-in corpus for `faber explain` and `faber corpus`.

mod explain_locale;
#[doc(hidden)]
pub mod explain_render;
mod reference_parse;

/// Shared schema for the build-time embedded corpus index and archive.
pub mod corpus_index;
/// Diagnostic code/issue reference lookup in embedded or supplied locale packs.
pub use faber_package::diagnostic_explain;
/// Embedded opt-in corpus index, search, source lookup, and cache materialization.
pub mod embedded_corpus;
/// Validated reference registry, lookup/search results, and text/JSON rendering.
pub mod explain;
/// Embedded EBNF grammar catalog and locale projection for `faber explain`.
pub mod explain_grammar;
/// File and directory extraction of `+++ latex explain` sections for `faber explain --path`.
pub mod explain_path;
/// Deterministic, collision-free flat URL slugs for `faber explain` entries.
pub mod explain_slug;
/// Embedded exempla term table and construction of explain registries.
pub mod reference;

#[cfg(test)]
#[path = "embedded_corpus_test.rs"]
mod embedded_corpus_test;
#[cfg(all(test, feature = "hir-faber"))]
mod explain_example_test;
#[cfg(test)]
mod explain_grammar_test;
#[cfg(test)]
mod explain_locale_test;
#[cfg(test)]
mod explain_path_test;
#[cfg(test)]
mod explain_test;
#[cfg(test)]
mod reference_parse_test;
#[cfg(test)]
mod reference_test;
