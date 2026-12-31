//! Test-mode wrapper over `radix_semantic_core::locale` preserving companion `locale_*_test.rs` paths.

pub use radix_semantic_core::locale::*;

#[path = "locale_rational_test.rs"]
mod rational_tests;

#[path = "locale_schema_test.rs"]
pub(crate) mod schema_tests;
