//! Faber source re-emission and the reader-locale adapter.
//!
//! The public emitter, output carrier, and empty presentation constructor come from
//! `radix-hir-faber`; this module owns only the locale bridge and integration tests.
//! Re-emission needs HIR, its matching type table and interner, a presentation sidecar,
//! and an output keyword surface. Semantic HIR alone cannot recover authored trivia
//! or distinguish every source form normalized by lowering.
//!
//! Parent dispatch in `codegen/mod.rs` installs imported spellings and normalizes
//! presentation witnesses before calling `FaberCodegen::generate`. The leaf returns
//! source text or `CodegenError`; the bridge forwards locale lookups without analysis,
//! file I/O, or tool execution. Output writing belongs to the product layer.

/// Source-emission API owned by `radix-hir-faber`; see `FaberCodegen::generate` for inputs.
pub use radix_hir_faber::{FaberCodegen, FaberOutput, empty_presentation};

#[cfg(test)]
#[path = "convert_regression_test.rs"]
mod convert_regression_test;

#[cfg(test)]
#[path = "canonical_test.rs"]
mod canonical_test;

#[cfg(test)]
#[path = "cape_roundtrip_test.rs"]
mod cape_roundtrip_test;

#[cfg(test)]
#[path = "compile_time_local_roundtrip_test.rs"]
mod compile_time_local_roundtrip_test;

#[cfg(test)]
#[path = "ranged_policy_roundtrip_test.rs"]
mod ranged_policy_roundtrip_test;

#[cfg(test)]
#[path = "ranged_list_roundtrip_test.rs"]
mod ranged_list_roundtrip_test;

#[cfg(test)]
#[path = "capacity_roundtrip_test.rs"]
mod capacity_roundtrip_test;

#[cfg(test)]
#[path = "vector_width_roundtrip_test.rs"]
mod vector_width_roundtrip_test;

#[cfg(test)]
#[path = "module_constant_roundtrip_test.rs"]
mod module_constant_roundtrip_test;

#[cfg(test)]
#[path = "corpus_reemit_gate_test.rs"]
mod corpus_reemit_gate_test;
#[cfg(test)]
#[path = "field_modifier_roundtrip_test.rs"]
mod field_modifier_roundtrip_test;
#[cfg(test)]
#[path = "lossless_reemit_test.rs"]
mod lossless_reemit_test;
#[cfg(test)]
#[path = "member_visibility_roundtrip_test.rs"]
mod member_visibility_roundtrip_test;

#[cfg(test)]
#[path = "region_roundtrip_test.rs"]
mod region_roundtrip_test;

#[cfg(test)]
#[path = "conditional_roundtrip_test.rs"]
mod conditional_roundtrip_test;

#[cfg(test)]
#[path = "frame_names_test.rs"]
mod frame_names_test;

#[cfg(test)]
#[path = "ad_annotation_roundtrip_test.rs"]
mod ad_annotation_roundtrip_test;

#[cfg(test)]
#[path = "return_thread_roundtrip_test.rs"]
mod return_thread_roundtrip_test;

use crate::lexer::TokenKind;
use crate::locale;
use radix_hir_faber::KeywordSurface as LeafKeywordSurface;

/// Adapt a borrowed reader-locale surface to the Faber emitter's keyword interface.
///
/// The public tuple field `.0` is the locale view to forward; its pack must outlive
/// the bridge. Keyword, contextual keyword, type, and template-sugar queries retain
/// the locale view's policy. Intrinsic spellings are copied into owned strings;
/// `None` leaves the emitter's canonical intrinsic spelling unchanged.
///
/// A local wrapper permits the trait implementation without making the leaf depend
/// on the module layer or implementing a foreign trait for a foreign locale type.
/// Construction performs no validation or I/O.
pub struct LocaleKeywordBridge<'a>(pub locale::KeywordSurface<'a>);

impl LeafKeywordSurface for LocaleKeywordBridge<'_> {
    fn keyword(&self, kind: TokenKind) -> &str {
        locale::KeywordSurface::keyword(&self.0, kind)
    }

    fn contextual_keyword(&self, latin_key: &'static str) -> &str {
        locale::KeywordSurface::contextual_keyword(&self.0, latin_key)
    }

    fn preserve_template_application_sugar(&self) -> bool {
        locale::KeywordSurface::preserve_template_application_sugar(&self.0)
    }

    // The leaf trait owns its optional spelling; the locale view only lends it.
    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        locale::KeywordSurface::intrinsic_surface(&self.0, canonical).map(str::to_owned)
    }

    fn type_surface(&self, kind: radix_semantic::locale::TypeBindingKind) -> &str {
        locale::KeywordSurface::type_surface(&self.0, kind)
    }
}

#[cfg(test)]
#[path = "reemit_fidelity_test.rs"]
mod reemit_fidelity_test;
