//! Faber source re-emission and the reader-locale adapter.
//!
//! The public emitter, output carrier, and empty presentation constructor come from
//! `radix-hir-faber`; this module owns only the locale bridge and integration tests.
//! Re-emission needs HIR, its matching type table and interner, a presentation sidecar,
//! and an output keyword surface. Semantic HIR alone cannot recover authored trivia
//! or distinguish every source form normalized by lowering.
//!
//! Parent dispatch in `codegen/mod.rs` selects this module for `Target::HirFaber`;
//! presentation witnesses are normalized here before calling
//! `FaberCodegen::generate`, so no other target adapter reads the sidecar. The leaf returns
//! source text or `CodegenError`, not original source bytes or a reparse proof. Leaf
//! generation rejects recovery HIR and selected unspellable forms; it does not validate
//! the coherence of independently supplied arenas. Out-of-range symbol/type lookups can
//! panic; callers must preserve the analyzed identities. `empty_presentation` deliberately
//! omits source witnesses and cannot preserve trivia or every authored form.
//!
//! The bridge forwards locale lookups without analysis, diagnostics, file I/O, or
//! tool execution. It borrows an already selected pack rather than loading one or
//! deciding what source input the reader accepts. Lookup fallbacks belong to the
//! locale view; missing translations do not become structured errors here. Output
//! writing and output-locale selection belong to the driver/product boundary.

/// Source-emission API owned by `radix-hir-faber`; see `FaberCodegen::generate` for inputs.
/// `FaberOutput` owns normalized text; `empty_presentation` trades authored-form/trivia
/// recovery for a usable sidecar when no source presentation is available.
pub use radix_hir_faber::{FaberCodegen, FaberOutput, empty_presentation};

/// Dispatch arm for `Target::HirFaber`: normalize the presentation sidecar, install
/// imported and generated-companion spellings, and re-emit Faber source.
///
/// This is the one target adapter allowed to read [`HirPresentation`]; every
/// other backend reads the semantic discard facts from `CodegenAnalysis`.
///
/// # Errors
///
/// Returns `CodegenError` when re-emission rejects recovery HIR or an
/// unspellable form.
pub(super) fn generate_from_analyzed(
    analysis: &dyn super::CodegenAnalysis,
    surface: &crate::locale::KeywordSurface<'_>,
) -> Result<crate::Output, super::CodegenError> {
    let imported_spellings = analysis
        .resolver()
        .imported_spellings_for_locale(analysis.interner(), Some(surface.pack()));
    let imported_library = analysis
        .resolver()
        .imported_library_members(analysis.interner());
    let mut presentation = analysis.presentation().clone();
    crate::hir::presentation_witness::normalize_presentation_witnesses(
        analysis.hir(),
        &mut presentation,
        analysis.types(),
    );
    let mut by_def = imported_spellings.by_def;
    by_def.extend(
        analysis
            .resolver()
            .generated_companion_spellings(analysis.interner()),
    );
    if let Some(lanes) = analysis.radix_lanes() {
        by_def.extend(lanes.generated_companion_spellings(analysis.interner()));
    }
    let mut codegen = FaberCodegen::new(analysis.types(), analysis.interner())
        .with_imported_spellings(&imported_spellings.by_type, &by_def, &imported_spellings.by_def_pattern)
        .with_imported_library_members(&imported_library);
    if let Some(deprecations) = analysis.deprecations() {
        codegen = codegen.with_deprecations(deprecations);
    }
    let output = codegen.generate(analysis.hir(), &presentation, &LocaleKeywordBridge(*surface))?;
    Ok(crate::Output::Faber(crate::FaberOutput { code: output.code }))
}

#[cfg(test)]
#[path = "convert_regression_test.rs"]
mod convert_regression_test;

#[cfg(test)]
#[path = "convert_collision_test.rs"]
mod convert_collision_test;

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
#[path = "praefixum_implied_range_reemission_test.rs"]
mod praefixum_implied_range_reemission_test;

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
#[path = "import_target_reemit_test.rs"]
mod import_target_reemit_test;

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
/// The public tuple field `.0` holds the borrowed locale view; its pack must outlive
/// the bridge. Replacing `.0` changes subsequent spelling and sugar-policy queries,
/// not HIR identities or the caller's presentation sidecar. Construction does not validate
/// pack coverage or source compatibility.
///
/// Keyword, contextual-keyword, type, and template-sugar queries retain the locale
/// view's policy. Its intrinsic lookup currently always yields `Some`, using canonical
/// identity when no localized row exists; this adapter copies that spelling into an
/// owned string. It does not synthesize `None` as a missing-translation signal.
///
/// A local wrapper permits the trait implementation without making the leaf depend
/// on the module layer or implementing a foreign trait for a foreign locale type.
pub struct LocaleKeywordBridge<'a>(pub locale::KeywordSurface<'a>);

impl LeafKeywordSurface for LocaleKeywordBridge<'_> {
    /// Forward a keyword identity, including the locale view's Latin fallback.
    /// Non-keyword tokens yield an empty string; callers must supply keyword kinds.
    fn keyword(&self, kind: TokenKind) -> &str {
        locale::KeywordSurface::keyword(&self.0, kind)
    }

    /// Preserve the canonical-key fallback for missing or unknown contextual rows.
    /// Returning the key is emission policy, not permission to accept it as source.
    fn contextual_keyword(&self, id: radix_lexer::KeywordId) -> &str {
        locale::KeywordSurface::contextual_keyword(&self.0, id)
    }

    /// Retain the chosen locale view's sugar posture instead of inferring it from HIR.
    fn preserve_template_application_sugar(&self) -> bool {
        locale::KeywordSurface::preserve_template_application_sugar(&self.0)
    }

    /// Own the borrowed intrinsic spelling to satisfy the leaf's trait contract.
    /// The locale view supplies canonical identity when it has no translated row.
    fn intrinsic_surface(&self, canonical: &str) -> Option<String> {
        locale::KeywordSurface::intrinsic_surface(&self.0, canonical).map(str::to_owned)
    }

    /// Project a public `[[library_members]]` entry into the target locale's surface spelling.
    fn library_member_surface(
        &self,
        identity: &radix_hir_faber::InterfaceLibraryIdentity,
        owner: Option<&str>,
        kind: radix_hir_faber::InterfaceMemberKind,
        canonical: &str,
    ) -> Option<String> {
        locale::KeywordSurface::library_member_surface(&self.0, identity, owner, kind, canonical).map(str::to_owned)
    }

    /// Forward a type-head identity without resolving or instantiating a semantic type.
    /// Missing rows use the locale view's Latin or defensive `ignotum` fallback.
    fn type_surface(&self, kind: radix_semantic::locale::TypeBindingKind) -> &str {
        locale::KeywordSurface::type_surface(&self.0, kind)
    }
}

#[cfg(test)]
#[path = "reemit_fidelity_test.rs"]
mod reemit_fidelity_test;

#[cfg(test)]
#[path = "locale_roundtrip_regression_test.rs"]
mod locale_roundtrip_regression_test;

#[cfg(test)]
#[path = "library_member_convert_test.rs"]
mod library_member_convert_test;
