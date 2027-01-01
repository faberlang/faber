//! Checked Faber source re-emission for formatting and locale conversion.
//!
//! Available with `hir-faber`. The `compile` module joins source preparation,
//! semantic analysis, and the `radix-hir-faber` emitter; it keeps the input reader
//! pack separate from the output pack. Emission consumes coherent analyzed HIR,
//! type and symbol arenas, and presentation witnesses, not raw HIR alone.
//!
//! `reemit_faber` re-analyzes its output and checks authored forms, canonical HIR
//! fingerprints, and parsed construct counts before returning source. Failures
//! return diagnostics without output. The lower-level `emit_from_analyzed` does
//! not perform those round-trip checks and uses empty presentation data.
//!
//! Source preparation and analysis can read locale packs, imports, manifests,
//! and embedded files. The checked route returns only a Faber body, not the
//! input's frontmatter; product callers retain or reconstruct metadata before
//! writing a document. Emission itself is HIR-to-source; MIR consumers and
//! execution routes live elsewhere.
//!
//! `meaning` owns fingerprint comparison; `test_gate` adds reparsing and
//! idempotency assertions. A successful checked pass is not itself an
//! idempotency assertion: that requires formatting the returned body again.
//! Output writing, width wrapping, and command-line policy belong to `faber`.

pub(crate) mod driver {
    #[cfg(test)]
    pub(crate) use crate::{reemit_faber, reemit_faber_test_section};
    pub(crate) use radix_module::driver::*;
}
#[cfg(test)]
pub(crate) use radix_module::test_support;
pub(crate) use radix_module::{
    Diagnostic, FaberOutput, codegen, diagnostics, hir, lexer, locale, parser, program, semantic,
    syntax,
};

#[doc(hidden)]
pub mod collision;
/// Analysis, HIR re-emission, and fail-closed round-trip validation.
pub mod compile;
mod meaning;
/// Public test-facing gates; returned strings describe failures without asserting.
pub mod test_gate;
/// Checked re-emission for `+++ faber test` sections in sibling-program context.
mod test_section;

/// Re-emission entry points and result carriers, defined in `compile` and `test_section`.
pub use compile::{
    FaberReemitResult, FaberReemitStage, StagedFaberReemitResult, emit_from_analyzed, reemit_faber,
    reemit_faber_staged,
};
#[doc(hidden)]
pub use compile::{
    ReemitGeneratorMode, reemit_faber_staged_with_mode, reemit_faber_with_extra_contract,
};
pub use test_section::{reemit_faber_test_section, reemit_faber_test_section_staged};

#[cfg(test)]
mod canonical_style_test;
#[cfg(test)]
mod compact_style_test;
#[cfg(test)]
mod for_destructure_roundtrip_test;
#[cfg(test)]
mod imported_device_test;
#[cfg(test)]
mod imported_union_test;
#[cfg(test)]
mod imported_width_test;
#[cfg(test)]
mod map_fields_test;
#[cfg(test)]
mod provider_relative_import_test;
#[cfg(test)]
mod space_refine_fingerprint_test;
#[cfg(test)]
mod standalone_kernel_format_test;
#[cfg(test)]
mod structured_point_axes_test;
#[cfg(test)]
mod text_bytes_view_test;

#[cfg(test)]
mod reemit_tests;
