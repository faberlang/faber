//! Synthetic HIR fixtures forwarded to the shared source-codegen boundary.
//!
//! Tests use this seam for shapes that source analysis cannot construct, including deliberately
//! invalid HIR. It copies the supplied HIR, type arena, and interner into an `AnalyzedModule`
//! through the artifact-loader constructor, computes function facts, and infers kernel eligibility
//! using an empty resolver and tensor-edge policy table. Other semantic tables and presentation
//! are empty/default; this is not evidence that semantic analysis succeeded.
//!
//! Fixture authors must keep symbols and type IDs coherent with the supplied arenas, except for
//! the precise defect under test. Dispatch applies production rejection gates and target feature
//! checks with application mode and Latin spellings. It does not run the front end, discover
//! imports, or supply package analysis. Errors are `CodegenError` values; the seam performs no
//! file/process I/O. Use source-based driver tests when a backend depends on real analysis facts.

use crate::codegen::{CodegenError, OutputMode, Target, generate_from_analyzed_with_options};
use crate::diagnostics::DiagnosticArg;
use crate::hir::HirModule;
use crate::lexer::Interner;
use crate::locale::{KeywordSurface, latin_locale_pack};
use crate::semantic::TypeTable;

/// Emit a synthetic HIR fixture with copied arenas and minimal analysis metadata.
///
/// `hir` must use `types` and `interner` for its type and symbol IDs; copies retain their numeric
/// identities. Function facts and kernel eligibility are computed from the supplied HIR; the latter
/// uses an empty resolver and tensor-edge policies, not a real resolution result. All remaining
/// resolver/import/provenance/shape/provider metadata and presentation are empty/default. The
/// synthetic carrier uses stamp zero by convention, and is forwarded to
/// [`generate_from_analyzed_with_options`] with Latin spellings, `OutputMode::Application`, and no
/// module name. Inputs are not mutated; the stamp is a label, not a validation token.
///
/// Prefer a real analyzed module for facts this seam cannot synthesize. A deliberately malformed
/// fixture may test a documented rejection, but arbitrary invalid IDs are not made safe here:
/// downstream arena lookups may panic. Success proves only that shared dispatch accepted this
/// fixture for the selected HIR emitter, not semantic validity or executable behavior.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `type_table_snapshot_failed` if the copied type snapshot
/// cannot be reconstructed. Otherwise propagates dispatch errors, including recovery HIR,
/// unsupported type/leaf use, unavailable targets, targets outside this HIR dispatch route,
/// and backend-specific refusals. No compiler diagnostic conversion occurs here.
///
/// # Panics
///
/// May panic in function-fact or kernel-eligibility analysis, shared guards, or emission if fixture
/// symbols/type IDs violate the corresponding arena contracts. Those analyses precede target
/// dispatch, so even an unavailable target does not bypass fixture-coherence requirements.
/// This helper does not validate all HIR references.
pub fn generate_from_loose_parts(
    target: Target,
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
) -> Result<crate::Output, CodegenError> {
    let type_table = TypeTable::from_snapshot(types.snapshot()).map_err(|message| CodegenError {
        message: format!("type table snapshot round-trip failed: {message}"),
        args: vec![DiagnosticArg::new("issue", "type_table_snapshot_failed")],
    })?;
    let analysis = crate::driver::AnalyzedModule::from_loaded(
        // Zero labels this synthetic carrier by convention. Persisted stamps are unchecked,
        // and the fresh-analysis counter can wrap, so this is not a uniqueness guarantee.
        crate::semantic::AnalysisStamp::from_persisted(0),
        interner.clone(),
        // Snapshot reconstruction is the available copy path for the non-Clone type arena.
        // It preserves IDs and checks primitives and referenced arena bounds before dispatch.
        type_table,
        crate::semantic::Resolver::default(),
        hir.clone(),
        None,
        crate::hir::LibraryRegistry::default(),
        crate::semantic::AnnotationContractMetadata::default(),
        crate::semantic::analyze_function_facts(hir, types),
        crate::semantic::ResolvedUseIndex::default(),
        crate::semantic::QualifiedIdentityTable::default(),
        crate::semantic::FunctionProvenanceTable::default(),
        crate::semantic::RadixLaneMetadata::default(),
        Vec::new(),
        radix_hir::TensorEdgePolicyTable::default(),
        // Infer only the facts available from this fixture. Empty resolution/policy inputs do
        // not reproduce the eligibility report of a source-analyzed module with imports.
        crate::semantic::passes::kernel_eligibility::infer(
            hir,
            &crate::semantic::Resolver::default(),
            types,
            interner,
            &radix_hir::TensorEdgePolicyTable::default(),
        ),
        #[cfg(feature = "mir-core")]
        crate::driver::GraphicsSourceFacts::default(),
        Vec::new(),
    );
    let latin = latin_locale_pack();
    let surface = KeywordSurface::new(&latin);
    generate_from_analyzed_with_options(target, &analysis, &surface, OutputMode::Application, None)
}
