//! Bridge hand-built HIR fixtures to the production HIR codegen dispatcher.
//!
//! Callers supply a module, its type arena, and its interner, including deliberately malformed HIR
//! for rejection tests. This seam copies the arenas/tree into `AnalyzedModule::from_loaded`,
//! computes function facts, and defaults the other analysis metadata. It does not parse, resolve,
//! typecheck, reconstruct imports, or establish the invariants of a real successful analysis.
//! Fixtures needing richer semantic or presentation facts must use the driver instead.
//!
//! Dispatch uses application mode, Latin keyword/display surfaces, and no module name. Shared
//! gates and target-specific rejection remain production code; there is no separate test dispatch.
//! Snapshot failure becomes `CodegenError` before dispatch. No files or processes are created here;
//! returned output is in memory. See `crate::codegen::generate_from_analyzed_with_options` for the
//! consumer boundary and `crate::driver::analyze_source` for source-backed fixtures.

use crate::codegen::{CodegenError, OutputMode, Target, generate_from_analyzed_with_options};
use crate::diagnostics::DiagnosticArg;
use crate::hir::HirModule;
use crate::lexer::Interner;
use crate::locale::{KeywordSurface, latin_locale_pack};
use crate::semantic::TypeTable;

/// Copy synthetic HIR and companion arenas into a minimal carrier and request HIR emission.
///
/// `TypeId`s and symbols in `hir` must refer to `types` and `interner`; copying preserves their
/// numeric identities and leaves the caller's values unchanged. Only function facts are computed.
/// Resolver, import/provenance tables, presentation, shape obligations, and other metadata use the
/// loader defaults, so this is not a substitute for successful semantic analysis. Invalid fixtures
/// are useful for rejection tests but are not guaranteed to be diagnosed rather than panic.
///
/// The returned `crate::Output` uses application mode with Latin keyword/display spelling. A MIR
/// target needs driver lowering, and FHIR serialization needs the artifact workflow, not this seam.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `type_table_snapshot_failed` if copying the type arena fails
/// integrity checks. Otherwise forwards shared-gate, unavailable-target, wrong-route, and backend
/// errors from [`generate_from_analyzed_with_options`].
///
/// # Panics
///
/// Malformed arena references or missing synthetic semantic facts can reach assertion/indexing
/// paths in function-fact analysis or an emitter. This helper adds no general validation pass.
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
        // Synthetic modules never join a real analysis snapshot; stamp 0 is
        // unreachable for analyzed units (`AnalysisStamp::next` starts at 1).
        crate::semantic::AnalysisStamp::from_persisted(0),
        interner.clone(),
        // `TypeTable` is not `Clone`; snapshot reconstruction preserves arena positions while
        // rebuilding interning state. Its integrity checks also reject dangling type/index IDs;
        // passing that check still does not validate the fixture's HIR or recompute side tables.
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
