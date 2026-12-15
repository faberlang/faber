//! Package adapter for the module driver's AIR backward preparation/installation.
//!
//! AIR is the tensor-oriented representation used for differentiable function bodies.
//! `lower.rs` calls `prepare` before HIR-to-MIR lowering clones the analyzed type arena,
//! then passes any bundle to `apply` after lowering that same analysis. Preparation interns
//! derivative types and captures AIR-derived MIR; application installs replacements and
//! backward companions, updates companion metadata, and rebuilds the MIR validation token.
//! Bundles, source definitions, type IDs, and analyzed side tables must remain from one run.
//!
//! The driver owns the transformation, not this adapter. This file is selected with `device`;
//! `air_backward_stub.rs` keeps the same call sites available without it. Driver errors lose
//! their structured arguments/spans here and return only message strings; `lower.rs` adds
//! the unit path and MIR phase. There is no direct I/O. Preparation mutations are not rolled
//! back, and application consumes the lowered carrier even on error. The delegated driver
//! also retains companion-relation slices for the process lifetime.

#[path = "air_imports.rs"]
mod air_imports;

use radix_mir_lower::lower::LoweredMirUnit;
use radix_module::driver::{AirBackwardBundle, AnalyzedModule};

pub(super) use air_imports::{
    AirImportPlan, any_unit_has_backward, collect_air_import_plan,
    disambiguate_merged_companion_names, forward_roots, materialize_for_caller,
};

/// Driver-owned AIR-derived MIR, AIR program, and matrix-transpose type map.
/// All IDs refer to the prepared analysis; the bare replacement MIR is validated
/// in the destination context during application, not by this alias.
pub(super) type AirBundle = AirBackwardBundle;

/// Prepare backward inputs and extend the analyzed type table before unit lowering.
///
/// `None` means no replacement is required or no concrete AIR functions
/// after lowering (an unused generic template may have none). `Some` must be applied
/// to MIR lowered from this same analysis after preparation. Interned tuple, transpose,
/// and reduction types remain in `analysis` even when preparation later fails.
///
/// # Errors
/// Returns only the driver error's message for AIR lowering or derivative preparation
/// failure; structured error arguments and source spans are not preserved.
pub(super) use radix_module::air::ImportedAirFunction;

pub(super) fn prepare(analysis: &mut AnalyzedModule) -> Result<Option<AirBundle>, String> {
    radix_module::driver::prepare_air_backward_bundle(analysis).map_err(|err| err.message)
}

pub(super) fn prepare_with_roots(
    analysis: &mut AnalyzedModule,
    imported: &[ImportedAirFunction],
    roots: &handroll::FxHashSet<radix_module::hir::DefId>,
) -> Result<Option<AirBundle>, String> {
    let bundle =
        radix_module::driver::prepare_air_backward_bundle_with_roots(analysis, imported, roots)
            .map_err(|err| err.message)?;
    #[cfg(all(test, feature = "private-tests"))]
    if let Some(bundle) = &bundle {
        crate::mir::indexed_scatter_link_tests::record_forward_air(bundle, &analysis.interner);
    }
    Ok(bundle)
}

/// Install the AIR-lane MIR replacements and generated backward companions
/// into MIR lowered from the same prepared analysis, with matching arenas and lane facts.
/// Returns a validated carrier with updated companion/template metadata. `no_fuse`
/// disables annotated-companion fusion; it does not disable companion generation.
/// Both `lowered` and `bundle` are consumed, and are not recoverable on error.
///
/// # Errors
/// Returns the driver's message for replacement, companion generation/relation,
/// shape finalization, function-ID exhaustion, or MIR revalidation failure. This
/// wrapper does not preserve the driver's structured arguments or span.
pub(super) fn apply<'a>(
    lowered: LoweredMirUnit<'a>,
    bundle: AirBundle,
    analysis: &AnalyzedModule,
    no_fuse: bool,
) -> Result<LoweredMirUnit<'a>, String> {
    radix_module::driver::apply_air_backward_bundle(lowered, bundle, analysis, no_fuse)
        .map_err(|err| err.message)
}

/// Concrete, successfully bridged local AIR bodies for carrier construction.
pub(super) fn forward_bodies(
    bundle: Option<&AirBundle>,
) -> std::sync::Arc<handroll::FxHashMap<radix_module::hir::DefId, radix_mir::MirFunction>> {
    bundle.map_or_else(Default::default, AirBundle::forward_bodies)
}
