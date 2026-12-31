//! Feature-disabled adapter for package backward-bundle call sites.
//!
//! Selected by `mir/mod.rs` when `device` is absent, this file lets `lower.rs` keep its
//! prepare/lower/apply ordering without linking the AIR backward implementation.
//! Preparation always returns `Ok(None)` and mutates nothing. Application, if called
//! directly with the unit placeholder, returns the exact lowered carrier without changing
//! its validation token or side tables. Neither operation performs I/O or reports errors.
//! This no-op is not evidence that another phase admits every AIR/backward source shape.

use radix_mir_lower::lower::LoweredMirUnit;
use radix_module::driver::AnalyzedModule;

/// Placeholder with no arenas, source identities, or prepared backward data.
/// Normal callers never apply it because `prepare` returns `None`.
pub(super) type AirBundle = ();

/// Return `Ok(None)` without inspecting or mutating the analysis.
/// The `Result` matches the enabled adapter; this implementation has no error path.
pub(super) fn prepare(_analysis: &mut AnalyzedModule) -> Result<Option<AirBundle>, String> {
    Ok(None)
}

/// Placeholder for imported AIR functions when the `device` feature is disabled.
pub(super) type ImportedAirFunction = ();

pub(super) fn prepare_with_roots(
    _analysis: &mut AnalyzedModule,
    _imported: &[ImportedAirFunction],
    _roots: &handroll::FxHashSet<radix_module::hir::DefId>,
) -> Result<Option<AirBundle>, String> {
    Ok(None)
}

pub(super) fn forward_roots(
    _path: &super::Path,
    _plan: &AirImportPlan,
) -> handroll::FxHashSet<radix_module::hir::DefId> {
    Default::default()
}

/// Return `Ok(lowered)` without inspecting the placeholder, analysis, or fusion flag.
/// Ownership and the existing validation token pass through unchanged; this neither
/// generates companions nor independently validates the input and has no error path.
pub(super) fn apply<'a>(
    lowered: LoweredMirUnit<'a>,
    _bundle: AirBundle,
    _analysis: &AnalyzedModule,
    _no_fuse: bool,
) -> Result<LoweredMirUnit<'a>, String> {
    Ok(lowered)
}

/// Placeholder import discovery plan when the `device` feature is disabled.
#[derive(Default)]
pub(super) struct AirImportPlan {
    pub(super) reachable_library_defs: super::HashSet<super::DefId>,
}

/// Without `device`, AIR backward compilation is inactive.
pub(super) fn any_unit_has_backward(
    _entry: &AnalyzedModule,
    _others: &super::BTreeMap<super::ModuleId, super::AnalyzedProgramNode>,
    _links: &super::PackageMirLinks,
    _library_resolver: &super::LibraryResolver,
    _library_cache: &mut super::LibraryInterfaceCache,
) -> bool {
    false
}

/// Without `device`, no cross-package AIR import plan is needed.
#[expect(clippy::too_many_arguments)]
pub(super) fn collect_air_import_plan(
    _entry_path: &super::Path,
    _entry_analysis: &AnalyzedModule,
    _entry_interface: &radix_module::file_interface::FileInterface,
    _others: &super::BTreeMap<super::ModuleId, super::AnalyzedProgramNode>,
    _links: &super::PackageMirLinks,
    _library_resolver: &super::LibraryResolver,
    _library_cache: &mut super::LibraryInterfaceCache,
    _source_rewrites: &mut super::SourceRewrites,
    _next_synthetic: &mut u32,
) -> AirImportPlan {
    AirImportPlan::default()
}

/// Without `device`, no imported AIR callee functions are materialized.
pub(super) fn materialize_for_caller(
    _caller_path: &super::Path,
    _caller_analysis: &mut AnalyzedModule,
    _plan: &AirImportPlan,
    _source_rewrites: &super::SourceRewrites,
) -> Result<Vec<ImportedAirFunction>, String> {
    Ok(Vec::new())
}

/// Without `device`, merged AIR companion names require no disambiguation.
pub(super) fn disambiguate_merged_companion_names(
    _program: &mut radix_mir::MirProgram,
    _interner: &mut radix_module::lexer::Interner,
) {
}

/// No AIR bodies exist without the device feature.
pub(super) fn forward_bodies(
    _bundle: Option<&AirBundle>,
) -> std::sync::Arc<handroll::FxHashMap<radix_module::hir::DefId, radix_mir::MirFunction>> {
    std::sync::Arc::default()
}
