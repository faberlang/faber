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
