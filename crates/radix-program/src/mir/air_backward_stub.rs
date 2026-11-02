//! No-op AIR backward bundle for builds without the `device` feature.
//!
//! Signature twin of `air_backward.rs`, selected by the module's `cfg`, so
//! `lower.rs` calls `prepare`/`apply` unconditionally. With the feature off,
//! packages still lower and link, but no backward companions are generated:
//! `prepare` always reports no bundle and `apply` returns the lowered unit
//! unchanged.

use radix_mir_lower::lower::LoweredMirUnit;
use radix_module::driver::AnalyzedModule;

/// The unit type stands in for the bundle: there is nothing to carry.
pub(super) type AirBundle = ();

/// Always succeeds with `None`: no bundle is ever prepared.
pub(super) fn prepare(_analysis: &mut AnalyzedModule) -> Result<Option<AirBundle>, String> {
    Ok(None)
}

/// Always succeeds with the lowered unit unchanged.
pub(super) fn apply<'a>(
    lowered: LoweredMirUnit<'a>,
    _bundle: AirBundle,
    _analysis: &AnalyzedModule,
    _no_fuse: bool,
) -> Result<LoweredMirUnit<'a>, String> {
    Ok(lowered)
}
