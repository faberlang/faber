//! Test-only MIR and analysis seam helpers for `radix-program-cache` unit tests.

use std::path::Path;

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;
#[cfg(feature = "package-mir")]
use radix_program_mir::{DeviceManifestConfig, MirSeams, PreparedPackageMir};

pub use radix_program::test_support::{test_locale_pack, test_temp_dir};

/// Assemble analysis callbacks and ensure the Cranelift host runtime is registered for
/// compile-time evaluation tests.
pub fn test_analysis_seams() -> radix_program::analyze::AnalysisSeams {
    #[cfg(feature = "mir-clif")]
    faber_cli::package::register_clif_runtime();
    radix_program::test_support::test_analysis_seams()
}

#[cfg(feature = "package-mir")]
fn test_executed_lane_target(
    config: &Config,
    _input: &Path,
) -> Result<radix_module::codegen::Target, Box<radix_module::Diagnostic>> {
    use radix_module::codegen::Target;
    if matches!(
        config.target,
        Target::MirStepper
            | Target::MirWasm
            | Target::MirClif
            | Target::MirMetal
            | Target::MirScena
    ) {
        return Ok(config.target);
    }
    Ok(radix_module::codegen::Target::MirClif)
}

#[cfg(feature = "package-mir")]
fn test_library_cache_for_config(config: &Config) -> radix_program::library::LibraryInterfaceCache {
    radix_program::library::LibraryInterfaceCache::with_config(config)
        .with_locale_loader(test_locale_pack)
}

#[cfg(feature = "package-mir")]
fn test_device_config_for_input(_input: &Path) -> Result<DeviceManifestConfig, Vec<Diagnostic>> {
    Ok(DeviceManifestConfig::default())
}

#[cfg(feature = "package-mir")]
fn test_device_section_builder(
    _prepared: &PreparedPackageMir<'_>,
    _lowered: &radix_mir_lower::lower::LoweredMirUnit<'_>,
    _diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(None)
}

/// Assemble MIR callbacks with analysis fixtures and no device image payload.
#[cfg(feature = "package-mir")]
pub fn test_mir_seams() -> MirSeams {
    MirSeams {
        analysis: test_analysis_seams(),
        executed_lane_target: test_executed_lane_target,
        library_cache_for_config: test_library_cache_for_config,
        device_config_for_input: test_device_config_for_input,
        device_section_builder: test_device_section_builder,
        toolchain_version: "test-toolchain",
    }
}
