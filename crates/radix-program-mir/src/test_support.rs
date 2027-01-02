//! Test-only package-MIR callbacks wrapping `radix_program::test_support`.

use std::path::Path;

use radix_module::diagnostics::Diagnostic;
use radix_module::driver::Config;

use crate::{DeviceManifestConfig, MirSeams, PreparedPackageMir};
pub(crate) mod analyze {
    pub use radix_program::analyze::*;
    pub use radix_program_cache::analyze_frontend_skip::*;
}

pub use radix_program::test_support::{CACHE_HIT_SERIAL, TestDir, test_locale_pack, test_temp_dir};

pub fn test_analysis_seams() -> crate::analyze::AnalysisSeams {
    #[cfg(feature = "mir-clif")]
    {
        crate::install_deferred_evaluator();
        faber_cli::package::register_clif_runtime();
    }
    radix_program::test_support::test_analysis_seams()
}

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

fn test_library_cache_for_config(config: &Config) -> crate::library::LibraryInterfaceCache {
    crate::library::LibraryInterfaceCache::with_config(config).with_locale_loader(test_locale_pack)
}

fn test_device_config_for_input(_input: &Path) -> Result<DeviceManifestConfig, Vec<Diagnostic>> {
    Ok(DeviceManifestConfig::default())
}

fn test_device_section_builder(
    _prepared: &PreparedPackageMir<'_>,
    _lowered: &radix_mir_lower::lower::LoweredMirUnit<'_>,
    _diagnostic_path: &Path,
) -> Result<Option<radix_mir_fmir::FmirDeviceSection>, Vec<Diagnostic>> {
    Ok(None)
}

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
