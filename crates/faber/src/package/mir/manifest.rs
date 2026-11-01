//! Project product `[device]` settings into package-MIR preparation inputs.
//!
//! Reads the governing `faber.toml` through the strict product parser and returns owned
//! `DeviceManifestConfig`: named `f32` inputs, optional image selection, optional steps,
//! and an explicit payload opt-in bit. Discovery/read/selection errors and zero steps
//! return diagnostics; a discovered layout without a manifest yields an empty config.
//! This does not validate input shapes, build a device image, or open a device.
//!
//! `faber_mir_seams` passes this projection to `radix::program::mir`, whose driver
//! carries it into preparation. Portable-image encoding and manifest writing are owned
//! by `radix::program::mir`; runtime selection is resolved separately by product commands.

use std::path::Path;

use radix::module::diagnostics::Diagnostic;

use radix::program::mir::DeviceManifestConfig;

/// Read device-image defaults for an input accepted by package-layout discovery.
///
/// Rounds manifest inputs to `f32` without shape/range validation. `reference` and `cpu`
/// are filtered out of image selection, but their input maps are retained. `declared`
/// is true exactly when the resulting input map is nonempty or selection is present:
/// an explicit `auto` opts in, while steps alone or an empty table do not. `steps == None`
/// leaves the image builder's default intact.
///
/// # Errors
/// Returns discovery or strict manifest read/parse diagnostics, an unsupported device
/// spelling, or `package_device_steps_zero`. Does not run full product validation.
pub(super) fn manifest_device_config(
    input: &Path,
) -> Result<DeviceManifestConfig, Vec<Diagnostic>> {
    let layout =
        super::super::discover_build_layout(input).map_err(|diagnostic| vec![*diagnostic])?;
    if !layout.manifest_path.exists() {
        return Ok(DeviceManifestConfig::default());
    }
    let manifest = super::super::read_manifest(&layout.manifest_path)
        .map_err(|diagnostic| vec![*diagnostic])?;
    let inputs = super::super::manifest_device_inputs(&manifest.device.inputs);
    // Image selection describes a portable device payload, not the in-process CPU or
    // reference route. Filtering the request must not discard explicitly supplied inputs.
    let selection = super::super::manifest_device_choice(
        manifest.device.device.as_deref(),
        &layout.manifest_path,
    )
    .map_err(|diagnostic| vec![*diagnostic])?
    .filter(|choice| {
        !matches!(
            choice,
            super::super::DeviceChoice::Reference | super::super::DeviceChoice::Cpu
        )
    })
    .map(super::super::DeviceChoice::selection);
    // This projection can be called after parsing without full product validation, so
    // enforce the nonzero step invariant again rather than treating zero as unspecified.
    let steps = manifest.device.steps;
    if let Some(0) = steps {
        return Err(vec![
            crate::package_diagnostic_error("faber.toml device.steps must be at least 1")
                .with_file(layout.manifest_path.display().to_string())
                .with_arg("issue", "package_device_steps_zero"),
        ]);
    }
    let declared = !inputs.is_empty() || selection.is_some();
    Ok(DeviceManifestConfig {
        inputs,
        selection,
        steps,
        declared,
    })
}
