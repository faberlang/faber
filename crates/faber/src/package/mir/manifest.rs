//! Project product `[device]` settings into package-MIR preparation inputs (`runner` feature).
//!
//! Build-layout discovery supplies the governing manifest path. An absent manifest yields
//! an empty `DeviceManifestConfig`; otherwise the strict product reader's settings become
//! named `f32` inputs, optional portable-image selection/steps, and a payload opt-in bit.
//! Discovery, read, selection, and zero-step errors stop the projection with diagnostics,
//! not defaults.
//! This reads configuration only: no MIR/type arenas are consumed, shapes checked, images
//! built, devices opened, or files written. Runtime worker, safe-kernel, and CUDA-path policy
//! are deliberately not part of this carrier.
//!
//! `faber_mir_seams` installs this callback for `radix::program::mir`. Its driver calls it
//! after linking/lowering/validation and copies the result into `PreparedPackageMir`; device
//! image construction consumes those settings later. Runtime selection remains separate.

use std::path::Path;

use radix::module::diagnostics::Diagnostic;

use radix::program::mir::DeviceManifestConfig;

/// Read device-image defaults for an input accepted by build-layout discovery.
///
/// Returns owned settings; discovery or manifest loading may read files, but this does not
/// run full product validation. Input names remain in sorted order and each flat element
/// list is cast from `f64` to `f32`, allowing rounding and overflow without shape/range checks.
/// `interpreter` and `cpu` are filtered out of image selection, but their input maps and steps
/// are retained. An absent selection stays `None`, not an explicit `auto` request.
///
/// `declared` is true exactly when the resulting input map is nonempty or selection is
/// present. Thus explicit `auto` or a named empty list opts in, while steps alone, a
/// runtime-only request, or an empty table does not. `steps == None` leaves the image
/// builder's default intact; a positive count is carried even when `declared` is false.
/// Consumers must consult the opt-in bit rather than infer it from the step count.
///
/// # Errors
///
/// Returns discovery or strict product-read diagnostics (including unknown fields and the
/// retired device key), an unsupported device spelling, or `package_device_steps_zero`.
/// Selection is checked before steps. Unlike the best-effort runtime setting probes, this
/// propagates discovery errors even when caused by an unreadable or invalid manifest.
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
            super::super::DeviceChoice::Interpreter | super::super::DeviceChoice::Cpu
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
    // Steps describe an opted-in payload, not the decision to construct one. A named
    // input counts even when its list is empty; the image builder owns resource validation.
    let declared = !inputs.is_empty() || selection.is_some();
    Ok(DeviceManifestConfig {
        inputs,
        selection,
        steps,
        declared,
    })
}
