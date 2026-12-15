//! Package compilation to canonical KIR S-expressions, without executable artifacts.

use radix::module::Config;
use radix::module::diagnostics::{Diagnostic, DiagnosticId};
use radix::module::mir::LoweredMirUnit;
use radix_kir::Target;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
pub(super) use radix_kir_lower::kir_build::{
    group_options, resident_transpose_policy, shared_gemv_limit,
};
use std::path::Path;

/// Emit the canonical KIR S-expression document of every device kernel for the
/// selected target profile, in an IR-only `.fab` document.
///
/// `profile` is a built-in KIR target id (`cranelift`, `metal`, `nvptx-sm80`,
/// `amdgcn-gfx942`, `wgsl`); an unknown id is refused rather than mapped.
/// The front-end identity is the caller's, so the document carries the selected
/// profile's complete target descriptor, not the compiler's host target.
///
/// # Errors
/// Source/package diagnostics, device-program construction diagnostics, or a
/// kernel the selected profile's lowering refuses. A refusal names the kernel
/// and the reason as `E_DEVICE_UNSUPPORTED`; no partial document is returned.
pub fn emit_documents(
    config: &Config,
    input: &Path,
    profile: &str,
) -> Result<String, Vec<Diagnostic>> {
    let Some(target) = kir_target_for_profile(profile) else {
        return Err(vec![
            Diagnostic::from_id_bridged_with_message(
                DiagnosticId::DeviceUnsupported,
                format!("no built-in KIR target profile `{profile}`"),
            )
            .with_arg("code", "E_DEVICE_UNSUPPORTED".to_owned())
            .with_arg(
                "detail",
                format!("no built-in KIR target profile `{profile}`"),
            ),
        ]);
    };
    let determinism = determinism(config);
    // Emission has no runtime arguments and only prints device kernels.
    super::mir::with_check_lowered_package_mir(config, input, |lowered| {
        let Some((device, _, _, emissions)) = build_kernels_with_options(
            lowered,
            group_options(
                shared_gemv_limit(&target),
                resident_transpose_policy(&target),
            ),
        )
        .map_err(|mut diagnostics| {
            attach_input_file(&mut diagnostics, input);
            diagnostics
        })?
        else {
            return Err(vec![document_refusal(
                input,
                "<package>",
                "no device kernels",
            )]);
        };
        radix_kir_lower::profile::emit_document(
            &lowered.validated,
            &lowered.device_function_metadata,
            &device.kernels,
            &emissions,
            &target,
            determinism,
        )
        .map_err(|error| vec![document_refusal(input, &error.kernel, &error.reason)])
    })?
}

/// The built-in KIR target row with this id, or `None` for an unknown profile.
fn kir_target_for_profile(profile: &str) -> Option<Target> {
    Target::builtin(&radix_kir::target::TargetId::new(profile))
}

pub(super) fn determinism(config: &Config) -> radix_kir::Determinism {
    if config.deterministic_kernels {
        radix_kir::Determinism::Deterministic
    } else {
        radix_kir::Determinism::Bounded
    }
}

/// Build the document's device program under `options`.
pub(super) fn build_kernels_with_options(
    lowered: &LoweredMirUnit<'_>,
    options: DeviceProgramBuildOptions,
) -> Result<Option<radix_kir_lower::kir_build::program::BuiltDeviceProgram>, Vec<Diagnostic>> {
    radix_kir_lower::kir_build::program::device_program_with_emissions(
        &lowered.validated,
        &lowered.interner,
        &lowered.companions,
        &lowered.device_function_metadata,
        &options,
        None,
    )
}

/// Stamp the entry input path onto diagnostics that carry no file location yet.
fn attach_input_file(diagnostics: &mut [Diagnostic], input: &Path) {
    let file = input.display().to_string();
    if file.is_empty() {
        return;
    }
    for diagnostic in diagnostics {
        if diagnostic.file.is_empty() {
            diagnostic.file.clone_from(&file);
        }
    }
}

/// A document emission refusal for one kernel, as the device-unsupported issue.
fn document_refusal(input: &Path, kernel: &str, reason: &str) -> Diagnostic {
    let message = format!("KIR document for `{kernel}`: {reason}");
    let diagnostic =
        Diagnostic::from_id_bridged_with_message(DiagnosticId::DeviceUnsupported, message.clone())
            .with_arg("code", "E_DEVICE_UNSUPPORTED".to_owned())
            .with_arg("kernel", kernel.to_owned())
            .with_arg("refusal", "kir_document".to_owned())
            .with_arg("reason", reason.to_owned())
            .with_arg("detail", message);
    if input.as_os_str().is_empty() {
        diagnostic
    } else {
        diagnostic.with_file(input.display().to_string())
    }
}
