//! Device compiler inspection: per-profile KIR dumps and target printer output.

use radix_diagnostics::Diagnostic;
use radix_kir::printer::{Printed, Printer};
use radix_kir::{Program, Target, TargetKind};
use radix_kir_lower::device_program::{
    DeviceProgramBuildOptions, ResidentTransposePolicy, SharedInputGemvGridLimit,
};
use radix_kir_lower::kir_build::program::BuiltDeviceProgram;
use radix_kir_lower::kir_build::{group_options, resident_transpose_policy, shared_gemv_limit};
use radix_mir::device::MirDeviceUnitView;
use std::fmt::Write as _;

/// Map compiler config determinism setting to KIR determinism mode.
pub fn determinism(deterministic_kernels: bool) -> radix_kir::Determinism {
    if deterministic_kernels {
        radix_kir::Determinism::Deterministic
    } else {
        radix_kir::Determinism::Bounded
    }
}

/// Build the device program under explicit options.
fn build_kernels_with_options(
    lowered: MirDeviceUnitView<'_, '_>,
    options: DeviceProgramBuildOptions,
) -> Result<Option<BuiltDeviceProgram>, Vec<Diagnostic>> {
    radix_kir_lower::kir_build::program::device_program_with_emissions(
        lowered.validated,
        lowered.interner,
        lowered.companions,
        lowered.device_function_metadata,
        &options,
        None,
    )
}

/// Render per-profile KIR dumps and target printer output for an already-lowered package unit.
///
/// # Errors
/// Returns device-program construction diagnostics.
pub fn render<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    determinism: radix_kir::Determinism,
    targets: &[Target],
) -> Result<String, Vec<Diagnostic>> {
    let lowered = lowered.into();
    let mut groups: Vec<(
        Option<SharedInputGemvGridLimit>,
        ResidentTransposePolicy,
        Option<BuiltDeviceProgram>,
    )> = Vec::new();
    for target in targets {
        let gemv = shared_gemv_limit(target);
        let transposes = resident_transpose_policy(target);
        if !groups
            .iter()
            .any(|(known_gemv, known_policy, _)| *known_gemv == gemv && *known_policy == transposes)
        {
            let built = build_kernels_with_options(lowered, group_options(gemv, transposes))?;
            groups.push((gemv, transposes, built));
        }
    }
    if !groups.iter().any(|(_, _, built)| built.is_some()) {
        return Ok("no device kernels\n".into());
    }
    let mut output = String::new();
    for target in targets {
        let gemv = shared_gemv_limit(target);
        let transposes = resident_transpose_policy(target);
        let Some((_, _, Some((device, _, _, emissions)))) =
            groups.iter().find(|(known_gemv, known_policy, _)| {
                *known_gemv == gemv && *known_policy == transposes
            })
        else {
            continue;
        };
        writeln!(output, "target {}", target.id).ok();
        let mut printed = String::new();
        for (unit, emission) in device.kernels.iter().zip(emissions.iter()) {
            writeln!(output, "kernel {}", unit.entry).ok();
            match radix_kir_lower::profile::lower_kernel(
                lowered.validated,
                lowered.device_function_metadata,
                unit,
                emission,
                target,
                determinism,
            ) {
                Ok(classes) => {
                    for program in &classes {
                        output.push_str(&radix_kir::dump::dump(program));
                        printed.push_str(&printed_text(program, target));
                    }
                }
                Err(error) => {
                    let refusal = format!("KIR refused {}: {error}\n", unit.entry);
                    output.push_str(&refusal);
                    printed.push_str(&refusal);
                }
            }
        }
        output.push_str(&printed);
    }
    Ok(output)
}

/// Print a single KIR program for `target`, formatting printer refusals inline.
pub fn printed_text(program: &Program, target: &Target) -> String {
    match print(program, target) {
        Ok(printed) => render_printed(&printed),
        Err(reason) => format!("printer refused {}: {reason}\n", target.id),
    }
}

/// Print a KIR program for the selected built-in target.
pub fn print(program: &Program, target: &Target) -> Result<Printed, String> {
    match target.kind {
        #[cfg(feature = "mir-metal")]
        TargetKind::Metal => {
            crate::device_kernels_metal::print(program, target).map_err(|e| e.to_string())
        }
        #[cfg(feature = "device")]
        TargetKind::Nvptx => crate::device_kernels_cuda::print(program, target),
        #[cfg(all(feature = "kir-amdgcn", not(feature = "kir-amdgcn-direct")))]
        TargetKind::Amdgcn(_) => {
            crate::device_kernels_amd::print_llvm(program, target).map_err(|e| e.to_string())
        }
        #[cfg(feature = "kir-amdgcn-direct")]
        TargetKind::Amdgcn(_) => {
            crate::device_kernels_amd::print_direct(program, target).map_err(|e| e.to_string())
        }
        #[cfg(feature = "mir-clif")]
        TargetKind::Cranelift => radix_kir_clif::kir::ClifPrinter
            .print(program, target)
            .map_err(|e| e.to_string()),
        #[allow(unreachable_patterns)]
        _ => Err(format!("target {} is not compiled in", target.id)),
    }
}

/// Render a printed KIR artifact with launch geometry headers.
pub fn render_printed(printed: &Printed) -> String {
    let mut text = String::new();
    for stage in &printed.stages {
        writeln!(
            text,
            "launch {} workgroup=[{}, {}, {}] grid=[{}, {}, {}]",
            stage.entry,
            stage.launch.workgroup[0],
            stage.launch.workgroup[1],
            stage.launch.workgroup[2],
            stage.launch.grid[0],
            stage.launch.grid[1],
            stage.launch.grid[2]
        )
        .ok();
    }
    if let Some(source) = printed.artifact.text() {
        text.push_str(source);
    } else {
        text.push_str("binary artifact (no printed text)\n");
    }
    if !text.ends_with('\n') {
        text.push('\n');
    }
    text
}

/// Emit PTX for every lowered device kernel in an already-lowered unit.
#[cfg(feature = "device")]
pub fn emit_ptx_lowered<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    determinism: radix_kir::Determinism,
) -> Result<String, Vec<Diagnostic>> {
    let lowered = lowered.into();
    let Some(target) = Target::builtin(&radix_kir::target::TargetId::new("nvptx-sm80")) else {
        return Err(vec![Diagnostic::codegen_error(
            "missing built-in NVPTX profile",
        )]);
    };
    let Some((device, _, _, emissions)) = build_kernels_with_options(
        lowered,
        group_options(
            shared_gemv_limit(&target),
            resident_transpose_policy(&target),
        ),
    )?
    else {
        return Err(vec![Diagnostic::codegen_error(
            "ptx-text requires at least one device kernel",
        )]);
    };
    if device.kernels.is_empty() {
        return Err(vec![Diagnostic::codegen_error(
            "ptx-text requires at least one device kernel",
        )]);
    }
    if device.kernels.len() != emissions.len() {
        return Err(vec![Diagnostic::codegen_error(
            "ptx-text kernel and emission counts differ",
        )]);
    }
    let mut programs = Vec::new();
    for (unit, emission) in device.kernels.iter().zip(&emissions) {
        let fail = |reason: String| {
            vec![Diagnostic::codegen_error(&format!(
                "PTX for `{}`: {reason}",
                unit.entry
            ))]
        };
        let classes = radix_kir_lower::profile::lower_kernel(
            lowered.validated,
            lowered.device_function_metadata,
            unit,
            emission,
            &target,
            determinism,
        )
        .map_err(|error| fail(error.to_string()))?;
        if classes.is_empty() {
            return Err(fail("no kernel programs produced".to_owned()));
        }
        programs.extend(classes);
    }
    if programs.is_empty() {
        return Err(vec![Diagnostic::codegen_error(
            "ptx-text produced no kernel programs",
        )]);
    }
    crate::device_kernels_cuda::module(&programs, &target)
        .map_err(|error| vec![Diagnostic::codegen_error(&format!("PTX printer: {error}"))])
}
