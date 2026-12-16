//! KIR-backed Metal Shading Language (`metal-text`) package emitter and reflection builder.

use std::path::Path;

pub fn compile_package_metal_text(
    config: &radix::module::Config,
    input_path: &Path,
) -> Result<String, Vec<radix::module::Diagnostic>> {
    // The run and device lanes carry the KIR lowering and device-program construction
    // the Metal text is printed from; a build without them answers with the target gate.
    {
        // Check-mode planning: the emit command carries no runtime arguments, and the printed
        // artifact is kernels-only, so a required CLI operand stands in typed rather than refusing
        // a host surface this target never emits.
        let determinism = if config.deterministic_kernels {
            radix_kir::Determinism::Deterministic
        } else {
            radix_kir::Determinism::Bounded
        };
        crate::package::mir::with_check_lowered_package_mir(config, input_path, |lowered| {
            metal_text_kir_source(lowered, input_path, determinism)
        })?
    }
}

/// Compile a package's Metal kernels and attach KIR-derived GPU reflection metadata.
#[cfg(feature = "mir-metal")]
#[allow(unused_variables)]
pub fn compile_package_metal_text_output(
    config: &radix::module::Config,
    input_path: &Path,
) -> Result<radix::module::MetalTextOutput, Vec<radix::module::Diagnostic>> {
    {
        let determinism = if config.deterministic_kernels {
            radix_kir::Determinism::Deterministic
        } else {
            radix_kir::Determinism::Bounded
        };
        crate::package::mir::with_check_lowered_package_mir(config, input_path, |lowered| {
            metal_text_kir_output(lowered, input_path, determinism)
        })?
    }
}

/// A printed KIR Metal library and kernel entries it could not print.
///
/// The command path rejects any refusal; the test-only measurement driver can observe the
/// successfully printed modules without changing the command's fail-closed contract.
pub struct MetalTextLibrary {
    pub text: String,
    pub reflection: radix::module::mir::MirGpuReflection,
    #[cfg(test)]
    pub entries: Vec<(radix_mir::MirFunctionId, String)>,
    pub refused: Vec<(radix_mir::MirFunctionId, String)>,
}

/// The KIR Metal library text for `lowered`'s device kernels.
///
/// The requirement rows stop a kernel Metal cannot carry before anything prints, and a kernel no
/// KIR recipe takes is refused by name: Metal launches only through KIR, so there is no older body
/// for a text artifact to carry.
fn metal_text_kir_source(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
    determinism: radix_kir::Determinism,
) -> Result<String, Vec<radix::module::Diagnostic>> {
    let library = metal_text_kir_checked_library(lowered, input_path, determinism)?;
    Ok(library.text)
}

fn metal_text_kir_output(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
    determinism: radix_kir::Determinism,
) -> Result<radix::module::MetalTextOutput, Vec<radix::module::Diagnostic>> {
    let library = metal_text_kir_checked_library(lowered, input_path, determinism)?;
    Ok(radix::module::MetalTextOutput {
        code: library.text,
        reflection: Some(library.reflection),
    })
}

fn metal_text_kir_checked_library(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
    determinism: radix_kir::Determinism,
) -> Result<MetalTextLibrary, Vec<radix::module::Diagnostic>> {
    // KIR has no ranged-store policy lowering. Coordinate refinements are erased
    // during Metal analysis, but authored ranged cells must still fail closed.
    radix_codegen_shared::reject_ranged_int_type(
        &lowered.validated.validation().types,
        radix::Target::MirMetal,
    )
    .map_err(|error| {
        vec![
            radix::module::diagnostics::Diagnostic::codegen_error(&error.message)
                .with_args(error.args)
                .with_file(input_path.display().to_string()),
        ]
    })?;
    let library = metal_text_kir_library_with_determinism(lowered, input_path, determinism)?;
    if let Some((_, reason)) = library.refused.first() {
        return Err(vec![
            crate::package_diagnostic_error(reason.clone())
                .with_file(input_path.display().to_string())
                .with_arg("issue", "E_DEVICE_UNSUPPORTED")
                .with_arg("code", "E_DEVICE_UNSUPPORTED")
                .with_arg("detail", reason.clone()),
        ]);
    }
    Ok(library)
}

/// Print the available modules while retaining KIR's refused entry records.
///
/// Requirement-row refusals remain errors before printing; only per-entry KIR refusals are
/// returned alongside partial text. This helper does not alter the user-facing emitter contract.
#[allow(dead_code)]
pub fn metal_text_kir_library(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
) -> Result<MetalTextLibrary, Vec<radix::module::Diagnostic>> {
    metal_text_kir_library_with_determinism(lowered, input_path, radix_kir::Determinism::Bounded)
}

fn metal_text_kir_library_with_determinism(
    lowered: &radix::module::mir::LoweredMirUnit<'_>,
    input_path: &Path,
    determinism: radix_kir::Determinism,
) -> Result<MetalTextLibrary, Vec<radix::module::Diagnostic>> {
    let diag = |message: String| {
        vec![crate::package_diagnostic_error(message).with_file(input_path.display().to_string())]
    };
    let target = radix_kir::Target::metal();
    let Some((device, _, _, emissions)) =
        faber_device_runtime::device::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            // The Metal image's own plans: shared-input GEMV, resident transposes and a product or row
            // operation split from the computation fused around it. Metal-text prints that program's
            // KIR, not a differently planned one.
            &radix_kir_lower::device_program::DeviceProgramBuildOptions {
                shared_input_gemv: true,
                shared_input_gemv_grid_limit:
                    radix_kir_lower::device_program::SharedInputGemvGridLimit::for_target(&target),
                resident_transposes: radix_kir_lower::device_program::ResidentTransposePolicy::Fold,
                split_recipes: true,
                pointwise_fusion: Default::default(),
                ..Default::default()
            },
            None,
        )?
    else {
        return Err(diag(
            "metal-text requires at least one device kernel".to_owned(),
        ));
    };
    // A compute-stage function still needs a metadata row admitting it as a kernel entry, so a
    // program whose every function fails that gate builds a device program with no kernels.
    // Printing an empty library would silently omit those functions; refuse as for a program with
    // no device body at all.
    if device.kernels.is_empty() {
        return Err(diag(
            "metal-text requires at least one device kernel".to_owned(),
        ));
    }
    // The Metal requirement rows refuse a kernel by name before printing, exactly as the run and
    // image routes refuse it; a refused width names its entry-source line beside the message.
    if let Some((id, reason)) = faber_device_runtime::device::metal_refused_kernels(lowered)
        .iter()
        .find(|(id, _)| device.kernels.iter().any(|kernel| kernel.function == *id))
    {
        let located = lowered
            .device_function_metadata
            .get(id)
            .and_then(|row| row.width_refusal)
            .and_then(|refusal| {
                faber_device_runtime::device::width_refusal_location(input_path, refusal)
            })
            .map_or_else(|| reason.clone(), |at| format!("{reason} ({at})"));
        let kernel = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function| function.id == *id)
            .and_then(|function| function.name)
            .map_or_else(
                || id.0.to_string(),
                |name| lowered.interner.resolve(name).to_owned(),
            );
        return Err(vec![
            crate::package_diagnostic_error(located.clone())
                .with_file(input_path.display().to_string())
                .with_arg(
                    "issue",
                    faber_device_runtime::device::TARGET_REQUIREMENTS_ISSUE,
                )
                .with_arg("target", "Metal")
                .with_arg("kernel", kernel)
                .with_arg("detail", located),
        ]);
    }
    let emissions: std::collections::BTreeMap<String, radix_kir_lower::KernelEmission> = device
        .kernels
        .iter()
        .zip(emissions)
        .map(|(unit, emission)| (unit.entry.clone(), emission))
        .collect();
    let Some(kir_device) = faber_device_runtime::device::nominal_device(&target) else {
        return Err(diag(
            "the Metal KIR target has no nominal device".to_owned(),
        ));
    };
    let mut sink = faber_device_runtime::device::ModuleSink::default();
    let mut units = faber_device_runtime::device::kir_session_units(
        faber_device_runtime::device::KirProgram {
            units: &device.kernels,
            emissions: &emissions,
            functions: &lowered.validated.program().functions,
            validation: lowered.validated.validation(),
            metadata: &lowered.device_function_metadata,
        },
        faber_device_runtime::device::KirSelection {
            providers_none: false,
            determinism,
            device: kir_device,
            spanned: false,
            gpu_library: None,
        },
        &mut sink,
    )
    .map_err(diag)?;
    let owned: std::collections::BTreeSet<String> = device
        .kernels
        .iter()
        .map(|unit| unit.entry.clone())
        .collect();
    faber_device_runtime::device::refuse_unlaunched_kir_owned(&mut units, &device.kernels, &owned);
    let refused_ids: std::collections::HashSet<radix_mir::MirFunctionId> =
        units.refused.iter().map(|(id, _)| *id).collect();
    let admitted: std::collections::BTreeSet<String> = device
        .kernels
        .iter()
        .filter(|unit| !refused_ids.contains(&unit.function))
        .map(|unit| unit.entry.clone())
        .collect();
    let reflection = radix::module::mir::MirGpuReflection {
        kernels: faber_device_runtime::device::kir_owned_reflections(
            lowered,
            &device.kernels,
            &emissions,
            &admitted,
        )
        .map_err(diag)?,
        pipeline: None,
    };
    let (modules, _) = sink.finish().map_err(diag)?;
    let mut text = String::new();
    for module in modules {
        let source = std::str::from_utf8(module.source())
            .map_err(|_| diag("the Metal printer returned text that is not UTF-8".to_owned()))?;
        text.push_str(source);
    }
    Ok(MetalTextLibrary {
        text,
        reflection,
        #[cfg(test)]
        entries: device
            .kernels
            .iter()
            .map(|unit| (unit.function, unit.entry.clone()))
            .collect(),
        refused: units.refused,
    })
}

#[cfg(test)]
#[path = "metal_text_test.rs"]
mod tests;

#[cfg(test)]
#[path = "inference_metal_admission_test.rs"]
mod inference_metal_admission_tests;

#[cfg(test)]
#[path = "metal_text_measure_test.rs"]
mod metal_text_measure_tests;
