//! Printed Metal and NVPTX device source for package-level tests.
//!
//! [`printed_device_text`] lowers a package to its device program, runs one KIR
//! selection for the target's nominal device, refuses a KIR-owned kernel the
//! session does not launch, and joins the printed module sources. It exists so a
//! test can read what the Metal and PTX printers emit without a GPU or a session;
//! the lowering and selection are the product's own ([`super::kir_session_units`],
//! the same call the `metal-text` route makes). Every failure is returned as text;
//! a test asserts it away.

use crate::test_support::with_lowered_package_mir;
use radix::module::codegen::Target as CodegenTarget;
use radix::module::driver::Config;
use radix_kir_lower::device_program::DeviceProgramBuildOptions;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// The device-program plans the Metal image and the `metal-text` route build:
/// shared-input GEMV, resident transposes, and a product or row operation split
/// from the computation fused around it. A product with an epilogue is otherwise
/// refused by name instead of printed.
pub fn device_program_build_options() -> DeviceProgramBuildOptions {
    DeviceProgramBuildOptions {
        shared_input_gemv: true,
        resident_transposes: radix_kir_lower::device_program::ResidentTransposePolicy::Fold,
        split_recipes: true,
        pointwise_fusion: Default::default(),
        ..Default::default()
    }
}

/// The printed device source of `package` for `target` (Metal or NVPTX).
///
/// # Errors
/// The package does not lower, builds no device program, has no nominal device
/// for `target`, the printer refuses a class program, a KIR-owned kernel stays
/// unlaunched, or a module is not UTF-8.
pub fn printed_device_text(package: &Path, target: &radix_kir::Target) -> Result<String, String> {
    let _metal_emitter = (target.kind == radix_kir::TargetKind::Metal)
        .then(crate::device_kernels_metal::replay::enter);
    let config = Config::default().with_target(CodegenTarget::MirStepper);
    with_lowered_package_mir(&config, package, |lowered| {
        let Some((device, _, _, emissions)) = super::device_program_with_emissions(
            &lowered.validated,
            &lowered.interner,
            &lowered.companions,
            &lowered.device_function_metadata,
            &device_program_build_options(),
            None,
        )
        .map_err(|diagnostics| format!("{package:?} builds a device program: {diagnostics:?}"))?
        else {
            return Err(format!("{package:?} has no device kernels"));
        };
        let emissions: BTreeMap<String, radix_kir_lower::KernelEmission> = device
            .kernels
            .iter()
            .zip(emissions)
            .map(|(unit, emission)| (unit.entry.clone(), emission))
            .collect();
        let device_for_target = super::nominal_device(target)
            .ok_or_else(|| format!("{target:?} has no nominal device"))?;
        let mut sink = super::ModuleSink::default();
        let mut units = super::kir_session_units(
            super::KirProgram {
                units: &device.kernels,
                emissions: &emissions,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: &lowered.device_function_metadata,
            },
            super::KirSelection {
                providers_none: false,
                determinism: radix_kir::Determinism::Bounded,
                device: device_for_target,
                spanned: false,
                gpu_library: None,
            },
            &mut sink,
        )
        .map_err(|error| format!("{package:?} prints for {target:?}: {error}"))?;
        let owned: BTreeSet<String> = device
            .kernels
            .iter()
            .map(|unit| unit.entry.clone())
            .collect();
        super::refuse_unlaunched_kir_owned(&mut units, &device.kernels, &owned);
        if !units.refused.is_empty() {
            return Err(format!(
                "{package:?} on {target:?} refuses {:?}",
                units.refused
            ));
        }
        let (modules, _) = sink.finish()?;
        modules
            .iter()
            .map(|module| {
                std::str::from_utf8(module.source())
                    .map(str::to_owned)
                    .map_err(|error| format!("{package:?}: device text is not UTF-8: {error}"))
            })
            .collect::<Result<Vec<String>, String>>()
            .map(|sources| sources.concat())
    })
    .map_err(|diagnostics| format!("{package:?} lowers: {diagnostics:?}"))?
}

/// `text` without its comments: `//` to end of line, and `/* … */` in place.
///
/// Both printers emit the `//` banner (`// Generated from KIR …`) and the Metal
/// printer an inline `/* unsupported conversion … */`, so those are the two forms
/// removed. Quoted text is copied through unchanged, and a removed comment keeps
/// its newlines so line numbers in a mismatch still point at the same line.
pub fn strip_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                out.push(ch);
                let mut escaped = false;
                for next in chars.by_ref() {
                    out.push(next);
                    if escaped {
                        escaped = false;
                    } else if next == '\\' {
                        escaped = true;
                    } else if next == '"' {
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'/') => {
                for next in chars.by_ref() {
                    if next == '\n' {
                        out.push(next);
                        break;
                    }
                }
            }
            '/' if chars.peek() == Some(&'*') => {
                out.push(' ');
                let mut previous = '\0';
                for next in chars.by_ref() {
                    if next == '\n' {
                        out.push(next);
                    }
                    if previous == '*' && next == '/' {
                        break;
                    }
                    previous = next;
                }
            }
            _ => out.push(ch),
        }
    }
    out
}
