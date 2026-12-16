//! Quantized-product kernels whose launch KIR owns: lowered by
//! `radix-kir-lower`'s quantized recipe, printed for the opened device's
//! target and launched from the program's own launch (KIR 7).
//!
//! A kernel in a form the recipe does not lower yet (a layout without a body,
//! a product inside a larger body) is listed in [`KirRowUnits::not_yet`] by
//! form and keeps its existing body; a kernel KIR cannot launch on this device
//! is refused by name in [`KirRowUnits::refused`]. Nothing falls back to
//! another emitter after a refusal.
//!
//! WHY: the quantized product is target-lane-owned internal vocabulary with
//! no source spelling (the bijection ratchet's permanent allowlist), and the
//! device-plan construction that produces such units is driven by no `faber`
//! command, so the source path never reaches this module yet. Corpus coverage
//! waits on a language-core spelling.

use super::{
    KirRowUnits, ModuleSink,
    kir_target::{print_programs_classified, record_refusal},
};
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::DeviceCapabilities;
use radix_kir::Target;

/// The printed KIR programs of every quantized-product kernel for the opened
/// device.
///
/// The target is selected when the first such kernel lowers, so a program
/// without one never asks the device for a target.
///
/// # Errors
/// A quantized kernel with no emitted body: the image and its emissions
/// disagree.

#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_quantized_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    use radix_kir_lower::CollectionKernelPlan;
    use radix_kir_lower::LowerError;
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        if !matches!(unit.plan, CollectionKernelPlan::QuantizedMatMul(_)) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let operands = match radix_kir_lower::quantized::quantized_operands(emission, &unit.plan) {
            Ok(operands) => operands,
            Err(LowerError::NotYet { recipe }) => {
                out.not_yet.push((
                    unit.entry.clone(),
                    recipe.to_owned(),
                    super::session_dispatch::DeviceRefusalClass::NotYet,
                ));
                continue;
            }
            Err(error) => {
                record_refusal(&mut out, unit.function, &unit.entry, &error, error.class());
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = super::kir_target::restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = super::resource_elems(unit, unit_types);
        // A layout the recipe has no body for keeps its existing body, and
        // never asks the device for a target.
        let target_for = |target: &Result<Target, String>| match target {
            Ok(target) => Ok(target.clone()),
            Err(reason) => Err(reason.clone()),
        };
        let probe = radix_kir_lower::quantized::lower_quantized_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &elems,
            &Target::metal(),
            tier,
            determinism,
        );
        if let Err(LowerError::NotYet { recipe }) = probe {
            out.not_yet.push((
                unit.entry.clone(),
                recipe.to_owned(),
                super::session_dispatch::DeviceRefusalClass::NotYet,
            ));
            continue;
        }
        let target = target.get_or_insert_with(|| {
            super::kir_target::kir_target_for(device.0, &device.1).map_err(|r| r.to_string())
        });
        let target = match target_for(target) {
            Ok(target) => target,
            Err(reason) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    &reason,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let printed = radix_kir_lower::quantized::lower_quantized_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &elems,
            &target,
            tier,
            determinism,
        )
        .map_err(|error| super::kir_target::KirRefusal {
            reason: error.to_string(),
            class: error.class(),
        })
        .and_then(|programs| print_programs_classified(&programs, &target, sink, gpu_library));
        match printed {
            Ok(classes) => {
                out.units.insert(
                    unit.entry.clone(),
                    super::kir_target::KirPrinted {
                        function: unit.function,
                        classes,
                    },
                );
            }
            Err(reason) => record_refusal(
                &mut out,
                unit.function,
                &unit.entry,
                &reason.reason,
                reason.class,
            ),
        }
    }
    Ok(out)
}
