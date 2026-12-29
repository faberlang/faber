//! Direct and shared-input GEMV kernels whose launch KIR owns: lowered by
//! `radix-kir-lower`'s GEMV recipe, printed for the opened device's target
//! and launched from the program's own launch (design unit 4).
//!
//! A kernel in a form the recipe does not lower yet (a run-time shaped
//! product, a one-row product, a matrix product, a product inside a larger
//! body, ...) is listed in [`KirRowUnits::not_yet`] by form and keeps its
//! existing body; a kernel KIR cannot launch on this device is refused by
//! name in [`KirRowUnits::refused`]. Nothing falls back to another emitter
//! after a refusal.

use super::KirRowUnits;
use super::kir_target::{ModuleSink, print_programs_classified, record_refusal};
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::DeviceCapabilities;
use radix_kir::Target;

impl KirRowUnits {
    /// Fold the kernels another recipe family lowered into this set.
    pub fn absorb(&mut self, other: Self) {
        self.units.extend(other.units);
        self.metal_candidates.extend(other.metal_candidates);
        debug_assert!(
            other.modules.is_empty(),
            "modules belong to the shared sink"
        );
        self.rope_operands.extend(other.rope_operands);
        self.reduction_tails.extend(other.reduction_tails);
        #[cfg(feature = "mir-clif")]
        self.gather_sites.extend(other.gather_sites);
        self.attention_shapes.extend(other.attention_shapes);
        self.refused.extend(other.refused);
        for (function, class) in other.refusal_classes {
            self.refusal_classes
                .entry(function)
                .and_modify(|current| {
                    if class == radix_kir_lower::RefusalClass::Internal {
                        *current = class;
                    }
                })
                .or_insert(class);
        }
        self.not_yet.extend(other.not_yet);
    }
}

/// The printed KIR programs of every GEMV kernel (a matrix times vector, and
/// the shared-input GEMV) for the opened device.
///
/// The target is selected when the first GEMV kernel lowers, so a program
/// without one never asks the device for a target.
///
/// # Errors
/// A GEMV kernel with no emitted body: the image and its emissions disagree.
#[cfg(any(
    feature = "mir-metal",
    feature = "kir-amdgcn",
    feature = "kir-amdgcn-direct",
    feature = "device",
    feature = "mir-clif"
))]
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_gemv_units(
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
        if !matches!(
            unit.plan,
            CollectionKernelPlan::TiledMatMul(_) | CollectionKernelPlan::SharedInputGemv(_)
        ) {
            continue;
        }
        let emission = emissions.get(&unit.entry);
        let operands = if matches!(unit.plan, CollectionKernelPlan::SharedInputGemv(_)) {
            None
        } else {
            let emission =
                emission.ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
            match radix_kir_lower::gemv_recipe::gemv_operands(emission, &unit.plan) {
                Ok(operands) => Some(operands),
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
            }
        };
        let target = match target.get_or_insert_with(|| {
            super::kir_target::kir_target_for(device.0, &device.1).map_err(|r| r.to_string())
        }) {
            Ok(target) => target,
            Err(reason) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    reason,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = emission
            .map(|emission| super::kir_target::restore_emission_types(&unit.entry, emission))
            .transpose()?
            .flatten();
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = super::resource_elems(unit, unit_types);
        let printed = radix_kir_lower::gemv_recipe::lower_gemv_kernel(
            &unit.entry,
            &unit.plan,
            operands,
            &elems,
            target,
            tier,
            determinism,
        )
        .map_err(|error| super::kir_target::KirRefusal {
            reason: error.to_string(),
            class: error.class(),
        })
        .and_then(|program| print_programs_classified(&[program], target, sink, gpu_library));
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
