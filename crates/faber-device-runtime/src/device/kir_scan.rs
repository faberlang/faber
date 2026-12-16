//! The scan kernels whose launch KIR owns on every KIR device (design unit 8).
//!
//! A scan kernel is lowered, printed and recorded as a row kernel is
//! ([`super::kir_target`]): one class program over program scratch, launched
//! from its record. The scope is sum, product, extremum, count, all and any
//! scans, inclusive (an exclusive extremum has no value to start from and is
//! refused as the compiler refuses it), forward or reverse, ungrouped or
//! grouped, whose term is the source element, on every device a KIR target
//! admits (Metal, CUDA, AMD). Every other scan keeps its existing body: a
//! form KIR does not lower yet (an integer product, a computed term) is
//! reported in [`KirRowUnits::not_yet`] by name; a scan KIR should lower and
//! cannot (a printing or record failure, or a device no KIR target admits) is
//! refused by name in [`KirRowUnits::refused`].

use super::kir_target::{
    KirPrinted, KirRowUnits, ModuleSink, kir_target_for, print_programs_classified, record_refusal,
};
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::DeviceCapabilities;
use radix_kir_lower::LowerError;

/// The printed KIR class programs of every scan kernel KIR lowers, for the
/// opened device. `functions` are the program's, to read each scan's term
/// helper.
///
/// # Errors
/// A scan kernel with no emitted body: the image and its emissions disagree.
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_scan_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    let mut out = KirRowUnits::default();
    let mut target = None;
    for unit in units {
        if !matches!(
            unit.plan,
            radix_kir_lower::CollectionKernelPlan::Scan { .. }
        ) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let restored = super::kir_target::restore_emission_types(&unit.entry, emission)?;
        let scoped = restored.as_ref().map(|types| context.with_types(types));
        let unit_context = scoped.as_ref().unwrap_or(context);
        let unit_types = restored.as_ref().unwrap_or(types);
        let operands = match radix_kir_lower::scan::scan_operands(
            emission,
            &unit.plan,
            functions,
            unit_context,
        ) {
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
        let elems = super::resource_elems(unit, unit_types);
        // The target is asked for once, when the first scan reaches it. A
        // device no target admits refuses the scan by name, as every other
        // KIR-owned family does: KIR owns this form on every device.
        let target = match target.get_or_insert_with(|| kir_target_for(device.0, &device.1)) {
            Ok(target) => target,
            Err(error) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    error,
                    radix_kir_lower::RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let programs = match radix_kir_lower::scan::lower_scan_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &elems,
            target,
            tier,
            determinism,
        ) {
            Ok(programs) => programs,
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
        match print_programs_classified(&programs, target, sink, None) {
            Ok(classes) => {
                out.units.insert(
                    unit.entry.clone(),
                    KirPrinted {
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

#[cfg(test)]
#[path = "kir_scan_test.rs"]
mod kir_scan_test;
