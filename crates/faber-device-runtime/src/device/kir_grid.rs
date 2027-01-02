//! The whole-grid reductions whose launch KIR owns on every KIR device (design unit 7).
//!
//! A grid-reduce kernel is lowered, printed and recorded as a row kernel is
//! ([`super::kir_target`]): one class program over a partials scratch,
//! launched from its record. The scope is `f32` and `f64` sum, product, max
//! and min, integer sum, product, max and min (folded exactly in 64 bits and
//! stored to a cell of any integer width by the cell's policy), count terms mapped to integer
//! indicators and summed, and argmax and argmin of a float rank-one source stored to an integer
//! cell, whose term is the source element or a helper that computes on it
//! (a stage ahead of the fold writes the terms), stored to one constant index
//! of the output; and sum and product `per [key]` into a tensor of buckets
//! whose key is proven in range. Every other reduction keeps its existing
//! body: a form KIR does not lower yet (all, any, a term with captures or that
//! can fault, a grouped extremum, an arg reduction of a source of rank above
//! one) is reported in
//! [`KirRowUnits::not_yet`] by name; a reduction KIR should lower and cannot
//! (a printing or record failure, or a device no KIR target admits) is
//! refused by name in [`KirRowUnits::refused`].
//!
//! An empty source never reaches KIR: the dispatcher answers it from the
//! reduction identity or `coalesce` value before any launch.

use super::kir_target::{
    KirPrinted, KirRowUnits, ModuleSink, kir_target_for, print_programs_classified, record_refusal,
};
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::DeviceCapabilities;
use radix_kir_lower::grid_recipe::{GridForm, grid_form, lower_grid_kernel};
use radix_kir_lower::{
    CollectionKernelPlan, KernelEmission, KernelUnit, LowerError, RefusalClass, distributed_sum,
    lane::LaneKernel, reduce_tail::lower_reduce_tail,
};

/// The printed KIR class programs of every grid-reduce kernel KIR lowers,
/// for the opened device, using the default space-optimization memory budget.
///
/// # Errors
/// A reduction kernel with no emitted body: the image and its emissions
/// disagree.
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_grid_units(
    units: &[KernelUnit],
    emissions: &std::collections::BTreeMap<String, KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    types: &radix_types::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    kir_grid_units_with_space_opt_budget(
        units,
        emissions,
        functions,
        context,
        types,
        metadata,
        determinism,
        device,
        gpu_library,
        sink,
        &super::space_opt_dispatch::SpaceOptDeviceBudgetConfig::default(),
    )
}

/// The printed KIR class programs of every grid-reduce kernel KIR lowers,
/// for the opened device, under an explicit checked space-optimization memory budget.
///
/// # Errors
/// A reduction kernel with no emitted body: the image and its emissions
/// disagree.
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_grid_units_with_space_opt_budget(
    units: &[KernelUnit],
    emissions: &std::collections::BTreeMap<String, KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    types: &radix_types::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
    space_opt_budget: &super::space_opt_dispatch::SpaceOptDeviceBudgetConfig,
) -> Result<KirRowUnits, String> {
    let mut out = KirRowUnits::default();
    let mut target = None;
    for unit in units {
        if !matches!(
            &unit.plan,
            CollectionKernelPlan::GridReduce { .. } | CollectionKernelPlan::DistributedSum(_)
        ) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        // The legacy reduction emitter is not a transactional fallback. Check
        // before recipe analysis, which can otherwise return NotYet first.
        if matches!(device.0, DeviceClass::Backend(_))
            && let Some(error) = super::kir_lane::refuse_unadmitted_gpu(
                unit, emission, functions, context, true, false,
            )?
        {
            record_refusal(&mut out, unit.function, &unit.entry, &error, error.class());
            continue;
        }
        let restored = super::kir_target::restore_emission_types(&unit.entry, emission)?;
        let scoped = restored.as_ref().map(|types| context.with_types(types));
        let unit_context = scoped.as_ref().unwrap_or(context);
        let unit_types = restored.as_ref().unwrap_or(types);
        let form = match grid_form(emission, &unit.plan, functions, unit_context) {
            Ok(form) => form,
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
        let operands = match &form {
            GridForm::Whole(operands) | GridForm::Tail { operands, .. } => operands,
        };
        let (source_resource, rank) = match &unit.plan {
            CollectionKernelPlan::GridReduce {
                source_resource,
                rank,
                ..
            } => (*source_resource, *rank),
            CollectionKernelPlan::DistributedSum(_) => (
                Some(
                    operands
                        .source
                        .and_then(|source| distributed_sum::source_ordinal(emission, source))
                        .ok_or_else(|| {
                            format!(
                                "kernel `{}` has no storage resource for its declared sum source",
                                unit.entry
                            )
                        })?,
                ),
                operands.rank,
            ),
            _ => continue,
        };
        // A tensor of vectors is a buffer of lane cells, `width` per element.
        let elems = super::lane_resource_elems(unit, unit_types);
        // The target is asked for once, when the first reduction reaches it.
        // A device no target admits refuses the reduction by name, as every
        // other KIR-owned family does: KIR owns this form on every device.
        let target = match target.get_or_insert_with(|| kir_target_for(device.0, &device.1)) {
            Ok(target) => target,
            Err(error) => {
                record_refusal(
                    &mut out,
                    unit.function,
                    &unit.entry,
                    error,
                    RefusalClass::Impossible,
                );
                continue;
            }
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let programs = match form {
            GridForm::Whole(operands) => {
                if let Some(result) =
                    super::space_opt_dispatch::try_lower_virtual_space_opt_programs(
                        &unit.entry,
                        unit,
                        emission,
                        functions,
                        unit_context,
                        &operands,
                        &elems,
                        target,
                        tier,
                        determinism,
                        space_opt_budget,
                    )
                {
                    result
                } else {
                    lower_grid_kernel(&unit.entry, &operands, &elems, target, tier, determinism)
                }
            }
            GridForm::Tail { operands, at, .. } => {
                let (recoverable, checked_slots) =
                    super::kir_lane::fault_slots(unit, emission, unit_context);
                lower_reduce_tail(
                    &LaneKernel {
                        name: &unit.entry,
                        function: &emission.function,
                        signature: &emission.signature,
                        context: unit_context,
                        domain: source_resource,
                        rank,
                        nested_workgroup: None,
                        functions,
                        recoverable: &recoverable,
                        checked_slots: &checked_slots,
                    },
                    &operands,
                    at,
                    &elems,
                    target,
                    tier,
                    determinism,
                )
            }
        };
        let programs = match programs {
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
        match print_programs_classified(&programs, target, sink, gpu_library) {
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
