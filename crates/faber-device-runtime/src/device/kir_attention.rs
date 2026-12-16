//! Fused attention through KIR on the product path: the printed class
//! program of every fused attention kernel for the opened device, its class
//! records for the device section, and the static span it states.
//!
//! This is the attention counterpart of [`super::kir_target`]'s row kernels
//! and shares its printing and installation: a kernel in the fused form
//! (`radix_kir_lower::attention_operands`) is lowered to one KIR program per
//! target, printed, recorded and installed under its entry, and the
//! dispatcher launches exactly that program's launch. A kernel in another
//! batched-attention form (the projections, the score matrix, the causal
//! softmax over a score tile, the unfused context, or an attention call inside
//! a larger body) is reported in [`KirRowUnits::not_yet`] by name and keeps its
//! existing body.
//!
//! WHY: checked `.attention<via causal>(k, v, scale)` calls use this fused
//! path rather than reconstructing attention from separate tensor operations.
//! The source form accepts runtime scale and cached cursor scalar parameters;
//! full policy is reserved until a non-causal kernel exists.
//! Other attention forms remain explicitly refused rather than miscompiled.

use super::kir_target::{
    AttentionShapes, KirPrinted, KirRowUnits, ModuleSink, kir_target_for,
    print_programs_classified, printer_built, record_refusal, resource_elems,
    restore_emission_types, wire_class_list,
};
use super::span_plan::StaticSpan;
use radix_device_core::backend::DeviceClass;
use radix_device_core::discovery::DeviceCapabilities;
use radix_kir::Target;
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::LowerError;

/// Whether a unit is a batched-attention kernel (whatever its form).
fn is_attention(plan: &CollectionKernelPlan) -> bool {
    matches!(plan, CollectionKernelPlan::BatchedAttention(_))
}

/// The printed KIR class program of every fused attention kernel for the
/// opened device.
///
/// The target is selected when the first fused kernel lowers, as for row
/// kernels. A kernel KIR cannot launch is refused by name in
/// [`KirRowUnits::refused`]; one in a form KIR does not lower is listed in
/// [`KirRowUnits::not_yet`].
///
/// # Errors
/// A fused attention kernel with no emitted body: the image and its emissions
/// disagree.
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_attention_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        if !is_attention(&unit.plan) {
            continue;
        }
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
        let operands =
            match radix_kir_lower::attention_operands::attention_operands(emission, &unit.plan) {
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
        let target = match target
            .get_or_insert_with(|| kir_target_for(device.0, &device.1).map_err(|r| r.to_string()))
        {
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
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let printed = radix_kir_lower::attention_operands::lower_attention_kernel(
            &unit.entry,
            &unit.plan,
            &operands,
            &resource_elems(unit, unit_types),
            target,
            tier,
            determinism,
        )
        .map_err(|error| super::kir_target::KirRefusal {
            reason: error.to_string(),
            class: error.class(),
        })
        .and_then(|classes| print_programs_classified(&classes, target, sink, gpu_library));
        match printed {
            Ok(classes) => {
                if let CollectionKernelPlan::BatchedAttention(plan) = &unit.plan {
                    out.attention_shapes.insert(
                        unit.entry.clone(),
                        AttentionShapes {
                            q: operands.q,
                            k: operands.k,
                            v: operands.v,
                            cursor: operands.cursor,
                            out: operands.out,
                            kv_heads: plan.kv_heads,
                            q_per_kv: plan.q_per_kv,
                            head_dim: plan.head_dim,
                        },
                    );
                }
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

/// The class records of every fused attention kernel KIR can launch, for
/// every target whose printer is built, as the device section carries them
/// (see [`super::row_wire_records`]).
///
/// # Errors
/// A printer or record failure, or a class list that is not a checked list
/// (a builder or printer defect).
pub fn attention_wire_records(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
) -> Result<Vec<radix_mir_fmir::schema::WireKirKernel>, String> {
    let targets = [
        Target::metal(),
        Target::nvptx_sm80(),
        Target::amdgcn_gfx942(),
    ];
    let mut out = Vec::new();
    for unit in units {
        if !is_attention(&unit.plan) {
            continue;
        }
        let Some(emission) = emissions.get(&unit.entry) else {
            continue;
        };
        let Ok(operands) =
            radix_kir_lower::attention_operands::attention_operands(emission, &unit.plan)
        else {
            continue;
        };
        let tier = metadata
            .get(&unit.function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier);
        let restored = restore_emission_types(&unit.entry, emission)?;
        let unit_types = restored.as_ref().unwrap_or(types);
        let elems = resource_elems(unit, unit_types);
        let mut lists = Vec::new();
        for target in targets.iter().filter(|target| printer_built(target)) {
            let Ok(programs) = radix_kir_lower::attention_operands::lower_attention_kernel(
                &unit.entry,
                &unit.plan,
                &operands,
                &elems,
                target,
                tier,
                radix_kir::Determinism::Bounded,
            ) else {
                continue;
            };
            if let Some(list) = wire_class_list(&programs, target, &unit.entry)? {
                lists.push(list);
            }
        }
        if lists.is_empty() {
            continue;
        }
        lists.sort_by(|a, b| a.classes[0].target.cmp(&b.classes[0].target));
        out.push(radix_mir_fmir::schema::WireKirKernel {
            entry: unit.entry.clone(),
            function: unit.function.0,
            targets: lists,
        });
    }
    Ok(out)
}

/// The static span of a fused attention kernel whose launch KIR owns, read
/// from what its class program states. `None` when KIR does not launch this
/// kernel (not fused attention, or a lowering it refuses): the planner's
/// recipe rules apply to it.
pub(super) fn attention_static_span(
    unit: &radix_kir_lower::KernelUnit,
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    types: &radix::module::semantic::TypeTable,
    tier: radix_kir::KernelTier,
) -> Option<StaticSpan> {
    let emission = emissions.get(&unit.entry)?;
    let operands =
        radix_kir_lower::attention_operands::attention_operands(emission, &unit.plan).ok()?;
    let restored = restore_emission_types(&unit.entry, emission).ok()?;
    let unit_types = restored.as_ref().unwrap_or(types);
    let classes = radix_kir_lower::attention_operands::lower_attention_kernel(
        &unit.entry,
        &unit.plan,
        &operands,
        &resource_elems(unit, unit_types),
        &Target::metal(),
        tier,
        radix_kir::Determinism::Bounded,
    )
    .ok()?;
    Some(super::kir_target::static_span_of_stages(
        classes
            .iter()
            .flat_map(|class| &class.stages)
            .map(|stage| &stage.span),
    ))
}
