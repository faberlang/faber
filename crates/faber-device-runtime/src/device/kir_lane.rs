//! User lane kernels (`for … thread lane`) and single-lane kernels (no lane loop, one
//! sequential call) whose launch KIR owns on Metal,
//! CUDA and AMD: lowered by `radix_kir_lower::lane` from the kernel's emitted
//! MIR body, printed by the Metal, PTX or LLVM (AMDGCN) KIR printer and
//! launched from the program's own launch (design unit 9b). The workgroup the
//! printed kernel declares (the AMD flat work-group size, the PTX `maxntid`)
//! and the one the launcher uses are the same launch of the same program.
//!
//! The tensor-expression kernels (the planner's elementwise, transpose, tree-reduction and
//! axis-reduction plans) take the same route through `radix_kir_lower::lane::lower_tensor_kernel`.
//! An elementwise unit whose body has more than one block is a sequential scalar kernel instead
//! (one scalar output cell): the one-lane body route lowers it, as it lowers a single-lane unit.
//!
//! A spanned launch (a logical device over several partitions) lowers each lane
//! grid with the partition's lane window as a stated `Range` parameter
//! ([`radix_kir_lower::lane::lower_spanned_lane_kernel`]): the program states
//! whether its lanes split over the partitions or run on the first one, a single
//! lane kernel states that it runs whole on every partition, and the tensor
//! expressions state that they run on the first partition.
//!
//! A lane kernel in a form KIR does not lower or print yet, or on a target whose
//! printer is not built, is listed in [`KirRowUnits::not_yet`] by its entry and
//! the form; nothing falls back to another emitter after a KIR launch is chosen.

use super::KirRowUnits;
use super::kir_target::{
    KirPrinted, ModuleSink, kir_target_for, print_programs_classified, printer_built,
    record_refusal, record_refusal_class,
};
use radix_device_core::{
    backend::DeviceClass, discovery::DeviceCapabilities, runtime::BUFFER_BINDING_ALIGNMENT_BYTES,
};
use radix_kir::{Target, TargetKind};
pub use radix_kir_lower::profile::fault_slots;

#[cfg(all(test, feature = "mir-metal"))]
#[path = "kir_lane_prepare_test.rs"]
mod prepare_tests;
#[cfg(all(test, feature = "mir-metal"))]
#[path = "kir_lane_refusal_test.rs"]
mod refusal_tests;

/// Context retained to evaluate the GPU publication-boundary refusal when
/// emission rejects an already-lowered lane program.
#[derive(Clone, Copy)]
pub(super) struct GpuLaneRefusalContext<'a> {
    pub(super) unit: &'a radix_kir_lower::KernelUnit,
    pub(super) emission: &'a radix_kir_lower::KernelEmission,
    pub(super) cooperative: bool,
    pub(super) spanned: bool,
}

/// A lowered GPU lane kernel program ready for backend emission.
///
/// Retains owning unit identity, target, reduction-tail provenance, and
/// refusal attribution so emission commits metadata only for validated
/// results and preserves exact per-unit refusal attribution.
pub(super) struct PreparedGpuLane<'a> {
    pub(super) function: radix_mir::MirFunctionId,
    pub(super) entry: &'a str,
    pub(super) target: Target,
    pub(super) program: radix_kir::Program,
    pub(super) reduction_tail_partials: Option<u64>,
    pub(super) refusal: GpuLaneRefusalContext<'a>,
}

struct LoweredLane<'a> {
    function: radix_mir::MirFunctionId,
    entry: &'a str,
    emission: &'a radix_kir_lower::KernelEmission,
    target: Target,
    program: radix_kir::Program,
    reduction_tail_partials: Option<u64>,
    cooperative: bool,
}

/// The printed KIR programs of every user lane kernel for the opened device.
///
/// On GPU devices, lowering and preparation finish for every unit in stable
/// order before any lane program is emitted through `sink`.
///
/// `spanned` is whether the image is the spanned (partitioned) one: its lane
/// grids take the partition's lane window as a stated launch parameter.
///
/// # Errors
/// A lane kernel with no emitted body: the image and its emissions disagree.
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub fn kir_lane_units(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    spanned: bool,
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
) -> Result<KirRowUnits, String> {
    if is_gpu_class(device.0) {
        let (prepared, mut out) = prepare_gpu_lane_units(
            units,
            emissions,
            functions,
            context,
            metadata,
            determinism,
            device,
            spanned,
        )?;
        emit_prepared_gpu_lanes(prepared, functions, context, gpu_library, sink, &mut out)?;
        return Ok(out);
    }
    let mut out = KirRowUnits::default();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        let Some(lane) = lower_lane_unit(
            unit,
            emissions,
            functions,
            context,
            metadata,
            determinism,
            &device,
            spanned,
            &mut target,
            &mut out,
        )?
        else {
            continue;
        };
        match print_programs_classified(&[lane.program], &lane.target, sink, gpu_library) {
            Ok(classes) => {
                commit_printed_lane(
                    &mut out,
                    lane.function,
                    lane.entry,
                    lane.reduction_tail_partials,
                    classes,
                );
            }
            Err(reason) => {
                out_not_yet(&mut out, unit, reason.reason, reason.class);
            }
        }
    }
    Ok(out)
}

/// Prepare and collect all accepted GPU lane programs in stable unit order
/// without touching a module sink or invoking any backend emitter.
///
/// Lowering-phase refusals and `not_yet` entries are recorded directly in the
/// returned [`KirRowUnits`].
///
/// # Errors
/// A lane kernel with no emitted body: the image and its emissions disagree.
#[allow(
    clippy::too_many_arguments,
    reason = "the program's units, bodies, types and settings, and the opened device"
)]
pub(super) fn prepare_gpu_lane_units<'a>(
    units: &'a [radix_kir_lower::KernelUnit],
    emissions: &'a std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    spanned: bool,
) -> Result<(Vec<PreparedGpuLane<'a>>, KirRowUnits), String> {
    let mut out = KirRowUnits::default();
    let mut prepared = Vec::new();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        let Some(lane) = lower_lane_unit(
            unit,
            emissions,
            functions,
            context,
            metadata,
            determinism,
            &device,
            spanned,
            &mut target,
            &mut out,
        )?
        else {
            continue;
        };
        prepared.push(PreparedGpuLane {
            function: lane.function,
            entry: lane.entry,
            target: lane.target,
            program: lane.program,
            reduction_tail_partials: lane.reduction_tail_partials,
            refusal: GpuLaneRefusalContext {
                unit,
                emission: lane.emission,
                cooperative: lane.cooperative,
                spanned,
            },
        });
    }
    Ok((prepared, out))
}

/// Emit prepared GPU lane programs through the existing individual printer.
///
/// Metadata (`units`, `reduction_tails`) is committed only for validated
/// printed results; print-phase refusals retain exact per-unit attribution.
fn emit_prepared_gpu_lanes(
    prepared: Vec<PreparedGpuLane<'_>>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    for lane in prepared {
        match print_programs_classified(&[lane.program], &lane.target, sink, gpu_library) {
            Ok(classes) => {
                commit_printed_lane(
                    out,
                    lane.function,
                    lane.entry,
                    lane.reduction_tail_partials,
                    classes,
                );
            }
            Err(reason) => {
                if let Some(refusal) = refuse_unadmitted_gpu(
                    lane.refusal.unit,
                    lane.refusal.emission,
                    functions,
                    context,
                    lane.refusal.cooperative,
                    lane.refusal.spanned,
                )? {
                    record_refusal(out, lane.function, lane.entry, &refusal, refusal.class());
                } else {
                    out_not_yet(out, lane.refusal.unit, reason.reason, reason.class);
                }
            }
        }
    }
    Ok(())
}

fn commit_printed_lane(
    out: &mut KirRowUnits,
    function: radix_mir::MirFunctionId,
    entry: &str,
    reduction_tail_partials: Option<u64>,
    classes: Vec<(radix_kir::DispatchRecord, usize)>,
) {
    if let Some(partials) = reduction_tail_partials {
        out.reduction_tails.insert(entry.to_owned(), partials);
    }
    out.units
        .insert(entry.to_owned(), KirPrinted { function, classes });
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-unit lane lowering shares the session's bodies, types, target cache and refusal sink"
)]
fn lower_lane_unit<'a>(
    unit: &'a radix_kir_lower::KernelUnit,
    emissions: &'a std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: &(DeviceClass, DeviceCapabilities),
    spanned: bool,
    target_cache: &mut Option<Result<Target, String>>,
    out: &mut KirRowUnits,
) -> Result<Option<LoweredLane<'a>>, String> {
    use radix_kir_lower::CollectionKernelPlan;
    let emission = emissions
        .get(&unit.entry)
        .ok_or_else(|| format!("kernel `{}` has no emitted body", unit.entry))?;
    // An elementwise unit whose body has more than one block is a
    // sequential scalar kernel when its only output is one scalar cell: the
    // tensor route lowers exactly one block, so the one-lane body route
    // takes it. Any other elementwise form keeps the tensor route.
    let sequential = matches!(unit.plan, CollectionKernelPlan::Elementwise)
        && !radix_kir_lower::lane::is_straight_line_tensor_body(&emission.function)
        && radix_kir_lower::lane::is_single_scalar_output(&emission.signature);
    // A single-lane kernel (no `thread lane` loop) is a one-lane program over the
    // same body lowering; it has no domain.
    let no_axes: &[radix_kir_lower::kernel_plan::LaneGridAxis] = &[];
    let (single, source_resource, rank, nested_workgroup, group, axes) = match &unit.plan {
        CollectionKernelPlan::LaneGrid {
            source_resource,
            rank,
            nested_workgroup,
            group_outer_axes,
            head_axes,
        } => (
            false,
            source_resource,
            rank,
            *nested_workgroup,
            *group_outer_axes,
            head_axes.as_slice(),
        ),
        CollectionKernelPlan::SingleLane => (true, &0, &0, None, None, no_axes),
        CollectionKernelPlan::Elementwise if sequential => (true, &0, &0, None, None, no_axes),
        // Tensor-expression kernels: no lane loop, one program over the results.
        CollectionKernelPlan::Elementwise
        | CollectionKernelPlan::Transpose(_)
        | CollectionKernelPlan::Permute(_)
        | CollectionKernelPlan::TreeReduction(_)
        | CollectionKernelPlan::AxisReduction(_) => (false, &0, &0, None, None, no_axes),
        _ => return Ok(None),
    };
    let target = match target_cache
        .get_or_insert_with(|| kir_target_for(device.0, &device.1).map_err(|r| r.to_string()))
    {
        Ok(target)
            if matches!(
                target.kind,
                TargetKind::Metal
                    | TargetKind::Nvptx
                    | TargetKind::Amdgcn(_)
                    | TargetKind::Cranelift
            ) =>
        {
            target
        }
        Ok(target) => {
            out_not_yet(
                out,
                unit,
                format!(
                    "a lane kernel on `{}` (lane kernels run through KIR on Metal, \
                     NVPTX, AMDGCN and the CPU, with their printer built)",
                    target.id
                ),
                radix_kir_lower::RefusalClass::NotYet,
            );
            return Ok(None);
        }
        Err(reason) => {
            // An unavailable KIR target must not turn a correctness refusal
            // into permission to execute a speculative legacy body.
            let refusal = if !single && matches!(device.0, DeviceClass::Backend(_)) {
                refuse_unadmitted_gpu(
                    unit,
                    emission,
                    functions,
                    context,
                    nested_workgroup.is_some()
                        || group.is_some()
                        || !matches!(unit.plan, CollectionKernelPlan::LaneGrid { .. }),
                    spanned,
                )?
            } else {
                None
            };
            if let Some(error) = refusal {
                record_refusal(out, unit.function, &unit.entry, &error, error.class());
            } else {
                out_not_yet(
                    out,
                    unit,
                    reason.clone(),
                    radix_kir_lower::RefusalClass::NotYet,
                );
            }
            return Ok(None);
        }
    };
    let tier = metadata
        .get(&unit.function)
        .map_or(radix_kir::KernelTier::Default, |row| row.tier);
    let prelaunch = metadata
        .get(&unit.function)
        .and_then(|row| row.prelaunch)
        .and_then(|id| functions.iter().find(|function| function.id == id));
    let tensor = match &unit.plan {
        CollectionKernelPlan::Elementwise => !sequential,
        CollectionKernelPlan::Transpose(_)
        | CollectionKernelPlan::Permute(_)
        | CollectionKernelPlan::TreeReduction(_)
        | CollectionKernelPlan::AxisReduction(_) => true,
        _ => false,
    };
    let cooperative = nested_workgroup.is_some() || group.is_some() || tensor;
    let mut reduction_tail_partials = None;
    // DeviceSession requires aligned buffer bindings for every launch.
    let mut lower = |kernel: &radix_kir_lower::lane::LaneKernel<'_>, target, tier, determinism| {
        if cooperative {
            radix_kir_lower::lane::refuse_recoverable_cooperative_gpu(kernel, target)?;
        }
        if spanned && !single && !tensor {
            radix_kir_lower::lane::refuse_recoverable_spanned_gpu(kernel, target)?;
        }
        if !single
            && !tensor
            && !spanned
            && nested_workgroup.is_none()
            && group.is_none()
            && !axes.is_empty()
        {
            radix_kir_lower::lane::refuse_recoverable_lane_gpu(kernel, target)?;
        }
        // The correctness refusals above must win even if the target's KIR
        // printer is unavailable: the legacy emitter is not transactional.
        if !printer_built(target) {
            return Err(radix_kir_lower::LowerError::Unsupported {
                form: format!("a lane kernel on `{}` without its KIR printer", target.id),
                class: radix_kir_lower::RefusalClass::NotYet,
            });
        }
        if tensor {
            let lower_tensor = if spanned {
                radix_kir_lower::lane::lower_spanned_tensor_kernel_with_provenance
            } else {
                radix_kir_lower::lane::lower_tensor_kernel_with_provenance
            };
            lower_tensor(kernel, prelaunch, &unit.plan, target, tier, determinism).map(|lowered| {
                reduction_tail_partials = lowered.reduction_tail_partials;
                lowered.program
            })
        } else if single {
            radix_kir_lower::lane::lower_single_lane_kernel_with_prelaunch_and_buffer_alignment(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
            )
        } else if !axes.is_empty() && spanned {
            radix_kir_lower::lane::lower_spanned_lane_head_kernel(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
                axes,
            )
        } else if !axes.is_empty() {
            radix_kir_lower::lane::lower_lane_head_kernel(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
                axes,
            )
        } else if group.is_some() && spanned {
            Err(radix_kir_lower::LowerError::Unsupported {
                form: "spanned thread group".into(),
                class: radix_kir_lower::RefusalClass::NotYet,
            })
        } else if let Some(group_axes) = group {
            radix_kir_lower::lane::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
                group_axes,
            )
        } else if spanned {
            radix_kir_lower::lane::lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
            )
        } else {
            radix_kir_lower::lane::lower_lane_kernel_with_prelaunch_and_buffer_alignment(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
            )
        }
    };
    let restored = super::kir_target::restore_emission_types(&unit.entry, emission)?;
    let scoped = restored.as_ref().map(|types| context.with_types(types));
    let unit_context = scoped.as_ref().unwrap_or(context);
    let (recoverable, checked_slots) = fault_slots(unit, emission, unit_context);
    let lowered = lower(
        &radix_kir_lower::lane::LaneKernel {
            name: &unit.entry,
            function: &emission.function,
            signature: &emission.signature,
            context: unit_context,
            domain: *source_resource,
            rank: *rank,
            nested_workgroup,
            functions,
            recoverable: &recoverable,
            checked_slots: &checked_slots,
        },
        target,
        tier,
        determinism,
    );
    let program = match lowered {
        Ok(program) => program,
        Err(error) => {
            // This refusal is a correctness boundary, not an invitation to
            // run an older emitter which also publishes speculative writes.
            if matches!(&error, radix_kir_lower::LowerError::NotYet { recipe }
                if *recipe == radix_kir_lower::lane::RECOVERABLE_COOPERATIVE_RECIPE
                    || *recipe == radix_kir_lower::lane::RECOVERABLE_SPANNED_RECIPE
                    || *recipe == radix_kir_lower::lane::RECOVERABLE_LANE_RECIPE)
            {
                record_refusal(out, unit.function, &unit.entry, &error, error.class());
            } else if is_gpu_class(device.0) {
                if let Some(refusal) =
                    refuse_unadmitted_gpu(unit, emission, functions, context, cooperative, spanned)?
                {
                    record_refusal(out, unit.function, &unit.entry, &refusal, refusal.class());
                } else {
                    out_not_yet(out, unit, error.to_string(), error.class());
                }
            } else {
                out_not_yet(out, unit, error.to_string(), error.class());
            }
            return Ok(None);
        }
    };
    // The CPU session binds a stage from the call's resources: each parameter must name one
    // of the unit's resources, in the cell the dispatcher binds.
    #[cfg(feature = "mir-clif")]
    if target.kind == TargetKind::Cranelift
        && let Err(reason) = super::cpu_kir_lane::check_bindings(
            unit,
            &emission.signature,
            &program,
            unit_context.types.as_table(),
        )
    {
        out_not_yet(out, unit, reason, radix_kir_lower::RefusalClass::NotYet);
        return Ok(None);
    }
    Ok(Some(LoweredLane {
        function: unit.function,
        entry: &unit.entry,
        emission,
        target: target.clone(),
        program,
        reduction_tail_partials,
        cooperative,
    }))
}

pub(super) fn is_gpu_class(device: DeviceClass) -> bool {
    matches!(device, DeviceClass::Backend(_))
}

/// Apply the publication refusal when target admission or recipe selection
/// cannot establish a safe GPU publication boundary.
pub(super) fn refuse_unadmitted_gpu(
    unit: &radix_kir_lower::KernelUnit,
    emission: &radix_kir_lower::KernelEmission,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    cooperative: bool,
    spanned: bool,
) -> Result<Option<radix_kir_lower::LowerError>, String> {
    // A recoverable throw or checked conversion requires an error channel.
    // Avoid touching synthetic type snapshots for the common nonthrowing case.
    if emission.function.error_ty.is_none()
        || !emission.signature.resources().any(|resource| {
            resource.kind == radix_mir::MirKernelResourceKind::StorageBuffer
                && resource.access != radix_mir::MirKernelResourceAccess::Read
        })
    {
        return Ok(None);
    }
    let restored = super::kir_target::restore_emission_types(&unit.entry, emission)?;
    let scoped = restored.as_ref().map(|types| context.with_types(types));
    let context = scoped.as_ref().unwrap_or(context);
    let (recoverable, checked_slots) = fault_slots(unit, emission, context);
    let kernel = radix_kir_lower::lane::LaneKernel {
        name: &unit.entry,
        function: &emission.function,
        signature: &emission.signature,
        context,
        domain: 0,
        rank: 0,
        nested_workgroup: None,
        functions,
        recoverable: &recoverable,
        checked_slots: &checked_slots,
    };
    // Only the target kind is consulted by these eligibility checks.
    let target = Target::metal();
    let result = if cooperative {
        radix_kir_lower::lane::refuse_recoverable_cooperative_gpu(&kernel, &target)
    } else if spanned {
        radix_kir_lower::lane::refuse_recoverable_spanned_gpu(&kernel, &target)
    } else {
        radix_kir_lower::lane::refuse_recoverable_lane_gpu(&kernel, &target)
    };
    Ok(result.err())
}

/// List `unit` as keeping its emitted body, with the form that stayed.
/// The class affects error reporting if the image has no old body, not fallback eligibility.
fn out_not_yet(
    out: &mut KirRowUnits,
    unit: &radix_kir_lower::KernelUnit,
    reason: String,
    class: radix_kir_lower::RefusalClass,
) {
    out.not_yet.push((
        unit.entry.clone(),
        reason,
        super::kir_target::device_refusal_class(class),
    ));
    record_refusal_class(out, unit.function, class);
}
