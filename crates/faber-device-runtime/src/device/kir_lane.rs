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

#[cfg(all(test, feature = "device"))]
#[path = "kir_lane_cuda_batch_test.rs"]
mod cuda_batch_tests;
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
    advisories: Vec<radix_kir_lower::lane::LaneAdvisory>,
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

/// Maximum diagnostic isolation steps (splits or single-program attributions)
/// allowed when a CUDA batch fails without clear whole-batch failure semantics.
#[cfg(feature = "device")]
const MAX_CUDA_DIAGNOSTIC_ISOLATION_STEPS: usize = 64;

/// Emit prepared GPU lane programs.
///
/// Compatible non-dry Metal lanes reuse one validated `emit_module` reply
/// (together with any compatible earlier Metal items already in `sink`) to
/// populate dispatch records, the combined library, and isolated libraries in
/// one pass. Compatible CUDA (`TargetKind::Nvptx`) runs are batched through
/// `emit --json` using `program_codec::encode_programs`, preserving per-module
/// lazy loading and sequential module indices. Single-program groups, dry
/// sinks (Metal), other targets, and incompatible target groups remain isolated.
///
/// Metadata (`units`, `reduction_tails`) is committed only for validated
/// printed results; structured batch refusals isolate per lane (or via bounded
/// bisection/attribution for CUDA) to preserve exact per-unit attribution,
/// while malformed/internal batch replies fail closed without partial publication.
fn emit_prepared_gpu_lanes(
    prepared: Vec<PreparedGpuLane<'_>>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    #[cfg(feature = "mir-metal")]
    {
        let mut metal_groups: Vec<(Target, Vec<PreparedGpuLane<'_>>)> = Vec::new();
        let mut other_lanes = Vec::new();
        for lane in prepared {
            if lane.target.kind == TargetKind::Metal {
                if let Some((_, group)) = metal_groups
                    .iter_mut()
                    .find(|(target, _)| *target == lane.target)
                {
                    group.push(lane);
                } else {
                    let target = lane.target.clone();
                    metal_groups.push((target, vec![lane]));
                }
            } else {
                other_lanes.push(lane);
            }
        }
        for (target, group) in metal_groups {
            emit_metal_lane_group(target, group, functions, context, gpu_library, sink, out)?;
        }
        emit_non_metal_gpu_lanes(other_lanes, functions, context, gpu_library, sink, out)
    }
    #[cfg(not(feature = "mir-metal"))]
    {
        emit_non_metal_gpu_lanes(prepared, functions, context, gpu_library, sink, out)
    }
}

fn emit_non_metal_gpu_lanes(
    prepared: Vec<PreparedGpuLane<'_>>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    #[cfg(feature = "device")]
    {
        emit_prepared_gpu_lanes_with_limits(
            prepared,
            functions,
            context,
            gpu_library,
            crate::device_kernels_cuda::BatchLimits::default(),
            sink,
            out,
        )
    }
    #[cfg(not(feature = "device"))]
    {
        for lane in prepared {
            emit_lane_individually(lane, functions, context, gpu_library, sink, out)?;
        }
        Ok(())
    }
}

#[cfg(feature = "device")]
fn emit_prepared_gpu_lanes_with_limits(
    prepared: Vec<PreparedGpuLane<'_>>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    gpu_library: Option<&std::path::Path>,
    limits: crate::device_kernels_cuda::BatchLimits,
    sink: &mut ModuleSink,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    let mut iter = prepared.into_iter().peekable();
    while let Some(lane) = iter.next() {
        if lane.target.kind != TargetKind::Nvptx {
            emit_lane_individually(lane, functions, context, gpu_library, sink, out)?;
            continue;
        }
        let target_id = lane.target.id.clone();
        let mut group = vec![lane];
        while iter.peek().is_some_and(|next| {
            next.target.kind == TargetKind::Nvptx && next.target.id == target_id
        }) {
            if let Some(next) = iter.next() {
                group.push(next);
            }
        }
        let mut isolation_budget = MAX_CUDA_DIAGNOSTIC_ISOLATION_STEPS;
        emit_cuda_lane_group(
            group,
            limits,
            &mut isolation_budget,
            functions,
            context,
            sink,
            out,
        )?;
    }
    Ok(())
}

#[cfg(feature = "mir-metal")]
fn emit_metal_lane_group(
    target: Target,
    group: Vec<PreparedGpuLane<'_>>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    let mut admitted = Vec::with_capacity(group.len());
    for lane in group {
        match radix_kir::printer::admit(&lane.program, &lane.target, TargetKind::Metal, "metal") {
            Ok(_) => admitted.push(lane),
            Err(error) => {
                let refusal = super::kir_target::printer_refusal(error);
                record_lane_print_failure(lane, refusal, functions, context, out)?;
            }
        }
    }
    if admitted.is_empty() {
        return Ok(());
    }
    let Some(prior_len) = sink.metal_batch_prior_len(&target) else {
        for lane in admitted {
            emit_lane_individually(lane, functions, context, gpu_library, sink, out)?;
        }
        return Ok(());
    };
    if prior_len + admitted.len() <= 1 {
        for lane in admitted {
            emit_lane_individually(lane, functions, context, gpu_library, sink, out)?;
        }
        return Ok(());
    }
    let items: Vec<(radix_kir::Program, Target)> = admitted
        .iter()
        .map(|lane| (lane.program.clone(), lane.target.clone()))
        .collect();
    match sink.emit_metal_module_batch(&target, &items) {
        Ok((module_index, dispatches)) => {
            if dispatches.len() != admitted.len() {
                return Err(format!(
                    "Metal module batch returned {} dispatch records for {} lane programs",
                    dispatches.len(),
                    admitted.len()
                ));
            }
            for (lane, dispatch) in admitted.into_iter().zip(dispatches) {
                retain_metal_candidate(out, &lane, sink, 1);
                commit_printed_lane(
                    out,
                    lane.function,
                    lane.entry,
                    lane.reduction_tail_partials,
                    vec![(dispatch, module_index)],
                );
            }
            Ok(())
        }
        Err(error) if is_batch_isolatable_refusal(&error) => {
            for lane in admitted {
                emit_lane_individually(lane, functions, context, gpu_library, sink, out)?;
            }
            Ok(())
        }
        Err(error) => Err(error.to_string()),
    }
}

#[cfg(feature = "mir-metal")]
const fn is_batch_isolatable_refusal(error: &radix_kir::printer::PrintError) -> bool {
    matches!(
        error,
        radix_kir::printer::PrintError::Refused { .. }
            | radix_kir::printer::PrintError::NotImplemented {
                class: radix_kir_lower::RefusalClass::NotYet
                    | radix_kir_lower::RefusalClass::Impossible,
                ..
            }
    )
}

// A cheap necessary condition only; the registered provider still proves the
// body, binding shapes, arithmetic, and runtime preflight before scheduling.
#[cfg(all(feature = "device", feature = "device-runtime"))]
fn eligible_metal_program(program: &radix_kir::Program, combine: bool) -> bool {
    use radix_kir::param::{Access, Param};
    use radix_kir::program::{KernelDomain, StageWork};
    use radix_kir::size::Size;
    use radix_kir::types::{ElemType, ScalarType, Type};

    if !matches!(program.target.0.as_str(), "metal" | "metal4")
        || !program.scratch.is_empty()
        || program.selection.is_some()
    {
        return false;
    }
    let [stage] = program.stages.as_slice() else {
        return false;
    };
    let StageWork::Kernel(kernel) = &stage.work else {
        return false;
    };
    if (!combine && kernel.domain != KernelDomain::Lane)
        || (combine
            && !matches!(
                kernel.domain,
                KernelDomain::Lane | KernelDomain::Cooperative
            ))
        || kernel.signature != kernel.params
        || !kernel.shared.is_empty()
        || !kernel.private.is_empty()
        || !kernel.assumptions.is_empty()
    {
        return false;
    }
    let names: Vec<_> = match kernel.params.as_slice() {
        [
            Param::Scalar {
                name: scalar,
                ty: Type::Scalar(ScalarType::I32),
            },
            Param::Buffer {
                name: table,
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::Read,
                ..
            },
            Param::Buffer {
                name: prefix,
                elem: ElemType::Value(Type::Scalar(ScalarType::U8)),
                access: Access::Read,
                ..
            },
            Param::Buffer {
                name: output,
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::Write | Access::ReadWrite,
                ..
            },
        ] if !combine => vec![scalar, table, prefix, output],
        [
            Param::Scalar {
                name: scalar,
                ty: Type::Scalar(ScalarType::I32),
            },
            Param::Buffer {
                name: input,
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::Read,
                ..
            },
            Param::Buffer {
                name: output,
                elem: ElemType::Value(Type::Scalar(ScalarType::I32)),
                access: Access::Write | Access::ReadWrite,
                ..
            },
        ] if combine => vec![scalar, input, output],
        _ => return false,
    };
    if names
        .iter()
        .enumerate()
        .any(|(i, a)| names.iter().skip(i + 1).any(|b| a == b))
    {
        return false;
    }
    let literal = |size: &Size| match size.fold() {
        Ok(Size::Literal(n)) if n > 0 => Some(n),
        _ => None,
    };
    for axis in 1..3 {
        if literal(&stage.launch.workgroup[axis]) != Some(1)
            || literal(&stage.launch.grid[axis]) != Some(1)
        {
            return false;
        }
    }
    match (
        literal(&stage.launch.workgroup[0]),
        literal(&stage.launch.grid[0]),
    ) {
        (Some(workgroup), Some(grid)) => workgroup
            .checked_mul(grid)
            .and_then(|lanes| u32::try_from(lanes).ok())
            .is_some(),
        _ => false,
    }
}

fn retain_metal_candidate(
    out: &mut KirRowUnits,
    lane: &PreparedGpuLane<'_>,
    sink: &ModuleSink,
    classes: usize,
) {
    #[cfg(all(feature = "device", feature = "device-runtime"))]
    if lane.target.kind == TargetKind::Metal
        && !lane.refusal.spanned
        && !sink.is_dry()
        && classes == 1
        && ((super::metal_schedule::enabled() || super::metal_schedule::fused_enabled())
            && eligible_metal_program(&lane.program, false)
            || super::metal_schedule::fused_enabled()
                && eligible_metal_program(&lane.program, true))
    {
        out.metal_candidates.insert(
            lane.entry.to_owned(),
            std::sync::Arc::new(lane.program.clone()),
        );
    }
    #[cfg(not(all(feature = "device", feature = "device-runtime")))]
    let _ = (out, lane, sink, classes);
}

fn emit_lane_individually(
    lane: PreparedGpuLane<'_>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    gpu_library: Option<&std::path::Path>,
    sink: &mut ModuleSink,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    let function = lane.function;
    let entry = lane.entry;
    let reduction_tail_partials = lane.reduction_tail_partials;
    let refusal = lane.refusal;
    match print_programs_classified(
        std::slice::from_ref(&lane.program),
        &lane.target,
        sink,
        gpu_library,
    ) {
        Ok(classes) => {
            retain_metal_candidate(out, &lane, sink, classes.len());
            commit_printed_lane(out, function, entry, reduction_tail_partials, classes);
            Ok(())
        }
        Err(reason) => {
            record_refusal_context(function, entry, refusal, reason, functions, context, out)
        }
    }
}

#[cfg(feature = "device")]
fn emit_cuda_lane_group(
    lanes: Vec<PreparedGpuLane<'_>>,
    limits: crate::device_kernels_cuda::BatchLimits,
    isolation_budget: &mut usize,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    sink: &mut ModuleSink,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    use crate::device_kernels_cuda::BatchError;
    if lanes.is_empty() {
        return Ok(());
    }
    let items: Vec<(radix_kir::Program, Target)> = lanes
        .iter()
        .map(|lane| (lane.program.clone(), lane.target.clone()))
        .collect();
    match sink.emit_cuda_batch(&items, limits) {
        Ok(records) => {
            for (lane, class) in lanes.into_iter().zip(records) {
                commit_printed_lane(
                    out,
                    lane.function,
                    lane.entry,
                    lane.reduction_tail_partials,
                    vec![class],
                );
            }
            Ok(())
        }
        Err(BatchError::LimitExceeded(message)) | Err(BatchError::Codec(message)) => {
            if lanes.len() == 1 {
                for lane in lanes {
                    refuse_gpu_lane(
                        lane.function,
                        lane.entry,
                        lane.refusal,
                        message.clone(),
                        radix_kir_lower::RefusalClass::NotYet,
                        functions,
                        context,
                        out,
                    )?;
                }
                return Ok(());
            }
            let mid = lanes.len() / 2;
            let mut left = lanes;
            let right = left.split_off(mid);
            emit_cuda_lane_group(
                left,
                limits,
                isolation_budget,
                functions,
                context,
                sink,
                out,
            )?;
            emit_cuda_lane_group(
                right,
                limits,
                isolation_budget,
                functions,
                context,
                sink,
                out,
            )
        }
        Err(BatchError::Capability(message)) => {
            for lane in lanes {
                refuse_gpu_lane(
                    lane.function,
                    lane.entry,
                    lane.refusal,
                    message.clone(),
                    radix_kir_lower::RefusalClass::NotYet,
                    functions,
                    context,
                    out,
                )?;
            }
            Ok(())
        }
        Err(BatchError::InvalidResponse(message)) => {
            // Malformed success responses fail closed for the entire batch
            // without retrying individual programs or publishing partial state.
            for lane in lanes {
                refuse_gpu_lane(
                    lane.function,
                    lane.entry,
                    lane.refusal,
                    message.clone(),
                    radix_kir_lower::RefusalClass::Internal,
                    functions,
                    context,
                    out,
                )?;
            }
            Ok(())
        }
        Err(BatchError::Refused { message, stderr }) => {
            if lanes.len() == 1 {
                for lane in lanes {
                    refuse_gpu_lane(
                        lane.function,
                        lane.entry,
                        lane.refusal,
                        message.clone(),
                        radix_kir_lower::RefusalClass::NotYet,
                        functions,
                        context,
                        out,
                    )?;
                }
                return Ok(());
            }
            if *isolation_budget == 0 {
                let capped = format!(
                    "diagnostic isolation budget exhausted after CUDA batch failure: {message}"
                );
                for lane in lanes {
                    refuse_gpu_lane(
                        lane.function,
                        lane.entry,
                        lane.refusal,
                        capped.clone(),
                        radix_kir_lower::RefusalClass::NotYet,
                        functions,
                        context,
                        out,
                    )?;
                }
                return Ok(());
            }
            if let Some(bad_idx) =
                crate::device_kernels_cuda::attributed_program_index(&stderr, &items)
            {
                *isolation_budget = isolation_budget.saturating_sub(1);
                let mut remaining = Vec::with_capacity(lanes.len().saturating_sub(1));
                for (idx, lane) in lanes.into_iter().enumerate() {
                    if idx == bad_idx {
                        refuse_gpu_lane(
                            lane.function,
                            lane.entry,
                            lane.refusal,
                            message.clone(),
                            radix_kir_lower::RefusalClass::NotYet,
                            functions,
                            context,
                            out,
                        )?;
                    } else {
                        remaining.push(lane);
                    }
                }
                return emit_cuda_lane_group(
                    remaining,
                    limits,
                    isolation_budget,
                    functions,
                    context,
                    sink,
                    out,
                );
            }
            *isolation_budget = isolation_budget.saturating_sub(1);
            let mid = lanes.len() / 2;
            let mut left = lanes;
            let right = left.split_off(mid);
            emit_cuda_lane_group(
                left,
                limits,
                isolation_budget,
                functions,
                context,
                sink,
                out,
            )?;
            emit_cuda_lane_group(
                right,
                limits,
                isolation_budget,
                functions,
                context,
                sink,
                out,
            )
        }
    }
}

#[cfg(feature = "mir-metal")]
fn record_lane_print_failure(
    lane: PreparedGpuLane<'_>,
    reason: super::kir_target::KirRefusal,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    record_refusal_context(
        lane.function,
        lane.entry,
        lane.refusal,
        reason,
        functions,
        context,
        out,
    )
}

fn record_refusal_context(
    function: radix_mir::MirFunctionId,
    entry: &str,
    refusal: GpuLaneRefusalContext<'_>,
    reason: super::kir_target::KirRefusal,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    if let Some(gpu_refusal) = refuse_unadmitted_gpu(
        refusal.unit,
        refusal.emission,
        functions,
        context,
        refusal.cooperative,
        refusal.spanned,
    )? {
        record_refusal(out, function, entry, &gpu_refusal, gpu_refusal.class());
    } else {
        out_not_yet(out, refusal.unit, reason.reason, reason.class);
    }
    Ok(())
}

#[cfg(feature = "device")]
#[allow(clippy::too_many_arguments)]
fn refuse_gpu_lane(
    function: radix_mir::MirFunctionId,
    entry: &str,
    refusal_ctx: GpuLaneRefusalContext<'_>,
    reason: String,
    class: radix_kir_lower::RefusalClass,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    out: &mut KirRowUnits,
) -> Result<(), String> {
    record_refusal_context(
        function,
        entry,
        refusal_ctx,
        super::kir_target::KirRefusal { reason, class },
        functions,
        context,
        out,
    )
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

/// Collect post-simplify KIR lane advisories (`I0011`, `I0012`) without requiring
/// the target's text printer binary to be installed on the host.
///
/// # Errors
/// Returns an error if a unit has no emitted body or type restoration fails.
#[allow(
    clippy::too_many_arguments,
    reason = "printer-free lane advisory lowering shares the session's bodies, types, device capabilities and span policy"
)]
pub(super) fn kir_lane_advisories(
    units: &[radix_kir_lower::KernelUnit],
    emissions: &std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: (DeviceClass, DeviceCapabilities),
    spanned: bool,
) -> Result<std::collections::BTreeMap<String, Vec<radix_kir_lower::lane::LaneAdvisory>>, String> {
    let mut out = KirRowUnits::default();
    let mut advisories = std::collections::BTreeMap::new();
    let mut target: Option<Result<Target, String>> = None;
    for unit in units {
        if let Some(lane) = lower_lane_unit_with_printer_gate(
            unit,
            emissions,
            functions,
            context,
            metadata,
            determinism,
            &device,
            spanned,
            false,
            &mut target,
            &mut out,
        )? && !lane.advisories.is_empty()
        {
            advisories.insert(lane.entry.to_owned(), lane.advisories);
        }
    }
    Ok(advisories)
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
    lower_lane_unit_with_printer_gate(
        unit,
        emissions,
        functions,
        context,
        metadata,
        determinism,
        device,
        spanned,
        true,
        target_cache,
        out,
    )
}

#[allow(
    clippy::too_many_arguments,
    reason = "single-unit lane lowering shares the session's bodies, types, target cache and refusal sink"
)]
fn lower_lane_unit_with_printer_gate<'a>(
    unit: &'a radix_kir_lower::KernelUnit,
    emissions: &'a std::collections::BTreeMap<String, radix_kir_lower::KernelEmission>,
    functions: &[radix_mir::MirFunction],
    context: &radix_mir::MirValidationContext<'_>,
    metadata: &radix_mir::device::MirDeviceFunctionMetadataMap,
    determinism: radix_kir::Determinism,
    device: &(DeviceClass, DeviceCapabilities),
    spanned: bool,
    require_printer: bool,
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
            *source_resource,
            *rank,
            *nested_workgroup,
            *group_outer_axes,
            head_axes.as_slice(),
        ),
        CollectionKernelPlan::SingleLane => (true, None, 0, None, None, no_axes),
        CollectionKernelPlan::Elementwise if sequential => (true, None, 0, None, None, no_axes),
        // Tensor-expression kernels: no lane loop, one program over the results.
        CollectionKernelPlan::Elementwise
        | CollectionKernelPlan::Transpose(_)
        | CollectionKernelPlan::Permute(_)
        | CollectionKernelPlan::TreeReduction(_)
        | CollectionKernelPlan::AxisReduction(_) => (false, Some(0), 0, None, None, no_axes),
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
        if require_printer && !printer_built(target) {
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
                radix_kir_lower::lane::LoweredLaneKernel {
                    program: lowered.program,
                    advisories: Vec::new(),
                }
            })
        } else if single {
            radix_kir_lower::lane::lower_single_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
            )
        } else if !axes.is_empty() && spanned {
            radix_kir_lower::lane::lower_spanned_lane_head_kernel_with_advisories(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
                axes,
            )
        } else if !axes.is_empty() {
            radix_kir_lower::lane::lower_lane_head_kernel_with_advisories(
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
            radix_kir_lower::lane::lower_group_prefix_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
                group_axes,
            )
        } else if spanned {
            radix_kir_lower::lane::lower_spanned_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
                kernel,
                prelaunch,
                target,
                tier,
                determinism,
                BUFFER_BINDING_ALIGNMENT_BYTES as u32,
            )
        } else {
            radix_kir_lower::lane::lower_lane_kernel_with_prelaunch_and_buffer_alignment_and_advisories(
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
            domain: source_resource,
            rank,
            nested_workgroup,
            functions,
            recoverable: &recoverable,
            checked_slots: &checked_slots,
        },
        target,
        tier,
        determinism,
    );
    let (program, advisories) = match lowered {
        Ok(lowered) => (lowered.program, lowered.advisories),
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
        advisories,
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
        domain: Some(0),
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
