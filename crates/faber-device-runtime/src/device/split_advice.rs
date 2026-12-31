//! Static device serialization advice, placement tables, and synchronization audit rows.
//!
//! `package::cmd` supplies a coherently lowered package: validated MIR, its matching type and
//! symbol arenas, companion relations, and device metadata. `image` constructs the selected
//! backend's declarations and reflection. This module combines them with `span_plan`'s shared
//! split/replica/fallback policy to return report rows; it does not select a runtime device,
//! bind call arguments, or prove that an image declaration can execute.
//!
//! CPU advice inspects the lane engine's whole-call classification. GPU advice inspects the same
//! KIR launch image the run route builds, without launching it or invoking an external compiler.
//! No device session is opened. Whole-image construction failures return diagnostic batches.
//! Builder omissions and KIR lane selection refusals become `NotPlaced` advice. Declarations
//! retained in the image's separate refused-function table are not checked here.
//!
//! CUDA synchronization audits and placement tables require more than one partition. Their
//! planner admits all slab roles to expose potential layouts, unlike the dispatcher's policy
//! of admitting only implemented launch forms. Shapes come from concrete resource versions or
//! signature types, not call bindings. Host buffer aliases and adjacent calls come from limited
//! MIR scans, not a control-flow-sensitive alias/effect analysis; all identities must belong to
//! the same program and arenas. Neither a potential slab nor absence of advice proves that the
//! dispatcher can execute a call without synchronization.
//!
//! Advice is sorted by source name; audit rows and placement lines are also deduplicated.
//! Diagnostic constructors return informational `INFO001` data without printing or exiting.
//! `package::cmd` owns aggregation, rendering, file labels, and failure status. The companion
//! `session_dispatch` path binds actual shapes and uses `span_plan` for runtime declarations.

use super::image::{DeviceImageBackend, device_image_for_lowered};
use super::span_plan::{
    AuditCall, Avoidable, ChosenLayout, Extent, PlacementKernel, PlacementLimits, PlacementPlan,
    Role, SlabRole, StaticSpan, Verdict, fusable_with_previous, output_gather_for_next_reader,
    static_span,
};
use radix_device_core::runtime::{InlineWord, SpanFallback};
#[cfg(test)]
use radix_diagnostics::Severity;
use radix_diagnostics::{Diagnostic, DiagnosticPhase};
use radix_kir_lower::host_partition::callee_function_ids;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_kir_lower::{
    device_program::{BufferId, KernelUnit},
    recipes::{Recipe, recipe_of},
};
use radix_lexer::Symbol;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::device::MirDeviceUnitView;
use radix_mir::{
    MirBlock, MirBlockId, MirCallee, MirFunctionId, MirKernelSignature, MirOperand, MirPlace,
    MirPlaceBase, MirStatementKind, MirTerminatorKind,
};
use radix_types::{IndexExpr, IndexId, RuntimeExtentId};
use radix_types::{Type, TypeTable};
use std::collections::{BTreeMap, BTreeSet};

/// Image/classification policy for `faber check --device`, not an opened device handle.
///
/// Selecting a policy does not establish backend availability or the presence of physical hardware.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdviceDevice {
    /// CPU lane-engine image, including recipes executed as sequential whole calls.
    Cpu,
    /// Metal image, with range inputs enabled when more than one partition is requested.
    Metal,
    /// CUDA launch image, with the partition's lane window stated when spanned.
    Cuda,
    /// AMD launch image. Single device only: a partition count above one is refused before
    /// advice is built.
    Amd,
}

impl AdviceDevice {
    /// Stable lowercase device label used in diagnostic arguments and refusal prose.
    const fn spelling(self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            Self::Metal => "metal",
            Self::Cuda => "cuda",
            Self::Amd => "amd",
        }
    }
}

/// A reason to report a kernel rather than silently presenting it as fully parallel.
///
/// Rows include uncertainty (`SplitDependsOnShapes`) and refusal (`NotPlaced`), not only kernels
/// known to execute sequentially. GPU recipes not checked under an unspanned policy have no
/// row either, so missing advice is not a blanket claim of parallel execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Serialized {
    /// Its plan runs one lane.
    SingleLane,
    /// GPU span classification selects the first partition, with the carried fallback reason.
    /// This is a static prediction, not an observed dispatch.
    NotSplit(SpanFallback),
    /// Splitting needs bound shape or row-selector facts unavailable in this report.
    SplitDependsOnShapes,
    /// The image builder omitted the kernel; the string is its explanatory refusal text.
    NotPlaced(String),
    /// A runtime fault check survived simplification inside a loop body.
    SurvivingLoopFault(radix_kir_lower::lane::LoopFaultKind),
    /// A counted-loop unit-stride walk over a scalar buffer stayed scalar.
    DeclinedUnitStrideVectorization {
        /// Source buffer parameter name (or KIR buffer parameter fallback).
        buffer: String,
        /// Specific reason vector load widening was declined.
        reason: radix_kir_lower::lane::VectorizeDeclineReason,
    },
}

impl Serialized {
    /// Central registry diagnostic ID for this serialization case.
    const fn diagnostic_id(&self) -> radix_diagnostics::DiagnosticId {
        use radix_diagnostics::DiagnosticId;
        match self {
            Self::SingleLane => DiagnosticId::SingleLane,
            Self::NotSplit(_) => DiagnosticId::NotSplit,
            Self::SplitDependsOnShapes => DiagnosticId::SplitDependsOnShapes,
            Self::NotPlaced(_) => DiagnosticId::NotPlaced,
            Self::SurvivingLoopFault(_) => DiagnosticId::SurvivingLoopFault,
            Self::DeclinedUnitStrideVectorization { .. } => {
                DiagnosticId::DeclinedUnitStrideVectorization
            }
        }
    }
}

/// One source kernel's serialization, shape uncertainty, or image-placement refusal.
///
/// These are report data only; constructing a row does not change image admission or execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelAdvice {
    /// Source name, or a decimal program-local function ID when no name can be recovered.
    pub kernel: String,
    /// The image's launch entry symbol (the name runtime stats use), or `None` for an omission.
    /// A retained symbol alone does not prove the dispatcher admits the function's full sequence.
    pub entry: Option<String>,
    /// Why the caller should surface this row; absence of an entry alone does not encode it.
    pub serialized: Serialized,
}

/// Map an advice device policy and spanning flag onto the matching image backend.
const fn image_backend(device: AdviceDevice, spanned: bool) -> DeviceImageBackend {
    match device {
        AdviceDevice::Cpu => DeviceImageBackend::Cpu,
        AdviceDevice::Metal if spanned => DeviceImageBackend::MetalSpanned,
        AdviceDevice::Metal => DeviceImageBackend::Metal,
        AdviceDevice::Cuda if spanned => DeviceImageBackend::CudaSpanned,
        AdviceDevice::Cuda => DeviceImageBackend::Cuda,
        // AMD spanning is not built; the command layer refuses `--partitions` above one.
        AdviceDevice::Amd => DeviceImageBackend::Amd,
    }
}

/// Build serialization/refusal advice sorted by source kernel name.
///
/// `lowered` must retain its matching validation context, interner, and device metadata.
/// `partitions > 1` selects a spanned GPU image; smaller values select the unspanned policy and
/// are not rejected here. The CPU policy uses the whole-call classification regardless of count.
/// Single-lane recipes are reported before checking either CPU whole-call or GPU span behavior.
///
/// Kernels not selected by these rules produce no row: besides parallel cases, this includes
/// nonsingle-lane GPU recipes under an unspanned policy. A CPU classification other than
/// `Some(true)` is likewise not reported as a whole call. One source function decomposed into
/// several image units may produce several rows; sorting is stable and does not deduplicate.
/// Omitted functions and refused KIR lane units produce `NotPlaced` rows with no entry.
/// Post-simplify KIR loop-fault and vectorization advisories (`I0011`, `I0012`) are collected
/// separately by [`lane_advisories`] so this serialization/refusal contract remains unchanged.
/// The separate `image.refused` table is not consulted, so a retained unit must not be interpreted
/// as admission of the full call.
/// Image construction uses the run route's fusion choice; no module is compiled or launched. The
/// lowered input is borrowed unchanged.
///
/// # Errors
/// Returns the image builder's diagnostic batch when the admitted kernels cannot form one image.
/// Individual omissions that the builder can isolate are advice, not an error from this function.
pub fn split_advice<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    device: AdviceDevice,
    partitions: u32,
) -> Result<Vec<KernelAdvice>, Vec<Diagnostic>> {
    let lowered = lowered.into();
    let spanned = partitions > 1;
    let backend = image_backend(device, spanned);
    // Match the run route's image construction: the advice reads the same KIR launch image, so
    // its facts describe what the selected route will actually build.
    let (image, omitted, _) = device_image_for_lowered(lowered, backend, None)?;
    let mut advice: Vec<KernelAdvice> = omitted
        .into_iter()
        .map(|(function, reason)| KernelAdvice {
            kernel: kernel_name(lowered, function),
            entry: None,
            serialized: Serialized::NotPlaced(reason),
        })
        .collect();
    // A spanned Metal or CUDA launch goes only through KIR and binds no emitter lane range: each
    // kernel splits (or not) as its class programs state.
    let kir_stated = spanned
        .then(|| match device {
            AdviceDevice::Metal => Some(radix_kir::Target::metal()),
            AdviceDevice::Cuda => Some(radix_kir::Target::nvptx_sm80()),
            AdviceDevice::Cpu | AdviceDevice::Amd => None,
        })
        .flatten();
    for (function, unit) in &image.kernels {
        // A declaration can survive image construction even though its lane body
        // cannot lower. Inspect the same KIR route used at launch.
        #[cfg(any(
            feature = "mir-metal",
            feature = "kir-amdgcn",
            feature = "kir-amdgcn-direct",
            feature = "device",
            feature = "mir-clif"
        ))]
        if matches!(recipe_of(unit), Ok(Recipe::Lane)) {
            let target = match device {
                AdviceDevice::Cpu => radix_kir::Target::cranelift(),
                AdviceDevice::Metal => radix_kir::Target::metal(),
                AdviceDevice::Cuda => radix_kir::Target::nvptx_sm80(),
                AdviceDevice::Amd => radix_kir::Target::amdgcn_gfx942(),
            };
            let nominal = super::kir_target::nominal_device(&target)
                .unwrap_or_else(super::kir_target::nominal_cpu_device);
            let selected = super::kir_lane::kir_lane_units(
                std::slice::from_ref(unit),
                &image.emissions,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                nominal,
                spanned && device != AdviceDevice::Cpu,
                None,
                &mut super::kir_target::ModuleSink::dry(),
            )
            .map_err(|reason| {
                vec![Diagnostic::from_id_bridged_with_message(
                    radix_diagnostics::DiagnosticId::DeviceDescriptorInvalid,
                    reason,
                )]
            })?;
            if let Some((_, reason, _)) = selected.not_yet.into_iter().next() {
                advice.push(KernelAdvice {
                    kernel: kernel_name(lowered, *function),
                    entry: None,
                    serialized: Serialized::NotPlaced(reason),
                });
                continue;
            }
        }
        // Single-lane replication is worth reporting on every device, or an unspanned GPU would
        // otherwise bypass span inspection. The CPU launches through KIR, whose stages split
        // across its workers by lane interval: it has no other serialization to report.
        let serialized = if matches!(unit.plan, CollectionKernelPlan::SingleLane) {
            Some(Serialized::SingleLane)
        } else if image.cpu.is_some() {
            None
        } else if spanned {
            match kernel_static_span(lowered, &image, *function, unit, kir_stated.as_ref()) {
                StaticSpan::Splits | StaticSpan::Replicates => None,
                StaticSpan::First(reason) => Some(Serialized::NotSplit(reason)),
                StaticSpan::DependsOnShapes => Some(Serialized::SplitDependsOnShapes),
            }
        } else {
            None
        };
        if let Some(serialized) = serialized {
            advice.push(KernelAdvice {
                kernel: kernel_name(lowered, *function),
                entry: Some(unit.entry.clone()),
                serialized,
            });
        }
    }
    advice.sort_by(|a, b| a.kernel.cmp(&b.kernel));
    Ok(advice)
}

/// Build post-simplify KIR lane advisories (`I0011` surviving loop faults, `I0012` declined
/// unit-stride vectorization) sorted by source kernel name.
///
/// Runs printer-free KIR lane lowering for every `Recipe::Lane` unit in the selected device image
/// without invoking host emitter binaries or modifying [`split_advice`]'s serialization/refusal
/// report. Clean kernels whose loop bounds/arithmetic invariants prove out and whose counted
/// unit-stride walks vectorize produce no rows.
///
/// # Errors
/// Returns the image builder's diagnostic batch when the admitted kernels cannot form one image,
/// or a device-descriptor diagnostic if a lowered lane unit is missing its emitted body.
pub fn lane_advisories<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    device: AdviceDevice,
    partitions: u32,
) -> Result<Vec<KernelAdvice>, Vec<Diagnostic>> {
    let lowered = lowered.into();
    let spanned = partitions > 1;
    let backend = image_backend(device, spanned);
    let (image, _, _) = device_image_for_lowered(lowered, backend, None)?;
    let mut advisories = Vec::new();
    #[cfg(any(
        feature = "mir-metal",
        feature = "kir-amdgcn",
        feature = "kir-amdgcn-direct",
        feature = "device",
        feature = "mir-clif"
    ))]
    {
        let target = match device {
            AdviceDevice::Cpu => radix_kir::Target::cranelift(),
            AdviceDevice::Metal => radix_kir::Target::metal(),
            AdviceDevice::Cuda => radix_kir::Target::nvptx_sm80(),
            AdviceDevice::Amd => radix_kir::Target::amdgcn_gfx942(),
        };
        let nominal = super::kir_target::nominal_device(&target)
            .unwrap_or_else(super::kir_target::nominal_cpu_device);
        let spanned_gpu = spanned && device != AdviceDevice::Cpu;
        for (function, unit) in &image.kernels {
            if !matches!(recipe_of(unit), Ok(Recipe::Lane)) {
                continue;
            }
            let mut found = super::kir_lane::kir_lane_advisories(
                std::slice::from_ref(unit),
                &image.emissions,
                &lowered.validated.program().functions,
                lowered.validated.validation(),
                lowered.device_function_metadata,
                radix_kir::Determinism::Bounded,
                nominal,
                spanned_gpu,
            )
            .map_err(|reason| {
                vec![Diagnostic::from_id_bridged_with_message(
                    radix_diagnostics::DiagnosticId::DeviceDescriptorInvalid,
                    reason,
                )]
            })?;
            if let Some(items) = found.remove(&unit.entry) {
                for item in items {
                    let serialized = match item {
                        radix_kir_lower::lane::LaneAdvisory::SurvivingLoopFault { kind } => {
                            Serialized::SurvivingLoopFault(kind)
                        }
                        radix_kir_lower::lane::LaneAdvisory::DeclinedVectorization {
                            buffer,
                            reason,
                        } => Serialized::DeclinedUnitStrideVectorization { buffer, reason },
                    };
                    advisories.push(KernelAdvice {
                        kernel: kernel_name(lowered, *function),
                        entry: Some(unit.entry.clone()),
                        serialized,
                    });
                }
            }
        }
    }
    #[cfg(not(any(
        feature = "mir-metal",
        feature = "kir-amdgcn",
        feature = "kir-amdgcn-direct",
        feature = "device",
        feature = "mir-clif"
    )))]
    let _ = (&image, device, spanned);
    advisories.sort_by(|a, b| a.kernel.cmp(&b.kernel));
    Ok(advisories)
}

/// Classify one image unit with the declared shapes belonging to the same lowered package.
///
/// Written slots include any access other than read-only. A typed write map can make a larger
/// destination's fixed row suffix lane-local, but its selectors are not bound here: downgrade an
/// otherwise nonlocal-write refusal to shape dependence rather than claiming a guaranteed split.
/// The caller supplies the image's matching function identity to find those maps. `kir_stated`
/// is the KIR target of an image that launches only through KIR and reflects no emitter lane
/// range (the spanned Metal and CUDA launches): every kernel then takes the span its class
/// programs state, the one the launch binds. Any nonempty
/// map table triggers this deferral; this helper does not check each written binding's coverage,
/// selector values, or dense byte capacity. Those remain bound-call checks in `launch_spans`.
fn kernel_static_span(
    lowered: MirDeviceUnitView<'_, '_>,
    image: &super::image::DeviceImage,
    function: MirFunctionId,
    unit: &KernelUnit,
    kir_stated: Option<&radix_kir::Target>,
) -> StaticSpan {
    let written: Vec<usize> = unit
        .resources
        .iter()
        .enumerate()
        .filter(|(_, resource)| resource.access != MirKernelResourceAccess::Read)
        .map(|(slot, _)| slot)
        .collect();
    #[cfg(all(feature = "device", feature = "device-runtime"))]
    if let Some(target) = kir_stated
        && let Some(span) = super::kir_units::kir_spanned_static_span(
            super::kir_units::KirProgram {
                units: std::slice::from_ref(unit),
                emissions: &image.emissions,
                functions: &lowered.validated.program().functions,
                validation: lowered.validated.validation(),
                metadata: lowered.device_function_metadata,
            },
            target,
            radix_kir::Determinism::Bounded,
        )
    {
        return span;
    }
    // A row kernel KIR launches splits as its class programs state, not as
    // the planner's recipe rule says.
    #[cfg(feature = "device")]
    if let Some(span) = super::kir_target::row_static_span(
        unit,
        &image.emissions,
        lowered.validated.validation().types.as_table(),
        lowered
            .device_function_metadata
            .get(&function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier),
    ) {
        return span;
    }
    if let Some(span) = super::kir_attention::attention_static_span(
        unit,
        &image.emissions,
        lowered.validated.validation().types.as_table(),
        lowered
            .device_function_metadata
            .get(&function)
            .map_or(radix_kir::KernelTier::Default, |row| row.tier),
    ) {
        return span;
    }
    // KIR stages carry their own windows; the class ABI emits no lane-range argument.
    let span = static_span(&unit.plan, false, &declared_shapes(lowered, unit), &written);
    // Only lane-grid writes need a lane-local map before their full-shape
    // equality can justify splitting. Recipe and staged plans carry their own
    // fallback/splitting rules and do not have lane-write maps by design.
    let lane_grid = matches!(&unit.plan, CollectionKernelPlan::LaneGrid { .. });
    if lane_grid && !written.is_empty() && image.write_maps.get(&function).is_none_or(Vec::is_empty)
    {
        return StaticSpan::First(SpanFallback::WritesNotLaneLocal);
    }
    // Fixed row selectors are bound at the call. Their dense suffix can split
    // even when the full destination shape is larger. Non-lane-grid recipes
    // and reductions follow their plan rather than the lane-store proof.
    if lane_grid
        && span == StaticSpan::First(SpanFallback::WritesNotLaneLocal)
        && image
            .write_maps
            .get(&function)
            .is_some_and(|maps| !maps.is_empty())
    {
        StaticSpan::DependsOnShapes
    } else {
        span
    }
}

/// The kernel's static span, the lane read windows its KIR launch states, and
/// whether every selected class and stage proves it has no buffer reads.
///
/// The windows are `None` when no KIR launch facts are available or the launch's
/// first stage states no lane read set; `Some` (possibly empty) carries a lane
/// split's stated read windows, so a split that reads whole buffers stays
/// distinguishable from one that states windows.
fn kernel_static_facts(
    lowered: MirDeviceUnitView<'_, '_>,
    image: &super::image::DeviceImage,
    function: MirFunctionId,
    unit: &KernelUnit,
    kir_stated: Option<&radix_kir::Target>,
) -> (
    StaticSpan,
    Option<Vec<(u32, radix_kir::program::ReadWindow)>>,
    bool,
) {
    #[cfg(all(feature = "device", feature = "device-runtime"))]
    if let Some(target) = kir_stated
        && let Some((span, _, _, reads, no_buffer_reads)) =
            super::kir_units::kir_spanned_static_facts(
                super::kir_units::KirProgram {
                    units: std::slice::from_ref(unit),
                    emissions: &image.emissions,
                    functions: &lowered.validated.program().functions,
                    validation: lowered.validated.validation(),
                    metadata: lowered.device_function_metadata,
                },
                target,
                radix_kir::Determinism::Bounded,
            )
    {
        return (span, reads, no_buffer_reads);
    }
    (
        kernel_static_span(lowered, image, function, unit, kir_stated),
        None,
        false,
    )
}

/// Build buffer placements from a spanned CUDA image and its matching lowered package.
///
/// Combines per-entry reflection and static span facts with host-place alias pairs. A decomposed
/// function may have multiple units: all participate in placement, but host alias scanning uses
/// only its first unit. The image and MIR must share function and buffer identities.
///
/// `kir_stated` names the KIR target of a spanned launch: a kernel KIR launches takes its static
/// span from the stage spans its class programs state, which is what the launch evaluates, so
/// placement and launch agree on where each stage runs.
///
/// `launchable` must be a stable policy: the dispatcher passes runtime-supported roles, whereas
/// static tables/audits pass every role to describe potential layouts. No image is built or
/// executed here. An empty kernel list produces an empty plan. No backend-kind check is performed:
/// current callers pass spanned CUDA declarations, but roles depend only on units and reflection.
///
/// # Panics
/// Alignment LCMs must fit in `u64`, as required by `PlacementPlan::build`. Unchecked
/// multiplication can panic with overflow checks enabled or wrap otherwise; no diagnostic results.
pub fn placement_plan<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    image: &super::image::DeviceImage,
    launchable: impl Fn(SlabRole) -> bool,
    kir_stated: Option<&radix_kir::Target>,
    limits: PlacementLimits,
) -> PlacementPlan {
    let lowered = lowered.into();
    let names: Vec<String> = image
        .kernels
        .iter()
        .map(|(function, _)| kernel_name(lowered, *function))
        .collect();
    let facts: Vec<(
        StaticSpan,
        Vec<(u32, InlineWord)>,
        Option<u64>,
        Option<Vec<(u32, radix_kir::program::ReadWindow)>>,
    )> = image
        .kernels
        .iter()
        .map(|(function, unit)| {
            #[cfg(all(feature = "device", feature = "device-runtime"))]
            let kir_facts = kir_stated.and_then(|target| {
                super::kir_units::kir_spanned_static_facts(
                    super::kir_units::KirProgram {
                        units: std::slice::from_ref(unit),
                        emissions: &image.emissions,
                        functions: &lowered.validated.program().functions,
                        validation: lowered.validated.validation(),
                        metadata: lowered.device_function_metadata,
                    },
                    target,
                    radix_kir::Determinism::Bounded,
                )
            });
            #[cfg(not(all(feature = "device", feature = "device-runtime")))]
            let kir_facts: Option<(
                StaticSpan,
                Vec<radix_mir::MirSlabOriginBinding>,
                Option<u64>,
                Option<Vec<(u32, radix_kir::program::ReadWindow)>>,
                bool,
            )> = None;
            let span = kir_facts.as_ref().map_or_else(
                || kernel_static_span(lowered, image, *function, unit, kir_stated),
                |(span, _, _, _, _)| *span,
            );
            let (origins, rows_per_workgroup, read_windows) =
                match image.slab_origins.get(&unit.entry) {
                    Some(existing) if !existing.is_empty() => {
                        let (rows, reads) = kir_facts
                            .map_or_else(Default::default, |(_, _, rows, reads, _)| (rows, reads));
                        (existing.clone(), rows, reads)
                    }
                    _ => kir_facts.map_or_else(Default::default, |(_, origins, rows, reads, _)| {
                        (origins, rows, reads)
                    }),
                };
            let origins = origins
                .into_iter()
                .map(|origin| {
                    (
                        origin.buffer,
                        InlineWord {
                            argument: origin.position as usize,
                            offset_bytes: origin.offset_bytes as usize,
                        },
                    )
                })
                .collect();
            (span, origins, rows_per_workgroup, read_windows)
        })
        .collect();
    let kernels: Vec<PlacementKernel<'_>> = image
        .kernels
        .iter()
        .zip(&names)
        .zip(&facts)
        .map(
            |(((_, unit), name), (span, origins, rows_per_workgroup, read_windows))| {
                PlacementKernel {
                    name,
                    unit,
                    span: *span,
                    slab_origins: origins.as_slice(),
                    rows_per_workgroup: *rows_per_workgroup,
                    read_windows: read_windows.as_deref(),
                }
            },
        )
        .collect();
    let mut units: BTreeMap<MirFunctionId, &KernelUnit> = BTreeMap::new();
    for (function, unit) in &image.kernels {
        // The first unit is the only call-binding proxy available to this scan. Do not expand
        // a decomposed function's other resources as though they all indexed its host arguments.
        units.entry(*function).or_insert(unit);
    }
    PlacementPlan::build(&kernels, &host_aliases(lowered, &units), launchable, limits)
}

/// Find sorted, deduplicated program-buffer pairs bound from the same plain host place base.
///
/// Each function absent from the kernel map is scanned with its own place namespace. Both
/// statement calls and `TryCall` terminators are scanned, using the first recognized kernel
/// among possible callees. Only unprojected `Place` operands count: temps represented as
/// `MirOperand::Temp`, views, and other operands are skipped. Reuse across blocks is treated as
/// identity without following assignments or proving reachability, so these pairs are not a
/// general alias-analysis result.
fn host_aliases(
    lowered: MirDeviceUnitView<'_, '_>,
    kernels: &BTreeMap<MirFunctionId, &KernelUnit>,
) -> Vec<(BufferId, BufferId)> {
    let program = lowered.validated.program();
    let mut pairs = Vec::new();
    for host in &program.functions {
        if kernels.contains_key(&host.id) {
            continue;
        }
        // Local/temp numbers are function-scoped. Sharing this map between host functions would
        // merge unrelated buffers merely because their MIR place numbers happen to coincide.
        let mut seen: Vec<(MirPlaceBase, BufferId)> = Vec::new();
        for block in &host.blocks {
            for position in 0..=block.statements.len() {
                let (callee, args) = match block.statements.get(position) {
                    Some(statement) => match &statement.kind {
                        MirStatementKind::Call { callee, args, .. } => (callee, args),
                        _ => continue,
                    },
                    None => match &block.terminator.kind {
                        MirTerminatorKind::TryCall { callee, args, .. } => (callee, args),
                        _ => continue,
                    },
                };
                let Some(unit) = callee_function_ids(callee, program)
                    .into_iter()
                    .find_map(|id| kernels.get(&id).copied())
                else {
                    continue;
                };
                for resource in &unit.resources {
                    let Some(MirOperand::Place(MirPlace { base, projections })) =
                        args.get(resource.binding.binding as usize)
                    else {
                        continue;
                    };
                    if !projections.is_empty() {
                        continue;
                    }
                    match seen.iter().find(|(known, _)| known == base) {
                        Some((_, id)) if *id != resource.buffer.id => {
                            pairs.push((*id, resource.buffer.id));
                        }
                        Some(_) => {}
                        None => seen.push((base.clone(), resource.buffer.id)),
                    }
                }
            }
        }
    }
    pairs.sort();
    pairs.dedup();
    pairs
}

/// Format the potential placement of each multi-element buffer group for static inspection.
///
/// Returns sorted, deduplicated lines naming the policy's chosen layout and its reason per buffer.
/// Only CUDA with `partitions > 1` is inspected; other requests return an empty vector without
/// constructing an image. The plan admits only slab roles the runtime can launch, so a printed
/// slab comes from a KIR-stated slab origin. Inspection has no device budget, so it reports a
/// slab candidate as a replica with the `budget unknown` reason, which is what a run with no
/// budget information would place. Empty/singleton tensors are omitted.
/// The matching lowered package is borrowed unchanged; nothing is printed and no device is opened.
///
/// # Errors
/// Propagates diagnostics when the spanned CUDA image cannot be constructed. Individual kernel
/// omissions returned by the builder are ignored here; `split_advice` reports those separately.
///
/// # Panics
/// Inherits `placement_plan`'s requirement that combined row alignments fit in `u64`.
pub fn placement_table<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    device: AdviceDevice,
    partitions: u32,
) -> Result<Vec<String>, Vec<Diagnostic>> {
    let lowered = lowered.into();
    if device != AdviceDevice::Cuda || partitions < 2 {
        return Ok(Vec::new());
    }
    let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::CudaSpanned, None)?;
    let plan = placement_plan(
        lowered,
        &image,
        SlabRole::launchable,
        Some(&radix_kir::Target::nvptx_sm80()),
        PlacementLimits {
            min_budget: None,
            partitions: u64::from(partitions),
        },
    );
    let mut lines: Vec<String> = plan
        .tensors()
        .map(|(_, placement)| match &placement.verdict {
            Verdict::Replica { forced_by: None } => format!("{}: replica", placement.name),
            Verdict::Replica {
                forced_by: Some(forced),
            } => format!(
                "{}: replica, forced_by {} (binding {}, {})",
                placement.name,
                forced.kernel,
                forced.binding,
                forced.reason.as_str()
            ),
            Verdict::Slab { .. } => {
                match plan.chosen_layout(placement, placement.lanes.unwrap_or(0), 0, 0, false) {
                    ChosenLayout::Slab => format!(
                        "{}: slab axis 0 (replica unless the full replica exceeds the per-partition budget)",
                        placement.name
                    ),
                    ChosenLayout::Replica { reason } => {
                        format!("{}: replica, {reason}", placement.name)
                    }
                }
            }
        })
        .collect();
    lines.sort();
    lines.dedup();
    Ok(lines)
}

/// One static opportunity to avoid cross-partition synchronization, not a measured transfer.
///
/// Derived ordering covers every field and determines both deduplication and returned row order.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct AuditRow {
    /// Source name, with the same numeric function-ID fallback as `KernelAdvice`.
    pub kernel: String,
    /// Entry symbol retained in the image; not a source-level function identity.
    pub entry: String,
    /// Why its cross-partition syncs are avoidable.
    pub avoidable: Avoidable,
    /// The source name of the other kernel the class names: the one a
    /// reduction fuses into, the one that binds a buffer whole, or the next
    /// reader of an output. `None` means there is no source-name substitution; diagnostic
    /// formatting then uses the class detail, if any.
    pub into_kernel: Option<String>,
}

// A missing lane-read set is not evidence that the selected split states no reads.
fn audit_span(
    span: StaticSpan,
    writes: bool,
    lane_grid: bool,
    stated_reads: Option<&[(u32, radix_kir::program::ReadWindow)]>,
    no_buffer_reads: bool,
) -> Option<Avoidable> {
    match span {
        StaticSpan::Splits
            if writes
                && lane_grid
                && !no_buffer_reads
                && stated_reads.is_some_and(<[_]>::is_empty) =>
        {
            Some(Avoidable::UnboundedRead)
        }
        StaticSpan::First(reason) if writes => Some(Avoidable::FirstFallback(reason)),
        _ => None,
    }
}

/// Return deduplicated static synchronization opportunities in `AuditRow` field order.
///
/// Only CUDA with `partitions > 1` builds an image; other requests return no rows. Recipe/span
/// facts identify unbounded lane-write gathers and first-partition broadcasts, and restricted
/// adjacent-call scans add producer/reduction fusion and next-reader gathers. Potential placement
/// contributes forced-replica writers only when the image reflects slab origins; the KIR launch
/// image reflects none. These are classifications only: no fusion or placement is changed.
///
/// The planner admits all slab roles, not just executable ones. Call-order rows follow `Goto`
/// and `TryCall` success edges, not branches or error paths; they are not an interprocedural
/// execution proof. Empty output means no opportunity was recognized by these rules, not that
/// no synchronization is required. Span-based rows require a non-read resource; fault records
/// alone do not create static rows. Placement scans use every image unit, but call-order scans
/// use only the first unit of each function. Retained refused sequences are not filtered out.
///
/// # Errors
/// Propagates spanned CUDA image-construction diagnostics. Per-kernel omissions are ignored
/// here and reported separately by `split_advice`; no compiler or device session is used.
///
/// # Panics
/// Inherits `placement_plan`'s requirement that combined row alignments fit in `u64`.
pub fn span_audit<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    device: AdviceDevice,
    partitions: u32,
) -> Result<Vec<AuditRow>, Vec<Diagnostic>> {
    let lowered = lowered.into();
    if device != AdviceDevice::Cuda || partitions < 2 {
        return Ok(Vec::new());
    }
    let (image, _, _) = device_image_for_lowered(lowered, DeviceImageBackend::CudaSpanned, None)?;
    let plan = placement_plan(
        lowered,
        &image,
        |_| true,
        Some(&radix_kir::Target::nvptx_sm80()),
        PlacementLimits::unknown(),
    );
    // Sets give report identity to the complete row, not merely the entry name: one writer can
    // have several different forcing readers or opportunities without collapsing their details.
    let mut rows = BTreeSet::new();
    let mut units: BTreeMap<MirFunctionId, &KernelUnit> = BTreeMap::new();
    for (function, unit) in &image.kernels {
        units.entry(*function).or_insert(unit);
        let writes = unit
            .resources
            .iter()
            .any(|resource| resource.access != MirKernelResourceAccess::Read);
        let (span, stated_reads, no_buffer_reads) = kernel_static_facts(
            lowered,
            &image,
            *function,
            unit,
            Some(&radix_kir::Target::nvptx_sm80()),
        );
        let avoidable = audit_span(
            span,
            writes,
            matches!(unit.plan, CollectionKernelPlan::LaneGrid { .. }),
            stated_reads.as_deref(),
            no_buffer_reads,
        );
        if let Some(avoidable) = avoidable {
            rows.insert(AuditRow {
                kernel: kernel_name(lowered, *function),
                entry: unit.entry.clone(),
                avoidable,
                into_kernel: None,
            });
        }
        for (_, forced) in plan.forced_writes(&unit.entry) {
            rows.insert(AuditRow {
                kernel: kernel_name(lowered, *function),
                entry: unit.entry.clone(),
                avoidable: Avoidable::WholeReadOfSlabCandidate {
                    entry: forced.entry.clone(),
                    binding: forced.binding,
                },
                into_kernel: Some(forced.kernel.clone()),
            });
        }
    }
    // Pairwise opportunities have different owners: fusion belongs to the reducer that could
    // disappear, while an output gather belongs to the producer whose output must be replicated.
    for (previous, call) in adjacent_kernel_calls(lowered, &units, &plan) {
        if let Some(avoidable) = fusable_with_previous(Some(&previous.audit), &call.audit) {
            rows.insert(AuditRow {
                kernel: kernel_name(lowered, call.function),
                entry: call.audit.entry.clone(),
                avoidable,
                into_kernel: Some(kernel_name(lowered, previous.function)),
            });
        }
        if let Some(avoidable) = output_gather_for_next_reader(Some(&previous.audit), &call.audit) {
            rows.insert(AuditRow {
                kernel: kernel_name(lowered, previous.function),
                entry: previous.audit.entry.clone(),
                avoidable,
                into_kernel: Some(kernel_name(lowered, call.function)),
            });
        }
    }
    Ok(rows.into_iter().collect())
}

/// One recognized call site paired with its function identity and host-place audit keys.
///
/// The keys are meaningful only inside the host function currently being scanned.
struct KernelCall {
    /// First recognized kernel callee in the image's function map.
    function: MirFunctionId,
    /// Resource roles keyed by unprojected host places, not device-program buffer IDs.
    audit: AuditCall<MirPlaceBase>,
}

/// Find pairs of recognized kernel calls along restricted paths inside each host function.
///
/// From each recognized call, scan forward to the next, following only `Goto` and `TryCall`
/// success continuations; a visited-block set terminates cycles. Branches, returns, and alternate
/// exits end a search. Other statements and unrecognized calls are skipped without effect analysis,
/// so adjacency is in this kernel-call scan, not a guarantee of uninterrupted device execution.
/// Only the first kernel unit/callee recognized per function/call is used. No cross-function pairs
/// are formed, and unreachable starts are not removed.
fn adjacent_kernel_calls(
    lowered: MirDeviceUnitView<'_, '_>,
    kernels: &BTreeMap<MirFunctionId, &KernelUnit>,
    plan: &PlacementPlan,
) -> Vec<(KernelCall, KernelCall)> {
    let program = lowered.validated.program();
    let kernel_call = |callee: &MirCallee, args: &[MirOperand]| {
        let function = callee_function_ids(callee, program)
            .into_iter()
            .find(|id| kernels.contains_key(id))?;
        Some(KernelCall {
            function,
            audit: audit_call(kernels[&function], args, plan),
        })
    };
    let mut pairs = Vec::new();
    for host in &program.functions {
        if kernels.contains_key(&host.id) {
            continue;
        }
        let block = |id: MirBlockId| host.blocks.iter().find(|block| block.id == id);
        for start in &host.blocks {
            // Starting from each site preserves pairs on distinct paths without guessing a
            // single total order for the host CFG. Runtime audit uses actual call order instead.
            for from in 0..=start.statements.len() {
                let Some(first) = call_at(start, from, &kernel_call) else {
                    continue;
                };
                let mut seen = BTreeSet::new();
                let mut next = Some((start, from + 1));
                while let Some((current, position)) = next.take() {
                    if let Some(found) = (position..=current.statements.len())
                        .find_map(|at| call_at(current, at, &kernel_call))
                    {
                        pairs.push((first, found));
                        break;
                    }
                    let target = match &current.terminator.kind {
                        MirTerminatorKind::Goto(target) => *target,
                        MirTerminatorKind::TryCall { ok_block, .. } => *ok_block,
                        _ => break,
                    };
                    if seen.insert(target.0) {
                        next = block(target).map(|block| (block, 0));
                    }
                }
            }
        }
    }
    pairs
}

/// Recognize a statement call, or the block's `TryCall` at a position outside its statements.
///
/// Callers enumerate `0..=statements.len()` so the terminator is considered after the statements.
/// Any position at or beyond that length selects the terminator. A non-call or a callee rejected
/// by `kernel_call` returns `None`; no diagnostic is emitted.
fn call_at(
    block: &MirBlock,
    position: usize,
    kernel_call: &impl Fn(&MirCallee, &[MirOperand]) -> Option<KernelCall>,
) -> Option<KernelCall> {
    match block.statements.get(position) {
        Some(statement) => match &statement.kind {
            MirStatementKind::Call { callee, args, .. } => kernel_call(callee, args),
            _ => None,
        },
        None => match &block.terminator.kind {
            MirTerminatorKind::TryCall { callee, args, .. } => kernel_call(callee, args),
            _ => None,
        },
    }
}

/// Project one kernel unit's resources onto host-place keys for call-order comparisons.
///
/// Declared binding numbers index `args`. Only unprojected places are identifiable; missing or
/// other operands are silently omitted. Reduction sources and writes come from the recipe/access
/// facts; owned outputs and whole bindings use the placement plan's original roles, not its final
/// verdict or demotions. A whole binding enters `whole_reads` even if its access is write-only:
/// this is a conservative binding-role classification, not an exact memory read set.
fn audit_call(
    unit: &KernelUnit,
    args: &[MirOperand],
    plan: &PlacementPlan,
) -> AuditCall<MirPlaceBase> {
    let key = |binding: u32| match args.get(binding as usize) {
        Some(MirOperand::Place(MirPlace { base, projections })) if projections.is_empty() => {
            Some(base.clone())
        }
        _ => None,
    };
    let reduces = match &unit.plan {
        CollectionKernelPlan::GridReduce {
            source_resource, ..
        } => source_resource
            .and_then(|slot| unit.resources.get(slot))
            .and_then(|resource| key(resource.binding.binding)),
        _ => None,
    };
    let writes = unit
        .resources
        .iter()
        .filter(|resource| resource.access != MirKernelResourceAccess::Read)
        .filter_map(|resource| key(resource.binding.binding))
        .collect();
    // Original roles describe the lost ownership opportunity even when a later whole reader
    // forced a replica. Using final verdicts here would erase exactly those producer/reader pairs.
    let role = |resource: &radix_kir_lower::DeviceResource| {
        plan.role_of(resource.buffer.id, &unit.entry, resource.binding.binding)
    };
    let owned_writes = unit
        .resources
        .iter()
        .filter(|resource| resource.access == MirKernelResourceAccess::Write)
        .filter(|resource| matches!(role(resource), Some(Role::Slab { .. })))
        .filter_map(|resource| key(resource.binding.binding))
        .collect();
    let whole_reads = unit
        .resources
        .iter()
        .filter(|resource| matches!(role(resource), Some(Role::Whole(_))))
        .filter_map(|resource| key(resource.binding.binding))
        .collect();
    AuditCall::new(&unit.entry, &unit.plan, reduces, writes).with_roles(owned_writes, whole_reads)
}

/// Construct, but do not emit, an informational `INFO001` avoidable-sync diagnostic.
///
/// `row.into_kernel` takes precedence over the entry-oriented class detail when formatting the
/// reason. The row carries stable `issue`, `kernel`, `device`, `partitions`, `entry`, `kind`,
/// `avoidable`, and `reason` arguments in the codegen phase. `file` is copied as a display
/// location; no source span is reconstructed or file read.
pub fn audit_diagnostic(
    row: &AuditRow,
    device: AdviceDevice,
    partitions: u32,
    file: &str,
) -> Diagnostic {
    let reason = row
        .into_kernel
        .clone()
        .unwrap_or_else(|| row.avoidable.detail());
    let message = format!(
        "kernel `{}` (entry `{}`): its {} across the {partitions} partitions is avoidable: {} ({reason})",
        row.kernel,
        row.entry,
        row.avoidable.kind().as_str(),
        row.avoidable.name(),
    );
    let mut diagnostic = info_row(
        message,
        radix_diagnostics::DiagnosticId::AvoidableSync,
        &row.kernel,
        device,
        partitions,
    )
    .with_arg("entry", row.entry.clone())
    .with_arg("kind", row.avoidable.kind().as_str())
    .with_arg("avoidable", row.avoidable.name())
    .with_arg("reason", reason);
    file.clone_into(&mut diagnostic.file);
    diagnostic
}

/// Construct, but do not emit, an informational `INFO001` serialization/refusal diagnostic.
///
/// Always supplies `issue`, `kernel`, `device`, and `partitions` arguments in the codegen phase.
/// `entry` is attached whenever `advice.entry` is `Some`; it is not checked against the image.
/// `reason` is present only for a first-partition fallback or placement refusal. Shape-dependent
/// splitting remains advice, not a rejection. `device` and `partitions` label the row without
/// validating or reclassifying it. `file` is a display label, not a file to read or a source span.
pub fn advice_diagnostic(
    advice: &KernelAdvice,
    device: AdviceDevice,
    partitions: u32,
    file: &str,
) -> Diagnostic {
    // Keep source and target entry names together: several emitted units can belong to one
    // source function, and runtime stats attribute work to entries rather than source names.
    let kernel = match &advice.entry {
        Some(entry) => format!("`{}` (entry `{entry}`)", advice.kernel),
        None => format!("`{}`", advice.kernel),
    };
    let mut reason: Option<String> = None;
    let mut fault_kind: Option<&'static str> = None;
    let mut buffer_name: Option<String> = None;
    let message = match &advice.serialized {
        Serialized::SingleLane if partitions > 1 => format!(
            "kernel {kernel} runs on one lane, whole on every one of the {partitions} partitions"
        ),
        Serialized::SingleLane => format!("kernel {kernel} runs on one lane"),
        Serialized::NotSplit(fallback) => {
            reason = Some(fallback.as_str().to_owned());
            format!(
                "kernel {kernel} runs on one of the {partitions} partitions: {}",
                fallback.reason()
            )
        }
        Serialized::SplitDependsOnShapes => format!(
            "kernel {kernel}: whether it splits across the {partitions} partitions depends on \
             run-time shapes (a written tensor is not declared with the lane domain's shape)"
        ),
        Serialized::NotPlaced(refusal) => {
            reason = Some(refusal.clone());
            format!(
                "kernel {kernel} is not placed on the {} device: {refusal}",
                device.spelling()
            )
        }
        Serialized::SurvivingLoopFault(kind) => {
            let kind_str = kind.as_str();
            fault_kind = Some(kind_str);
            format!(
                "kernel {kernel} keeps a runtime `{kind_str}` fault check inside a loop on the {} device",
                device.spelling()
            )
        }
        Serialized::DeclinedUnitStrideVectorization {
            buffer,
            reason: decline_reason,
        } => {
            buffer_name = Some(buffer.clone());
            reason = Some(decline_reason.as_str().to_owned());
            format!(
                "kernel {kernel} declined unit-stride vectorization for buffer `{buffer}` on the {} device: {}",
                device.spelling(),
                decline_reason.as_str()
            )
        }
    };
    let mut diagnostic = info_row(
        message,
        advice.serialized.diagnostic_id(),
        &advice.kernel,
        device,
        partitions,
    );
    if let Some(entry) = &advice.entry {
        diagnostic = diagnostic.with_arg("entry", entry.clone());
    }
    if let Some(kind_str) = fault_kind {
        diagnostic = diagnostic.with_arg("kind", kind_str);
    }
    if let Some(buffer) = buffer_name {
        diagnostic = diagnostic.with_arg("buffer", buffer);
    }
    if let Some(reason) = reason {
        diagnostic = diagnostic.with_arg("reason", reason);
    }
    file.clone_into(&mut diagnostic.file);
    diagnostic
}

/// Create the common codegen-phase informational row with stable catalog and identity arguments.
///
/// Callers attach optional entry/reason/audit data and a file label; the command owns rendering.
/// The supplied message is fallback prose. Stable named arguments, not that prose, select the
/// diagnostic catalog entry and are the interface for consumers and tests.
fn info_row(
    message: String,
    id: radix_diagnostics::DiagnosticId,
    kernel: &str,
    device: AdviceDevice,
    partitions: u32,
) -> Diagnostic {
    Diagnostic::from_id_bridged_with_message(id, message)
        .with_phase(DiagnosticPhase::Codegen)
        .with_arg("kernel", kernel)
        .with_arg("device", device.spelling())
        .with_arg("partitions", partitions.to_string())
}

/// Resolve a source name with this lowered unit's interner, falling back to a decimal function ID.
/// The numeric fallback is program-local and is not a persistent source identity.
fn kernel_name(lowered: MirDeviceUnitView<'_, '_>, function: MirFunctionId) -> String {
    lowered
        .validated
        .function_by_id(function)
        .and_then(|function| function.name)
        .map_or_else(
            || function.0.to_string(),
            |name| lowered.interner.resolve(name).to_owned(),
        )
}

/// Recover comparable extents in resource-slot order from this image's matching MIR.
///
/// A resource's concrete version shape wins. Otherwise inspect its non-builtin parameter type
/// at the declared binding index. Missing functions, signature-construction failures, absent
/// parameters, non-tensor types, and unspecified tensor shapes yield `None`, not diagnostics.
/// `Some(vec![])` is a known rank-zero shape, distinct from missing shape information. Unknown
/// individual axes remain `Extent::Unknown` inside an otherwise known rank. No call-site values
/// are consulted, and independently named dimensions are not solved for equality.
/// The type table, interner, and function identities must all belong to `lowered`.
fn declared_shapes(
    lowered: MirDeviceUnitView<'_, '_>,
    unit: &KernelUnit,
) -> Vec<Option<Vec<Extent<SizeId>>>> {
    let types = lowered.validated.validation().types.as_table();
    // Resource binding numbers refer to non-builtin parameters. Excluding lane builtins prevents
    // their locals from shifting this type lookup; these are not final launch argument positions.
    let params: Option<Vec<_>> =
        lowered
            .validated
            .function_by_id(unit.function)
            .and_then(|function| {
                let signature =
                    MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                        function,
                        lowered.validated.validation(),
                        lowered.interner,
                    )
                    .ok()?;
                let builtins: BTreeSet<_> = signature
                    .builtin_inputs
                    .iter()
                    .map(|input| input.local)
                    .collect();
                Some(
                    function
                        .params
                        .iter()
                        .filter(|param| !builtins.contains(&param.local))
                        .collect(),
                )
            });
    unit.resources
        .iter()
        .map(|resource| {
            if let Some(shape) = &resource.version.shape {
                return Some(shape.iter().map(|extent| Extent::Known(*extent)).collect());
            }
            let param = params.as_ref()?.get(resource.binding.binding as usize)?;
            match types.get(param.ty.semantic_id()) {
                Type::Tensor(_, shape) => index_extents(types, *shape),
                _ => None,
            }
        })
        .collect()
}

/// Comparable named extent identity within one lowered package's coherent arenas.
///
/// Equal variants/identities compare equal without evaluating dimensions. A symbol and a runtime
/// extent are not equated here, even if another analysis could establish their relationship.
#[derive(Debug, Clone, PartialEq, Eq)]
enum SizeId {
    /// Signature size parameter in the lowered package's interner.
    Param(Symbol),
    /// Lowered runtime extent identity, such as a parameter axis.
    Runtime(RuntimeExtentId),
}

/// Convert a shape index into axis facts without solving index expressions.
///
/// A tuple produces its axes (possibly empty); a non-tuple produces one axis. An inferred or
/// unspecified whole shape returns `None`. Literal, parameter, and runtime axes are comparable;
/// all other axis expressions remain `Extent::Unknown`. `shape` and its axis IDs must belong to
/// `types`; this helper does not validate arena handles or bind runtime dimension values.
fn index_extents(types: &TypeTable, shape: IndexId) -> Option<Vec<Extent<SizeId>>> {
    let axis = |id: IndexId| match types.get_index(id) {
        IndexExpr::Literal(extent) => Extent::Known(*extent),
        IndexExpr::Param(symbol) => Extent::Size(SizeId::Param(*symbol)),
        IndexExpr::Runtime(extent) => Extent::Size(SizeId::Runtime(extent.clone())),
        _ => Extent::Unknown,
    };
    match types.get_index(shape) {
        IndexExpr::Tuple(dims) => Some(dims.iter().map(|dim| axis(*dim)).collect()),
        IndexExpr::Infer(_) | IndexExpr::Unspecified => None,
        _ => Some(vec![axis(shape)]),
    }
}

#[cfg(test)]
#[path = "split_advice_test.rs"]
mod tests;
