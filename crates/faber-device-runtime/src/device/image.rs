//! Assemble run-route artifacts and binding facts from one lowered package.
//!
//! Inputs are coherent validated MIR, its interner, companions and function metadata, plus an
//! image backend and optional CUDA libdevice path. A `[device]` manifest table is not required.
//! `program` owns target-neutral construction and legality; this module shape-folds the selected
//! kernel functions, builds the CPU image or the KIR-owned launch facts, and projects reflection
//! into the side tables consumed together by `session_dispatch`.
//!
//! Function IDs are package-local; buffer IDs come from the constructed device program. Tables
//! keyed by strings use launch-entry symbols, not source function names. A function may own an
//! ordered sequence of units; the output groups functions by ID while preserving each sequence's
//! order.
//!
//! Failed whole-image construction is retried one compute candidate at a time, then rebuilt
//! without candidates that fail alone. Omissions carry display reasons; final whole-image
//! construction diagnostics keep their structured identity. Emitter/reflection/tool failures
//! become `E_DEVICE_DESCRIPTOR`. Unsupported sequence binding keeps entries declared and records
//! a call-time refusal.
//! An empty image is a valid result when nothing remains, not proof of a runnable device session.
//!
//! CPU artifacts are registry tokens; Metal, CUDA and AMD launch images carry no artifact because
//! KIR prints every kernel. No module compilation by a device driver, buffer upload, or kernel
//! execution occurs here. Package MIR orchestration installs CPU images, declares support entries,
//! and passes the artifact and all reflected facts to dispatch.

use self::empty_reduction::{EmptyReduction, empty_reduction};
use super::cpu_engine::{CpuImage, cpu_image};
use super::session_dispatch::{ELEMENT_COUNT_AXIS, ExtentArg, FunctionReturnShape};
use super::session_dispatch::{FaultKind, FaultSite};
use radix_diagnostics::Diagnostic;
use radix_kir_lower::device_program::launch_geometry::launched_entries;
use radix_kir_lower::device_program::{
    BufferId, DeviceProgram, KernelUnit, LaunchId, LaunchUnit, PreparedRegion,
};
use radix_kir_lower::device_semantics::DeviceSemantics;
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_lexer::Symbol;
use radix_mir::MirFaultKind;
use radix_mir::MirKernelReflection;
use radix_mir::MirKernelResultLayout;
use radix_mir::MirKernelShaderStage;
use radix_mir::MirKernelSignature;
use radix_mir::MirSlabOriginBinding;
use radix_mir::MirStructLayout;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::device::MirDeviceUnitView;
use radix_mir::{MirFunctionId, MirLocalId};
use radix_mir::{MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole};
use radix_types::{Type, TypeTable};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::Arc;

// The fold policies a paired regression holds for one image build.
#[path = "fold_override.rs"]
pub mod fold_override;

/// A duration as whole nanoseconds; a duration that does not fit `u64`
/// nanoseconds (over 584 years) is refused as a string.
fn elapsed_nanoseconds(duration: std::time::Duration) -> Result<u64, String> {
    u64::try_from(duration.as_nanos())
        .map_err(|_| "elapsed duration exceeds u64 nanoseconds".to_owned())
}

/// What an empty whole-grid reduction stores; read off the kernel's MIR here,
/// written by the session dispatcher.
#[path = "empty_reduction.rs"]
pub mod empty_reduction;

/// Artifact form and ABI options requested from image construction.
///
/// Selection does not probe hardware or establish runtime availability. Spanned variants state
/// each partition's lane window.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceImageBackend {
    /// Metal launch image: every kernel is KIR's, so the artifact is empty and the session compiles
    /// the printed Metal library itself.
    Metal,
    /// Metal launch image for a logical device spanning several partitions: every kernel is
    /// KIR's, and KIR states each spanned stage's lane window.
    MetalSpanned,
    /// CUDA launch image: every kernel is KIR's, so the artifact is empty and the session prints
    /// and launches the PTX itself.
    Cuda,
    /// CUDA launch image for a logical device spanning several partitions: every kernel is
    /// KIR's, and KIR states each spanned stage's lane window.
    CudaSpanned,
    /// AMD launch image: every kernel is KIR's, so the artifact is empty and the session compiles
    /// each printed AMDGCN module itself. Single device only: spanning an AMD logical device is
    /// not built.
    Amd,
    /// CPU image. The artifact is a token naming a `CpuImage`, not machine code; every kernel is
    /// KIR's, and the session installs its Cranelift stages under the token.
    Cpu,
}

/// Owned artifact and companion facts that must be installed together in a session dispatcher.
///
/// Constructed from one lowered package, not a serialized wire format or validation token.
/// Fields are mutable within the crate and do not enforce coherence. Empty `kernels` means nothing
/// was admitted; retained units can still have a call-time reason in `refused`. Cloning shares the
/// CPU image through `Arc` but clones the remaining owned metadata and bytes.
#[derive(Debug, Clone)]
pub struct DeviceImage {
    /// Backend artifact: a CPU registry token, or empty because every Metal, CUDA and AMD
    /// kernel prints through KIR and is launched from the printed module. Also empty for the
    /// no-program result.
    pub artifact: Vec<u8>,
    /// Retained unit entry symbols in `kernels` order.
    #[cfg(feature = "test-device")]
    pub entries: Vec<String>,
    /// Units grouped in ascending MIR-function ID order, preserving constructor order within
    /// each function. IDs may repeat for decomposition; one call must run that whole sequence.
    pub kernels: Vec<(MirFunctionId, KernelUnit)>,
    /// Each retained entry's origin function source name. Entries are per-build IDs, so this
    /// row is the stable attribution; decomposed units share their origin's name.
    pub entry_sources: BTreeMap<String, String>,
    /// Each kernel's emitted body and signature by entry, for KIR lowering.
    pub emissions: BTreeMap<String, radix_kir_lower::KernelEmission>,
    /// The entries whose body KIR prints (launch ownership): every kernel of a CPU, Metal,
    /// CUDA or AMD image. The session prints each body from `emissions` and launches that, so the
    /// artifact carries no body for any of them. A session that does not launch one through KIR
    /// refuses it by name.
    pub kir_owned: BTreeSet<String>,
    /// Device-resident companion function IDs resolved from the original lowered package.
    /// Not filtered to surviving units; the dispatcher uses membership to classify launches,
    /// not as an admission proof. Empty in the no-program result.
    pub backward: BTreeSet<MirFunctionId>,
    /// Per entry, extent scalars in reflected binding order (CPU: parameter order, then axis).
    /// `ELEMENT_COUNT_AXIS` denotes a tensor's whole element count instead of one axis. Absent
    /// entries read no recorded extent; auxiliary binding numbers are not data-resource slots.
    pub extents: BTreeMap<String, Vec<ExtentArg>>,
    /// Per whole-grid-reduction kernel entry, the store its call makes over an
    /// empty reduced source (the `coalesce` fallback and the cell it lands
    /// in). Absent for a kernel whose body is not exactly that reduction and
    /// store; such a kernel refuses an empty source at launch.
    pub empty_reductions: BTreeMap<String, EmptyReduction>,
    /// Per ungrouped whole-grid-reduction kernel entry, its result layout: the
    /// scalar result cell, or a tuple result's arity and shared element type.
    /// The dispatcher assembles a tuple result's cells from this without a
    /// second layout source.
    pub result_layouts: BTreeMap<String, MirKernelResultLayout>,
    /// Checked concrete point mappings for virtual whole-space arg results.
    pub virtual_point_results: BTreeMap<String, super::VirtualPointResult>,
    /// Per entry, genus (struct) parameter byte layouts in ascending binding order. Missing
    /// entries mean no reflected genus parameters; these bindings are outside the data-buffer row.
    pub genus_layouts: BTreeMap<String, Vec<GenusArg>>,
    /// Per entry, host argument origin for each `StorageBuffer` resource slot (`unit.resources`).
    /// Present when reflected source locals map back to non-lane kernel parameters.
    pub resource_sources: BTreeMap<String, Vec<Option<ResourceSource>>>,
    /// Per retained entry, reflected fault-site IDs, kinds, and messages used to decode the
    /// device fault record. Missing entries have no recorded sites; IDs are entry-local.
    pub fault_sites: BTreeMap<String, Vec<FaultSite>>,
    /// The CPU image token's owner for a nonempty CPU build; `None` for GPU and no-program
    /// results. The run route must install it before the session compiles the artifact token.
    pub cpu: Option<Arc<CpuImage>>,
    /// Per entry, the optional partition-range binding carried by reflection. Ranges describe
    /// lanes for lane work and workgroups for a reduction's partial stage. Missing means the
    /// entry declares no reflected range input; presence alone does not prove it can be split.
    pub lane_ranges: BTreeMap<String, u32>,
    /// Per entry, reflected slab-origin arguments: each descriptor names a resource binding and
    /// the launch-argument position of its `[origin, stride]` words. Missing means no reflected
    /// origin row. The dispatcher initially supplies `[0, 0]` for a replica; placement may then
    /// bind a partition-local slab. These positions are not data-resource indices.
    pub slab_origins: BTreeMap<String, Vec<MirSlabOriginBinding>>,
    /// Proven lane-relative write slices by concrete function ID. Missing means recognition
    /// failed or was inapplicable, not that the kernel writes nothing; consumers stay conservative.
    pub write_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneWriteMap>>,
    /// Prefix-group bindings that require full-source output coverage.
    pub group_full_writes: BTreeMap<MirFunctionId, BTreeSet<u32>>,
    /// Conservative lane-relative read windows by concrete function ID; absent is no proof,
    /// not an empty footprint. These facts do not remove the bounds guards on MIR indexes.
    pub read_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneReadMap>>,
    /// Resource binding of a proven ungrouped i32 identity-sum source, by reduction function.
    /// Absent means private sum execution is not justified. A binding is not a resource index.
    pub identity_sums: BTreeMap<MirFunctionId, u32>,
    /// Per function, program buffers in MIR parameter order for sequence argument binding.
    /// `None` slots have no reflected storage-buffer mapping, including nonbuffer parameters;
    /// missing rows have no mapping at all. The first binding encountered for a parameter wins.
    pub param_buffers: BTreeMap<MirFunctionId, Vec<Option<BufferId>>>,
    /// Per function, whether each MIR parameter is a `mut` parameter, beside `param_buffers`:
    /// a unit of the sequence that writes such a parameter's buffer stores into the caller's
    /// tensor, whatever program role that buffer carries.
    pub mut_params: BTreeMap<MirFunctionId, Vec<bool>>,
    /// Declared return shape for each function retained by the lowered package. This is the
    /// function-level ABI contract, independent of the number of fresh output resources.
    pub return_shapes: BTreeMap<MirFunctionId, FunctionReturnShape>,
    /// Complete tuple-result buffer rows for supported multi-unit functions, in MIR tuple-field
    /// order rather than unit order. Missing for single units, nontuple returns, and refused or
    /// unresolved sequences; the dispatcher must not invent tuple ordering from kernel order.
    pub result_buffers: BTreeMap<MirFunctionId, Vec<BufferId>>,
    /// Per function, why its unit sequence cannot run on the device. The units
    /// of a refused function stay in `kernels`: the module declares every
    /// entry the artifact carries, so dropping units after codegen would make
    /// the backend reject the whole module. The dispatcher fails a call to a
    /// refused function closed with the reason instead.
    pub refused: BTreeMap<MirFunctionId, String>,
    /// Ordered launch occurrences from `DeviceProgram::launches` preserved for runtime
    /// prepared-region handoff and dispatch tracing.
    pub launches: Vec<LaunchUnit>,
    /// Validated program-level semantic sidecar (`DeviceSemantics`) retained from
    /// `device_program_with_scoped_emissions`.
    pub semantics: DeviceSemantics,
    /// Context-free prepared submission regions derived from `semantics`.
    pub prepared_regions: Vec<PreparedRegion>,
    /// Caller-scoped prepared regions (`derive_prepared_regions_for_caller`), validated
    /// during image construction for each host caller or ordering scope.
    pub caller_regions: BTreeMap<MirFunctionId, Vec<PreparedRegion>>,
}

/// Clone and hand each entry's fault sites to the supplied installer in sorted key order.
///
/// Intended for the dispatcher's `set_fault_sites`; empty maps invoke nothing. Site order within
/// each row is preserved and the input is unchanged. The callback owns each cloned row; its
/// side effects and any panic propagate without rollback.
pub fn install_fault_sites(
    sites: &BTreeMap<String, Vec<FaultSite>>,
    mut set: impl FnMut(&str, Vec<FaultSite>),
) {
    for (entry, sites) in sites {
        set(entry, sites.clone());
    }
}

/// Host argument origin for one device `StorageBuffer` resource (`unit.resources[slot]`).
///
/// Direct parameters carry `(param_index, None)` where `param_index` indexes the call's
/// non-lane argument slice. Flattened `class` tensor fields carry `(param_index, Some(field))`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceSource {
    /// Non-lane parameter index in the host call's `args` slice.
    pub param_index: usize,
    /// Class tensor field name when this buffer came from a flattened `class` parameter.
    pub field: Option<Symbol>,
}

/// One genus (struct) parameter of a lane-form kernel and its resolved byte
/// layout. The layout is the law of `radix_mir::resolve_struct_layout`; the
/// dispatcher packs the argument bytes from it (`element::pack_genus`) and
/// unpacks a readback through `element::unpack_genus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenusArg {
    /// The parameter's own resource binding.
    pub binding: u32,
    /// Non-lane parameter index in the host call's `args` slice.
    pub param_index: usize,
    /// The resolved little-endian field layout of the struct.
    pub layout: MirStructLayout,
}

/// Staging area joining backend reflection with facts recognized from the same typed MIR.
///
/// Entry-keyed rows use the launch entry symbol; function-keyed proofs are kept apart. Empty or
/// missing optional rows mean no recorded fact, not a successful proof of an empty footprint.
#[derive(Default)]
struct ReflectedArgs {
    /// Auxiliary extent arguments in binding order, keyed by entry.
    extents: BTreeMap<String, Vec<ExtentArg>>,
    /// Resolved by-value struct layouts in binding order, keyed by entry.
    genus: BTreeMap<String, Vec<GenusArg>>,
    /// Reflected fault-site decoding rows, keyed by entry.
    faults: BTreeMap<String, Vec<FaultSite>>,
    /// Optional partition range binding for each physical entry that declares it.
    lane_ranges: BTreeMap<String, u32>,
    /// Origin/stride argument descriptors for partition-local buffers, keyed by entry.
    slab_origins: BTreeMap<String, Vec<MirSlabOriginBinding>>,
    /// Proven write slices for selected device-form functions.
    write_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneWriteMap>>,
    /// Prefix-group bindings requiring full-source coverage.
    group_full_writes: BTreeMap<MirFunctionId, BTreeSet<u32>>,
    /// Proven conservative read windows for selected device-form functions.
    read_maps: BTreeMap<MirFunctionId, Vec<radix_mir::abi::LaneReadMap>>,
    /// Source resource bindings recognized as exact i32 identity sums.
    identity_sums: BTreeMap<MirFunctionId, u32>,
    /// Per entry, the source local of each storage-buffer resource, in
    /// resource order: the row that maps a function parameter to the buffer
    /// its kernel binds. A `None` slot has no associated MIR local.
    source_locals: BTreeMap<String, Vec<Option<MirLocalId>>>,
    /// Per entry, host `(param_index, field)` source of each storage-buffer resource.
    resource_sources: BTreeMap<String, Vec<Option<ResourceSource>>>,
}

/// Function ID and display reason for an image-admission omission.
///
/// IDs belong to the lowered package; reasons flatten per-candidate diagnostics for call-time
/// reporting and must not be treated as structured diagnostic identities or parsed as data.
pub type Omission = (MirFunctionId, String);

/// Wall-clock stage durations for the final successful artifact build, in whole nanoseconds.
///
/// Details exclude failed whole-image attempts and individual admission retries (the outer image
/// wall clock includes them). Source-kernel construction rows exclude shared shape folding and
/// wiring, and aggregate specializations with the same source name. CPU emission includes
/// reflection and the image token; no GPU image emits a module, so its emission time is zero.
/// Default zeros also describe no program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceImageTiming {
    /// Exclusive construction time by source kernel; excludes shared work and emission.
    pub kernel_construction_ns: BTreeMap<String, u64>,
    /// Host time spent emitting the backend artifact, in nanoseconds.
    pub emission_ns: u64,
    /// Host time spent compiling an emitted device module, in nanoseconds; always zero because no
    /// image compiles a module: KIR prints it and the session compiles that.
    pub ptx_compile_ns: u64,
}

/// The joined message lines of a diagnostic batch: the per-kernel omission
/// prose (why one kernel was left out of the image), never a typed cause —
/// those travel out as diagnostics unchanged.
fn diagnostics_reason(diagnostics: &[Diagnostic]) -> String {
    diagnostics
        .iter()
        .map(|diagnostic| diagnostic.message.clone())
        .collect::<Vec<_>>()
        .join("; ")
}

/// Wrap one unstructured emission/reflection/tool failure as `E_DEVICE_DESCRIPTOR`.
///
/// Structured constructor diagnostics bypass this helper; converting one to a string here would
/// lose its issue and named arguments. This helper does not print or preserve other issue IDs.
fn image_failure(reason: String) -> Vec<Diagnostic> {
    vec![Diagnostic::from_id_bridged_with_message(
        radix_diagnostics::DiagnosticId::DeviceDescriptorInvalid,
        reason,
    )]
}

/// One lowered image before the per-function split: the program, semantic sidecar,
/// artifact bytes, reflected per-entry facts, build timing, CPU lane image,
/// emissions, KIR ownership, and recognized step-function IDs.
struct AdmittedImage {
    program: DeviceProgram,
    semantics: DeviceSemantics,
    artifact: Vec<u8>,
    reflected: ReflectedArgs,
    timing: DeviceImageTiming,
    cpu: Option<Arc<CpuImage>>,
    emissions: BTreeMap<String, radix_kir_lower::KernelEmission>,
    kir_owned: BTreeSet<String>,
    step_ids: Vec<MirFunctionId>,
}

/// The reflection of each kernel of `kernels` that KIR owns, derived from the emission KIR
/// lowers (its body, signature and, for a decomposed group, its type table).
pub fn kir_owned_reflections<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    kernels: &[KernelUnit],
    emissions: &BTreeMap<String, radix_kir_lower::KernelEmission>,
    kir_owned: &BTreeSet<String>,
) -> Result<Vec<MirKernelReflection>, String> {
    let lowered = lowered.into();
    let validation = lowered.validated.validation();
    let mut reflections = Vec::new();
    for unit in kernels
        .iter()
        .filter(|unit| kir_owned.contains(&unit.entry))
    {
        let emission = emissions
            .get(&unit.entry)
            .ok_or_else(|| format!("kernel '{}' has no emitted body", unit.entry))?;
        let restored = emission
            .types
            .clone()
            .map(TypeTable::from_snapshot)
            .transpose()
            .map_err(|error| format!("kernel '{}' type table: {error}", unit.entry))?;
        let scoped = restored.as_ref().map(|types| validation.with_types(types));
        let context = scoped.as_ref().unwrap_or(validation);
        reflections.push(
            MirKernelReflection::for_device_unit(
                unit.entry.clone(),
                &emission.function,
                &emission.signature,
                context,
                unit.launch.workgroup,
            )
            .map_err(|error| format!("kernel '{}' reflection: {}", unit.entry, error.message))?,
        );
    }
    Ok(reflections)
}

/// Construct using candidate `metadata`, shape-fold, emit, and collect companion binding facts.
///
/// `metadata` and `companions` must belong to `lowered`; recognized training facts remain inputs
/// to shared construction independently of this candidate map. `Ok(None)` means the wrapper
/// found no device body or construction produced no kernel. It is not a failed emission.
///
/// Constructor diagnostics propagate unchanged. Shape-fold, reflection/layout, CPU image,
/// backend, and timer-overflow failures become descriptor diagnostics. No dispatcher or device
/// work is started.
fn lower_admitted(
    lowered: MirDeviceUnitView<'_, '_>,
    metadata: &MirDeviceFunctionMetadataMap,
    companions: &radix_mir::device::MirCompanionMap,
    backend: DeviceImageBackend,
    _gpu_library: Option<&Path>,
    reached: Option<&std::collections::HashSet<MirFunctionId>>,
) -> Result<Option<AdmittedImage>, Vec<Diagnostic>> {
    // The resident transposed-view product is shared by the Metal, CUDA and CPU build choices,
    // including the spanned CUDA image: a one-row product splits over the weight's rows (the
    // output columns), so the weight is a row slab and no transpose temporary is written. The
    // spanned Metal image keeps the transpose as its own recipe. The CPU product emitter reads
    // the out-major right operand natively on non-square inputs for parameter and computed
    // sources (`companion_transpose_native_` in radix-kir-lower).
    let mut kernel_construction_ns = BTreeMap::new();
    let mut observe = |id: MirFunctionId, elapsed: std::time::Duration| {
        let name = lowered
            .validated
            .function_by_id(id)
            .and_then(|function| function.name)
            .map_or_else(
                || id.0.to_string(),
                |name| lowered.interner.resolve(name).to_owned(),
            );
        let total = kernel_construction_ns.entry(name).or_insert(0_u64);
        *total = total.saturating_add(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
    };
    // A paired regression holds materialized policies for its control image;
    // production builds keep the policies chosen here.
    let folds = fold_override::current(fold_override::DeviceFoldPolicies {
        pointwise: Default::default(),
        resident_transposes: if matches!(
            backend,
            DeviceImageBackend::Metal
                | DeviceImageBackend::Cuda
                | DeviceImageBackend::CudaSpanned
                | DeviceImageBackend::Amd
                | DeviceImageBackend::Cpu
        ) {
            radix_kir_lower::device_program::ResidentTransposePolicy::Fold
        } else {
            radix_kir_lower::device_program::ResidentTransposePolicy::PermuteSwapOnly
        },
    });
    let Some((program, semantics, step_ids, emissions)) =
        super::program::device_program_with_scoped_emissions(
            lowered.validated,
            lowered.interner,
            companions,
            metadata,
            &radix_kir_lower::device_program::DeviceProgramBuildOptions {
                // Every single-device backend plans the shared-input GEMV fold as
                // one launch spanning all outputs within its target grid limit;
                // spanned images keep the decomposed products (a fused program
                // runs on the first partition).
                shared_input_gemv: matches!(
                    backend,
                    DeviceImageBackend::Metal
                        | DeviceImageBackend::Cpu
                        | DeviceImageBackend::Cuda
                        | DeviceImageBackend::Amd
                ),
                shared_input_gemv_grid_limit: match backend {
                    DeviceImageBackend::Metal => {
                        radix_kir_lower::device_program::SharedInputGemvGridLimit::for_target(
                            &radix_kir::Target::metal(),
                        )
                    }
                    DeviceImageBackend::Cpu => {
                        radix_kir_lower::device_program::SharedInputGemvGridLimit::for_target(
                            &radix_kir::Target::cranelift(),
                        )
                    }
                    DeviceImageBackend::Cuda => {
                        radix_kir_lower::device_program::SharedInputGemvGridLimit::for_target(
                            &radix_kir::Target::nvptx_sm80(),
                        )
                    }
                    DeviceImageBackend::Amd => {
                        radix_kir_lower::device_program::SharedInputGemvGridLimit::for_target(
                            &radix_kir::Target::amdgcn_gfx942(),
                        )
                    }
                    _ => None,
                },
                resident_transposes: folds.resident_transposes,
                pointwise_fusion: folds.pointwise,
                // A product or row operation launches bare (the KIR recipes): the computation
                // fused around it is its own kernel, which KIR owns too.
                split_recipes: true,
            },
            Some(&mut observe),
            reached,
        )?
    else {
        return Ok(None);
    };
    if program.kernels.is_empty() {
        return Ok(None);
    }
    // Each kernel's emitted body and signature, by entry, taken before any
    // later pass reshapes the program: KIR lowering reads them.
    let emissions: BTreeMap<String, radix_kir_lower::KernelEmission> = program
        .kernels
        .iter()
        .map(|kernel| kernel.entry.clone())
        .zip(emissions)
        .collect();
    // Every launch image owns every kernel: KIR prints its body and the session launches that,
    // so the image carries no old-emitter body for any of them.
    let kir_owned: BTreeSet<String> = program
        .kernels
        .iter()
        .map(|kernel| kernel.entry.clone())
        .collect();
    // The same shape fold the section path runs, so each kernel body is folded
    // exactly as it was planned.
    let kernel_ids: BTreeSet<MirFunctionId> = program
        .kernels
        .iter()
        .map(|kernel| kernel.function)
        .collect();
    let folded = radix_kir_lower::fold_validated_device_program(lowered.validated, &kernel_ids)
        .map_err(|error| image_failure(format!("shape fold: {}", error.message)))?;

    let mut cpu = None;
    let (bytes, mut reflected, mut timing) = match backend {
        DeviceImageBackend::Cpu => {
            // The CPU launches only through KIR: every kernel is the image's own, reflected from
            // its emission like a CUDA kernel, and no kernel is bound to a native-body ABI here.
            // The image is the token the session's KIR stages are installed under.
            let emission_start = std::time::Instant::now();
            let reflected = reflect_args(
                lowered,
                &kir_owned_reflections(lowered, &program.kernels, &emissions, &kir_owned)
                    .map_err(image_failure)?,
            )
            .map_err(image_failure)?;
            let image = Arc::new(
                cpu_image(&folded, Vec::new(), lowered.interner.clone()).map_err(image_failure)?,
            );
            let bytes = image.artifact();
            cpu = Some(image);
            (
                bytes,
                reflected,
                DeviceImageTiming {
                    emission_ns: elapsed_nanoseconds(emission_start.elapsed())
                        .map_err(image_failure)?,
                    ptx_compile_ns: 0,
                    ..DeviceImageTiming::default()
                },
            )
        }
        // Metal, CUDA (single and spanned) and AMD launch only through KIR: the image owns every
        // kernel, so no old emitter runs and the image carries no support source either. The
        // module is empty (the session compiles each printed KIR module itself), and the
        // reflection comes from the emissions KIR lowers. A spanned image binds no lane range or
        // slab origin through an emitter: KIR states each spanned stage's window itself.
        DeviceImageBackend::Metal
        | DeviceImageBackend::MetalSpanned
        | DeviceImageBackend::Cuda
        | DeviceImageBackend::CudaSpanned
        | DeviceImageBackend::Amd => {
            let reflected = reflect_args(
                lowered,
                &kir_owned_reflections(lowered, &program.kernels, &emissions, &kir_owned)
                    .map_err(image_failure)?,
            )
            .map_err(image_failure)?;
            (Vec::new(), reflected, DeviceImageTiming::default())
        }
    };
    collect_lane_maps(lowered, &program, &folded, &mut reflected);
    timing.kernel_construction_ns = kernel_construction_ns;
    Ok(Some(AdmittedImage {
        program,
        semantics,
        artifact: bytes,
        reflected,
        timing,
        cpu,
        emissions,
        kir_owned,
        step_ids,
    }))
}

/// Recover lane-relative read/write facts for device images.
///
/// `program` and `folded` must refer to the same function IDs. Lane-grid kernels get their proven
/// lane-local write maps so split advice and the CPU engine can reason about each chunk's slice
/// instead of assuming whole-buffer writes. If write recognition declines, the kernel stays
/// unmapped and follows the conservative whole-buffer path. This is analysis metadata only; it
/// does not alter emitted code or infer a fallback when recognition declines.
fn collect_lane_maps(
    lowered: MirDeviceUnitView<'_, '_>,
    program: &DeviceProgram,
    folded: &radix_mir::ValidatedMir<'_>,
    reflected: &mut ReflectedArgs,
) {
    for unit in &program.kernels {
        let Some(function) = folded.function_by_id(unit.function) else {
            continue;
        };
        let Ok(signature) =
            MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                function,
                folded.validation(),
                lowered.interner,
            )
        else {
            continue;
        };
        if matches!(
            &unit.plan,
            CollectionKernelPlan::LaneGrid {
                group_outer_axes: Some(_),
                ..
            }
        ) {
            reflected.group_full_writes.insert(
                unit.function,
                radix_kir_lower::group_write_scope::full_domain_writes(function, &signature),
            );
        }
        match &unit.plan {
            CollectionKernelPlan::LaneGrid {
                source_resource,
                head_axes,
                ..
            } if head_axes.is_empty() => {
                let source = source_resource
                    .and_then(|index| {
                        signature
                            .resources_by_binding()
                            .filter(|resource| {
                                resource.kind == MirKernelResourceKind::StorageBuffer
                            })
                            .nth(index)
                    })
                    .and_then(|resource| resource.source_local);
                if let Some(source) = source {
                    if let Some(maps) = radix_mir::abi::lane_write_maps(
                        function,
                        folded.validation(),
                        &signature,
                        source,
                    ) {
                        reflected.write_maps.insert(unit.function, maps);
                    }
                    if let Some(maps) = radix_mir::abi::lane_read_maps(
                        function,
                        folded.validation(),
                        &signature,
                        source,
                    ) {
                        reflected.read_maps.insert(unit.function, maps);
                    }
                }
            }
            CollectionKernelPlan::GridReduce { .. } => {
                if let Some(binding) = radix_mir::abi::lane_identity_sum(
                    function,
                    folded.validation(),
                    &signature,
                    folded.program(),
                ) {
                    reflected.identity_sums.insert(unit.function, binding);
                }
            }
            _ => {}
        }
    }
}

/// Project artifact reflection into entry-keyed layouts, extents, local origins, and fault sites.
///
/// Genus byte widths must match struct layouts resolved in `lowered`'s validation context or a
/// reason string is returned. Data-buffer local rows preserve reflection order; genus/extent
/// rows use binding order. Other optional rows are omitted when empty. Per-function access and
/// identity-sum proofs are filled separately after this projection, not inferred from reflection.
fn reflect_args(
    lowered: MirDeviceUnitView<'_, '_>,
    kernels: &[MirKernelReflection],
) -> Result<ReflectedArgs, String> {
    let mut reflected = ReflectedArgs::default();
    for kernel in kernels {
        let dispatch_locals: Vec<MirLocalId> = lowered
            .validated
            .function_by_id(kernel.function)
            .map(|function| {
                function
                    .params
                    .iter()
                    .filter(|param| param.mode != radix_mir::MirParamMode::Lane)
                    .map(|param| param.local)
                    .collect()
            })
            .unwrap_or_default();
        let param_index_of = |local: Option<MirLocalId>| {
            local.and_then(|local| dispatch_locals.iter().position(|param| *param == local))
        };
        let mut genus: Vec<GenusArg> = Vec::new();
        for resource in &kernel.resources {
            if matches!(resource.kind, MirKernelResourceKind::StructParam { .. }) {
                let layout = if let Some(fields) = resource.uniform_fields() {
                    radix_mir::resolve_struct_uniform_layout(
                        resource.element_ty,
                        lowered.validated.validation(),
                        fields,
                    )
                } else {
                    radix_mir::resolve_struct_layout(
                        resource.element_ty,
                        lowered.validated.validation(),
                    )
                }
                .map_err(|refusal| {
                    format!(
                        "kernel '{}' genus parameter: {}",
                        kernel.entry_name,
                        refusal.reason()
                    )
                })?;
                if !matches!(resource.kind, MirKernelResourceKind::StructParam { size_bytes } if size_bytes == layout.size)
                {
                    return Err(format!(
                        "kernel '{}' genus parameter: resource width disagrees with the layout size",
                        kernel.entry_name
                    ));
                }
                let param_index = param_index_of(resource.source_local).ok_or_else(|| {
                    format!(
                        "kernel '{}' genus parameter: missing source parameter index",
                        kernel.entry_name
                    )
                })?;
                genus.push(GenusArg {
                    binding: resource.binding,
                    param_index,
                    layout,
                });
            }
        }
        if !genus.is_empty() {
            genus.sort_by_key(|arg| arg.binding);
            reflected.genus.insert(kernel.entry_name.clone(), genus);
        }
        // Unit resources are in binding order, whereas reflection can list the primary
        // input before an output at a lower binding (an in-place lane kernel, for example).
        // Keep the local identity row aligned with the units it is zipped with below.
        let mut storage: Vec<_> = kernel
            .resources
            .iter()
            .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
            .collect();
        storage.sort_by_key(|resource| resource.binding);
        let sources: Vec<Option<ResourceSource>> = storage
            .iter()
            .map(|resource| {
                param_index_of(resource.source_local).map(|param_index| ResourceSource {
                    param_index,
                    field: resource.source_field(),
                })
            })
            .collect();
        if sources.iter().any(Option::is_some) {
            reflected
                .resource_sources
                .insert(kernel.entry_name.clone(), sources);
        }
        let locals: Vec<Option<MirLocalId>> = storage
            .into_iter()
            .map(|resource| resource.source_local)
            .collect();
        if !locals.is_empty() {
            reflected
                .source_locals
                .insert(kernel.entry_name.clone(), locals);
        }
        let extents = reflected_extents(kernel);
        if !extents.is_empty() {
            reflected.extents.insert(kernel.entry_name.clone(), extents);
        }
        if let Some(binding) = kernel.lane_range_binding {
            reflected
                .lane_ranges
                .insert(kernel.entry_name.clone(), binding);
        }
        if !kernel.slab_origin_bindings.is_empty() {
            reflected.slab_origins.insert(
                kernel.entry_name.clone(),
                kernel.slab_origin_bindings.clone(),
            );
        }
        if !kernel.fault_sites.is_empty() {
            reflected.faults.insert(
                kernel.entry_name.clone(),
                kernel
                    .fault_sites
                    .iter()
                    .map(|site| FaultSite {
                        id: site.id,
                        kind: match site.kind {
                            MirFaultKind::Fatal => FaultKind::Fatal,
                            MirFaultKind::Recoverable => FaultKind::Recoverable(site.text.clone()),
                        },
                        text: site.text.clone(),
                    })
                    .collect(),
            );
        }
    }
    Ok(reflected)
}

/// Project extent resources into their binding-ordered dispatcher descriptors.
///
/// Axis extents retain their tensor binding and axis. Element-count resources use
/// `ELEMENT_COUNT_AXIS`; legacy runtime extent uses the first output storage buffer's whole
/// count, never the fault record. A runtime extent with no such buffer is skipped. Empty means
/// no resource projected to an extent; binding numbers are used for sorting, not retained.
fn reflected_extents(kernel: &MirKernelReflection) -> Vec<ExtentArg> {
    let mut args: Vec<(u32, ExtentArg)> = kernel
        .resources
        .iter()
        .filter_map(|resource| match resource.kind {
            MirKernelResourceKind::TensorAxisExtent {
                tensor_binding,
                axis,
            } => Some((
                resource.binding,
                ExtentArg {
                    tensor_binding,
                    axis,
                },
            )),
            MirKernelResourceKind::TensorElementCount { tensor_binding } => Some((
                resource.binding,
                ExtentArg {
                    tensor_binding,
                    axis: ELEMENT_COUNT_AXIS,
                },
            )),
            // A scalar-shaped kernel (count-one input and output) guards on a
            // runtime element count: the written tensor's whole element count.
            // The fault record is also an `Output` resource; only the data
            // buffer is the written tensor.
            MirKernelResourceKind::RuntimeExtent => kernel
                .resources
                .iter()
                .find(|output| {
                    output.role == MirKernelResourceRole::Output
                        && output.kind == MirKernelResourceKind::StorageBuffer
                })
                .map(|output| {
                    (
                        resource.binding,
                        ExtentArg {
                            tensor_binding: output.binding,
                            axis: ELEMENT_COUNT_AXIS,
                        },
                    )
                }),
            _ => None,
        })
        .collect();
    if args.is_empty() {
        return Vec::new();
    }
    args.sort_by_key(|(binding, _)| *binding);
    args.into_iter().map(|(_, arg)| arg).collect()
}

/// Build an image and omission list from a lowered package, without requiring `[device]`.
///
/// See [`device_image_for_lowered_in`] for admission, backend, timing, and coherence contracts.
/// `gpu_library` is the toolkit path the run route selects (CUDA: the libdevice file; AMD: the
/// ROCm device-library directory); no image reads it because no image invokes a compiler, and
/// `None` lets the toolchain layer locate it for the session. Empty images are returned normally
/// when no program remains.
///
/// # Errors
/// Returns final whole-image construction/emission diagnostics after per-candidate retries.
/// Individually refused candidates instead contribute display reasons in the omission list.
///
/// # Panics
/// Inherits the shared constructor's internal consistency assertions for incoherent companion
/// inputs or buffers; the lowered package and its side tables must describe one snapshot.
pub fn device_image_for_lowered<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    backend: DeviceImageBackend,
    gpu_library: Option<&Path>,
) -> Result<(DeviceImage, Vec<Omission>, DeviceImageTiming), Vec<Diagnostic>> {
    device_image_for_lowered_in(
        lowered.into(),
        backend,
        gpu_library,
        radix_kir::Determinism::Bounded,
        None,
    )
    .map(|(image, omissions, timing, _)| (image, omissions, timing))
}

/// Build an artifact with its dispatch facts for a program run under `determinism`.
///
/// Uses `lowered`'s validated MIR, interner, companions, and metadata together. Metal requirement
/// refusals are removed before emission. On a failed combined build, remaining compute candidates
/// are retried individually in ID order; failed candidates become omissions, then the survivors
/// are rebuilt together. The final diagnostics are returned if that rebuild still fails. Unsupported
/// sequence argument/tuple binding keeps the units but adds a `refused` row for call-time failure.
///
/// Every launch image owns every kernel, so `determinism` does not change ownership here; the
/// session builds its KIR programs under the same determinism it passes. `gpu_library` is retained
/// for the run route's toolchain selection, but no image invokes a compiler.
///
/// The result owns the image, per-function omission reasons, final-build stage timings, and
/// recognized step-function IDs from the final admitted build. When `entries` is supplied,
/// device metadata follows reachable functions and companion relations keep reachable endpoints.
/// Indirect calls conservatively keep the whole package; without the call-graph feature, all are
/// retained.
/// Kernel sequences preserve per-function order; optional facts may be absent when recognition
/// was inapplicable or failed. An empty artifact/unit list with zero timings means no program,
/// while a CPU, Metal, CUDA or AMD image owns every admitted kernel and holds no emitted module
/// text (the CPU image holds only the token its KIR stages install under). Inputs are not mutated;
/// no driver module compilation, upload, or launch occurs here.
///
/// # Errors
/// Preserves structured final constructor diagnostics; shape-fold, emission, reflection/layout,
/// CPU image, or duration-overflow failures become `E_DEVICE_DESCRIPTOR`.
/// Per-candidate omission text is not a substitute for those structured failures.
///
/// # Panics
/// Inherits shared-constructor consistency assertions for selected functions and buffers.
pub fn device_image_for_lowered_in<'b, 'a: 'b>(
    lowered: impl Into<MirDeviceUnitView<'b, 'a>>,
    backend: DeviceImageBackend,
    gpu_library: Option<&Path>,
    _determinism: radix_kir::Determinism,
    _entries: Option<&[MirFunctionId]>,
) -> Result<
    (
        DeviceImage,
        Vec<Omission>,
        DeviceImageTiming,
        Vec<MirFunctionId>,
    ),
    Vec<Diagnostic>,
> {
    let lowered = lowered.into();
    let all = lowered.device_function_metadata;
    let mut omitted: Vec<Omission> = Vec::new();
    let mut metadata = all.clone();
    let mut companions = lowered.companions.clone();
    #[cfg(feature = "mir-clif")]
    let reached =
        _entries.map(|entries| crate::session::reachable_device_functions(lowered, entries));
    #[cfg(not(feature = "mir-clif"))]
    let reached: Option<std::collections::HashSet<MirFunctionId>> = None;
    #[cfg(feature = "mir-clif")]
    if let Some(reached) = &reached {
        metadata.retain(|id, _| reached.contains(id));
        let program = lowered.validated.program();
        companions = radix_mir::device::MirCompanionMap::default();
        for relation in lowered.companions.iter() {
            if program.functions.iter().any(|function| {
                reached.contains(&function.id)
                    && (function.source == Some(relation.primal)
                        || function.source == Some(relation.companion))
            }) {
                companions.insert(relation.clone());
            }
        }
    }
    // A kernel Metal's inferred requirement row refuses is omitted by name, so a call to it
    // fails closed.
    if matches!(
        backend,
        DeviceImageBackend::Metal | DeviceImageBackend::MetalSpanned
    ) {
        for (id, reason) in super::metal_refused_kernels(lowered) {
            if metadata.remove(&id).is_some() {
                omitted.push((id, reason));
            }
        }
    }
    let backward: BTreeSet<MirFunctionId> = companions
        .iter()
        .filter(|entry| entry.device_resident)
        .filter_map(|entry| {
            lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|function| function.source == Some(entry.companion))
                .map(|function| function.id)
        })
        .collect();

    let mut built = lower_admitted(
        lowered,
        &metadata,
        &companions,
        backend,
        gpu_library,
        reached.as_ref(),
    );
    if built.is_err() {
        let mut candidates: Vec<MirFunctionId> = lowered
            .validated
            .program()
            .functions
            .iter()
            .filter(|function| function.shader_stage == Some(MirKernelShaderStage::Compute))
            .map(|function| function.id)
            .filter(|id| metadata.contains_key(id))
            .collect();
        candidates.sort();
        for id in candidates {
            let mut alone = MirDeviceFunctionMetadataMap::default();
            if let Some(row) = all.get(&id) {
                alone.insert(id, *row);
            }
            // The per-kernel retry names why one kernel was left out; the
            // prose list is the omission reason, never the typed cause of a
            // whole-image failure (that propagates below, unchanged).
            if let Err(diagnostics) = lower_admitted(
                lowered,
                &alone,
                &companions,
                backend,
                gpu_library,
                reached.as_ref(),
            ) {
                metadata.remove(&id);
                omitted.push((id, diagnostics_reason(&diagnostics)));
            }
        }
        built = lower_admitted(
            lowered,
            &metadata,
            &companions,
            backend,
            gpu_library,
            reached.as_ref(),
        );
    }
    let built = built?;

    let Some(AdmittedImage {
        program,
        semantics,
        artifact,
        mut reflected,
        timing,
        cpu,
        emissions,
        kir_owned,
        step_ids,
    }) = built
    else {
        return Ok((
            DeviceImage {
                artifact: Vec::new(),
                #[cfg(feature = "test-device")]
                entries: Vec::new(),
                kernels: Vec::new(),
                entry_sources: BTreeMap::new(),
                emissions: BTreeMap::new(),
                kir_owned: BTreeSet::new(),
                backward: BTreeSet::new(),
                extents: BTreeMap::new(),
                empty_reductions: BTreeMap::new(),
                result_layouts: BTreeMap::new(),
                virtual_point_results: BTreeMap::new(),
                genus_layouts: BTreeMap::new(),
                resource_sources: BTreeMap::new(),
                fault_sites: BTreeMap::new(),
                cpu: None,
                lane_ranges: BTreeMap::new(),
                slab_origins: BTreeMap::new(),
                write_maps: BTreeMap::new(),
                group_full_writes: BTreeMap::new(),
                read_maps: BTreeMap::new(),
                identity_sums: BTreeMap::new(),
                param_buffers: BTreeMap::new(),
                mut_params: BTreeMap::new(),
                return_shapes: BTreeMap::new(),
                result_buffers: BTreeMap::new(),
                refused: BTreeMap::new(),
                launches: Vec::new(),
                semantics: DeviceSemantics::default(),
                prepared_regions: Vec::new(),
                caller_regions: BTreeMap::new(),
            },
            omitted,
            DeviceImageTiming::default(),
            Vec::new(),
        ));
    };

    let launches = program.launches.clone();
    let launch_ids: Vec<LaunchId> = launches.iter().map(|launch| launch.id).collect();
    let prepared_regions = if launch_ids.is_empty() {
        Vec::new()
    } else {
        semantics.derive_prepared_regions(&launch_ids)
    };
    let mut callers: BTreeSet<MirFunctionId> = semantics
        .ordering_dependencies
        .iter()
        .map(|edge| edge.caller)
        .collect();
    callers.extend(program.loop_launches.values().map(|launch| launch.caller));
    let device_kernel_ids: Vec<MirFunctionId> =
        program.kernels.iter().map(|unit| unit.function).collect();
    for call in radix_kir_lower::boundary_abi::derive_boundary_calls(
        lowered.validated.program(),
        &device_kernel_ids,
    ) {
        callers.insert(call.host);
    }
    let mut caller_regions: BTreeMap<MirFunctionId, Vec<PreparedRegion>> = BTreeMap::new();
    if !launch_ids.is_empty() {
        for caller in callers {
            let scoped = semantics.derive_prepared_regions_for_caller(caller, &launch_ids);
            semantics
                .validate_regions_for_caller(caller, &launch_ids, &scoped)
                .map_err(|error| {
                    image_failure(format!("caller f{} prepared regions: {error}", caller.0))
                })?;
            caller_regions.insert(caller, scoped);
        }
    }

    let mut per_function: BTreeMap<MirFunctionId, Vec<KernelUnit>> = BTreeMap::new();
    for unit in program.kernels {
        per_function.entry(unit.function).or_default().push(unit);
    }
    let mut kernels = Vec::new();
    for (function, units) in per_function {
        // A decomposed function is one ordered kernel sequence: its units
        // stay in program order and the dispatcher runs them back to back.
        kernels.extend(units.into_iter().map(|unit| (function, unit)));
    }
    let entry_sources: BTreeMap<String, String> = kernels
        .iter()
        .flat_map(|(function, unit)| {
            let source = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|item| item.id == *function)
                .map_or_else(
                    || function.0.to_string(),
                    |item| radix_mir::kernel_entry_name(item, lowered.interner),
                );
            // Every symbol the unit launches carries its origin's source, not just the base
            // entry: a staged combine or scan name and a matmul class would otherwise be
            // recorded without attribution.
            launched_entries(unit)
                .into_iter()
                .map(move |entry| (entry, source.clone()))
        })
        .collect();
    #[cfg(feature = "test-device")]
    let entries = kernels.iter().map(|(_, unit)| unit.entry.clone()).collect();
    let TakenReflectedArgs {
        extents,
        genus_layouts,
        resource_sources,
        fault_sites,
    } = take_reflected_args(&mut reflected, &kernels);
    let lane_ranges = std::mem::take(&mut reflected.lane_ranges);
    let slab_origins = std::mem::take(&mut reflected.slab_origins);
    let source_locals = std::mem::take(&mut reflected.source_locals);
    let mut param_buffers: BTreeMap<MirFunctionId, Vec<Option<BufferId>>> = BTreeMap::new();
    let mut mut_params: BTreeMap<MirFunctionId, Vec<bool>> = BTreeMap::new();
    // The local row beside the parameter row: which program buffer the unit
    // sequence produced for each source local. It resolves a decomposed
    // function's return tuple below.
    let mut local_buffers: BTreeMap<(MirFunctionId, MirLocalId), BufferId> = BTreeMap::new();
    for (function, unit) in &kernels {
        let Some(locals) = source_locals.get(&unit.entry) else {
            continue;
        };
        let Some(function_item) = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|function_item| function_item.id == *function)
        else {
            continue;
        };
        mut_params.entry(*function).or_insert_with(|| {
            function_item
                .params
                .iter()
                .map(|param| param.mode == radix_mir::MirParamMode::MutRef)
                .collect()
        });
        let row = param_buffers
            .entry(*function)
            .or_insert_with(|| vec![None; function_item.params.len()]);
        for (resource, local) in unit.resources.iter().zip(locals) {
            let Some(local) = local else {
                continue;
            };
            let Some(position) = function_item
                .params
                .iter()
                .position(|param| param.local == *local)
            else {
                continue;
            };
            if let Some(slot) = row.get_mut(position) {
                // First binding wins: when several units of the sequence bind
                // one parameter, the first unit's buffer is the one kept.
                slot.get_or_insert(resource.buffer.id);
            }
        }
        for (resource, local) in unit.resources.iter().zip(locals) {
            if let Some(local) = local {
                local_buffers
                    .entry((*function, *local))
                    .or_insert(resource.buffer.id);
            }
        }
    }
    let types = lowered.validated.validation().types.as_table();
    let return_shapes = lowered
        .validated
        .program()
        .functions
        .iter()
        .map(|function| {
            let return_ty = function.return_ty.semantic_id();
            // A whole-grid arg reduction returns `tuple<..> ∪ none`: the optional wrapper
            // hides the tuple from a direct `Type::Tuple` read, and the shape would fall to
            // `Value` and reject the dispatched tuple. Look through the nullable inner type.
            let inner = match types.get(return_ty) {
                Type::Tuple(elements) => Some((elements.len(), false)),
                Type::Point(space) => types
                    .resolve_space_ref_domain_readonly(space)
                    .ok()
                    .flatten()
                    .map(|domain| (domain.axes.len(), false)),
                _ => types
                    .nullable_inner(return_ty)
                    .and_then(|inner| match types.get(inner) {
                        Type::Tuple(elements) => Some((elements.len(), true)),
                        Type::Point(space) => types
                            .resolve_space_ref_domain_readonly(space)
                            .ok()
                            .flatten()
                            .map(|domain| (domain.axes.len(), true)),
                        _ => None,
                    }),
            };
            let shape = match inner {
                Some((arity, true)) => FunctionReturnShape::OptionalTuple { arity },
                Some((arity, false)) => FunctionReturnShape::Tuple { arity },
                None => FunctionReturnShape::Value,
            };
            (function.id, shape)
        })
        .collect();
    let validation = lowered.validated.validation();
    let mut empty_reductions: BTreeMap<String, EmptyReduction> = BTreeMap::new();
    let mut result_layouts: BTreeMap<String, MirKernelResultLayout> = BTreeMap::new();
    let mut virtual_point_results = BTreeMap::new();
    // Record which whole-grid reductions reduce to the plain empty-source
    // store, so the dispatcher can honor an empty source for them.
    for (function, unit) in &kernels {
        if !matches!(
            unit.plan,
            CollectionKernelPlan::GridReduce {
                group_shape: None,
                ..
            }
        ) {
            continue;
        }
        let empty = source_locals.get(&unit.entry).and_then(|locals| {
            let item = lowered
                .validated
                .program()
                .functions
                .iter()
                .find(|item| item.id == *function)?;
            let optional_result =
                radix_mir::abi::is_optional_result(types, item.return_ty.semantic_id());
            empty_reduction(item, locals, optional_result)
        });
        if let Some(empty) = empty {
            empty_reductions.insert(unit.entry.clone(), empty);
        }
        // The result layout rides beside the empty-source store: the dispatcher
        // assembles a tuple result's cells from it. A layout the kernel ABI
        // refused at signature derivation cannot recur here for a unit that
        // lowered; failing the image keeps that impossibility loud.
        if let Some(item) = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|item| item.id == *function)
        {
            if let Some((reduce, _)) = radix_mir::abi::grid_reduce_node(item)
                && let Some(virtual_domain) = &reduce.virtual_domain
                && matches!(
                    reduce.op,
                    radix_mir::MirReduceOp::ArgMax | radix_mir::MirReduceOp::ArgMin
                )
            {
                let mut payload = types
                    .nullable_inner(item.return_ty.semantic_id())
                    .unwrap_or(item.return_ty.semantic_id());
                let mut seen_aliases = std::collections::HashSet::new();
                while let Type::Alias(_, inner) = types.get(payload) {
                    if !seen_aliases.insert(payload) {
                        break;
                    }
                    payload = *inner;
                }
                if let Type::Point(space) = types.get(payload) {
                    let domain = types
                        .resolve_space_ref_domain_readonly(space)
                        .map_err(|error| image_failure(format!("virtual point domain: {error:?}")))?
                        .ok_or_else(|| {
                            image_failure("virtual point domain is unavailable".to_owned())
                        })?;
                    let mapping =
                        super::VirtualPointResult::new_for_space(&domain, space.clone(), types)
                            .map_err(|error| {
                                image_failure(format!("virtual point result: {error:?}"))
                            })?;
                    if !mapping.matches_extents(&virtual_domain.extents) {
                        return Err(image_failure(
                            "virtual point result domain differs from reduction extents".to_owned(),
                        ));
                    }
                    virtual_point_results.insert(unit.entry.clone(), mapping);
                }
            }
            match MirKernelResultLayout::for_grid_reduce(item, validation) {
                Ok(Some(layout)) => {
                    result_layouts.insert(unit.entry.clone(), layout);
                }
                Ok(None) => {}
                Err(error) => return Err(image_failure(error.message)),
            }
        }
    }
    let mut result_buffers: BTreeMap<MirFunctionId, Vec<BufferId>> = BTreeMap::new();
    let mut refused: BTreeMap<MirFunctionId, String> = BTreeMap::new();
    for function in kernels
        .iter()
        .map(|(function, _)| *function)
        .collect::<BTreeSet<_>>()
    {
        let units: Vec<&KernelUnit> = kernels
            .iter()
            .filter(|(owner, _)| *owner == function)
            .map(|(_, unit)| unit)
            .collect();
        // A single-unit function binds its arguments through the ordinary
        // per-call path; only a decomposed sequence needs the rows below.
        if units.len() < 2 {
            continue;
        }
        let Some(item) = lowered
            .validated
            .program()
            .functions
            .iter()
            .find(|item| item.id == function)
        else {
            continue;
        };
        let arity = tuple_return_arity(item, types);
        let buffers =
            function_result_buffers(item, |local| local_buffers.get(&(function, local)).copied());
        if let Some(reason) = sequence_refusal(&units, &genus_layouts, arity, &buffers) {
            refused.insert(function, reason);
        } else if arity.is_some() {
            result_buffers.insert(function, buffers);
        }
    }
    Ok((
        DeviceImage {
            artifact,
            #[cfg(feature = "test-device")]
            entries,
            kernels,
            entry_sources,
            emissions,
            kir_owned,
            backward,
            extents,
            empty_reductions,
            result_layouts,
            virtual_point_results,
            genus_layouts,
            resource_sources,
            fault_sites,
            cpu,
            lane_ranges,
            slab_origins,
            write_maps: reflected.write_maps,
            group_full_writes: reflected.group_full_writes,
            read_maps: reflected.read_maps,
            identity_sums: reflected.identity_sums,
            param_buffers,
            mut_params,
            return_shapes,
            result_buffers,
            refused,
            launches,
            semantics,
            prepared_regions,
            caller_regions,
        },
        omitted,
        timing,
        step_ids,
    ))
}

/// Entry-keyed reflection retained for units that survived function-level admission.
///
/// Taking these maps removes their rows from the staging area; absent optional rows stay absent.
struct TakenReflectedArgs {
    extents: BTreeMap<String, Vec<ExtentArg>>,
    genus_layouts: BTreeMap<String, Vec<GenusArg>>,
    resource_sources: BTreeMap<String, Vec<Option<ResourceSource>>>,
    fault_sites: BTreeMap<String, Vec<FaultSite>>,
}

/// Remove extents, genus layouts, resource sources, and fault sites for retained entries from
/// `reflected`.
///
/// All result maps use entry symbols, not function IDs. Rows for omitted entries remain in the
/// staging area; a repeated entry can move its row only once. Units must have unique entry
/// symbols so accidental collisions cannot silently merge distinct kernels.
fn take_reflected_args(
    reflected: &mut ReflectedArgs,
    kernels: &[(MirFunctionId, KernelUnit)],
) -> TakenReflectedArgs {
    let extents = kernels
        .iter()
        .filter_map(|(_, unit)| {
            reflected
                .extents
                .remove(&unit.entry)
                .map(|args| (unit.entry.clone(), args))
        })
        .collect();
    let genus_layouts = kernels
        .iter()
        .filter_map(|(_, unit)| {
            reflected
                .genus
                .remove(&unit.entry)
                .map(|args| (unit.entry.clone(), args))
        })
        .collect();
    let resource_sources = kernels
        .iter()
        .filter_map(|(_, unit)| {
            reflected
                .resource_sources
                .remove(&unit.entry)
                .map(|rows| (unit.entry.clone(), rows))
        })
        .collect();
    let fault_sites = kernels
        .iter()
        .filter_map(|(_, unit)| {
            reflected
                .faults
                .remove(&unit.entry)
                .map(|sites| (unit.entry.clone(), sites))
        })
        .collect();
    TakenReflectedArgs {
        extents,
        genus_layouts,
        resource_sources,
        fault_sites,
    }
}

/// Return nonempty tuple arity from the matching type table.
///
/// `None` includes scalars, tensors, structs, and empty tuples; it is not a missing-type marker.
/// `types` must interpret the semantic return-type ID of `function`.
fn tuple_return_arity(function: &radix_mir::MirFunction, types: &TypeTable) -> Option<usize> {
    match types.get(function.return_ty.semantic_id()) {
        Type::Tuple(elements) if !elements.is_empty() => Some(elements.len()),
        _ => None,
    }
}

/// Why a function's unit sequence cannot run as one ordered call, or `None`
/// when the checks below accept it (or when it is not a sequence at all).
/// This checks resource ordering and result-row arity, not complete inter-unit dataflow.
///
/// The dispatcher binds a sequence by program buffer identity: each unit takes
/// its leading `Read` resources from the buffers earlier units produced and
/// writes fresh outputs. A shape outside that law is refused here, with a
/// reason, rather than launched with an unbound or uninitialized buffer:
/// - a `ReadWrite` resource, or a `Read` resource after a non-`Read` one, has
///   no argument in the sequence;
/// - genus (class) parameters are not threaded through the sequence;
/// - a tuple return must resolve every element (`result_row`, in source
///   order) to a program buffer, or the result would be a partial or wrong
///   value.
pub fn sequence_refusal(
    units: &[&KernelUnit],
    genus_layouts: &BTreeMap<String, Vec<GenusArg>>,
    tuple_arity: Option<usize>,
    result_row: &[BufferId],
) -> Option<String> {
    if units.len() < 2 {
        return None;
    }
    for unit in units {
        let mut seen_output = false;
        for resource in &unit.resources {
            match resource.access {
                MirKernelResourceAccess::ReadWrite => {
                    return Some(format!(
                        "unit `{}` binds buffer `{}` read-write, which a unit sequence does not support",
                        unit.entry, resource.buffer.name
                    ));
                }
                MirKernelResourceAccess::Write => seen_output = true,
                MirKernelResourceAccess::Read if seen_output => {
                    return Some(format!(
                        "unit `{}` reads buffer `{}` after a written resource, which a unit sequence does not support",
                        unit.entry, resource.buffer.name
                    ));
                }
                MirKernelResourceAccess::Read => {}
            }
        }
        if genus_layouts
            .get(&unit.entry)
            .is_some_and(|genus| !genus.is_empty())
        {
            return Some(format!(
                "unit `{}` takes genus parameters, which a unit sequence does not support",
                unit.entry
            ));
        }
    }
    let arity = tuple_arity?;
    (result_row.len() != arity).then(|| {
        format!(
            "its {arity}-element return tuple resolves {} elements to unit buffers",
            result_row.len()
        )
    })
}

/// The program buffers of a function's return tuple, in source order.
///
/// The return operand names a constructed tuple (a companion's gradient
/// result) whose fields are locals; each local resolves through the local →
/// buffer row the kernel units established. Any other return, a tuple whose
/// fields are not local-based places, or a field no unit mapped, yields no row. Only the first
/// stored block and first matching construct are inspected, not reaching definitions across the
/// CFG. Field projections are not interpreted: the lookup uses each place's base local only.
/// The caller compares the row against the return type's arity and refuses an incomplete tuple
/// row; equal length alone is not a general proof of returned-value identity.
fn function_result_buffers(
    function: &radix_mir::MirFunction,
    buffer_of: impl Fn(MirLocalId) -> Option<BufferId>,
) -> Vec<BufferId> {
    use radix_mir::{MirOperand, MirPlace, MirStatementKind, MirTerminatorKind};
    let Some(block) = function.blocks.first() else {
        return Vec::new();
    };
    let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
        return Vec::new();
    };
    let returned = match operand {
        MirOperand::Temp(temp) => MirPlace::temp(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => place.clone(),
        _ => return Vec::new(),
    };
    for statement in &block.statements {
        let MirStatementKind::Construct {
            destination,
            aggregate,
        } = &statement.kind
        else {
            continue;
        };
        if destination != &returned {
            continue;
        }
        let mut buffers = Vec::new();
        for field in aggregate.fields.operands() {
            let MirOperand::Place(place) = field else {
                return Vec::new();
            };
            let radix_mir::MirPlaceBase::Local(local) = place.base else {
                return Vec::new();
            };
            let Some(buffer) = buffer_of(local) else {
                return Vec::new();
            };
            buffers.push(buffer);
        }
        return buffers;
    }
    Vec::new()
}

#[cfg(test)]
#[path = "empty_reduction_test.rs"]
mod empty_reduction_test;

#[cfg(all(test, feature = "mir-clif"))]
#[path = "image_selection_test.rs"]
mod image_selection_test;
