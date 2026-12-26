//! Device-program records and pure adapters from kernel ABI facts to static launch geometry.
//!
//! Buffer identity is separate from content version, per-kernel binding, and semantic write
//! generation. Launches refer to kernel-vector indices; dependencies, initialization, and logical
//! value/companion relations travel separately in `crate::device_semantics::DeviceSemantics`.
//! MIR function and type handles need their matching program and type/layout tables.
//!
//! Records and fields are publicly constructible without checks. `program.rs` checks repeated
//! buffer identity facts, nonzero content versions, element type/count/projection agreement,
//! resource roles, launch references, and result declarations. It does not compare literal axis
//! vectors, enforce version monotonicity, or reject zero buffer/launch IDs. The constructor in
//! `constructor.rs` reconciles present axis vectors and projections before emitting resources;
//! its current buffers all carry content version 1, with logical writes tracked as generations.
//!
//! The adapters here copy typed facts or derive workgroup counts; they do not validate MIR bodies,
//! allocate device storage, emit diagnostics, or perform I/O. Callers must keep signatures, plans,
//! and function bodies coherent and apply target limits separately. `launch_geometry.rs` handles
//! supported runtime-shaped calls; `crate::device_program_plans` derives host-facing descriptors.

use crate::device_plan_compiler::LibraryOperation;
use crate::kernel_plan::CollectionKernelPlan;
use radix_mir::abi::{
    MirKernelDispatchSize, MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind,
    MirKernelResourceRole, MirKernelSignature, MirKernelWorkgroupCount, MirWorkgroupSize,
    collection_op_workgroup_count,
};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{MirFunction, MirFunctionId, MirType};
use serde::{Deserialize, Serialize};

/// Program-local identity key of one buffer, independent of its binding or current contents.
///
/// The public `.0` field is the numeric key, not a device pointer, allocation index, or persistent
/// source identity. The constructor starts at 1; zero is not minted there, but public construction
/// and `DeviceProgram::validate` do not reject it. Repeated references to a key must carry
/// identical [`BufferIdentity`] facts. [`DeviceProgram::buffer_registry`] collects launched
/// accesses and results under this key; it omits unlaunched declarations with no result reference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferId(pub u32);

/// A buffer's program-wide data-flow role, separate from each slot's access mode.
///
/// An input permits only read access; an output permits write or read-write access; an in-out
/// buffer permits any access. [`DeviceProgram::validate`] enforces these combinations. In-out
/// allows a producer's write-only slot and a consumer's read-only slot to share one identity.
///
/// The role alone establishes neither initialization policy nor observation: writable buffers are
/// not automatically results. Initialization and logical generations live in the semantic sidecar;
/// readback requires an explicit [`ResultBuffer`]. [`Self::from_abi_role`] derives an initial role
/// from one ABI slot, before any program-wide unification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferRole {
    /// Read-only program input; upload or initialization policy is declared separately.
    Input,
    /// Device-produced output; only an explicit result declaration requests readback.
    Output,
    /// Mutable or shared intermediate, including persistent state and observed in-place results.
    InOut,
}

impl BufferRole {
    /// Map one ABI role/access pair to an initial program buffer role.
    ///
    /// `(Input, Read)` becomes input, `(Output, Write)` becomes output, and read-write access on
    /// either ABI role becomes in-out. Write-only input and read-only output pairs return `None`.
    /// This does not infer cross-kernel sharing, lifetime, initialization, or observation.
    #[must_use]
    pub fn from_abi_role(
        role: MirKernelResourceRole,
        access: MirKernelResourceAccess,
    ) -> Option<Self> {
        match (role, access) {
            (MirKernelResourceRole::Input, MirKernelResourceAccess::Read) => Some(Self::Input),
            (MirKernelResourceRole::Output, MirKernelResourceAccess::Write) => Some(Self::Output),
            (_, MirKernelResourceAccess::ReadWrite) => Some(Self::InOut),
            _ => None,
        }
    }

    /// Return a canonical ABI role for this program role.
    ///
    /// Input and in-out map to ABI input; output maps to ABI output. Pair with [`Self::abi_access`]
    /// when synthesizing a representative ABI slot. This is not an inverse for every accepted
    /// `from_abi_role` pair: a read-write ABI output becomes an in-out ABI input on round-trip.
    #[must_use]
    pub fn abi_role(self) -> MirKernelResourceRole {
        match self {
            Self::Input | Self::InOut => MirKernelResourceRole::Input,
            Self::Output => MirKernelResourceRole::Output,
        }
    }

    /// Return canonical ABI access: read for input, write for output, read-write for in-out.
    ///
    /// Individual slots of a unified in-out buffer may still be read-only or write-only; this
    /// method does not recover a particular slot's original access.
    #[must_use]
    pub fn abi_access(self) -> MirKernelResourceAccess {
        match self {
            Self::Input => MirKernelResourceAccess::Read,
            Self::Output => MirKernelResourceAccess::Write,
            Self::InOut => MirKernelResourceAccess::ReadWrite,
        }
    }

    /// Return the fixed lowercase diagnostic spelling, without localization or allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Output => "output",
            Self::InOut => "in-out",
        }
    }
}

/// Declared storage-retention class used by host allocation and teardown policy.
///
/// Per-program state survives step boundaries; per-step storage may be recycled between iterations;
/// observation-point storage is retained through its declared readback. These are metadata, not
/// allocations or automatic cleanup actions. Result cadence must agree with this class under
/// [`DeviceProgram::validate`]; initialization and access remain independent facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BufferLifetime {
    /// Allocated once for the whole program; persists across steps.
    PerProgram,
    /// Live within one training step; recycled between iterations.
    PerStep,
    /// Read back at a declared observation point.
    ObservationPoint,
}

impl BufferLifetime {
    /// Return the fixed lowercase diagnostic spelling, without localization or allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::PerProgram => "per-program",
            Self::PerStep => "per-step",
            Self::ObservationPoint => "observation-point",
        }
    }
}

/// Repeated program-level identity facts for one buffer key.
///
/// Every resource and result referencing the key must agree on name, role, storage, and lifetime;
/// [`DeviceProgram::validate`] checks agreement, whereas registry construction merely retains the
/// first snapshot. The constructor currently emits device-handle storage. Public fields can also
/// represent other [`MirTensorStorageLayout`] values; equality here is not storage admission or
/// proof that a host can allocate the declared layout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferIdentity {
    /// Program-unique identity key.
    pub id: BufferId,
    /// Logical diagnostic name, not a backend binding or identity key; may be empty.
    ///
    /// Validation nevertheless requires all references to this buffer ID to repeat the same name.
    pub name: String,
    /// Program-level role (input / output / in-out).
    pub role: BufferRole,
    /// Declared storage representation; program validation compares it but does not admit layouts.
    pub storage: MirTensorStorageLayout,
    /// How long the storage lives.
    pub lifetime: BufferLifetime,
}

/// One buffer's content-version key and typed shape snapshot, not a logical write generation.
///
/// References to the same `(BufferId, version)` must agree on the full [`MirType`], flattened
/// count, and reduced projection; [`DeviceProgram::validate`] checks those fields, not the `shape`
/// vector. A change to the checked fields requires a different version. Zero is an unset sentinel
/// rejected on resources and results; gaps and nonmonotonic encounter order are allowed by the
/// validator. Logical writes may share this snapshot while advancing generations in the semantic
/// sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferVersion {
    /// Nonzero version key within one buffer; not a program-wide ID or semantic generation number.
    pub version: u32,
    /// Element type and optional layout handle in the matching MIR type/layout tables.
    pub element_ty: MirType,
    /// Flattened element count, or [`radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT`] for a launch-time
    /// extent.
    ///
    /// The marker is not an allocation size. Program validation compares counts but does not reject
    /// zero or prove that a concrete count matches the axis product.
    pub element_count: u64,
    /// Literal parameter axes in declaration order, when carried; `None` means no vector is
    /// supplied.
    ///
    /// The flattened count cannot distinguish `[4, 4]` from `[16]`. The constructor reconciles all
    /// present vectors per buffer and propagates the result, rejecting conflicting vectors. Absence
    /// is not a rank claim; `Some` is not independently checked against count here, and base
    /// program validation does not compare axis vectors. Runtime geometry checks declared rank
    /// separately.
    pub shape: Option<Vec<u64>>,
    /// Producer-defined indexing map for a reduced output, or `None` when no map is carried.
    ///
    /// Keep-dimensions consumers must use this fact rather than reconstructing it from flattened
    /// count. The constructor propagates a present producer map to consumers; program validation
    /// requires exact projection agreement for repeated references to this buffer/version.
    pub reduced_projection: Option<radix_mir::abi::ReducedProjection>,
}

/// Target-neutral two-level binding key within a kernel's resource list.
///
/// Backends map `group` and `binding` to their own binding surface. Both are zero-based indices;
/// [`DeviceProgram::validate`] rejects repeated pairs within one kernel, not across kernels.
/// Connectivity is carried by buffer IDs and versions, never inferred from equal binding indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Binding {
    /// First-level binding index.
    pub group: u32,
    /// Second-level binding index within the group.
    pub binding: u32,
}

/// One kernel slot binding a buffer/version to a binding key and access mode.
///
/// A [`KernelUnit`] may repeat a buffer under distinct bindings. Program validation checks binding
/// uniqueness, version/identity consistency, and compatibility of access with the program role;
/// this record does not validate its own construction or consult the semantic sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceResource {
    /// The buffer's program-level identity facts.
    pub buffer: BufferIdentity,
    /// The content version (and shape) this slot binds.
    pub version: BufferVersion,
    /// Target-neutral binding indices.
    pub binding: Binding,
    /// Slot read/write access (live ABI enum).
    pub access: MirKernelResourceAccess,
}

impl DeviceResource {
    /// Copy the binding and access of a storage-buffer ABI slot into a program resource.
    ///
    /// The caller supplies the buffer identity and content version, and must ensure their role,
    /// element type/count, shape, and projection match the intended ABI slot. These facts are not
    /// compared or replaced here. All non-storage kinds, including extent channels and by-value
    /// parameters, return `None`: they remain signature facts rather than program buffers.
    #[must_use]
    pub fn from_kernel_resource(
        buffer: BufferIdentity,
        version: BufferVersion,
        resource: &MirKernelResource,
    ) -> Option<Self> {
        if resource.kind != MirKernelResourceKind::StorageBuffer {
            return None;
        }
        Some(Self {
            buffer,
            version,
            binding: Binding {
                group: resource.group,
                binding: resource.binding,
            },
            access: resource.access,
        })
    }
}

/// Static workgroup dimensions, logical dispatch extent, and derived host grid for a kernel.
///
/// [`Self::from_signature_and_function`] applies the ABI's body-dependent dispatch convention:
/// matrix multiplication uses a tile grid verbatim, while other bodies ceiling-divide invocation
/// coverage by workgroup size. [`Self::from_signature_plan_and_function`] additionally applies
/// plan-specific output partitioning and the generic one-dimensional workgroup policy.
///
/// Fields are unchecked and must describe the same body the consumer emits. Runtime-shaped calls
/// need call-site geometry instead; neither constructor checks target hardware limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelLaunchPlan {
    /// Threads per workgroup.
    pub workgroup: MirWorkgroupSize,
    /// Logical coverage per axis: invocations for ordinary bodies, output tiles for matmul. This is
    /// not uniformly a workgroup count; `workgroup_count` is the host grid.
    pub dispatch_size: MirKernelDispatchSize,
    /// Derived workgroup count the host launches.
    pub workgroup_count: MirKernelWorkgroupCount,
}

/// Threads per workgroup selected for admitted generic one-dimensional bodies.
///
/// A one-thread workgroup leaves most lanes idle on parallel devices. A width of 128 groups useful
/// work while staying below common workgroup-size limits; the body's global-index guard handles the
/// rounded-up tail. Admission remains bounded by [`is_generic_1d_plan`] and
/// [`GENERIC_1D_MAX_ELEMENTS`]. This policy is not a performance guarantee or target-capability
/// check; cooperative and tiled recipes retain their own workgroup contracts.
pub const GENERIC_1D_WORKGROUP_X: u32 = 128;

/// Largest dispatch extent eligible for the widened generic one-dimensional workgroup.
///
/// The rounded-up thread domain must remain within the signed 32-bit indexing range assumed by
/// these bodies. Subtracting `workgroup - 1` from `i32::MAX` conservatively reserves room for tail
/// lanes. Above this bound [`generic_1d_workgroup`] retains the signature's geometry; it does not
/// reject the kernel or establish that the original geometry is valid.
pub const GENERIC_1D_MAX_ELEMENTS: u64 = i32::MAX as u64 - (GENERIC_1D_WORKGROUP_X as u64 - 1);

/// Whether a recipe is admitted to the widened generic one-dimensional launch.
///
/// Elementwise plans, unbatched row softmax, and RMS and layer normalization return `true`.
/// Their flat bodies guard a global index, so they are correct at any block width, and the Metal
/// row bodies share row statistics across the widened block's SIMD groups (the emitter reads this
/// same policy to know the block it gets). An RMS normalization under the `RowReduction` contract
/// carries its own row workgroup, which [`generic_1d_workgroup`] never widens. Batched softmax and
/// all other recipes keep their own geometry; having a one-dimensional output is not sufficient
/// admission. This is a closed policy check, not inspection of the emitted body or plan validation.
#[must_use]
pub fn is_generic_1d_plan(plan: &CollectionKernelPlan) -> bool {
    match plan {
        CollectionKernelPlan::Elementwise
        | CollectionKernelPlan::RmsNormalization(_)
        | CollectionKernelPlan::LayerNormalization(_) => true,
        // Batched softmax has a separate body; admission of the unbatched global-index body
        // is not evidence that the batched algorithm is independent of workgroup size.
        CollectionKernelPlan::RowSoftmax(softmax) => softmax.batched.is_none(),
        // The run-time causal body is the row softmax's guarded global-index body
        // with masked terms; a literal causal plan keeps its own row-workgroup body.
        CollectionKernelPlan::CausalMaskedSoftmax(causal) => {
            matches!(causal.dims, crate::kernel_plan::RowOpDims::Runtime { .. })
        }
        _ => false,
    }
}

/// Choose a widened workgroup only for an admitted generic one-dimensional signature.
///
/// `plan == None` requests the elementwise/no-recipe policy; it does not mean plan derivation
/// failed. With an admitted plan, an exact `1×1×1` workgroup, dispatch `y == z == 1`, and `1 <
/// dispatch.x <= GENERIC_1D_MAX_ELEMENTS`, return `128×1×1`. Otherwise return the signature's
/// workgroup unchanged, including any invalid zero dimensions.
///
/// The body must use guarded global indexing independent of workgroup size. This function neither
/// updates dispatch/counts nor validates that precondition, the signature, or target limits.
#[must_use]
pub fn generic_1d_workgroup(
    signature: &MirKernelSignature,
    plan: Option<&CollectionKernelPlan>,
) -> MirWorkgroupSize {
    let generic = plan.is_none_or(is_generic_1d_plan);
    if generic
        && signature.workgroup == (MirWorkgroupSize { x: 1, y: 1, z: 1 })
        && signature.dispatch_size.y == 1
        && signature.dispatch_size.z == 1
        && signature.dispatch_size.x > 1
        && signature.dispatch_size.x <= GENERIC_1D_MAX_ELEMENTS
    {
        MirWorkgroupSize {
            x: GENERIC_1D_WORKGROUP_X,
            y: 1,
            z: 1,
        }
    } else {
        signature.workgroup
    }
}

impl KernelLaunchPlan {
    /// Return logical x coverage for generic plans, or the rounded physical x-lane count otherwise.
    ///
    /// For [`is_generic_1d_plan`] recipes, return `dispatch_size.x` so tail lanes do not inflate
    /// the logical element domain. Other recipes use `workgroup_count.x * workgroup.x`; this is not
    /// a product over all axes. The caller supplies the plan corresponding to these launch fields.
    ///
    /// # Panics
    ///
    /// The non-generic product can panic on `u64` overflow when overflow checks are enabled.
    /// Callers must supply representable geometry; this helper does not return a checked-geometry
    /// error.
    #[must_use]
    pub fn work_items_x(&self, plan: &CollectionKernelPlan) -> u64 {
        if is_generic_1d_plan(plan) {
            self.dispatch_size.x
        } else {
            self.workgroup_count.x * u64::from(self.workgroup.x)
        }
    }

    /// Copy signature dimensions and derive host workgroup counts from the matching MIR body.
    ///
    /// The ABI helper [`collection_op_workgroup_count`] recognizes dense, quantized, and grouped
    /// matmul bodies as tile grids; other bodies ceiling-divide each dispatch axis. Zero workgroup
    /// components are treated as one for that division without changing the stored workgroup.
    ///
    /// Supply a coherent signature/body pair. This constructor does not check either input, inspect
    /// runtime arguments, widen generic workgroups, or apply plan-specific output partitioning.
    #[must_use]
    pub fn from_signature_and_function(
        signature: &MirKernelSignature,
        function: &MirFunction,
    ) -> Self {
        let workgroup = signature.workgroup;
        let dispatch_size = signature.dispatch_size;
        let workgroup_count = collection_op_workgroup_count(function, dispatch_size, workgroup);
        Self {
            workgroup,
            dispatch_size,
            workgroup_count,
        }
    }

    /// Derive static geometry with the same recipe facts used to emit the body.
    ///
    /// Start with [`Self::from_signature_and_function`]. A batched-attention plan carrying a
    /// positive `decode_outputs_per_workgroup` overrides grid x with `ceil(dispatch.x / outputs)`;
    /// absent or zero output partitioning takes the ordinary path. Otherwise
    /// [`generic_1d_workgroup`] may widen the workgroup and recompute all grid axes with the shared
    /// ABI helper. Logical dispatch extents are never changed.
    ///
    /// Output partitioning must not be confused with threads per workgroup: dividing by the latter
    /// can under-dispatch a body that computes several outputs per group. Prefer this constructor
    /// when the plan is available; callers still establish plan/signature/body agreement and target
    /// admission. No runtime geometry is derived.
    #[must_use]
    pub fn from_signature_plan_and_function(
        signature: &MirKernelSignature,
        plan: &crate::kernel_plan::CollectionKernelPlan,
        function: &MirFunction,
    ) -> Self {
        let mut launch = Self::from_signature_and_function(signature, function);
        if let crate::kernel_plan::CollectionKernelPlan::LaneGrid { head_axes, .. } = plan
            && !head_axes.is_empty()
            && let Ok(count) = super::launch_geometry::lane_head_elements(head_axes, &[])
        {
            launch.dispatch_size = MirKernelDispatchSize {
                x: count,
                y: 1,
                z: 1,
            };
            launch.workgroup = generic_1d_workgroup(signature, Some(plan));
            launch.workgroup_count =
                collection_op_workgroup_count(function, launch.dispatch_size, launch.workgroup);
            return launch;
        }
        if let crate::kernel_plan::CollectionKernelPlan::LaneGrid {
            nested_workgroup,
            group_outer_axes,
            ..
        } = plan
            && let Some(workgroup) = nested_workgroup
                .or_else(|| group_outer_axes.map(|_| crate::kernel_plan::GRID_REDUCE_WORKGROUP))
        {
            // Static metadata records one workgroup per outer coordinate. Runtime geometry
            // recomputes the group count from the bound lane-domain shape.
            launch.workgroup = MirWorkgroupSize {
                x: workgroup,
                y: 1,
                z: 1,
            };
            launch.workgroup_count.x = launch.dispatch_size.x;
            launch.workgroup_count.y = 1;
            launch.workgroup_count.z = 1;
        } else if let crate::kernel_plan::CollectionKernelPlan::BatchedAttention(attention) = plan
            && let Some(outputs) = attention
                .decode_outputs_per_workgroup
                .filter(|outputs| *outputs > 0)
        {
            launch.workgroup_count.x = launch.dispatch_size.x.div_ceil(outputs);
        } else {
            let workgroup = generic_1d_workgroup(signature, Some(plan));
            if workgroup != launch.workgroup {
                launch.workgroup = workgroup;
                launch.workgroup_count =
                    collection_op_workgroup_count(function, launch.dispatch_size, workgroup);
            }
        }
        launch
    }
}

/// One kernel declaration: a MIR origin, logical entry, recipe, resources, and static geometry.
///
/// Vector order gives declaration order, not dependency order. Launches select a declaration by
/// index and may reuse it. A declaration is inert: it contains neither emitted source nor a loaded
/// pipeline, and its MIR function ID needs the matching MIR program. A logical entry need only
/// contain non-whitespace text for base validation; target identifier admission is separate.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KernelUnit {
    /// Originating MIR function ID in the matching program. Multiple decomposed declarations can
    /// share an origin; base schema validation does not look it up.
    pub function: MirFunctionId,
    /// Target-neutral logical entry name, required to be nonblank by program validation. It is
    /// neither emitted source nor proof that a target symbol or library body exists.
    pub entry: String,
    /// Compiler-selected library-operation fact, or `LibraryOperation::Generated` for no selection.
    ///
    /// Carried beside the recipe because dispatch selection and recipe fusion have separate owners.
    /// This field is not serialized; a selection alone does not resolve or load a target library.
    pub library_operation: LibraryOperation,
    /// Algorithmic recipe, including structural lane/scan plans and the elementwise no-recipe case.
    /// The program validator checks the recipe itself, not its agreement with the MIR body.
    pub plan: CollectionKernelPlan,
    /// Typed buffer slots; empty lists are allowed by base validation. Repeated host-loop
    /// launches may bind different buffers to these slots. Extent channels and other
    /// non-buffer ABI parameters are not represented here.
    pub resources: Vec<DeviceResource>,
    /// Static geometry shared by every launch of this declaration. Runtime-shaped calls derive
    /// their geometry separately from actual argument shapes.
    pub launch: KernelLaunchPlan,
}

/// What the constructor emitted for one kernel declaration, derived once:
/// the body (the whole function, or a decomposition subchain's synthetic
/// body), its kernel signature (whose resources carry their source locals),
/// and, for a subchain, the type table its synthetic signatures were interned
/// in. Index `i` describes `DeviceProgram::kernels[i]`. Device lowerings read
/// this instead of re-deriving the decomposition.
#[derive(Debug, Clone, PartialEq)]
pub struct KernelEmission {
    /// The emitted body.
    pub function: radix_mir::MirFunction,
    /// The emission signature.
    pub signature: radix_mir::MirKernelSignature,
    /// The subchain type table; `None` when the program's own types apply.
    pub types: Option<radix_types::TypeTableSnapshot>,
}

/// Identity key for one launch in a device program, not a kernel index or vector position.
///
/// The public `.0` field holds the numeric key. Construction starts at 1 and preserves IDs when
/// reordering launches; base validation requires uniqueness but does not reject zero. Repeated
/// launches of the same kernel must have distinct IDs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct LaunchId(pub u32);

/// One launch occurrence selecting a kernel declaration by index.
///
/// The constructor orders launch rows over retained value-flow precedences and, when there is one
/// caller scope, its host-order precedences. Different callers may have incompatible local orders;
/// their facts remain separately available in `DeviceSemantics`, and scoped region/scheduling
/// consumers must select the relevant caller. Enumeration is not itself a dependency graph:
/// adjacency never creates an edge. Registry writer/reader pairs are candidates only. Base program
/// validation checks indices and unique IDs, not graph ordering. Each occurrence uses the selected
/// [`KernelUnit`]'s static geometry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LaunchUnit {
    /// Program-unique launch id.
    pub id: LaunchId,
    /// Zero-based index into `DeviceProgram::kernels`, checked to be in range by program
    /// validation.
    pub kernel_index: usize,
}

/// Which part of a traced host loop owns this invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LoopLaunchPhase {
    /// Runs before entering the loop.
    Before,
    /// Runs as part of an iteration.
    Iteration,
    /// Runs after leaving the loop.
    After,
}

/// A call's position in a linear trace around a host loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopTracePosition {
    /// Loop header in the caller's CFG.
    pub header: radix_mir::MirBlockId,
    /// Entry, iteration or exit relative to the loop header.
    pub phase: LoopLaunchPhase,
    /// Zero-based call position in the trace, independent of launch-vector order.
    pub position: usize,
}

/// A statically identified invocation sharing a kernel declaration with a traced loop.
/// Runtime iterations reuse the iteration's launch IDs, not the same write generations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopLaunch {
    /// Host MIR function owning the call.
    pub caller: MirFunctionId,
    /// Block containing this call.
    pub block: radix_mir::MirBlockId,
    /// Statement index in that block.
    pub statement: usize,
    /// Absent for a call outside the trace with independent storage.
    pub trace: Option<LoopTracePosition>,
    /// The selected kernel's storage slots with this call's actual buffer identities.
    pub resources: Vec<DeviceResource>,
}

/// Read of the prior iteration's final write. This is not a same-iteration scheduling edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LoopCarriedRead {
    /// Shared backing storage.
    pub buffer: BufferId,
    /// Storage schema version, not the logical generation number.
    pub version: u32,
    /// Writer in the preceding iteration (possibly the same call site).
    pub previous_writer: LaunchId,
    /// Reader in this iteration; on first entry it uses the entry write or host contents.
    pub reader: LaunchId,
}

/// Compiler-owned identity key for one prepared submission region within a program.
///
/// The public `.0` field holds the key, not a runtime command-buffer handle.
/// [`crate::device_semantics::DeviceSemantics::derive_prepared_regions`] assigns IDs starting at
/// zero after deterministic dependency-component and observation splitting. Zero is a valid region
/// ID. Regions are derived alongside the program, not stored in [`DeviceProgram`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct RegionId(pub u32);

/// An ordered group of launches prepared for submission without interior CPU observation.
///
/// The semantic sidecar derives connected dependency groups, topologically orders members, and
/// splits them at declared observations. An observed launch can be the final member, not an
/// interior member. A single launch is the minimal derived region; public construction does not
/// prevent empty groups. `DeviceSemantics::validate_regions` checks total launch coverage,
/// non-crossing of observations, and member connectivity. Effect legality is a separate gate.
///
/// This record describes a submission boundary; it does not encode, enqueue, synchronize, or
/// allocate a runtime command buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedRegion {
    /// Compiler-owned, static region identity.
    pub id: RegionId,
    /// Members in enqueue order, using the containing program's launch IDs. Derived groups are
    /// nonempty and topological; arbitrary field construction establishes neither.
    pub launches: Vec<LaunchId>,
}

/// When the host is asked to read a declared result during a repeating execution.
///
/// Cadence is an explicit observation fact, not inferred from shape or access mode. Base validation
/// checks its compatibility with buffer lifetime but does not require the program's lifetime to be
/// `RepeatingStep`; execution policy belongs to the consumer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObservationCadence {
    /// Read at the producer's completion boundary each step; requires observation-point storage.
    PerStep,
    /// Read once after the final step; requires per-step or per-program storage.
    EndOfRun,
}

impl ObservationCadence {
    /// Return the fixed lowercase diagnostic spelling, without localization or allocation.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::PerStep => "per-step",
            Self::EndOfRun => "end-of-run",
        }
    }
}

/// An explicit observation of a buffer/version produced by a named launch.
///
/// Readback is never inferred from writable resources. The observation role must equal the identity
/// role and be output or in-out; cadence constrains lifetime: per-step observations use
/// observation-point storage, while end-of-run observations use per-step or per-program storage.
/// [`DeviceProgram::validate`] checks these rules and requires a matching writable slot on the
/// named launch. It does not prove the launch is the last writer.
///
/// [`DeviceProgram::validate_with_semantics`] additionally requires a matching observation fact for
/// the same buffer, version, and producing launch. Duplicate result rows are not rejected by base
/// validation. This is a readback declaration, not a host buffer or completed transfer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResultBuffer {
    /// Identity of the observed buffer.
    pub buffer: BufferIdentity,
    /// Observed content version and shape.
    pub version: BufferVersion,
    /// Role of the observation (output or in-out).
    pub role: BufferRole,
    /// Launch required to have a write or read-write slot for this buffer/version. This identifies
    /// an observation boundary, not necessarily the final writer in execution.
    pub produced_by: LaunchId,
    /// The declared observation cadence: `PerStep` (read back every step) or `EndOfRun` (read back
    /// once after the step loop).
    pub cadence: ObservationCadence,
}

/// Execution regime declared for the whole program, independent of individual buffer lifetimes.
///
/// This metadata distinguishes a one-shot payload from a repeating step whose per-program state
/// persists between iterations. It contains no step count and does not execute a loop. The default
/// is [`Self::SingleRun`]; base program validation does not reconcile this field with every buffer
/// lifetime or result cadence.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceProgramLifetime {
    /// One-shot program run.
    #[default]
    SingleRun,
    /// Repeating training step; per-step buffers recycle between iterations.
    RepeatingStep,
}

/// Target-neutral device declarations, launch occurrences, execution regime, and explicit results.
///
/// The matching `crate::device_semantics::DeviceSemantics` sidecar carries logical values,
/// generations, dependencies, initialization, and observation facts. MIR function/type references
/// also require the corresponding program and arenas; this record alone is not executable MIR or a
/// validation token.
///
/// [`Self::buffer_registry`] derives buffer/version access rows from launched kernels and results.
/// [`Self::validate`] checks the base schema; [`Self::validate_with_semantics`] checks the
/// additional cross-table obligations. Public mutation invalidates any previous check and requires
/// validation again. The default and [`Self::new`] are empty assembly containers, rejected by base
/// validation until a kernel and launch exist; constructor selection can use empty output for no
/// device work.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceProgram {
    /// Kernel declarations in stable declaration order; must be nonempty for base validation.
    /// Unlaunched declarations are permitted and still checked for resource consistency.
    pub kernels: Vec<KernelUnit>,
    /// Launch occurrences; the constructor provides a stable order satisfying value-flow and,
    /// when there is one caller scope, its host-order precedences. Multiple callers' independent
    /// schedules must be derived from their scoped semantic dependencies, not this flat inventory.
    /// Base validation requires a nonempty list with unique IDs and in-range kernel indices.
    /// Row adjacency never implies a dependency.
    pub launches: Vec<LaunchUnit>,
    /// Call-site bindings for kernels participating in traced loops, including calls outside
    /// the trace. Untraced declarations provide launch resources directly; participating
    /// declarations carry their first call's bindings.
    pub loop_launches: std::collections::BTreeMap<LaunchId, LoopLaunch>,
    /// Program execution-lifetime regime.
    pub lifetime: DeviceProgramLifetime,
    /// Explicit buffer/version observations in declaration order; may be empty. Writable
    /// intermediates and persistent state are not implicitly results.
    pub results: Vec<ResultBuffer>,
}
