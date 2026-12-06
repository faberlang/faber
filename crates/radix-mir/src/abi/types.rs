//! Backend-neutral function, intrinsic, kernel-signature, and reflection data.
//!
//! These records carry semantic types and function-local IDs from MIR to ABI
//! consumers; they do not define a target calling convention or validate a program.
//! A `MirType` or local ID is meaningful only with its originating program/function
//! and validation arenas. Plain public fields and deserialization do not enforce
//! signature, binding, or stage-I/O consistency: use the constructors and checks in
//! `abi/signature.rs`, `abi/reflection.rs`, and `crate::shader_contract`.
//!
//! Function snapshots preserve parameter order. Runtime classification depends only
//! on the intrinsic variant, not its argument types or a target's implementation.
//! Kernel signatures separate resource roles from invocation builtins; reflection
//! adds host-readable layouts, stage interfaces, and launch facts. The primary input
//! and output may alias one read-write binding in a mut-only kernel; the signature's
//! resource iterator emits that physical slot once. Resource binding numbers, rather
//! than vector positions, identify slots. Constructing/classifying these values only
//! allocates local data; errors are produced by the neighbouring ABI checks, and this
//! file performs no file I/O, tool execution, or device work.

use crate::{
    MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirRuntimeCall, MirType,
    shader_contract::ShaderStageIoRole,
};
use radix_hir::DefId;
use serde::{Deserialize, Serialize};

use super::{
    MirGraphicsPipelineReflection, MirKernelBuiltin, MirKernelBuiltinInput,
    MirKernelBuiltinInputReflection, MirKernelDispatchSize, MirKernelResource,
    MirKernelResourceReflection, MirKernelShaderStage, MirKernelWorkgroupCount,
    MirVertexInputFormat, MirWorkgroupSize,
};

/// Ordered MIR signature snapshot for consumers choosing a callable representation.
///
/// This omits parameter access modes, names, and body facts. It is not a physical
/// register/stack layout and does not prove that any target can call the function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirFunctionAbi {
    /// Function identity in the originating MIR program.
    pub function: MirFunctionId,
    /// Parameters in declaration order; empty for a parameterless function.
    pub params: Vec<MirFunctionAbiParam>,
    /// Normal-result type, including the semantic void type when no value is returned.
    pub return_ty: MirType,
    /// Alternate-exit result type; `None` means no declared error channel.
    pub error_ty: Option<MirType>,
}

/// One declared parameter, retaining its function-local storage identity and type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirFunctionAbiParam {
    /// Local slot bound by the parameter in the originating function.
    pub local: MirLocalId,
    /// Carried semantic type and optional layout handle; resolve in the matching arenas.
    pub ty: MirType,
}

impl MirFunctionAbi {
    /// Copy the signature fields without validation or arena remapping.
    ///
    /// Parameter order and type/layout handles are preserved exactly. The caller must
    /// keep the originating program and type/layout tables coherent with this snapshot.
    #[must_use]
    pub fn from_function(function: &MirFunction) -> Self {
        Self {
            function: function.id,
            params: function
                .params
                .iter()
                .map(|param| MirFunctionAbiParam {
                    local: param.local,
                    ty: param.ty,
                })
                .collect(),
            return_ty: function.return_ty,
            error_ty: function.error_ty,
        }
    }
}

/// Purpose of a runtime-helper ABI, independent of target availability.
///
/// `from_intrinsic` currently produces only core-semantics or host-integration
/// categories; the other categories remain available to consumers constructing data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirRuntimeAbiKind {
    /// Implements a language value operation or semantic check.
    CoreSemantics,
    /// Requires a host-facing service or orchestration boundary.
    HostIntegration,
    /// Reserved classification for runtime support used by probes.
    ProbeScaffolding,
    /// Explicitly opaque runtime integration rather than a known semantic helper.
    IntentionalOpaqueRuntime,
}

impl MirRuntimeAbiKind {
    /// Return the fixed kebab-case diagnostic category name; no locale lookup occurs.
    #[must_use]
    pub fn slug(self) -> &'static str {
        match self {
            Self::CoreSemantics => "core-semantics",
            Self::HostIntegration => "host-integration",
            Self::ProbeScaffolding => "probe-scaffolding",
            Self::IntentionalOpaqueRuntime => "intentional-opaque-runtime",
        }
    }
}

/// Intrinsic family used to group runtime ABI declarations and refusals.
///
/// A family is not an external symbol name or a guarantee of backend support.
/// Several intrinsic variants may share one family; their detailed signatures remain
/// owned by MIR intrinsic validation and the consuming runtime/emitter.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirRuntimeAbiFamily {
    /// Host diagnostic output.
    RuntimeDiagnostic,
    /// Assertion checks.
    RuntimeAssert,
    /// String and value formatting.
    RuntimeFormat,
    /// Value conversion.
    RuntimeConvert,
    /// Collection and tensor collection operations.
    RuntimeCollection,
    /// Atomic load/store and read-modify-write operations.
    RuntimeAtomic,
    /// Unconditional panic, with no normal result.
    RuntimePanic,
    /// Host provider dispatch.
    RuntimeProvider,
    /// Sermo channel operations, opening, and opener configuration.
    RuntimeChannel,
    /// Host input, including both line reads and whole-input reads.
    RuntimeReadLine,
    /// Async suspension or generator yield.
    RuntimeSuspend,
    /// Device error-delivery block markers.
    RuntimeDeviceBlock,
    /// Execution-local entry/exit markers permitting selection of proved device variants.
    RuntimeEligibilityScope,
    /// Scalar or vector invocation builtin reads inside a device function.
    RuntimeGpuBuiltin,
    /// Cursor-call materialization for iteration.
    RuntimeCursorStream,
    /// Gradient-related host operations.
    RuntimeGradient,
    /// Runtime value-variant predicates.
    RuntimeTypeCheck,
    /// Tensor shape compatibility checks.
    RuntimeTensorShapeCheck,
    /// Tensor shape-size computation.
    RuntimeTensorShapeSize,
    /// Edge-policy resolution for lazy shifted tensor views.
    RuntimeTensorEdgePolicy,
    /// Declared distributed and whole-grid reductions.
    RuntimeThreadReduce,
    /// Ordered whole-source prefix operations.
    RuntimeScan,
    /// Value duplication requested by the copy marker.
    RuntimeDuplicate,
    /// Elementwise lifting of scalar operators over tensors.
    RuntimeTensorLift,
    /// Floating-point exponentiation.
    RuntimePow,
    /// Deferred vector operations that must be expanded before execution.
    RuntimeVectorOp,
    /// Fused whole-shape comparison reductions returning a scalar boolean.
    RuntimeShapedCompare,
    /// Synchronous host lane launch.
    RuntimeHostLaneLaunch,
    /// Internal staged axis-permutation carrier with no executor yet.
    RuntimeTensorPermute,
}

/// Coarse ABI classification of an intrinsic, without inspecting its operands.
///
/// This record is descriptive, not a complete signature or a lowerability verdict.
/// In particular, deferred vector operations still receive a family even though
/// validation requires their expansion before execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirRuntimeAbi {
    /// Declaration/refusal grouping for this intrinsic.
    pub family: MirRuntimeAbiFamily,
    /// Whether the helper implements semantics or integrates with a host service.
    pub category: MirRuntimeAbiKind,
    /// Whether this coarse ABI classification uses a void result representation.
    /// This is not a control-flow verdict: panic is also marked void despite never
    /// returning. `false` is not proof of a value-producing semantic result; marker
    /// families are currently recorded as non-void too.
    pub returns_void: bool,
}

impl MirRuntimeAbi {
    /// Classify `call.intrinsic`; arguments and the declared return type are not checked.
    ///
    /// Equivalent to `from_intrinsic` and does not execute or register a helper.
    #[must_use]
    pub fn from_call(call: &MirRuntimeCall) -> Self {
        Self::from_intrinsic(&call.intrinsic)
    }

    /// Classify every intrinsic variant without consulting a target or type table.
    ///
    /// Only atomic store is void within the atomic family; diagnostics, assertions,
    /// panic, and tensor shape checks are also void. Other families are recorded as
    /// non-void here, even when finer operation-specific behavior needs another check.
    /// In particular, device-block and eligibility-scope markers receive `false`;
    /// their use without a result destination must not be inferred from this flag.
    /// Intrinsic validation, not this classification, owns argument/result typing.
    #[must_use]
    pub fn from_intrinsic(intrinsic: &MirIntrinsic) -> Self {
        let (family, category, returns_void) = match intrinsic {
            MirIntrinsic::Diagnostic(_) => (
                MirRuntimeAbiFamily::RuntimeDiagnostic,
                MirRuntimeAbiKind::HostIntegration,
                true,
            ),
            MirIntrinsic::Assert => (
                MirRuntimeAbiFamily::RuntimeAssert,
                MirRuntimeAbiKind::CoreSemantics,
                true,
            ),
            MirIntrinsic::FormatString { .. } | MirIntrinsic::FormatValue { .. } => (
                MirRuntimeAbiFamily::RuntimeFormat,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::Convert(_) => (
                MirRuntimeAbiFamily::RuntimeConvert,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::Collection(_)
            | MirIntrinsic::ScaledContraction(_)
            | MirIntrinsic::CharClassification(_)
            | MirIntrinsic::Complex(_) => (
                MirRuntimeAbiFamily::RuntimeCollection,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::Atomic(op) => (
                MirRuntimeAbiFamily::RuntimeAtomic,
                MirRuntimeAbiKind::CoreSemantics,
                matches!(op, crate::MirAtomicOp::Store),
            ),
            MirIntrinsic::Panic | MirIntrinsic::Abort => (
                MirRuntimeAbiFamily::RuntimePanic,
                MirRuntimeAbiKind::CoreSemantics,
                true,
            ),
            MirIntrinsic::Provider(_) => (
                MirRuntimeAbiFamily::RuntimeProvider,
                MirRuntimeAbiKind::HostIntegration,
                false,
            ),
            MirIntrinsic::ChannelOpen
            | MirIntrinsic::ChannelSetOpener
            | MirIntrinsic::Channel(_) => (
                MirRuntimeAbiFamily::RuntimeChannel,
                MirRuntimeAbiKind::HostIntegration,
                false,
            ),
            MirIntrinsic::ReadLine | MirIntrinsic::ReadAll => (
                MirRuntimeAbiFamily::RuntimeReadLine,
                MirRuntimeAbiKind::HostIntegration,
                false,
            ),
            MirIntrinsic::Suspend => (
                MirRuntimeAbiFamily::RuntimeSuspend,
                MirRuntimeAbiKind::HostIntegration,
                false,
            ),
            MirIntrinsic::EligibilityScope(_) => (
                MirRuntimeAbiFamily::RuntimeEligibilityScope,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::DeviceBlock(_) => (
                MirRuntimeAbiFamily::RuntimeDeviceBlock,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::GpuBuiltin(_) => (
                MirRuntimeAbiFamily::RuntimeGpuBuiltin,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::CursorStream(_) => (
                MirRuntimeAbiFamily::RuntimeCursorStream,
                MirRuntimeAbiKind::HostIntegration,
                false,
            ),
            MirIntrinsic::Gradient(_) => (
                MirRuntimeAbiFamily::RuntimeGradient,
                MirRuntimeAbiKind::HostIntegration,
                false,
            ),
            MirIntrinsic::TypeCheck(_) => (
                MirRuntimeAbiFamily::RuntimeTypeCheck,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::TensorShapeCheck(_) => (
                MirRuntimeAbiFamily::RuntimeTensorShapeCheck,
                MirRuntimeAbiKind::CoreSemantics,
                true,
            ),
            MirIntrinsic::TensorShapeSize(_) => (
                MirRuntimeAbiFamily::RuntimeTensorShapeSize,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::TensorEdgePolicy(_) => (
                MirRuntimeAbiFamily::RuntimeTensorEdgePolicy,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            // Collective arithmetic is core semantics, independently of which
            // reduction forms a particular planner or executor implements.
            MirIntrinsic::ThreadReduce(_) => (
                MirRuntimeAbiFamily::RuntimeThreadReduce,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::Scan(_) => (
                MirRuntimeAbiFamily::RuntimeScan,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::Duplicate => (
                MirRuntimeAbiFamily::RuntimeDuplicate,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::TensorLift(_) => (
                MirRuntimeAbiFamily::RuntimeTensorLift,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::Pow => (
                MirRuntimeAbiFamily::RuntimePow,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            // Classification is total, not an admission gate: an unexpanded vector
            // operation still has an ABI family, but validation rejects a survivor.
            MirIntrinsic::VectorOp(_) => (
                MirRuntimeAbiFamily::RuntimeVectorOp,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            MirIntrinsic::HostLaneLaunch(_) => (
                MirRuntimeAbiFamily::RuntimeHostLaneLaunch,
                MirRuntimeAbiKind::CoreSemantics,
                true,
            ),
            MirIntrinsic::ShapedCompare(_) => (
                MirRuntimeAbiFamily::RuntimeShapedCompare,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
            // Classification is total, not an admission gate: a staged permutation
            // still has an ABI family, but validation rejects a survivor.
            MirIntrinsic::TensorPermute(_) => (
                MirRuntimeAbiFamily::RuntimeTensorPermute,
                MirRuntimeAbiKind::CoreSemantics,
                false,
            ),
        };
        Self {
            family,
            category,
            returns_void,
        }
    }
}

/// Target-neutral compute-kernel resource and launch contract.
///
/// ABI synthesis in `abi/signature.rs` checks supported MIR entry shapes. Inputs,
/// outputs, and accumulation state are separated by role; `resources()` visits role
/// order, while `resources_by_binding()` visits binding order. A mut-only kernel can
/// use the same read-write slot for `input` and `output`; `resources()` suppresses
/// that primary-output alias. Public construction does not enforce distinct slots,
/// valid counts, or storage-buffer capacity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirKernelSignature {
    /// Kernel identity in the originating MIR program.
    pub function: MirFunctionId,
    /// First input resource; the supported signature shapes require one.
    pub input: MirKernelResource,
    /// Remaining input resources, including auxiliary extent/fault metadata when added.
    pub extra_inputs: Vec<MirKernelResource>,
    /// First output resource, or first tuple-result element for a result-tuple kernel.
    pub output: MirKernelResource,
    /// Additional output resources in tuple or declared output-parameter order.
    /// Empty for a single output; ABI synthesis gives each output a distinct binding.
    pub extra_outputs: Vec<MirKernelResource>,
    /// Read-write resources accumulated across invocations, after outputs in role
    /// order. Empty when no companion accumulation state is attached.
    pub accumulation_buffers: Vec<MirKernelResource>,
    /// Declared parameters supplied by device invocation builtins rather than buffers.
    pub builtin_inputs: Vec<MirKernelBuiltinInput>,
    /// Builtin dependencies discovered in the kernel body, separate from parameters.
    pub called_builtins: Vec<MirKernelBuiltin>,
    /// Threads per workgroup on each axis, before any consumer policy override.
    pub workgroup: MirWorkgroupSize,
    /// Per-axis dispatch contract. Most operations count thread coverage; matmul
    /// families count tiles/workgroups. Use collection-aware launch helpers.
    pub dispatch_size: MirKernelDispatchSize,
}

/// Named storage-buffer capacity selected by an ABI consumer.
///
/// A record only describes a limit; constructing it does not query a device or enforce
/// the limit. Shared callers use the conservative default unless given another record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StorageBufferLimitRecord {
    /// Human-readable target identity included in non-default diagnostics.
    pub lane: &'static str,
    /// Maximum admitted storage-buffer count for one kernel, inclusive.
    pub max_storage_buffers: usize,
}

impl StorageBufferLimitRecord {
    /// Construct a capacity record without checking target identity or capacity.
    ///
    /// Zero is allowed and admits only signatures with no storage-buffer bindings.
    #[must_use]
    pub const fn new(lane: &'static str, max_storage_buffers: usize) -> Self {
        Self {
            lane,
            max_storage_buffers,
        }
    }

    /// Test the supplied count against the inclusive capacity; no resources are inspected.
    #[must_use]
    pub const fn admits(self, buffer_count: usize) -> bool {
        buffer_count <= self.max_storage_buffers
    }

    /// Format the capacity for diagnostics, naming custom targets explicitly.
    ///
    /// Exact equality with the default or Metal record preserves the shorter wording;
    /// this decision compares both the identity string and numeric capacity.
    #[must_use]
    pub fn binding_limit_phrase(self) -> String {
        if self == DEFAULT_STORAGE_BUFFER_LIMIT || self == METAL_STORAGE_BUFFER_LIMIT {
            format!("{}-buffer binding maximum", self.max_storage_buffers)
        } else {
            format!(
                "{}-buffer binding maximum for {} lane",
                self.max_storage_buffers, self.lane
            )
        }
    }
}

/// Metal storage-buffer capacity: 31 bindings, numbered `0..=30`.
pub const METAL_STORAGE_BUFFER_LIMIT: StorageBufferLimitRecord =
    StorageBufferLimitRecord::new("Metal", 31);

/// Shared conservative capacity of 31 until a caller supplies a target-owned record.
///
/// This is a fixed policy value, not a minimum recomputed from installed devices.
pub const DEFAULT_STORAGE_BUFFER_LIMIT: StorageBufferLimitRecord =
    StorageBufferLimitRecord::new("conservative minimum across admitted lanes", 31);

/// Compatibility alias for the default capacity record, not a numeric constant.
///
/// Read `max_storage_buffers` or pass an explicit record when selecting a target limit.
pub const MAX_STORAGE_BUFFERS_PER_KERNEL: StorageBufferLimitRecord = DEFAULT_STORAGE_BUFFER_LIMIT;

/// Construct an ABI error for an already detected storage-buffer overflow.
///
/// This helper does not test the count. Default/Metal records use the legacy message;
/// custom records also carry the `mir_kernel_storage_buffer_limit` issue and detail.
pub fn storage_buffer_limit_error(
    buffer_count: usize,
    limit: StorageBufferLimitRecord,
) -> crate::abi::MirAbiError {
    if limit == DEFAULT_STORAGE_BUFFER_LIMIT || limit == METAL_STORAGE_BUFFER_LIMIT {
        return crate::abi::MirAbiError::new(format!(
            "kernel storage-buffer count {buffer_count} exceeds the {}-buffer binding maximum; \
             the decomposition must split the body",
            limit.max_storage_buffers
        ));
    }
    crate::abi::MirAbiError::with_detail(
        format!(
            "kernel storage-buffer count {buffer_count} exceeds the {}; \
             the decomposition must split the body",
            limit.binding_limit_phrase()
        ),
        "mir_kernel_storage_buffer_limit",
        format!(
            "lane={} max_storage_buffers={}",
            limit.lane, limit.max_storage_buffers
        ),
    )
}

/// Invocation-header requirements derived from a builtin dependency list.
///
/// This is shared classification, not target syntax. `Default` sets every flag false;
/// `from_builtins(&[])` instead requests the conventional global-invocation header.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MirKernelBuiltinUsage {
    /// A global-invocation builtin is needed, or the classified list was empty.
    pub uses_global_invocation: bool,
    /// At least one scalar or vector workgroup-ID builtin is needed.
    pub uses_workgroup_id: bool,
    /// At least one scalar or vector local-invocation-ID builtin is needed.
    pub uses_local_invocation_id: bool,
    /// A workgroup-size component is needed; its target representation may be a
    /// header parameter or a constant.
    pub uses_workgroup_size: bool,
}

impl MirKernelBuiltinUsage {
    /// Union header requirements without caring about list order or duplicates.
    ///
    /// An empty list still sets `uses_global_invocation` for the default header. Supply
    /// any consumer-added builtin dependencies as well as those in the signature.
    #[must_use]
    pub fn from_builtins(builtins: &[MirKernelBuiltin]) -> Self {
        let mut usage = MirKernelBuiltinUsage {
            uses_global_invocation: builtins.is_empty(),
            uses_workgroup_id: false,
            uses_local_invocation_id: false,
            uses_workgroup_size: false,
        };
        for builtin in builtins {
            match builtin {
                MirKernelBuiltin::GlobalInvocationX
                | MirKernelBuiltin::GlobalInvocationY
                | MirKernelBuiltin::GlobalInvocationZ
                | MirKernelBuiltin::GlobalInvocationId => usage.uses_global_invocation = true,
                MirKernelBuiltin::WorkgroupIdX
                | MirKernelBuiltin::WorkgroupIdY
                | MirKernelBuiltin::WorkgroupIdZ
                | MirKernelBuiltin::WorkgroupId => usage.uses_workgroup_id = true,
                MirKernelBuiltin::LocalInvocationIdX
                | MirKernelBuiltin::LocalInvocationIdY
                | MirKernelBuiltin::LocalInvocationIdZ
                | MirKernelBuiltin::LocalInvocationId => usage.uses_local_invocation_id = true,
                MirKernelBuiltin::WorkgroupSizeX
                | MirKernelBuiltin::WorkgroupSizeY
                | MirKernelBuiltin::WorkgroupSizeZ => usage.uses_workgroup_size = true,
            }
        }
        usage
    }
}

/// Serializable entry reflections and an optional graphics pipeline description.
///
/// Serialization alone does not validate stage compatibility or physical resources.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirGpuReflection {
    /// Entry reflections in producer order; may include compute or graphics stages.
    /// An empty list describes no entries, not a failed reflection operation.
    pub kernels: Vec<MirKernelReflection>,
    /// Graphics pipeline facts when supplied; `None` denotes no attached pipeline,
    /// including ordinary compute-only output.
    pub pipeline: Option<MirGraphicsPipelineReflection>,
}

/// Host-facing description of one emitted compute or graphics entry.
///
/// `abi/reflection.rs` derives compute data from a signature and provides graphics
/// constructors. Collection kernels may need effective-workgroup correction before
/// launch. Source-only graphics entries use `provenance`, not a real MIR function ID.
/// Empty stage-specific lists mean no interface of that kind; they do not imply
/// validation failure. This record does not load code or allocate device resources.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirKernelReflection {
    /// Originating MIR function ID. Source-only fragment construction uses zero as
    /// a placeholder; consult `provenance` before treating this as a program lookup key.
    pub function: MirFunctionId,
    /// Authoritative identity domain of the entry, MIR function or source definition.
    pub provenance: MirKernelProvenance,
    /// Entry identifier supplied by the producer; packet symbol mapping may associate
    /// a logical entry with a different emitted symbol.
    pub entry_name: String,
    /// Execution stage determining the meaning of stage-I/O lists and launch facts.
    pub shader_stage: MirKernelShaderStage,
    /// Buffer-resource reflections, carrying explicit group/binding numbers.
    /// Vector order is producer order, not a substitute for binding identity.
    pub resources: Vec<MirKernelResourceReflection>,
    /// Opaque library-typed stage resources. Empty means none and is omitted on
    /// serialization; missing serialized data defaults to an empty vector.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub bound_resources: Vec<MirBoundResourceReflection>,
    /// Vertex-buffer attributes; empty when the entry has no vertex input interface.
    pub vertex_inputs: Vec<MirVertexInputReflection>,
    /// Vertex outputs or fragment inputs, depending on `shader_stage`.
    /// Shared pipeline checks compare location, format, and interpolation; roles
    /// remain carried metadata rather than part of that comparison.
    pub varyings: Vec<MirVaryingReflection>,
    /// Fragment render-target outputs; empty for entries without that interface.
    pub fragment_outputs: Vec<MirFragmentOutputReflection>,
    /// Declared invocation-builtin parameters with reflected types.
    pub builtin_inputs: Vec<MirKernelBuiltinInputReflection>,
    /// Invocation builtins referenced in the body rather than declared as parameters.
    pub called_builtins: Vec<MirKernelBuiltin>,
    /// Effective threads per workgroup; graphics constructors use `(1, 1, 1)`.
    pub workgroup: MirWorkgroupSize,
    /// Per-axis operation-dependent dispatch extent, not always a thread count.
    pub dispatch_size: MirKernelDispatchSize,
    /// Per-axis workgroup grid as computed by the producer. `from_signature` uses
    /// generic ceiling division; `for_device_unit` applies the collection-operation
    /// correction. Do not infer operation-aware geometry from this field alone.
    pub workgroup_count: MirKernelWorkgroupCount,
    /// Per-launch fault-record slots, with IDs dense from zero. Index/group/helper
    /// faults precede recoverable throws; decimal arithmetic may add a final fatal
    /// site. A nonempty list accompanies a fault-record resource. Empty is omitted
    /// on serialization and missing data defaults to empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fault_sites: Vec<MirFaultSite>,
    /// Launch-argument position of two `u32` words `[first, end)` for partitioned
    /// logical devices, or `None` for an unpartitioned launch. Ordinary lane kernels
    /// offset and bound the grid position; whole-grid reductions interpret the range
    /// as workgroups of their first stage. Absent values are omitted on serialization.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lane_range_binding: Option<u32>,
    /// Per-buffer launch arguments after declared bindings and the lane range. Each
    /// contains `u32` words `[origin, stride]`: subtract the origin from the addressed
    /// coordinate; nonzero stride is a column slab's local row length. `[0, 0]` means
    /// a replica. Unlisted buffers are globally addressed replicas. Empty is omitted
    /// on serialization and missing data defaults to empty.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub slab_origin_bindings: Vec<MirSlabOriginBinding>,
}

/// One buffer-to-launch-argument association for partition-local origin/stride words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirSlabOriginBinding {
    /// Declared buffer binding number, not its index in a resource vector.
    pub buffer: u32,
    /// Launch-argument position carrying this buffer's `[origin, stride]` words.
    /// For a stage that binds a constants block, the block's argument.
    pub position: u32,
    /// Byte offset of the `[origin, stride]` words within the launch argument.
    /// Zero for a standalone slab-origin argument.
    #[serde(default)]
    pub offset_bytes: u32,
}

/// Host response associated with a device fault-record site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirFaultKind {
    /// Terminate with a device kernel fault rather than deliver a handled value.
    Fatal,
    /// Deliver the site's constant text through the error-handling path.
    Recoverable,
}

/// One launch fault-record slot and the host message associated with it.
///
/// The device records a numeric site via atomic minimum; the host resolves the kind
/// and message from this table rather than materializing text on the device.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirFaultSite {
    /// Zero-based fault-record slot; producers number the full kernel list densely.
    pub id: u32,
    /// Whether the host terminates execution or delivers a recoverable error value.
    pub kind: MirFaultKind,
    /// Constant host-visible message for this site; throw reflection may be empty
    /// when no interner was provided to resolve its text symbol.
    pub text: String,
}

/// Host-visible message used for index bounds fault sites.
pub const INDEX_FAULT_TEXT: &str = "index out of range";

/// Library-typed opaque stage resource, separate from typed buffer resources.
///
/// The compiler transports the library's type name without assigning it semantics;
/// this record alone does not establish how a host binds the resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirBoundResourceReflection {
    /// First-level resource binding group.
    pub group: u32,
    /// Binding number within the group.
    pub binding: u32,
    /// Stage-parameter name used to associate the resource with its declaration.
    pub name: String,
    /// Opaque type name as declared by the library; not a semantic `TypeId`.
    pub bound_type: String,
}

/// Identity domain from which an entry reflection was produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirKernelProvenance {
    /// A function ID in the MIR program whose arenas accompany this reflection.
    MirFunction(MirFunctionId),
    /// A semantic source definition, used for entries without a corresponding MIR body.
    SourceFunction(DefId),
}

/// Which draw index advances a vertex-buffer attribute.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirInputStepMode {
    /// Advance the attribute once per vertex.
    Vertex,
    /// Advance the attribute once per instance.
    Instance,
}

impl MirInputStepMode {
    /// Return the fixed lowercase graphics-contract spelling, not a localized label.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Vertex => "vertex",
            Self::Instance => "instance",
        }
    }
}

/// One vertex-buffer attribute and its shader input location.
///
/// Constructors check duplicate locations; byte offset/stride and format compatibility
/// remain producer/consumer obligations. The role is explicit, not inferred from a name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirVertexInputReflection {
    /// Optional source member/semantic name; `None` means no name was carried.
    pub source_name: Option<String>,
    /// Shader input location, required to be unique within the vertex-input list.
    pub location: u32,
    /// Canonical attribute element format.
    pub format: MirVertexInputFormat,
    /// Whether the containing buffer advances per vertex or per instance.
    pub step_mode: MirInputStepMode,
    /// Byte offset of the attribute within a buffer element.
    pub offset_bytes: u64,
    /// Byte distance between successive buffer elements.
    pub stride_bytes: u64,
    /// Explicit stage-I/O meaning from `ShaderStageIoRole`.
    pub role: ShaderStageIoRole,
}

/// Value passed from a vertex stage to its paired fragment stage.
///
/// The shared pipeline reflection constructor checks location, format, and
/// interpolation across stages rather than matching source names. Roles are carried
/// independently and are not compared by that check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirVaryingReflection {
    /// Carried source/semantic name, not the cross-stage matching key.
    pub source_name: String,
    /// Shader varying location, unique within a stage's varying list.
    pub location: u32,
    /// Canonical varying value format.
    pub format: MirVertexInputFormat,
    /// Interpolation contract used between vertex output and fragment input.
    pub interpolation: MirVaryingInterpolation,
    /// Explicit stage-I/O meaning, carried independently of the source name.
    pub role: ShaderStageIoRole,
}

/// Interpolation rule for a vertex-output/fragment-input pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MirVaryingInterpolation {
    /// Perspective-correct interpolation.
    Perspective,
    /// Linear interpolation without perspective correction.
    Linear,
    /// No interpolation; the primitive supplies one value.
    Flat,
}

/// One fragment-stage output location and value format.
///
/// This describes a shader value, not the pipeline's attachment texture format.
/// Fragment reflection construction rejects duplicate output locations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MirFragmentOutputReflection {
    /// Render-target output location, unique within the fragment-output list.
    pub location: u32,
    /// Canonical shader output value format.
    pub format: MirVertexInputFormat,
    /// Explicit stage-I/O meaning, separate from the attachment location.
    pub role: ShaderStageIoRole,
}
