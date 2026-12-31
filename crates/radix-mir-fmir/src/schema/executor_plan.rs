//! Serializable executor-plan selections and explicit runtime binding facts.
//!
//! Projects target-neutral MIR plan records into owned FMIR wire records. Static selections
//! describe library entries or generated-kernel fallbacks; the separate v2 payload adds
//! fixed-capacity allocations, bounded views, and tagged invocation-state sources. These
//! records do not own kernel bodies, actual invocation values, device handles, or execution.
//! `schema/device.rs` owns their section carriers and outer version fields.
//!
//! Projection preserves producer order and data without admission. Layout and scalar enums
//! become their Rust debug spellings; kernel indices that exceed `u32` become `u32::MAX`,
//! rather than causing a panic. Consumers must check versions, index shape, and ranges before
//! use. `schema/executor_plan_admission.rs` owns focused v2 structural admission; static
//! device-section selection checks live in `schema/admit.rs`. Deserializing a record alone
//! proves neither semantic correctness nor backend support. All work here is in-memory
//! cloning/conversion, with no diagnostics, I/O, allocation on a device, or process launch.

use super::wire::{
    WireBinding, WireBufferLifetime, WireBufferRole, WireInitializationPolicy, WireStorageLayout,
};
use serde::{Deserialize, Serialize};

/// One ordered selection of a library body or a generated-kernel fallback.
///
/// The associated section must supply one row per program kernel in index order. This wire
/// record can represent malformed data; construction and deserialization do not enforce the
/// section's shape, validate bindings, or prove that a named library body is available.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireExecutorPlan {
    /// Zero-based program-kernel or compiled-schedule index; section rows must be in this order.
    pub kernel_index: u32,
    /// Selected logical library entry; `None` retains the generated-kernel fallback.
    ///
    /// An empty `Some` string is not normalized to `None` by projection or focused v2 admission.
    pub library_entry: Option<String>,
    /// Logical operation and ordered input/output view names for this selection.
    pub logical_signature: WireLogicalSignature,
    /// Primary dimensions, element strides, layout, and workgroup grid for the selected body.
    pub primary_bind: WireBindDescriptor,
    /// Named device-program view binds in producer order; empty means no additional rows.
    pub binds: Vec<WireLibraryBind>,
    /// Named scalar bit patterns in producer order; empty means no scalar rows.
    pub uniforms: Vec<WireUniformBinding>,
    /// Explicit named view offsets and element strides; empty means none are declared.
    pub offsets: Vec<WireOffsetBinding>,
    /// Scratch requirement; `None` declares no workspace, not a missing computation.
    pub workspace: Option<WireWorkspaceBinding>,
    /// Capabilities the executor must resolve before dispatch; empty declares no requirements.
    pub backend_requirements: Vec<WireBackendRequirement>,
    /// Pass, rule revision, and producer graph nodes that justified the selection.
    pub provenance: WirePlanProvenance,
}

/// Operation and ordered logical view names, independent of emitted kernel syntax.
///
/// Names describe the producer's logical interface, not buffer IDs. Empty input or output
/// lists represent no views on that side; individual names must not be empty on the static
/// device-section admission path.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireLogicalSignature {
    /// Nonempty logical operation name on the static section path, not an emitted symbol.
    pub operation: String,
    /// Logical input view names in signature order; an empty list declares no inputs.
    pub inputs: Vec<String>,
    /// Logical output view names in signature order; an empty list declares no outputs.
    pub outputs: Vec<String>,
}

/// Primary shape, element strides, layout spelling, and workgroup counts for a selection.
///
/// The static device-section gate requires nonempty equal-rank dimensions and strides, all
/// positive, plus a nonempty layout and nonzero grid components. It does not parse the
/// layout string into a layout enum. Projection alone does not run those checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireBindDescriptor {
    /// Logical element extents in outer-to-inner axis order.
    pub dims: Vec<u64>,
    /// Physical element strides in the same axis order as `dims`, not byte strides.
    pub strides: Vec<u64>,
    /// Producer layout debug spelling, for example `RowMajor`; admission only checks nonemptiness.
    pub layout: String,
    /// Workgroup counts `[x, y, z]`, not workgroup size or total invocation counts.
    pub grid: [u64; 3],
}

/// Named logical buffer view bound to one device-program binding slot.
///
/// Dimensions and element strides describe the view, not allocation capacity. The static
/// section gate checks names and positive equal-rank shape vectors, but this record does
/// not itself establish that the slot exists in the companion device program.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireLibraryBind {
    /// Logical view name used by the selected body, not an allocation ID.
    pub name: String,
    /// Device-program binding group containing this slot.
    pub group: u32,
    /// Binding slot within `group`.
    pub binding: u32,
    /// Logical element extents in outer-to-inner axis order.
    pub dims: Vec<u64>,
    /// Physical element strides in the same axis order as `dims`.
    pub strides: Vec<u64>,
    /// Base offset from the allocation start in elements; zero begins at the allocation base.
    pub offset_elements: u64,
}

/// Named scalar bit pattern supplied by a static selection.
///
/// The static section gate accepts `F32`, `F16`, `U32`, and `I32` spellings. This is not a
/// tagged runtime cursor; dynamic invocation sources use `WireExecutorPlanSource`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireUniformBinding {
    /// Nonempty logical scalar name on the static section path.
    pub name: String,
    /// Case-sensitive producer scalar debug spelling (`F32`, `F16`, `U32`, or `I32`).
    pub ty: String,
    /// Raw scalar bit pattern in a `u32` carrier, not a numeric conversion of a float.
    pub bits: u32,
}

/// Explicit base offset and element strides for a named logical view.
///
/// The static section gate requires a nonempty name and nonempty positive strides. It
/// does not cross-check this row against a `WireLibraryBind` or an allocation's capacity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireOffsetBinding {
    /// Logical view name to which these offset/stride facts apply.
    pub name: String,
    /// Base offset from the allocation start in elements; zero selects the base.
    pub offset_elements: u64,
    /// Physical element strides in logical axis order; static admission requires positive entries.
    pub strides: Vec<u64>,
}

/// Scratch storage requirement, not an allocated buffer or device handle.
///
/// The static section gate requires nonzero alignment and a byte size divisible by it;
/// it does not require power-of-two alignment or a nonzero byte size.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireWorkspaceBinding {
    /// Scratch byte count; zero is representable and accepted with valid alignment.
    pub bytes: u64,
    /// Required byte alignment; static admission rejects zero and nondivisible byte counts.
    pub alignment: u32,
}

/// Backend capability declared by a selected library body.
///
/// Static section admission checks that both strings are nonempty, not that the backend
/// implements the feature. The executor must resolve support before dispatch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireBackendRequirement {
    /// Backend identity spelling, such as `metal`; not resolved by this record.
    pub backend: String,
    /// Required capability spelling in that backend's namespace.
    pub feature: String,
}

/// Producer recognition provenance retained for auditing a selection.
///
/// Node IDs belong to the producer's canonical graph, not MIR function IDs or wire buffer
/// IDs. Static section admission requires a pass name and at least one source node; it
/// does not interpret the revision or prove that the recognition rule was correct.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WirePlanProvenance {
    /// Nonempty name of the compiler pass that made the selection.
    pub pass: String,
    /// Producer recognition-rule revision; not the FMIR section or payload version.
    pub revision: u32,
    /// Canonical producer-graph node IDs in producer order; static admission rejects an empty list.
    pub source_nodes: Vec<u32>,
}

impl WireExecutorPlan {
    /// Project one target-neutral selection, preserving all list order and scalar bits.
    ///
    /// Clones owned strings and vectors and spells layout/uniform enums with Rust debug
    /// formatting. A kernel index outside `u32` is encoded as `u32::MAX`, without an error or
    /// panic. Callers must ensure indices fit and run section admission before using the
    /// result; this conversion does not validate names, bindings, or backend requirements.
    #[must_use]
    #[cfg(feature = "kir")]
    pub fn from_mir(selection: &radix_kir_lower::LibrarySelection) -> Self {
        Self {
            kernel_index: u32::try_from(selection.kernel_index).unwrap_or(u32::MAX),
            library_entry: selection.library_entry.clone(),
            logical_signature: WireLogicalSignature {
                operation: selection.logical_signature.operation.clone(),
                inputs: selection.logical_signature.inputs.clone(),
                outputs: selection.logical_signature.outputs.clone(),
            },
            primary_bind: WireBindDescriptor {
                dims: selection.bind.dims.clone(),
                strides: selection.bind.strides.clone(),
                layout: format!("{:?}", selection.bind.layout),
                grid: [
                    selection.bind.grid.x,
                    selection.bind.grid.y,
                    selection.bind.grid.z,
                ],
            },
            binds: selection
                .binds
                .iter()
                .map(|bind| WireLibraryBind {
                    name: bind.name.clone(),
                    group: bind.binding.group,
                    binding: bind.binding.binding,
                    dims: bind.dims.clone(),
                    strides: bind.strides.clone(),
                    offset_elements: bind.offset_elements,
                })
                .collect(),
            uniforms: selection
                .uniforms
                .iter()
                .map(|uniform| WireUniformBinding {
                    name: uniform.name.clone(),
                    ty: format!("{:?}", uniform.ty),
                    bits: uniform.bits,
                })
                .collect(),
            offsets: selection
                .offsets
                .iter()
                .map(|offset| WireOffsetBinding {
                    name: offset.name.clone(),
                    offset_elements: offset.offset_elements,
                    strides: offset.strides.clone(),
                })
                .collect(),
            workspace: selection.workspace.map(|workspace| WireWorkspaceBinding {
                bytes: workspace.bytes,
                alignment: workspace.alignment,
            }),
            backend_requirements: selection
                .backend_requirements
                .iter()
                .map(|requirement| WireBackendRequirement {
                    backend: requirement.backend.clone(),
                    feature: requirement.feature.clone(),
                })
                .collect(),
            provenance: WirePlanProvenance {
                pass: selection.provenance.pass.clone(),
                revision: selection.provenance.revision,
                source_nodes: selection.provenance.source_nodes.clone(),
            },
        }
    }
}

// ---------------------------------------------------------------------------
// Executor-plan v2: explicit allocation, view, and runtime-source facts
// ---------------------------------------------------------------------------

/// Payload ABI version accepted for records carrying explicit runtime binding facts.
///
/// Tracks `radix_mir_core::EXECUTOR_PLAN_RUNTIME_BIND_ABI_VERSION`. It is not the outer FMIR
/// section version, even though their current numbers agree. Static selections never
/// acquire runtime meaning merely because a section version changes.
pub const EXECUTOR_PLAN_V2_VERSION: u16 = 2;
/// Outer FMIR section version accepted for the v2 runtime-binding carrier.
///
/// Checked separately from the payload's `abi_version` by the version-aware admission helper.
pub const EXECUTOR_PLAN_SECTION_V2_VERSION: u32 = 2;

/// Typed invocation-state field selected by a runtime launch binding.
///
/// Known fields carry `u32` values in the producer's invocation-state contract and serialize
/// with snake-case names. This record selects a field, not its current value. `Unknown`
/// explicitly preserves an unsupported name for rejection; arbitrary unknown serialized enum
/// tags do not automatically decode into that variant.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireRuntimeSource {
    /// Absolute position of the current invocation.
    Position,
    /// Valid K/V length after the append for the current invocation.
    ValidLenAfter,
    /// Number of query rows in the current invocation.
    QueryRows,
    /// Monotonic sequence/reset epoch.
    SequenceEpoch,
    /// Unsupported source spelling retained as the variant's string payload for admission
    /// rejection.
    ///
    /// This is not a compatibility fallback and must not be replaced by a guessed cursor.
    Unknown(String),
}

/// Explicit scalar-source tag for a v2 launch binding.
///
/// A constant contains its type spelling and raw bits; a runtime arm selects an invocation
/// field. Focused admission rejects unknown runtime fields but does not validate constant
/// type strings or reinterpret legacy static uniforms as runtime state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WireExecutorPlanSource {
    /// A compile-time scalar value.
    Constant {
        /// Case-sensitive scalar debug spelling; focused v2 admission does not check this string.
        ty: String,
        /// Raw scalar bits.
        bits: u32,
    },
    /// A value read from the typed invocation-state buffer.
    Runtime {
        /// Invocation-state field selected by this source.
        source: WireRuntimeSource,
    },
}

/// Program-local identity and residency posture of a fixed-capacity allocation.
///
/// The numeric ID, not the name, joins allocation facts to views and launch bindings.
/// Focused v2 admission requires a nonzero unique ID and a nonempty name. These fields
/// are declarations, not a physical device allocation or an ownership token.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireAllocationIdentity {
    /// Nonzero allocation ID, unique within the v2 payload; not a physical device handle.
    pub id: u32,
    /// Nonempty logical allocation name; identity joins use `id`, not this string.
    pub name: String,
    /// Program-level input/output access posture, independent of initialization policy.
    pub role: WireBufferRole,
    /// Declared storage layout/residency marker, not proof of backend support.
    pub storage: WireStorageLayout,
    /// Allocation lifetime; must equal the enclosing allocation fact's repeated lifetime.
    pub lifetime: WireBufferLifetime,
}

/// Declared capacity, dtype, lifetime, and initialization of one allocation.
///
/// Capacity must be positive and the repeated lifetime must agree with `buffer.lifetime`.
/// The dtype is checked against the supported byte-width table when validating a view;
/// a fact with no associated view currently receives only the nonempty-string check.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireAllocationFact {
    /// Identity and residency facts joined to views and launch bindings by `buffer.id`.
    pub buffer: WireAllocationIdentity,
    /// Case-sensitive element spelling; view validation accepts `F16`, `BF16`, `F32`, `U32`, `I32`.
    pub dtype: String,
    /// Positive fixed allocation capacity in bytes, distinct from any logical view span.
    pub capacity_bytes: u64,
    /// Repeated lifetime fact; focused admission requires equality with `buffer.lifetime`.
    pub lifetime: WireBufferLifetime,
    /// Declared route to the first defined state; admission does not perform initialization.
    pub initialization: WireInitializationPolicy,
}

/// Bounded strided logical view over a declared allocation.
///
/// Focused admission requires nonempty equal-rank positive dimensions and strides. It
/// computes the addressed element span, scales it by dtype width, and requires it to fit
/// `maximum_span`. After scaling the static element base to bytes, base plus declared span
/// must fit allocation capacity with checked arithmetic. Overlapping views are not prohibited;
/// duplicate `(allocation, static_base, maximum_span)` keys are rejected.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireViewFact {
    /// ID of an allocation in the same v2 payload; sibling views may share this ID.
    pub allocation: u32,
    /// Positive logical element extents in outer-to-inner order; empty shapes are rejected.
    pub logical_dims: Vec<u64>,
    /// Positive element strides in the same axis order and with the same rank as `logical_dims`.
    pub strides: Vec<u64>,
    /// Static base offset in elements; zero starts at the allocation base.
    pub static_base: u64,
    /// Positive byte span from `static_base`; may exceed the addressed span but must fit capacity.
    pub maximum_span: u64,
}

/// Compatibility name for `WireAllocationFact`; it has the same representation and admission rules.
pub type WireAllocation = WireAllocationFact;
/// Compatibility name for `WireViewFact`; it denotes a bounded view, not allocation capacity.
pub type WireAllocationView = WireViewFact;

/// One kernel binding slot exposing a byte range of a declared allocation.
///
/// Focused admission requires an in-range kernel, a unique `(kernel, group, binding)` key,
/// a known allocation, and a positive span fitting capacity without overflow. The range
/// is checked directly against the allocation, not matched to a `WireViewFact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireLaunchBinding {
    /// Zero-based selection index; projection uses `u32::MAX` if a producer index does not fit.
    pub kernel_index: u32,
    /// Allocation ID in this payload, not a backend handle or a view index.
    pub handle: u32,
    /// Target-neutral group/slot; unique per kernel within the launch-binding list.
    pub binding: WireBinding,
    /// Static byte offset from the allocation base; zero begins at the base.
    pub byte_offset: u64,
    /// Positive byte span exposed to this launch; offset plus span must not exceed capacity.
    pub view_span: u64,
    /// Tagged constant or invocation-state field; never inferred from names or constant bits.
    pub runtime_source: WireExecutorPlanSource,
}

/// Runtime-binding payload mirrored from the target-neutral MIR v2 executor plan.
///
/// The payload ABI version is separate from its outer section version. Focused admission
/// requires ordered selections matching the caller's kernel count and at least one tagged
/// runtime source. Empty views are allowed; allocations need not all be referenced. This
/// record carries static descriptors and source tags, never current invocation values.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WireExecutorPlanV2 {
    /// Payload ABI version, required to equal `EXECUTOR_PLAN_V2_VERSION` at focused admission.
    pub abi_version: u16,
    /// One selection per companion program kernel, ordered by contiguous zero-based kernel index.
    pub selections: Vec<WireExecutorPlan>,
    /// Allocation facts with unique nonzero IDs; unreferenced allocation rows are allowed.
    pub allocations: Vec<WireAllocationFact>,
    /// Bounded logical views; empty declares none and does not suppress launch-range checks.
    pub views: Vec<WireViewFact>,
    /// Per-kernel byte ranges and source tags; admission requires at least one runtime source.
    pub launch_bindings: Vec<WireLaunchBinding>,
}

impl WireExecutorPlanV2 {
    /// Project a typed v2 payload without changing its version or admitting its facts.
    ///
    /// Preserves list order, allocation IDs, ranges, initialization, and source tags. Enum
    /// spellings use debug formatting, and oversized selection or launch kernel indices
    /// become `u32::MAX`. The caller must validate the result and supply the outer section
    /// version separately; no version is stamped or inferred here.
    #[must_use]
    #[cfg(feature = "kir")]
    pub fn from_mir(plan: &radix_kir_lower::device_program_plans::ExecutorPlanExtensionV2) -> Self {
        Self {
            abi_version: plan.abi_version,
            selections: plan
                .selections
                .iter()
                .map(WireExecutorPlan::from_mir)
                .collect(),
            allocations: plan.allocations.iter().map(wire_allocation).collect(),
            views: plan.views.iter().map(wire_view).collect(),
            launch_bindings: plan
                .launch_bindings
                .iter()
                .map(wire_launch_binding)
                .collect(),
        }
    }
}

/// Preserve capacity and the repeated lifetime; dtype spelling is checked later by view admission.
#[cfg(feature = "kir")]
fn wire_allocation(
    allocation: &radix_kir_lower::device_program_plans::AllocationFact,
) -> WireAllocationFact {
    WireAllocationFact {
        buffer: WireAllocationIdentity {
            id: allocation.buffer.id.0,
            name: allocation.buffer.name.clone(),
            role: wire_buffer_role(allocation.buffer.role),
            storage: wire_storage_layout(allocation.buffer.storage),
            lifetime: wire_buffer_lifetime(allocation.buffer.lifetime),
        },
        dtype: format!("{:?}", allocation.dtype),
        capacity_bytes: allocation.capacity_bytes,
        lifetime: wire_buffer_lifetime(allocation.lifetime),
        initialization: wire_initialization(allocation.initialization),
    }
}

/// Copy the producer's bounded view; never infer capacity or dimensions from a flattened span.
#[cfg(feature = "kir")]
fn wire_view(view: &radix_kir_lower::device_program_plans::ViewFact) -> WireViewFact {
    WireViewFact {
        allocation: view.allocation.0,
        logical_dims: view.logical_dims.clone(),
        strides: view.strides.clone(),
        static_base: view.static_base,
        maximum_span: view.maximum_span,
    }
}

/// Preserve byte ranges and tagged sources; oversized host indices use the same selection sentinel.
#[cfg(feature = "kir")]
fn wire_launch_binding(
    binding: &radix_kir_lower::device_program_plans::LaunchBinding,
) -> WireLaunchBinding {
    WireLaunchBinding {
        kernel_index: u32::try_from(binding.kernel_index).unwrap_or(u32::MAX),
        handle: binding.handle.0,
        binding: WireBinding {
            group: binding.binding.group,
            binding: binding.binding.binding,
        },
        byte_offset: binding.byte_offset,
        view_span: binding.view_span,
        runtime_source: wire_source(binding.runtime_source),
    }
}

/// Keep the source discriminant explicit so constants cannot become runtime cursors by convention.
#[cfg(feature = "kir")]
fn wire_source(
    source: radix_kir_lower::device_program_plans::ExecutorPlanSource,
) -> WireExecutorPlanSource {
    match source {
        radix_kir_lower::device_program_plans::ExecutorPlanSource::Constant { ty, bits } => {
            WireExecutorPlanSource::Constant {
                ty: format!("{ty:?}"),
                bits,
            }
        }
        radix_kir_lower::device_program_plans::ExecutorPlanSource::Runtime(source) => {
            WireExecutorPlanSource::Runtime {
                source: wire_runtime_source(source),
            }
        }
    }
}

/// Map known invocation fields exhaustively; the producer has no unknown-source fallback.
#[cfg(feature = "kir")]
fn wire_runtime_source(
    source: radix_kir_lower::device_program_plans::RuntimeSource,
) -> WireRuntimeSource {
    match source {
        radix_kir_lower::device_program_plans::RuntimeSource::Position => {
            WireRuntimeSource::Position
        }
        radix_kir_lower::device_program_plans::RuntimeSource::ValidLenAfter => {
            WireRuntimeSource::ValidLenAfter
        }
        radix_kir_lower::device_program_plans::RuntimeSource::QueryRows => {
            WireRuntimeSource::QueryRows
        }
        radix_kir_lower::device_program_plans::RuntimeSource::SequenceEpoch => {
            WireRuntimeSource::SequenceEpoch
        }
    }
}

/// Preserve access posture independently of initialization and observation facts.
#[cfg(feature = "kir")]
fn wire_buffer_role(role: radix_kir_lower::BufferRole) -> WireBufferRole {
    match role {
        radix_kir_lower::BufferRole::Input => WireBufferRole::Input,
        radix_kir_lower::BufferRole::Output => WireBufferRole::Output,
        radix_kir_lower::BufferRole::InOut => WireBufferRole::InOut,
    }
}

/// Preserve every storage marker without claiming that the consuming backend can execute it.
#[cfg(feature = "kir")]
fn wire_storage_layout(storage: radix_mir_core::MirTensorStorageLayout) -> WireStorageLayout {
    match storage {
        radix_mir_core::MirTensorStorageLayout::HostOwned => WireStorageLayout::HostOwned,
        radix_mir_core::MirTensorStorageLayout::DeviceHandle => WireStorageLayout::DeviceHandle,
        // Preserve sparse residency rather than silently presenting a dense host/device layout.
        radix_mir_core::MirTensorStorageLayout::Sparse => WireStorageLayout::Sparse,
    }
}

/// Retain the producer lifetime rather than deriving it from a view or binding.
#[cfg(feature = "kir")]
fn wire_buffer_lifetime(lifetime: radix_kir_lower::BufferLifetime) -> WireBufferLifetime {
    match lifetime {
        radix_kir_lower::BufferLifetime::PerProgram => WireBufferLifetime::PerProgram,
        radix_kir_lower::BufferLifetime::PerStep => WireBufferLifetime::PerStep,
        radix_kir_lower::BufferLifetime::ObservationPoint => WireBufferLifetime::ObservationPoint,
    }
}

/// Retain how storage becomes defined without performing initialization or inferring it from role.
#[cfg(feature = "kir")]
fn wire_initialization(
    initialization: radix_kir_lower::device_semantics::InitializationPolicy,
) -> WireInitializationPolicy {
    match initialization {
        radix_kir_lower::device_semantics::InitializationPolicy::ZeroFill => {
            WireInitializationPolicy::ZeroFill
        }
        radix_kir_lower::device_semantics::InitializationPolicy::HostProvided => {
            WireInitializationPolicy::HostProvided
        }
        radix_kir_lower::device_semantics::InitializationPolicy::KernelInitialized => {
            WireInitializationPolicy::KernelInitialized
        }
    }
}
