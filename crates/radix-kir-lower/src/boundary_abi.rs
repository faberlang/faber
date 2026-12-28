//! Typed host/device region-call metadata, descriptor identity, and boundary checks.
//!
//! `derive_boundary_calls` groups each non-kernel function's ordinary calls to known
//! kernels into one prepared region. The submission identity is the region, not an
//! individual kernel; membership preserves first encounter in block/statement vector
//! order and is deduplicated. This is a static scan, not a dynamic execution schedule.
//! `crate::host_partition` derives these calls after constructing a device program and
//! runs `validate_boundary_abi` before handing the partition to consumers.
//!
//! Validation reads already validated MIR and its matching type/layout context. It
//! checks recognized direct-call shapes, arity, exact carried element types, known
//! total element counts, simple output lifetime/aliasing, and reuse of a kernel's
//! earlier result as its own input. Equal counts do not prove equal tensor axes or
//! ranks. It returns the first typed `BoundaryAbiError`; it is not general alias
//! analysis, CFG dataflow, or semantic typechecking. Missing function
//! IDs, unresolved operand types, and unknown declared extents are skipped, so the
//! coherent validated input and derived call-list preconditions matter.
//!
//! `derive_host_device_calls` projects partition/record facts into preparation data:
//! one-based region identity, member entry names, resource bindings, numeric argument
//! layout, and recorded effects. `crate::artifact_completeness` cross-checks selected
//! fields against packet facts; projection alone is not a completeness certificate.
//! Descriptor hashing covers an ordered subset of these facts, not artifact content.
//! All operations are in-memory: no diagnostics are published, emitted text parsed,
//! files written, tools launched, or device work submitted here.

use crate::device_program::{
    BufferId, BufferRole, DeviceProgram, DeviceProgramError, LaunchId, RegionId,
};
use crate::device_semantics::{
    DeviceEffectBoundaryKind, DeviceLegalityFacts, DeviceSemantics, SemanticValueId,
};
use crate::host_partition::{CallsiteId, HostPartition, PartitionRecord, callee_function_ids};
use handroll::FxHashMap;
use radix_mir::abi::{RUNTIME_SHAPED_ELEMENT_COUNT, device_view_element_count};
use radix_mir::layout::MirLayoutKind;
use radix_mir::{
    MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirLocalId, MirOperand,
    MirPlace, MirPlaceBase, MirProgram, MirStatementKind, MirTempId, MirType, MirValidationContext,
    MirValueId, MirValueKind,
};
use radix_types::Type;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Accepted version of the host-to-prepared-region call contract.
///
/// This is a distinct compatibility field from the enclosing device-program wire
/// version. Wire consumers require the accepted call version; packet preparation
/// must agree with this contract before invoking a region.
pub const HOST_CALL_ABI_VERSION: u32 = 8;

/// Ordered kernel and launch-occurrence membership of one prepared submission region.
///
/// Derived regions preserve call-statement encounter order including repeated invocations
/// (`A -> B -> A` keeps all three occurrences). When constructed alongside a [`DeviceProgram`],
/// `launches` carries the ordered [`LaunchId`] occurrences consumed by runtime preparation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedRegion {
    /// Program-local kernel IDs in call-statement encounter order, preserving repetitions
    /// (`A -> B -> A` yields `[A, B, A]`).
    pub kernels: Vec<MirFunctionId>,
    /// Ordered launch occurrences (`LaunchId`) matching this region's invocations when paired
    /// with a constructed [`DeviceProgram`]; empty when derived from raw MIR alone.
    pub launches: Vec<LaunchId>,
}

impl PreparedRegion {
    /// Test for exactly one member occurrence; empty regions are not considered minimal.
    #[must_use]
    pub fn is_minimal(&self) -> bool {
        if !self.launches.is_empty() {
            self.launches.len() == 1
        } else {
            self.kernels.len() == 1
        }
    }
}

/// One host function's statically discovered region of device kernel calls.
///
/// This groups all discovered calls in the function; it does not identify one source
/// callsite or preserve repeated dynamic submissions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BoundaryCall {
    /// Calling host function ID in the same program as the region's members.
    pub host: MirFunctionId,
    /// Prepared submission membership derived from this host function's statements.
    pub region: PreparedRegion,
}

/// Stable diagnostic category of a rejected host/device boundary call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryAbiKind {
    /// A resolved carried element type differs from the declared element type.
    Type,
    /// Wrong argument count, or a carried total element count differs from a known
    /// declared count. This category does not compare individual tensor axes.
    Shape,
    /// Output storage is a plain host parameter local.
    Lifetime,
    /// Output storage aliases a plain local used as a read-only input.
    Mutation,
    /// A call reads a tracked earlier result of the same kernel.
    Observation,
    /// A discovered callee cannot be represented by the direct prepared-region call.
    /// Direct function IDs, constant-function operands, and closures are admitted;
    /// semantic-definition callees are admitted only when they have no explicit
    /// type arguments and uniquely resolve to one program function.
    CallsiteShape,
}

impl BoundaryAbiKind {
    /// Return the fixed diagnostic spelling, including `callsite-shape`; no localization.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Type => "type",
            Self::Shape => "shape",
            Self::Lifetime => "lifetime",
            Self::Mutation => "mutation",
            Self::Observation => "observation",
            Self::CallsiteShape => "callsite-shape",
        }
    }
}

/// First boundary-call violation, carrying program-local host/kernel identities.
///
/// Argument positions are zero-based. These errors do not publish diagnostics; callers
/// choose how to render the category from `class()` and the structured fields.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BoundaryAbiError {
    /// Argument count differs from the kernel declaration; classified as `Shape`.
    Arity {
        /// Calling host MIR function ID.
        host: MirFunctionId,
        /// Target device kernel MIR function ID.
        kernel: MirFunctionId,
        /// Declared kernel parameter count.
        expected: usize,
        /// Actual number of passed arguments.
        found: usize,
    },
    /// Both element types resolve but are not semantically equal; no implicit
    /// widening is applied to carried values at this boundary.
    Type {
        /// Calling host MIR function ID.
        host: MirFunctionId,
        /// Target device kernel MIR function ID.
        kernel: MirFunctionId,
        /// Zero-based declared parameter position.
        position: usize,
        /// Kernel's declared boundary element type.
        expected: MirType,
        /// Carried argument's resolved boundary element type.
        found: MirType,
    },
    /// A known declared element count differs from the carried count, including
    /// an unresolvable carried count. Unknown declared counts are not rejected here.
    Shape {
        /// Calling host MIR function ID.
        host: MirFunctionId,
        /// Target device kernel MIR function ID.
        kernel: MirFunctionId,
        /// Zero-based declared parameter position.
        position: usize,
        /// Statically resolved declared element count.
        expected_count: u64,
        /// Resolved carried count; `None` means the carried extent could not be resolved.
        found_count: Option<u64>,
    },
    /// A direct output, or a tracked temp-to-local output copy, targets a host
    /// parameter local and would write caller-owned storage.
    Lifetime {
        /// Calling host MIR function ID.
        host: MirFunctionId,
        /// Target device kernel MIR function ID.
        kernel: MirFunctionId,
        /// Host parameter local receiving the output.
        parameter: MirLocalId,
    },
    /// A direct output or tracked copy targets the same plain local as an input.
    /// This is storage-ID tracking, not a general projected-place alias proof.
    Mutation {
        /// Calling host MIR function ID.
        host: MirFunctionId,
        /// Target device kernel MIR function ID.
        kernel: MirFunctionId,
        /// Plain local used both as an input and as output storage.
        local: MirLocalId,
    },
    /// A call argument is a tracked earlier result of this same kernel. The
    /// device-program model has one producing launch, so that result cannot serve
    /// as a separately launched earlier input.
    Observation {
        /// Calling host MIR function ID.
        host: MirFunctionId,
        /// Target device kernel MIR function ID.
        kernel: MirFunctionId,
        /// Tracked host local. For a direct pending-temp observation this carries the
        /// temp number wrapped as `MirLocalId`, not an actual local identity.
        local: MirLocalId,
    },
    /// A discovered kernel call uses a callee form that the direct region-call
    /// consumer cannot lower. Rejection prevents referencing a non-emitted kernel
    /// body rather than the prepared-region entry.
    UnlowerableCallsiteShape {
        /// Calling host MIR function ID.
        host: MirFunctionId,
        /// Target device kernel MIR function ID.
        kernel: MirFunctionId,
    },
}

impl BoundaryAbiError {
    /// Map to the diagnostic category; malformed arity is a shape error, not a type error.
    #[must_use]
    pub fn class(&self) -> BoundaryAbiKind {
        match self {
            Self::Arity { .. } | Self::Shape { .. } => BoundaryAbiKind::Shape,
            Self::Type { .. } => BoundaryAbiKind::Type,
            Self::Lifetime { .. } => BoundaryAbiKind::Lifetime,
            Self::Mutation { .. } => BoundaryAbiKind::Mutation,
            Self::Observation { .. } => BoundaryAbiKind::Observation,
            Self::UnlowerableCallsiteShape { .. } => BoundaryAbiKind::CallsiteShape,
        }
    }
}

impl fmt::Display for BoundaryAbiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Arity {
                host,
                kernel,
                expected,
                found,
            } => write!(
                f,
                "boundary call f{} → kernel f{} passes {found} arguments but the kernel declares {expected} parameters (wrong call shape)",
                host.0, kernel.0
            ),
            Self::Type {
                host,
                kernel,
                position,
                expected,
                found,
            } => write!(
                f,
                "boundary call f{} → kernel f{} argument {position} carries element type ty#{} but the boundary declares ty#{} (wrong type)",
                host.0,
                kernel.0,
                found.semantic_id().0,
                expected.semantic_id().0
            ),
            Self::Shape {
                host,
                kernel,
                position,
                expected_count,
                found_count,
            } => write!(
                f,
                "boundary call f{} → kernel f{} argument {position} carries element count {} but the boundary declares {expected_count} (wrong shape)",
                host.0,
                kernel.0,
                found_count.map_or_else(|| "unresolvable".to_owned(), |count| count.to_string(),),
            ),
            Self::Lifetime {
                host,
                kernel,
                parameter,
            } => write!(
                f,
                "boundary call f{} → kernel f{} writes its output into host parameter _{}; the region's output escapes into caller-owned storage (wrong lifetime)",
                host.0, kernel.0, parameter.0
            ),
            Self::Mutation {
                host,
                kernel,
                local,
            } => write!(
                f,
                "boundary call f{} → kernel f{} writes its output into the same storage as its input _{}; the device input slot is read-only, writing it mutates a read-only resource",
                host.0, kernel.0, local.0
            ),
            Self::Observation {
                host,
                kernel,
                local,
            } => write!(
                f,
                "boundary call f{} → kernel f{} passes the kernel's own output (from _{} ) back in as an input; the region result is observed before the producing launch ran (observation of unlaunched work)",
                host.0, kernel.0, local.0
            ),
            Self::UnlowerableCallsiteShape { host, kernel } => write!(
                f,
                "boundary call f{} → kernel f{} goes through a Definition callee that cannot be mapped to one direct function (ambiguous source or explicit type arguments) — the prepared-region direct call is the only emitted boundary form (unsupported callsite shape)",
                host.0, kernel.0
            ),
        }
    }
}

impl std::error::Error for BoundaryAbiError {}

/// Discover one nonempty prepared region per non-kernel function.
///
/// `device_kernels` must identify the admitted kernels in `program`. Function,
/// block, and statement vector order determines output and member order, preserving
/// repeated kernel occurrences (`A -> B -> A` keeps `[A, B, A]`). Only ordinary `Call`
/// statements participate, not `TryCall` terminators or transitive host calls.
/// `callee_function_ids` resolves supported callee identities; unresolved value
/// callees contribute no targets. No matching calls yields an empty vector.
///
/// This is discovery only: it neither validates the boundary nor allocates resources.
#[must_use]
pub fn derive_boundary_calls(
    program: &MirProgram,
    device_kernels: &[MirFunctionId],
) -> Vec<BoundaryCall> {
    let mut calls = Vec::new();
    for function in &program.functions {
        if device_kernels.contains(&function.id) {
            continue;
        }
        // WHY: Preserve call-statement encounter order including repetitions (`A -> B -> A`)
        // so region schedules never collapse repeated kernel invocations into a deduplicated set.
        let mut region = Vec::new();
        for block in &function.blocks {
            for statement in &block.statements {
                let MirStatementKind::Call { callee, .. } = &statement.kind else {
                    continue;
                };
                for target in callee_function_ids(callee, program) {
                    if device_kernels.contains(&target) {
                        region.push(target);
                    }
                }
            }
        }
        if !region.is_empty() {
            calls.push(BoundaryCall {
                host: function.id,
                region: PreparedRegion {
                    kernels: region,
                    launches: Vec::new(),
                },
            });
        }
    }
    calls
}

/// Discover prepared regions alongside ordered [`LaunchId`] occurrences from `device_program`.
///
/// Caller-scoped `loop_launches` (matching `boundary.host`) take precedence in trace order,
/// falling back to declared [`DeviceProgram::launches`] entries matching each call occurrence.
#[must_use]
pub fn derive_boundary_calls_with_program(
    program: &MirProgram,
    device_program: &DeviceProgram,
) -> Vec<BoundaryCall> {
    let device_kernels: Vec<MirFunctionId> = device_program
        .kernels
        .iter()
        .map(|kernel| kernel.function)
        .collect();
    let mut calls = derive_boundary_calls(program, &device_kernels);
    for call in &mut calls {
        call.region.launches =
            resolve_host_launch_ids(call.host, &call.region.kernels, device_program);
    }
    calls
}

fn resolve_host_launch_ids(
    host: MirFunctionId,
    kernels: &[MirFunctionId],
    device_program: &DeviceProgram,
) -> Vec<LaunchId> {
    let mut loop_entries: Vec<(usize, u32, usize, MirFunctionId, LaunchId)> = device_program
        .loop_launches
        .iter()
        .filter(|(_, loop_launch)| loop_launch.caller == host)
        .filter_map(|(&launch_id, loop_launch)| {
            let unit = device_program
                .launches
                .iter()
                .find(|launch| launch.id == launch_id)
                .and_then(|launch| device_program.kernels.get(launch.kernel_index))?;
            let trace_order = loop_launch.trace.map_or(usize::MAX, |trace| trace.position);
            Some((
                trace_order,
                loop_launch.block.0,
                loop_launch.statement,
                unit.function,
                launch_id,
            ))
        })
        .collect();
    loop_entries.sort_by_key(|(trace_pos, block, stmt, _, launch_id)| {
        (*trace_pos, *block, *stmt, *launch_id)
    });

    let mut by_kernel: BTreeMap<MirFunctionId, Vec<LaunchId>> = BTreeMap::new();
    for launch in &device_program.launches {
        if let Some(unit) = device_program.kernels.get(launch.kernel_index) {
            by_kernel.entry(unit.function).or_default().push(launch.id);
        }
    }
    let mut used_loop = vec![false; loop_entries.len()];
    let mut program_cursor: BTreeMap<MirFunctionId, usize> = BTreeMap::new();
    let mut launches = Vec::with_capacity(kernels.len());
    for &kernel in kernels {
        if let Some(idx) = loop_entries
            .iter()
            .enumerate()
            .position(|(i, (_, _, _, func, _))| !used_loop[i] && *func == kernel)
        {
            used_loop[idx] = true;
            launches.push(loop_entries[idx].4);
            continue;
        }
        if let Some(candidates) = by_kernel.get(&kernel)
            && !candidates.is_empty()
        {
            let cursor = program_cursor.entry(kernel).or_insert(0);
            let chosen = candidates.get(*cursor).copied().unwrap_or(candidates[0]);
            *cursor = (*cursor + 1).min(candidates.len());
            launches.push(chosen);
        }
    }
    launches
}

/// Numeric invocation fields for the direct call to a prepared region.
///
/// Entry names and resources are resolved during preparation, not encoded as dynamic
/// route strings or tensor payloads in this argument record.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionArgumentLayout {
    /// First member's x-axis `workgroup_count * workgroup_width`, including padding.
    /// Not a three-axis volume or the sum of member extents. Projection uses zero when
    /// no first member is found; this field alone does not certify valid geometry.
    pub dispatch_extent: u64,
}

/// Kernel identity and logical entry name used while preparing a region.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemberKernel {
    /// Member MIR function ID within the partition's program.
    pub kernel: MirFunctionId,
    /// Logical entry identity from the device kernel unit; packet facts map it to an
    /// emitted symbol. Projection copies this string without checking for emptiness.
    pub entry: String,
}

/// Program-level buffer role, mirroring `BufferRole` rather than per-slot access mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CallBindingRole {
    /// Host-provided input, used read-only by device slots.
    Input,
    /// Device-produced result eligible for declared readback.
    Output,
    /// Device-resident intermediate shared across kernels.
    InOut,
}

impl CallBindingRole {
    /// Return the fixed kebab-case role spelling, matching the serialized role name.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Input => "input",
            Self::Output => "output",
            Self::InOut => "in-out",
        }
    }

    /// Stable descriptor-byte tag, independent of Rust enum discriminants.
    fn domain_tag(self) -> u8 {
        match self {
            Self::Input => 1,
            Self::Output => 2,
            Self::InOut => 3,
        }
    }
}

impl From<BufferRole> for CallBindingRole {
    fn from(role: BufferRole) -> Self {
        match role {
            BufferRole::Input => Self::Input,
            BufferRole::Output => Self::Output,
            BufferRole::InOut => Self::InOut,
        }
    }
}

/// One member resource slot flattened into a region's preparation record.
///
/// Rows retain member/resource encounter order. Shared buffers may occur repeatedly;
/// the list is not deduplicated, and it carries no allocated device handle.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallBinding {
    /// Numeric program `BufferId`, not a resource vector index or buffer name.
    pub buffer: u32,
    /// Program-level buffer role, distinct from a kernel slot's read/write access.
    pub role: CallBindingRole,
    /// Target-neutral first-level binding group.
    pub group: u32,
    /// Second-level binding number within the group.
    pub binding: u32,
    /// Buffer-version element count copied from the device-program shape fact.
    pub element_count: u64,
    /// Semantic `TypeId` number in the originating arena, not a portable type code.
    pub element_type: u32,
}

/// Recorded policy for preparation misses, chosen before repeated invocation.
///
/// This enum records policy only; this module does not implement a cache, cancellation,
/// or fallback execution. `derive_host_device_calls` always selects preparation outside
/// the hot loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum CallFailureBehavior {
    /// Complete preparation outside repeated invocation, including on a cache miss.
    PrepareOutsideHotLoop,
    /// Refuse an invocation whose preparation is missing; do not interpret on a miss.
    FailClosed,
}

impl CallFailureBehavior {
    /// Stable descriptor-byte tag, independent of Rust enum discriminants.
    fn domain_tag(self) -> u8 {
        match self {
            Self::PrepareOutsideHotLoop => 1,
            Self::FailClosed => 2,
        }
    }
}

/// Prefix for call-descriptor bytes, distinguishing their purpose from artifact bytes.
///
/// The versioned prefix participates in hashing; it does not itself prove the rest
/// of the encoding is injective or make unrelated digest strings type-safe. Its version
/// identifies the descriptor encoding independently of `HOST_CALL_ABI_VERSION`.
const EXECUTION_DESCRIPTOR_DOMAIN_TAG: &[u8] = b"faber.execution-descriptor.v1\0";

/// Preparation-time metadata for one derived boundary region.
///
/// The region index associates this row with a prepared-region entry. Strings and
/// resource rows are preparation facts, not dynamic direct-call arguments; only
/// `argument_layout` describes those numeric invocation fields. Public construction
/// and deserialization do not validate the record or implement its failure policy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HostDeviceCall {
    /// First recorded callsite for this region: host function, block ID, and
    /// statement position. Derivation uses maximum block/statement sentinels if absent.
    pub callsite: CallsiteId,
    /// One-based boundary-call position within this partition; conversion to `u32`
    /// saturates at `u32::MAX`. Not a cross-program persistent identity.
    pub region: u32,
    /// Kernel/logical-entry pairs in region call order, preserving repeated invocations.
    pub members: Vec<MemberKernel>,
    /// Ordered launch occurrence IDs matching this region's runtime launch schedule.
    pub launches: Vec<LaunchId>,
    /// Resource-slot facts in member/resource order; duplicates are preserved.
    pub bindings: Vec<CallBinding>,
    /// Numeric direct-call argument fields fixed from the first member's launch.
    pub argument_layout: RegionArgumentLayout,
    /// Recorded effect-boundary kinds for member launches, preserving record order.
    /// Selection includes all program launches of member functions, not a dynamic
    /// host-call trace. Repeated kinds remain repeated. Empty means no matching
    /// recorded rows, not independently proven legality.
    pub effect_boundary: Vec<DeviceEffectBoundaryKind>,
    /// Preparation-miss policy. Derivation selects `PrepareOutsideHotLoop`; execution
    /// and cancellation are outside this data model.
    pub failure_behavior: CallFailureBehavior,
}

impl HostDeviceCall {
    /// Encode the descriptor-covered fields deterministically, preserving vector order.
    ///
    /// Bytes contain the domain prefix, region, dispatch extent, ordered members,
    /// ordered launch IDs, ordered bindings, ordered effect spellings, then the
    /// failure-policy tag. Integers are little-endian; entry/effect strings have
    /// `u32` byte-length prefixes. Collection lengths are not encoded and `callsite`
    /// is excluded.
    #[must_use]
    pub fn canonical_descriptor_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(EXECUTION_DESCRIPTOR_DOMAIN_TAG);
        bytes.extend_from_slice(&self.region.to_le_bytes());
        bytes.extend_from_slice(&self.argument_layout.dispatch_extent.to_le_bytes());
        for member in &self.members {
            bytes.extend_from_slice(&member.kernel.0.to_le_bytes());
            push_len_prefixed_bytes(&mut bytes, member.entry.as_bytes());
        }
        for launch in &self.launches {
            bytes.extend_from_slice(&launch.0.to_le_bytes());
        }
        for binding in &self.bindings {
            bytes.extend_from_slice(&binding.buffer.to_le_bytes());
            bytes.push(binding.role.domain_tag());
            bytes.extend_from_slice(&binding.group.to_le_bytes());
            bytes.extend_from_slice(&binding.binding.to_le_bytes());
            bytes.extend_from_slice(&binding.element_count.to_le_bytes());
            bytes.extend_from_slice(&binding.element_type.to_le_bytes());
        }
        for kind in &self.effect_boundary {
            push_len_prefixed_bytes(&mut bytes, kind.spelling().as_bytes());
        }
        bytes.push(self.failure_behavior.domain_tag());
        bytes
    }

    /// Hash the descriptor-covered fields into an opaque typed SHA-256 identity.
    ///
    /// Delegates to `canonical_descriptor_bytes` and `execution_descriptor_hash`.
    /// Changing only `callsite` leaves the descriptor unchanged. This identifies call
    /// preparation metadata, not compiled artifact bytes or loaded device handles.
    #[must_use]
    pub fn execution_descriptor(&self) -> ExecutionDescriptor {
        ExecutionDescriptor(execution_descriptor_hash(
            &self.canonical_descriptor_bytes(),
        ))
    }
}

/// Opaque `sha256:<64-hex>` identity of descriptor-covered call metadata.
///
/// The private field prevents direct construction and distinguishes this identity
/// from ordinary artifact digest strings. Equality is digest equality; the wrapper
/// does not add integrity validation or an artifact-cache/session lifetime proof.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ExecutionDescriptor(String);

impl ExecutionDescriptor {
    /// Borrow the canonical `sha256:<64-hex>` spelling without recomputation or allocation.
    #[must_use]
    pub fn digest(&self) -> &str {
        &self.0
    }
}

/// Return SHA-256 of the supplied bytes as `sha256:<64-hex>`.
///
/// No domain prefix is added or checked here. Pass `canonical_descriptor_bytes()`
/// when hashing a host call; arbitrary byte slices are accepted but do not thereby
/// acquire the call descriptor's encoding or domain guarantees. No I/O occurs.
#[must_use]
pub fn execution_descriptor_hash(canonical_descriptor_bytes: &[u8]) -> String {
    format!(
        "sha256:{}",
        handroll::sha256_hex(canonical_descriptor_bytes)
    )
}

/// Append a `u32` little-endian byte length followed by the full field bytes.
///
/// Lengths above `u32::MAX` saturate in the prefix; the payload is not truncated.
/// Descriptor producers must bound strings if they require an exact length prefix.
fn push_len_prefixed_bytes(out: &mut Vec<u8>, field: &[u8]) {
    let len = u32::try_from(field.len()).unwrap_or(u32::MAX);
    out.extend_from_slice(&len.to_le_bytes());
    out.extend_from_slice(field);
}

fn binding_from_resource(resource: &crate::device_program::DeviceResource) -> CallBinding {
    CallBinding {
        buffer: resource.buffer.id.0,
        role: CallBindingRole::from(resource.buffer.role),
        group: resource.binding.group,
        binding: resource.binding.binding,
        element_count: resource.version.element_count,
        element_type: resource.version.element_ty.semantic_id().0,
    }
}

/// One ordered launch occurrence inside a caller-scoped prepared submission region.
///
/// Unlike deduplicated kernel sets, repeated invocations (`A -> B -> A`) keep separate
/// occurrences with their own [`LaunchId`], per-callsite resource bindings, write
/// generations, dynamic extent count, observation boundary, and effect facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedLaunchOccurrence {
    /// Program-unique launch ID in caller execution order.
    pub launch: LaunchId,
    /// Originating kernel MIR function ID.
    pub kernel: MirFunctionId,
    /// Compiler entry name for this kernel unit.
    pub entry: String,
    /// Ordered storage bindings resolved from `loop_launches[launch]` when present,
    /// otherwise from the kernel unit's resources.
    pub bindings: Vec<CallBinding>,
    /// Number of runtime-shaped (`RUNTIME_SHAPED_ELEMENT_COUNT`) bindings on this launch.
    pub dynamic_extent_slots: u32,
    /// Logical write generations (`(buffer, value, generation)`) produced by this launch.
    pub written_generations: Vec<(BufferId, SemanticValueId, u32)>,
    /// Explicit host observations (`(buffer, version)`) declared at this launch's completion
    /// boundary (nonempty iff this occurrence ends the enclosing prepared region).
    pub observation_boundary: Vec<(BufferId, u32)>,
    /// Any device-hostile effect facts recorded against this launch ID.
    pub effect_boundaries: Vec<DeviceEffectBoundaryKind>,
}

/// One caller-scoped prepared submission region preserving ordered [`LaunchId`] occurrences.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreparedLaunchRegion {
    /// Semantic region ID assigned by `DeviceSemantics::derive_prepared_regions_for_caller`.
    pub id: RegionId,
    /// Host caller scope, or `None` for context-free derivation.
    pub caller: Option<MirFunctionId>,
    /// Ordered launch occurrences executed without interior host observation.
    pub occurrences: Vec<PreparedLaunchOccurrence>,
}

impl PreparedLaunchRegion {
    /// Ordered [`LaunchId`] sequence covered by this prepared region.
    #[must_use]
    pub fn launches(&self) -> Vec<LaunchId> {
        self.occurrences.iter().map(|occ| occ.launch).collect()
    }
}

/// Derive caller-scoped prepared regions enriched with ordered launch occurrences,
/// per-occurrence bindings, dynamic extent counts, write generations, observation splits,
/// and fail-closed effect legality checks.
///
/// # Errors
///
/// Fails closed on any [`DeviceLegalityFacts`] violation, region-order/observation violation,
/// or out-of-range kernel/launch index in `program`.
pub fn derive_prepared_launch_regions(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    caller: Option<MirFunctionId>,
    legality: &DeviceLegalityFacts,
) -> Result<Vec<PreparedLaunchRegion>, DeviceProgramError> {
    let launch_ids: Vec<LaunchId> = program.launches.iter().map(|launch| launch.id).collect();
    let regions = match caller {
        Some(caller) => semantics.derive_prepared_regions_for_caller(caller, &launch_ids),
        None => semantics.derive_prepared_regions(&launch_ids),
    };
    legality.validate(&launch_ids)?;
    match caller {
        Some(caller) => semantics.validate_regions_for_caller(caller, &launch_ids, &regions)?,
        None => semantics.validate_regions(&launch_ids, &regions)?,
    }
    let buffer_for_value: BTreeMap<SemanticValueId, BufferId> = semantics
        .bindings
        .iter()
        .map(|binding| (binding.value, binding.buffer))
        .collect();
    let launch_map: BTreeMap<LaunchId, usize> = program
        .launches
        .iter()
        .map(|launch| (launch.id, launch.kernel_index))
        .collect();
    let kernel_count = program.kernels.len();

    let mut out = Vec::with_capacity(regions.len());
    for region in regions {
        let mut occurrences = Vec::with_capacity(region.launches.len());
        for launch_id in region.launches {
            let Some(&kernel_index) = launch_map.get(&launch_id) else {
                return Err(DeviceProgramError::RegionUnassignedLaunch { launch: launch_id });
            };
            let Some(unit) = program.kernels.get(kernel_index) else {
                return Err(DeviceProgramError::LaunchOutOfRange {
                    launch: launch_id,
                    kernel_index,
                    kernel_count,
                });
            };
            let resources = program
                .loop_launches
                .get(&launch_id)
                .map_or(unit.resources.as_slice(), |loop_launch| {
                    loop_launch.resources.as_slice()
                });
            let bindings: Vec<CallBinding> = resources.iter().map(binding_from_resource).collect();
            let dynamic_extent_slots = u32::try_from(
                resources
                    .iter()
                    .filter(|res| res.version.element_count == RUNTIME_SHAPED_ELEMENT_COUNT)
                    .count(),
            )
            .unwrap_or(u32::MAX);
            let written_generations = semantics
                .generations
                .iter()
                .filter(|generation| generation.produced_by == launch_id)
                .filter_map(|generation| {
                    buffer_for_value
                        .get(&generation.value)
                        .map(|&buffer| (buffer, generation.value, generation.generation))
                })
                .collect();
            let observation_boundary = semantics
                .observations
                .iter()
                .filter(|obs| obs.at_launch == launch_id)
                .map(|obs| (obs.buffer, obs.version))
                .collect();
            let effect_boundaries = legality
                .device_effects
                .iter()
                .filter(|fact| fact.launch == launch_id)
                .map(|fact| fact.kind)
                .collect();
            occurrences.push(PreparedLaunchOccurrence {
                launch: launch_id,
                kernel: unit.function,
                entry: unit.entry.clone(),
                bindings,
                dynamic_extent_slots,
                written_generations,
                observation_boundary,
                effect_boundaries,
            });
        }
        out.push(PreparedLaunchRegion {
            id: region.id,
            caller,
            occurrences,
        });
    }
    Ok(out)
}

/// Collect launch IDs whose indexed kernel unit belongs to the region.
///
/// Preserves launch order and repeated member launches; unknown kernel indexes are
/// skipped rather than diagnosed. Callers use the result to select observations and
/// effect-boundary rows, so device-program integrity must already be established.
pub(crate) fn region_launch_ids(
    partition: &HostPartition,
    member_kernels: &[MirFunctionId],
) -> Vec<LaunchId> {
    partition
        .device_program
        .launches
        .iter()
        .filter(|launch| {
            partition
                .device_program
                .kernels
                .get(launch.kernel_index)
                .is_some_and(|unit| member_kernels.contains(&unit.function))
        })
        .map(|launch| launch.id)
        .collect()
}

/// Project one preparation row per boundary call from a coherent partition/record.
///
/// Member, launch-occurrence, and binding order comes from the partition. The first
/// member's padded x-axis coverage becomes `dispatch_extent`. The first record callsite is
/// used; absent callsites get the host ID and `u32::MAX` block/statement sentinels. Missing
/// kernel units are skipped and an absent first member leaves zero extent. Effect kinds come
/// from recorded member-launch rows, and failure policy is always `PrepareOutsideHotLoop`.
/// An empty boundary-call list yields an empty vector.
///
/// # Panics
///
/// In overflow-checking builds, the first member's x-axis coverage multiplication
/// can panic if the product does not fit `u64`. Callers must bound launch geometry.
#[must_use]
pub fn derive_host_device_calls(
    partition: &HostPartition,
    record: &PartitionRecord,
) -> Vec<HostDeviceCall> {
    let mut calls = Vec::with_capacity(partition.boundary_calls.len());
    for (index, boundary) in partition.boundary_calls.iter().enumerate() {
        let region = u32::try_from(index + 1).unwrap_or(u32::MAX);
        let mut members = Vec::new();
        let mut bindings = Vec::new();
        let mut dispatch_extent = 0;
        let launch_ids = if boundary.region.launches.is_empty() {
            region_launch_ids(partition, &boundary.region.kernels)
        } else {
            boundary.region.launches.clone()
        };
        for (position, kernel) in boundary.region.kernels.iter().enumerate() {
            let Some(unit) = partition
                .device_program
                .kernels
                .iter()
                .find(|unit| unit.function == *kernel)
            else {
                continue;
            };
            members.push(MemberKernel {
                kernel: *kernel,
                entry: unit.entry.clone(),
            });
            let resources = launch_ids
                .get(position)
                .and_then(|launch_id| partition.device_program.loop_launches.get(launch_id))
                .map_or(unit.resources.as_slice(), |loop_launch| {
                    loop_launch.resources.as_slice()
                });
            for resource in resources {
                bindings.push(binding_from_resource(resource));
            }
            if position == 0 {
                // The ABI argument uses only the first member's padded x coverage;
                // full geometry is retained in the device program for preparation.
                dispatch_extent =
                    unit.launch.workgroup_count.x * u64::from(unit.launch.workgroup.x);
            }
        }
        let callsite = record
            .callsites
            .iter()
            .find(|row| row.region == region)
            .map_or_else(
                || CallsiteId {
                    host: boundary.host,
                    block: MirBlockId(u32::MAX),
                    statement: u32::MAX,
                },
                |row| row.callsite,
            );
        let effect_boundary = record
            .effect_boundaries
            .iter()
            .filter(|row| launch_ids.contains(&LaunchId(row.launch)))
            .map(|row| row.kind)
            .collect();
        calls.push(HostDeviceCall {
            callsite,
            region,
            members,
            launches: launch_ids,
            bindings,
            argument_layout: RegionArgumentLayout { dispatch_extent },
            effect_boundary,
            failure_behavior: CallFailureBehavior::PrepareOutsideHotLoop,
        });
    }
    calls
}

/// Check recognized host-to-kernel call statements using validated MIR facts.
///
/// `program` and `validation` must be the same coherent snapshot; `calls` should be
/// produced by `derive_boundary_calls`. Missing host/kernel IDs are silently skipped,
/// not diagnosed. The pass follows call/member vector order and host block/statement
/// order, returning the first violation. It does not inspect `TryCall` terminators.
///
/// Exact-type/extent checks skip literal constants and unresolved operand types.
/// Element types are compared when both resolve; total element counts are compared
/// only when the declared count resolves. No rank or per-axis equality is checked.
/// Place operands use their base slot's type even when projected; this pass does not
/// resolve the projection's resulting type. Output checks track unprojected locals
/// and temps with one temp-to-local copy, not arbitrary aliases or CFG-sensitive
/// reaching values.
/// Consequently success proves these checks found no violation under the validated
/// input assumptions, not general lifetime safety or packet completeness.
///
/// # Errors
///
/// Returns the first `BoundaryAbiError` for unsupported discovered callee shape,
/// arity, resolved type/extent mismatch, tracked lifetime/mutation, or observation.
/// No program or context mutation occurs.
pub fn validate_boundary_abi(
    program: &MirProgram,
    calls: &[BoundaryCall],
    validation: &MirValidationContext<'_>,
) -> Result<(), BoundaryAbiError> {
    let function_index = program.function_index();
    for call in calls {
        let Some(host_function) = program.indexed_function(&function_index, call.host) else {
            continue;
        };
        let mut checked = BTreeSet::new();
        for &kernel in &call.region.kernels {
            if !checked.insert(kernel) {
                continue;
            }
            let Some(kernel_function) = program.indexed_function(&function_index, kernel) else {
                continue;
            };
            validate_host_calls(host_function, kernel_function, program, validation)?;
        }
    }
    Ok(())
}

/// Scan one host function for ordinary calls into one kernel and simple result flow.
///
/// Pending temp outputs remember the call's argument locals for later mutation
/// checks; output-holding locals detect reuse as this same kernel's input. These
/// facts persist across block-vector order, without CFG joins or dominance analysis.
/// Statement-value type facts are block-local and cleared at each block boundary.
/// Only plain locals/temps and a direct `Local <- Temp` copy are tracked. A consumed
/// temp is removed from the pending map; other writes to that temp do not clear it.
/// Local output provenance is cleared only by a non-output `Assign` into that local,
/// not by runtime calls or constructions. These are syntactic tracking rules, not
/// complete overwrite/kill dataflow.
fn validate_host_calls(
    host: &MirFunction,
    kernel: &MirFunction,
    program: &MirProgram,
    validation: &MirValidationContext<'_>,
) -> Result<(), BoundaryAbiError> {
    let scope = HostFunctionScope::new(host);
    // Lowering commonly writes calls into temps before copying into locals. Keep
    // the original argument locals until that copy to detect delayed input mutation.
    let mut pending_outputs: FxHashMap<MirTempId, Vec<MirLocalId>> = FxHashMap::default();
    let mut local_holds_output: Vec<MirLocalId> = Vec::new();
    for block in &host.blocks {
        // MIR value IDs are block-local; carrying this map across blocks would
        // accept references that general MIR validation forbids.
        let mut values: FxHashMap<MirValueId, MirType> = FxHashMap::default();
        for statement in &block.statements {
            match &statement.kind {
                MirStatementKind::Call {
                    destination,
                    callee,
                    args,
                } => {
                    let targets = callee_function_ids(callee, program);
                    if !targets.contains(&kernel.id) {
                        continue;
                    }
                    let destination_local = destination.as_ref().and_then(place_base_local);

                    // A semantic definition is safe only when it identifies exactly
                    // this one emitted kernel. Multiple specializations may share a
                    // source definition, in which case the prepared-region call cannot
                    // select a single kernel body at this callsite.
                    let lowerable_callsite = match callee {
                        MirCallee::Function(_)
                        | MirCallee::Value(MirOperand::Constant(MirConstant::Function(_)))
                        | MirCallee::Closure(_) => true,
                        MirCallee::Definition { type_args, .. } => {
                            type_args.is_empty() && targets.as_slice() == [kernel.id]
                        }
                        MirCallee::Value(_) => false,
                    };
                    if !lowerable_callsite {
                        return Err(BoundaryAbiError::UnlowerableCallsiteShape {
                            host: host.id,
                            kernel: kernel.id,
                        });
                    }

                    // Kernel lane coordinates are launch builtins, not source call arguments.
                    // Both declared and inherited lanes are supplied by the prepared-region launcher.
                    let boundary_params = kernel
                        .params
                        .iter()
                        .filter(|param| {
                            !matches!(
                                param.mode,
                                radix_mir::MirParamMode::Lane
                                    | radix_mir::MirParamMode::LaneInherited
                            )
                        })
                        .collect::<Vec<_>>();
                    // Establish arity before per-argument code indexes parameters;
                    // this also fixes error precedence ahead of type/shape checks.
                    if args.len() != boundary_params.len() {
                        return Err(BoundaryAbiError::Arity {
                            host: host.id,
                            kernel: kernel.id,
                            expected: boundary_params.len(),
                            found: args.len(),
                        });
                    }

                    let arg_locals = args.iter().map(operand_base_local).collect::<Vec<_>>();
                    check_call_argument_boundary(
                        args,
                        &boundary_params,
                        kernel,
                        host,
                        validation,
                        &values,
                        &scope,
                    )?;

                    check_call_observation(
                        args,
                        host,
                        kernel,
                        &pending_outputs,
                        &local_holds_output,
                        &arg_locals,
                    )?;

                    check_call_destination(destination_local, &arg_locals, &scope, host, kernel)?;

                    match destination.as_ref().and_then(place_base_temp) {
                        Some(temp) => {
                            pending_outputs
                                .insert(temp, arg_locals.iter().flatten().copied().collect());
                        }
                        None => {
                            if let Some(local) = destination_local
                                && !local_holds_output.contains(&local)
                            {
                                local_holds_output.push(local);
                            }
                        }
                    }
                }
                MirStatementKind::Assign { place, value } => {
                    let Some(local) = place_base_local(place) else {
                        values.insert(value.id, value.ty);
                        continue;
                    };
                    if let MirValueKind::Operand(MirOperand::Temp(temp)) = &value.kind
                        && let Some(arg_locals) = pending_outputs.remove(temp)
                    {
                        if scope.parameter_local(local) {
                            return Err(BoundaryAbiError::Lifetime {
                                host: host.id,
                                kernel: kernel.id,
                                parameter: local,
                            });
                        }
                        if arg_locals.contains(&local) {
                            return Err(BoundaryAbiError::Mutation {
                                host: host.id,
                                kernel: kernel.id,
                                local,
                            });
                        }
                        if !local_holds_output.contains(&local) {
                            local_holds_output.push(local);
                        }
                        continue;
                    }
                    // A non-output assignment ends the tracked local's output
                    // provenance, avoiding a stale observation refusal on reuse.
                    values.insert(value.id, value.ty);
                    local_holds_output.retain(|candidate| *candidate != local);
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// Compare non-literal carried element types and statically known declared counts.
///
/// The caller has already checked arity before indexing `kernel.params`. Unknown
/// operand types are skipped. An unresolved carried count is an error only when
/// the declared count resolves; unresolved element types skip exact comparison.
fn check_call_argument_boundary(
    args: &[MirOperand],
    kernel_params: &[&radix_mir::MirParam],
    kernel: &MirFunction,
    host: &MirFunction,
    validation: &MirValidationContext<'_>,
    values: &FxHashMap<MirValueId, MirType>,
    scope: &HostFunctionScope<'_>,
) -> Result<(), BoundaryAbiError> {
    for (position, argument) in args.iter().enumerate() {
        // Literal compatibility is left to general MIR validation. Boundary
        // equality deliberately concerns carried values rather than literal widths.
        if matches!(argument, MirOperand::Constant(_)) {
            continue;
        }
        let Some(argument_ty) = operand_ty(scope, values, argument) else {
            continue;
        };
        let declared = kernel_params[position];

        let argument_element = element_type_of(argument_ty, validation);
        let declared_element = element_type_of(declared.ty, validation);
        if let (Some(found), Some(expected)) = (argument_element, declared_element)
            && !validation
                .types
                .equals(found.semantic_id(), expected.semantic_id())
        {
            return Err(BoundaryAbiError::Type {
                host: host.id,
                kernel: kernel.id,
                position,
                expected,
                found,
            });
        }

        let argument_count = element_count_of(argument_ty, validation);
        let declared_count = element_count_of(declared.ty, validation);
        if let Some(expected_count) = declared_count
            && argument_count != Some(expected_count)
        {
            return Err(BoundaryAbiError::Shape {
                host: host.id,
                kernel: kernel.id,
                position,
                expected_count,
                found_count: argument_count,
            });
        }
    }
    Ok(())
}

/// Reject direct local or temp inputs holding this kernel's tracked earlier result.
///
/// This models one launch per kernel, not a dependency on a separately submitted
/// prior invocation. A temp violation uses its numeric ID in the diagnostic's local
/// field; projected operands and general copy chains are not resolved here.
fn check_call_observation(
    args: &[MirOperand],
    host: &MirFunction,
    kernel: &MirFunction,
    pending_outputs: &FxHashMap<MirTempId, Vec<MirLocalId>>,
    local_holds_output: &[MirLocalId],
    arg_locals: &[Option<MirLocalId>],
) -> Result<(), BoundaryAbiError> {
    for arg_local in arg_locals.iter().flatten() {
        if local_holds_output.contains(arg_local) {
            return Err(BoundaryAbiError::Observation {
                host: host.id,
                kernel: kernel.id,
                local: *arg_local,
            });
        }
    }
    // Nested kernel calls can feed a still-pending temp directly into another
    // invocation, without the temp-to-local copy that the local check observes.
    for argument in args {
        if let MirOperand::Temp(temp) = argument
            && pending_outputs.contains_key(temp)
        {
            return Err(BoundaryAbiError::Observation {
                host: host.id,
                kernel: kernel.id,
                local: MirLocalId(temp.0),
            });
        }
    }
    Ok(())
}

/// Reject plain-local outputs into a host parameter or one of the argument locals.
///
/// Parameter lifetime takes precedence over alias mutation. `None` means no tracked
/// plain-local destination (including projected or temp destinations); it is not
/// itself a violation, since temps are handled by the later copy scan.
fn check_call_destination(
    destination_local: Option<MirLocalId>,
    arg_locals: &[Option<MirLocalId>],
    scope: &HostFunctionScope<'_>,
    host: &MirFunction,
    kernel: &MirFunction,
) -> Result<(), BoundaryAbiError> {
    if let Some(local) = destination_local
        && scope.parameter_local(local)
    {
        return Err(BoundaryAbiError::Lifetime {
            host: host.id,
            kernel: kernel.id,
            parameter: local,
        });
    }

    if let Some(local) = destination_local
        && arg_locals.contains(&Some(local))
    {
        return Err(BoundaryAbiError::Mutation {
            host: host.id,
            kernel: kernel.id,
            local,
        });
    }
    Ok(())
}

/// Resolve a non-literal operand's carried type in the current host/block scope.
///
/// `None` means the slot/value is unknown, or a constant was passed despite the
/// caller's literal skip. Place lookup uses the base slot type, not projection types.
fn operand_ty(
    scope: &HostFunctionScope<'_>,
    values: &FxHashMap<MirValueId, MirType>,
    operand: &MirOperand,
) -> Option<MirType> {
    match operand {
        MirOperand::Place(place) => scope.place_ty(place),
        MirOperand::Temp(id) => scope.function.temp_ty(*id),
        MirOperand::Value(id) => values.get(id).copied(),
        MirOperand::Constant(_) => None,
    }
}

/// Extract a scalar's own type or a device-view tensor's aliased element type.
///
/// Layout lookup errors and unsupported layout kinds return `None`, causing the
/// exact-element-type comparison to be skipped rather than emitting an error.
fn element_type_of(ty: MirType, validation: &MirValidationContext<'_>) -> Option<MirType> {
    let layout = validation.layouts.layout_for_type(ty).ok()?;
    match layout.kind {
        MirLayoutKind::Scalar(_) => Some(ty),
        MirLayoutKind::DeviceView(_) => tensor_element_type(ty, validation),
        _ => None,
    }
}

/// Return one for a scalar or the statically resolved device-view element count.
///
/// Unsupported layouts, layout errors, and unresolvable device-view extents yield
/// `None`; the caller distinguishes unknown declared counts from unknown arguments.
fn element_count_of(ty: MirType, validation: &MirValidationContext<'_>) -> Option<u64> {
    let layout = validation.layouts.layout_for_type(ty).ok()?;
    match layout.kind {
        MirLayoutKind::Scalar(_) => Some(1),
        MirLayoutKind::DeviceView(_) => device_view_element_count(ty, validation).ok(),
        _ => None,
    }
}

/// Unwrap semantic aliases recursively until a tensor supplies its element type.
///
/// Non-tensor types return `None`. This assumes a valid type arena with no alias
/// cycles; cycle detection is not performed by this boundary helper. The tensor's
/// element is returned as a semantic-only `MirType`; the enclosing view's layout
/// handle must not be reused as the element's physical layout.
fn tensor_element_type(ty: MirType, validation: &MirValidationContext<'_>) -> Option<MirType> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(element, _) => Some(MirType::semantic(*element)),
        Type::Alias(_, target) => tensor_element_type(MirType::semantic(*target), validation),
        _ => None,
    }
}

/// Recognize only an unprojected local place; temps and projected storage return `None`.
fn place_base_local(place: &MirPlace) -> Option<MirLocalId> {
    match place.base {
        MirPlaceBase::Local(local) if place.projections.is_empty() => Some(local),
        _ => None,
    }
}

/// Recognize only an unprojected temp place for deferred result-copy tracking.
fn place_base_temp(place: &MirPlace) -> Option<MirTempId> {
    match place.base {
        MirPlaceBase::Temp(temp) if place.projections.is_empty() => Some(temp),
        _ => None,
    }
}

/// Recognize a plain local-place operand; constants, values, temps, and projections are ignored.
fn operand_base_local(operand: &MirOperand) -> Option<MirLocalId> {
    match operand {
        MirOperand::Place(place) => place_base_local(place),
        _ => None,
    }
}

/// Borrowed declaration scope for base-slot type lookup and parameter ownership.
///
/// This is not a projection resolver or a mutable value-flow environment.
struct HostFunctionScope<'a> {
    /// Source of declared local, parameter, and temporary types; never mutated here.
    function: &'a MirFunction,
    /// Parameter storage IDs used to recognize writes into caller-owned storage.
    parameter_locals: Vec<MirLocalId>,
}

impl<'a> HostFunctionScope<'a> {
    /// Cache the parameter-local IDs while borrowing the same function for slot lookup.
    fn new(function: &'a MirFunction) -> Self {
        Self {
            function,
            parameter_locals: function.params.iter().map(|param| param.local).collect(),
        }
    }

    /// Test whether a local belongs to the caller-owned parameter set.
    #[must_use]
    fn parameter_local(&self, local: MirLocalId) -> bool {
        self.parameter_locals.contains(&local)
    }

    /// Look up a base slot's declared type, preferring locals over parameter entries.
    ///
    /// Projections are not applied. `None` means no declaration for the base slot.
    #[must_use]
    fn place_ty(&self, place: &MirPlace) -> Option<MirType> {
        match place.base {
            MirPlaceBase::Local(local) => self
                .function
                .locals
                .iter()
                .find(|candidate| candidate.id == local)
                .map(|candidate| candidate.ty)
                .or_else(|| {
                    self.function
                        .params
                        .iter()
                        .find(|candidate| candidate.local == local)
                        .map(|candidate| candidate.ty)
                }),
            MirPlaceBase::Temp(temp) => self.function.temp_ty(temp),
        }
    }
}

#[cfg(test)]
#[path = "boundary_abi_test.rs"]
mod tests;
