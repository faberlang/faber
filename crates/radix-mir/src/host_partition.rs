//! Host/device membership and serializable prepared-region records for validated MIR.
//!
//! This module projects the shared `device_program` constructor's output into host function IDs,
//! device kernel IDs, and boundary calls. The constructor owns launch admission, shape folding,
//! ABI synthesis, decomposition, resource wiring, and device-program validation; `boundary_abi`
//! owns cross-boundary value checks. Neither emitted text nor source naming decides membership.
//!
//! Given one analyzed and validated MIR program, this surface partitions the
//! package into the **host side** (ordinary functions that become the native
//! executable) and the **device side** (explicit device kernels — functions
//! whose `shader_stage` is `MirKernelShaderStage::Compute`, the `@ nucleum`
//! entry surface), and derives one **typed, target-neutral
//! [`DeviceProgram`]** for the device side from typed facts only (NGAB0
//! §Partition/§Abi: identity/type/lifetime facts are never reconstructed from
//! emitted LLVM/MSL/PTX text or naming conventions).
//!
//! # What is derived and why it is typed
//!
//! - **Device kernels**: the functions a package declares as device
//!   computation. Identity is the MIR function id plus the logical entry name
//!   (the function's source name) — a carried fact, never a text-derived
//!   symbol.
//! - **Resources**: one typed storage-buffer slot per ABI kernel resource
//!   (`MirKernelResource` → `DeviceResource` via the shared ABI synthesis
//!   `MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry`).
//!   Every slot carries its element type, element count, binding indices,
//!   role, and access as typed facts.
//! - **Launches**: the ordered launch sequence over the device kernels.
//! - **Lifetimes**: program lifetime [`DeviceProgramLifetime::SingleRun`];
//!   per-buffer lifetime `PerProgram` (one-shot boundary call, host copies
//!   in/out around the single run).
//! - **Observations**: an explicit `ResultBuffer` row for each output-role
//!   buffer, read back at `ObservationCadence::EndOfRun`.
//! - **Boundary calls**: the declared cross-boundary calls — one host
//!   function invokes one prepared submission region containing one or more
//!   kernels ([`BoundaryCall`], NGAB0-R1 granularity). This is the NGAB0
//!   §Partition "one host call → one prepared region" surface, derived from
//!   MIR call statements (typed), never from emitted text. Every boundary
//!   call passes the versioned call-ABI gate
//!   ([`validate_boundary_abi`](crate::boundary_abi::validate_boundary_abi));
//!   invalid cross-boundary values fail at compile time with typed
//!   diagnostics (NGAB1-U2).
//!
//! The derived program is validated through the shared schema
//! ([`DeviceProgram::validate`]) before it is returned — a derived program
//! that violates the schema rules fails closed with the shared typed error
//! instead of reaching a consumer.
//!
//! # Shared hot-path serialization list (NGAB1-U3)
//!
//! The NGAB1 phase respects the accepted serialization list — **one named
//! owner per revision**, no parallel fork:
//!
//! | Surface | Named owner | Revision ratchet |
//! | --- | --- | --- |
//! | `DeviceProgram` (shared schema) | `radix-mir::device_program` — the single-writer schema authority | schema `validate` gates the derived program |
//! | FMIR wire (`WireDeviceProgram`) | `radix-mir-fmir::schema::wire` — the field-for-field wire mirror | `WIRE_DEVICE_PROGRAM_VERSION` |
//! | Materializer | `faber::package::device` — the constructor + host descriptor consumer | `DEVICE_RUN_PLAN_VERSION` (seam-asserted == wire) |
//!
//! This surface is a **producer** of the shared `DeviceProgram`: it composes
//! the schema from typed facts and hands the result to the shared validation
//! gate. It never forks the schema, the wire, or the materializer, and it
//! never parses emitted MSL/PTX text for identity/lifetime/mutation/
//! observation facts. The versioned call-ABI ratchet
//! (`HOST_CALL_ABI_VERSION`) rides the accepted wire version; the faber wire
//! seam asserts `HOST_CALL_ABI_VERSION == DEVICE_RUN_PLAN_VERSION`, so one
//! revision moves the schema, its wire mirror, the materializer, and the ABI
//! ratchet in lockstep under their named owners.

use crate::boundary_abi::{
    BoundaryAbiError, BoundaryCall, derive_boundary_calls, validate_boundary_abi,
};
use crate::device::MirDeviceFunctionMetadataMap;
use crate::device_program::LaunchId;
use crate::device_program::{
    DeviceProgram, DeviceProgramBuildError, DeviceProgramError, DeviceProgramLifetime,
    build_device_program,
};
use crate::device_semantics::{DeviceEffectBoundaryKind, DeviceLegalityFacts};
use crate::{
    MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram,
    MirStatementKind, ValidatedMir,
};
use radix_lexer::Interner;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Failure to construct a device program or its host-side partition view.
///
/// ABI, plan, role, and schema errors retain their specific variants when converted from
/// `DeviceProgramBuildError`; other constructor failures remain in `Constructor`. These are
/// returned errors, not diagnostics emitted by this module.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostPartitionError {
    /// A device kernel's storage-buffer ABI signature could not be synthesized.
    KernelAbi {
        /// The offending kernel's MIR function id.
        function: MirFunctionId,
        /// The ABI synthesis detail.
        detail: String,
    },
    /// A device kernel's algorithmic plan could not be resolved.
    KernelPlan {
        /// The offending kernel's MIR function id.
        function: MirFunctionId,
        /// The plan-resolution detail.
        detail: String,
    },
    /// An ABI slot has no coherent program buffer role.
    BufferRole {
        /// The offending kernel's MIR function id.
        function: MirFunctionId,
        /// The slot's binding index.
        binding: u32,
        /// The ABI role/access pair that has no coherent program role.
        role: String,
        /// The ABI access of the slot.
        access: String,
    },
    /// The derived device program violates the shared schema rules.
    Program(DeviceProgramError),
    /// A constructor failure without a dedicated partition-error variant, such as shape folding,
    /// decomposition, missing companion facts, or resource/launch reconciliation.
    Constructor(DeviceProgramBuildError),
    /// Boundary call validation rejected a value or an unsupported callee shape.
    Boundary(BoundaryAbiError),
}

impl fmt::Display for HostPartitionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::KernelAbi { function, detail } => {
                write!(f, "kernel {} ABI synthesis failed: {detail}", function.0)
            }
            Self::KernelPlan { function, detail } => {
                write!(f, "kernel {} plan resolution failed: {detail}", function.0)
            }
            Self::BufferRole {
                function,
                binding,
                role,
                access,
            } => write!(
                f,
                "kernel {} binding {binding} has no coherent program buffer role ({role} {access})",
                function.0
            ),
            Self::Program(error) => write!(f, "derived device program failed validation: {error}"),
            Self::Constructor(error) => write!(f, "device program constructor: {error}"),
            Self::Boundary(error) => write!(f, "boundary call ABI: {error}"),
        }
    }
}

impl std::error::Error for HostPartitionError {}

impl From<DeviceProgramBuildError> for HostPartitionError {
    fn from(error: DeviceProgramBuildError) -> Self {
        match error {
            DeviceProgramBuildError::KernelAbi { function, detail } => {
                Self::KernelAbi { function, detail }
            }
            DeviceProgramBuildError::KernelPlan { function, detail } => {
                Self::KernelPlan { function, detail }
            }
            DeviceProgramBuildError::BufferRole {
                function,
                binding,
                role,
                access,
            } => Self::BufferRole {
                function,
                binding,
                role,
                access,
            },
            DeviceProgramBuildError::Program(error) => Self::Program(error),
            other => Self::Constructor(other),
        }
    }
}

/// Owned host/device view derived from one validated program and its launch metadata.
///
/// Device IDs follow constructor kernel order and can repeat when one source function decomposes
/// into several kernels. Host IDs are the input functions absent from that list, in program
/// order. Boundary calls group direct call statements by host function, rather than representing
/// a runtime execution trace. Public fields can be edited, so the type alone is not a proof
/// token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostPartition {
    /// Function IDs from constructed kernel rows, in constructor order; may contain duplicates.
    pub device_kernels: Vec<MirFunctionId>,
    /// Input function IDs not represented in `device_kernels`, in program order.
    pub host_functions: Vec<MirFunctionId>,
    /// Validated target-neutral device payload; empty when no compute candidate was admitted.
    pub device_program: DeviceProgram,
    /// One prepared region per host with matching `Call` statements; empty if none match.
    pub boundary_calls: Vec<BoundaryCall>,
    /// The `HOST_CALL_ABI_VERSION` used when checking these boundary calls.
    pub call_abi_version: u32,
}

impl HostPartition {
    /// Whether the device-ID list is nonempty; does not assert a runtime or target is available.
    #[must_use]
    pub fn has_device(&self) -> bool {
        !self.device_kernels.is_empty()
    }
}

/// Derive the host/device partition of a validated MIR program.
///
/// The device side is every function whose `shader_stage` is
/// `MirKernelShaderStage::Compute` (the `@ nucleum` entry surface); the host
/// side is every other function. A package with no compute kernels yields an
/// empty partition (`has_device() == false`) — no device payload.
///
/// Source-less synthetic kernel closures are invisible to this entry point:
/// callers that lower kernel closures pass their explicit metadata carrier
/// through [`derive_host_partition_with_metadata`].
///
/// The typed [`DeviceProgram`] is composed from the shared ABI synthesis, the
/// shared plan pass, and the shared schema — never from emitted text:
///
/// - per kernel: `MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry`
///   (typed storage-buffer slots), `kernel_plan_for_function` (the typed
///   `MirCollectionOp → CollectionKernelPlan` bridge; a body with no recipe
///   op resolves to `CollectionKernelPlan::Elementwise`), and
///   `KernelLaunchPlan::from_signature_and_function` (the shared
///   workgroup/dispatch/launch derivation);
/// - resources: `DeviceResource::from_kernel_resource` maps each ABI
///   storage-buffer resource onto a typed device-program slot (role from
///   `BufferRole::from_abi_role`, element type/count carried from the
///   resource);
/// - observations: one `ResultBuffer` per declared observation-point
///   buffer, produced by its kernel's launch at
///   `ObservationCadence::PerStep` (a single-run program's per-execution
///   readback);
/// - the composed program passes [`DeviceProgram::validate`] or derivation
///   fails closed.
///
/// # Errors
///
/// Propagates construction and boundary-ABI failures from the metadata-aware entry point.
pub fn derive_host_partition(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
) -> Result<HostPartition, HostPartitionError> {
    derive_host_partition_with_metadata(
        validated,
        interner,
        &MirDeviceFunctionMetadataMap::default(),
    )
}

/// Derive a host/device view using explicit launchability metadata for the same MIR snapshot.
///
/// The shared constructor receives no companions or training facts, `SingleRun` lifetime, and
/// zero declared steps. It admits compute candidates using the metadata carrier; a missing row is
/// not a launch. Private synthetic closures additionally require a remaining direct call from a
/// non-device-stage host function, as checked by the constructor.
///
/// The returned device IDs come from constructed kernel rows, including decomposed rows; all
/// other input function IDs form the host list. `derive_boundary_calls` groups targeted kernels
/// per host in block/statement scan order, deduplicating each region's kernel IDs. Boundary ABI
/// validation runs before this view is returned. Neither input MIR nor metadata is mutated.
///
/// # Errors
///
/// Returns [`HostPartitionError`] for constructor failures (including shape folding, ABI, plan,
/// decomposition, resource, and schema failures) or an invalid cross-boundary call.
///
/// # Panics
///
/// Inherits the shared constructor's internal consistency assertions for selected functions and
/// registered buffers. The validated program, metadata, and interner must be coherent.
pub fn derive_host_partition_with_metadata(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
) -> Result<HostPartition, HostPartitionError> {
    let (device_program, _semantics, _steps) = build_device_program(
        validated,
        interner,
        &crate::device::MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        0,
        device_function_metadata,
    )
    .map_err(HostPartitionError::from)?;
    let program = validated.program();
    let device_kernels: Vec<MirFunctionId> = device_program
        .kernels
        .iter()
        .map(|kernel| kernel.function)
        .collect();
    let host_functions = program
        .functions
        .iter()
        .filter(|function| !device_kernels.contains(&function.id))
        .map(|function| function.id)
        .collect();
    let boundary_calls = derive_boundary_calls(program, &device_kernels);

    // Structural MIR validity does not establish boundary-specific shape, aliasing, lifetime,
    // or observation rules. Check those against the original MIR before exposing the view.
    validate_boundary_abi(program, &boundary_calls, validated.validation())
        .map_err(HostPartitionError::Boundary)?;

    Ok(HostPartition {
        device_kernels,
        host_functions,
        device_program,
        boundary_calls,
        call_abi_version: crate::boundary_abi::HOST_CALL_ABI_VERSION,
    })
}

/// Role assigned to a MIR function in a derived partition view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PartitionRole {
    /// A function absent from the constructed device-kernel ID list.
    Host,
    /// A function represented by at least one constructed kernel row.
    Device,
}

/// One function-ID membership row, scoped by its enclosing record's module label.
///
/// Rows are sorted by function ID when derived; decomposed kernels can yield repeated device rows
/// because membership is projected from constructor kernel rows without deduplication.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionMember {
    /// The MIR function id.
    pub function: MirFunctionId,
    /// The function's partition role.
    pub role: PartitionRole,
    /// Compiler entry spelling for a resolved device member; `None` for hosts or failed lookup.
    pub entry: Option<String>,
}

/// Location of a call statement in one MIR snapshot.
///
/// Interpret this triple within the enclosing record's `module` scope. Statement insertion or
/// block/function remapping changes it; it is not a persistent source identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallsiteId {
    /// The calling host-side function.
    pub host: MirFunctionId,
    /// The block containing the call statement.
    pub block: MirBlockId,
    /// Zero-based statement index within the block; `u32::MAX` on conversion overflow.
    pub statement: u32,
}

/// Prepared region assigned to one host function's targeted device kernels.
///
/// Regions follow derived boundary-call order. Their numbers match the compiler's positional
/// prepared-region convention, but are stable only while that module ordering is unchanged.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RegionRecord {
    /// One-based boundary-call position; `u32::MAX` also represents conversion overflow.
    pub region: u32,
    /// Unique targeted function IDs in first-seen block/statement scan order, not runtime order.
    pub member_kernels: Vec<MirFunctionId>,
    /// Compiler entry spellings parallel to `member_kernels`, not subchain-specific entries.
    pub member_entries: Vec<String>,
}

/// Mapping from one matching host call statement to its host's prepared region.
///
/// Several statements can map to the same region. Member vectors describe the entire region, not
/// just the kernel targeted by this particular statement.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallsiteRecord {
    /// Host function, block ID, and zero-based statement position in this snapshot.
    pub callsite: CallsiteId,
    /// One-based region number shared with the corresponding `RegionRecord`.
    pub region: u32,
    /// The region's member kernel identities.
    pub member_kernels: Vec<MirFunctionId>,
    /// Compiler entry spellings parallel to `member_kernels`, for the entire region.
    pub member_entries: Vec<String>,
}

/// Caller-supplied device-hostile effect associated with a program-local launch ID.
///
/// Successful record derivation currently rejects every such fact, so derived records have no
/// rows. The serializable type can still represent them when constructed by other callers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct EffectBoundaryRecord {
    /// The launch whose kernel carries the effect.
    pub launch: u32,
    /// The recorded device-hostile effect kind.
    pub kind: DeviceEffectBoundaryKind,
}

/// Serializable membership, region, callsite, and supplied-effect view of one MIR snapshot.
///
/// `module` is a caller-provided scope label, copied without validation. Function IDs, region
/// numbers, and callsite coordinates are meaningful only with that snapshot's ordering. This is
/// not a linked-module identity scheme, a runtime trace, or a validation token. Deserializing or
/// manually constructing a record does not run the derivation gates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PartitionRecord {
    /// Caller-provided scope label; copied verbatim, not resolved as a module identity.
    pub module: String,
    /// Host and device membership rows sorted by function ID, without device-ID deduplication.
    pub membership: Vec<PartitionMember>,
    /// Prepared regions in boundary-call order; empty when no host targets device work.
    pub regions: Vec<RegionRecord>,
    /// Matching `Call` statements mapped to their region; empty when no statements match.
    pub callsites: Vec<CallsiteRecord>,
    /// Supplied effect rows; always empty after successful derivation under the current gate.
    pub effect_boundaries: Vec<EffectBoundaryRecord>,
}

/// Derive a serializable partition record with an empty launch-metadata carrier.
///
/// Uses [`derive_partition_record_with_metadata`] with the same empty-carrier behavior as
/// [`derive_host_partition`]. `module` is copied verbatim as the record's scope label, and
/// `legality` must refer to launches from the resulting device program.
///
/// # Errors
///
/// Returns [`HostPartitionError`] for base-partition failures, an effect fact naming an absent
/// launch, or a device-hostile effect on a present launch.
pub fn derive_partition_record(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    module: &str,
    legality: &DeviceLegalityFacts,
) -> Result<PartitionRecord, HostPartitionError> {
    derive_partition_record_with_metadata(
        validated,
        interner,
        module,
        legality,
        &MirDeviceFunctionMetadataMap::default(),
    )
}

/// Derive a serializable record from coherent validated MIR, launch metadata, and legality facts.
///
/// The base partition is built and boundary-checked first. Supplied legality facts are validated
/// against its launch IDs; this function does not scan MIR to discover effects. An empty legality
/// input is accepted, and success therefore proves only that the supplied facts passed the gate.
///
/// Membership rows are sorted by function ID. Each boundary-call row receives a one-based region
/// number; every matching `Call` statement in its host receives a callsite row in block/statement
/// order. Kernel and entry vectors are parallel, with entries made by
/// [`unique_kernel_entry_name`]. A missing region member uses `kernel{id}` defensively; a missing
/// membership function leaves its entry `None`. Region and statement conversions saturate to
/// `u32::MAX` on overflow rather than returning an error. No runtime control-flow ordering is
/// inferred.
///
/// # Errors
///
/// Returns [`HostPartitionError`] for base construction/boundary failures or rejected legality
/// facts, including references to absent launches. A successful derived record has no effect
/// rows.
///
/// # Panics
///
/// Inherits the constructor consistency assertions described by
/// [`derive_host_partition_with_metadata`].
pub fn derive_partition_record_with_metadata(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    module: &str,
    legality: &DeviceLegalityFacts,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
) -> Result<PartitionRecord, HostPartitionError> {
    let partition =
        derive_host_partition_with_metadata(validated, interner, device_function_metadata)?;

    // Validate against the constructed launch universe, not arbitrary function IDs. This checks
    // the caller's accounting only; an empty fact table does not inspect the kernel bodies.
    let launches: Vec<LaunchId> = partition
        .device_program
        .launches
        .iter()
        .map(|launch| launch.id)
        .collect();
    legality
        .validate(&launches)
        .map_err(HostPartitionError::Program)?;

    let program = validated.program();
    let mut membership: Vec<PartitionMember> = partition
        .host_functions
        .iter()
        .map(|function| PartitionMember {
            function: *function,
            role: PartitionRole::Host,
            entry: None,
        })
        .chain(partition.device_kernels.iter().map(|function| {
            let entry = validated
                .function_by_id(*function)
                .map(|function| unique_kernel_entry_name(program, function, interner));
            PartitionMember {
                function: *function,
                role: PartitionRole::Device,
                entry,
            }
        }))
        .collect();
    membership.sort_by_key(|member| member.function);

    let mut regions = Vec::with_capacity(partition.boundary_calls.len());
    let mut callsites = Vec::new();
    for (index, call) in partition.boundary_calls.iter().enumerate() {
        let region = u32::try_from(index + 1).unwrap_or(u32::MAX);
        let member_entries: Vec<String> = call
            .region
            .kernels
            .iter()
            .map(|kernel| {
                validated.function_by_id(*kernel).map_or_else(
                    || format!("kernel{}", kernel.0),
                    |function| unique_kernel_entry_name(program, function, interner),
                )
            })
            .collect();
        regions.push(RegionRecord {
            region,
            member_kernels: call.region.kernels.clone(),
            member_entries: member_entries.clone(),
        });
        // A boundary row groups a host's targeted kernels; retain each matching statement's
        // coordinates so descriptor consumers can relate that group back to the original MIR.
        if let Some(host) = validated.function_by_id(call.host) {
            for block in &host.blocks {
                for (statement_index, statement) in block.statements.iter().enumerate() {
                    let MirStatementKind::Call { callee, .. } = &statement.kind else {
                        continue;
                    };
                    let targets_region = callee_function_ids(callee, program)
                        .iter()
                        .any(|target| call.region.kernels.contains(target));
                    if targets_region {
                        callsites.push(CallsiteRecord {
                            callsite: CallsiteId {
                                host: call.host,
                                block: block.id,
                                statement: u32::try_from(statement_index).unwrap_or(u32::MAX),
                            },
                            region,
                            member_kernels: call.region.kernels.clone(),
                            member_entries: member_entries.clone(),
                        });
                    }
                }
            }
        }
    }

    let effect_boundaries = legality
        .device_effects
        .iter()
        .map(|fact| EffectBoundaryRecord {
            launch: fact.launch.0,
            kind: fact.kind,
        })
        .collect();

    Ok(PartitionRecord {
        module: module.to_owned(),
        membership,
        regions,
        callsites,
        effect_boundaries,
    })
}

#[cfg(test)]
#[path = "host_partition_test.rs"]
mod tests;

/// Return the source spelling of a kernel name, or `kernel{id}` for an unnamed function.
///
/// `interner` must be the arena that owns `function.name`; no membership or name uniqueness check
/// is performed. This human-readable helper is distinct from [`unique_kernel_entry_name`].
///
/// # Panics
///
/// Panics if a present name symbol is out of bounds in `interner`.
#[must_use]
pub fn kernel_entry_name(function: &MirFunction, interner: &Interner) -> String {
    function.name.map_or_else(
        || format!("kernel{}", function.id.0),
        |symbol| interner.resolve(symbol).to_owned(),
    )
}

/// Return the compiler entry spelling `k{id}` for one MIR function.
///
/// Uniqueness relies solely on unique function IDs in the caller's program; the `program` and
/// `interner` parameters are unused. The spelling is deterministic for that ID, not a promise of
/// stable identity across builds. Decomposed subchain entry suffixes are not represented here.
#[must_use]
pub fn unique_kernel_entry_name(
    _program: &MirProgram,
    function: &MirFunction,
    _interner: &Interner,
) -> String {
    format!("k{}", function.id.0)
}

/// Resolve the function IDs explicitly represented by a callee.
///
/// Direct functions, function constants, and closures return one ID without checking its presence
/// in `program`. A definition callee returns all functions with that source `DefId`, in program
/// order, since specialization or decomposition can share a semantic definition. Other value
/// callees return an empty vector: no dynamic points-to or transitive call analysis is attempted.
/// Shared by partition derivation and boundary-ABI validation.
pub fn callee_function_ids(callee: &MirCallee, program: &MirProgram) -> Vec<MirFunctionId> {
    match callee {
        MirCallee::Function(id)
        | MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => vec![*id],
        MirCallee::Closure(closure) => vec![closure.function],
        MirCallee::Definition { source, .. } => program
            .functions
            .iter()
            .filter(|function| function.source == Some(*source))
            .map(|function| function.id)
            .collect(),
        MirCallee::Value(_) => Vec::new(),
    }
}
