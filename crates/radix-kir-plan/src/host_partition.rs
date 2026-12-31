//! Host/device membership and serializable prepared-region records for validated MIR.
//!
//! This module projects the shared `device_program` constructor's kernel rows into function
//! membership, then checks recognized host-to-kernel calls through `boundary_abi`. Launch
//! admission, static-shape folding, ABI synthesis, decomposition, buffer wiring, and program
//! validation belong to the constructor; this module neither repeats them nor emits device code.
//!
//! Inputs are one `ValidatedMir` snapshot, its symbol interner, and explicit function metadata.
//! Compute stage alone is not admission: the constructor requires a metadata row, and private
//! synthetic closures also need a qualifying host call. The metadata-free wrappers pass an empty
//! carrier and therefore select no device entries. The resulting host list is the complement of
//! constructed kernel function IDs, not an independent proof that every remaining body can run
//! on a CPU. Decomposition can produce repeated device function IDs.
//!
//! A `HostPartition` owns the target-neutral `DeviceProgram` and boundary-call groups. Nonempty
//! constructor output passes program-plus-semantics validation, but only the program is retained
//! here; an empty payload denotes no admitted entry. Boundary discovery groups ordinary `Call`
//! statements per host, in vector scan order, without following runtime control flow or `TryCall`
//! exits. `PartitionRecord` adds snapshot-local coordinates and caller-supplied effect accounting.
//! Its serializable public fields are data, not a validation token or a portable identity scheme.
//!
//! Construction and boundary failures return `HostPartitionError` without partial output or
//! emitted diagnostics. Supplied hostile-effect facts reject record derivation; an empty fact
//! table does not prove the bodies effect-free. Inputs are not mutated, and no files, processes,
//! or device work are produced. See `boundary_abi` for call descriptors and check coverage,
//! `device_program` for the payload schema, and `radix-module`'s `partition_record_json` for the
//! source-to-record adapter.

use crate::boundary_abi::{
    BoundaryAbiError, BoundaryCall, derive_boundary_calls_with_program, validate_boundary_abi,
};
use crate::device_program::LaunchId;
use crate::device_program::{
    DeviceProgram, DeviceProgramBuildError, DeviceProgramBuildOptions, DeviceProgramError,
    DeviceProgramLifetime, build_device_program_with_emissions,
};
use crate::device_semantics::{DeviceEffectBoundaryKind, DeviceLegalityFacts};
use radix_lexer::Interner;
use radix_mir::device::MirDeviceFunctionMetadataMap;
use radix_mir::names::unique_kernel_entry_name_with_metadata;
use radix_mir::{
    MirBlockId, MirCallee, MirConstant, MirFunctionId, MirOperand, MirProgram, MirStatementKind,
    ValidatedMir,
};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Failure to construct a device program or its host-side partition view.
///
/// ABI, plan, role, and schema errors retain their specific variants when converted from
/// `DeviceProgramBuildError`; other constructor failures remain in `Constructor`. These are
/// returned errors, not diagnostics emitted by this module. `Display` is explanatory text;
/// consumers should match variants and fields rather than parse its wording.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostPartitionError {
    /// A device kernel's storage-buffer ABI signature could not be synthesized.
    KernelAbi {
        /// The offending kernel's MIR function id.
        function: MirFunctionId,
        /// The kernel's source symbol name, when present in MIR.
        name: Option<String>,
        /// The ABI synthesis explanation; human-readable, not a stable diagnostic key.
        detail: String,
    },
    /// A device kernel's algorithmic plan could not be resolved.
    KernelPlan {
        /// The offending kernel's MIR function id.
        function: MirFunctionId,
        /// The kernel's source symbol name, when present in MIR.
        name: Option<String>,
        /// The plan-resolution explanation; human-readable, not a stable diagnostic key.
        detail: String,
    },
    /// An ABI slot has no coherent program buffer role.
    BufferRole {
        /// The offending kernel's MIR function id.
        function: MirFunctionId,
        /// The kernel's source symbol name, when present in MIR.
        name: Option<String>,
        /// The slot's binding index.
        binding: u32,
        /// The ABI role/access pair that has no coherent program role.
        role: String,
        /// The ABI access of the slot.
        access: String,
    },
    /// The derived program violates the shared schema or associated semantic checks.
    /// The payload retains the constructor's structured validation reason.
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
            Self::KernelAbi {
                function,
                name,
                detail,
            } => {
                write!(
                    f,
                    "kernel {} ABI synthesis failed: {detail}",
                    crate::device_program::format_kernel_label(*function, name.as_deref())
                )
            }
            Self::KernelPlan {
                function,
                name,
                detail,
            } => {
                write!(
                    f,
                    "kernel {} plan resolution failed: {detail}",
                    crate::device_program::format_kernel_label(*function, name.as_deref())
                )
            }
            Self::BufferRole {
                function,
                name,
                binding,
                role,
                access,
            } => write!(
                f,
                "kernel {} binding {binding} has no coherent program buffer role ({role} {access})",
                crate::device_program::format_kernel_label(*function, name.as_deref())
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
        // Preserve established partition categories for callers matching the public error type,
        // but retain all other constructor detail rather than flattening it into a string.
        match error {
            DeviceProgramBuildError::KernelAbi {
                function,
                name,
                detail,
            } => Self::KernelAbi {
                function,
                name,
                detail,
            },
            DeviceProgramBuildError::KernelPlan {
                function,
                name,
                detail,
            } => Self::KernelPlan {
                function,
                name,
                detail,
            },
            DeviceProgramBuildError::BufferRole {
                function,
                name,
                binding,
                role,
                access,
            } => Self::BufferRole {
                function,
                name,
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
/// order. Boundary calls group ordinary `Call` statements by host function, rather than
/// representing a runtime execution trace. Public fields can be edited, so the type alone is
/// not a proof token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostPartition {
    /// Function IDs from constructed kernel rows, in constructor order; may contain duplicates.
    pub device_kernels: Vec<MirFunctionId>,
    /// Input function IDs not represented in `device_kernels`, in program order.
    pub host_functions: Vec<MirFunctionId>,
    /// Target-neutral device payload, checked with its semantic sidecar when nonempty.
    /// Empty means no compute candidate was admitted, not a runnable empty device program.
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

/// Derive a partition using an empty function-metadata carrier.
///
/// This is not a compute-stage discovery fallback. The shared constructor requires an explicit
/// metadata row for every admitted entry, so this wrapper currently returns no device kernels,
/// no boundary calls, and all input function IDs as hosts, even for named compute functions.
/// It still delegates to the constructor and does not bypass its folding/error path.
///
/// Use [`derive_host_partition_with_metadata`] with the lowering-carried metadata to derive a
/// nonempty device payload. `interner` must belong to the validated MIR snapshot. No input is
/// mutated and no target runtime is selected.
///
/// # Errors
///
/// Propagates construction and boundary-ABI failures from the metadata-aware entry point.
///
/// # Panics
///
/// Inherits the coherent-input requirements of [`derive_host_partition_with_metadata`].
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
/// The shared constructor receives no companions or training facts and uses `SingleRun` lifetime.
/// It considers compute-stage functions only, subject to explicit metadata
/// admission. Missing rows admit nothing; ordinary rows must expose a kernel entry, and inferred
/// entries must carry the kernel role. Private synthetic closures additionally require a direct
/// function or function-constant `Call` from a caller without a shader stage. Closure/definition
/// callees and `TryCall` terminators do not supply that launch fact.
///
/// The returned device IDs come from constructed kernel rows, including decomposed rows; all
/// other input function IDs form the host list. `derive_boundary_calls` groups targeted kernels
/// per host in block/statement scan order, deduplicating each region's kernel IDs. This discovery
/// scan recognizes more callee forms than the constructor's private-closure launch scan; the
/// subsequent ABI gate rejects unsupported discovered forms. It does not analyze unresolved
/// dynamic callees, transitive calls, or runtime execution order.
///
/// Boundary ABI validation runs against the original MIR before this view is returned. The
/// constructor's semantic sidecar and emissions are discarded. Buffer lifetimes and
/// observation cadence remain constructor-derived facts, not a blanket copy-in/readback promise.
/// Neither input MIR nor metadata is mutated; success does not establish device availability.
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
    let (device_program, _semantics, _emissions) = build_device_program_with_emissions(
        validated,
        interner,
        &radix_mir::device::MirCompanionMap::default(),
        None,
        DeviceProgramLifetime::SingleRun,
        device_function_metadata,
        &DeviceProgramBuildOptions::default(),
        None,
    )
    .map_err(HostPartitionError::from)?;
    // Membership must follow actual constructor output, not shader-stage flags: a compute
    // helper can be unadmitted, and several constructed kernels can retain one source ID.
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
    let boundary_calls = derive_boundary_calls_with_program(program, &device_program);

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
    /// The program-local launch number whose kernel carries the effect, not a function ID.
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
/// launch, or a device-hostile effect on a present launch. With this wrapper's empty launch set,
/// any nonempty legality input rejects derivation.
///
/// # Panics
///
/// Inherits the coherent-input requirements of [`derive_partition_record_with_metadata`].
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
/// This function only builds an owned record; serde serialization and file output belong to the
/// caller. The compiler entry spellings identify source functions and do not distinguish several
/// constructed kernels from one decomposition. No wire-format version or execution descriptor is
/// inferred from the record's module label or positional region numbers.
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
            let entry = validated.function_by_id(*function).map(|function| {
                unique_kernel_entry_name_with_metadata(
                    program,
                    function,
                    device_function_metadata,
                    interner,
                )
            });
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
                    |function| {
                        unique_kernel_entry_name_with_metadata(
                            program,
                            function,
                            device_function_metadata,
                            interner,
                        )
                    },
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
