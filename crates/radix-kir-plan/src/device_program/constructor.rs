//! Construct target-neutral device programs from validated MIR and carried device facts.
//!
//! This module owns launch admission, static-shape folding on a private MIR copy, storage-buffer
//! unification, launch ordering, and result/semantic-sidecar assembly. Whole-function planning and
//! recipe decomposition live in `crate::device_program_plans` and `crate::kernel_decomposition`;
//! host storage-use sets and call-order evidence come from `host_wiring`. It does not lower HIR,
//! emit target code, allocate device storage, or execute work.
//!
//! Inputs are a validated program with its type/layout context, matching interner and device
//! metadata, companion relations, and optional caller-analyzed training facts. Separate metadata
//! is assumed coherent, not certified by the MIR token. Output is a `DeviceProgram` and its
//! matching `DeviceSemantics`. Only storage-buffer ABI resources become program
//! resources; builtins and extent resources remain ABI concerns. Repeated calls in a modeled host
//! loop get one launch per call site, not per runtime iteration. Other kernels get one launch.
//!
//! Buffer and launch IDs belong to the returned program; MIR function/local IDs retain their input
//! scope, including when several decomposed kernels share one function ID. Shape-specific content
//! versions are independent of the semantic generations advanced by logical writes. Every nonempty output passes
//! `DeviceProgram::validate_with_semantics`. An empty selection returns empty program/semantics
//! without that validation. Neither outcome establishes backend support or device-effect legality.
//!
//! Failures return [`DeviceProgramBuildError`], not partial output or emitted diagnostics. Inputs
//! remain unchanged and construction performs no file or process I/O. Host partitioning consumes the scheduling view; `crate::device_program::launch_geometry` resolves call-site
//! geometry, and target consumers remain responsible for emission and execution.

use super::constructor_record::{
    InputEndpoint, OutputEndpoint, RecordEmission, RecordEmissionError, structural_result,
};
use super::host_wiring::{HostWiring, Slot, SlotKey, collect_host_wiring};
use super::training_facts::RecordSelection;
use super::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, CycleCallSite,
    DependencyCycleWitness, DeviceProgram, DeviceProgramError, DeviceProgramLifetime,
    DeviceResource, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit, LoopLaunchPhase,
    ObservationCadence, ResultBuffer,
};
use crate::device_plan_compiler::LibraryOperation;
use crate::device_program_plans::{
    elementwise_only_subchain_signature, empty_cross_entropy_tail_signature,
    explicit_output_subchain_signature, explicit_transpose_subchain_signature,
    is_transformer_recipe_op, kernel_plan_for_function_with_resident_transposes, scan_plan,
    transformer_subchain_signature_for_emission_with_source,
};
use crate::device_semantics::{
    DependencyEdge, DeviceSemantics, InitializationFact, InitializationPolicy,
    LaunchOrderDependency, ObservationFact, SemanticValue, SemanticValueId, SemanticValueOrigin,
    ValueBinding, ValueGeneration,
};
use crate::kernel_decomposition::decompose_kernel_function_split_with_boundaries;
use crate::kernel_plan::CollectionKernelPlan;
use crate::static_shape_fold::{ShapeFoldError, fold_validated_device_program};
use radix_hir::DefId;
use radix_lexer::{Interner, Symbol};
use radix_mir::abi::{
    MirKernelResource, MirKernelResourceAccess, MirKernelResourceKind, MirKernelResourceRole,
    MirKernelSignature, collection_op_contract,
};
use radix_mir::device::LosslessMirCompanionEntry;
use radix_mir::device::{MirCompanionMap, MirDeviceFunctionMetadataMap};
use radix_mir::layout::MirTensorStorageLayout;
use radix_mir::{
    MirCallee, MirConstant, MirFunction, MirFunctionId, MirFunctionOrigin, MirFunctionVisibility,
    MirLocalId, MirOperand, MirParamMode, MirStatementKind, MirType, MirValidationContext,
    ValidatedMir,
};
use radix_types::{IndexExpr, Type, TypeTable};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fmt;

#[path = "lane_head_plan.rs"]
mod lane_head_plan;
#[path = "loop_occurrences.rs"]
mod loop_occurrences;

/// The first failed derivation or consistency check in [`build_device_program`].
///
/// Function and definition IDs refer to the supplied MIR and companion facts; buffer IDs refer
/// to the program being constructed. String fields are explanatory detail, not machine-readable
/// categories. Match variants for classification rather than parsing `Display`. This type does
/// not emit diagnostics or retain a partially constructed program; nested errors are carried as
/// payloads, with no custom `std::error::Error::source` implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceProgramBuildError {
    /// An elementwise absolute temporary feeds a grouped reduction copied to a mutable output.
    AbsoluteGroupedReductionOutput {
        /// The selected kernel.
        function: MirFunctionId,
        /// Source kernel name, if available.
        name: Option<String>,
    },
    /// A selected kernel's storage-buffer ABI or scan/lane domain could not be resolved.
    KernelAbi {
        /// The offending MIR function.
        function: MirFunctionId,
        /// The kernel's source symbol name, when present in MIR.
        name: Option<String>,
        /// The ABI diagnostic detail.
        detail: String,
    },
    /// A decomposed kernel's typed collection contract could not be resolved.
    KernelPlan {
        /// The offending MIR function.
        function: MirFunctionId,
        /// The kernel's source symbol name, when present in MIR.
        name: Option<String>,
        /// The plan diagnostic detail.
        detail: String,
    },
    /// An ABI role/access pair cannot be represented by the program schema.
    BufferRole {
        /// The offending MIR function.
        function: MirFunctionId,
        /// The kernel's source symbol name, when present in MIR.
        name: Option<String>,
        /// The ABI binding.
        binding: u32,
        /// The ABI role.
        role: String,
        /// The ABI access.
        access: String,
    },
    /// A persistent parameter's host value also reaches a slot that resolved to another buffer.
    UnjoinedPersistentRead {
        /// The kernel holding the unjoined slot.
        kernel: MirFunctionId,
        /// Zero-based parameter position, or `u32::MAX` for a return-form result slot.
        position: u32,
    },
    /// A companion relation names a device companion absent from MIR.
    MissingCompanion {
        /// The primal's numeric `DefId` in the supplied companion map.
        primal: u32,
        /// The missing companion's numeric `DefId` in the same definition namespace.
        companion: u32,
    },
    /// Conflicting training links claim the same step input or update endpoint.
    AmbiguousTrainingLink {
        /// The step function containing the endpoint.
        function: MirFunctionId,
        /// The original signature position or result slot.
        position: u32,
        /// The kind of endpoint being claimed.
        endpoint: &'static str,
    },
    /// A record-leaf training endpoint cannot yet be resolved to a complete device binding.
    UnsupportedTrainingLeaf {
        /// The step function containing the endpoint.
        function: MirFunctionId,
        /// The kind of endpoint that cannot be resolved.
        endpoint: &'static str,
    },
    /// A carried step claim has no corresponding validated MIR declaration.
    UnresolvedResidentStep {
        /// The claimed private step.
        function: MirFunctionId,
        /// Stable identity of the check that refused the claim.
        issue: &'static str,
    },
    /// A selected record slot has no complete device resource mapping.
    UnresolvedRecordSelection { selection: RecordSelection },
    /// A multi-recipe body could not be decomposed at recipe boundaries.
    Decomposition {
        /// The offending MIR function.
        function: MirFunctionId,
        /// Stable decomposition refusal reason, when supplied.
        reason: Option<String>,
        /// The decomposition diagnostic detail.
        detail: String,
    },
    /// The subchain type table could not be restored for decomposition.
    SubchainTypes {
        /// The typed table diagnostic.
        detail: String,
    },
    /// Retained value-flow edges and host sequencing constraints cannot be topologically ordered.
    /// The witness names one cycle edge and its kernel calls; a buffer is present only when that
    /// edge has a data-flow source, rather than being solely a host-order constraint.
    LaunchOrder {
        /// The deterministic cycle witness.
        ///
        /// Boxed: the witness is by far the largest payload of this error
        /// (two call sites with names and host spans), and an unboxed field
        /// inflates every `Result<_, DeviceProgramBuildError>` past the
        /// large-`Err` lint threshold for a payload that is built once and
        /// only read.
        witness: Box<DependencyCycleWitness>,
    },
    /// Static-shape folding or revalidation of its transformed MIR failed.
    /// The payload preserves the fold's failure category and detail.
    ShapeFold(ShapeFoldError),
    /// One buffer version received contradictory reduced-resource projections.
    ReducedProjection {
        /// The affected program buffer.
        buffer: BufferId,
        /// The first projection fact.
        first: String,
        /// The contradictory projection fact.
        second: String,
    },
    /// One buffer version received contradictory literal shape vectors.
    BufferShape {
        /// The affected program buffer.
        buffer: BufferId,
        /// The first shape fact.
        first: String,
        /// The contradictory shape fact.
        second: String,
    },
    /// The nonempty program or its semantic sidecar failed shared validation.
    /// The payload identifies the violated program, graph, resource, or observation rule.
    Program(DeviceProgramError),
}

impl DeviceProgramBuildError {
    fn for_record(self, selection: Option<RecordSelection>) -> Self {
        selection.map_or(self, |selection| Self::UnresolvedRecordSelection {
            selection,
        })
    }
}

/// Follow absolute and grouped-reduction values through copies on reachable CFG edges.
fn absolute_grouped_reduction_to_output(function: &MirFunction) -> bool {
    use radix_mir::{
        MirBlockId, MirCollectionOp, MirIntrinsic, MirPlace, MirPlaceBase, MirTerminatorKind,
        MirValueId, MirValueKind,
    };

    // Local and temporary IDs occupy separate namespaces.
    fn key(place: &MirPlace) -> Option<(bool, u32)> {
        if !place.projections.is_empty() {
            return None;
        }
        Some(match place.base {
            MirPlaceBase::Local(id) => (false, id.0),
            MirPlaceBase::Temp(id) => (true, id.0),
        })
    }
    fn operand_key(operand: &MirOperand) -> Option<(bool, u32)> {
        match operand {
            MirOperand::Place(place) => key(place),
            MirOperand::Temp(id) => Some((true, id.0)),
            _ => None,
        }
    }
    fn operand_flags(
        operand: &MirOperand,
        state: &BTreeMap<(bool, u32), u8>,
        values: &BTreeMap<MirValueId, u8>,
    ) -> u8 {
        match operand {
            MirOperand::Value(id) => values.get(id).copied().unwrap_or(0),
            _ => operand_key(operand)
                .and_then(|k| state.get(&k).copied())
                .unwrap_or(0),
        }
    }
    // Bits represent possible absolute values and reductions of those values. Union at
    // joins gives a conservative may-analysis; overwrites kill the previous value.
    let mut inputs: BTreeMap<MirBlockId, BTreeMap<(bool, u32), u8>> = BTreeMap::new();
    inputs.insert(MirBlockId(0), BTreeMap::new());
    let mut pending = VecDeque::from([MirBlockId(0)]);
    while let Some(id) = pending.pop_front() {
        let Some(block) = function.block_by_id(id) else {
            continue;
        };
        let mut state = inputs[&id].clone();
        // Assignment value IDs are scoped to this block, unlike places.
        let mut values = BTreeMap::new();
        for statement in &block.statements {
            let (destination, flags) = match &statement.kind {
                MirStatementKind::Assign { place, value } => {
                    let flags = match &value.kind {
                        MirValueKind::Operand(op) => operand_flags(op, &state, &values),
                        _ => 0,
                    };
                    values.insert(value.id, flags);
                    (Some(place), flags)
                }
                MirStatementKind::RuntimeCall { destination, call } => {
                    let flags = if matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(MirCollectionOp::TensorMath(
                            radix_types::MirMathFunction::Abs
                        ))
                    ) {
                        1
                    } else if matches!(&call.intrinsic, MirIntrinsic::ThreadReduce(reduce) if reduce.group.is_some())
                        && call
                            .args
                            .first()
                            .is_some_and(|op| operand_flags(op, &state, &values) & 1 != 0)
                    {
                        2
                    } else {
                        0
                    };
                    (destination.as_ref(), flags)
                }
                MirStatementKind::Call { destination, .. } => (destination.as_ref(), 0),
                MirStatementKind::Construct { destination, .. } => (Some(destination), 0),
            };
            if let Some(place) = destination {
                if flags & 2 != 0
                    && place.projections.is_empty()
                    && matches!(place.base, MirPlaceBase::Local(local) if function.params.iter().any(|p| p.local == local && p.mode == MirParamMode::MutRef))
                {
                    return true;
                }
                // A projected write invalidates provenance of the whole value too.
                let base = MirPlace {
                    base: place.base.clone(),
                    projections: vec![],
                };
                if let Some(k) = key(&base) {
                    if flags == 0 || !place.projections.is_empty() {
                        state.remove(&k);
                    } else {
                        state.insert(k, flags);
                    }
                }
            }
        }
        // Keep edges separate: a TryCall's two destinations need not be the same,
        // even when both continuations target the same block.
        let successors: Vec<_> = match &block.terminator.kind {
            MirTerminatorKind::Goto(target) => vec![(*target, None)],
            MirTerminatorKind::Branch {
                then_block,
                else_block,
                ..
            } => {
                vec![(*then_block, None), (*else_block, None)]
            }
            MirTerminatorKind::Switch { cases, default, .. } => cases
                .iter()
                .map(|c| (c.target, None))
                .chain(std::iter::once((*default, None)))
                .collect(),
            MirTerminatorKind::TryCall {
                destination,
                ok_block,
                error_place,
                error_block,
                ..
            } => {
                vec![
                    (*ok_block, destination.as_ref()),
                    (*error_block, Some(error_place)),
                ]
            }
            _ => vec![],
        };
        for (successor, written) in successors {
            let mut state = state.clone();
            if let Some(place) = written {
                let base = MirPlace {
                    base: place.base.clone(),
                    projections: vec![],
                };
                if let Some(k) = key(&base) {
                    state.remove(&k);
                }
            }
            use std::collections::btree_map::Entry;
            match inputs.entry(successor) {
                Entry::Vacant(entry) => {
                    entry.insert(state.clone());
                    pending.push_back(successor);
                }
                Entry::Occupied(mut entry) => {
                    let input = entry.get_mut();
                    let mut changed = false;
                    for (&k, &flags) in &state {
                        let old = input.entry(k).or_default();
                        let new = *old | flags;
                        changed |= new != *old;
                        *old = new;
                    }
                    if changed {
                        pending.push_back(successor);
                    }
                }
            }
        }
    }
    false
}

/// Format a kernel's source symbol name when available, falling back to its numeric MIR id.
pub(crate) fn format_kernel_label(function: MirFunctionId, name: Option<&str>) -> String {
    match name {
        Some(name) if !name.is_empty() => format!("`{name}`"),
        _ => function.0.to_string(),
    }
}

/// Resolve a MIR function's source symbol name when present.
fn kernel_source_name(function: &MirFunction, interner: &Interner) -> Option<String> {
    function
        .name
        .map(|symbol| interner.resolve(symbol).to_owned())
}

impl fmt::Display for DeviceProgramBuildError {
    /// Render construction context without emitting a diagnostic or exposing partial output.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::AbsoluteGroupedReductionOutput { function, name } => write!(
                f,
                "kernel {}: absolute-value temporary feeding a grouped axis reduction into a mutable output is unsupported; use a CPU implementation until this composition is supported",
                format_kernel_label(*function, name.as_deref())
            ),
            Self::KernelAbi {
                function,
                name,
                detail,
            } => {
                write!(
                    f,
                    "kernel {} ABI synthesis failed: {detail}",
                    format_kernel_label(*function, name.as_deref())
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
                    format_kernel_label(*function, name.as_deref())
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
                format_kernel_label(*function, name.as_deref())
            ),
            Self::MissingCompanion { primal, companion } => write!(
                f,
                "companion DefId({companion}) of device-resident primal DefId({primal}) is missing from the lowered MIR"
            ),
            Self::UnjoinedPersistentRead { kernel, position } => write!(
                f,
                "kernel {} position {position} reads a persistent parameter's host value through a different buffer",
                kernel.0
            ),
            Self::AmbiguousTrainingLink {
                function,
                position,
                endpoint,
            } => write!(
                f,
                "training step {} has conflicting links for {endpoint} {position}",
                function.0
            ),
            Self::UnresolvedRecordSelection { selection } => write!(
                f,
                "companion DefId({}) record gradient slot {} lacks a complete device leaf mapping",
                selection.companion.0, selection.slot,
            ),
            Self::UnresolvedResidentStep { function, issue } => {
                write!(f, "carried step {}: {issue}", function.0)
            }
            Self::UnsupportedTrainingLeaf { function, endpoint } => write!(
                f,
                "training step {} has an unresolved record leaf for {endpoint}",
                function.0
            ),
            Self::Decomposition {
                function,
                reason,
                detail,
            } => {
                write!(f, "kernel {} decomposition failed: {detail}", function.0)?;
                if let Some(reason) = reason {
                    write!(f, " (reason: {reason})")?;
                }
                Ok(())
            }
            Self::SubchainTypes { detail } => {
                write!(f, "subchain type table restoration failed: {detail}")
            }
            Self::LaunchOrder { witness } => {
                let names = |call: &CycleCallSite| {
                    call.function_name.as_deref().unwrap_or("kernel").to_owned()
                };
                match &witness.buffer {
                    Some((_, buffer)) => write!(
                        f,
                        "launch order failed: the carried producer/consumer dependency graph \
                         contains a cycle: `{}` writes `{buffer}` and `{}` reads it",
                        names(&witness.writer),
                        names(&witness.reader),
                    ),
                    None => write!(
                        f,
                        "launch order failed: the carried producer/consumer dependency graph \
                         contains a cycle through `{}` and `{}`",
                        names(&witness.writer),
                        names(&witness.reader),
                    ),
                }
            }
            Self::ShapeFold(error) => write!(f, "device shape fold failed: {error}"),
            Self::ReducedProjection {
                buffer,
                first,
                second,
            } => write!(
                f,
                "buffer {} carries conflicting reduced-resource projections ({first} vs {second})",
                buffer.0
            ),
            Self::BufferShape {
                buffer,
                first,
                second,
            } => write!(
                f,
                "buffer {} carries conflicting parameter shape vectors ({first} vs {second})",
                buffer.0
            ),
            Self::Program(error) => {
                write!(f, "device program construction failed validation: {error}")
            }
        }
    }
}

impl std::error::Error for DeviceProgramBuildError {}

/// One storage-buffer ABI slot before program resources are materialized.
/// Shape and projection facts stay per-slot until reconciliation: an explicit alias must not
/// erase a contradiction merely because the unified buffer retains its first facts.
#[derive(Debug, Clone)]
struct ResourceBuild {
    /// Original ABI bind group; retained even though sorting is primarily by binding number.
    group: u32,
    /// Original ABI binding, not an index into the storage-only resource vector.
    binding: u32,
    /// Access of this slot, distinct from the unified buffer's aggregate role.
    access: MirKernelResourceAccess,
    /// Registered program buffer; every slot must resolve before materialization.
    buffer_id: BufferId,
    /// Shape-specific content version, assigned after all storage joins.
    version: u32,
    /// Host argument/result key, when this resource can be rebound at a call site.
    host_slot: Option<Slot>,
    /// Element type in the matching MIR type/layout context, not the tensor's container type.
    element_ty: MirType,
    /// Flat ABI extent; `radix_mir::abi::RUNTIME_SHAPED_ELEMENT_COUNT` means launch-time sizing.
    element_count: u64,
    /// Reduced-output addressing fact, if carried by this slot; `None` adds no assertion.
    /// The reconciliation pass propagates any agreed present fact to all slots of the buffer.
    reduced_projection: Option<radix_mir::abi::ReducedProjection>,
    /// Literal dimensions from a parameter, local, or result type, if available and applicable.
    /// `None` carries no shape assertion; reconciliation requires all present vectors to agree.
    shape: Option<Vec<u64>>,
}

/// One built storage slot with a host identity key and the buffer it resolved to.
#[derive(Debug, Clone, Copy)]
struct BuiltSlot {
    /// Host call-site identity key of the slot.
    host: Slot,
    /// Kernel whose resource slot this row records.
    kernel: MirFunctionId,
    /// Zero-based parameter position; `u32::MAX` for a return-form result slot.
    position: u32,
    /// Buffer the slot resolved to during construction.
    buffer: BufferId,
    /// Whether the parameter local is a training-facts persistent origin.
    persistent: bool,
}

/// One whole function or decomposed child awaiting program materialization.
/// Rows remain in construction order; only the later launch vector is topologically reordered.
#[derive(Debug, Clone)]
struct KernelBuild {
    /// Original MIR function ID, shared by children of the same decomposition.
    function: MirFunctionId,
    /// Unique logical entry name, including a child suffix when decomposition has several rows.
    entry: String,
    /// Always `Generated` on this path: no compiled-library selection is supplied.
    library_operation: LibraryOperation,
    /// Algorithmic plan used both for resource interpretation and launch geometry.
    plan: CollectionKernelPlan,
    /// Geometry derived from the same signature, plan, and synthetic body.
    launch: KernelLaunchPlan,
    /// Storage slots in binding/group order; builtin and extent resources are omitted.
    resources: Vec<ResourceBuild>,
    /// The body, signature and subchain types this kernel was emitted from.
    emission: super::types::KernelEmission,
}

/// The aggregate identity and independent resource-axis facts for one buffer.
#[derive(Debug, Clone)]
struct ProgramBuffer {
    /// Constructor-local ID, also used to mint the semantic value ID.
    id: BufferId,
    /// First slot's diagnostic name, display-only; later joins do not rename the buffer.
    name: BufferName,
    /// First slot's element type; final validation cross-checks all resource references.
    element_ty: MirType,
    /// First slot's flat extent, including an ABI runtime-shape sentinel when applicable.
    element_count: u64,
    /// First present literal shape among joining slots; later per-slot reconciliation owns
    /// contradiction detection.
    shape: Option<Vec<u64>>,
    /// Merged program role; slot-level access is retained separately in `ResourceBuild`.
    role: BufferRole,
    /// Aggregate write flag used to distinguish inputs from produced state and finals.
    written: bool,
    /// Read-only slot consumption, or a host result known to feed another kernel parameter.
    /// Read-write access has its own flag and does not alone set this one.
    consumed: bool,
    /// A returned permutation tuple field must remain observable even when another stage reads it.
    returned_view: bool,
    /// A merged read-write slot requires persistent storage and, unless host-provided, zero-fill.
    readwrite: bool,
    /// A first read takes the prior iteration's final write after the initial iteration.
    loop_carried: bool,
    /// A trainable parameter or explicitly persistent input origin from the training facts.
    /// Forces per-program storage and host-provided initialization independently of access.
    /// Only trainable parameters also have an update-output alias.
    param: bool,
    /// A per-step source input from the training facts: a step-function parameter whose value
    /// the entry loop re-supplies each step. Marks per-step storage unless parameter or
    /// read-write persistence takes precedence; it never takes an update alias.
    source: bool,
    /// A selected-input gradient output of a device-resident companion. Marks per-step scratch
    /// unless parameter/read-write persistence takes precedence; training links may additionally
    /// declare it as an end-of-run result, even without an optimizer consumer.
    gradient: bool,
    /// Origin chosen when this buffer was minted; later joins retain it for semantic identity.
    origin: SemanticValueOrigin,
    /// A parameter or sole whole-result slot with a host call-site identity key, if any.
    /// `Some` is a lookup key, not proof of known identity: `HostWiring` must also establish
    /// equal, nonempty, non-opaque storage-use sets before two different kernels can join.
    /// The key belongs to the first slot; subsequent joins do not replace it.
    host_slot: Option<Slot>,
}

/// One buffer's diagnostic name, which is decoration only.
///
/// No two buffers are ever joined by name, so this type deliberately carries no equality or
/// ordering: only display text leaves the constructor.
#[derive(Debug, Clone)]
struct BufferName(String);

impl BufferName {
    /// The name as display text for diagnostics, manifests, and reflection.
    fn as_str(&self) -> &str {
        &self.0
    }
}

impl ProgramBuffer {
    /// Value-compatibility for joins the caller has already identified by local or host value.
    /// Does not compare names or establish value identity; the caller supplies that evidence.
    /// Equal element counts are not equal shapes: when both sides carry a parameter shape vector
    /// the vectors must be equal, so a `[3, 8]` and a `[4, 6]` slot never share a buffer even
    /// when their types and counts agree.
    ///
    /// A shapeless joining slot must be strictly read-only to inherit an existing shape; a
    /// shapeless existing buffer must have no writers to accept a joining slot's shape.
    /// Otherwise a shapeless output could inherit dimensions used by the dispatcher to allocate
    /// fresh storage. Two shapeless slots also pass, without establishing that they are scalars.
    fn matches_value(&self, slot: &SlotFacts) -> bool {
        self.element_ty == slot.element_ty
            && self.element_count == slot.element_count
            && match (self.shape.as_deref(), slot.shape) {
                (Some(existing), Some(next)) => existing == next,
                (None, None) => true,
                (Some(_), None) => slot.reads,
                (None, Some(_)) => !self.written,
            }
    }
}

/// Compatibility facts used after an identity policy has chosen a candidate buffer.
/// Optional shapes assert literal dimensions, not a shape inferred from the flat extent.
#[derive(Clone, Copy)]
struct SlotFacts<'a> {
    /// Full MIR element handle, including any layout identity.
    element_ty: MirType,
    /// Flat ABI extent compared exactly, even when it is a runtime-shape sentinel.
    element_count: u64,
    /// `None` leaves the one-sided-shape policy to `ProgramBuffer::matches_value`.
    shape: Option<&'a [u64]>,
    /// Strict read-only access; read-write slots are writers for shape compatibility.
    reads: bool,
}

/// Selected record leaf of a training endpoint: interned field labels, outer-to-inner.
///
/// Ordering is by interned handle, not spelling, so training endpoint maps stay deterministic
/// without requiring `Symbol` itself to be ordered. `Default` is the empty path, the ordinary
/// whole-tensor case; a nonempty path names one leaf of a selected record, never the aggregate.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TrainingLeafPath(pub Vec<Symbol>);

impl Ord for TrainingLeafPath {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .iter()
            .map(|field| field.0)
            .cmp(other.0.iter().map(|field| field.0))
    }
}

impl PartialOrd for TrainingLeafPath {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

/// Caller-analyzed training facts expressed only in MIR identities and signature positions.
///
/// The constructor does not recognize training loops. It resolves extracted carried-step claims
/// against their MIR markers and checked resource declarations.
/// Function IDs, locals, and definition IDs must belong to the supplied MIR and companion map;
/// positions must refer to the original full signatures, not decomposed kernel bindings.
/// Companion gradient producers must be constructed before the step functions that consume them.
/// Empty collections contribute no selections, persistent origins, or aliases. `Default` has
/// empty collections; `Some(Default::default())` still enables training construction policy, so
/// it is not equivalent to passing `None`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct DeviceTrainingFacts {
    /// Additional function IDs to select regardless of compute-stage entry admission.
    /// Every ID must exist in the validated program; missing IDs can panic during construction.
    /// Order is used when appending functions not already in compute or companion order.
    pub device_function_ids: Vec<MirFunctionId>,
    /// Input `(function, local, leaf path)` origins that require per-program, host-initialized
    /// storage. A local is scoped to its function; the leaf path names the selected record
    /// leaf (empty for a whole-tensor parameter). Ordinary claims resolve against emitted ABI
    /// resources; resident claims resolve against the extracted step's declaration resources.
    /// This set does not itself declare an update alias.
    pub persistent_buffers: BTreeSet<(MirFunctionId, MirLocalId, TrainingLeafPath)>,
    /// Parameter-to-update links for in-place optimizer state.
    /// Supply valid function/parameter positions and full result slots; unresolved parameter
    /// positions are skipped, not reported as a dedicated build error. Conflicting parameter
    /// or update-slot claims are refused. These links do not themselves select functions.
    /// Paths name selected record leaves and resolve against projected tensor resources.
    /// An unresolved leaf is refused by name after emission. Empty paths retain whole-tensor
    /// aliases.
    pub trainable: Vec<DeviceTrainableParam>,
    /// Companion-result-to-step-input links, also selecting end-of-run gradient observations.
    /// Missing whole-tensor producer-buffer mappings do not cause a dedicated lookup error; the
    /// input then falls through to ordinary buffer unification. Conflicting consumer keys are
    /// refused. A record leaf path resolves against the projected tensor resource of the
    /// named step input and its registered producer buffer; an unresolved leaf is refused by
    /// name after emission rather than falling through to unification.
    pub gradients: Vec<DeviceGradientLink>,
    /// Per-step source inputs: step-function parameters the entry loop re-supplies each step
    /// (each carried fold element). A flattened class source marks each read-only tensor-field
    /// input. Unresolved parameter positions are skipped by the translator, not reported. These
    /// rows do not select functions, do not join the persistent buffers, and take no update alias.
    pub sources: Vec<DeviceStepSource>,
    /// The original MIR range setup determines the count of a carried fold.
    pub range: Option<radix_mir::validate::MirCarriedRange>,
    /// Counts of extracted resident steps, scoped to their enclosing MIR functions.
    pub resident_bounds: Vec<super::DeviceResidentBound>,
    /// Bounded history is state, not a source binding or an observation request.
    pub traces: Vec<DeviceCarriedTrace>,
    /// Record selections requiring strict resolution of every linked leaf.
    pub record_selections: Vec<RecordSelection>,
}

/// A bounded history leaf in the incoming and replacement state of a range fold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceCarriedTrace {
    pub state: MirLocalId,
    pub path: TrainingLeafPath,
}

/// A per-step source input of a training or resident step: a parameter whose value the entry
/// loop re-supplies each step (each carried fold element), never a persistent parameter or a
/// linked gradient. The constructor allocates its buffer with per-step lifetime so the exported
/// image never claims step-0 source data resident for every step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceStepSource {
    /// The step function consuming the source.
    pub step_function: MirFunctionId,
    /// Zero-based parameter position in the original step signature.
    pub source_position: u32,
    /// The step function's local for that parameter, resolved by the translator from the
    /// function's signature. For a flattened class parameter, its live read-only tensor-field
    /// inputs are per-step sources; no aggregate record buffer is allocated.
    pub source_local: MirLocalId,
}

/// An optimizer parameter whose declared update result should reuse its input buffer.
///
/// The input and output must have compatible element types and extents; explicit aliases bypass
/// compatibility-based buffer lookup, with consistency checked during final program validation.
/// The constructor resolves the parameter to a local and recognizes updates only through the
/// first block's returned aggregate. For full result positions to remain meaningful, its fields
/// must be bare local operands: the recognizer omits temps, constants, and projected places.
/// Missing or unrecognized links are not inferred from the function's arithmetic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceTrainableParam {
    /// The optimizer-step function that updates the parameter.
    pub step_function: MirFunctionId,
    /// Zero-based parameter position in the original step function's signature.
    pub param_position: u32,
    /// Zero-based field of the step function's full result tuple carrying the update.
    pub update_output: u32,
    /// Selected record leaf this parameter updates (outer-to-inner field labels); an empty
    /// path is the ordinary whole-tensor parameter. Record leaves resolve against projected
    /// tensor resources of the parameter and its update output; unresolved leaves are refused.
    pub param_path: TrainingLeafPath,
    /// Field path within the original update result slot.
    pub update_path: TrainingLeafPath,
    /// Record selection requiring this update, if any.
    pub selected_by: Option<RecordSelection>,
    /// Original parameter position and field path on the companion reading this leaf.
    pub companion_input: Option<(u32, TrainingLeafPath)>,
}

/// An explicit device-to-device gradient edge from a companion result to an optimizer input.
///
/// Positions name the original signatures. The companion's result buffer must already be
/// registered when the consumer is built; the link neither selects the companion function nor
/// synthesizes a missing gradient.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceGradientLink {
    /// The optimizer-step function that consumes the gradient.
    pub step_function: MirFunctionId,
    /// Zero-based parameter position of the gradient in the original step signature.
    pub gradient_position: u32,
    /// Source definition identity of the generated companion, not a MIR function ID.
    pub companion: DefId,
    /// Zero-based field of the companion's full result tuple carrying this gradient.
    pub gradient_slot: u32,
    /// Selected record leaf whose gradient flows on this edge (outer-to-inner field labels);
    /// an empty path is the ordinary whole-tensor gradient. A record leaf resolves against
    /// the projected tensor resource of the step input and its registered producer buffer;
    /// unresolved leaves are refused by name.
    pub producer_path: TrainingLeafPath,
    /// Field path within the original consuming parameter.
    pub consumer_path: TrainingLeafPath,
}

/// The direct function a call edge names, when it names one: a `Function`
/// callee carries the id; a function-constant `Value` callee is the same
/// physical edge. Used by the host-launch scan, never by entry admission
/// policy itself.
fn direct_callee_function_id(callee: &MirCallee) -> Option<MirFunctionId> {
    match callee {
        MirCallee::Function(id)
        | MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => Some(*id),
        MirCallee::Value(_) | MirCallee::Closure(_) | MirCallee::Definition { .. } => None,
    }
}

/// Output identities from a decomposed companion. Flattened record resources are
/// keyed by their actual source local and field, not their physical binding index.
#[derive(Default)]
struct SubchainOutputBuffers {
    positions: BTreeMap<(usize, u32), (BufferId, Option<MirLocalId>)>,
    flattened_groups: BTreeSet<usize>,
    leaves: BTreeMap<(usize, MirLocalId, TrainingLeafPath), Option<BufferId>>,
}

impl SubchainOutputBuffers {
    fn record(
        &mut self,
        index: usize,
        position: u32,
        resource: &MirKernelResource,
        buffer: BufferId,
    ) {
        let leaf = resource_leaf_path(resource);
        if leaf.0.is_empty() {
            self.positions
                .insert((index, position), (buffer, resource.source_local));
        } else {
            self.flattened_groups.insert(index);
            let Some(local) = resource.source_local else {
                return;
            };
            self.leaves
                .entry((index, local, leaf))
                .and_modify(|previous| {
                    if *previous != Some(buffer) {
                        *previous = None;
                    }
                })
                .or_insert(Some(buffer));
        }
    }

    fn tensor_for(&self, index: usize, position: u32, local: MirLocalId) -> Option<BufferId> {
        // Flattened fields consume physical output positions without consuming a
        // source tuple slot. Once present, the positional ABI index cannot be
        // used to identify a whole tensor; only its own source local can.
        if self.flattened_groups.contains(&index) {
            let mut matches = self
                .positions
                .iter()
                .filter_map(|((group, _), (buffer, origin))| {
                    (*group == index && *origin == Some(local)).then_some(*buffer)
                });
            let first = matches.next()?;
            return matches.next().is_none().then_some(first);
        }
        self.positions
            .get(&(index, position))
            .map(|(buffer, _)| *buffer)
    }

    fn leaves_for(
        &self,
        decomposition: &crate::kernel_decomposition::KernelDecomposition,
        local: MirLocalId,
    ) -> Vec<(TrainingLeafPath, BufferId)> {
        let mut leaves: BTreeMap<TrainingLeafPath, Option<BufferId>> = BTreeMap::new();
        for ((index, origin, leaf), buffer) in &self.leaves {
            if *origin != local {
                continue;
            }
            // An output not exposed by the decomposition still writes the local; it
            // prevents proving which generation reaches the result.
            let exposed = decomposition
                .subchains
                .get(*index)
                .is_some_and(|chain| chain.outputs.contains(&local));
            leaves
                .entry(leaf.clone())
                // Two writers, even to the same buffer, do not prove the generation.
                .and_modify(|previous| *previous = None)
                .or_insert(if exposed { *buffer } else { None });
        }
        // Distinct record leaves must not silently collapse onto one output buffer.
        let mut uses = BTreeMap::<BufferId, usize>::new();
        for buffer in leaves.values().flatten() {
            *uses.entry(*buffer).or_default() += 1;
        }
        leaves
            .into_iter()
            .filter_map(|(leaf, buffer)| {
                let buffer = buffer?;
                (uses[&buffer] == 1).then_some((leaf, buffer))
            })
            .collect()
    }
}

/// The selected record leaf a kernel resource names: its flattened field label, or an empty
/// path for a whole-tensor slot. Nested record emission supplies the full logical path
/// separately through `projected_inputs` and `projected_outputs`.
fn resource_leaf_path(resource: &MirKernelResource) -> TrainingLeafPath {
    resource
        .source_field()
        .map(|field| TrainingLeafPath(vec![field]))
        .unwrap_or_default()
}

/// Entry admission for a compute-stage candidate, using explicit device metadata.
///
/// Missing metadata fails closed. Inferred entries require `Kernel` role without a visibility
/// check. Other ordinary rows require a public kernel entry role, so source identity or compute
/// stage alone cannot promote a private helper. A private synthetic kernel closure instead uses
/// membership in the host-call set regardless of its metadata role. The caller has already
/// restricted candidates to functions whose MIR shader stage is compute; this predicate does not
/// cross-check the metadata row's own stage.
fn admits_device_entry(
    function: &MirFunction,
    metadata: &MirDeviceFunctionMetadataMap,
    host_launched: &BTreeSet<MirFunctionId>,
) -> bool {
    let Some(row) = metadata.get(&function.id) else {
        return false;
    };
    if row.origin == MirFunctionOrigin::InferredKernelEntry {
        return row.role == radix_mir::MirDeviceRole::Kernel;
    }
    if row.origin == MirFunctionOrigin::SyntheticKernelClosure
        && row.visibility == MirFunctionVisibility::Private
    {
        return host_launched.contains(&function.id);
    }
    row.entry_role() == Some(radix_mir::MirDeviceRole::Kernel)
}

/// Derive a target-neutral program and its semantic sidecar.
///
/// `validated` supplies the program and type/layout context; `interner`, `companions`, and
/// `device_function_metadata` must describe that same MIR snapshot. A compute function normally
/// needs a metadata row admitting a public kernel entry. An `InferredKernelEntry` instead needs
/// only `Kernel` role, regardless of visibility. A private synthetic kernel closure instead
/// needs a direct `Call` from a function without a shader stage; this admission scan does not
/// count `TryCall`, closure callees, or definition callees. Device-resident companion relations
/// and `training.device_function_ids` add functions independently of that entry gate.
///
/// Static-shape folding runs on a private copy of the complete selected set before ABI or plan
/// derivation. Whole-function planning is preferred; failed ABI/recipe planning can fall back to
/// recipe decomposition. Kernels are built in compute declaration order, then unseen companions
/// in relation order, then unseen training selections in caller order. Training consumers must
/// follow their gradient producers in that construction order.
///
/// Buffer unification uses source-local identities, explicit training aliases, and host storage-use
/// sets. Equal host sets are not reaching-definition or runtime-allocation equivalence; names are
/// decoration only and never join two buffers. Launches are then ordered by retained value
/// dependencies and unopposed host call-order constraints. Persistent and loop-carried edges do not
/// order a single iteration. Results identify observation-eligible written buffers and their cadence; the semantic
/// sidecar records matching observations, write generations, and relations.
///
/// Every nonempty result passes [`DeviceProgram::validate_with_semantics`]. Buffer and launch IDs
/// are local to that result, buffer content versions reflect shape, and semantic generations count logical
/// writes separately. One launch row is created per kernel build, even when host MIR calls a
/// function repeatedly; several child kernels may retain the same MIR function ID. Every library
/// operation is `Generated` and every launch resource uses `DeviceHandle` storage. With no
/// selected functions, returns an empty program and only checked resident declarations, if any,
/// without running the launch validator.
/// No target capability or device-effect legality check is performed here.
///
/// `lifetime` is copied unchanged. Ordinary training policy follows ordinary training facts,
/// not the lifetime; declaration-only resident facts do not change the launch policy and require
/// `DeviceProgramLifetime::RepeatingStep`.
/// Inputs are not mutated, and construction emits no diagnostics, files, or device work.
///
/// # Errors
/// Returns the first [`DeviceProgramBuildError`] from shape folding, ABI/plan/decomposition
/// derivation, companion lookup, role conversion, shape/projection reconciliation, launch
/// ordering, or program-plus-semantics validation. A missing device-resident companion is an
/// error even if its primal was not selected. Provisional whole-function ABI/recipe errors can
/// be replaced by a decomposition error; this is not a diagnostic accumulator. No partial output
/// is returned.
///
/// # Panics
/// Panics if an appended training function ID is absent from the MIR, or an internal resource
/// references an unregistered buffer. Callers must provide a matching interner and type context;
/// the validated token does not validate these separately supplied facts.
pub fn build_device_program(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &MirCompanionMap,
    training: Option<&DeviceTrainingFacts>,
    lifetime: DeviceProgramLifetime,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
) -> Result<(DeviceProgram, DeviceSemantics), DeviceProgramBuildError> {
    build_device_program_with_options(
        validated,
        interner,
        companions,
        training,
        lifetime,
        device_function_metadata,
        &DeviceProgramBuildOptions::default(),
    )
}

/// How a product's resident transposed right operand is planned. The two spellings of that
/// operand are an ordinary resident transpose (`radix_mir::resident_transpose`) and a rank-2
/// `[1, 0]` permute swap; the policy covers both so a suppressed fold cannot return through the
/// other spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResidentTransposePolicy {
    /// Fold either spelling into the product launch (`MatMulPlan::right_transposed`), with no
    /// transpose recipe and no temporary.
    Fold,
    /// Fold only a rank-2 `[1, 0]` permute swap; an ordinary resident transpose stays its own
    /// recipe writing a temporary the product reads.
    #[default]
    PermuteSwapOnly,
    /// Test control: keep both spellings materialized as a transpose recipe writing a temporary.
    Materialized,
}

impl ResidentTransposePolicy {
    /// Whether an ordinary resident transpose leaves the recipe census.
    #[must_use]
    pub fn folds(self) -> bool {
        self == Self::Fold
    }

    /// Whether a rank-2 `[1, 0]` permute swap is still recognized as a resident right operand.
    #[must_use]
    pub fn recognizes_permute_swap(self) -> bool {
        self != Self::Materialized
    }
}

/// Target launch geometry and binding bounds for folding independent GEMVs
/// into one shared-input launch: the sum of per-output workgroups at
/// `rows_per_group` must fit within `max_grid` (the target's X grid limit),
/// and the fused storage-buffer binding count (`1 + 2 * outputs`) must fit
/// within `max_storage_buffers`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedInputGemvGridLimit {
    /// Output rows folded per workgroup (`GROUP_LANES / target.subgroup_width`).
    pub rows_per_group: u32,
    /// Maximum X-axis workgroups the target can launch (`target.max_grid[0]`).
    pub max_grid: u64,
    /// Maximum storage-buffer bindings one fused launch may carry.
    pub max_storage_buffers: usize,
}

impl SharedInputGemvGridLimit {
    /// Derive the shared-input GEMV launch and binding limits from a KIR
    /// [`radix_kir::Target`], or `None` when the target cannot host a GEMV
    /// workgroup.
    #[must_use]
    pub const fn for_target(target: &radix_kir::Target) -> Option<Self> {
        let Some(rows_per_group) = crate::gemv::rows_per_group(target) else {
            return None;
        };
        Some(Self {
            rows_per_group,
            max_grid: target.max_grid[0],
            max_storage_buffers: crate::gemv::max_storage_buffers(target),
        })
    }

    /// Whether the fused plan's workgroup count and storage-buffer bindings fit
    /// `self`.
    #[must_use]
    pub fn admits(self, plan: &radix_mir::shared_gemv::SharedInputGemvPlan) -> bool {
        let bindings = plan
            .products
            .len()
            .checked_mul(2)
            .and_then(|n| n.checked_add(1));
        self.rows_per_group > 0
            && bindings.is_some_and(|count| count <= self.max_storage_buffers)
            && plan
                .tiles_for_rows(u64::from(self.rows_per_group))
                .is_some_and(|tiles| tiles <= self.max_grid)
    }
}

/// Optional plans a target explicitly supports. Portable construction keeps recipe decomposition.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeviceProgramBuildOptions {
    /// Fuse independent dense GEMVs sharing a vector into one launch spanning
    /// all outputs. Supported by Metal, whole-call CPU, NVPTX, AMDGCN, and WGSL.
    pub shared_input_gemv: bool,
    /// Optional target grid bound for [`Self::shared_input_gemv`]: when present,
    /// a shared-input plan whose total workgroups exceed the target's X grid
    /// limit refuses the fold and keeps recipe decomposition.
    pub shared_input_gemv_grid_limit: Option<SharedInputGemvGridLimit>,
    /// Fold a product over a resident transposed view of a kernel parameter
    /// (`radix_mir::resident_transpose`) into one launch carrying `MatMulPlan::right_transposed`,
    /// with no transpose launch and no temporary. Without it the transpose is its own recipe
    /// writing a temporary the product reads. Only for a target whose matmul emitter and
    /// dispatcher honor `right_transposed`: today the unspanned MSL and NVVM images.
    pub resident_transposes: ResidentTransposePolicy,
    /// Give a matrix product or a row operation (softmax, causal softmax, RMS norm, layer norm) a
    /// group of its own: the epilogue after it, and the computation before it, become separate
    /// elementwise kernels connected through the buffer the recipe reads or writes
    /// ([`crate::kernel_decomposition::decompose_kernel_function_split`]). The additive-mask prefix
    /// of masked softmax stays fused into its row recipe. Without it the fused body is one kernel
    /// carrying the recipe's plan. Only for a target whose launch owns the bare recipes (the KIR
    /// product and row recipes).
    pub split_recipes: bool,
    /// Whether a single-use pointwise producer on a companion's result path shares its
    /// consumer's stage ([`crate::pointwise_fusion`]). `ForceMaterialized` is a test control:
    /// the consumer opens a group of its own and reads the producer's published buffer.
    pub pointwise_fusion: crate::pointwise_fusion::PointwiseFusionPolicy,
}

impl DeviceProgramBuildOptions {
    /// Whether `self` admits folding `plan` into one shared-input GEMV launch.
    #[must_use]
    pub fn allows_shared_input_gemv(
        &self,
        plan: &radix_mir::shared_gemv::SharedInputGemvPlan,
    ) -> bool {
        self.shared_input_gemv
            // The GEMV builder requires a distinct buffer for each weight binding.
            && plan.products.iter().enumerate().all(|(i, product)| {
                plan.products[..i].iter().all(|other| other.weight != product.weight)
            })
            && self
                .shared_input_gemv_grid_limit
                .is_none_or(|limit| limit.admits(plan))
    }
}

/// Construct with target-admitted optional plans; all validation laws of `build_device_program` apply.
///
/// # Errors
/// Returns the same structured construction failures as `build_device_program`.
///
/// # Panics
/// Inherits the matching-ID and registered-buffer preconditions of `build_device_program`.
#[allow(clippy::too_many_arguments)]
pub fn build_device_program_with_options(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &MirCompanionMap,
    training: Option<&DeviceTrainingFacts>,
    lifetime: DeviceProgramLifetime,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    options: &DeviceProgramBuildOptions,
) -> Result<(DeviceProgram, DeviceSemantics), DeviceProgramBuildError> {
    build_device_program_with_emissions(
        validated,
        interner,
        companions,
        training,
        lifetime,
        device_function_metadata,
        options,
        None,
    )
    .map(|(program, semantics, _)| (program, semantics))
}

/// Construct the same image while observing each source kernel's construction window.
///
/// The observer is diagnostic only: it runs once per selected function, after all its units
/// have been built. Shared shape folding, wiring, final validation, and backend emission are
/// outside these windows. `None` reads no per-kernel clocks. Partial observations on failure
/// do not describe a successful image.
///
/// # Errors
/// Returns the same structured construction failures as [`build_device_program`].
///
/// # Panics
/// Inherits the preconditions of [`build_device_program`]; an observer may itself panic.
#[allow(clippy::too_many_arguments)]
pub fn build_device_program_with_options_and_observer(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &MirCompanionMap,
    training: Option<&DeviceTrainingFacts>,
    lifetime: DeviceProgramLifetime,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    options: &DeviceProgramBuildOptions,
    observer: Option<&mut dyn FnMut(MirFunctionId, std::time::Duration)>,
) -> Result<(DeviceProgram, DeviceSemantics), DeviceProgramBuildError> {
    build_device_program_with_emissions(
        validated,
        interner,
        companions,
        training,
        lifetime,
        device_function_metadata,
        options,
        observer,
    )
    .map(|(program, semantics, _)| (program, semantics))
}

/// As [`build_device_program_with_options_and_observer`], also returning each kernel's
/// [`KernelEmission`](super::types::KernelEmission): index `i` is the body,
/// signature and subchain types `kernels[i]` was emitted from, so a device
/// lowering reads them instead of re-deriving the decomposition.
///
/// # Errors
/// As [`build_device_program`].
///
/// # Panics
/// As [`build_device_program`]; an observer may itself panic.
#[allow(clippy::too_many_arguments)]
pub fn build_device_program_with_emissions(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &MirCompanionMap,
    training: Option<&DeviceTrainingFacts>,
    lifetime: DeviceProgramLifetime,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    options: &DeviceProgramBuildOptions,
    observer: Option<&mut dyn FnMut(MirFunctionId, std::time::Duration)>,
) -> Result<
    (
        DeviceProgram,
        DeviceSemantics,
        Vec<super::types::KernelEmission>,
    ),
    DeviceProgramBuildError,
> {
    build_device_program_with_scoped_emissions(
        validated,
        interner,
        companions,
        training,
        lifetime,
        device_function_metadata,
        options,
        observer,
        None,
    )
}

/// Construct an image restricted to explicitly reached host entries.
#[allow(clippy::too_many_arguments)]
pub fn build_device_program_with_scoped_emissions(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    companions: &MirCompanionMap,
    training: Option<&DeviceTrainingFacts>,
    lifetime: DeviceProgramLifetime,
    device_function_metadata: &MirDeviceFunctionMetadataMap,
    options: &DeviceProgramBuildOptions,
    mut observer: Option<&mut dyn FnMut(MirFunctionId, std::time::Duration)>,
    reached: Option<&std::collections::HashSet<MirFunctionId>>,
) -> Result<
    (
        DeviceProgram,
        DeviceSemantics,
        Vec<super::types::KernelEmission>,
    ),
    DeviceProgramBuildError,
> {
    let (resident_steps, ordinary_training) = super::resident_step::resolve(
        validated,
        training,
        lifetime,
        device_function_metadata,
        reached,
    )?;
    // Declaration-only facts do not opt ordinary kernels into optimizer scheduling policy.
    let training = if resident_steps.is_empty() {
        training
    } else {
        ordinary_training.as_ref()
    };
    if let Some(training) = training {
        let mut consumers = BTreeMap::new();
        for link in &training.gradients {
            // The selected leaf path joins both endpoints of the key: positions alone are
            // ambiguous for equal-shaped sibling leaves of one record selection, and the
            // empty path preserves the ordinary whole-tensor case.
            let key = (
                link.step_function,
                link.gradient_position,
                link.consumer_path.clone(),
            );
            let producer = (
                link.companion,
                link.gradient_slot,
                link.producer_path.clone(),
            );
            if consumers
                .insert(key.clone(), producer.clone())
                .is_some_and(|old| old != producer)
            {
                return Err(DeviceProgramBuildError::AmbiguousTrainingLink {
                    function: key.0,
                    position: key.1,
                    endpoint: "gradient input",
                });
            }
        }
        let mut parameters = BTreeMap::new();
        let mut updates = BTreeMap::new();
        let mut reads = BTreeMap::new();
        for param in &training.trainable {
            let input = (
                param.step_function,
                param.param_position,
                param.param_path.clone(),
            );
            let output = (
                param.step_function,
                param.update_output,
                param.update_path.clone(),
            );
            if let Some(selection) = param.selected_by
                && let Some((position, path)) = &param.companion_input
                && reads
                    .insert(
                        (selection.companion.0, *position, path.clone()),
                        input.clone(),
                    )
                    .is_some_and(|old| old != input)
            {
                return Err(DeviceProgramBuildError::AmbiguousTrainingLink {
                    function: input.0,
                    position: *position,
                    endpoint: "persistent input",
                });
            }
            if parameters
                .insert(input.clone(), output.clone())
                .is_some_and(|old| old != output)
            {
                return Err(DeviceProgramBuildError::AmbiguousTrainingLink {
                    function: input.0,
                    position: input.1,
                    endpoint: "parameter input",
                });
            }
            if updates
                .insert(output.clone(), input.clone())
                .is_some_and(|old| old != input)
            {
                return Err(DeviceProgramBuildError::AmbiguousTrainingLink {
                    function: output.0,
                    position: output.1,
                    endpoint: "update output",
                });
            }
        }
    }
    let program = validated.program();
    if let Some(training) = training {
        for param in &training.trainable {
            if (!param.param_path.0.is_empty() || !param.update_path.0.is_empty())
                && !program.functions.iter().any(|function| {
                    function.id == param.step_function
                        && function.params.get(param.param_position as usize).is_some()
                })
            {
                return Err(DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    function: param.step_function,
                    endpoint: "parameter input",
                });
            }
        }
    }
    // Host-launched synthetic closures: the physical launch fact is a
    // remaining direct call edge from a host-side (non-device-stage) caller.
    // Device-caller references belong to composition, not to a launch row.
    let host_launched: BTreeSet<MirFunctionId> = program
        .functions
        .iter()
        .filter(|caller| {
            caller.shader_stage.is_none() && reached.is_none_or(|ids| ids.contains(&caller.id))
        })
        .flat_map(|caller| {
            caller.blocks.iter().flat_map(|block| {
                block
                    .statements
                    .iter()
                    .filter_map(|statement| match &statement.kind {
                        MirStatementKind::Call { callee, .. } => direct_callee_function_id(callee),
                        _ => None,
                    })
            })
        })
        .collect();
    let mut selected_ids: BTreeSet<MirFunctionId> = program
        .functions
        .iter()
        .filter(|function| function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute))
        .filter(|function| admits_device_entry(function, device_function_metadata, &host_launched))
        .map(|function| function.id)
        .collect();

    let mut companion_ids = Vec::new();
    for entry in companions.iter().filter(|entry| entry.device_resident) {
        let Some(function) = program
            .functions
            .iter()
            .find(|function| function.source == Some(entry.companion))
        else {
            return Err(DeviceProgramBuildError::MissingCompanion {
                primal: entry.primal.0,
                companion: entry.companion.0,
            });
        };
        selected_ids.insert(function.id);
        companion_ids.push(function.id);
    }
    if let Some(training) = training {
        selected_ids.extend(training.device_function_ids.iter().copied());
    }

    if let Some(step) = resident_steps
        .iter()
        .find(|step| selected_ids.contains(&step.marker().function))
    {
        return Err(DeviceProgramBuildError::UnresolvedResidentStep {
            function: step.marker().function,
            issue: "resident_step_physical_selection",
        });
    }

    // This is the single fold site owned by the constructor.  All downstream
    // signature, plan, and launch derivation consumes this returned token.
    let folded = fold_validated_device_program(validated, &selected_ids)
        .map_err(DeviceProgramBuildError::ShapeFold)?;
    let folded_program = folded.program();

    let record_step = |id| {
        training.is_some_and(|facts| {
            facts
                .trainable
                .iter()
                .any(|row| row.step_function == id && row.selected_by.is_some())
        })
    };
    let mut ordered_ids: Vec<MirFunctionId> = folded_program
        .functions
        .iter()
        .filter(|function| {
            function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
                && selected_ids.contains(&function.id)
                && !record_step(function.id)
        })
        .map(|function| function.id)
        .collect();
    for &id in &companion_ids {
        if !ordered_ids.contains(&id) {
            ordered_ids.push(id);
        }
    }
    if let Some(training) = training {
        for id in &training.device_function_ids {
            if selected_ids.contains(id) && !ordered_ids.contains(id) {
                ordered_ids.push(*id);
            }
        }
    }

    // Declaration-only steps do not need any emitted kernels. Ordinary persistent claims
    // still require an actual resource, including when no kernel was selected.
    if ordered_ids.is_empty() {
        if let Some((function, ..)) = training.and_then(|facts| facts.persistent_buffers.first()) {
            return Err(DeviceProgramBuildError::UnsupportedTrainingLeaf {
                function: *function,
                endpoint: "persistent input",
            });
        }
        return Ok((
            DeviceProgram::new(lifetime),
            DeviceSemantics {
                resident_steps,
                ..DeviceSemantics::default()
            },
            Vec::new(),
        ));
    }

    // Observation selection distinguishes compute-stage functions from companions by ID,
    // not by output shape. Training selections with a compute stage also belong to this set;
    // ordinary non-compute optimizer functions do not.
    let forward_ids: BTreeSet<MirFunctionId> = folded_program
        .functions
        .iter()
        .filter(|function| {
            function.shader_stage == Some(radix_mir::MirKernelShaderStage::Compute)
                && selected_ids.contains(&function.id)
                && !companion_ids.contains(&function.id)
        })
        .map(|function| function.id)
        .collect();

    // (step function, param local, selected leaf path) → update output slot for the
    // trainable params of the training loop — resolved once from the folded program so
    // the per-slot aliasing can key on locals and leaves.
    let mut param_updates: BTreeMap<
        (MirFunctionId, MirLocalId, TrainingLeafPath),
        (u32, TrainingLeafPath),
    > = BTreeMap::new();
    if let Some(training) = training {
        for param in &training.trainable {
            if let Some(function) = folded_program
                .functions
                .iter()
                .find(|function| function.id == param.step_function)
                && let Some(param_local) = function
                    .params
                    .get(param.param_position as usize)
                    .map(|param| param.local)
            {
                param_updates.insert(
                    (param.step_function, param_local, param.param_path.clone()),
                    (param.update_output, param.update_path.clone()),
                );
            }
        }
    }
    // Host calls must be read from the original program: shape folding concerns device
    // bodies, whereas host backing identity is the evidence for ordinary cross-kernel joins.
    let wiring = collect_host_wiring(program, &selected_ids);
    // Constant-argument specialization reads the original program's call edges too: a
    // selected kernel whose scalar by-value parameters receive one identical literal at
    // every host call site has its emission body rewritten to read the literals, so the
    // lane lowering folds the parameter dispatch away (see `constant_args`). Generated
    // companions and training device functions stay out: their bodies are compiler
    // plumbing whose record projection, subchain decomposition and per-step ABI the
    // substitution must not perturb; a literal seed gradient stays a parameter there.
    let mut constant_params = super::constant_args::constant_argument_specializations(
        program,
        &selected_ids,
        folded.validation(),
    );
    {
        let mut generated = BTreeSet::new();
        for entry in companions.iter() {
            if let Some(function) = program
                .functions
                .iter()
                .find(|function| function.source == Some(entry.companion))
            {
                generated.insert(function.id);
            }
        }
        if let Some(training) = training {
            generated.extend(training.device_function_ids.iter().copied());
        }
        constant_params.retain(|function, _| !generated.contains(function));
    }
    let mut builder = KernelBuilder::new(
        interner,
        folded_program,
        device_function_metadata,
        folded.validation(),
        companions,
        training,
        param_updates,
        wiring,
        constant_params,
    );
    builder.resident_transposes = options.resident_transposes.folds();
    builder.recognizes_permute_swap = options.resident_transposes.recognizes_permute_swap();
    builder.split_recipes = options.split_recipes;
    builder.pointwise_fusion = options.pointwise_fusion;
    for function_id in &ordered_ids {
        let function = folded
            .function_by_id(*function_id)
            .expect("selected function ids came from the validated MIR");
        let started = observer.as_ref().map(|_| std::time::Instant::now());
        builder.build_function(function, *options)?;
        if let (Some(observer), Some(started)) = (observer.as_mut(), started) {
            observer(*function_id, started.elapsed());
        }
    }

    if training.is_some() {
        builder.check_leaf_resolution()?;
        builder.check_persistent_reads()?;
    }

    // A known result slot sharing host storage with any parameter slot is treated as consumed.
    // This includes chained calls and self-updates across host iterations even when strict set
    // equality cannot join their buffers. The overlap test does not establish call order or which
    // write a read observes; it is used only to avoid automatic observation-point readback for
    // re-fed storage. Explicit host reads remain the consumer's responsibility.
    for buffer in &mut builder.buffers {
        if buffer.written
            && !buffer.consumed
            && buffer
                .host_slot
                .is_some_and(|slot| builder.wiring.result_value_feeds_a_param(slot))
        {
            buffer.consumed = true;
        }
    }

    // Training observation selection uses the last-built member of `forward_ids` and its
    // first write/read-write storage slot in binding order. The intended loss must occupy
    // that position; no scalar-shape or buffer-name heuristic identifies it. No matching
    // build or slot leaves the per-step observation absent.
    let per_step_observation: Option<BufferId> = training
        .is_some_and(|facts| facts.range.is_none())
        .then(|| {
            builder
                .builds
                .iter()
                .rev()
                .find(|build| forward_ids.contains(&build.function))
                .and_then(|build| {
                    build
                        .resources
                        .iter()
                        .find(|resource| {
                            matches!(
                                resource.access,
                                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                            )
                        })
                        .map(|resource| resource.buffer_id)
                })
        })
        .flatten();

    // Only gradients named by training links are eligible for end-of-run observation.
    // Other companion gradients remain scratch even if no optimizer consumes them.
    let train_step_gradients: BTreeSet<BufferId> = training
        .map(|training| {
            training
                .gradients
                .iter()
                .filter_map(|link| {
                    builder
                        .gradient_buffers
                        .get(&(
                            link.companion.0,
                            link.gradient_slot,
                            link.producer_path.clone(),
                        ))
                        .copied()
                })
                .collect()
        })
        .unwrap_or_default();

    let mut loop_launches = if training.is_none() && companion_ids.is_empty() {
        builder.bind_loop_launches()
    } else {
        Vec::new()
    };
    let versions = assign_resource_versions(
        builder
            .builds
            .iter_mut()
            .flat_map(|build| &mut build.resources)
            .chain(
                loop_launches
                    .iter_mut()
                    .flat_map(|launch| &mut launch.resources),
            ),
    )?;

    // Pass 2: materialize declarations with the merged identity facts, then append any
    // additional call sites. The ordering pass preserves launch IDs.
    let training_program = training.is_some();
    let materialize = |resource: &ResourceBuild| {
        let buffer = builder
            .buffers
            .iter()
            .find(|buffer| buffer.id == resource.buffer_id)
            .expect("every resource buffer was registered");
        DeviceResource {
            buffer: BufferIdentity {
                id: buffer.id,
                name: buffer.name.as_str().to_owned(),
                role: buffer.role,
                storage: MirTensorStorageLayout::DeviceHandle,
                lifetime: unified_lifetime(buffer, training_program, per_step_observation),
            },
            version: versions[&resource.buffer_id][(resource.version - 1) as usize].clone(),
            binding: Binding {
                group: resource.group,
                binding: resource.binding,
            },
            access: resource.access,
        }
    };
    let mut device_program = DeviceProgram::new(lifetime);
    for build in &builder.builds {
        let kernel_index = device_program.kernels.len();
        device_program.kernels.push(KernelUnit {
            function: build.function,
            entry: build.entry.clone(),
            library_operation: build.library_operation,
            plan: build.plan.clone(),
            resources: build.resources.iter().map(&materialize).collect(),
            launch: build.launch,
        });
        device_program.launches.push(LaunchUnit {
            id: LaunchId(u32::try_from(kernel_index + 1).unwrap_or(u32::MAX)),
            kernel_index,
        });
    }
    loop_occurrences::attach_launches(&mut device_program, loop_launches, &materialize);

    // Persistent inputs carry state between iterations. Their write-to-read edges must not
    // constrain this iteration; the ordering pass also accounts for host call order and
    // excludes host loop carries and writes that follow an initial read.
    let param_buffer_ids: Vec<BufferId> = builder
        .buffers
        .iter()
        .filter(|buffer| buffer.param)
        .map(|buffer| buffer.id)
        .collect();
    device_program.launches =
        dependency_ordered_launches(&device_program, &param_buffer_ids, &builder.wiring).map_err(
            |cycle| DeviceProgramBuildError::LaunchOrder {
                witness: Box::new(cycle_witness(
                    validated,
                    interner,
                    &device_program,
                    &builder.wiring,
                    &cycle,
                )),
            },
        )?;

    // Cadence follows the selected training observation and gradient links, not the size or
    // spelling of a buffer. Ordinary programs expose only observation-point finals.
    device_program.results = declared_result_rows(
        &device_program,
        &builder.buffers,
        training_program,
        per_step_observation,
        &train_step_gradients,
    );

    // Couple every result to an explicit observation before validation. Returning either half
    // alone as authoritative would lose the checks linking readback, versions, and producers.
    let mut semantics = semantic_facts(
        &device_program,
        &builder.buffers,
        companions,
        &param_buffer_ids,
        &builder.wiring,
    );
    semantics.resident_steps = resident_steps;
    semantics.observations = device_program
        .results
        .iter()
        .map(|result| ObservationFact {
            buffer: result.buffer.id,
            version: result.version.version,
            at_launch: result.produced_by,
        })
        .collect();

    device_program
        .validate_with_semantics(&semantics)
        .map_err(|error| match error {
            // The validator's own cycle rejection and the launch-ordering
            // failure are one user-facing fact: fold the typed edge into the
            // same witness so both paths name the buffer and the two calls.
            DeviceProgramError::DependencyCycle { edge } => DeviceProgramBuildError::LaunchOrder {
                witness: Box::new(cycle_witness(
                    validated,
                    interner,
                    &device_program,
                    &builder.wiring,
                    &OrderCycle {
                        launches: vec![edge.producer, edge.consumer],
                        flow_edge: Some(super::DataFlowPair {
                            buffer: edge.buffer,
                            version: edge.version,
                            producer: edge.producer,
                            consumer: edge.consumer,
                        }),
                    },
                )),
            },
            other => DeviceProgramBuildError::Program(other),
        })?;

    let emissions = builder
        .builds
        .iter()
        .map(|build| build.emission.clone())
        .collect();
    Ok((device_program, semantics, emissions))
}

// ---------------------------------------------------------------------------
// Per-kernel construction (whole-function path + decomposition fallback)
// ---------------------------------------------------------------------------

type ParameterEndpoint = (MirFunctionId, MirLocalId, TrainingLeafPath);

/// Construction state shared across all selected functions, not reset between decompositions.
/// This persistence lets later training consumers find already-registered gradient producers and
/// lets source-local, name-policy, and host-storage joins reuse buffers from earlier builds.
struct KernelBuilder<'a> {
    /// Symbol namespace for original function, parameter, and local names.
    interner: &'a Interner,
    /// The folded program: the scope kernel entry names are unique within.
    program: &'a radix_mir::MirProgram,
    /// Explicit device facts indexed by concrete MIR function identity.
    device_function_metadata: &'a MirDeviceFunctionMetadataMap,
    /// Type/layout context accompanying the folded program; decomposition uses a temporary type
    /// table extension for synthetic tuple signatures rather than changing this context.
    validation: &'a radix_mir::MirValidationContext<'a>,
    /// `(function, local, leaf path)` origins that persist across repeating steps; the leaf
    /// path names the selected record leaf (empty for a whole-tensor parameter).
    persistent_locals: BTreeSet<(MirFunctionId, MirLocalId, TrainingLeafPath)>,
    projected_inputs: BTreeMap<MirLocalId, InputEndpoint>,
    persistent_readers: BTreeMap<ParameterEndpoint, ParameterEndpoint>,
    persistent_bindings: BTreeMap<ParameterEndpoint, BufferId>,
    projected_outputs: BTreeMap<MirLocalId, OutputEndpoint>,
    record_slots: BTreeMap<(u32, u32), RecordSelection>,
    record_parameters: BTreeMap<(MirFunctionId, MirLocalId, TrainingLeafPath), RecordSelection>,
    /// `(step function, parameter local, leaf path)` to full-result update slot.
    /// Lookup of the local has already discarded unresolved caller positions.
    param_updates: BTreeMap<(MirFunctionId, MirLocalId, TrainingLeafPath), (u32, TrainingLeafPath)>,
    /// (step function, param position, leaf path) → (companion `DefId`, gradient slot, leaf
    /// path) for the gradient-flow links.
    gradient_links: BTreeMap<(MirFunctionId, u32, TrainingLeafPath), (u32, u32, TrainingLeafPath)>,
    /// Every selected-input gradient slot of a device-resident companion.
    companion_gradient_slots: BTreeMap<u32, BTreeSet<u32>>,
    /// Per-step source input origins from the training facts: step-function params the entry
    /// loop re-supplies each step. Marking a buffer as a source gives it per-step lifetime.
    source_locals: BTreeSet<(MirFunctionId, MirLocalId)>,
    /// Companion gradient buffers registered so far, keyed by source `DefId`, full-result
    /// tuple slot, and selected leaf path (empty for a whole-tensor gradient slot). Consumers
    /// built too early have no explicit alias to consult.
    gradient_buffers: BTreeMap<(u32, u32, TrainingLeafPath), BufferId>,
    /// Nonempty gradient-leaf endpoints expected to resolve during emission, keyed like the
    /// gradient links that supplied them.
    expected_gradient_leaves: BTreeSet<(MirFunctionId, u32, TrainingLeafPath)>,
    /// Nonempty parameter-input leaf endpoints expected to resolve, keyed by the folded
    /// program's parameter local and leaf.
    expected_param_leaves: BTreeSet<(MirFunctionId, MirLocalId, TrainingLeafPath)>,
    /// Persistent-buffer endpoints expected to resolve during emission.
    expected_persistent_leaves: BTreeSet<(MirFunctionId, MirLocalId, TrainingLeafPath)>,
    /// Gradient-leaf endpoints an emitted consumer input actually matched, with its
    /// registered producer buffer.
    resolved_gradient_leaves: BTreeSet<(MirFunctionId, u32, TrainingLeafPath)>,
    /// Parameter-input leaf endpoints an emitted flattened field resource actually matched.
    resolved_param_leaves: BTreeSet<(MirFunctionId, MirLocalId, TrainingLeafPath)>,
    /// Update-output leaf endpoints whose parameter alias was actually applied.
    resolved_update_leaves: BTreeSet<(MirFunctionId, MirLocalId, TrainingLeafPath)>,
    /// The buffer each kernel `(source local, optional field id)` was first bound to, by whichever
    /// join resolved it. Later slots of the same local/field in the same function join this buffer.
    local_buffers: BTreeMap<(MirFunctionId, MirLocalId, Option<u32>), BufferId>,
    /// Unified identities in first-allocation order, retained when launch order changes.
    buffers: Vec<ProgramBuffer>,
    /// Starts at 1 and saturates at `u32::MAX`; duplicate identities are not reusable capacity.
    next_buffer_id: u32,
    /// Whole-function/child rows in build order; the final launch vector may use another order.
    builds: Vec<KernelBuild>,
    /// The type table of the decomposition being emitted, recorded in each
    /// subchain's emission; `None` on the whole-function path.
    subchain_types: Option<radix_types::TypeTableSnapshot>,
    /// Enable reader-sharing across kernels when training facts or device-resident companions
    /// are present. Within one source function, slots joining the same local identity share a
    /// buffer; across kernels, a strict, equal host-value set may join two readers as well as a
    /// writer and a reader. This switch is independent of program lifetime.
    shared_host_reads: bool,
    /// Host call-site value identity of the selected kernels' slots.
    wiring: HostWiring,
    /// Every built slot carrying a host identity, used to check persistent reads.
    built_slots: Vec<BuiltSlot>,
    /// Fold a resident transpose into its product's launch (`MatMulPlan::right_transposed`);
    /// set only for a consumer whose matmul body reads the right operand out-major.
    resident_transposes: bool,
    /// Whether a rank-2 `[1, 0]` permute swap is recognized as a resident right operand at all
    /// (`ResidentTransposePolicy::recognizes_permute_swap`).
    recognizes_permute_swap: bool,
    /// Give a product or row operation its own group (`DeviceProgramBuildOptions::split_recipes`).
    split_recipes: bool,
    pointwise_fusion: crate::pointwise_fusion::PointwiseFusionPolicy,
    /// Per-kernel constant-argument substitutions: a kernel whose scalar
    /// by-value parameters receive one identical literal at every call site
    /// has its body rewritten to read the literals (see
    /// [`super::constant_args`]). The signature and ABI stay the generic
    /// kernel's; only the body sees the constants.
    constant_params: BTreeMap<MirFunctionId, super::constant_args::ConstantArguments>,
}

impl<'a> KernelBuilder<'a> {
    /// Index caller-supplied aliases and companion gradient slots before any buffer is minted.
    /// Conflicting consumer keys were refused before construction; gradient buffers start empty.
    #[allow(clippy::too_many_arguments)]
    fn new(
        interner: &'a Interner,
        program: &'a radix_mir::MirProgram,
        device_function_metadata: &'a MirDeviceFunctionMetadataMap,
        validation: &'a radix_mir::MirValidationContext<'a>,
        companions: &MirCompanionMap,
        training: Option<&DeviceTrainingFacts>,
        param_updates: BTreeMap<
            (MirFunctionId, MirLocalId, TrainingLeafPath),
            (u32, TrainingLeafPath),
        >,
        wiring: HostWiring,
        constant_params: BTreeMap<MirFunctionId, super::constant_args::ConstantArguments>,
    ) -> Self {
        let mut gradient_links = BTreeMap::new();
        let mut record_slots = BTreeMap::new();
        let mut record_parameters = BTreeMap::new();
        let mut persistent_readers = BTreeMap::new();
        let persistent_locals = training
            .map(|facts| facts.persistent_buffers.clone())
            .unwrap_or_default();
        let source_locals = training
            .map(|facts| {
                facts
                    .sources
                    .iter()
                    .map(|source| (source.step_function, source.source_local))
                    .collect()
            })
            .unwrap_or_default();
        if let Some(training) = training {
            record_slots.extend(
                training
                    .record_selections
                    .iter()
                    .map(|row| ((row.companion.0, row.slot), *row)),
            );
            for link in &training.gradients {
                gradient_links.insert(
                    (
                        link.step_function,
                        link.gradient_position,
                        link.consumer_path.clone(),
                    ),
                    (
                        link.companion.0,
                        link.gradient_slot,
                        link.producer_path.clone(),
                    ),
                );
            }
        }
        // Expected nonempty leaf endpoints: each must resolve against an emitted flattened
        // field resource, or the build refuses it by name after emission.
        let mut expected_gradient_leaves = BTreeSet::new();
        let mut expected_param_leaves = BTreeSet::new();
        let mut expected_persistent_leaves = BTreeSet::new();
        if let Some(training) = training {
            for link in &training.gradients {
                if !link.consumer_path.0.is_empty() || !link.producer_path.0.is_empty() {
                    expected_gradient_leaves.insert((
                        link.step_function,
                        link.gradient_position,
                        link.consumer_path.clone(),
                    ));
                }
            }
            for param in &training.trainable {
                if param.param_path.0.is_empty()
                    && param.update_path.0.is_empty()
                    && param.selected_by.is_none()
                {
                    continue;
                }
                if let Some(local) = program
                    .functions
                    .iter()
                    .find(|function| function.id == param.step_function)
                    .and_then(|function| {
                        function
                            .params
                            .get(param.param_position as usize)
                            .map(|p| p.local)
                    })
                {
                    if let Some(selection) = param.selected_by {
                        record_parameters.insert(
                            (param.step_function, local, param.param_path.clone()),
                            selection,
                        );
                    }
                    if let Some(selection) = param.selected_by
                        && let Some((position, path)) = &param.companion_input
                        && let Some(function) = program
                            .functions
                            .iter()
                            .find(|f| f.source == Some(selection.companion))
                        && let Some(formal) = function.params.get(*position as usize)
                    {
                        let reader = (function.id, formal.local, path.clone());
                        let param = (param.step_function, local, param.param_path.clone());
                        persistent_readers.insert(reader.clone(), param.clone());
                        persistent_readers.insert(param.clone(), param);
                    }
                    expected_param_leaves.insert((
                        param.step_function,
                        local,
                        param.param_path.clone(),
                    ));
                }
            }
            expected_persistent_leaves.extend(training.persistent_buffers.iter().cloned());
        }
        // EVERY selected-input gradient slot of a device-resident companion
        // is a per-step scratch buffer — including a frozen input's gradient.
        let mut companion_gradient_slots: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for entry in companions.iter().filter(|entry| entry.device_resident) {
            for selected in &entry.selected_inputs {
                companion_gradient_slots
                    .entry(entry.companion.0)
                    .or_default()
                    .insert(selected.gradient_slot);
            }
        }
        Self {
            interner,
            program,
            device_function_metadata,
            validation,
            persistent_locals,
            projected_inputs: BTreeMap::new(),
            persistent_readers,
            persistent_bindings: BTreeMap::new(),
            projected_outputs: BTreeMap::new(),
            record_slots,
            record_parameters,
            param_updates,
            gradient_links,
            companion_gradient_slots,
            source_locals,
            gradient_buffers: BTreeMap::new(),
            expected_gradient_leaves,
            expected_param_leaves,
            expected_persistent_leaves,
            resolved_gradient_leaves: BTreeSet::new(),
            resolved_param_leaves: BTreeSet::new(),
            resolved_update_leaves: BTreeSet::new(),
            local_buffers: BTreeMap::new(),
            buffers: Vec::new(),
            next_buffer_id: 1,
            builds: Vec::new(),
            subchain_types: None,
            shared_host_reads: training.is_some()
                || companions.iter().any(|entry| entry.device_resident),
            wiring,
            built_slots: Vec::new(),
            resident_transposes: false,
            recognizes_permute_swap: true,
            split_recipes: false,
            pointwise_fusion: crate::pointwise_fusion::PointwiseFusionPolicy::default(),
            constant_params,
        }
    }

    /// Refuse unresolved aggregate links and persistent buffer claims after emission.
    ///
    /// A leaf resolves only by matching its projected tensor resource: the gradient input
    /// against its registered producer buffer, the parameter input against
    /// its persistent/update claim, and the update output against the alias actually applied.
    /// A row still unresolved after every kernel was built names a leaf with no actual producer
    /// output or consumer input; refusing it keeps an uncovered record slot from silently
    /// losing its link or falling back to ordinary buffer unification.
    ///
    /// # Errors
    /// Returns [`DeviceProgramBuildError::UnsupportedTrainingLeaf`] naming the function and
    /// endpoint of the first unresolved leaf.
    fn check_leaf_resolution(&self) -> Result<(), DeviceProgramBuildError> {
        for (function, position, leaf) in &self.expected_gradient_leaves {
            let selection = self
                .gradient_links
                .get(&(*function, *position, leaf.clone()))
                .and_then(|(companion, slot, _)| {
                    self.record_slots.get(&(*companion, *slot)).copied()
                });
            if !self
                .resolved_gradient_leaves
                .contains(&(*function, *position, leaf.clone()))
            {
                return Err(DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    function: *function,
                    endpoint: "gradient input",
                }
                .for_record(selection));
            }
        }
        for (function, local, leaf) in &self.expected_param_leaves {
            let selection = self
                .record_parameters
                .get(&(*function, *local, leaf.clone()))
                .copied();
            if !self
                .resolved_param_leaves
                .contains(&(*function, *local, leaf.clone()))
            {
                return Err(DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    function: *function,
                    endpoint: "parameter input",
                }
                .for_record(selection));
            }
            if !self
                .resolved_update_leaves
                .contains(&(*function, *local, leaf.clone()))
            {
                return Err(DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    function: *function,
                    endpoint: "update output",
                }
                .for_record(selection));
            }
        }
        for (function, local, leaf) in &self.expected_persistent_leaves {
            if !self
                .resolved_param_leaves
                .contains(&(*function, *local, leaf.clone()))
            {
                return Err(DeviceProgramBuildError::UnsupportedTrainingLeaf {
                    function: *function,
                    endpoint: "persistent input",
                });
            }
        }
        Ok(())
    }

    /// Check that every training-facts persistent parameter read was joined by host evidence.
    ///
    /// Each persistent parameter slot must have known host values. Any other kernel's recorded
    /// slot that shares one of those raw values must resolve to the same buffer. A missing or
    /// uncertain persistent slot has no host evidence the constructor can check.
    fn check_persistent_reads(&self) -> Result<(), DeviceProgramBuildError> {
        for slot in self.built_slots.iter().filter(|slot| slot.persistent) {
            let unjoined = || DeviceProgramBuildError::UnjoinedPersistentRead {
                kernel: slot.kernel,
                position: slot.position,
            };
            let Some((values, uncertain)) = self.wiring.recorded_values(slot.host) else {
                return Err(unjoined());
            };
            if values.is_empty() || uncertain {
                return Err(unjoined());
            }
            for other in &self.built_slots {
                if other.kernel == slot.kernel || other.buffer == slot.buffer {
                    continue;
                }
                let Some((other_values, _)) = self.wiring.recorded_values(other.host) else {
                    continue;
                };
                if other_values.iter().any(|value| values.contains(value)) {
                    return Err(DeviceProgramBuildError::UnjoinedPersistentRead {
                        kernel: other.kernel,
                        position: other.position,
                    });
                }
            }
        }
        Ok(())
    }

    fn build_function(
        &mut self,
        function: &MirFunction,
        options: DeviceProgramBuildOptions,
    ) -> Result<(), DeviceProgramBuildError> {
        let mut outputs = BTreeSet::new();
        let types = self.validation.types.as_table();
        if structural_result(function, types) {
            if let Some(source) = function.source {
                outputs.extend(self.gradient_links.values().filter_map(
                    |(companion, slot, path)| {
                        (*companion == source.0).then_some((*slot, path.clone()))
                    },
                ));
            }
            outputs.extend(
                self.param_updates
                    .iter()
                    .filter_map(|((id, _, _), output)| {
                        (*id == function.id).then_some(output.clone())
                    }),
            );
        }
        let structural_input = function.params.iter().any(|param| {
            matches!(
                types.get(types.peel_access_marker(param.ty.semantic_id()).1),
                Type::Record(_)
            )
        }) && (self
            .gradient_links
            .keys()
            .any(|(id, _, leaf)| *id == function.id && !leaf.0.is_empty())
            || self
                .param_updates
                .keys()
                .any(|(id, _, leaf)| *id == function.id && !leaf.0.is_empty()));
        // A record-carried leaf may be replaced by a direct tensor-return call.
        // Use its real producer even when it has no output tuple or record path.
        let record_update = self
            .record_parameters
            .keys()
            .any(|(id, _, _)| *id == function.id);
        if record_update {
            outputs.extend(
                self.param_updates
                    .iter()
                    .filter_map(|((id, _, _), output)| {
                        (*id == function.id).then_some(output.clone())
                    }),
            );
        }
        if outputs.is_empty() && !structural_input {
            return self.build_emission_function(function, options, self.validation);
        }
        // A function can carry several selections. Attribute a failed logical output to its
        // own gradient slot or to the parameter claiming that exact update endpoint.
        let output_selection = |endpoint: &OutputEndpoint| {
            function
                .source
                .and_then(|source| self.record_slots.get(&(source.0, endpoint.0)).copied())
                .or_else(|| {
                    self.param_updates.iter().find_map(|(param, output)| {
                        (param.0 == function.id && output == endpoint)
                            .then(|| self.record_parameters.get(param).copied())
                            .flatten()
                    })
                })
        };
        let selection = outputs.iter().find_map(output_selection).or_else(|| {
            self.record_parameters
                .iter()
                .find_map(|((id, _, _), selection)| (*id == function.id).then_some(*selection))
        });
        let update_inputs = self
            .param_updates
            .keys()
            .filter_map(|(id, local, path)| (*id == function.id).then_some((*local, path.clone())))
            .collect();
        let projected =
            RecordEmission::project(function, types, self.interner, &outputs, &update_inputs)
                .map_err(|error| {
                    let selection = match error {
                        RecordEmissionError::Body => selection,
                        RecordEmissionError::Output(endpoint) => output_selection(&endpoint),
                    };
                    DeviceProgramBuildError::UnsupportedTrainingLeaf {
                        function: function.id,
                        endpoint: "structural record emission",
                    }
                    .for_record(selection)
                })?;
        let validation = self.validation.with_types(&projected.types);
        self.projected_inputs = projected.inputs;
        self.projected_outputs = projected.outputs;
        self.subchain_types = Some(projected.types.snapshot());
        let result = self.build_emission_function(&projected.function, options, &validation);
        self.projected_inputs.clear();
        self.projected_outputs.clear();
        self.subchain_types = None;
        result.map_err(|error| match error {
            DeviceProgramBuildError::UnresolvedRecordSelection { .. } => error,
            _ => error.for_record(selection),
        })
    }

    /// Build a whole function when its ABI and plan resolve, otherwise try recipe decomposition.
    /// Static recipe loops force decomposition even with a valid whole-function signature. An
    /// elementwise-only body keeps the original ABI order rather than synthetic read order.
    /// Successful children append to the existing builder; this operation does not order launches.
    ///
    /// # Errors
    /// Returns ABI, plan, decomposition, type-restoration, or resource-role failures. Scan/lane
    /// refusals after choosing a whole-function ABI are final, as is a lane-form ABI failure;
    /// other whole-function ABI/recipe failures may be superseded by the fallback. State already
    /// appended on error is not rolled back; the outer constructor discards the builder.
    fn build_emission_function(
        &mut self,
        function: &MirFunction,
        options: DeviceProgramBuildOptions,
        validation: &radix_mir::MirValidationContext<'_>,
    ) -> Result<(), DeviceProgramBuildError> {
        // Constant-argument specialization rewrites the body before the ABI,
        // plan and decomposition read it. The clone keeps the function's id,
        // parameters and types, so every signature, resource and reflection
        // fact stays the generic kernel's.
        let specialized;
        let function = match self.constant_params.get(&function.id) {
            Some(arguments) => {
                specialized = super::constant_args::apply_constant_arguments(function, arguments);
                &specialized
            }
            None => function,
        };
        let base_entry = radix_mir::names::unique_kernel_entry_name_with_metadata(
            self.program,
            function,
            self.device_function_metadata,
            self.interner,
        );
        // The source function's return-tuple field locals (in full-tuple
        // order) distinguish full-result updates from intermediate subchain outputs.
        let return_tuple_locals = tuple_return_locals(function).unwrap_or_default();
        let computed_resident =
            radix_mir::resident_transpose::resident_transposes(function, validation)
                .iter()
                .any(|resident| {
                    !function
                        .params
                        .iter()
                        .any(|param| param.local == resident.source)
                });

        if absolute_grouped_reduction_to_output(function) {
            return Err(DeviceProgramBuildError::AbsoluteGroupedReductionOutput {
                function: function.id,
                name: kernel_source_name(function, self.interner),
            });
        }

        // Prefer a whole-function signature/plan so resource order remains the original ABI's.
        // ABI or recipe-plan refusal is provisional: decomposition may still represent the body.
        // Once this branch is entered, scan/lane-plan failures are final rather than fallback.
        let whole_signature =
            MirKernelSignature::storage_buffer_kernel_with_interner_for_target_entry(
                function,
                validation,
                self.interner,
            )
            .map_err(|error| DeviceProgramBuildError::KernelAbi {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: error.message,
            });
        // `Ok(None)` means no recipe plan, not yet an elementwise verdict: scan, lane-grid, and
        // single-lane recognition still have priority. Keep the whole-function ABI throughout.
        // Decomposition would rebuild generic input parameters in read order, which can disagree
        // with the original buffer indices (for example when a body first reads its second input).
        use radix_mir::device::MirThreadRegionMode;
        let mode = self
            .device_function_metadata
            .get(&function.id)
            .map(|metadata| metadata.lane_region_mode);
        let group_region = mode == Some(MirThreadRegionMode::Group);
        let head_product = mode == Some(MirThreadRegionMode::LaneProduct);
        // A group body must never be selected as a scan or a recipe instead of
        // passing through group preflight and cooperative lowering.
        if group_region && radix_mir::abi::scan_node(function).is_some() {
            return Err(DeviceProgramBuildError::KernelAbi {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: "a thread group region containing a lane scan".to_owned(),
            });
        }
        // The pointwise decision is taken on the original body, before the whole-function
        // branch: a materialized candidate cannot ride one whole kernel.
        let pointwise_fusion = crate::pointwise_fusion::analyze_pointwise_fusion(
            function,
            validation,
            self.pointwise_fusion,
        );
        let forced_boundaries = pointwise_fusion.forced_boundaries();
        if let Ok(signature) = &whole_signature
            && forced_boundaries.is_empty()
            // Recipes in static loops must be expanded before choosing a single recipe plan.
            && !crate::kernel_decomposition::requires_static_expansion(function)
            // Computed resident sources need a preceding materialization kernel.
            && !computed_resident
            // A widening the product does not ride (shared, or not one the
            // classes apply as they load) needs its own buffer even when optional
            // recipe splitting is disabled; the whole product cannot publish it.
            && !crate::product_recipe::has_shared_product_widening(
                function,
                validation.types.as_table(),
            )
            && let Ok(plan) = if group_region || head_product { Ok(None) } else { kernel_plan_for_function_with_resident_transposes(function, signature, validation, matches!(options.resident_transposes, ResidentTransposePolicy::Fold), !matches!(options.resident_transposes, ResidentTransposePolicy::Materialized)) }
            && !matches!(
                &plan,
                Some(CollectionKernelPlan::SharedInputGemv(shared))
                    if !options.allows_shared_input_gemv(shared)
            )
            && !matches!(plan, Some(CollectionKernelPlan::Permute(_) | CollectionKernelPlan::Indexed(_) | CollectionKernelPlan::IntegerCrossEntropy(_) | CollectionKernelPlan::LogSumExp(_) | CollectionKernelPlan::Topk(_)))
            // A scalar reduction recipe only emits its result, not stores to caller buffers.
            // Let decomposition give those stores their own kernels rather than dropping them.
            && !(matches!(plan, Some(CollectionKernelPlan::TreeReduction(_) | CollectionKernelPlan::DistributedSum(_)))
                && function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                    radix_mir::read_analysis::statement_destination(statement).is_some_and(|destination| {
                        function.params.iter().any(|param| param.mode == MirParamMode::MutRef && param.local == destination)
                    })
                }))
            // Dead permute calls are removed by decomposition, never handed to an
            // elementwise or product emitter as if they were computation.
            && !function.blocks.iter().flat_map(|block| &block.statements).any(|statement| {
                matches!(crate::device_program_plans::recipe_statement(statement), Some(crate::device_program_plans::RecipeStatement::Permute(_)))
                    && !crate::device_program_plans::permute_statement_is_live(function, statement)
            })
            // A split recipe fused with other computation is not one whole kernel;
            // its groups are the kernels.
            && !(matches!(
                plan,
                Some(
                    CollectionKernelPlan::TiledMatMul(_)
                        | CollectionKernelPlan::Transpose(_)
                        | CollectionKernelPlan::Permute(_)
                        | CollectionKernelPlan::RowSoftmax(_)
                        | CollectionKernelPlan::CausalMaskedSoftmax(_)
                        | CollectionKernelPlan::RmsNormalization(_)
                        | CollectionKernelPlan::LayerNormalization(_)
                        // Scatter-add is a two-stage recipe over isolated
                        // operands; a body fused with other computation is
                        // split so the recipe lowers alone.
                        | CollectionKernelPlan::ScatterAdd(_)
                )
            ) && self.splits_recipes(function, validation))
        {
            let plan = match plan {
                Some(plan) => plan,
                None => match (if group_region || head_product {
                    Ok(None)
                } else {
                    scan_plan(function, signature, validation)
                })
                .map_err(|detail| DeviceProgramBuildError::KernelAbi {
                    function: function.id,
                    name: kernel_source_name(function, self.interner),
                    detail,
                })? {
                    Some(plan) => plan,
                    None => lane_grid_plan(
                        function,
                        signature,
                        validation,
                        group_region,
                        head_product,
                        self.device_function_metadata
                            .get(&function.id)
                            .and_then(|metadata| metadata.group_outer_axes),
                        self.device_function_metadata
                            .get(&function.id)
                            .and_then(|metadata| metadata.lane_domain_local),
                        self.device_function_metadata
                            .get(&function.id)
                            .and_then(|metadata| metadata.lane_domain_field),
                    )
                    .map_err(|detail| DeviceProgramBuildError::KernelAbi {
                        function: function.id,
                        name: kernel_source_name(function, self.interner),
                        detail: format!(
                            "{detail}; {}",
                            lane_kernel_call_context(function, self.program, self.interner)
                        ),
                    })?
                    .or_else(|| {
                        (!group_region)
                            .then(|| single_lane_plan(function, validation))
                            .flatten()
                    })
                    .or_else(|| (!group_region).then_some(CollectionKernelPlan::Elementwise))
                    .ok_or_else(|| DeviceProgramBuildError::KernelAbi {
                        function: function.id,
                        name: kernel_source_name(function, self.interner),
                        detail: "thread group region has no lane-grid domain".to_owned(),
                    })?,
                },
            };
            return self.emit_subchain(
                function,
                function,
                validation,
                signature,
                plan,
                base_entry,
                None,
                None,
                &return_tuple_locals,
                &mut SubchainOutputBuffers::default(),
                true,
                None,
            );
        }

        if group_region {
            return Err(DeviceProgramBuildError::KernelAbi {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: "thread group region cannot be decomposed into flat kernels".to_owned(),
            });
        }

        if head_product {
            // Decomposition cannot rescue a lockstep head, so retain any ABI refusal
            // instead of hiding its actual cause behind the decomposition error.
            if let Err(error) = whole_signature {
                return Err(error);
            }
            return Err(DeviceProgramBuildError::KernelAbi {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: "a lockstep lane head cannot be decomposed into separate kernels"
                    .to_owned(),
            });
        }

        // Split at recipe boundaries when the whole-function route cannot represent the body.
        // A lane-form ABI refusal must be preserved: decomposition would hide the coordinate
        // indexing error behind an unrelated subchain diagnostic. This guard applies when ABI
        // synthesis failed; a recipe-plan refusal with a valid ABI still reaches decomposition.
        if function
            .params
            .iter()
            .any(|param| param.mode == MirParamMode::Lane)
            && let Err(error) = whole_signature
        {
            return Err(error);
        }
        let decomposition = decompose_kernel_function_split_with_boundaries(
            function,
            validation,
            radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT,
            self.resident_transposes,
            self.recognizes_permute_swap,
            computed_resident || self.splits_recipes(function, validation),
            &forced_boundaries,
        )
        .map_err(|error| DeviceProgramBuildError::Decomposition {
            function: function.id,
            reason: error
                .args
                .iter()
                .find(|(key, _)| *key == "reason")
                .map(|(_, value)| value.clone()),
            detail: error.message,
        })?;
        // An empty body (no statements at all) decomposes to zero subchains:
        // it is trivially elementwise — no op exists to floor — and the
        // whole-function signature emits it as one Elementwise kernel. An
        // unplannable body never reaches here (the decomposition above
        // already failed with the typed plan diagnostic).
        if decomposition.subchains.is_empty() {
            return match whole_signature {
                Ok(signature) => self.emit_subchain(
                    function,
                    function,
                    validation,
                    &signature,
                    CollectionKernelPlan::Elementwise,
                    base_entry,
                    None,
                    None,
                    &return_tuple_locals,
                    &mut SubchainOutputBuffers::default(),
                    true,
                    None,
                ),
                Err(error) => Err(error),
            };
        }
        let mut subchain_types = TypeTable::from_snapshot(validation.types.snapshot())
            .map_err(|error| DeviceProgramBuildError::SubchainTypes { detail: error })?;
        decomposition.intern_output_tuple_types(function, &mut subchain_types);
        self.subchain_types = Some(subchain_types.snapshot());
        let subchain_validation = validation.with_types(&subchain_types);

        // The decomposed path records each subchain output slot's buffer id
        // (subchain index, output-slot index) while the subchains are built,
        // so companion gradient registration can resolve the original full-result field
        // producers after all subchains are emitted.
        let mut subchain_output_buffer_ids = SubchainOutputBuffers::default();
        let emitted = self.emit_decomposition_subchains(
            function,
            &decomposition,
            &subchain_validation,
            &base_entry,
            &return_tuple_locals,
            &mut subchain_output_buffer_ids,
        );
        self.subchain_types = None;
        emitted?;

        if self.projected_outputs.is_empty() {
            self.record_subchain_gradient_buffers(
                function,
                &decomposition,
                &subchain_output_buffer_ids,
            );
        }
        Ok(())
    }

    /// Whether `function` is built with its products, transposes and row operations split from the
    /// computation around them: the option is on, the split grouping differs from the plain one,
    /// and every group of it has an emission signature. A body whose split groups the ABI cannot
    /// express keeps its fused grouping. An elementwise group that broadcasts (a scalar tail
    /// `fill(z, dy / n)`) and one that stores into an explicit output parameter both have
    /// signatures, so neither keeps a body fused.
    fn splits_recipes(
        &self,
        function: &MirFunction,
        validation: &radix_mir::MirValidationContext<'_>,
    ) -> bool {
        if !self.split_recipes {
            return false;
        }
        let limit = radix_mir::abi::DEFAULT_STORAGE_BUFFER_LIMIT;
        let Ok(split) = decompose_kernel_function_split_with_boundaries(
            function,
            validation,
            limit,
            self.resident_transposes,
            self.recognizes_permute_swap,
            true,
            &Default::default(),
        ) else {
            return false;
        };
        let plain = decompose_kernel_function_split_with_boundaries(
            function,
            validation,
            limit,
            self.resident_transposes,
            self.recognizes_permute_swap,
            false,
            &Default::default(),
        )
        .ok();
        // Equal group counts need not mean equal boundaries: splitting after a
        // reduction can move a computed operand into the next reduction's group.
        if plain
            .as_ref()
            .is_some_and(|plain| plain.subchains == split.subchains)
        {
            return false;
        }
        let Ok(mut types) = TypeTable::from_snapshot(validation.types.snapshot()) else {
            return false;
        };
        split.intern_output_tuple_types(function, &mut types);
        let validation = validation.with_types(&types);
        let source = split.source_function(function);
        split.subchains.iter().enumerate().all(|(index, subchain)| {
            let synthetic = split.subchain_function(source, index, validation.types.as_table());
            self.subchain_signature(source, &synthetic, subchain, &validation)
                .is_ok()
        })
    }

    /// The emission signature of one decomposition subchain: the explicit output parameter's
    /// indexed-view ABI, the recipe's contract-shaped one, or the elementwise ABI. It reads only
    /// the subchain's own synthetic body and the shared tables, never the builder's buffers.
    ///
    /// # Errors
    /// The first contract or ABI refusal.
    fn subchain_signature(
        &self,
        function: &MirFunction,
        synthetic: &MirFunction,
        subchain: &crate::kernel_decomposition::KernelSubchain,
        subchain_validation: &radix_mir::MirValidationContext<'_>,
    ) -> Result<MirKernelSignature, DeviceProgramBuildError> {
        if let CollectionKernelPlan::Permute(plan) = &subchain.plan {
            return crate::device_program_plans::permute_subchain_signature(
                synthetic,
                plan,
                subchain_validation,
                &subchain.outputs,
                subchain.output_param,
                function,
            )
            .map_err(|error| DeviceProgramBuildError::KernelAbi {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: error.message,
            });
        }
        let contract = collection_op_contract(synthetic, subchain_validation).map_err(|error| {
            DeviceProgramBuildError::KernelPlan {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: error.message,
            }
        })?;
        // An explicit destination is the output, never the recipe temporary. A two-parameter
        // transpose slice needs the recipe contract: whole-function ABI synthesis rejects
        // recipe-bearing void bodies; fused tails use the same contract. Other forms retain
        // their existing ABI selection.
        let indexed = transformer_recipe_op(synthetic).is_some_and(crate::indexed::is_indexed_op);
        let explicit_signature = subchain
            .output_param
            .filter(|_| !indexed)
            .map(|output_param| {
                if let Some(
                    contract @ (radix_mir::abi::CollectionOpContract::Transpose { .. }
                    | radix_mir::abi::CollectionOpContract::BatchedTranspose { .. }),
                ) = &contract
                    && synthetic.params.len() == 2
                    && subchain.outputs.is_empty()
                    && !synthetic
                        .params
                        .iter()
                        .any(|param| param.mode == radix_mir::MirParamMode::Lane)
                {
                    explicit_transpose_subchain_signature(
                        synthetic,
                        output_param,
                        contract,
                        subchain_validation,
                    )
                } else {
                    explicit_output_subchain_signature(
                        synthetic,
                        output_param,
                        subchain_validation,
                        self.interner,
                    )
                }
            })
            .transpose()
            .map_err(|error| DeviceProgramBuildError::KernelAbi {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: error.message,
            })?;
        let signature = match (explicit_signature, &contract) {
            (Some(signature), _) => signature,
            (None, Some(contract)) => crate::device_program_plans::recipe_subchain_signature(
                synthetic,
                contract,
                subchain_validation,
                &subchain.outputs,
                Some(function),
                match &subchain.plan {
                    CollectionKernelPlan::TiledMatMul(plan) => plan.right_view.as_ref(),
                    _ => None,
                },
            )
            .map_err(|error| DeviceProgramBuildError::KernelAbi {
                function: function.id,
                name: kernel_source_name(function, self.interner),
                detail: error.message,
            })?,
            (None, None) => {
                // Transformer recipes without a `CollectionOpContract` use the specialized
                // signature builder for their recipe resources and data-flow inputs.
                // Elementwise subchains instead select between full-ABI synthesis for
                // literal dimensions and a runtime-aware signature. Source locals remain
                // the common identity for producer and consumer buffers.
                if let Some(op) = transformer_recipe_op(synthetic) {
                    transformer_subchain_signature_for_emission_with_source(
                        synthetic,
                        op,
                        subchain_validation,
                        &subchain.outputs,
                        Some(function),
                    )
                    .map_err(|error| DeviceProgramBuildError::KernelAbi {
                        function: function.id,
                        name: kernel_source_name(function, self.interner),
                        detail: error.message,
                    })?
                } else {
                    // Elementwise-only subchain: a literal-dim surface
                    // takes the full-ABI synthesis. A run-time-shaped
                    // surface cannot (the ABI sizes every buffer with
                    // the literal-only device-view element count), so it
                    // takes the runtime-aware elementwise emission
                    // signature, which binds the
                    // `RUNTIME_SHAPED_ELEMENT_COUNT` marker instead.
                    // The SOURCE function rides both seam calls so
                    // cross-kernel unification sees one shape per local.
                    let mut signature = elementwise_only_subchain_signature(
                        synthetic,
                        subchain_validation,
                        self.interner,
                        &subchain.outputs,
                        // Only a consumer that splits recipes lowers broadcasting groups.
                        self.split_recipes,
                    )
                    .or_else(|error| {
                        empty_cross_entropy_tail_signature(
                            function,
                            synthetic,
                            subchain_validation,
                            &subchain.outputs,
                        )
                        .unwrap_or(Err(error))
                    })
                    .map_err(|detail| DeviceProgramBuildError::KernelAbi {
                        function: function.id,
                        name: kernel_source_name(function, self.interner),
                        detail,
                    })?;
                    // A plain return carries no param identity, so the
                    // ABI leaves the output slot's source local unset —
                    // stamp the subchain's declared output local so the
                    // (function, local) join wires the producing child's
                    // product to the consuming subchain's input.
                    if signature.output.source_local.is_none()
                        && let Some(&output_local) = subchain.outputs.first()
                    {
                        signature.output.source_local = Some(output_local);
                    }
                    signature
                }
            }
        };
        Ok(signature)
    }

    /// Resolve each subchain's emission signature in dependency order and append its kernel.
    /// Explicit output parameters take precedence over recipe signatures. Synthetic types live
    /// in `subchain_validation`; source-local shapes and identities still refer to `function`.
    /// Multiple children receive distinct entry suffixes, but retain the source function ID.
    /// Returns the first contract, ABI, or resource-role error; partial builder state is private.
    fn emit_decomposition_subchains(
        &mut self,
        function: &MirFunction,
        decomposition: &crate::kernel_decomposition::KernelDecomposition,
        subchain_validation: &radix_mir::MirValidationContext<'_>,
        base_entry: &str,
        return_tuple_locals: &[MirLocalId],
        subchain_output_buffer_ids: &mut SubchainOutputBuffers,
    ) -> Result<(), DeviceProgramBuildError> {
        let function = decomposition.source_function(function);
        // Static expansion may turn tuple-field temps into new locals; keep the
        // emission identities in the same namespace as the selected snapshot.
        let expanded_tuple_locals = tuple_return_locals(function);
        let return_tuple_locals = expanded_tuple_locals
            .as_deref()
            .unwrap_or(return_tuple_locals);
        for (subchain_index, subchain) in decomposition.subchains.iter().enumerate() {
            let synthetic = decomposition.subchain_function(
                function,
                subchain_index,
                subchain_validation.types.as_table(),
            );
            let signature =
                self.subchain_signature(function, &synthetic, subchain, subchain_validation)?;
            let entry = if decomposition.subchains.len() == 1 {
                base_entry.to_owned()
            } else {
                format!("{base_entry}__{subchain_index}")
            };
            self.emit_subchain(
                function,
                &synthetic,
                subchain_validation,
                &signature,
                subchain.plan.clone(),
                entry,
                Some(subchain_index),
                Some(&subchain.statements),
                return_tuple_locals,
                subchain_output_buffer_ids,
                decomposition.subchains.len() == 1,
                decomposition.resident_view_source(),
            )?;
        }
        Ok(())
    }

    /// Map selected full-result gradient fields back to their producing subchain buffers.
    /// This must run after every child is emitted: a field returned by the last child may have
    /// been produced by an earlier child. Unresolved fields are skipped, leaving no alias entry;
    /// successfully mapped buffers become gradient scratch and can feed later step functions.
    fn record_subchain_gradient_buffers(
        &mut self,
        function: &MirFunction,
        decomposition: &crate::kernel_decomposition::KernelDecomposition,
        subchain_output_buffer_ids: &SubchainOutputBuffers,
    ) {
        if let Some(source) = function.source
            && self.companion_gradient_slots.contains_key(&source.0)
            && let Some(fields) = decomposition.return_tuple_fields(function)
        {
            for (slot, field_local) in fields.iter().enumerate() {
                let slot = u32::try_from(slot).unwrap_or(u32::MAX);
                if !self.companion_gradient_slots[&source.0].contains(&slot) {
                    continue;
                }
                let Some((producer_index, output_position)) =
                    decomposition.producer_position(*field_local)
                else {
                    continue;
                };
                let output_position = u32::try_from(output_position).unwrap_or(u32::MAX);
                // Keep the ordinary tensor result route. Record leaves cannot use the
                // physical output position: several fields share the outer result slot.
                let source_function = decomposition.source_function(function);
                let Some(local) = source_function
                    .locals
                    .iter()
                    .find(|local| local.id == *field_local)
                else {
                    continue;
                };
                let (_, ty) = self
                    .validation
                    .types
                    .peel_access_marker(local.ty.semantic_id());
                let record_result = match self.validation.types.get(ty) {
                    Type::Record(_) | Type::Struct(_) => true,
                    Type::Applied(base, _) => {
                        let (_, base) = self.validation.types.peel_access_marker(*base);
                        matches!(self.validation.types.get(base), Type::Struct(_))
                    }
                    _ => false,
                };
                if !record_result
                    && let Some(buffer_id) = subchain_output_buffer_ids.tensor_for(
                        producer_index,
                        output_position,
                        *field_local,
                    )
                {
                    if let Some(entry) = self.buffers.iter_mut().find(|entry| entry.id == buffer_id)
                    {
                        entry.gradient = true;
                    }
                    self.gradient_buffers
                        .insert((source.0, slot, TrainingLeafPath::default()), buffer_id);
                }
                if record_result && tuple_slot_is_whole_local(source_function, slot, *field_local) {
                    for (leaf, buffer_id) in
                        subchain_output_buffer_ids.leaves_for(decomposition, *field_local)
                    {
                        if let Some(entry) =
                            self.buffers.iter_mut().find(|entry| entry.id == buffer_id)
                        {
                            entry.gradient = true;
                        }
                        self.gradient_buffers
                            .insert((source.0, slot, leaf), buffer_id);
                    }
                }
            }
        }
    }

    /// Resolve a step input against the exact companion slot and selected leaf.
    fn gradient_alias(
        &mut self,
        function: &MirFunction,
        resource: &MirKernelResource,
        leaf: &TrainingLeafPath,
    ) -> Option<BufferId> {
        if resource.role != MirKernelResourceRole::Input {
            return None;
        }
        let local = resource.source_local?;
        let position = if let Some((position, _, _)) = self.projected_inputs.get(&local) {
            *position
        } else {
            let original = self
                .program
                .functions
                .iter()
                .find(|original| original.id == function.id)
                .unwrap_or(function);
            u32::try_from(
                original
                    .params
                    .iter()
                    .position(|param| param.local == local)?,
            )
            .ok()?
        };
        let (companion, slot, producer_leaf) =
            self.gradient_links
                .get(&(function.id, position, leaf.clone()))?;
        let buffer = *self
            .gradient_buffers
            .get(&(*companion, *slot, producer_leaf.clone()))?;
        if !leaf.0.is_empty() || !producer_leaf.0.is_empty() {
            self.resolved_gradient_leaves
                .insert((function.id, position, leaf.clone()));
        }
        Some(buffer)
    }

    /// Register storage resources and append one whole-function or synthetic-subchain kernel.
    /// Alias priority is parameter update, gradient link, same source local, then name/host-storage
    /// compatibility. Only a new identity allocates a buffer ID. For tuple-return update aliases,
    /// the ABI must visit parameter inputs before outputs so `param_buffer_by_local` is populated.
    /// Output-parameter ABIs may instead interleave inputs and outputs in declaration order.
    /// `None` for `subchain_index` denotes a whole function; `whole_result` also covers a sole
    /// child, whose output shape comes from the original result rather than an intermediate.
    /// `statement_indices` identifies the source writes belonging to a decomposed child.
    /// Explicit aliases and local-identity joins bypass type/count compatibility lookup; later
    /// reconciliation and coupled validation, not this function, reject conflicting slot facts.
    /// Returns an error for an ABI role/access pair the program schema cannot express.
    #[allow(clippy::too_many_arguments)]
    fn emit_subchain(
        &mut self,
        kernel_source: &MirFunction,
        synthetic: &MirFunction,
        shape_validation: &radix_mir::MirValidationContext<'_>,
        signature: &MirKernelSignature,
        plan: CollectionKernelPlan,
        entry: String,
        subchain_index: Option<usize>,
        statement_indices: Option<&[usize]>,
        return_tuple_locals: &[MirLocalId],
        subchain_output_buffer_ids: &mut SubchainOutputBuffers,
        whole_result: bool,
        resident_view_source: Option<MirLocalId>,
    ) -> Result<(), DeviceProgramBuildError> {
        let mut resources: Vec<ResourceBuild> = Vec::new();
        // The selected indices refer to this source snapshot, including after expansion.
        let stage_writes_final = |local| {
            statement_indices.is_none_or(|indices| {
                kernel_source
                    .blocks
                    .first()
                    .and_then(|block| {
                        block.statements.iter().rposition(|statement| {
                            radix_mir::read_analysis::statement_destination(statement)
                                == Some(local)
                        })
                    })
                    .is_some_and(|position| indices.contains(&position))
            })
        };
        // The trainable param local → its registered buffer id, filled as the
        // signature's input slots are processed (inputs precede outputs in
        // the ABI), so the update output slots can alias it.
        let mut param_buffer_by_local: BTreeMap<(MirLocalId, TrainingLeafPath), BufferId> =
            BTreeMap::new();
        for resource in signature
            .resources_by_binding()
            .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
        {
            // Resource slots come from the emitted synthetic body and can name types interned
            // only in its cloned table; resolve their local shapes with that same MIR/table pair.
            // Buffer versions describe the physical caller argument, not the synthetic
            // logical axes used to index a proven resident view in this kernel.
            let physical = (resource.role == MirKernelResourceRole::Input
                && resource.source_local == resident_view_source
                && resident_view_source.is_some())
            .then(|| {
                self.program
                    .functions
                    .iter()
                    .find(|f| f.id == kernel_source.id)
            })
            .flatten();
            let shape = radix_mir::abi::kernel_resource_shape(
                resource.source_local,
                resource.source_field(),
                physical.unwrap_or(synthetic),
                shape_validation,
            );
            let role =
                BufferRole::from_abi_role(resource.role, resource.access).ok_or_else(|| {
                    DeviceProgramBuildError::BufferRole {
                        function: kernel_source.id,
                        name: kernel_source_name(kernel_source, self.interner),
                        binding: resource.binding,
                        role: format!("{:?}", resource.role),
                        access: format!("{:?}", resource.access),
                    }
                })?;
            // A persistent parameter may be a read-only input or a read-write class field,
            // which the ABI presents as an output. In either case its initial value is
            // host-provided resident InOut state. The selected leaf path keys the
            // claim: an empty path marks the ordinary whole-tensor parameter, a
            // flattened field resource matches its own leaf, and equal-shaped
            // sibling leaves stay distinct claims.
            let physical_leaf = resource_leaf_path(resource);
            let (input_local, input_leaf) = resource
                .source_local
                .and_then(|local| self.projected_inputs.get(&local))
                .map_or_else(
                    || (resource.source_local, physical_leaf.clone()),
                    |(_, local, leaf)| (Some(*local), leaf.clone()),
                );
            let input_key = input_local.map(|local| (kernel_source.id, local, input_leaf.clone()));
            let persistent_key = (resource.role == MirKernelResourceRole::Input)
                .then(|| self.persistent_readers.get(input_key.as_ref()?).cloned())
                .flatten();
            let is_param_input = (resource.role == MirKernelResourceRole::Input
                || resource.access == MirKernelResourceAccess::ReadWrite)
                && input_local.is_some_and(|local| {
                    let key = (kernel_source.id, local, input_leaf.clone());
                    self.param_updates.contains_key(&key)
                        || self.persistent_locals.contains(&key)
                        || persistent_key.is_some()
                });
            if is_param_input && let Some(local) = input_local {
                self.resolved_param_leaves
                    .insert((kernel_source.id, local, input_leaf.clone()));
            }
            // A per-step source carries the current element in step-scoped storage. Recognition
            // keeps it disjoint from persistent parameters and update aliases. Flattened
            // tensor-field inputs are each re-supplied with the source record.
            let is_source_input = resource.role == MirKernelResourceRole::Input
                && resource
                    .source_local
                    .is_some_and(|local| self.source_locals.contains(&(kernel_source.id, local)));
            // The output-slot tuple index (the ABI's first output is element
            // 0, each extra output follows).
            let output_index = if resource.role == MirKernelResourceRole::Output {
                Some(output_slot_index(signature, resource))
            } else {
                None
            };
            // Fresh outputs have no parameter carrying dimensions. Recover their shapes from
            // the corresponding full-result field or synthetic intermediate, but only when the
            // dimension product agrees with the ABI element count.
            let shape = shape.or_else(|| {
                // A whole-result output takes the source function's result
                // shape. A subchain output returns its own synthetic result,
                // so its shape is that synthetic return type's shape — the
                // dispatcher needs it to allocate the intermediate buffer.
                if resource.role != MirKernelResourceRole::Output {
                    return None;
                }
                let result_shape = if whole_result {
                    match output_index {
                        Some(index) => radix_mir::abi::kernel_result_slot_shape(
                            kernel_source,
                            index,
                            shape_validation,
                        ),
                        None => {
                            radix_mir::abi::kernel_result_shape(kernel_source, shape_validation)
                        }
                    }
                } else {
                    resource
                        .source_local
                        .and_then(|local| {
                            radix_mir::abi::kernel_local_shape(synthetic, local, shape_validation)
                        })
                        .or_else(|| {
                            radix_mir::abi::kernel_result_shape(synthetic, shape_validation)
                        })
                };
                result_shape.filter(|dims| {
                    dims.iter().try_fold(1u64, |acc, d| acc.checked_mul(*d))
                        == Some(resource.element_count)
                })
            });
            // Update aliases use result positions, not compatible buffer names. Match the
            // output's source local against recognized returned-local positions so an ordinary
            // intermediate subchain output does not overwrite a persistent parameter. The
            // matched parameter's leaf path selects its registered input buffer, so sibling
            // leaves of one selection alias their own buffers, never each other's.
            let projected_output = resource.source_local.and_then(|local| {
                (output_index.is_some() && stage_writes_final(local))
                    .then(|| self.projected_outputs.get(&local))
                    .flatten()
                    .cloned()
            });
            let update_endpoint = projected_output.clone().or_else(|| {
                let index = output_index?;
                (self.projected_outputs.is_empty()
                    && resource.source_local.is_some_and(|local| {
                        return_tuple_locals.get(index as usize).copied() == Some(local)
                    }))
                .then(|| (index, physical_leaf.clone()))
            });
            let mut alias_selection = None;
            let alias_param = update_endpoint.and_then(|output| {
                let ((_, local, leaf), _) = self
                    .param_updates
                    .iter()
                    .find(|((id, _, _), target)| *id == kernel_source.id && **target == output)?;
                alias_selection = self
                    .record_parameters
                    .get(&(kernel_source.id, *local, leaf.clone()))
                    .copied();
                let buffer = param_buffer_by_local
                    .get(&(*local, leaf.clone()))
                    .copied()?;
                self.resolved_update_leaves
                    .insert((kernel_source.id, *local, leaf.clone()));
                Some(buffer)
            });
            // A gradient input slot of a train_step: the gradient buffer the
            // companion's result-tuple slot writes — the explicit backward →
            // train_step data-flow connection (the gradient identity rides
            // the companion relation, never a name). The link's selected leaf
            // path joins the lookup, so sibling leaves of one gradient slot
            // alias distinct registered buffers.
            let gradient_alias = self.gradient_alias(kernel_source, resource, &input_leaf);
            let gradient_selection = if resource.role == MirKernelResourceRole::Input {
                input_local.and_then(|local| {
                    let original = self
                        .program
                        .functions
                        .iter()
                        .find(|f| f.id == kernel_source.id)?;
                    let position = u32::try_from(
                        original
                            .params
                            .iter()
                            .position(|param| param.local == local)?,
                    )
                    .ok()?;
                    let (companion, slot, _) = self.gradient_links.get(&(
                        kernel_source.id,
                        position,
                        input_leaf.clone(),
                    ))?;
                    self.record_slots.get(&(*companion, *slot)).copied()
                })
            } else {
                None
            };
            // A proven record endpoint must bind the actual compatible resource. Do not
            // fall through to host-use aliases on missing or incompatible leaf bindings.
            for (selection, alias) in [
                (gradient_selection, gradient_alias),
                (alias_selection, alias_param),
            ] {
                if let Some(selection) = selection
                    && !alias
                        .and_then(|id| self.buffers.iter().find(|buffer| buffer.id == id))
                        .is_some_and(|buffer| {
                            buffer.element_count == resource.element_count
                                && shape_validation.types.equals(
                                    buffer.element_ty.semantic_id(),
                                    resource.element_ty.semantic_id(),
                                )
                                && buffer
                                    .shape
                                    .as_ref()
                                    .zip(shape.as_ref())
                                    .is_none_or(|(previous, current)| previous == current)
                        })
                {
                    return Err(DeviceProgramBuildError::UnresolvedRecordSelection { selection });
                }
            }
            let name = buffer_slot_name(kernel_source, self.interner, resource);
            // The slot's host-value identity key: a parameter slot by its
            // parameter position, a plain-return output slot by the call
            // destination. Flattened class fields have no per-field host slot
            // identity here, preventing distinct fields of one struct argument
            // from collapsing via cross-kernel value joins.
            let host_slot = if !input_leaf.0.is_empty() || projected_output.is_some() {
                None
            } else {
                resource
                    .source_local
                    .and_then(|local| {
                        let original = self
                            .program
                            .functions
                            .iter()
                            .find(|f| f.id == kernel_source.id)
                            .unwrap_or(kernel_source);
                        Slot::of_param_local(original, local)
                    })
                    .or_else(|| {
                        let returned_permute = matches!(plan, CollectionKernelPlan::Permute(_))
                            && resource.source_local.is_some_and(|local| {
                                let returned = kernel_source.blocks.first().and_then(|block| {
                                    radix_mir::read_analysis::terminator_return_local(
                                        &block.terminator.kind,
                                    )
                                });
                                returned == Some(local)
                                    && statement_indices.is_some()
                                    && stage_writes_final(local)
                            });
                        (resource.role == MirKernelResourceRole::Output
                            && (whole_result || returned_permute)
                            && output_index == Some(0)
                            && signature.extra_outputs.is_empty())
                        .then(|| Slot::result(kernel_source.id))
                    })
            };
            let slot_facts = SlotFacts {
                element_ty: resource.element_ty,
                element_count: resource.element_count,
                shape: shape.as_deref(),
                reads: resource.access == MirKernelResourceAccess::Read,
            };
            let local_buffer = resource.source_local.and_then(|local| {
                self.local_buffers
                    .get(&(
                        kernel_source.id,
                        local,
                        resource.source_field().map(|field| field.0),
                    ))
                    .copied()
            });
            // Explicit alias facts precede compatibility-based joins. Role compatibility is
            // only an access guard, not evidence that two logical values share storage.
            let persistent_alias = persistent_key
                .as_ref()
                .and_then(|key| self.persistent_bindings.get(key))
                .copied();
            let buffer_id = if let Some(alias) = alias_param {
                alias
            } else if let Some(alias) = persistent_alias {
                alias
            } else if let Some(alias) = gradient_alias {
                // The gradient input consumes the companion's gradient output
                // buffer — the buffer becomes an InOut per-step intermediate,
                // never an observation point.
                if let Some(entry) = self.buffers.iter_mut().find(|entry| entry.id == alias) {
                    // `merge_buffer_roles` with `InOut` is `InOut` for every
                    // previous role; assign the unified role directly.
                    entry.role = BufferRole::InOut;
                    entry.consumed = true;
                }
                alias
            } else if let Some(entry) = self.buffers.iter_mut().find(|entry| {
                // Forward-save identity: when the slot carries a source
                // local, the buffer an earlier slot of this function bound
                // that local to joins the producing and consuming
                // decomposition subchains even when the role-based fallback
                // names differ. The binding is recorded for every resolution
                // path, so the local keeps one buffer across its units. The
                // role guard keeps the join honest.
                local_buffer == Some(entry.id) && unify_roles(entry.role, role)
            }) {
                merge_slot_facts(
                    entry,
                    role,
                    resource,
                    shape.as_deref(),
                    is_param_input,
                    is_source_input,
                );
                entry.id
            } else if let Some(entry) = self.buffers.iter_mut().find(|entry| {
                // Only host-storage joins use this writer/reader continuation test: a reader
                // needs an existing writer; a reverse-declared writer needs a consumed buffer
                // without a writer. Reader sharing across kernels has its own strict host-value
                // gate.
                let continuation = if resource.access == MirKernelResourceAccess::Read {
                    entry.written
                } else {
                    !entry.written && entry.consumed
                };
                // Host-storage joins require equal, known use sets rather than matching names.
                // These are function-local storage identities, not write-generation identities.
                // Slots of the same kernel never value-join: feeding two parameters from one
                // host local does not collapse their distinct ABI slots.
                let by_value = continuation
                    && host_slot.is_some_and(|slot| {
                        entry.host_slot.is_some_and(|other| {
                            other.kernel != slot.kernel && self.wiring.same_host_values(slot, other)
                        })
                    })
                    && entry.matches_value(&slot_facts)
                    && unify_roles(entry.role, role);
                // Training and device-resident programs may also share one read buffer between
                // kernels. Equal, strict host-value sets vouch for the shared read; a writer and
                // reader still use the continuation path above.
                let by_shared_value = self.shared_host_reads
                    && host_slot.is_some_and(|slot| {
                        entry.host_slot.is_some_and(|other| {
                            other.kernel != slot.kernel && self.wiring.same_host_values(slot, other)
                        })
                    })
                    && entry.matches_value(&slot_facts)
                    && unify_roles(entry.role, role)
                    && (resource.access == MirKernelResourceAccess::Read || !entry.written);
                by_value || by_shared_value
            }) {
                merge_slot_facts(
                    entry,
                    role,
                    resource,
                    shape.as_deref(),
                    is_param_input,
                    is_source_input,
                );
                entry.id
            } else {
                let id = BufferId(self.next_buffer_id);
                self.next_buffer_id = self.next_buffer_id.saturating_add(1);
                self.buffers.push(ProgramBuffer {
                    id,
                    name: BufferName(name),
                    element_ty: resource.element_ty,
                    element_count: resource.element_count,
                    shape: shape.clone(),
                    role: if is_param_input {
                        BufferRole::InOut
                    } else {
                        role
                    },
                    written: matches!(
                        resource.access,
                        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                    ),
                    consumed: resource.access == MirKernelResourceAccess::Read,
                    returned_view: false,
                    readwrite: resource.access == MirKernelResourceAccess::ReadWrite,
                    loop_carried: false,
                    param: is_param_input,
                    source: is_source_input,
                    gradient: false,
                    origin: value_origin(kernel_source, resource, id),
                    host_slot,
                });
                id
            };
            if let Some(key) = persistent_key {
                self.persistent_bindings.entry(key).or_insert(buffer_id);
            }
            if matches!(plan, CollectionKernelPlan::Permute(_))
                && resource.access == MirKernelResourceAccess::Write
                && resource.source_local.is_some_and(|local| {
                    return_tuple_locals.contains(&local) && stage_writes_final(local)
                })
                && let Some(entry) = self.buffers.iter_mut().find(|entry| entry.id == buffer_id)
            {
                entry.returned_view = true;
            }
            if let Some(host) = host_slot {
                self.built_slots.push(BuiltSlot {
                    host,
                    kernel: kernel_source.id,
                    position: match host.key {
                        SlotKey::Param(position) => position,
                        SlotKey::Result => u32::MAX,
                    },
                    buffer: buffer_id,
                    persistent: resource.source_local.is_some_and(|local| {
                        self.persistent_locals.contains(&(
                            kernel_source.id,
                            local,
                            input_leaf.clone(),
                        ))
                    }),
                });
            }
            if let Some(local) = resource.source_local {
                self.local_buffers
                    .entry((
                        kernel_source.id,
                        local,
                        resource.source_field().map(|field| field.0),
                    ))
                    .or_insert(buffer_id);
            }
            if is_param_input && let Some(local) = input_local {
                param_buffer_by_local.insert((local, input_leaf.clone()), buffer_id);
            }
            // Record the companion's gradient output buffers as they are
            // minted (the train_step kernels built afterwards alias them);
            // a companion gradient slot is a per-step scratch value, never an
            // observation point. Decomposed companions mark their gradient
            // slots after ALL subchains from the decomposition's
            // return-tuple field bindings — here only the produced
            // buffer id is recorded for that fill.
            if let (Some(source), Some(output_index)) = (kernel_source.source, output_index) {
                let gradient_endpoint = projected_output.or_else(|| {
                    (self.projected_outputs.is_empty() && subchain_index.is_none())
                        .then(|| (output_index, physical_leaf.clone()))
                });
                if let Some((slot, path)) = gradient_endpoint
                    && self
                        .companion_gradient_slots
                        .get(&source.0)
                        .is_some_and(|slots| slots.contains(&slot))
                {
                    if let Some(entry) = self.buffers.iter_mut().find(|entry| entry.id == buffer_id)
                    {
                        entry.gradient = true;
                    }
                    // The registration key carries the resource's own leaf path: a
                    // whole-tensor gradient slot keeps the empty path (the ordinary
                    // tensor case), and a flattened per-field output registers its
                    // leaf so sibling gradient buffers stay distinct.
                    self.gradient_buffers
                        .insert((source.0, slot, path), buffer_id);
                }
                if let Some(subchain_index) = subchain_index {
                    subchain_output_buffer_ids.record(
                        subchain_index,
                        output_index,
                        resource,
                        buffer_id,
                    );
                }
            }
            resources.push(ResourceBuild {
                group: resource.group,
                binding: resource.binding,
                access: resource.access,
                buffer_id,
                version: 0,
                host_slot,
                element_ty: resource.element_ty,
                element_count: resource.element_count,
                reduced_projection: resource.reduced_projection,
                shape,
            });
        }
        // Preserve numeric binding order for ABI resource indices, using group as a tie-breaker.
        // Explicit output parameters can precede inputs; do not partition this list by access.
        resources.sort_by_key(|resource| (resource.binding, resource.group));
        let launch =
            KernelLaunchPlan::from_signature_plan_and_function(signature, &plan, synthetic);
        self.builds.push(KernelBuild {
            function: kernel_source.id,
            entry,
            // This MIR→DeviceProgram path has no compiled library selection
            // carrier. Keep the no-library fact explicit rather than infer it
            // from the function name or body shape.
            library_operation: LibraryOperation::Generated,
            plan,
            launch,
            resources,
            emission: super::types::KernelEmission {
                function: synthetic.clone(),
                signature: signature.clone(),
                types: self.subchain_types.clone(),
            },
        });
        Ok(())
    }
}

/// Return the first recognized transformer recipe in statement order, or `None` if absent.
/// This scan does not enforce uniqueness; subchain decomposition and plan resolution own the
/// restriction against mixing incompatible recipes before signature selection.
fn transformer_recipe_op(function: &MirFunction) -> Option<radix_mir::MirCollectionOp> {
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                continue;
            };
            let radix_mir::MirIntrinsic::Collection(op) = call.intrinsic else {
                continue;
            };
            if is_transformer_recipe_op(op) {
                return Some(op);
            }
        }
    }
    None
}

/// Prove that this exact tuple slot contains the whole returned local. The decomposition's
/// tuple helper intentionally drops projections, which is not sufficient for leaf identities.
fn tuple_slot_is_whole_local(function: &MirFunction, slot: u32, local: MirLocalId) -> bool {
    use radix_mir::{
        MirAggregateFields, MirAggregateItem, MirAggregateKind, MirPlaceBase, MirTerminatorKind,
    };
    let [block] = function.blocks.as_slice() else {
        return false;
    };
    let MirTerminatorKind::Return(Some(returned)) = &block.terminator.kind else {
        return false;
    };
    let base = match returned {
        MirOperand::Temp(temp) => MirPlaceBase::Temp(*temp),
        MirOperand::Place(place) if place.projections.is_empty() => place.base.clone(),
        _ => return false,
    };
    let mut writes = block.statements.iter().filter(|statement| {
        radix_mir::read_analysis::statement_destination_place(statement)
            .is_some_and(|place| place.base == base)
    });
    let Some(statement) = writes.next() else {
        return false;
    };
    if writes.next().is_some() {
        return false;
    }
    let MirStatementKind::Construct {
        destination,
        aggregate,
    } = &statement.kind
    else {
        return false;
    };
    if !destination.projections.is_empty() || aggregate.kind != MirAggregateKind::Tuple {
        return false;
    }
    let MirAggregateFields::Ordered(items) = &aggregate.fields else {
        return false;
    };
    matches!(items.get(slot as usize),
        Some(MirAggregateItem::Operand(MirOperand::Place(place)))
            if place.projections.is_empty() && place.base == MirPlaceBase::Local(local))
}

/// Recognize returned aggregate locals in the first block for parameter-update aliasing.
/// Requires that block to return an unprojected place or temp constructed in the same block.
/// Only bare local field operands are retained, in field order; temps, projections, and constants
/// are omitted rather than assigned placeholders. Consequently the vector preserves full result
/// positions only when every field is a bare local. `None` means no recognized aggregate or no
/// retained locals, not necessarily that the function has no tuple result. This is a structural
/// recognition pattern, not a reaching-definition check or an aggregate-kind check.
fn tuple_return_locals(function: &MirFunction) -> Option<Vec<MirLocalId>> {
    let block = function.blocks.first()?;
    let radix_mir::MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind else {
        return None;
    };
    let returned = match operand {
        radix_mir::MirOperand::Temp(temp) => radix_mir::MirPlace::temp(*temp),
        radix_mir::MirOperand::Place(place) if place.projections.is_empty() => place.clone(),
        _ => return None,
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
        let locals: Vec<MirLocalId> = aggregate
            .fields
            .operands()
            .iter()
            .filter_map(|operand| match operand {
                radix_mir::MirOperand::Place(place) if place.projections.is_empty() => {
                    match place.base {
                        radix_mir::MirPlaceBase::Local(local) => Some(local),
                        radix_mir::MirPlaceBase::Temp(_) => None,
                    }
                }
                _ => None,
            })
            .collect();
        if locals.is_empty() {
            return None;
        }
        return Some(locals);
    }
    None
}

/// The output-slot tuple index of a multi-output ABI output resource: the
/// first output (`signature.output`) is tuple element 0, each `extra_outputs`
/// element follows. Matching is by binding number, not group; the caller supplies a signature
/// with unambiguous output bindings. `u32::MAX` denotes no match or an unrepresentable position.
fn output_slot_index(signature: &MirKernelSignature, output: &MirKernelResource) -> u32 {
    if signature.output.binding == output.binding {
        return 0;
    }
    for (index, extra) in signature.extra_outputs.iter().enumerate() {
        if extra.binding == output.binding {
            return u32::try_from(index + 1).unwrap_or(u32::MAX);
        }
    }
    u32::MAX
}

/// Whether a slot with program role `next` may join an existing buffer with
/// role `existing` under buffer unification. Pure output/output pairs are refused; an `InOut`
/// on either side admits any role. Callers must separately establish identity and, where needed,
/// reject competing writers: this predicate checks roles only.
fn unify_roles(existing: BufferRole, next: BufferRole) -> bool {
    matches!(
        (existing, next),
        (BufferRole::Input | BufferRole::Output, BufferRole::Input)
            | (BufferRole::InOut, _)
            | (_, BufferRole::InOut)
            | (BufferRole::Input, BufferRole::Output)
    )
}

/// Merge an ABI-derived role onto a buffer's program-level role under one id.
fn merge_buffer_roles(previous: BufferRole, next: BufferRole) -> BufferRole {
    match (previous, next) {
        (BufferRole::Input, BufferRole::Input) => BufferRole::Input,
        (BufferRole::Output, BufferRole::Output) => BufferRole::Output,
        _ => BufferRole::InOut,
    }
}

/// Assign a shape-specific version after buffer identities have been resolved.
fn assign_resource_versions<'a>(
    resources: impl IntoIterator<Item = &'a mut ResourceBuild>,
) -> Result<BTreeMap<BufferId, Vec<BufferVersion>>, DeviceProgramBuildError> {
    let resources: Vec<_> = resources.into_iter().collect();
    let mut versions: BTreeMap<BufferId, Vec<BufferVersion>> = BTreeMap::new();
    // Seed the most specific facts first. A missing shape seen earlier in launch
    // order must not silently pick the first of several later concrete shapes.
    let mut order: Vec<usize> = (0..resources.len()).collect();
    order.sort_by_key(|&i| {
        std::cmp::Reverse(
            usize::from(resources[i].shape.is_some())
                + usize::from(resources[i].reduced_projection.is_some()),
        )
    });
    let mut assigned = vec![0; resources.len()];
    for i in order {
        let resource = &resources[i];
        let entries = versions.entry(resource.buffer_id).or_default();
        let compatible: Vec<_> = entries
            .iter()
            .enumerate()
            .filter(|(_, version)| {
                version.element_ty == resource.element_ty
                    && version.element_count == resource.element_count
                    && version
                        .shape
                        .as_ref()
                        .zip(resource.shape.as_ref())
                        .is_none_or(|(a, b)| a == b)
                    && version
                        .reduced_projection
                        .zip(resource.reduced_projection)
                        .is_none_or(|(a, b)| a == b)
            })
            .map(|(index, _)| index)
            .collect();
        let index = match compatible.as_slice() {
            [index] => *index,
            [] => {
                if let Some(previous) = entries.iter().find(|version| {
                    version.element_ty == resource.element_ty
                        && version.element_count == resource.element_count
                        && version.shape == resource.shape
                        && version.reduced_projection.is_some()
                        && resource.reduced_projection.is_some()
                        && version.reduced_projection != resource.reduced_projection
                }) {
                    return Err(DeviceProgramBuildError::ReducedProjection {
                        buffer: resource.buffer_id,
                        first: format!("{:?}", previous.reduced_projection),
                        second: format!("{:?}", resource.reduced_projection),
                    });
                }
                entries.push(BufferVersion {
                    version: u32::try_from(entries.len() + 1).unwrap_or(u32::MAX),
                    element_ty: resource.element_ty,
                    element_count: resource.element_count,
                    shape: resource.shape.clone(),
                    reduced_projection: resource.reduced_projection,
                });
                entries.len() - 1
            }
            _ => {
                return Err(DeviceProgramBuildError::BufferShape {
                    buffer: resource.buffer_id,
                    first: format!("{:?}", entries[compatible[0]].shape),
                    second: "ambiguous missing shape or projection".to_owned(),
                });
            }
        };
        let version = &mut entries[index];
        if version.shape.is_none() {
            version.shape.clone_from(&resource.shape);
        }
        if version.reduced_projection.is_none() {
            version.reduced_projection = resource.reduced_projection;
        }
        assigned[i] = version.version;
    }
    for (resource, version) in resources.into_iter().zip(assigned) {
        resource.version = version;
    }
    Ok(versions)
}

#[doc(hidden)]
pub fn reconcile_resource_shapes<'a>(
    shapes: impl IntoIterator<Item = (BufferId, Option<&'a [u64]>)>,
) -> Result<BTreeMap<BufferId, Vec<u64>>, DeviceProgramBuildError> {
    let mut shape_by_buffer: BTreeMap<BufferId, Vec<u64>> = BTreeMap::new();
    for (buffer_id, shape) in shapes {
        let Some(shape) = shape else {
            continue;
        };
        if let Some(previous) = shape_by_buffer.get(&buffer_id) {
            if previous.as_slice() != shape {
                return Err(DeviceProgramBuildError::BufferShape {
                    buffer: buffer_id,
                    first: format!("Some({previous:?})"),
                    second: format!("Some({shape:?})"),
                });
            }
        } else {
            shape_by_buffer.insert(buffer_id, shape.to_vec());
        }
    }
    Ok(shape_by_buffer)
}

/// Merge a slot's facts onto an existing unified buffer under one id: the
/// role merge (a trainable-parameter slot forces `InOut`) and the independent
/// resource-state axes (`written` / `consumed` / `readwrite` / `param`).
/// Shared by local-identity and compatibility-based joins so their aggregate flags agree.
/// A present shape fills only an absent one; the later per-buffer reconciliation rejects
/// contradictions rather than silently replacing the first shape.
fn merge_slot_facts(
    entry: &mut ProgramBuffer,
    role: BufferRole,
    resource: &MirKernelResource,
    shape: Option<&[u64]>,
    is_param_input: bool,
    is_source_input: bool,
) {
    entry.role = if is_param_input {
        BufferRole::InOut
    } else {
        merge_buffer_roles(entry.role, role)
    };
    if entry.shape.is_none() {
        entry.shape = shape.map(<[u64]>::to_vec);
    }
    entry.written |= matches!(
        resource.access,
        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
    );
    entry.consumed |= resource.access == MirKernelResourceAccess::Read;
    entry.readwrite |= resource.access == MirKernelResourceAccess::ReadWrite;
    entry.param |= is_param_input;
    entry.source |= is_source_input;
}

/// The buffer name for a storage slot: the kernel source function's param /
/// local name when the slot names one, else the role-based fallback.
fn buffer_slot_name(
    function: &MirFunction,
    interner: &Interner,
    resource: &MirKernelResource,
) -> String {
    let field_suffix = resource
        .source_field()
        .map(|field| format!(".{}", interner.resolve(field)));
    if let Some(local) = resource.source_local {
        if let Some(name) = function
            .params
            .iter()
            .find(|param| param.local == local)
            .and_then(|param| param.name)
            .map(|symbol| interner.resolve(symbol).to_owned())
        {
            return match field_suffix {
                Some(suffix) => format!("{name}{suffix}"),
                None => name,
            };
        }
        if let Some(name) = function
            .locals
            .iter()
            .find(|local_info| local_info.id == local)
            .and_then(|local_info| local_info.name)
            .map(|symbol| interner.resolve(symbol).to_owned())
        {
            return match field_suffix {
                Some(suffix) => format!("{name}{suffix}"),
                None => name,
            };
        }
    }
    match resource.role {
        MirKernelResourceRole::Input => format!("input_{}", resource.binding),
        MirKernelResourceRole::Output => format!("output_{}", resource.binding),
    }
}

/// Select a new semantic value's origin from the slot's carried identity.
/// A source local records `(function, local)` independently of spelling. Flattened class fields
/// carry distinct synthetic labels so distinct fields of one parameter never share an origin.
/// Without a source local, an ABI input uses `HostInput` and an ABI output uses a buffer-specific
/// synthetic label.
fn value_origin(
    function: &MirFunction,
    resource: &MirKernelResource,
    buffer_id: BufferId,
) -> SemanticValueOrigin {
    if let (Some(local), Some(field)) = (resource.source_local, resource.source_field()) {
        SemanticValueOrigin::Synthetic {
            label: format!("fn-{}-local-{}-field-{}", function.id.0, local.0, field.0),
        }
    } else if let Some(local) = resource.source_local {
        SemanticValueOrigin::MirLocal {
            function: function.id,
            local: local.0,
        }
    } else if resource.role == MirKernelResourceRole::Input {
        SemanticValueOrigin::HostInput
    } else {
        SemanticValueOrigin::Synthetic {
            label: format!("buffer-{}", buffer_id.0),
        }
    }
}

// ---------------------------------------------------------------------------
// Launch ordering and lifetime/result/semantics derivation
// ---------------------------------------------------------------------------

/// Topologically order retained value-flow edges plus unopposed host call-order constraints.
/// Launch IDs and kernel indices remain unchanged; only execution positions change. The caller
/// supplies unique launch IDs and valid kernel references, as established by construction here.
///
/// `excluded_buffers` carries persistent training inputs whose writes feed later iterations.
/// Host loop carries are excluded for the same reason. A writer known to follow an initial read
/// cannot produce that read's value and adds no value-flow edge; a corresponding host-order
/// constraint still preserves the read before the overwrite. Missing host evidence leaves the
/// candidate value flow in place. Opposing order within one caller prevents that caller's
/// unopposed-order witness, while a separate caller can supply its own witness. Orders from
/// multiple callers remain scoped semantic facts, not a single flat launch schedule.
///
/// # Errors
/// A cycle in retained precedences fails closed. Orders from distinct callers are validated in
/// their own region scopes rather than unioned here. Return a raw cycle for the caller to turn
/// into a [`DependencyCycleWitness`]. This does not mean that a source host loop cannot terminate.
#[doc(hidden)]
pub fn dependency_ordered_launches(
    program: &DeviceProgram,
    excluded_buffers: &[BufferId],
    wiring: &HostWiring,
) -> Result<Vec<LaunchUnit>, OrderCycle> {
    let edges = retained_value_flows(program, excluded_buffers, wiring);
    // Keep the first flow per pair so an extracted cycle can name the buffer that closes it.
    let mut edge_source: BTreeMap<(LaunchId, LaunchId), super::DataFlowPair> = BTreeMap::new();
    let mut ordering_edges: BTreeSet<(LaunchId, LaunchId)> = BTreeSet::new();
    for edge in &edges {
        edge_source
            .entry((edge.producer, edge.consumer))
            .or_insert(*edge);
        ordering_edges.insert((edge.producer, edge.consumer));
    }
    // A flat launch vector has no caller context. Retain a global order only when the hazard
    // facts belong to at most one caller; a union cycle across callers is not a contradiction and
    // must not erase or partially linearize the caller-scoped facts used by scoped consumers.
    let host_order_dependencies = retained_host_order_dependencies(program, wiring);
    // Loop traces have their own launch IDs and closed storage, so their local hazards
    // remain valid even when unrelated declaration-based caller orders cannot be unioned.
    let trace_order = |dependency: &LaunchOrderDependency| {
        program.loop_launches.contains_key(&dependency.before)
            && program.loop_launches.contains_key(&dependency.after)
    };
    let caller_scopes: BTreeSet<_> = host_order_dependencies
        .iter()
        .filter(|dependency| !trace_order(dependency))
        .map(|dependency| dependency.caller)
        .collect();
    for dependency in &host_order_dependencies {
        if caller_scopes.len() <= 1 || trace_order(dependency) {
            ordering_edges.insert((dependency.before, dependency.after));
        }
    }
    let mut indegree: BTreeMap<LaunchId, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<LaunchId, Vec<LaunchId>> = BTreeMap::new();
    for launch in &program.launches {
        indegree.insert(launch.id, 0);
    }
    for &(producer, consumer) in &ordering_edges {
        if producer == consumer {
            continue;
        }
        *indegree.entry(consumer).or_insert(0) += 1;
        dependents.entry(producer).or_default().push(consumer);
    }
    // Seed Kahn's FIFO queue in declaration order for deterministic tie-breaking. Newly ready
    // dependents are appended; there is no global declaration-order guarantee for all unrelated
    // launches. Every retained predecessor must be emitted before its dependent becomes ready.
    let mut ready: VecDeque<LaunchId> = program
        .launches
        .iter()
        .filter(|launch| indegree.get(&launch.id).copied().unwrap_or(0) == 0)
        .map(|launch| launch.id)
        .collect();
    let mut ordered: Vec<LaunchId> = Vec::with_capacity(program.launches.len());
    while let Some(id) = ready.pop_front() {
        ordered.push(id);
        if let Some(consumers) = dependents.get(&id) {
            for &consumer in consumers {
                if let Some(count) = indegree.get_mut(&consumer) {
                    *count -= 1;
                    if *count == 0 {
                        ready.push_back(consumer);
                    }
                }
            }
        }
    }
    if ordered.len() != program.launches.len() {
        return Err(extract_order_cycle(
            &program.launches,
            &dependents,
            &edge_source,
        ));
    }
    let mut position: BTreeMap<LaunchId, usize> = BTreeMap::new();
    for (index, id) in ordered.iter().enumerate() {
        position.insert(*id, index);
    }
    let mut sorted = program.launches.clone();
    sorted.sort_by_key(|launch| position.get(&launch.id).copied().unwrap_or(usize::MAX));
    Ok(sorted)
}

/// Use generation-aware flows where there is an exact iteration trace. The remaining
/// registry pairs still need the legacy exclusions and cycle checks; a trace in one loop
/// cannot discharge an uncertain edge in some other part of the program.
fn retained_value_flows(
    program: &DeviceProgram,
    excluded_buffers: &[BufferId],
    wiring: &HostWiring,
) -> Vec<super::DataFlowPair> {
    let (mut flows, _) = program.loop_value_flows();
    flows.extend(
        program
            .buffer_registry()
            .data_flow_pairs()
            .into_iter()
            .filter(|edge| !excluded_buffers.contains(&edge.buffer))
            .filter(|edge| {
                match (
                    program.loop_launches.get(&edge.producer),
                    program.loop_launches.get(&edge.consumer),
                ) {
                    (Some(first), Some(second)) => {
                        loop_occurrences::trace_positions(first, second).is_none()
                    }
                    _ => true,
                }
            })
            .filter(|edge| !is_loop_carried_edge(program, wiring, edge))
            .filter(|edge| !write_follows_initial_read(program, wiring, edge)),
    );
    flows
}

/// Retain caller-scoped order only for launch pairs sharing a buffer with at least one writer.
/// The host-order candidate helper performs the storage filter; this function adds call-order
/// evidence and translates selected functions to launch IDs without creating value-flow facts.
#[doc(hidden)]
pub fn retained_host_order_dependencies(
    program: &DeviceProgram,
    wiring: &HostWiring,
) -> Vec<LaunchOrderDependency> {
    let launch_functions: BTreeMap<LaunchId, MirFunctionId> = program
        .launches
        .iter()
        .filter_map(|launch| {
            program
                .kernels
                .get(launch.kernel_index)
                .map(|kernel| (launch.id, kernel.function))
        })
        .collect();
    host_order_candidate_pairs(program)
        .into_iter()
        .flat_map(|(before, after)| {
            if let (Some(first), Some(second)) = (
                program.loop_launches.get(&before),
                program.loop_launches.get(&after),
            ) && let Some((first_position, second_position)) =
                loop_occurrences::trace_positions(first, second)
            {
                return if first_position < second_position {
                    vec![LaunchOrderDependency {
                        caller: first.caller,
                        before,
                        after,
                    }]
                } else {
                    Vec::new()
                };
            }
            let (Some(&before_function), Some(&after_function)) =
                (launch_functions.get(&before), launch_functions.get(&after))
            else {
                return Vec::new();
            };
            wiring
                .unopposed_callers(before_function, after_function)
                .into_iter()
                .map(move |caller| LaunchOrderDependency {
                    caller,
                    before,
                    after,
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Return directed candidate pairs for host ordering, indexed by buffer identity.
///
/// Read/read sharing is not a hazard. A shared buffer contributes both directed pairs only when
/// at least one launch writes it; disjoint launches are never compared by the host-order pass.
/// Repeated slots are coalesced and self-pairs omitted. Content versions are not distinguished,
/// because writes to any version still share storage. Missing kernel references are skipped;
/// empty or read-only-only programs produce no candidates. No call-order evidence is tested here.
#[must_use]
#[doc(hidden)]
pub fn host_order_candidate_pairs(program: &DeviceProgram) -> BTreeSet<(LaunchId, LaunchId)> {
    let mut accesses: BTreeMap<BufferId, BTreeMap<LaunchId, bool>> = BTreeMap::new();
    for launch in &program.launches {
        let Some(resources) = program.launch_resources(launch) else {
            continue;
        };
        for resource in resources {
            let writes = matches!(
                resource.access,
                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
            );
            accesses
                .entry(resource.buffer.id)
                .or_default()
                .entry(launch.id)
                .and_modify(|already_writes| *already_writes |= writes)
                .or_insert(writes);
        }
    }

    let mut candidates = BTreeSet::new();
    for launches in accesses.values() {
        for (&writer, &writes) in launches {
            if !writes {
                continue;
            }
            for &other in launches.keys() {
                if writer != other {
                    candidates.insert((writer, other));
                    candidates.insert((other, writer));
                }
            }
        }
    }
    candidates
}

/// The raw cycle extracted when the launch ordering fails: the launch path
/// of the loop, and the first edge on it backed by an inter-kernel data-flow
/// pair (the buffer that names the loop), when one exists.
#[doc(hidden)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OrderCycle {
    /// The cycle's launches in edge order (`launches[0] → launches[1] → … →
    /// launches[0]`).
    launches: Vec<LaunchId>,
    /// The first cycle edge with a data-flow source, or `None` for a host-order-only cycle.
    flow_edge: Option<super::DataFlowPair>,
}

/// Extract a deterministic cycle after Kahn's algorithm fails to emit all launches.
/// Its unprocessed subgraph must contain a cycle, but this walk searches the complete graph:
/// acyclic prefixes finish harmlessly. Starts follow launch declaration order and successors
/// follow numeric ID order, independent of edge insertion order. `edge_source` annotates only
/// value-flow edges, so a cycle made entirely of host constraints has no buffer witness.
fn extract_order_cycle(
    launches: &[LaunchUnit],
    dependents: &BTreeMap<LaunchId, Vec<LaunchId>>,
    edge_source: &BTreeMap<(LaunchId, LaunchId), super::DataFlowPair>,
) -> OrderCycle {
    // Sorted successor lists keep the walk independent of insertion order.
    let sorted_dependents: BTreeMap<LaunchId, BTreeSet<LaunchId>> = dependents
        .iter()
        .map(|(launch, list)| (*launch, list.iter().copied().collect::<BTreeSet<_>>()))
        .collect();
    let mut visited: BTreeSet<LaunchId> = BTreeSet::new();
    for start in launches {
        let mut path: Vec<LaunchId> = Vec::new();
        if let Some(cycle) = cycle_from(start.id, &sorted_dependents, &mut visited, &mut path) {
            let mut pairs: Vec<(LaunchId, LaunchId)> =
                cycle.windows(2).map(|pair| (pair[0], pair[1])).collect();
            if let (Some(&first), Some(&last)) = (cycle.first(), cycle.last()) {
                pairs.push((last, first));
            }
            let flow_edge = pairs.iter().find_map(|pair| edge_source.get(pair).copied());
            return OrderCycle {
                launches: cycle,
                flow_edge,
            };
        }
    }
    // Unreachable: Kahn's algorithm left unorderable launches, so the
    // remaining subgraph holds a cycle. Keep a degenerate witness rather
    // than panicking on a defense-in-depth path.
    OrderCycle {
        launches: launches
            .first()
            .map(|launch| vec![launch.id])
            .unwrap_or_default(),
        flow_edge: None,
    }
}

/// Find the first DFS back edge, returning its cycle in edge order without repeating the start.
/// `path` is the active branch; `visited` includes every entered node, both active and finished.
/// Test the active-path map first so an edge to an active node is not mistaken for a finished
/// visit. A missing successor row is a leaf, and successors follow `BTreeSet` order.
///
/// Callers normally start with an empty path and may reuse `visited` across acyclic traversals
/// of the same graph. `None` leaves no newly pushed path entries; `Some` leaves the active branch
/// intact for the caller to discard. An already active start immediately returns that path suffix.
///
/// An explicit frame stack avoids overflowing the thread stack on deep launch chains. A map of
/// active path positions makes membership lookup logarithmic rather than scanning a path at each
/// edge, avoiding quadratic path scans on long chains.
#[doc(hidden)]
pub fn cycle_from(
    launch: LaunchId,
    dependents: &BTreeMap<LaunchId, BTreeSet<LaunchId>>,
    visited: &mut BTreeSet<LaunchId>,
    path: &mut Vec<LaunchId>,
) -> Option<Vec<LaunchId>> {
    // Rebuild active path positions from the caller's branch so the two representations agree.
    // Ordered lookup avoids a linear scan for every successor on deep paths.
    let mut on_path: BTreeMap<LaunchId, usize> = path
        .iter()
        .enumerate()
        .map(|(index, &node)| (node, index))
        .collect();
    // Frame stack: the grey node and the successors not yet walked.
    let mut stack: Vec<(LaunchId, std::vec::IntoIter<LaunchId>)> = Vec::new();
    if on_path.contains_key(&launch) {
        let position = on_path[&launch];
        return Some(path[position..].to_vec());
    }
    if !visited.insert(launch) {
        return None;
    }
    let enter = |node: LaunchId,
                 on_path: &mut BTreeMap<LaunchId, usize>,
                 path: &mut Vec<LaunchId>,
                 stack: &mut Vec<(LaunchId, std::vec::IntoIter<LaunchId>)>| {
        on_path.insert(node, path.len());
        path.push(node);
        let successors = dependents
            .get(&node)
            .into_iter()
            .flatten()
            .copied()
            .collect::<Vec<_>>();
        stack.push((node, successors.into_iter()));
    };
    enter(launch, &mut on_path, path, &mut stack);
    while let Some(frame) = stack.last_mut() {
        let Some(next) = frame.1.next() else {
            let Some((finished, _)) = stack.pop() else {
                path.clear();
                on_path.clear();
                return None;
            };
            on_path.remove(&finished);
            path.pop();
            continue;
        };
        if let Some(&position) = on_path.get(&next) {
            return Some(path[position..].to_vec());
        }
        if visited.contains(&next) {
            continue;
        }
        visited.insert(next);
        enter(next, &mut on_path, path, &mut stack);
    }
    None
}

/// Build the dependency-cycle witness of an extracted order cycle: the two
/// kernel calls of the first data-flow edge (or of the first cycle edge when
/// no buffer names the loop), each with its source name and first host call
/// site. Spans of calls outside the package entry function are carried
/// unqualified: the MIR names no file, and an imported span must never be
/// attached to the entry file. A missing launch/function uses `MirFunctionId(0)` with no name or
/// host call; a missing buffer registry row falls back to its numeric ID as the display name.
fn cycle_witness(
    validated: &ValidatedMir<'_>,
    interner: &Interner,
    program: &DeviceProgram,
    wiring: &HostWiring,
    cycle: &OrderCycle,
) -> DependencyCycleWitness {
    let mir = validated.program();
    let entry =
        radix_mir::names::MirNames::new(mir, validated.validation().types.as_table(), interner)
            .entry_function()
            .map(|function| function.id);
    let call_site = |launch: LaunchId| -> CycleCallSite {
        let Some(function) = program
            .launches
            .iter()
            .find(|unit| unit.id == launch)
            .and_then(|unit| program.kernels.get(unit.kernel_index))
            .map(|kernel| kernel.function)
            .and_then(|id| mir.functions.iter().find(|f| f.id == id))
        else {
            return CycleCallSite {
                function: MirFunctionId(0),
                function_name: None,
                host_call: None,
            };
        };
        CycleCallSite {
            function: function.id,
            function_name: function
                .name
                .map(|symbol| interner.resolve(symbol).to_owned()),
            host_call: program
                .loop_launches
                .get(&launch)
                .and_then(|site| {
                    let caller = mir
                        .functions
                        .iter()
                        .find(|function| function.id == site.caller)?;
                    let block = caller.blocks.iter().find(|block| block.id == site.block)?;
                    Some(super::CycleHostCall {
                        host: site.caller,
                        span: block.statements.get(site.statement)?.span,
                        in_entry_function: entry == Some(site.caller),
                    })
                })
                .or_else(|| wiring.first_call(function.id, entry)),
        }
    };
    let (writer_launch, reader_launch) = match cycle.flow_edge.as_ref() {
        Some(edge) => (edge.producer, edge.consumer),
        None => (
            cycle.launches.first().copied().unwrap_or(LaunchId(0)),
            cycle.launches.get(1).copied().unwrap_or(LaunchId(0)),
        ),
    };
    let buffer = cycle.flow_edge.as_ref().map(|edge| {
        let name = program.buffer_registry().buffer(edge.buffer).map_or_else(
            || edge.buffer.0.to_string(),
            |entry| entry.identity.name.clone(),
        );
        (edge.buffer, name)
    });
    DependencyCycleWitness {
        buffer,
        writer: call_site(writer_launch),
        reader: call_site(reader_launch),
    }
}

/// Whether host call-order evidence classifies a candidate value flow as crossing iterations.
/// Resolve launch IDs back to source function IDs before querying `HostWiring::is_loop_carried`;
/// decomposition children share that source identity. Missing launch/kernel references yield
/// `false`, as does absent or opaque host evidence, so uncertainty does not silently remove
/// an edge.
fn is_loop_carried_edge(
    program: &DeviceProgram,
    wiring: &HostWiring,
    edge: &super::DataFlowPair,
) -> bool {
    let function_of = |launch: LaunchId| {
        program
            .launches
            .iter()
            .find(|unit| unit.id == launch)
            .and_then(|unit| program.kernels.get(unit.kernel_index))
            .map(|kernel| kernel.function)
    };
    match (function_of(edge.producer), function_of(edge.consumer)) {
        (Some(producer), Some(consumer)) => wiring.is_loop_carried(producer, consumer),
        _ => false,
    }
}

/// A write after a read defines a later generation; it cannot be that read's producer.
/// `is_before_unopposed` requires nonopaque, distinct functions and both RPO and CFG reachability
/// evidence in one host caller, without opposing order in that same caller. Evidence in other
/// callers does not veto that witness. Missing launch/function mappings return `false`.
fn write_follows_initial_read(
    program: &DeviceProgram,
    wiring: &HostWiring,
    edge: &super::DataFlowPair,
) -> bool {
    let function_of = |launch: LaunchId| {
        program
            .launches
            .iter()
            .find(|unit| unit.id == launch)
            .and_then(|unit| program.kernels.get(unit.kernel_index))
            .map(|kernel| kernel.function)
    };
    let (Some(writer), Some(reader)) = (function_of(edge.producer), function_of(edge.consumer))
    else {
        return false;
    };
    wiring.is_before_unopposed(reader, writer)
}

/// Whether a call reads the initial contents before any device write. Include the
/// zero-iteration path to a traced exit. Reads of an occurrence see its incoming
/// state even when another slot writes the same buffer.
fn first_access_reads_buffer(program: &DeviceProgram, buffer: BufferId) -> bool {
    let mut saw_iteration_access = false;
    for launch in &program.launches {
        let site = program.loop_launches.get(&launch.id);
        let repeating = site
            .and_then(|site| site.trace)
            .is_some_and(|trace| trace.phase == LoopLaunchPhase::Iteration);
        if repeating && saw_iteration_access {
            continue;
        }
        let Some(resources) = program.launch_resources(launch) else {
            continue;
        };
        let mut resources = resources
            .iter()
            .filter(|resource| resource.buffer.id == buffer);
        let Some(first) = resources.next() else {
            continue;
        };
        let reads = if site.is_some() {
            std::iter::once(first)
                .chain(resources)
                .any(|resource| resource.access != MirKernelResourceAccess::Write)
        } else {
            first.access == MirKernelResourceAccess::Read
        };
        if reads || !repeating {
            return reads;
        }
        // The first iteration access was a write. Only a call reached on the
        // zero-iteration path could still read the initial contents.
        saw_iteration_access = true;
    }
    false
}

/// Choose allocation lifetime from aggregate buffer facts, independently of its role.
/// Persistent parameters and read-write state take precedence over gradient scratch, then
/// read-only buffers persist and written/consumed intermediates are per-step, except returned
/// permutation tuple fields, which remain observable even when a later stage reads them. Among remaining
/// written finals, the selected training observation is an observation point; other training
/// finals are per-step, while ordinary finals are observation points. A missing training
/// observation therefore promotes no final solely on its shape or name.
fn unified_lifetime(
    entry: &ProgramBuffer,
    training_program: bool,
    per_step_observation: Option<BufferId>,
) -> BufferLifetime {
    if entry.param || entry.loop_carried {
        return BufferLifetime::PerProgram;
    }
    if entry.readwrite {
        return BufferLifetime::PerProgram;
    }
    if entry.gradient {
        return BufferLifetime::PerStep;
    }
    // A per-step source sits before the read-only arm: a source input is read-only, so the
    // read-only `PerProgram` arm would freeze step-0 source data for every step. The gradient
    // arm above already gives inputs `PerStep`, and `param` is narrower than any input, so the
    // first arms never claim a source (source locals are disjoint from persistent locals by
    // recognition).
    if entry.source {
        return BufferLifetime::PerStep;
    }
    if !entry.written {
        BufferLifetime::PerProgram
    } else if entry.returned_view && !training_program {
        BufferLifetime::ObservationPoint
    } else if entry.consumed {
        BufferLifetime::PerStep
    } else if Some(entry.id) == per_step_observation {
        BufferLifetime::ObservationPoint
    } else if training_program {
        BufferLifetime::PerStep
    } else {
        BufferLifetime::ObservationPoint
    }
}

/// Find the last write/read-write launch in execution order for final observation.
/// `None` means no launch writes this buffer. Execution order determines the observed write.
fn producing_launch(program: &DeviceProgram, buffer: BufferId) -> Option<LaunchId> {
    let mut produced: Option<LaunchId> = None;
    for launch in &program.launches {
        let Some(resources) = program.launch_resources(launch) else {
            continue;
        };
        if resources.iter().any(|resource| {
            resource.buffer.id == buffer
                && matches!(
                    resource.access,
                    MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                )
        }) {
            produced = Some(launch.id);
        }
    }
    produced
}

/// Declare observation-eligible written buffers in buffer-registration order.
/// Each row names the last writing launch and its content version;
/// this is distinct from the semantic generation counter. Buffers with no writer are omitted.
/// Cadence follows training selection and aggregate state, never a buffer shape or name:
///
/// - with training facts, the selected observation is `PerStep`; persistent parameters,
///   linked gradients, and unconsumed pure outputs are `EndOfRun`;
/// - without training facts, only `ObservationPoint`-lifetime finals are `PerStep` results.
///
/// The caller later validates cadence against allocation lifetime.
fn declared_result_rows(
    program: &DeviceProgram,
    buffers: &[ProgramBuffer],
    training_program: bool,
    per_step_observation: Option<BufferId>,
    train_step_gradients: &BTreeSet<BufferId>,
) -> Vec<ResultBuffer> {
    let mut rows = Vec::new();
    for buffer in buffers {
        let Some(produced_by) = producing_launch(program, buffer.id) else {
            continue;
        };
        let lifetime = unified_lifetime(buffer, training_program, per_step_observation);
        let cadence = if training_program {
            if Some(buffer.id) == per_step_observation {
                // The declared per-step observation — the loss.
                ObservationCadence::PerStep
            } else if buffer.param
                || train_step_gradients.contains(&buffer.id)
                || (buffer.role == BufferRole::Output && buffer.written && !buffer.consumed)
            {
                // The final forward / final gradients / final params.
                ObservationCadence::EndOfRun
            } else {
                continue;
            }
        } else if lifetime == BufferLifetime::ObservationPoint {
            ObservationCadence::PerStep
        } else {
            continue;
        };
        rows.push(ResultBuffer {
            buffer: BufferIdentity {
                id: buffer.id,
                name: buffer.name.as_str().to_owned(),
                role: buffer.role,
                storage: MirTensorStorageLayout::DeviceHandle,
                lifetime,
            },
            version: program
                .launches
                .iter()
                .find(|launch| launch.id == produced_by)
                .and_then(|launch| program.launch_resources(launch))
                .and_then(|resources| {
                    resources.iter().find(|resource| {
                        resource.buffer.id == buffer.id
                            && resource.access != MirKernelResourceAccess::Read
                    })
                })
                .expect("producing launch writes the result")
                .version
                .clone(),
            role: buffer.role,
            produced_by,
            cadence,
        });
    }
    rows
}

/// Construct the semantic sidecar after launch ordering and buffer unification.
/// Each buffer receives one value and binding with the same numeric ID; every write/read-write
/// resource advances a separate per-buffer generation in execution order. The counter saturates
/// at `u32::MAX`; validation rejects repeated value/generation pairs if another write follows.
///
/// Dependencies use the same persistent/carry/initial-read exclusions as ordering, but omit pure
/// host sequencing constraints. Roots have no incoming retained value-flow edge. All companion
/// relations are copied losslessly, not just device-resident rows.
///
/// Initialization is host-provided for persistent parameters, first-read buffers, and unwritten
/// inputs; other read-write storage is zero-filled and other written storage is kernel-initialized.
/// Observations start empty and must be filled from declared results before coupled validation.
fn semantic_facts(
    program: &DeviceProgram,
    buffers: &[ProgramBuffer],
    companions: &MirCompanionMap,
    param_buffer_ids: &[BufferId],
    wiring: &HostWiring,
) -> DeviceSemantics {
    let values = buffers
        .iter()
        .map(|buffer| SemanticValue {
            id: SemanticValueId(buffer.id.0),
            name: buffer.name.as_str().to_owned(),
            element_ty: buffer.element_ty,
            element_count: buffer.element_count,
            origin: buffer.origin.clone(),
        })
        .collect::<Vec<_>>();
    let bindings = buffers
        .iter()
        .map(|buffer| ValueBinding {
            value: SemanticValueId(buffer.id.0),
            buffer: buffer.id,
        })
        .collect::<Vec<_>>();

    // Generations in EXECUTION order: a later write is a new generation,
    // never another producer of the same generation.
    let mut generation_by_buffer: BTreeMap<BufferId, u32> = BTreeMap::new();
    let mut generations = Vec::new();
    for launch in &program.launches {
        let Some(resources) = program.launch_resources(launch) else {
            continue;
        };
        let mut written = BTreeSet::new();
        for resource in resources {
            if !matches!(
                resource.access,
                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
            ) || (program.loop_launches.contains_key(&launch.id)
                && !written.insert(resource.buffer.id))
            {
                continue;
            }
            let entry = generation_by_buffer.entry(resource.buffer.id).or_default();
            *entry = entry.saturating_add(1);
            generations.push(ValueGeneration {
                value: SemanticValueId(resource.buffer.id.0),
                generation: *entry,
                element_ty: resource.version.element_ty,
                element_count: resource.version.element_count,
                produced_by: launch.id,
            });
        }
    }

    // Persistent trainable-parameter state: the step's write feeds the NEXT
    // step's read — excluded from this step's dependency graph.
    // A launch can bind the same buffer in multiple resource slots. The registry
    // preserves those occurrences, but the semantic graph has one edge per
    // producer/consumer/buffer/version, regardless of the number of slots.
    let mut seen = std::collections::HashSet::new();
    let dependencies: Vec<DependencyEdge> = retained_value_flows(program, param_buffer_ids, wiring)
        .into_iter()
        .filter(|pair| seen.insert(*pair))
        .map(|pair| DependencyEdge {
            producer: pair.producer,
            consumer: pair.consumer,
            buffer: pair.buffer,
            version: pair.version,
        })
        .collect();
    let roots = program
        .launches
        .iter()
        .map(|launch| launch.id)
        .filter(|launch| !dependencies.iter().any(|edge| edge.consumer == *launch))
        .collect();
    let relations: Vec<LosslessMirCompanionEntry> = companions.iter().cloned().collect();
    let initializations = buffers
        .iter()
        .map(|buffer| {
            let policy = if buffer.param || first_access_reads_buffer(program, buffer.id) {
                InitializationPolicy::HostProvided
            } else if buffer.readwrite {
                InitializationPolicy::ZeroFill
            } else if !buffer.written {
                InitializationPolicy::HostProvided
            } else {
                InitializationPolicy::KernelInitialized
            };
            InitializationFact {
                buffer: buffer.id,
                policy,
            }
        })
        .collect();

    DeviceSemantics {
        resident_steps: Vec::new(),
        values,
        bindings,
        generations,
        roots,
        dependencies,
        ordering_dependencies: retained_host_order_dependencies(program, wiring),
        relations,
        initializations,
        observations: Vec::new(),
    }
}

/// Describe recognizable callers for a lane-kernel refusal without changing admission policy.
/// Unlike the host launch scan, diagnostics include definition/closure callees and `TryCall` in
/// any caller. Spans are byte offsets; with no matching call site, report only the kernel name.
fn lane_kernel_call_context(
    function: &MirFunction,
    program: &radix_mir::MirProgram,
    interner: &Interner,
) -> String {
    let kernel_name = function.name.map_or_else(
        || format!("function {}", function.id.0),
        |name| interner.resolve(name).to_owned(),
    );
    let targets_kernel = |callee: &MirCallee| match callee {
        MirCallee::Function(id)
        | MirCallee::Value(MirOperand::Constant(MirConstant::Function(id))) => *id == function.id,
        MirCallee::Definition { source, .. } => function.source == Some(*source),
        MirCallee::Closure(closure) => closure.function == function.id,
        MirCallee::Value(_) => false,
    };
    let mut call_sites = Vec::new();
    for caller in &program.functions {
        let caller_name = caller.name.map_or_else(
            || format!("function {}", caller.id.0),
            |name| interner.resolve(name).to_owned(),
        );
        for block in &caller.blocks {
            for statement in &block.statements {
                let MirStatementKind::Call { callee, .. } = &statement.kind else {
                    continue;
                };
                if targets_kernel(callee) {
                    call_sites.push(format!(
                        "`{kernel_name}` called from `{caller_name}` at bytes {}..{}",
                        statement.span.start, statement.span.end
                    ));
                }
            }
            if let radix_mir::MirTerminatorKind::TryCall { callee, .. } = &block.terminator.kind
                && targets_kernel(callee)
            {
                call_sites.push(format!(
                    "`{kernel_name}` called from `{caller_name}` at bytes {}..{}",
                    block.terminator.span.start, block.terminator.span.end
                ));
            }
        }
    }
    if call_sites.is_empty() {
        format!("kernel `{kernel_name}`")
    } else {
        call_sites.join("; ")
    }
}

/// Find the common workgroup width required by nested reductions in a lane body.
///
/// Nested nodes share one physical workgroup, so mismatched widths or invalid widths are rejected
/// at plan construction instead of producing a launch whose barriers cannot be satisfied.
fn nested_reduce_workgroup(function: &MirFunction) -> Result<Option<u32>, String> {
    let mut width = None;
    for statement in function.blocks.iter().flat_map(|block| &block.statements) {
        let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
            continue;
        };
        let radix_mir::MirIntrinsic::ThreadReduce(filum) = &call.intrinsic else {
            continue;
        };
        if filum.form != radix_mir::MirFilumForm::Nested {
            continue;
        }
        if filum.lane_width == 0 || !filum.lane_width.is_power_of_two() {
            return Err(
                "nested reduction workgroup width must be a positive power of two".to_owned(),
            );
        }
        if width.is_some_and(|previous| previous != filum.lane_width) {
            // WHY: two fold sites in one body must agree; a group body's sites are
            // each checked against the group-owned width below.
            return Err(
                "nested reductions in one lane body must use a common workgroup width".to_owned(),
            );
        }
        width = Some(filum.lane_width);
    }
    Ok(width)
}

/// Resolve a lane-form grid plan using the lowered source identity, not a resource heuristic.
/// Returns `Ok(None)` when no parameter has `Lane` mode. A lane function must have a written
/// storage resource. Whole-grid reductions use their reduction node's source local and partial
/// layout; a nested reduce keeps the outer domain but replaces the launch with one cooperative
/// workgroup per outer coordinate at the node's lane width; other lane grids resolve the
/// carried domain local through parameter aliases to an ABI resource and its declared rank.
/// Runtime-sized dimensions are allowed if rank is known. An authored group region keeps the
/// same domain and rank and records its authored prefix count as `group_outer_axes`, selecting the
/// cooperative one-workgroup-per-coordinate launch.
///
/// # Errors
/// Returns explanatory detail when source identity, resource, rank, or reduction layout is
/// missing or unsupported. The caller wraps it in `KernelAbi` with kernel/call-site context.
fn lane_grid_plan(
    function: &MirFunction,
    signature: &MirKernelSignature,
    validation: &MirValidationContext<'_>,
    group_region: bool,
    head_product: bool,
    group_outer_axes: Option<u8>,
    lane_domain_local: Option<MirLocalId>,
    lane_domain_field: Option<Symbol>,
) -> Result<Option<CollectionKernelPlan>, String> {
    if !function
        .params
        .iter()
        .any(|param| param.mode == MirParamMode::Lane)
    {
        return Ok(None);
    }
    let resources: Vec<_> = signature
        .resources_by_binding()
        .filter(|resource| resource.kind == MirKernelResourceKind::StorageBuffer)
        .collect();
    if !resources
        .iter()
        .any(|resource| resource.access != MirKernelResourceAccess::Read)
    {
        return Err("lane kernel has no written tensor resource".to_owned());
    }
    // Nested reductions share the outer lane body's physical workgroup. Carry their common width
    // into launch planning, and refuse unsupported mixtures with a separate whole-grid launch.
    let nested_workgroup = nested_reduce_workgroup(function)?;
    if nested_workgroup.is_some() && radix_mir::abi::grid_reduce_node(function).is_some() {
        return Err("a lane kernel cannot combine top-level and nested reductions yet".to_owned());
    }
    // A group region is one cooperative launch over its own coordinates; a nested
    // lane site inside it was already refused by name in MIR lowering, and the
    // plan repeats the refusal so a hand-built body cannot reach a mis-launch.
    if group_region {
        if radix_mir::abi::grid_reduce_node(function).is_some() {
            return Err("a thread group region cannot carry a whole-grid reduction".to_owned());
        }
    }
    // A reduction's source is explicit because a kernel can bind unrelated read buffers.
    // Choosing the first reader would silently change the reduction's domain.
    if let Some((filum, source_local)) = radix_mir::abi::grid_reduce_node(function) {
        let source_resource = source_local
            .map(|local| {
                resources
                    .iter()
                    .position(|resource| resource.source_local == Some(local))
                    .ok_or_else(|| {
                        "grid reduce source tensor has no storage-buffer resource".to_owned()
                    })
            })
            .transpose()?;
        let virtual_extents = filum
            .virtual_domain
            .as_ref()
            .map(|domain| domain.extents.clone());
        let rank = u8::try_from(
            virtual_extents
                .as_ref()
                .map_or(filum.coordinates.len(), Vec::len),
        )
        .ok()
        .filter(|rank| *rank > 0)
        .ok_or_else(|| "grid reduce source tensor has no static rank".to_owned())?;
        let partial_layout = radix_mir::abi::grid_reduce_partial_layout(filum, validation)
            .map_err(|error| error.message)?;
        return Ok(Some(CollectionKernelPlan::GridReduce {
            source_resource,
            virtual_extents,
            result_presence: filum.virtual_domain.as_ref().and_then(|domain| {
                (!domain.has_fallback
                    && matches!(
                        filum.op,
                        radix_mir::MirReduceOp::Min
                            | radix_mir::MirReduceOp::Max
                            | radix_mir::MirReduceOp::ArgMin
                            | radix_mir::MirReduceOp::ArgMax
                    ))
                .then(|| "virtual_result_presence".to_owned())
            }),
            rank,
            group_shape: filum.group.as_ref().map(|group| group.dimensions.clone()),
            workgroup: crate::kernel_plan::GRID_REDUCE_WORKGROUP,
            partials_cap: crate::kernel_plan::GRID_REDUCE_PARTIALS_CAP,
            partial_layout,
        }));
    }
    let head_axes = if head_product {
        lane_head_plan::head_axes(function, &resources)?
            .ok_or_else(|| "lane head is missing its product guard".to_owned())?
    } else {
        Vec::new()
    };
    let (source_resource, rank) = if let Some(local) = lane_domain_local {
        let local = radix_mir::abi::ParameterAliases::new(function).resolve(local);
        let (index, source) = resources
            .iter()
            .enumerate()
            .find(|(_, resource)| {
                resource.source_local == Some(local) && resource.source_field() == lane_domain_field
            })
            .ok_or_else(|| "lane-domain source has no storage-buffer resource".to_owned())?;
        let rank = radix_mir::class_param::resource_tensor_type(
            source.source_local,
            source.source_field(),
            function,
            validation,
        )
        .and_then(|ty| tensor_param_rank(ty, validation))
        .and_then(|rank| u8::try_from(rank).ok())
        .filter(|rank| *rank > 0)
        .ok_or_else(|| "lane kernel source tensor has no static rank".to_owned())?;
        (Some(index), rank)
    } else {
        let rank = u8::try_from(head_axes.len())
            .ok()
            .filter(|rank| *rank > 0)
            .ok_or_else(|| "source-free lane kernel has no domain axes".to_owned())?;
        (None, rank)
    };
    let group_outer_axes = if group_region {
        Some(
            group_outer_axes
                .filter(|axes| *axes > 0 && *axes <= rank)
                .ok_or_else(|| {
                    "thread group axis count must be a nonempty source prefix".to_owned()
                })?,
        )
    } else {
        None
    };
    // A strict-prefix group's folds are serial row folds at the group-owned width: the plan
    // carries no nested launch, and every fold site must declare that width. A full-rank group
    // body still carries no fold.
    let nested_workgroup = match (group_outer_axes, nested_workgroup) {
        (Some(axes), Some(_)) if axes < rank => {
            for statement in function.blocks.iter().flat_map(|block| &block.statements) {
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    continue;
                };
                if let radix_mir::MirIntrinsic::ThreadReduce(filum) = &call.intrinsic
                    && filum.form == radix_mir::MirFilumForm::Nested
                    && filum.lane_width != crate::kernel_plan::GRID_REDUCE_WORKGROUP
                {
                    return Err(
                        "a thread group fold must declare the grid reduce workgroup width"
                            .to_owned(),
                    );
                }
            }
            None
        }
        (Some(_), Some(_)) => {
            return Err("a thread group region cannot carry a nested lane reduction".to_owned());
        }
        (_, nested_workgroup) => nested_workgroup,
    };
    if !head_axes.is_empty() && (group_region || nested_workgroup.is_some()) {
        return Err("a lockstep lane head has no cooperative launch form".to_owned());
    }
    Ok(Some(CollectionKernelPlan::LaneGrid {
        source_resource,
        rank,
        nested_workgroup,
        group_outer_axes,
        head_axes,
    }))
}

/// Recognize a sequential, void compute body through the ABI's single-lane-form predicate.
/// Called only after recipe, scan, and lane-grid planning found no plan. One lane executes the
/// whole body, so dispatch coverage is not one lane per output element. `None` leaves the
/// caller's elementwise fallback available.
fn single_lane_plan(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Option<CollectionKernelPlan> {
    (MirKernelSignature::is_single_lane_form(function, validation)
        || MirKernelSignature::is_read_only_kernel_form(function, validation))
    .then_some(CollectionKernelPlan::SingleLane)
}

/// The axis count of a tensor parameter's declared shape, whatever its
/// dimensions are: a runtime-extent axis (`_`, a `size` generic) still counts,
/// which `kernel_param_shape` (literal dimensions only) cannot answer. Aliases are followed;
/// `None` denotes a non-tensor or an index expression without a recognized rank. A tuple shape
/// with no axes yields `Some(0)` here, which lane-grid planning rejects.
fn tensor_param_rank(ty: MirType, validation: &MirValidationContext<'_>) -> Option<usize> {
    match validation.types.get(ty.semantic_id()) {
        Type::Tensor(_, shape) => match validation.types.get_index(*shape) {
            IndexExpr::Literal(_) => Some(1),
            IndexExpr::Tuple(dims) => Some(dims.len()),
            _ => None,
        },
        Type::Alias(_, target) => tensor_param_rank(MirType::semantic(*target), validation),
        _ => None,
    }
}

#[cfg(test)]
#[path = "constructor_subchain_leaf_test.rs"]
mod subchain_leaf_test;

#[cfg(test)]
#[path = "constructor_version_shape_test.rs"]
mod version_shape_test;
