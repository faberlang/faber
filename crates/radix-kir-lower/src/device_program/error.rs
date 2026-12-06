//! Structured failures for device-program construction and validation consumers.
//!
//! This module owns [`DeviceProgramError`], dependency-cycle witnesses, and diagnostic formatting,
//! including readable buffer, launch, and prepared-region IDs. Checks live in `program.rs`,
//! `helpers.rs`, `device_semantics`, and `device_program_plans`; ABI/plan construction failures are
//! wrapped separately by `DeviceProgramBuildError` in `constructor.rs`. Errors retain failed
//! invariants and relevant IDs or conflicting facts, not a repaired program. Cycle witnesses also
//! retain best-effort host-call spans, whose source-file provenance must be handled separately.
//!
//! Buffer, launch, and semantic-value IDs belong to one device program; MIR function IDs belong to
//! its source MIR program. Kernel and result indices address vectors, not these ID namespaces.
//! Content-version numbers and semantic generations are distinct even when their numbers match.
//! Optional witness fields preserve missing evidence instead of inventing a source location.
//!
//! Validators return these values to stop acceptance; this module performs no validation,
//! emits no diagnostics, and does no file or process I/O. Callers choose how to report a failure.
//! `Display` adds human-readable context without changing the structured payload; match variants
//! and fields rather than rendered prose. See `constructor.rs` for cycle-witness construction.

use super::types::{BufferId, BufferLifetime, BufferRole, LaunchId, ObservationCadence, RegionId};
use crate::device_semantics::{DependencyEdge, DeviceEffectBoundaryKind, SemanticValueId};
use crate::kernel_plan::PlanValidationError;
use radix_hir::DefId;
use radix_lexer::Span;
use radix_mir::MirFunctionId;
use radix_mir::abi::MirKernelResourceAccess;
use std::fmt;

/// One direct host `Call` statement selected as context for a dependency-cycle witness.
///
/// This identifies a syntactic occurrence, not a proven execution or the call that caused the
/// cycle. Construction keeps the first occurrence in MIR function/block/statement vector order,
/// including entry-unreachable blocks. The entry-function flag controls source qualification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CycleHostCall {
    /// The host function containing the call.
    pub host: MirFunctionId,
    /// The call statement's byte span (body-relative; the defining file is
    /// the host function's own source, which the MIR does not name).
    pub span: Span,
    /// Whether `host` is the package's entry function: the entry function
    /// is defined in the entry source file by construction, so the span is
    /// entry-file provenanced exactly when this holds. A span of any other
    /// host function may belong to an imported file and must never be
    /// attached to the entry file.
    pub in_entry_function: bool,
}

/// One kernel call named by a [`DependencyCycleWitness`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CycleCallSite {
    /// MIR function ID of the kernel the cycle's launch runs. The constructor's defensive
    /// unresolved-launch fallback uses `MirFunctionId(0)` with both optional fields absent;
    /// zero alone is not a missing-function sentinel.
    pub function: MirFunctionId,
    /// The kernel's source name resolved through the matching interner. `None` means no name is
    /// carried, including when the defensive fallback cannot resolve the launch to a function.
    pub function_name: Option<String>,
    /// First recognized direct host `Call` in MIR traversal order, not necessarily runtime order.
    /// `None` means no such occurrence was collected, or the launch could not be resolved.
    pub host_call: Option<CycleHostCall>,
}

/// A deterministic producer/consumer cycle witness: the buffer whose value
/// flows around the loop (when one edge of the loop names it) and the
/// writing and reading kernel calls on a selected edge of that cycle. This is diagnostic context,
/// not the complete cycle path or a claim that the two calls alone form a cycle.
///
/// Spans are byte ranges in each defining file's own coordinates. The MIR
/// carries no multi-file definition→path map, so a span is file-qualified
/// only through [`CycleHostCall::in_entry_function`]; anything else must be
/// reported without a file rather than guessed onto the entry file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DependencyCycleWitness {
    /// Buffer ID and logical name on the cycle's first selected data-flow edge. Construction uses
    /// the numeric buffer ID as text if no registry name is found. `None` means the extracted
    /// cycle carries host-order constraints only, so no buffer edge supplies a name.
    pub buffer: Option<(BufferId, String)>,
    /// Kernel on the selected edge's producer side; for a host-order-only cycle, the first
    /// cycle member. Does not imply that this call writes when no buffer edge is available.
    pub writer: CycleCallSite,
    /// Kernel on the selected edge's consumer side; for a host-order-only cycle, the second
    /// cycle member. Does not imply that this call reads when no buffer edge is available.
    pub reader: CycleCallSite,
}

/// A rejected device-program schema, semantic side table, prepared region, or device effect.
///
/// `DeviceProgram::validate` checks schema facts; `validate_with_semantics` additionally couples
/// resources and results to `DeviceSemantics`. Semantic and device-legality checks can return the
/// same enum independently. A variant describes the check that failed, not every defect in the
/// input: callers normally stop at the first error. No variant on its own qualifies an ID or span
/// for a different program or source file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DeviceProgramError {
    /// The program contains no kernel declarations.
    EmptyKernels,
    /// The program has kernels but no execution sequence.
    EmptyLaunches,
    /// A kernel entry name is empty or contains only whitespace.
    ///
    /// - `kernel`: Zero-based index into the program's kernel vector.
    EmptyEntryName { kernel: usize },
    /// A kernel plan failed its own structural validation.
    Plan {
        /// The underlying plan failure; this variant does not retain the kernel index.
        error: PlanValidationError,
    },
    /// A kernel repeats a `(group, binding)` resource slot.
    RepeatedBinding {
        /// Zero-based index of the kernel with duplicate slots.
        kernel: usize,
        /// ABI binding-group number containing the repeated slot.
        group: u32,
        /// ABI binding number repeated within that group.
        binding: u32,
    },
    /// A resource or result uses the reserved unset content version.
    ///
    /// - `buffer`: Program-local buffer whose version is unset.
    /// - `version`: Rejected content-version number; this check reports 0.
    ZeroVersion { buffer: BufferId, version: u32 },
    /// A slot access contradicts the buffer's program-wide role.
    RoleAccessMismatch {
        /// Program-local buffer whose access is incompatible.
        buffer: BufferId,
        /// Declared buffer role, distinct from an individual ABI slot's role.
        role: BufferRole,
        /// Rejected read, write, or read-write access of the resource slot.
        access: MirKernelResourceAccess,
    },
    /// A launch references a kernel vector index that does not exist.
    LaunchOutOfRange {
        /// Program-local ID of the launch carrying the reference.
        launch: LaunchId,
        /// Rejected zero-based kernel index, not a MIR function ID.
        kernel_index: usize,
        /// Kernel vector length; valid indices must be smaller than this value.
        kernel_count: usize,
    },
    /// Two positions in the execution sequence reuse one launch ID.
    ///
    /// - `launch`: Program-local launch ID that occurs more than once.
    RepeatedLaunchId { launch: LaunchId },
    /// A loop occurrence is absent, repeated, or does not match its kernel's storage ABI.
    InvalidLoopLaunch {
        /// The launch carrying the invalid occurrence.
        launch: LaunchId,
    },
    /// A result names a producing launch absent from the execution sequence.
    AbsentProducingLaunch {
        /// Zero-based index into the program's result vector.
        result: usize,
        /// Program-local launch ID claimed by that result.
        produced_by: LaunchId,
    },
    /// A result has an input-only role, which cannot describe a device readback.
    ///
    /// - `result`: Zero-based result index.
    /// - `role`: Rejected observation role; accepted roles are output and in-out.
    ResultRole { result: usize, role: BufferRole },
    /// A result's observation role differs from the role in its buffer identity.
    ResultBufferRoleMismatch {
        /// Zero-based index of the contradictory result row.
        result: usize,
        /// Role on the result row.
        role: BufferRole,
        /// Role carried in the result's buffer identity.
        buffer_role: BufferRole,
    },
    /// A result's observation cadence is incompatible with its allocation lifetime.
    /// `PerStep` requires `ObservationPoint`; `EndOfRun` requires `PerStep` or
    /// `PerProgram` storage.
    ResultCadenceMismatch {
        /// Zero-based result index.
        result: usize,
        /// Program-local buffer selected for readback.
        buffer: BufferId,
        /// Declared readback cadence.
        cadence: ObservationCadence,
        /// Allocation lifetime that cannot support the declared cadence.
        lifetime: BufferLifetime,
    },
    /// The result's named launch does not write its exact buffer/content-version pair.
    ResultNotProduced {
        /// Zero-based result index.
        result: usize,
        /// Existing launch claimed as the writer.
        produced_by: LaunchId,
        /// Program-local buffer that must be written.
        buffer: BufferId,
        /// Nonzero content version that must be written, not a semantic generation.
        version: u32,
    },
    /// References to one buffer ID disagree on name, role, storage, or lifetime.
    BufferIdentityConflict {
        /// Program-local buffer with contradictory identity facts.
        buffer: BufferId,
        /// Name of the identity field that disagrees.
        field: &'static str,
        /// Rendered field value from the first recorded reference.
        first: String,
        /// Rendered field value from the conflicting reference.
        second: String,
    },
    /// References to one buffer/content-version pair disagree on element type, count, or reduced
    /// projection. A changed shape requires a new content version. This check does not compare
    /// literal dimension vectors; rendered descriptions show only semantic type ID and count,
    /// not layout or projection.
    VersionShapeConflict {
        /// Program-local buffer whose version has contradictory facts.
        buffer: BufferId,
        /// Content-version number shared by both references.
        version: u32,
        /// Rendered element type/count of the first reference, even for a projection conflict.
        first: String,
        /// Rendered element type/count of the conflicting reference.
        second: String,
    },
    /// Rows for one semantic value ID disagree on name, element type/count, or origin.
    SemanticIdentityConflict {
        /// Program-local semantic value ID with contradictory facts.
        value: SemanticValueId,
        /// Name of the conflicting semantic identity field.
        field: &'static str,
        /// Rendered value from the first recorded row.
        first: String,
        /// Rendered value from the conflicting row.
        second: String,
    },
    /// Distinct semantic value IDs claim the same carried origin.
    SemanticOriginAliased {
        /// One of the distinct program-local semantic value IDs.
        first: SemanticValueId,
        /// The other value ID claiming that origin.
        second: SemanticValueId,
        /// Rendered shared origin, such as a function-local pair or synthetic label.
        origin: String,
    },
    /// A binding or generation names no declared semantic value.
    ///
    /// - `value`: Program-local semantic value ID absent from the value rows.
    AbsentSemanticValue { value: SemanticValueId },
    /// One semantic value is bound to distinct buffers; an identical repeated binding is allowed.
    RepeatedValueBinding {
        /// Semantic value ID with conflicting buffer assignments.
        value: SemanticValueId,
        /// One of the claimed program-local buffers, not necessarily the later one.
        buffer: BufferId,
    },
    /// Distinct semantic values are bound to one buffer.
    BufferHoldsMultipleValues {
        /// Program-local buffer claimed by both values.
        buffer: BufferId,
        /// One of the values bound to this buffer.
        first: SemanticValueId,
        /// The other semantic value ID bound to this buffer.
        second: SemanticValueId,
    },
    /// A logical write carries generation 0, the reserved unset sentinel.
    ///
    /// - `value`: Semantic value ID whose generation row is unset.
    UnsetValueGeneration { value: SemanticValueId },
    /// A `(value, generation)` pair occurs more than once, even if both rows name the same
    /// producer. Every logical write needs its own generation; generation numbers are separate
    /// from buffer content versions.
    RepeatedGenerationProducer {
        /// Program-local semantic value written more than once under one generation.
        value: SemanticValueId,
        /// Nonzero generation number repeated by the rows.
        generation: u32,
    },
    /// A dependency root is not a declared launch.
    ///
    /// - `root`: Program-local launch ID absent from the supplied launch set.
    IllegalRoot { root: LaunchId },
    /// A launch is declared as a dependency root more than once.
    ///
    /// - `root`: Repeated program-local launch ID.
    RepeatedRoot { root: LaunchId },
    /// A dependency edge names one launch as both producer and consumer.
    ///
    /// - `launch`: Program-local launch ID at both endpoints.
    SelfDependency { launch: LaunchId },
    /// A dependency edge names an undeclared producer or consumer.
    ///
    /// - `launch`: Program-local launch ID missing from the supplied launch set.
    AbsentDependencyEndpoint { launch: LaunchId },
    /// An exact dependency row repeats, including its buffer and content version.
    /// Distinct buffers or versions between the same launch endpoints are not duplicates.
    RepeatedDependencyEdge {
        /// Program-local producer launch ID of the repeated row.
        producer: LaunchId,
        /// Program-local consumer launch ID of the repeated row.
        consumer: LaunchId,
    },
    /// The carried dependency graph contains a cycle.
    ///
    /// - `edge`: A dependency edge witnessing the cycle, not a complete cycle path.
    DependencyCycle { edge: DependencyEdge },
    /// A semantic generation's producer is not reachable from any declared root.
    AbsentDependency {
        /// Unreachable producer launch ID.
        launch: LaunchId,
        /// Semantic value ID produced by the unreachable generation row.
        value: SemanticValueId,
    },
    /// A companion relation repeats selected positions or uses one definition for both sides.
    ///
    /// - `primal`: Primal definition identity of the malformed relation.
    /// - `reason`: Static explanation of the failed row invariant.
    IllegalRelationRow { primal: DefId, reason: &'static str },
    /// Identical companion rows repeat the same `(primal, derivative kind)` identity key.
    ///
    /// - `primal`: Primal definition identity in the repeated key.
    RepeatedRelationRow { primal: DefId },
    /// Companion rows share a `(primal, derivative kind)` key but disagree on another fact.
    ContradictoryRelationRow {
        /// Primal definition identity in the contradictory key.
        primal: DefId,
        /// Name of the first conflicting relation field.
        field: &'static str,
        /// Rendered value from one relation row.
        first: String,
        /// Rendered value from the conflicting relation row.
        second: String,
    },
    /// One buffer has distinct initialization policies; identical repeated policies are allowed.
    ContradictoryInitialization {
        /// Program-local buffer with incompatible initialization facts.
        buffer: BufferId,
        /// Diagnostic spelling of one declared initialization policy.
        first: String,
        /// Diagnostic spelling of the conflicting initialization policy.
        second: String,
    },
    /// An observation names a launch absent from the supplied launch set.
    ///
    /// - `launch`: Program-local launch ID at the declared observation point.
    ObservationOutOfRange { launch: LaunchId },
    /// An observation names a buffer without any semantic value binding.
    ///
    /// - `buffer`: Program-local buffer ID absent from the binding rows.
    AbsentObservationBuffer { buffer: BufferId },
    /// A result has no observation fact matching its buffer, content version, and producing launch.
    ResultWithoutObservationFact {
        /// Zero-based index of the result lacking a matching fact.
        result: usize,
        /// Program-local buffer exposed by that result.
        buffer: BufferId,
        /// Content version selected for readback.
        version: u32,
    },
    /// An observation fact has no result row matching its buffer, version, and launch.
    UndeclaredObservationFact {
        /// Program-local buffer declared observed by the fact.
        buffer: BufferId,
        /// Content version declared observed.
        version: u32,
        /// Launch ID at which observation is declared.
        at_launch: LaunchId,
    },
    /// A launch is neither a declared root nor the consumer of any dependency edge.
    ///
    /// - `launch`: Program-local launch ID without a scheduling justification.
    DanglingConsumer { launch: LaunchId },
    /// A dependency edge carries a buffer with no semantic value binding.
    ///
    /// - `buffer`: Program-local buffer that cannot identify a flowing value.
    UnboundEdgeBuffer { buffer: BufferId },
    /// A dependency's named producer lacks the value generation or buffer-version write it
    /// claims. The semantic check requires a generation; coupled program validation also checks
    /// the actual resource write and its content version.
    AbsentProducer {
        /// Program-local launch ID claimed as producer.
        producer: LaunchId,
        /// Semantic value ID that producer must write.
        value: SemanticValueId,
    },
    /// The producer has generations for the value, but none match the edge version's type/count.
    EdgeGenerationShapeMismatch {
        /// Semantic value ID flowing through the dependency.
        value: SemanticValueId,
        /// Launch ID whose generations fail to match the flowing version.
        producer: LaunchId,
        /// Buffer content-version number on the edge; the buffer is not retained here.
        version: u32,
    },
    /// Multiple producer generations match one flowing buffer version's element type/count.
    AmbiguousEdgeGeneration {
        /// Semantic value ID whose consumer binding is ambiguous.
        value: SemanticValueId,
        /// Launch ID carrying the matching generations.
        producer: LaunchId,
        /// Buffer content-version number that cannot select exactly one generation.
        version: u32,
    },
    /// A read or read-write resource lacks a declared initialization policy.
    /// This check requires a fact for the buffer; it does not simulate initialization timing.
    ///
    /// - `buffer`: Program-local buffer read without an initialization fact.
    /// - `launch`: First launch using that kernel, or `LaunchId(0)` if the kernel is never
    ///   launched.
    UninitializedBufferRead { buffer: BufferId, launch: LaunchId },
    /// A resource uses `ObservationPoint` storage but no result row observes its buffer.
    ///
    /// - `buffer`: Program-local buffer with no declared readback result.
    ObservationPointBufferNotObserved { buffer: BufferId },
    /// An output's element domain exceeds the coverage computed from its kernel launch plan.
    /// Coverage accounts for collective row reductions; single-lane plans are exempt because
    /// one lane executes the complete body rather than one output element.
    OutputExtentUnderfilled {
        /// Zero-based index of the kernel with insufficient coverage.
        kernel: usize,
        /// ABI group of the underfilled output binding.
        group: u32,
        /// ABI binding number of that output within the group.
        binding: u32,
        /// Output domain size in elements.
        element_count: u64,
        /// Computed output coverage in elements, not necessarily raw hardware lane count.
        dispatched: u64,
    },
    /// A selected output's upstream gradient type differs from its recorded primal output type.
    ContradictoryCompanionFact {
        /// Primal definition identity of the relation with incompatible types.
        primal: DefId,
        /// Name of the contradictory companion field.
        field: &'static str,
        /// Rendered primal-side type fact.
        first: String,
        /// Rendered incompatible upstream-gradient type fact.
        second: String,
    },
    /// With companion relations present, an edge binds an older generation than another
    /// carried by that same producer for the same value. Forward-only programs skip this check.
    StaleCompanionFact {
        /// Semantic value ID whose bound generation is stale.
        value: SemanticValueId,
        /// Generation uniquely matching the flowing version's element type/count.
        bound_generation: u32,
        /// Largest generation carried by that producer for this value.
        latest_generation: u32,
    },
    /// A declared relation contains neither selected inputs nor selected outputs.
    /// An empty relation list is valid for a forward-only program; this error does not discover
    /// undeclared companions by inspecting kernel data flow.
    ///
    /// - `primal`: Primal definition identity of the empty relation.
    /// - `reason`: Static explanation of the missing selected facts.
    AbsentCompanionFact { primal: DefId, reason: &'static str },
    /// A prepared submission region observes a launch before its final member.
    ///
    /// - `region`: Prepared-region ID containing the interior observation.
    /// - `launch`: Observed launch ID that must instead end a region.
    RegionCrossesBoundary { region: RegionId, launch: LaunchId },
    /// A prepared region's members are disconnected in the undirected dependency graph.
    ///
    /// - `region`: Prepared-region ID whose launch members do not form one connected group.
    RegionMembersDisconnected { region: RegionId },
    /// A prepared schedule places a value consumer before its producer.
    RegionValueOrderViolation {
        /// Value-flow edge whose precedence is reversed.
        edge: DependencyEdge,
    },
    /// A prepared schedule violates a retained host-call order hazard.
    RegionOrderViolation {
        /// Host function whose call-site order establishes the precedence.
        caller: MirFunctionId,
        /// Launch that must occur first.
        before: LaunchId,
        /// Launch that must occur after `before`.
        after: LaunchId,
    },
    /// A launch is missing from the region partition or occurs more than once among its members.
    ///
    /// - `launch`: Program-local launch ID with missing or repeated membership.
    RegionUnassignedLaunch { launch: LaunchId },
    /// A device-effect fact names a launch outside the device program.
    ///
    /// - `launch`: Undeclared launch ID referenced by the legality fact.
    AbsentDeviceEffectLaunch { launch: LaunchId },
    /// A device launch carries an effect forbidden by the separate device-legality check.
    DeviceFunctionHostileEffect {
        /// Existing program-local launch ID carrying the forbidden effect.
        launch: LaunchId,
        /// Named effect category: differentiation, Sermo, cancellation, or unresolved host effect.
        kind: DeviceEffectBoundaryKind,
    },
}

impl fmt::Display for DeviceProgramError {
    /// Render the invariant and its recorded context; do not perform validation or reporting.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyKernels => write!(f, "device program declares no kernels"),
            Self::EmptyLaunches => write!(f, "device program declares no launches"),
            Self::EmptyEntryName { kernel } => {
                write!(f, "kernel {kernel} has an empty entry name")
            }
            Self::Plan { error } => write!(f, "kernel plan validation failed: {error}"),
            Self::RepeatedBinding {
                kernel,
                group,
                binding,
            } => write!(
                f,
                "kernel {kernel} binds group {group} binding {binding} more than once"
            ),
            Self::ZeroVersion { buffer, version } => write!(
                f,
                "buffer {buffer} references version {version}; version 0 is reserved (unset)"
            ),
            Self::RoleAccessMismatch {
                buffer,
                role,
                access,
            } => write!(
                f,
                "buffer {buffer} has role {} but a slot accesses it as {access:?}",
                role.spelling()
            ),
            Self::LaunchOutOfRange {
                launch,
                kernel_index,
                kernel_count,
            } => write!(
                f,
                "launch {launch} references kernel {kernel_index} but the program has {kernel_count} kernels"
            ),
            Self::RepeatedLaunchId { launch } => {
                write!(
                    f,
                    "launch id {launch} appears more than once in the launch sequence"
                )
            }
            Self::InvalidLoopLaunch { launch } => {
                write!(f, "launch {launch} has invalid loop call-site bindings")
            }
            Self::AbsentProducingLaunch {
                result,
                produced_by,
            } => write!(
                f,
                "result {result} names producing launch {produced_by}, which does not exist"
            ),
            Self::ResultRole { result, role } => write!(
                f,
                "result {result} has role {}; results must be output or in-out",
                role.spelling()
            ),
            Self::ResultBufferRoleMismatch {
                result,
                role,
                buffer_role,
            } => write!(
                f,
                "result {result} has observation role {} but its buffer's identity role is {}",
                role.spelling(),
                buffer_role.spelling()
            ),
            Self::ResultCadenceMismatch {
                result,
                buffer,
                cadence,
                lifetime,
            } => write!(
                f,
                "result {result} declares buffer {buffer} with a {} observation cadence, but the buffer's lifetime class is {}; a per-step readback names an observation-point buffer, an end-of-run readback names a per-step or per-program buffer",
                cadence.spelling(),
                lifetime.spelling()
            ),
            Self::ResultNotProduced {
                result,
                produced_by,
                buffer,
                version,
            } => write!(
                f,
                "result {result} declares launch {produced_by} as producer of buffer {buffer} version {version}, but that launch does not write it"
            ),
            Self::BufferIdentityConflict {
                buffer,
                field,
                first,
                second,
            } => write!(
                f,
                "buffer {buffer} declares conflicting {field}: first {first}, second {second}"
            ),
            Self::VersionShapeConflict {
                buffer,
                version,
                first,
                second,
            } => write!(
                f,
                "buffer {buffer} version {version} has conflicting shapes: first {first}, second {second}"
            ),
            Self::SemanticIdentityConflict {
                value,
                field,
                first,
                second,
            } => write!(
                f,
                "semantic value {value} declares conflicting {field}: first {first}, second {second}"
            ),
            Self::SemanticOriginAliased {
                first,
                second,
                origin,
            } => write!(
                f,
                "semantic values {first} and {second} both derive from origin {origin}; distinct values must derive from distinct carried facts"
            ),
            Self::AbsentSemanticValue { value } => {
                write!(f, "semantic value {value} is referenced but never declared")
            }
            Self::RepeatedValueBinding { value, buffer } => write!(
                f,
                "semantic value {value} is bound to more than one buffer (including {buffer})"
            ),
            Self::BufferHoldsMultipleValues {
                buffer,
                first,
                second,
            } => write!(
                f,
                "buffer {buffer} holds semantic values {first} and {second}; one buffer holds one value"
            ),
            Self::UnsetValueGeneration { value } => write!(
                f,
                "a write of semantic value {value} carries generation 0 (the reserved unset sentinel)"
            ),
            Self::RepeatedGenerationProducer { value, generation } => write!(
                f,
                "semantic value {value} generation {generation} has a second producer; a later write is a new generation"
            ),
            Self::IllegalRoot { root } => {
                write!(f, "root {root} is not a declared launch")
            }
            Self::RepeatedRoot { root } => {
                write!(f, "root {root} is declared more than once")
            }
            Self::SelfDependency { launch } => {
                write!(f, "dependency edge runs from launch {launch} to itself")
            }
            Self::AbsentDependencyEndpoint { launch } => write!(
                f,
                "dependency edge names launch {launch}, which does not exist"
            ),
            Self::RepeatedDependencyEdge { producer, consumer } => write!(
                f,
                "dependency edge {producer} → {consumer} is declared more than once"
            ),
            Self::DependencyCycle { edge } => write!(
                f,
                "dependency graph contains a cycle through launch {consumer} over buffer {} \
                 (edge {producer} → {consumer})",
                edge.buffer,
                producer = edge.producer,
                consumer = edge.consumer,
            ),
            Self::AbsentDependency { launch, value } => write!(
                f,
                "launch {launch} produces semantic value {value} but is not reachable from any root (missing dependency)"
            ),
            Self::IllegalRelationRow { primal, reason } => write!(
                f,
                "relation row for primal DefId({}) is illegal: {reason}",
                primal.0
            ),
            Self::RepeatedRelationRow { primal } => write!(
                f,
                "duplicate relation rows for primal DefId({}); duplicate or contradictory rows fail closed",
                primal.0
            ),
            Self::ContradictoryRelationRow {
                primal,
                field,
                first,
                second,
            } => write!(
                f,
                "relation rows for primal DefId({}) contradict on {field}: first {first}, second {second}",
                primal.0
            ),
            Self::ContradictoryInitialization {
                buffer,
                first,
                second,
            } => write!(
                f,
                "buffer {buffer} declares conflicting initialization policies: first {first}, second {second}"
            ),
            Self::ObservationOutOfRange { launch } => {
                write!(f, "observation names launch {launch}, which does not exist")
            }
            Self::AbsentObservationBuffer { buffer } => write!(
                f,
                "observation names buffer {buffer}, which no semantic value is bound to"
            ),
            Self::ResultWithoutObservationFact {
                result,
                buffer,
                version,
            } => write!(
                f,
                "result {result} exposes buffer {buffer} version {version} as a readback, but the carried semantics declare no observation fact for it; a writable intermediate or persistent state is a result only through an explicit observation fact (F6)"
            ),
            Self::UndeclaredObservationFact {
                buffer,
                version,
                at_launch,
            } => write!(
                f,
                "observation fact declares buffer {buffer} version {version} read back at launch {at_launch}, but no result row declares it (F6)"
            ),
            Self::DanglingConsumer { launch } => write!(
                f,
                "launch {launch} is not a declared root and has no incoming dependency edge — a dangling consumer with no justifying producer (F3)"
            ),
            Self::UnboundEdgeBuffer { buffer } => write!(
                f,
                "dependency edge flows buffer {buffer}, which no semantic value is bound to (F3)"
            ),
            Self::AbsentProducer { producer, value } => write!(
                f,
                "a consumer edge references semantic value {value} but its producer launch {producer} never writes it (missing producer) (F3)"
            ),
            Self::EdgeGenerationShapeMismatch {
                value,
                producer,
                version,
            } => write!(
                f,
                "the consumer edge for semantic value {value} flows buffer version {version} whose shape disagrees with the generation launch {producer} writes for the value (contract rule 3)"
            ),
            Self::AmbiguousEdgeGeneration {
                value,
                producer,
                version,
            } => write!(
                f,
                "the consumer edge for semantic value {value} cannot bind a generation: launch {producer} writes several generations matching buffer version {version} (contract rule 3)"
            ),
            Self::UninitializedBufferRead { buffer, launch } => write!(
                f,
                "launch {launch} reads buffer {buffer} before any initialization is declared — a first read before initialization fails closed (resource axes rule 1)"
            ),
            Self::ObservationPointBufferNotObserved { buffer } => write!(
                f,
                "buffer {buffer} declares the read-back lifetime class but is never declared observed — a use outside its declared allocation lifetime fails closed (resource axes rule 3)"
            ),
            Self::OutputExtentUnderfilled {
                kernel,
                group,
                binding,
                element_count,
                dispatched,
            } => write!(
                f,
                "kernel {kernel} output slot ({group}, {binding}) has its own bounds/index domain of {element_count} elements, but the shared dispatch extent covers only {dispatched} lanes — per-output bounds under-fill fails closed (per-output domains rules 1-3)"
            ),
            Self::ContradictoryCompanionFact {
                primal,
                field,
                first,
                second,
            } => write!(
                f,
                "companion relation for primal DefId({}) is contradictory vs the primal's recorded facts on {field}: first {first}, second {second} (companion identity rule 4)",
                primal.0
            ),
            Self::StaleCompanionFact {
                value,
                bound_generation,
                latest_generation,
            } => write!(
                f,
                "a consumer binds generation {bound_generation} of semantic value {value} while the producer carries the newer generation {latest_generation} — stale companion consumption of superseded primal state fails closed (companion identity rule 5)"
            ),
            Self::AbsentCompanionFact { primal, reason } => write!(
                f,
                "the companion declared for primal DefId({}) is a missing companion fact: {reason} (companion identity rule 6; a forward-only program declares no companions and needs none)",
                primal.0
            ),
            Self::RegionCrossesBoundary { region, launch } => write!(
                f,
                "prepared submission region {region} contains the observation point at launch {launch} in its interior — a prepared submission region cannot cross an observation boundary; the candidate group is split at that point or the program fails closed (prepared submission regions rule 3)"
            ),
            Self::RegionMembersDisconnected { region } => write!(
                f,
                "prepared submission region {region} has members that are not path-connected through the carried dependency graph — a candidate group spanning disconnected launches fails closed (prepared submission regions rule 1)"
            ),
            Self::RegionValueOrderViolation { edge } => write!(
                f,
                "prepared region order places consumer {} before value producer {}",
                edge.consumer, edge.producer
            ),
            Self::RegionOrderViolation {
                caller,
                before,
                after,
            } => write!(
                f,
                "prepared region order for host function {} places launch {after} before required predecessor {before} (host-order hazard)",
                caller.0
            ),
            Self::RegionUnassignedLaunch { launch } => write!(
                f,
                "launch {launch} is not assigned to exactly one prepared submission region — an incomplete or overlapping region partition fails closed (prepared submission regions rules 1/4)"
            ),
            Self::AbsentDeviceEffectLaunch { launch } => write!(
                f,
                "device effect-boundary fact names launch {launch}, which is not in the device program (device/AIR legality)"
            ),
            Self::DeviceFunctionHostileEffect { launch, kind } => write!(
                f,
                "device function (launch {launch}) carries the device-hostile effect {} — device functions cannot contain ad, Sermo, cancellation, or unresolved host-effect operations (device/AIR legality)",
                kind.spelling()
            ),
        }
    }
}

impl std::error::Error for DeviceProgramError {}

impl fmt::Display for BufferId {
    /// Preserve the ID namespace in diagnostics rather than printing a bare integer.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "BufferId({})", self.0)
    }
}

impl fmt::Display for LaunchId {
    /// Preserve the ID namespace in diagnostics rather than printing a bare integer.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "LaunchId({})", self.0)
    }
}

impl fmt::Display for RegionId {
    /// Preserve the ID namespace in diagnostics rather than printing a bare integer.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RegionId({})", self.0)
    }
}
