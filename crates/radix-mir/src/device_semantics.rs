//! Logical value, write-generation, dependency, and observation facts beside a device program.
//!
//! `device_program` owns kernels, launches, storage resources, and result rows; this module owns
//! their logical interpretation in [`DeviceSemantics`], primal/derivative selection records,
//! caller-supplied effect refusals, and prepared-region formation. It does not lower MIR, inspect
//! kernel bodies, allocate device storage, or execute a schedule.
//!
//! The device-program constructor builds semantic facts from carried MIR identities. Callers
//! must keep function/local, definition/type, buffer, and launch namespaces coherent with that
//! program and its arenas. [`DeviceSemantics::validate`] checks internal facts against a supplied
//! launch universe; `DeviceProgram::validate_with_semantics` couples them to actual resources,
//! versions, result declarations, and output domains. FMIR mirrors these records for admission.
//! Semantic validation alone does not establish source completeness or runtime feasibility.
//!
//! Logical values, storage bindings, write generations, initialization policy, and observations
//! are separate declarations. A writable resource is not implicitly observable; observations
//! explicitly end prepared regions. Generation zero is unset, but the semantic gate does not
//! enforce monotonic numbering or equate generations with buffer schema versions. Region
//! derivation uses value-flow connectivity plus retained host-order hazards and deterministic
//! launch-ID tie-breaking. For a union of caller-scoped order facts that forms a cycle, region
//! ordering keeps all value-flow precedences and a deterministic acyclic subset of host-order
//! precedences.
//!
//! [`DeviceLegalityFacts`] rejects every supplied hostile-effect row; an empty record does not
//! prove a body was inspected. Region validation and effect validation are separate gates.
//! Operations here allocate host memory and return typed errors without diagnostics, files,
//! processes, or device effects; callers must stop on errors and revalidate edited records.

use crate::device::MirCompanionDerivativeKind;
use crate::device_program::{BufferId, DeviceProgramError, LaunchId, PreparedRegion, RegionId};
use crate::{MirFunctionId, MirType};
use radix_hir::DefId;
use radix_types::TypeId;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};
use std::fmt;

/// Program-unique stable identity of one semantic device value.
///
/// Identity is an opaque program fact minted by the materializer from carried
/// MIR/value facts — never from a name, shape, binding position, or
/// declaration coincidence. Two unrelated same-name/same-shape values have
/// distinct ids and never alias. The public `u32` payload is scoped to one program; zero is
/// valid, unlike the zero sentinel used for write-generation numbers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SemanticValueId(pub u32);

impl fmt::Display for SemanticValueId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "SemanticValueId({})", self.0)
    }
}

/// The carried MIR/value fact a [`SemanticValueId`] is **derived from**.
///
/// Two values with the same origin are the same value — minting two distinct
/// ids from one origin would silently alias, so the validator rejects it. A
/// rename changes only the diagnostic `name`, never the origin-derived identity. The semantic
/// gate compares origins as data; it does not resolve their MIR functions or local slots.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemanticValueOrigin {
    /// The value flows from a specific MIR local of a specific function.
    MirLocal {
        /// The MIR function that defines the local.
        function: MirFunctionId,
        /// Function-local MIR storage-slot ID. Zero is an ordinary slot, not a return sentinel.
        local: u32,
    },
    /// A host-provided input without a more specific MIR origin.
    /// This variant has no per-input key: two distinct value IDs with this origin are rejected
    /// as aliases. It is not a general namespace for multiple unrelated host inputs.
    HostInput,
    /// A synthetic value minted by the materializer (e.g. a gradient slot);
    /// the label discriminates distinct synthetic values.
    Synthetic {
        /// The materializer's discriminative label for this synthetic value.
        label: String,
    },
}

impl SemanticValueOrigin {
    /// Short diagnostic spelling.
    #[must_use]
    pub fn spelling(&self) -> String {
        match self {
            Self::MirLocal { function, local } => {
                format!("mir-local({}, {local})", function.0)
            }
            Self::HostInput => "host-input".to_owned(),
            Self::Synthetic { label } => format!("synthetic({label})"),
        }
    }
}

/// One semantic value: the stable identity plus the carried facts that
/// define it. The element count may be zero; semantic validation does not compute byte sizes
/// or resolve the type. Repeated identical rows are accepted, but rows sharing an ID must agree
/// on name, shape, and origin, and different IDs must not share an origin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SemanticValue {
    /// Program-unique stable identity.
    pub id: SemanticValueId,
    /// Diagnostic name (never an identity fact).
    pub name: String,
    /// Element type of the value's first generation.
    pub element_ty: MirType,
    /// Element count of the value's first generation.
    pub element_count: u64,
    /// The carried fact this identity is derived from.
    pub origin: SemanticValueOrigin,
}

/// Association of one logical value with one program-local buffer.
///
/// Semantic validation rejects conflicting value/buffer associations and unknown value IDs,
/// but accepts identical repeated bindings and does not require every value to be bound.
/// Buffer existence must be established against the accompanying device program.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueBinding {
    /// The semantic value held by the buffer.
    pub value: SemanticValueId,
    /// The device buffer that holds the value.
    pub buffer: BufferId,
}

/// An explicit value generation: one logical write of a value.
///
/// A generation is distinct from the shape/layout snapshot version on a
/// [`crate::device_program::BufferVersion`]; every logical write produces a
/// new generation, never a second producer of an existing one. Generation zero is reserved as
/// the unset sentinel. The semantic gate requires nonzero, unique `(value, generation)` pairs;
/// monotonic numbering and correspondence to actual writes are producer obligations. Full
/// resource coupling belongs to `DeviceProgram::validate_with_semantics`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueGeneration {
    /// The value written.
    pub value: SemanticValueId,
    /// Producer-assigned write counter, starting at one. Monotonicity is not checked here.
    pub generation: u32,
    /// Element type of this generation's shape.
    pub element_ty: MirType,
    /// Element count of this generation's shape.
    pub element_count: u64,
    /// The launch whose kernel performs the logical write.
    pub produced_by: LaunchId,
}

/// A carried producer/consumer dependency edge.
///
/// Hosts schedule the validated graph from these edges and from the declared
/// roots — never from kernel declaration order. Both endpoints must be real, distinct launches;
/// cycles and exact duplicate edges fail semantic validation. The edge's buffer must bind a
/// value with some generation written by the producer. Its version and resource access require
/// the coupled device-program check, not just this graph check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DependencyEdge {
    /// The launch that produces the value consumed downstream.
    pub producer: LaunchId,
    /// The launch that consumes it.
    pub consumer: LaunchId,
    /// The buffer whose content flows across the edge.
    pub buffer: BufferId,
    /// The content version that flows.
    pub version: u32,
}

/// A retained host-call sequencing constraint between two launches.
///
/// Unlike [`DependencyEdge`], this records no value production or buffer version. It connects
/// launches for region formation and orders them when the caller's host wiring proves a
/// read/write hazard. Constraints may form a cycle when caller-local orders from distinct
/// functions are unioned; they are therefore not value-graph reachability or cycle-validation
/// facts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LaunchOrderDependency {
    /// Host function whose call-site order establishes this constraint.
    pub caller: MirFunctionId,
    /// The earlier launch.
    pub before: LaunchId,
    /// The later launch.
    pub after: LaunchId,
}

/// Independent initialization axis: how a buffer's storage is brought to
/// its first defined state. This is a declaration independent of access mode and lifetime,
/// not evidence that initialization has happened or that a first write precedes a read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitializationPolicy {
    /// Storage is zero-filled at allocation.
    ZeroFill,
    /// Storage is uploaded from host-provided values.
    HostProvided,
    /// Storage is fully written by a device kernel before any read.
    KernelInitialized,
}

impl InitializationPolicy {
    /// Short diagnostic spelling.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::ZeroFill => "zero-fill",
            Self::HostProvided => "host-provided",
            Self::KernelInitialized => "kernel-initialized",
        }
    }
}

/// One buffer's declared initialization policy.
///
/// Different policies for the same buffer conflict. Identical repetitions, missing declarations,
/// and references to buffers outside the semantic binding list are not rejected by this module;
/// read-initialization presence is checked by the coupled device-program validator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitializationFact {
    /// The buffer being initialized.
    pub buffer: BufferId,
    /// The independent initialization policy.
    pub policy: InitializationPolicy,
}

/// An explicit observation fact: the buffer is read back at a declared
/// completion boundary. A writable intermediate or persistent state is
/// observable **only** through such a fact — never because it is writable
/// and never because its role or lifetime happens to say so. Semantic validation checks only
/// launch existence and buffer binding. Matching the version/launch triple to a result row is
/// the responsibility of `DeviceProgram::validate_with_semantics`; duplicate observations are
/// accepted here and still create just one split at the observed launch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObservationFact {
    /// The observed buffer.
    pub buffer: BufferId,
    /// The observed content version.
    pub version: u32,
    /// The launch whose completion boundary makes the observation valid.
    pub at_launch: LaunchId,
}

/// The device-hostile effect kinds the device legality gate rejects inside
/// device functions. Callers record the effects they detect; the legality gate rejects supplied
/// rows with typed errors but performs no kernel-body scan. Completeness of effect collection
/// must be established by the producer.
///
/// The enum is serializable so a wire section can carry this typed surface
/// directly — there is deliberately no mirror enum to keep in step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceEffectBoundaryKind {
    /// An automatic-differentiation operation — the `ad` Sermo conversation
    /// (a Sermo open with an `ad` frame) or a gradient-handle runtime
    /// operation inside the function body.
    Ad,
    /// A Sermo stream operation (open/send/receive/finish/view/cursor) —
    /// non-`ad` Sermo machinery inside the function body.
    Sermo,
    /// A cancellation boundary (async suspend / cancellation point) inside
    /// the function body.
    Cancellation,
    /// An unresolved host effect — a host-only (CPU) runtime call with no
    /// device lowering inside the function body.
    UnresolvedHostEffect,
}

impl DeviceEffectBoundaryKind {
    /// Stable diagnostic spelling.
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::Ad => "ad",
            Self::Sermo => "sermo",
            Self::Cancellation => "cancellation",
            Self::UnresolvedHostEffect => "unresolved-host-effect",
        }
    }
}

/// One carried effect-boundary fact: the kernel of `launch` contains a
/// device-hostile effect. The caller, not this record, establishes that the body contains it.
/// The legality gate accepts only an empty fact list, rather than splitting around such an
/// effect and permitting part of an illegal device body to execute.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceEffectFact {
    /// The launch whose kernel carries the effect.
    pub launch: LaunchId,
    /// The recorded device-hostile effect kind.
    pub kind: DeviceEffectBoundaryKind,
}

/// The carried host/device partition effect-boundary record.
///
/// The producer supplies rows detected in device bodies, then calls [`Self::validate`]. This
/// module neither discovers effects nor proves collection complete. An empty/default record
/// passes for any launch universe; host-only functions outside that universe need no rows here.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceLegalityFacts {
    /// Recorded hostile effects; multiple rows may name the same launch.
    /// Any nonempty vector is rejected, and validation reports only its first row.
    pub device_effects: Vec<DeviceEffectFact>,
}

impl DeviceLegalityFacts {
    /// Reject caller-recorded hostile effects against the device launch universe.
    ///
    /// Empty facts return `Ok(())` without inspecting any body. Only the first row is examined:
    /// a known launch yields `DeviceFunctionHostileEffect`, while an unknown launch yields
    /// `AbsentDeviceEffectLaunch`. No facts are removed, and no diagnostic is emitted here.
    /// Host-only effects outside device bodies are not represented or altered by this gate.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceProgramError::AbsentDeviceEffectLaunch`] or
    /// [`DeviceProgramError::DeviceFunctionHostileEffect`] for the first supplied row.
    pub fn validate(&self, launches: &[LaunchId]) -> Result<(), DeviceProgramError> {
        if let Some(fact) = self.device_effects.first() {
            if !launches.contains(&fact.launch) {
                return Err(DeviceProgramError::AbsentDeviceEffectLaunch {
                    launch: fact.launch,
                });
            }
            return Err(DeviceProgramError::DeviceFunctionHostileEffect {
                launch: fact.launch,
                kind: fact.kind,
            });
        }
        Ok(())
    }
}

/// The result of effect-boundary-aware region derivation: the re-derived
/// prepared submission regions plus the explicit effect-boundary rows the
/// derivation consumed. This is a result record, not a validation token: its public fields can
/// be changed independently of the facts from which it was derived.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PreparedRegionDerivation {
    /// The re-derived prepared submission regions (same derivation rules as
    /// [`DeviceSemantics::derive_prepared_regions`], cross-checked against
    /// the recorded device-effect facts).
    pub regions: Vec<PreparedRegion>,
    /// The recorded device-effect facts the derivation cross-checked
    /// against. A successful derivation always yields an empty vector here:
    /// any recorded fact fails the derivation fail-closed. The field keeps
    /// the consumed rows explicit for callers that aggregate the derivation
    /// with the legality record.
    pub effect_boundaries: Vec<DeviceEffectFact>,
}

/// One selected differentiable input of the primal, identifying its companion gradient slot.
///
/// `param` belongs to the primal's definition namespace and `ty` to the accompanying type arena.
/// Semantic validation rejects repeated parameter positions within a relation but does not
/// resolve the parameter, compare its type with a signature, or check the gradient slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirCompanionSelectedInput {
    /// The primal parameter this input is.
    pub param: DefId,
    /// Zero-based parameter position in the primal signature; bounds are not checked here.
    pub position: u32,
    /// The primal parameter's type.
    pub ty: TypeId,
    /// Zero-based companion result-tuple slot carrying this input's gradient.
    /// Slot uniqueness and bounds are producer obligations, not checked by semantic validation.
    pub gradient_slot: u32,
}

/// One selected primal output and the type of the gradient supplied for it.
///
/// Type IDs must use the same arena; the semantic gate compares them for equality without
/// resolving them. Output positions must be unique within a relation, but bounds are unchecked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirCompanionSelectedOutput {
    /// Zero-based primal result-tuple position; scalar selection conventions are producer-owned.
    pub position: u32,
    /// The output's type.
    pub ty: TypeId,
    /// Upstream gradient type in the same type arena; semantic validation requires equality
    /// with `ty` by `TypeId`, without resolving either type.
    pub upstream_gradient_ty: TypeId,
}

/// Carried primal/derivative relation with selected inputs, outputs, and gradient-slot identity.
///
/// Definition and type IDs must use the accompanying MIR/semantic namespaces. This record
/// neither generates a derivative nor proves either function has a body. The semantic gate
/// requires distinct primal/companion IDs, unique positions within each selection list, equal
/// primal-output and upstream-gradient type IDs, and at least one selected input or output.
///
/// [`Self::identity_key`] is `(primal, derivative kind)`, not a hash of all relation contents.
/// Duplicate keys are rejected even for equal rows; differing rows report their first conflicting
/// field. The producer's [`crate::device::MirCompanionMap`] is stricter: it permits only one row
/// per primal. An empty relation list is valid for forward-only programs. Actual signature
/// bounds, gradient-slot uniqueness, and graph references to undeclared companions are not
/// established by this record or the semantic relation check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LosslessMirCompanionEntry {
    /// The differentiable primal function.
    pub primal: DefId,
    /// The generated companion function.
    pub companion: DefId,
    /// Derivative kind of the companion.
    pub derivative: MirCompanionDerivativeKind,
    /// The primal is an explicitly device-resident forward kernel.
    pub device_resident: bool,
    /// The selected differentiable inputs (gradient-to-primal identity).
    pub selected_inputs: Vec<MirCompanionSelectedInput>,
    /// The selected primal outputs.
    pub selected_outputs: Vec<MirCompanionSelectedOutput>,
}

impl LosslessMirCompanionEntry {
    /// Return the semantic gate's duplicate-detection key: primal definition and derivative kind.
    ///
    /// Selections, residency, and companion ID are compared only after keys match; equal keys
    /// therefore do not imply equal relation rows. No name or symbol lookup is involved.
    #[must_use]
    pub fn identity_key(&self) -> (DefId, MirCompanionDerivativeKind) {
        (self.primal, self.derivative)
    }
}

/// The carried semantic facts of a device program.
///
/// This accompanies, rather than embeds, a [`crate::device_program::DeviceProgram`] and shares
/// its ID namespaces and type arena. Public fields allow partial or inconsistent records;
/// [`Self::validate`] checks internal coherence, and coupled device-program validation checks
/// resource correspondence. No validation token protects later edits. `Default` supplies empty
/// lists, suitable for an empty launch universe but not automatically for a nonempty program.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeviceSemantics {
    /// Logical values; identical repeats are accepted, conflicting IDs/origins are not.
    pub values: Vec<SemanticValue>,
    /// Declared value-to-buffer associations. Missing bindings and identical repeats are allowed
    /// unless another fact requires a binding; conflicting associations are rejected.
    pub bindings: Vec<ValueBinding>,
    /// Explicit writes, emitted in execution order by the constructor. Validation treats these
    /// as a set of unique nonzero `(value, generation)` pairs, without enforcing numeric order.
    pub generations: Vec<ValueGeneration>,
    /// Unique launch IDs from which value-flow reachability is established. Empty roots cannot
    /// justify any generation producer; a root may also have incoming value-flow dependencies.
    pub roots: Vec<LaunchId>,
    /// Directed producer/consumer value-flow edges. Empty is valid when every launch is a root
    /// and no fact requires a producer path; declaration order is not scheduling order.
    pub dependencies: Vec<DependencyEdge>,
    /// Caller-scoped host-order hazards. These connect launches for regions, but never assert
    /// that a value flows or that the edge participates in producer reachability.
    pub ordering_dependencies: Vec<LaunchOrderDependency>,
    /// Primal/derivative selections; empty means no companion relation is declared here.
    pub relations: Vec<LosslessMirCompanionEntry>,
    /// Independent buffer initialization policies; equal duplicates are accepted.
    pub initializations: Vec<InitializationFact>,
    /// Explicit observation facts (a value becomes a result only through
    /// one).
    pub observations: Vec<ObservationFact>,
}

impl DeviceSemantics {
    /// Check internal semantic consistency against the accompanying program's launch IDs.
    ///
    /// The caller supplies the complete launch universe. Roots, dependency endpoints, and
    /// observation boundaries must be members. Generation producers must be root-reachable;
    /// every non-root launch needs an incoming edge. Edges must bind a known value with some
    /// generation written by their producer. Declaration reordering preserves acceptance, but
    /// may change which error is reported first.
    ///
    /// Success does not resolve MIR/type IDs, validate buffer existence or access, compare edge
    /// versions with generations, enforce monotone counters, prove initialization timing, or
    /// establish completeness of bindings/relations/observations. Use
    /// `DeviceProgram::validate_with_semantics` for resource and result cross-checks. No region
    /// or effect validation is run here, and all inputs remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns the first [`DeviceProgramError`] in check order: values, bindings, generations,
    /// roots/dependencies, relations, then initialization/observation facts. Conflicting IDs or
    /// bindings, unset/repeated generations, invalid or cyclic value-flow dependencies, malformed
    /// order constraints, malformed relations, conflicting initialization policies, and invalid
    /// observation references are rejected.
    pub fn validate(&self, launches: &[LaunchId]) -> Result<(), DeviceProgramError> {
        self.validate_values()?;
        self.validate_bindings()?;
        self.validate_generations()?;
        self.validate_roots_and_dependencies(launches)?;
        self.validate_relations()?;
        self.validate_axes(launches)?;
        Ok(())
    }

    /// Compare repeated IDs for agreement and reject distinct IDs with an equal origin.
    /// Exact repeated rows are accepted; names are compared for consistency, not used as keys.
    fn validate_values(&self) -> Result<(), DeviceProgramError> {
        let mut seen: Vec<&SemanticValue> = Vec::new();
        for value in &self.values {
            if let Some(first) = seen.iter().find(|first| first.id == value.id) {
                if first.name != value.name {
                    return Err(DeviceProgramError::SemanticIdentityConflict {
                        value: value.id,
                        field: "name",
                        first: first.name.clone(),
                        second: value.name.clone(),
                    });
                }
                if first.element_ty != value.element_ty
                    || first.element_count != value.element_count
                {
                    return Err(DeviceProgramError::SemanticIdentityConflict {
                        value: value.id,
                        field: "shape",
                        first: format!(
                            "{} elements of {:?}",
                            first.element_count,
                            first.element_ty.semantic_id()
                        ),
                        second: format!(
                            "{} elements of {:?}",
                            value.element_count,
                            value.element_ty.semantic_id()
                        ),
                    });
                }
                if first.origin != value.origin {
                    return Err(DeviceProgramError::SemanticIdentityConflict {
                        value: value.id,
                        field: "origin",
                        first: first.origin.spelling(),
                        second: value.origin.spelling(),
                    });
                }
            } else {
                seen.push(value);
            }
        }
        // Identity is derived from carried facts: two distinct ids minted from
        // one origin would silently alias — rejected.
        for left in &self.values {
            for right in &self.values {
                if left.id != right.id && left.origin == right.origin {
                    return Err(DeviceProgramError::SemanticOriginAliased {
                        first: left.id,
                        second: right.id,
                        origin: left.origin.spelling(),
                    });
                }
            }
        }
        Ok(())
    }

    /// Reject conflicting associations in either direction and unknown value IDs.
    /// This is a consistency check on supplied bindings, not a completeness check for values
    /// or a lookup in the device program's buffer registry.
    fn validate_bindings(&self) -> Result<(), DeviceProgramError> {
        for binding in &self.bindings {
            if !self.values.iter().any(|value| value.id == binding.value) {
                return Err(DeviceProgramError::AbsentSemanticValue {
                    value: binding.value,
                });
            }
        }
        for left in &self.bindings {
            for right in &self.bindings {
                if left.value == right.value && left.buffer != right.buffer {
                    return Err(DeviceProgramError::RepeatedValueBinding {
                        value: left.value,
                        buffer: left.buffer,
                    });
                }
                if left.buffer == right.buffer && left.value != right.value {
                    return Err(DeviceProgramError::BufferHoldsMultipleValues {
                        buffer: left.buffer,
                        first: left.value,
                        second: right.value,
                    });
                }
            }
        }
        Ok(())
    }

    /// Require known values and unique nonzero `(value, generation)` pairs.
    /// Numeric monotonicity, type/count agreement, and correspondence to actual resource writes
    /// are not checked. Even an identical duplicate row is rejected, unlike value/binding rows,
    /// because each logical write must have its own generation identity.
    fn validate_generations(&self) -> Result<(), DeviceProgramError> {
        for generation in &self.generations {
            if generation.generation == 0 {
                return Err(DeviceProgramError::UnsetValueGeneration {
                    value: generation.value,
                });
            }
            if !self.values.iter().any(|value| value.id == generation.value) {
                return Err(DeviceProgramError::AbsentSemanticValue {
                    value: generation.value,
                });
            }
        }
        // Every logical write is a NEW generation: a (value, generation)
        // pair is carried at most once, regardless of which launch claims it.
        for left in 0..self.generations.len() {
            for right in (left + 1)..self.generations.len() {
                if self.generations[left].value == self.generations[right].value
                    && self.generations[left].generation == self.generations[right].generation
                {
                    return Err(DeviceProgramError::RepeatedGenerationProducer {
                        value: self.generations[left].value,
                        generation: self.generations[left].generation,
                    });
                }
            }
        }
        Ok(())
    }

    /// Legal roots; well-formed, acyclic value-flow dependencies; every generation
    /// producer reachable from a root (a missing dependency fails before
    /// launch).
    fn validate_roots_and_dependencies(
        &self,
        launches: &[LaunchId],
    ) -> Result<(), DeviceProgramError> {
        for root in &self.roots {
            if !launches.contains(root) {
                return Err(DeviceProgramError::IllegalRoot { root: *root });
            }
        }
        for left in &self.roots {
            if self.roots.iter().filter(|root| *root == left).count() > 1 {
                return Err(DeviceProgramError::RepeatedRoot { root: *left });
            }
        }
        for dependency in &self.dependencies {
            if dependency.producer == dependency.consumer {
                return Err(DeviceProgramError::SelfDependency {
                    launch: dependency.producer,
                });
            }
            if !launches.contains(&dependency.producer) {
                return Err(DeviceProgramError::AbsentDependencyEndpoint {
                    launch: dependency.producer,
                });
            }
            if !launches.contains(&dependency.consumer) {
                return Err(DeviceProgramError::AbsentDependencyEndpoint {
                    launch: dependency.consumer,
                });
            }
            if self
                .dependencies
                .iter()
                .filter(|edge| {
                    edge.producer == dependency.producer
                        && edge.consumer == dependency.consumer
                        && edge.buffer == dependency.buffer
                        && edge.version == dependency.version
                })
                .count()
                > 1
            {
                return Err(DeviceProgramError::RepeatedDependencyEdge {
                    producer: dependency.producer,
                    consumer: dependency.consumer,
                });
            }
        }
        for dependency in &self.ordering_dependencies {
            if dependency.before == dependency.after {
                return Err(DeviceProgramError::SelfDependency {
                    launch: dependency.before,
                });
            }
            for endpoint in [dependency.before, dependency.after] {
                if !launches.contains(&endpoint) {
                    return Err(DeviceProgramError::AbsentDependencyEndpoint { launch: endpoint });
                }
            }
            if self
                .ordering_dependencies
                .iter()
                .filter(|edge| {
                    edge.caller == dependency.caller
                        && edge.before == dependency.before
                        && edge.after == dependency.after
                })
                .count()
                > 1
            {
                return Err(DeviceProgramError::RepeatedDependencyEdge {
                    producer: dependency.before,
                    consumer: dependency.after,
                });
            }
        }
        self.reject_dependency_cycles()?;
        // A value that is consumed has a producer — a missing producer fails
        // closed. The edge's buffer binds exactly one value, and the producer
        // launch must actually write it (a carried generation).
        for edge in &self.dependencies {
            let Some(binding) = self
                .bindings
                .iter()
                .find(|binding| binding.buffer == edge.buffer)
            else {
                return Err(DeviceProgramError::UnboundEdgeBuffer {
                    buffer: edge.buffer,
                });
            };
            if !self.generations.iter().any(|generation| {
                generation.value == binding.value && generation.produced_by == edge.producer
            }) {
                return Err(DeviceProgramError::AbsentProducer {
                    producer: edge.producer,
                    value: binding.value,
                });
            }
        }
        // Complete inputs / missing dependency: every producer launch must be
        // reachable from a root through the carried graph; a launch that
        // produces a value but hangs off the graph is a missing dependency.
        for generation in &self.generations {
            if !self.reachable_from_root(generation.produced_by) {
                return Err(DeviceProgramError::AbsentDependency {
                    launch: generation.produced_by,
                    value: generation.value,
                });
            }
        }
        // Every non-root launch must be justified by an incoming value-flow
        // edge — a launch with no value producer justification is a dangling consumer.
        for launch in launches {
            if self.roots.contains(launch) {
                continue;
            }
            if !self
                .dependencies
                .iter()
                .any(|edge| edge.consumer == *launch)
            {
                return Err(DeviceProgramError::DanglingConsumer { launch: *launch });
            }
        }
        Ok(())
    }

    /// Whether `launch` is reachable from a declared root via value-flow dependency
    /// edges (a launch with no incoming path from a root is a missing
    /// dependency).
    fn reachable_from_root(&self, launch: LaunchId) -> bool {
        let mut seen = self.roots.clone();
        let mut frontier = self.roots.clone();
        while let Some(current) = frontier.pop() {
            if current == launch {
                return true;
            }
            for edge in &self.dependencies {
                if edge.producer == current && !seen.contains(&edge.consumer) {
                    seen.push(edge.consumer);
                    frontier.push(edge.consumer);
                }
            }
        }
        false
    }

    /// Reject a value-flow dependency cycle (the validator enforces acyclicity).
    fn reject_dependency_cycles(&self) -> Result<(), DeviceProgramError> {
        let mut visited: Vec<LaunchId> = Vec::new();
        let mut on_stack: Vec<LaunchId> = Vec::new();
        for edge in &self.dependencies {
            if let Some(cycle_edge) = self.cycle_through(edge.producer, &mut visited, &mut on_stack)
            {
                return Err(DeviceProgramError::DependencyCycle { edge: cycle_edge });
            }
        }
        Ok(())
    }

    /// Depth-first search for a back edge (the edge whose consumer is already
    /// on the current DFS stack, completing a cycle).
    fn cycle_through(
        &self,
        launch: LaunchId,
        visited: &mut Vec<LaunchId>,
        on_stack: &mut Vec<LaunchId>,
    ) -> Option<DependencyEdge> {
        if on_stack.contains(&launch) {
            return self
                .dependencies
                .iter()
                .find(|edge| edge.consumer == launch)
                .copied();
        }
        if visited.contains(&launch) {
            return None;
        }
        visited.push(launch);
        on_stack.push(launch);
        for edge in &self.dependencies {
            if edge.producer == launch
                && let Some(cycle_edge) = self.cycle_through(edge.consumer, visited, on_stack)
            {
                return Some(cycle_edge);
            }
        }
        on_stack.retain(|seen| *seen != launch);
        None
    }

    /// Check supplied selections and uniqueness per `(primal, derivative kind)`.
    /// No signature or graph lookup occurs: empty selection pairs are refused, but missing
    /// undeclared relations and out-of-range positions/gradient slots cannot be detected here.
    fn validate_relations(&self) -> Result<(), DeviceProgramError> {
        for relation in &self.relations {
            if relation.primal == relation.companion {
                return Err(DeviceProgramError::IllegalRelationRow {
                    primal: relation.primal,
                    reason: "primal and companion DefIds must differ",
                });
            }
            let mut positions: Vec<u32> = Vec::new();
            for selected in &relation.selected_inputs {
                if positions.contains(&selected.position) {
                    return Err(DeviceProgramError::IllegalRelationRow {
                        primal: relation.primal,
                        reason: "duplicate selected-input position",
                    });
                }
                positions.push(selected.position);
            }
            let mut output_positions: Vec<u32> = Vec::new();
            for selected in &relation.selected_outputs {
                if output_positions.contains(&selected.position) {
                    return Err(DeviceProgramError::IllegalRelationRow {
                        primal: relation.primal,
                        reason: "duplicate selected-output position",
                    });
                }
                output_positions.push(selected.position);
            }
            // Contradictory fact: the companion's upstream gradient shape
            // must match the primal output it differentiates — an
            // incompatible shape is a contradictory companion fact vs the
            // primal's recorded facts.
            for selected in &relation.selected_outputs {
                if selected.upstream_gradient_ty != selected.ty {
                    return Err(DeviceProgramError::ContradictoryCompanionFact {
                        primal: relation.primal,
                        field: "upstream-gradient-type",
                        first: format!("{:?}", selected.ty),
                        second: format!("{:?}", selected.upstream_gradient_ty),
                    });
                }
            }
            // A declared relation needs at least one selection. Absence of a relation is
            // different: forward-only programs need none, and this row-only check cannot see
            // graph uses of undeclared companion outputs. Producer coverage of that direction
            // is not verified here; inspect graph construction for that obligation.
            if relation.selected_inputs.is_empty() && relation.selected_outputs.is_empty() {
                return Err(DeviceProgramError::AbsentCompanionFact {
                    primal: relation.primal,
                    reason: "the relation declares no selected inputs and no selected outputs",
                });
            }
        }
        for relation in &self.relations {
            let key = relation.identity_key();
            if self
                .relations
                .iter()
                .filter(|candidate| candidate.identity_key() == key)
                .count()
                > 1
            {
                let conflict = self.relations.iter().find_map(|other| {
                    (other.identity_key() == key)
                        .then(|| relation_conflict_field(relation, other))?
                });
                if let Some((field, first, second)) = conflict {
                    return Err(DeviceProgramError::ContradictoryRelationRow {
                        primal: relation.primal,
                        field,
                        first,
                        second,
                    });
                }
                return Err(DeviceProgramError::RepeatedRelationRow {
                    primal: relation.primal,
                });
            }
        }
        Ok(())
    }

    /// Reject conflicting policies for one buffer, and resolve observation launches/bindings.
    /// Equal initialization repeats and observation repeats are allowed. Initialization buffer
    /// existence and observation versions are left to the coupled program checks.
    fn validate_axes(&self, launches: &[LaunchId]) -> Result<(), DeviceProgramError> {
        for left in &self.initializations {
            for right in &self.initializations {
                if left.buffer == right.buffer && left.policy != right.policy {
                    return Err(DeviceProgramError::ContradictoryInitialization {
                        buffer: left.buffer,
                        first: left.policy.spelling().to_owned(),
                        second: right.policy.spelling().to_owned(),
                    });
                }
            }
        }
        for observation in &self.observations {
            if !launches.contains(&observation.at_launch) {
                return Err(DeviceProgramError::ObservationOutOfRange {
                    launch: observation.at_launch,
                });
            }
            if !self
                .bindings
                .iter()
                .any(|binding| binding.buffer == observation.buffer)
            {
                return Err(DeviceProgramError::AbsentObservationBuffer {
                    buffer: observation.buffer,
                });
            }
        }
        Ok(())
    }

    /// Derive prepared regions from dependency connectivity and declared readback points.
    ///
    /// A region is an ordered launch group intended for submission through one host call without
    /// CPU observation between members. This computes logical groups, not executor command buffers.
    ///
    /// Supply the complete launch universe and previously validated semantic facts. The graph
    /// is partitioned into undirected components using value-flow and retained host-order edges,
    /// ordered by smallest launch ID. A context-free derivation applies host ordering when the
    /// facts belong to one caller; when several callers have independent scopes, use
    /// [`Self::derive_prepared_regions_for_caller`] to obtain an execution order for one caller.
    /// Within an applicable scope, value producers and host-order predecessors precede consumers,
    /// with launch-ID tie-breaking.
    /// Every observed launch ends its current group, then each resulting part is split again
    /// into induced connected components while preserving member order. This prevents an
    /// observation split from leaving disconnected branches in one submission region.
    ///
    /// Region IDs start at zero in emission order. Launch inputs are sorted/deduplicated, so
    /// declaration order does not determine identity; an empty universe produces no regions.
    /// The input is unchanged and no device work is encoded or submitted by this function.
    ///
    /// This method does not validate semantics or effects. Edges outside the launch universe
    /// are ignored during connectivity; cyclic value-flow residue is appended in launch-ID order
    /// rather than rejected. If callers' scoped orders cannot be represented by one context-free
    /// sequence, use the caller-specific derivation and validation APIs before execution. Such
    /// output is not evidence of a legal schedule. Callers separately run semantic, effect, and
    /// region checks before using regions for submission.
    ///
    /// # Panics
    ///
    /// In overflow-checking builds, the region counter panics on overflow. Callers must keep
    /// the number of derived regions within the `u32` identity space.
    #[must_use]
    pub fn derive_prepared_regions(&self, launches: &[LaunchId]) -> Vec<PreparedRegion> {
        self.derive_prepared_regions_in_scope(None, launches)
    }

    /// Derive regions for one host caller, applying only that caller's order hazards.
    ///
    /// A program may contain different callers whose independent orders form a cycle when
    /// flattened together. Callers executing one host function must use this scoped form: it
    /// retains every precedence established by that caller without borrowing or discarding facts
    /// from another caller.
    #[must_use]
    pub fn derive_prepared_regions_for_caller(
        &self,
        caller: MirFunctionId,
        launches: &[LaunchId],
    ) -> Vec<PreparedRegion> {
        self.derive_prepared_regions_in_scope(Some(caller), launches)
    }

    fn derive_prepared_regions_in_scope(
        &self,
        caller: Option<MirFunctionId>,
        launches: &[LaunchId],
    ) -> Vec<PreparedRegion> {
        let mut next_id = 0u32;
        let mut regions = Vec::new();
        for component in self.dependency_components(launches, caller) {
            let ordered = self.topological_order(&component, caller);
            for part in split_at_observation_points(&self.observations, ordered) {
                // The observation split can cut a branched component so a
                // part's members connect only through launches in an EARLIER
                // part — a group spanning disconnected launches. Each
                // connected component is its own candidate and disconnected
                // launches are separate regions, so the part is re-split into
                // its connected components (member order preserved).
                for connected in self.connected_components_in(&part, caller) {
                    regions.push(PreparedRegion {
                        id: RegionId(next_id),
                        launches: connected,
                    });
                    next_id += 1;
                }
            }
        }
        regions
    }

    /// Split a topologically-ordered launch group into its undirected
    /// connected components over value-flow and host-order dependencies restricted to
    /// the group's members (disconnected launches are separate regions). The
    /// given member order is preserved within each component; components are
    /// emitted ordered by their first member, so the returned sequence stays
    /// deterministic and independent of declaration order.
    fn connected_components_in(
        &self,
        members: &[LaunchId],
        caller: Option<MirFunctionId>,
    ) -> Vec<Vec<LaunchId>> {
        if members.len() <= 1 {
            return vec![members.to_vec()];
        }
        let index: HashMap<LaunchId, usize> = members
            .iter()
            .enumerate()
            .map(|(position, launch)| (*launch, position))
            .collect();
        let mut parent: Vec<usize> = (0..members.len()).collect();
        for edge in &self.dependencies {
            if let (Some(&producer), Some(&consumer)) =
                (index.get(&edge.producer), index.get(&edge.consumer))
            {
                union_find(&mut parent, producer, consumer);
            }
        }
        for edge in &self.ordering_dependencies {
            if caller.is_none_or(|caller| edge.caller == caller)
                && let (Some(&before), Some(&after)) =
                    (index.get(&edge.before), index.get(&edge.after))
            {
                union_find(&mut parent, before, after);
            }
        }
        // Group member positions by root, tracking each group's first member.
        let mut groups: HashMap<usize, (usize, Vec<LaunchId>)> = HashMap::new();
        for (position, launch) in members.iter().enumerate() {
            let root = find(&mut parent, position);
            let entry = groups.entry(root).or_insert((position, Vec::new()));
            entry.0 = entry.0.min(position);
            entry.1.push(*launch);
        }
        let mut components: Vec<Vec<LaunchId>> =
            groups.into_values().map(|(_, launches)| launches).collect();
        components.sort_by_key(|component| {
            members
                .iter()
                .position(|member| component.first().copied() == Some(*member))
                .unwrap_or(usize::MAX)
        });
        components
    }

    /// Derive regions, then reject any caller-recorded device-hostile effects.
    ///
    /// Inherits the semantic preconditions of [`Self::derive_prepared_regions`]; this is not a
    /// semantic or region-partition validator. It first scans candidate regions in derived
    /// order, reporting the first member launch with an effect row. It then calls
    /// [`DeviceLegalityFacts::validate`] to catch malformed/out-of-universe facts. Hostile
    /// effects are rejected, not treated as safe places to split an illegal device function.
    ///
    /// Success returns owned regions and an empty `effect_boundaries` vector. Inputs are not
    /// mutated, no partial result escapes on failure, and no kernel body is inspected.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceProgramError::DeviceFunctionHostileEffect`] for a candidate member with
    /// a recorded effect, or [`DeviceProgramError::AbsentDeviceEffectLaunch`] for a malformed
    /// legality row. Candidate-member errors precede out-of-universe checks.
    ///
    /// # Panics
    ///
    /// Inherits the region-counter overflow condition of [`Self::derive_prepared_regions`].
    pub fn derive_prepared_regions_with_effect_boundaries(
        &self,
        launches: &[LaunchId],
        legality: &DeviceLegalityFacts,
    ) -> Result<PreparedRegionDerivation, DeviceProgramError> {
        let regions = self.derive_prepared_regions(launches);
        // Region-formation-level cross-check: a candidate region whose member
        // launch carries a hostile effect crosses an effect boundary — fail
        // closed with the named rule.
        for region in &regions {
            for launch in &region.launches {
                if let Some(fact) = legality
                    .device_effects
                    .iter()
                    .find(|fact| fact.launch == *launch)
                {
                    return Err(DeviceProgramError::DeviceFunctionHostileEffect {
                        launch: *launch,
                        kind: fact.kind,
                    });
                }
            }
        }
        // The legality record's universe rule: an effect fact naming a launch
        // outside the program is a malformed record and fails closed.
        legality.validate(launches)?;
        Ok(PreparedRegionDerivation {
            regions,
            effect_boundaries: legality.device_effects.clone(),
        })
    }

    /// Connected components of the carried value-flow and host-order graph over `launches`
    /// (undirected connectivity: every edge joins its endpoints into one component). Canonical —
    /// components and their members are keyed on [`LaunchId`], never on declaration position.
    fn dependency_components(
        &self,
        launches: &[LaunchId],
        caller: Option<MirFunctionId>,
    ) -> Vec<Vec<LaunchId>> {
        let mut sorted: Vec<LaunchId> = launches.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let index: HashMap<LaunchId, usize> = sorted
            .iter()
            .enumerate()
            .map(|(position, launch)| (*launch, position))
            .collect();
        let mut parent: Vec<usize> = (0..sorted.len()).collect();
        for edge in &self.dependencies {
            if let (Some(&producer), Some(&consumer)) =
                (index.get(&edge.producer), index.get(&edge.consumer))
            {
                union_find(&mut parent, producer, consumer);
            }
        }
        for edge in &self.ordering_dependencies {
            if caller.is_none_or(|caller| edge.caller == caller)
                && let (Some(&before), Some(&after)) =
                    (index.get(&edge.before), index.get(&edge.after))
            {
                union_find(&mut parent, before, after);
            }
        }
        let mut groups: HashMap<usize, Vec<LaunchId>> = HashMap::new();
        for (position, launch) in sorted.iter().enumerate() {
            groups
                .entry(find(&mut parent, position))
                .or_default()
                .push(*launch);
        }
        let mut components: Vec<Vec<LaunchId>> = groups.into_values().collect();
        for component in &mut components {
            component.sort_unstable();
        }
        components.sort_by_key(|component| component[0]);
        components
    }

    /// A deterministic topological order of `component` over value-flow and host-order
    /// precedences applicable to `caller`, tie-breaking on [`LaunchId`] — declaration order never
    /// decides the member order. A context-free derivation with facts from multiple callers has no
    /// single caller schedule, so it applies value-flow precedences only; scoped derivation retains
    /// all order edges for the selected caller.
    fn topological_order(
        &self,
        component: &[LaunchId],
        caller: Option<MirFunctionId>,
    ) -> Vec<LaunchId> {
        let mut indegree: HashMap<LaunchId, usize> =
            component.iter().map(|launch| (*launch, 0)).collect();
        let mut successors: HashMap<LaunchId, Vec<LaunchId>> = HashMap::new();
        let mut precedences = BTreeSet::new();
        for edge in &self.dependencies {
            precedences.insert((edge.producer, edge.consumer));
        }
        let caller_scopes: BTreeSet<MirFunctionId> = self
            .ordering_dependencies
            .iter()
            .map(|edge| edge.caller)
            .collect();
        for edge in &self.ordering_dependencies {
            let in_scope = caller.map_or(caller_scopes.len() <= 1, |caller| edge.caller == caller);
            if in_scope
                && (caller.is_some()
                    || !precedence_path_exists(&precedences, edge.after, edge.before))
            {
                precedences.insert((edge.before, edge.after));
            }
        }
        for (producer, consumer) in precedences {
            if !component.contains(&producer) || !component.contains(&consumer) {
                continue;
            }
            successors.entry(producer).or_default().push(consumer);
            *indegree.entry(consumer).or_default() += 1;
        }
        let mut ready: BinaryHeap<Reverse<LaunchId>> = component
            .iter()
            .filter(|launch| indegree.get(launch) == Some(&0))
            .map(|launch| Reverse(*launch))
            .collect();
        let mut order: Vec<LaunchId> = Vec::new();
        while let Some(Reverse(launch)) = ready.pop() {
            order.push(launch);
            if let Some(next) = successors.get(&launch) {
                for consumer in next {
                    let count = indegree
                        .get_mut(consumer)
                        .expect("consumer is a member of the component");
                    *count -= 1;
                    if *count == 0 {
                        ready.push(Reverse(*consumer));
                    }
                }
            }
        }
        // A cyclic residue can only come from invalid value-flow input or a caller bypassing
        // validation; retain total output in either case.
        let mut residue: Vec<LaunchId> = component
            .iter()
            .filter(|launch| !order.contains(launch))
            .copied()
            .collect();
        residue.sort_unstable();
        order.extend(residue);
        order
    }

    /// Check coverage, observation boundaries, and connectivity of supplied region members.
    ///
    /// Every supplied launch must occur in some region, and no member ID may occur twice across
    /// all regions. Within each region only the final launch may carry an observation; its members
    /// must form an undirected connected group using value-flow or host-order dependencies
    /// restricted to that group. When there is exactly one recorded caller scope, order hazards
    /// are checked as well; for multiple callers, use [`Self::validate_regions_for_caller`] for
    /// each execution context because their union may be cyclic.
    ///
    /// The caller must already establish semantic/effect legality and that region members come
    /// from `launches`. This method does not reject foreign member IDs, empty regions, repeated
    /// region IDs, or value-flow cycles. Empty/singleton member lists are connected by definition.
    /// It returns no proof token and does not mutate or execute the regions.
    ///
    /// # Errors
    ///
    /// Returns [`DeviceProgramError::RegionUnassignedLaunch`] for either repeated membership or
    /// a missing launch (membership checks first), `RegionCrossesBoundary` for an interior
    /// observation, `RegionMembersDisconnected` for disconnected members, or `RegionOrderViolation`
    /// when the applicable caller-scoped hazard is reversed.
    pub fn validate_regions(
        &self,
        launches: &[LaunchId],
        regions: &[PreparedRegion],
    ) -> Result<(), DeviceProgramError> {
        let callers: BTreeSet<MirFunctionId> = self
            .ordering_dependencies
            .iter()
            .map(|edge| edge.caller)
            .collect();
        let caller = if callers.len() == 1 {
            callers.iter().next().copied()
        } else {
            None
        };
        self.validate_regions_in_scope(launches, regions, caller, caller.is_some())
    }

    /// Validate a prepared region schedule in the context of one host caller.
    ///
    /// Unlike context-free connectivity checks, this verifies every retained precedence belonging
    /// to `caller`. A flat union of different callers' schedules may be cyclic; validate each
    /// caller's schedule independently rather than weakening or dropping any caller's facts.
    pub fn validate_regions_for_caller(
        &self,
        caller: MirFunctionId,
        launches: &[LaunchId],
        regions: &[PreparedRegion],
    ) -> Result<(), DeviceProgramError> {
        self.validate_regions_in_scope(launches, regions, Some(caller), true)
    }

    fn validate_regions_in_scope(
        &self,
        launches: &[LaunchId],
        regions: &[PreparedRegion],
        caller: Option<MirFunctionId>,
        check_order: bool,
    ) -> Result<(), DeviceProgramError> {
        // Totality: every launch is a member of exactly one region.
        let mut seen: Vec<LaunchId> = Vec::new();
        for region in regions {
            for launch in &region.launches {
                if seen.contains(launch) {
                    return Err(DeviceProgramError::RegionUnassignedLaunch { launch: *launch });
                }
                seen.push(*launch);
            }
        }
        for launch in launches {
            if !seen.contains(launch) {
                return Err(DeviceProgramError::RegionUnassignedLaunch { launch: *launch });
            }
        }

        for region in regions {
            // No-crossing: no interior member may be an observation point.
            let member_count = region.launches.len();
            for (position, launch) in region.launches.iter().enumerate() {
                let observed = self
                    .observations
                    .iter()
                    .any(|observation| observation.at_launch == *launch);
                if observed && position + 1 < member_count {
                    return Err(DeviceProgramError::RegionCrossesBoundary {
                        region: region.id,
                        launch: *launch,
                    });
                }
            }
            // Connectivity: the members form one path-connected group.
            if !self.members_connected(&region.launches, caller) {
                return Err(DeviceProgramError::RegionMembersDisconnected { region: region.id });
            }
        }

        if check_order {
            let positions: HashMap<LaunchId, usize> = regions
                .iter()
                .flat_map(|region| region.launches.iter().copied())
                .enumerate()
                .map(|(position, launch)| (launch, position))
                .collect();
            for edge in &self.ordering_dependencies {
                if caller.is_some_and(|caller| caller != edge.caller) {
                    continue;
                }
                let (Some(&before), Some(&after)) =
                    (positions.get(&edge.before), positions.get(&edge.after))
                else {
                    continue;
                };
                if before >= after {
                    return Err(DeviceProgramError::RegionOrderViolation {
                        caller: edge.caller,
                        before: edge.before,
                        after: edge.after,
                    });
                }
            }
        }
        Ok(())
    }

    /// Whether `members` are path-connected through value-flow or host-order edges
    /// (undirected): every member reachable from the first.
    fn members_connected(&self, members: &[LaunchId], caller: Option<MirFunctionId>) -> bool {
        if members.len() <= 1 {
            return true;
        }
        let mut seen: Vec<LaunchId> = vec![members[0]];
        let mut frontier: Vec<LaunchId> = vec![members[0]];
        while let Some(current) = frontier.pop() {
            for edge in &self.dependencies {
                let neighbor = if edge.producer == current {
                    Some(edge.consumer)
                } else if edge.consumer == current {
                    Some(edge.producer)
                } else {
                    None
                };
                let Some(neighbor) = neighbor else { continue };
                if members.contains(&neighbor) && !seen.contains(&neighbor) {
                    seen.push(neighbor);
                    frontier.push(neighbor);
                }
            }
            for edge in &self.ordering_dependencies {
                if caller.is_some_and(|caller| caller != edge.caller) {
                    continue;
                }
                let neighbor = if edge.before == current {
                    Some(edge.after)
                } else if edge.after == current {
                    Some(edge.before)
                } else {
                    None
                };
                let Some(neighbor) = neighbor else { continue };
                if members.contains(&neighbor) && !seen.contains(&neighbor) {
                    seen.push(neighbor);
                    frontier.push(neighbor);
                }
            }
        }
        seen.len() == members.len()
    }
}

/// Whether a directed precedence path already exists. Used to retain a deterministic acyclic
/// subset of caller-local order edges without ever discarding value-flow precedences.
fn precedence_path_exists(
    edges: &BTreeSet<(LaunchId, LaunchId)>,
    from: LaunchId,
    to: LaunchId,
) -> bool {
    let mut seen = BTreeSet::new();
    let mut pending = vec![from];
    while let Some(current) = pending.pop() {
        if current == to {
            return true;
        }
        if seen.insert(current) {
            pending.extend(
                edges
                    .iter()
                    .filter_map(|&(producer, consumer)| (producer == current).then_some(consumer)),
            );
        }
    }
    false
}

/// Union-find over the launch index universe: merge two components.
fn union_find(parent: &mut [usize], a: usize, b: usize) {
    let root_a = find(parent, a);
    let root_b = find(parent, b);
    if root_a != root_b {
        parent[root_a] = root_b;
    }
}

/// Union-find root with path halving.
fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

/// Split a topologically-ordered connected component at every declared
/// observation point: a launch carrying a declared observation is a CPU
/// readback boundary — it ends its region and the following members start a
/// new region.
fn split_at_observation_points(
    observations: &[ObservationFact],
    ordered: Vec<LaunchId>,
) -> Vec<Vec<LaunchId>> {
    let mut parts: Vec<Vec<LaunchId>> = Vec::new();
    let mut current: Vec<LaunchId> = Vec::new();
    for launch in ordered {
        current.push(launch);
        let observed = observations
            .iter()
            .any(|observation| observation.at_launch == launch);
        if observed {
            parts.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        parts.push(current);
    }
    parts
}

/// First differing relation field in diagnostic priority order, or `None` if compared fields agree.
/// Selection vectors are compared in stored order, not as sets. Primal IDs are not compared:
/// the caller groups by identity key first.
fn relation_conflict_field(
    left: &LosslessMirCompanionEntry,
    right: &LosslessMirCompanionEntry,
) -> Option<(&'static str, String, String)> {
    if left.companion != right.companion {
        return Some((
            "companion",
            format!("DefId({})", left.companion.0),
            format!("DefId({})", right.companion.0),
        ));
    }
    if left.derivative != right.derivative {
        return Some((
            "derivative",
            left.derivative.spelling().to_owned(),
            right.derivative.spelling().to_owned(),
        ));
    }
    if left.device_resident != right.device_resident {
        return Some((
            "device-resident",
            left.device_resident.to_string(),
            right.device_resident.to_string(),
        ));
    }
    if left.selected_inputs != right.selected_inputs {
        return Some((
            "selected-inputs",
            format!("{:?}", left.selected_inputs),
            format!("{:?}", right.selected_inputs),
        ));
    }
    if left.selected_outputs != right.selected_outputs {
        return Some((
            "selected-outputs",
            format!("{:?}", left.selected_outputs),
            format!("{:?}", right.selected_outputs),
        ));
    }
    None
}

#[cfg(test)]
#[path = "device_semantics_test.rs"]
mod tests;

#[cfg(test)]
#[path = "ddcp1_fixtures_test.rs"]
mod ddcp1_fixtures;
