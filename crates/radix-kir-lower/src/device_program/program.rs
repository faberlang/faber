//! Structural and semantic cross-checks for an already assembled device program.
//!
//! The constructor supplies kernels, launch references, and result rows using the schema in
//! `types.rs`. This module creates empty programs, derives owned buffer registries, and checks
//! repeated facts without mutating the program. `validate_with_semantics` also reads a borrowed
//! `DeviceSemantics` side table matching the program; buffer and launch IDs must share
//! that program's namespace. Element types are compared as MIR handles, not resolved in an arena.
//!
//! Validation is fail-fast through `DeviceProgramError`: structural checks precede semantic
//! checks, edge/generation coupling, resource-axis checks, and submission-region validation.
//! Success is not a MIR validation token, a target-capability proof, or a device execution proof.
//! In particular, the base schema check does not validate MIR bodies or derive runtime argument
//! shapes. Registry construction is deliberately tolerant of missing launch targets and does not
//! validate its input. Only owned analysis data is allocated; no device allocation, diagnostics
//! emission, files, or processes are involved. See `constructor.rs` for production of these facts,
//! `registry.rs` for access views, and `launch_geometry.rs` for call-site geometry.

use super::error::DeviceProgramError;
use super::helpers::{
    ShapeRecord, record_identity, record_shape, registry_buffer_mut, registry_version_mut,
    result_is_produced, role_permits_access,
};
use super::registry::{BufferRegistry, DataFlowPair, RegistryBuffer};
use super::types::{
    Binding, BufferIdentity, BufferLifetime, BufferRole, DeviceProgram, DeviceProgramLifetime,
    DeviceResource, KernelUnit, LaunchId, LaunchUnit, LoopCarriedRead, LoopLaunchPhase,
    ObservationCadence,
};
use crate::device_semantics::DeviceSemantics;
use radix_mir::abi::MirKernelResourceAccess;
use radix_mir::{MirBlockId, MirFunctionId};
use std::collections::{BTreeMap, BTreeSet};

impl DeviceProgram {
    /// Whether `function`'s kernels were built with resident transposes folded into their
    /// products (`DeviceProgramBuildOptions::resident_transposes`): some kernel of it carries a
    /// `MatMulPlan::right_transposed`. An emitter re-deriving that function's decomposition passes
    /// this to `decompose_kernel_function_with_options` so its slices match the carried ones.
    #[must_use]
    pub fn function_folds_resident_transposes(&self, function: radix_mir::MirFunctionId) -> bool {
        self.kernels.iter().any(|kernel| {
            kernel.function == function
                && matches!(
                    &kernel.plan,
                    crate::kernel_plan::CollectionKernelPlan::TiledMatMul(plan)
                        if plan.right_transposed
                )
        })
    }

    /// The number of kernel units built from `function`: its decomposition's subchain count, or
    /// one for a whole-function kernel. An emitter re-deriving the decomposition matches it
    /// against this ([`crate::kernel_decomposition::decompose_kernel_function_matching`]).
    #[must_use]
    pub fn function_kernel_count(&self, function: radix_mir::MirFunctionId) -> usize {
        self.kernels
            .iter()
            .filter(|kernel| kernel.function == function)
            .count()
    }

    /// Whether `function` is a product or row operation split from the computation around it
    /// (`DeviceProgramBuildOptions::split_recipes`): it has more than one kernel unit, one of them
    /// a recipe the whole-function plan would carry. Such a function is never emitted whole.
    #[must_use]
    pub fn function_splits_recipes(&self, function: radix_mir::MirFunctionId) -> bool {
        use crate::kernel_plan::CollectionKernelPlan as Plan;
        self.function_kernel_count(function) > 1
            && self.kernels.iter().any(|kernel| {
                kernel.function == function
                    && matches!(
                        &kernel.plan,
                        Plan::TiledMatMul(_)
                            | Plan::RowSoftmax(_)
                            | Plan::CausalMaskedSoftmax(_)
                            | Plan::RmsNormalization(_)
                            | Plan::LayerNormalization(_)
                    )
            })
    }

    /// Create an empty assembly container with the caller's execution-lifetime regime.
    ///
    /// Kernels, launches, and results start empty. This is not yet a valid nonempty device program:
    /// [`Self::validate`] rejects it until at least one kernel and launch have been supplied.
    /// The lifetime is stored as declared; this method does not infer buffer lifetimes.
    #[must_use]
    pub fn new(lifetime: DeviceProgramLifetime) -> Self {
        Self {
            kernels: Vec::new(),
            launches: Vec::new(),
            loop_launches: Default::default(),
            lifetime,
            results: Vec::new(),
        }
    }

    /// The actual storage slots for this launch, or `None` for an out-of-range declaration.
    #[must_use]
    pub fn launch_resources(&self, launch: &LaunchUnit) -> Option<&[DeviceResource]> {
        let kernel = self.kernels.get(launch.kernel_index)?;
        Some(
            self.loop_launches
                .get(&launch.id)
                .map_or(&kernel.resources, |site| &site.resources),
        )
    }

    /// The reads fed across iteration boundaries, separate from same-iteration dependencies.
    /// The first iteration uses an entry write or host initialization instead.
    #[must_use]
    pub fn loop_carried_reads(&self) -> Vec<LoopCarriedRead> {
        self.loop_value_flows().1
    }

    /// Resolve trace reads to preceding writes, keeping prior-iteration writers separate from
    /// first-entry producers. A read after the loop may also see the entry state when the
    /// header exits without running an iteration. Carries never constrain launch ordering.
    pub(super) fn loop_value_flows(&self) -> (Vec<DataFlowPair>, Vec<LoopCarriedRead>) {
        type Iteration = (MirFunctionId, MirBlockId);
        let mut iterations: BTreeMap<Iteration, Vec<_>> = BTreeMap::new();
        for (&id, site) in &self.loop_launches {
            if let Some(trace) = site.trace {
                iterations
                    .entry((site.caller, trace.header))
                    .or_default()
                    .push((id, trace, &site.resources));
            }
        }
        let mut dependencies = Vec::new();
        let mut carries = Vec::new();
        for launches in iterations.values_mut() {
            launches.sort_by_key(|(_, trace, _)| trace.position);
            let mut latest = BTreeMap::new();
            let mut entry = BTreeMap::new();
            let mut iteration = BTreeMap::new();
            let mut exit_writes = BTreeSet::new();
            let mut initial_reads = Vec::new();
            for &(launch, trace, resources) in launches.iter() {
                let mut seen = BTreeSet::new();
                for resource in resources {
                    let key = (resource.buffer.id, resource.version.version);
                    if resource.access == MirKernelResourceAccess::Write || !seen.insert(key) {
                        continue;
                    }
                    let producer = latest.get(&key).copied();
                    let skipped = (trace.phase == LoopLaunchPhase::After
                        && !exit_writes.contains(&key))
                    .then(|| entry.get(&key).copied())
                    .flatten()
                    .filter(|writer| Some(*writer) != producer);
                    dependencies.extend(producer.into_iter().chain(skipped).map(|producer| {
                        DataFlowPair {
                            buffer: key.0,
                            version: key.1,
                            producer,
                            consumer: launch,
                        }
                    }));
                    if trace.phase == LoopLaunchPhase::Iteration && !iteration.contains_key(&key) {
                        initial_reads.push((key, launch));
                    }
                }
                for resource in resources {
                    if resource.access != MirKernelResourceAccess::Read {
                        let key = (resource.buffer.id, resource.version.version);
                        latest.insert(key, launch);
                        match trace.phase {
                            LoopLaunchPhase::Before => {
                                entry.insert(key, launch);
                            }
                            LoopLaunchPhase::Iteration => {
                                iteration.insert(key, launch);
                            }
                            LoopLaunchPhase::After => {
                                exit_writes.insert(key);
                            }
                        }
                    }
                }
            }
            carries.extend(
                initial_reads
                    .into_iter()
                    .filter_map(|((buffer, version), reader)| {
                        Some(LoopCarriedRead {
                            buffer,
                            version,
                            previous_writer: *iteration.get(&(buffer, version))?,
                            reader,
                        })
                    }),
            );
        }
        (dependencies, carries)
    }

    /// Collect owned buffer/version access rows from launches, followed by declared results.
    ///
    /// Each row retains the first encountered identity and version snapshot. Resources in kernels
    /// with no launch are omitted unless a result also references their buffer/version. Buffer
    /// and version order is first encounter; access lists preserve launch/resource occurrences,
    /// including duplicates. Results add snapshots but no producer or consumer accesses.
    ///
    /// Call [`Self::validate`] before relying on identity consistency or launch references.
    /// This method accepts malformed or empty programs without reporting errors: out-of-range
    /// launches are skipped and contradictory later snapshots are ignored. The result is not
    /// cached, does not borrow the program, and can be empty. Registry pairs are candidates for
    /// dependency construction, not proof of execution order.
    #[must_use]
    pub fn buffer_registry(&self) -> BufferRegistry {
        let mut buffers: Vec<RegistryBuffer> = Vec::new();

        for launch in &self.launches {
            let Some(resources) = self.launch_resources(launch) else {
                continue;
            };
            for resource in resources {
                let entry = registry_buffer_mut(&mut buffers, &resource.buffer);
                let version = registry_version_mut(&mut entry.versions, &resource.version);
                match resource.access {
                    MirKernelResourceAccess::Read => version.consumed_by.push(launch.id),
                    MirKernelResourceAccess::Write => version.produced_by.push(launch.id),
                    MirKernelResourceAccess::ReadWrite => {
                        version.consumed_by.push(launch.id);
                        version.produced_by.push(launch.id);
                    }
                }
            }
        }

        // A result-only reference must remain visible even without a resource access. Do not
        // invent a writer here: validation separately requires the named launch to supply one.
        for result in &self.results {
            let entry = registry_buffer_mut(&mut buffers, &result.buffer);
            registry_version_mut(&mut entry.versions, &result.version);
        }

        BufferRegistry { buffers }
    }

    /// Check structural consistency without changing the program or its companion facts.
    ///
    /// Checks, in order:
    /// 1. the program declares at least one kernel and one launch;
    /// 2. per kernel: a non-empty entry name, a valid
    ///    `CollectionKernelPlan`, unique (group, binding) slots, version
    ///    numbers ≽ 1, and role/access consistency (inputs are read-only;
    ///    outputs are write or read-write; in-out buffers allow any access);
    /// 3. the launch sequence: every kernel reference is in range and launch
    ///    ids are unique; loop call sites are unique and match their selected kernel ABI;
    /// 4. results: version ≽ 1, role output or in-out, the observation role
    ///    agrees with the buffer's identity role, cadence matches lifetime
    ///    (`PerStep` requires `ObservationPoint`; `EndOfRun` requires `PerStep` or `PerProgram`),
    ///    and the producing launch exists;
    /// 5. cross-reference consistency: every reference to the same
    ///    `BufferId` carries the same identity facts (name, role, storage,
    ///    lifetime), and every reference to the same `(BufferId, version)`
    ///    carries the same full `MirType`, flattened count, and reduced projection;
    /// 6. each result's named launch has a write or read-write slot for its buffer/version.
    ///
    /// Kernel checks include unlaunched declarations. Results may be empty; no rule requires every
    /// kernel to launch or every writable buffer to be observed. Repeated references may share
    /// a buffer ID, but must agree on identity facts. Zero buffer/launch IDs and gaps in content
    /// versions are not rejected; version monotonicity and literal `BufferVersion::shape` axis
    /// agreement are not checked. Geometry, storage-layout eligibility, MIR function existence,
    /// and type-handle validity require separate checks against the relevant MIR context.
    ///
    /// # Errors
    ///
    /// Returns the first [`DeviceProgramError`] in the traversal above, not an accumulated list.
    pub fn validate(&self) -> Result<(), DeviceProgramError> {
        if self.kernels.is_empty() {
            return Err(DeviceProgramError::EmptyKernels);
        }
        if self.launches.is_empty() {
            return Err(DeviceProgramError::EmptyLaunches);
        }

        validate_kernel_resources(&self.kernels)?;

        let mut seen_launches: Vec<LaunchId> = Vec::new();
        for launch in &self.launches {
            if launch.kernel_index >= self.kernels.len() {
                return Err(DeviceProgramError::LaunchOutOfRange {
                    launch: launch.id,
                    kernel_index: launch.kernel_index,
                    kernel_count: self.kernels.len(),
                });
            }
            if seen_launches.contains(&launch.id) {
                return Err(DeviceProgramError::RepeatedLaunchId { launch: launch.id });
            }
            seen_launches.push(launch.id);
        }

        self.validate_loop_launches()?;

        for (result_index, result) in self.results.iter().enumerate() {
            if result.version.version == 0 {
                return Err(DeviceProgramError::ZeroVersion {
                    buffer: result.buffer.id,
                    version: result.version.version,
                });
            }
            if !matches!(result.role, BufferRole::Output | BufferRole::InOut) {
                return Err(DeviceProgramError::ResultRole {
                    result: result_index,
                    role: result.role,
                });
            }
            // The observation role must agree with the buffer's identity role:
            // a result declaring `InOut` on an `Output` buffer (or vice versa)
            // is a contradictory schema fact — both roles are individually
            // valid, so only the cross-check catches it.
            if result.role != result.buffer.role {
                return Err(DeviceProgramError::ResultBufferRoleMismatch {
                    result: result_index,
                    role: result.role,
                    buffer_role: result.buffer.role,
                });
            }
            // Read-then-release observations cannot also promise storage retained until the end
            // of the run. Check cadence explicitly rather than inferring it from a writable role.
            match result.cadence {
                ObservationCadence::PerStep
                    if result.buffer.lifetime != BufferLifetime::ObservationPoint =>
                {
                    return Err(DeviceProgramError::ResultCadenceMismatch {
                        result: result_index,
                        buffer: result.buffer.id,
                        cadence: result.cadence,
                        lifetime: result.buffer.lifetime,
                    });
                }
                ObservationCadence::EndOfRun
                    if !matches!(
                        result.buffer.lifetime,
                        BufferLifetime::PerStep | BufferLifetime::PerProgram
                    ) =>
                {
                    return Err(DeviceProgramError::ResultCadenceMismatch {
                        result: result_index,
                        buffer: result.buffer.id,
                        cadence: result.cadence,
                        lifetime: result.buffer.lifetime,
                    });
                }
                _ => {}
            }
            if !self
                .launches
                .iter()
                .any(|launch| launch.id == result.produced_by)
            {
                return Err(DeviceProgramError::AbsentProducingLaunch {
                    result: result_index,
                    produced_by: result.produced_by,
                });
            }
        }

        validate_recorded_identities(self)?;

        Ok(())
    }

    fn validate_loop_launches(&self) -> Result<(), DeviceProgramError> {
        let mut positions = BTreeMap::<_, BTreeMap<_, _>>::new();
        let mut sites = BTreeSet::new();
        for (&id, site) in &self.loop_launches {
            let invalid = || DeviceProgramError::InvalidLoopLaunch { launch: id };
            let launch = self
                .launches
                .iter()
                .find(|launch| launch.id == id)
                .ok_or_else(invalid)?;
            let slots = &self.kernels[launch.kernel_index].resources;
            if site.resources.len() != slots.len()
                || !sites.insert((site.caller, site.block, site.statement))
            {
                return Err(invalid());
            }
            if let Some(trace) = site.trace
                && positions
                    .entry((site.caller, trace.header))
                    .or_default()
                    .insert(trace.position, (trace.phase, id))
                    .is_some()
            {
                return Err(invalid());
            }
            for (resource, slot) in site.resources.iter().zip(slots) {
                if resource.binding != slot.binding
                    || resource.access != slot.access
                    || resource.version.element_ty != slot.version.element_ty
                    || resource.version.element_count != slot.version.element_count
                {
                    return Err(invalid());
                }
            }
            validate_resources(launch.kernel_index, &site.resources)?;
        }
        for group in positions.values() {
            let mut previous = LoopLaunchPhase::Before;
            let mut repeats = false;
            for &(phase, launch) in group.values() {
                if phase < previous || (phase == LoopLaunchPhase::After && !repeats) {
                    return Err(DeviceProgramError::InvalidLoopLaunch { launch });
                }
                repeats |= phase == LoopLaunchPhase::Iteration;
                previous = phase;
            }
            if !repeats && let Some(&(_, launch)) = group.first_key_value().map(|(_, row)| row) {
                return Err(DeviceProgramError::InvalidLoopLaunch { launch });
            }
        }
        Ok(())
    }

    /// Validate this program together with its matching carried semantic facts.
    ///
    /// - every `ResultBuffer` must be backed by an explicit
    ///   [`ObservationFact`](crate::device_semantics::ObservationFact) for the
    ///   same buffer, content version, and producing launch — a writable
    ///   intermediate exposed as a result without being declared observed is
    ///   rejected (`ResultWithoutObservationFact`);
    /// - every observation fact must be backed by a declared result row —
    ///   a readback the host would never be told to perform is rejected
    ///   (`UndeclaredObservationFact`).
    ///
    /// Dependency edges must name a registry writer of the flowing version and exactly one
    /// producer generation with matching element type/count. If companion relations are present,
    /// that generation must also be the producer's latest for the logical value. Resource checks
    /// require initialization declarations for reads and result declarations for
    /// observation-lifetime buffers. Output coverage uses plan-specific static domains;
    /// runtime-shaped outputs defer coverage to launch-time checks, and single-lane bodies supply
    /// their own coverage. Finally, derive prepared regions and validate their totality,
    /// observation boundaries, and connectivity.
    ///
    /// The method neither rewrites launches nor returns the derived regions. Initialization checks
    /// establish declaration presence, not dynamic first-write-before-read behavior; target
    /// legality and actual device effects remain separate boundaries. `semantics` must use IDs and
    /// types from this program, not from an independently constructed program.
    ///
    /// # Errors
    ///
    /// Returns the first [`DeviceProgramError`] from structural validation, semantic validation,
    /// result/observation matching, edge bindings, resource axes, or regions, in that order.
    ///
    /// # Panics
    ///
    /// Output-coverage calculation multiplies grid counts and workgroup dimensions without checked
    /// arithmetic. Unrepresentable geometry can panic when overflow checks are enabled; callers
    /// must supply dimensions whose products fit in `u64`. Base schema validation does not prove
    /// this precondition or target hardware limits.
    pub fn validate_with_semantics(
        &self,
        semantics: &DeviceSemantics,
    ) -> Result<(), DeviceProgramError> {
        self.validate()?;
        let launches: Vec<LaunchId> = self.launches.iter().map(|launch| launch.id).collect();
        semantics.validate(&launches)?;
        for (result_index, result) in self.results.iter().enumerate() {
            let declared = semantics.observations.iter().any(|observation| {
                observation.buffer == result.buffer.id
                    && observation.version == result.version.version
                    && observation.at_launch == result.produced_by
            });
            if !declared {
                return Err(DeviceProgramError::ResultWithoutObservationFact {
                    result: result_index,
                    buffer: result.buffer.id,
                    version: result.version.version,
                });
            }
        }
        for observation in &semantics.observations {
            let backed = self.results.iter().any(|result| {
                result.buffer.id == observation.buffer
                    && result.version.version == observation.version
                    && result.produced_by == observation.at_launch
            });
            if !backed {
                return Err(DeviceProgramError::UndeclaredObservationFact {
                    buffer: observation.buffer,
                    version: observation.version,
                    at_launch: observation.at_launch,
                });
            }
        }
        // Semantic graph checks alone cannot show that the named launch writes this schema
        // version. Couple its registry access to exactly one carried producer generation.
        self.validate_edge_bindings(semantics)?;
        // Access, initialization, observation lifetime, and output coverage are independent
        // declarations; a writable role is not evidence for any of the other obligations.
        self.validate_resource_axes(semantics)?;
        // Host-order hazards retain their caller identity. A union of individually valid host
        // schedules may cycle, so validate the region order separately in every caller scope.
        // The flat launch vector is an inventory, not an execution schedule for that union.
        let callers: BTreeSet<_> = semantics
            .ordering_dependencies
            .iter()
            .map(|edge| edge.caller)
            .collect();
        if callers.is_empty() {
            let regions = semantics.derive_prepared_regions(&launches);
            semantics.validate_regions(&launches, &regions)?;
        }
        for caller in callers {
            let scoped = semantics.derive_prepared_regions_for_caller(caller, &launches);
            semantics.validate_regions_for_caller(caller, &launches, &scoped)?;
        }
        Ok(())
    }

    /// Check resource declarations independently of their program-level role.
    ///
    /// Every read/read-write resource of every declaration and loop occurrence needs a fact for
    /// its buffer; the policy and its timing are not checked here. Every `ObservationPoint`
    /// resource needs some result for the buffer, independent of version. The earlier public
    /// validation steps establish result/observation matching and consistent identity facts.
    ///
    /// After these presence checks, delegate static per-output coverage to
    /// `device_program_plans::validate_per_output_domains`. On a missing initialization, report
    /// the occurrence or the declaration's first launch (`LaunchId(0)` if unlaunched); this is diagnostic context,
    /// not proof that such a launch exists.
    fn validate_resource_axes(
        &self,
        semantics: &DeviceSemantics,
    ) -> Result<(), DeviceProgramError> {
        let resources = self
            .kernels
            .iter()
            .enumerate()
            .map(|(index, kernel)| {
                let id = self
                    .launches
                    .iter()
                    .find(|launch| launch.kernel_index == index)
                    .map_or(LaunchId(0), |launch| launch.id);
                (id, &kernel.resources)
            })
            .chain(
                self.loop_launches
                    .iter()
                    .map(|(&id, site)| (id, &site.resources)),
            );
        for (launch, resources) in resources.clone() {
            for resource in resources {
                if resource.access != MirKernelResourceAccess::Write
                    && !semantics
                        .initializations
                        .iter()
                        .any(|fact| fact.buffer == resource.buffer.id)
                {
                    return Err(DeviceProgramError::UninitializedBufferRead {
                        buffer: resource.buffer.id,
                        launch,
                    });
                }
            }
        }
        for (_, resources) in resources {
            for resource in resources {
                if resource.buffer.lifetime == BufferLifetime::ObservationPoint
                    && !self
                        .results
                        .iter()
                        .any(|result| result.buffer.id == resource.buffer.id)
                {
                    return Err(DeviceProgramError::ObservationPointBufferNotObserved {
                        buffer: resource.buffer.id,
                    });
                }
            }
        }
        crate::device_program_plans::validate_per_output_domains(self)
    }

    /// Couple each carried dependency to a schema writer and one semantic generation.
    ///
    /// Requires prior schema and semantic validation, including unambiguous buffer/value bindings.
    /// Find the edge's buffer/version in the derived registry, require the producer in its writer
    /// list, and match generations by logical value, producing launch, full `MirType`, and element
    /// count. Generation numbers need not equal content-version numbers. No match is an absent
    /// producer or a shape mismatch; multiple matches are ambiguous. Axis vectors and reduced
    /// projections are not part of generation matching.
    ///
    /// When any companion relations exist, reject a matching generation older than the same
    /// producer's greatest generation for that value. This applies to all dependencies in such a
    /// program, not only edges individually identified as companion edges. The consumer's actual
    /// resource accesses are not inspected by this helper.
    fn validate_edge_bindings(
        &self,
        semantics: &DeviceSemantics,
    ) -> Result<(), DeviceProgramError> {
        let registry = self.buffer_registry();
        for edge in &semantics.dependencies {
            let Some(binding) = semantics
                .bindings
                .iter()
                .find(|binding| binding.buffer == edge.buffer)
            else {
                return Err(DeviceProgramError::UnboundEdgeBuffer {
                    buffer: edge.buffer,
                });
            };
            let value = binding.value;

            let Some(entry) = registry.buffer(edge.buffer) else {
                return Err(DeviceProgramError::AbsentProducer {
                    producer: edge.producer,
                    value,
                });
            };
            let Some(version) = entry
                .versions
                .iter()
                .find(|version| version.version.version == edge.version)
            else {
                return Err(DeviceProgramError::AbsentProducer {
                    producer: edge.producer,
                    value,
                });
            };
            if !version.produced_by.contains(&edge.producer) {
                return Err(DeviceProgramError::AbsentProducer {
                    producer: edge.producer,
                    value,
                });
            }

            let matching: Vec<u32> = semantics
                .generations
                .iter()
                .filter(|generation| {
                    generation.value == value
                        && generation.produced_by == edge.producer
                        && generation.element_ty == version.version.element_ty
                        && generation.element_count == version.version.element_count
                })
                .map(|generation| generation.generation)
                .collect();
            match matching.len() {
                0 => {
                    let producer_writes_value = semantics.generations.iter().any(|generation| {
                        generation.value == value && generation.produced_by == edge.producer
                    });
                    if producer_writes_value {
                        return Err(DeviceProgramError::EdgeGenerationShapeMismatch {
                            value,
                            producer: edge.producer,
                            version: edge.version,
                        });
                    }
                    return Err(DeviceProgramError::AbsentProducer {
                        producer: edge.producer,
                        value,
                    });
                }
                1 => {
                    // Companion-bearing programs must not consume superseded primal state.
                    // Without relations there is no companion staleness obligation, so a
                    // forward-only program can retain an otherwise unambiguous older generation.
                    if !semantics.relations.is_empty() {
                        let bound = matching[0];
                        let latest = semantics
                            .generations
                            .iter()
                            .filter(|generation| {
                                generation.value == value && generation.produced_by == edge.producer
                            })
                            .map(|generation| generation.generation)
                            .max()
                            .unwrap_or(bound);
                        if bound < latest {
                            return Err(DeviceProgramError::StaleCompanionFact {
                                value,
                                bound_generation: bound,
                                latest_generation: latest,
                            });
                        }
                    }
                }
                _ => {
                    return Err(DeviceProgramError::AmbiguousEdgeGeneration {
                        value,
                        producer: edge.producer,
                        version: edge.version,
                    });
                }
            }
        }
        Ok(())
    }
}

/// Check all declared kernels before launch and cross-reference checks.
///
/// Entry names must contain non-whitespace text; plans validate through their own typed contract.
/// Binding uniqueness is per kernel, while buffer identity consistency is checked later across
/// the whole program. Empty resource lists are not rejected here. Returns the first entry, plan,
/// version, binding, or role/access error in kernel/resource order.
fn validate_kernel_resources(kernels: &[KernelUnit]) -> Result<(), DeviceProgramError> {
    for (kernel_index, kernel) in kernels.iter().enumerate() {
        if kernel.entry.trim().is_empty() {
            return Err(DeviceProgramError::EmptyEntryName {
                kernel: kernel_index,
            });
        }
        kernel
            .plan
            .validate()
            .map_err(|error| DeviceProgramError::Plan { error })?;
        validate_resources(kernel_index, &kernel.resources)?;
    }
    Ok(())
}

fn validate_resources(
    kernel_index: usize,
    resources: &[DeviceResource],
) -> Result<(), DeviceProgramError> {
    let mut seen_bindings: Vec<Binding> = Vec::new();
    for resource in resources {
        if resource.version.version == 0 {
            return Err(DeviceProgramError::ZeroVersion {
                buffer: resource.buffer.id,
                version: resource.version.version,
            });
        }
        if seen_bindings.contains(&resource.binding) {
            return Err(DeviceProgramError::RepeatedBinding {
                kernel: kernel_index,
                group: resource.binding.group,
                binding: resource.binding.binding,
            });
        }
        seen_bindings.push(resource.binding);
        if !role_permits_access(resource.buffer.role, resource.access) {
            return Err(DeviceProgramError::RoleAccessMismatch {
                buffer: resource.buffer.id,
                role: resource.buffer.role,
                access: resource.access,
            });
        }
    }
    Ok(())
}

/// Reconcile repeated identities and version fields, then witness result writers.
///
/// Visit all declared resources before results so conflicts retain a deterministic first snapshot.
/// `record_shape` defines the compared fields; axis vectors are not included. A result writer
/// check matches buffer/version/access only, relying on the preceding reconciliation for type and
/// count agreement. Returns the first conflicting reference or unwritten result without mutation.
fn validate_recorded_identities(program: &DeviceProgram) -> Result<(), DeviceProgramError> {
    let mut first_identities: Vec<BufferIdentity> = Vec::new();
    let mut first_shapes: Vec<ShapeRecord> = Vec::new();
    for resource in program
        .kernels
        .iter()
        .flat_map(|kernel| &kernel.resources)
        .chain(
            program
                .loop_launches
                .values()
                .flat_map(|site| &site.resources),
        )
    {
        record_identity(&mut first_identities, &resource.buffer)?;
        record_shape(&mut first_shapes, resource.buffer.id, &resource.version)?;
    }
    for (result_index, result) in program.results.iter().enumerate() {
        record_identity(&mut first_identities, &result.buffer)?;
        record_shape(&mut first_shapes, result.buffer.id, &result.version)?;
        if !result_is_produced(program, result) {
            return Err(DeviceProgramError::ResultNotProduced {
                result: result_index,
                produced_by: result.produced_by,
                buffer: result.buffer.id,
                version: result.version.version,
            });
        }
    }
    Ok(())
}
