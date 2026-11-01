//! Structural and semantic cross-checks for an already assembled device program.
//!
//! The constructor supplies kernels, launch references, and result rows using the schema in
//! `types.rs`. This module creates empty programs, derives owned buffer registries, and checks
//! repeated facts without mutating the program. `validate_with_semantics` also consumes a borrowed
//! `DeviceSemantics` side table from the same construction run; buffer and launch IDs must share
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
use super::registry::{BufferRegistry, RegistryBuffer};
use super::types::{
    Binding, BufferIdentity, BufferLifetime, BufferRole, DeviceProgram, DeviceProgramLifetime,
    KernelUnit, LaunchId, ObservationCadence,
};
use crate::abi::MirKernelResourceAccess;
use crate::device_semantics::DeviceSemantics;

impl DeviceProgram {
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
            lifetime,
            results: Vec::new(),
        }
    }

    /// Derive an owned access registry from launched resources and declared results.
    ///
    /// Walk launches in vector order and resources in kernel order, then add result versions.
    /// Unlaunched kernel resources are not visited. Each buffer and numeric version keeps its
    /// first snapshot, while every read/write slot appends an access, including repeated launch
    /// IDs. A read-write slot appears in both lists. Results add no access events.
    ///
    /// Call [`Self::validate`] before relying on identity consistency or launch references.
    /// This method also accepts malformed or empty programs without reporting errors: out-of-range
    /// launches are skipped and contradictory later snapshots are ignored. The result is not
    /// cached, does not borrow the program, and can be empty.
    #[must_use]
    pub fn buffer_registry(&self) -> BufferRegistry {
        let mut buffers: Vec<RegistryBuffer> = Vec::new();

        for launch in &self.launches {
            let Some(kernel) = self.kernels.get(launch.kernel_index) else {
                continue;
            };
            for resource in &kernel.resources {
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

        // Results contribute the observed versions to the chain.
        for result in &self.results {
            let entry = registry_buffer_mut(&mut buffers, &result.buffer);
            registry_version_mut(&mut entry.versions, &result.version);
        }

        BufferRegistry { buffers }
    }

    /// Check structural consistency without changing the program or its companion facts.
    ///
    /// Checks, in order:
    ///
    /// 1. At least one kernel and one launch exist. Results may be empty.
    /// 2. Every declared kernel, including unlaunched ones, has a nonblank entry, a valid
    ///    `CollectionKernelPlan`, unique `(group, binding)` slots, nonzero versions, and compatible
    ///    role/access pairs: inputs read, outputs write or read-write, in-out permits any access.
    /// 3. Launch kernel indices are in range and launch IDs are unique.
    /// 4. Each result has a nonzero version, an output or in-out role equal to its buffer's role,
    ///    compatible cadence/lifetime, and an existing named producing launch. `PerStep` requires
    ///    `ObservationPoint`; `EndOfRun` requires `PerStep` or `PerProgram` buffer lifetime.
    /// 5. All references to one buffer ID agree on name, role, storage, and lifetime.
    ///    References to one buffer/version agree on element type, count, and reduced projection.
    ///    Axis vectors in `BufferVersion::shape` are not compared by this check.
    /// 6. Each result's named launch has a write or read-write slot for that buffer/version.
    ///
    /// This does not resolve kernel function IDs against MIR, check entry-name uniqueness, enforce
    /// numeric version monotonicity, or prove producer-before-consumer order. Carried dependencies
    /// and semantic generations require [`Self::validate_with_semantics`]; dynamic argument shapes
    /// require call-site checks. No diagnostics are emitted directly.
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

    /// Validate this program together with its matching carried semantic facts.
    ///
    /// First run [`Self::validate`] and [`DeviceSemantics::validate`] over this program's launch-ID
    /// universe. Then require both directions of the observation contract: every result has an
    /// observation fact for its buffer, version, and producing launch, and every observation has
    /// a matching result. Matching is by existence; these checks do not enforce row multiplicity.
    ///
    /// Dependency edges must name a registry writer of the flowing version and exactly one
    /// producer generation with matching element type/count. If companion relations are present,
    /// that generation must also be the producer's latest for the logical value. Resource checks
    /// require initialization declarations for reads, result declarations for observation-lifetime
    /// buffers, and enough static dispatch coverage for each output. Finally, derive prepared
    /// submission regions and validate their totality, observation boundaries, and connectivity.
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
        // Region derivation must respect real dependency connectivity and readback boundaries,
        // rather than inventing groups from adjacent kernel declarations.
        let regions = semantics.derive_prepared_regions(&launches);
        semantics.validate_regions(&launches, &regions)?;
        Ok(())
    }

    /// Check resource declarations independently of their program-level role.
    ///
    /// Every read/read-write resource of every declared kernel needs some initialization fact for
    /// its buffer; the policy and its timing are not checked here. Every `ObservationPoint`
    /// resource needs some result for the buffer, independent of version. The earlier public
    /// validation steps establish result/observation matching and consistent identity facts.
    ///
    /// After these presence checks, delegate static per-output coverage to
    /// `device_program_plans::validate_per_output_domains`. On a missing initialization, report
    /// the kernel's first launch, or `LaunchId(0)` if unlaunched; this is diagnostic context,
    /// not proof that such a launch exists.
    fn validate_resource_axes(
        &self,
        semantics: &DeviceSemantics,
    ) -> Result<(), DeviceProgramError> {
        for (kernel_index, kernel) in self.kernels.iter().enumerate() {
            for resource in &kernel.resources {
                let reading = matches!(
                    resource.access,
                    MirKernelResourceAccess::Read | MirKernelResourceAccess::ReadWrite
                );
                if !reading {
                    continue;
                }
                let initialized = semantics
                    .initializations
                    .iter()
                    .any(|fact| fact.buffer == resource.buffer.id);
                if !initialized {
                    let launch = self
                        .launches
                        .iter()
                        .find(|launch| launch.kernel_index == kernel_index)
                        .map_or(LaunchId(0), |launch| launch.id);
                    return Err(DeviceProgramError::UninitializedBufferRead {
                        buffer: resource.buffer.id,
                        launch,
                    });
                }
            }
        }
        for kernel in &self.kernels {
            for resource in &kernel.resources {
                if resource.buffer.lifetime != BufferLifetime::ObservationPoint {
                    continue;
                }
                let observed = self
                    .results
                    .iter()
                    .any(|result| result.buffer.id == resource.buffer.id);
                if !observed {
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
        let mut seen_bindings: Vec<Binding> = Vec::new();
        for resource in &kernel.resources {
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
    }
    Ok(())
}

/// Reconcile repeated identities and version fields, then witness result writers.
///
/// Visit all declared resources before results so conflicts retain a deterministic first snapshot.
/// [`record_shape`] defines the compared fields; axis vectors are not included. A result writer
/// check matches buffer/version/access only, relying on the preceding reconciliation for type and
/// count agreement. Returns the first conflicting reference or unwritten result without mutation.
fn validate_recorded_identities(program: &DeviceProgram) -> Result<(), DeviceProgramError> {
    let mut first_identities: Vec<BufferIdentity> = Vec::new();
    let mut first_shapes: Vec<ShapeRecord> = Vec::new();
    for kernel in &program.kernels {
        for resource in &kernel.resources {
            record_identity(&mut first_identities, &resource.buffer)?;
            record_shape(&mut first_shapes, resource.buffer.id, &resource.version)?;
        }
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
