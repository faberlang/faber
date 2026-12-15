//! Independent semantic oracle for the actual-program equivalence gate.
//!
//! Derives expected program facts from the AIR program and the carried
//! lossless relation, then assesses a materialized [`DeviceProgram`] plus
//! [`DeviceSemantics`] against those facts fail-closed.
//!
//! The gate must not re-run the production AIR→MIR path on both sides. This
//! oracle never calls `to_mir_program` / `to_mir_bridge`, never consults the
//! MIR plan surface or any materializer, and constructs no MIR. Its AIR→plan
//! tables are a separate copy of the documented facts (production lives in
//! `radix-air`'s `to_mir.rs`); a divergence is what the gate must catch. The
//! retired substring guard `oracle_never_reenters_the_production_path` is now
//! the crate graph itself: this crate has no dependency edge to `radix-air`,
//! so the bridge entries are unnameable here (defect-audit P0-1 / design note).

use crate::independent_reference::{ExpectedCollectionOp, OriginFunctionKind};
use crate::nodes::{AirExpr, AirFunction, AirProgram};
use radix_kir_lower::CollectionKernelPlan;
use radix_kir_lower::device_program::{DataFlowPair, DeviceProgram, LaunchId};
use radix_kir_lower::device_semantics::{
    DeviceSemantics, LosslessMirCompanionEntry, SemanticValueId, ValueGeneration,
};
use radix_mir::MirKernelResourceAccess;
use radix_mir::device::MirCompanionMap;
use radix_types::{IndexExpr, Type, TypeId, TypeTable};

/// Plan kind derived from this module's AIR collection-op table, never the
/// MIR plan surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedKernelPlan {
    /// Body carries Sum / Mean / `SumAxis`.
    Reduction,
    /// Body carries only pointwise transforms.
    Elementwise,
}

/// Where an expected semantic value comes from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpectedValueSource {
    HostInput,
    DeviceProduction,
}

/// Expected value profile: element type and count of a device buffer
/// (`tensor<f32, [N]>` is `(f32, N)`). Minted ids and diagnostic names are
/// materializer facts — the oracle checks the profile, never those ids.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedValue {
    pub source: ExpectedValueSource,
    pub element_ty: TypeId,
    pub element_count: u64,
}

/// Expected kernel: AIR origin, AIR-derived plan kind, and operand element
/// count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedKernel {
    pub origin: OriginFunctionKind,
    pub plan: ExpectedKernelPlan,
    pub element_count: u64,
}

/// Expected observation-row shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedResult {
    pub element_ty: TypeId,
    pub element_count: u64,
}

/// Expected program facts derived from AIR plus the carried relation.
///
/// `kernels` is forward (device-resident primal) then companion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpectedProgramFacts {
    pub kernels: Vec<ExpectedKernel>,
    pub values: Vec<ExpectedValue>,
    pub results: Vec<ExpectedResult>,
    pub relation: LosslessMirCompanionEntry,
}

impl ExpectedProgramFacts {
    /// Primal return shape — the first expected observation row.
    fn return_shape(&self) -> (TypeId, u64) {
        (self.results[0].element_ty, self.results[0].element_count)
    }
}

/// Fail-closed derivation failure: the gate never silently passes an
/// uninterpretable AIR shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleDerivationError {
    /// Which fact could not be derived. Consumers identify the failure by
    /// this kind, never by the message prose.
    pub kind: OracleDerivationKind,
    pub message: String,
}

/// The derivation steps that can fail closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleDerivationKind {
    MissingPrimal,
    MissingCompanion,
    SelectedInputCount,
    SelectedInputMismatch,
    NoRelationRow,
    AmbiguousRelationRows,
    PrimalNotResident,
    CompanionNoResultBinding,
    CompanionResultNotTuple,
    CompanionResultTypeNotTuple,
    CompanionTupleArity,
    UnclassifiedPlan,
}

impl std::fmt::Display for OracleDerivationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for OracleDerivationError {}

/// First subject-vs-oracle mismatch. The gate never passes on partial facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OracleViolation {
    pub kind: OracleViolationKind,
    pub detail: String,
}

/// Subject-vs-oracle mismatch category.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleViolationKind {
    KernelSequence,
    KernelPlan,
    ForwardAfterCompanion,
    LaunchOrder,
    ValueProfile,
    KernelReadWrite,
    Relation,
    Dependency,
    Root,
    Generation,
    Result,
}

impl OracleViolation {
    fn new(kind: OracleViolationKind, detail: impl Into<String>) -> Self {
        Self {
            kind,
            detail: detail.into(),
        }
    }
}

// ---------------------------------------------------------------------------
// Derivation: AIR → expected program facts
// ---------------------------------------------------------------------------

/// Derive expected facts from AIR and the carried lossless relation.
///
/// Walks AIR bodies and the relation carrier only — never lowers, plans, or
/// materializes. Proves one primal → companion pair at a time.
///
/// # Errors
///
/// Empty or ambiguous carrier, missing primal/companion, selected inputs
/// that disagree with the primal's tensor parameters, or a companion result
/// that is not an interpretable gradient tuple.
pub fn derive_expected_facts(
    air: &AirProgram,
    relation: &MirCompanionMap,
    types: &TypeTable,
) -> Result<ExpectedProgramFacts, OracleDerivationError> {
    let entry = sole_relation_entry(relation)?;
    let primal_fn = find_function(air, entry.primal).ok_or_else(|| OracleDerivationError {
        kind: OracleDerivationKind::MissingPrimal,
        message: format!(
            "primal DefId({}) is missing from the canonical AIR",
            entry.primal.0
        ),
    })?;
    let companion_fn =
        find_function(air, entry.companion).ok_or_else(|| OracleDerivationError {
            kind: OracleDerivationKind::MissingCompanion,
            message: format!(
                "companion DefId({}) is missing from the canonical AIR",
                entry.companion.0
            ),
        })?;

    // Selected inputs must be the primal tensor parameters: same count,
    // positions, and types.
    let primal_tensors = tensor_params(primal_fn, types);
    if entry.selected_inputs.len() != primal_tensors.len() {
        return Err(OracleDerivationError {
            kind: OracleDerivationKind::SelectedInputCount,
            message: format!(
                "relation carries {} selected inputs but the primal has {} tensor parameters",
                entry.selected_inputs.len(),
                primal_tensors.len()
            ),
        });
    }
    for (index, selected) in entry.selected_inputs.iter().enumerate() {
        if selected.position as usize != index || selected.ty != primal_tensors[index] {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::SelectedInputMismatch,
                message: format!(
                    "relation selected input {index} (position {}, type {}) does not match \
                     the primal tensor parameter at position {index} (type {})",
                    selected.position, selected.ty.0, primal_tensors[index].0
                ),
            });
        }
    }

    let element_count = tensor_element_count(types, primal_fn)
        .or_else(|| tensor_element_count(types, companion_fn))
        .unwrap_or(0);

    let kernels = vec![
        ExpectedKernel {
            origin: OriginFunctionKind::Primal,
            plan: plan_for(primal_fn),
            element_count,
        },
        ExpectedKernel {
            origin: OriginFunctionKind::Companion,
            plan: plan_for(companion_fn),
            element_count,
        },
    ];

    let mut values: Vec<ExpectedValue> = Vec::new();
    for &param_ty in &primal_tensors {
        values.push(expected_value(
            ExpectedValueSource::HostInput,
            param_ty,
            types,
        ));
    }
    values.push(expected_value(
        ExpectedValueSource::DeviceProduction,
        primal_fn.return_ty,
        types,
    ));
    for &gradient_ty in &companion_gradient_types(companion_fn, types)? {
        values.push(expected_value(
            ExpectedValueSource::DeviceProduction,
            gradient_ty,
            types,
        ));
    }

    // Primal return plus companion gradient fields. Assessment drops the
    // return when the subject wires it into a downstream kernel.
    let mut results: Vec<ExpectedResult> = vec![ExpectedResult {
        element_ty: tensor_element(types, primal_fn.return_ty).unwrap_or(primal_fn.return_ty),
        element_count: shape_element_count(types, primal_fn.return_ty),
    }];
    for &gradient_ty in &companion_gradient_types(companion_fn, types)? {
        results.push(ExpectedResult {
            element_ty: tensor_element(types, gradient_ty).unwrap_or(gradient_ty),
            element_count: shape_element_count(types, gradient_ty),
        });
    }

    Ok(ExpectedProgramFacts {
        kernels,
        values,
        results,
        relation: (*entry).clone(),
    })
}

/// Resolve the carrier's single device-resident primal → companion row.
///
/// # Errors
///
/// The carrier carries no relation row, carries more than one, or carries a
/// primal that is not device-resident.
fn sole_relation_entry(
    relation: &MirCompanionMap,
) -> Result<&LosslessMirCompanionEntry, OracleDerivationError> {
    let entries: Vec<&LosslessMirCompanionEntry> = relation.iter().collect();
    let entry: &LosslessMirCompanionEntry = match entries.len() {
        1 => entries[0],
        0 => {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::NoRelationRow,
                message: "the carrier carries no primal → companion relation row".to_owned(),
            });
        }
        many => {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::AmbiguousRelationRows,
                message: format!(
                    "the gate proves one primal → companion pair at a time; the carrier carries {many} rows"
                ),
            });
        }
    };
    if !entry.device_resident {
        return Err(OracleDerivationError {
            kind: OracleDerivationKind::PrimalNotResident,
            message: "the carried primal is not device-resident".to_owned(),
        });
    }
    Ok(entry)
}

// ---------------------------------------------------------------------------
// Assessment: materialized subject vs expected facts
// ---------------------------------------------------------------------------

/// Assess the materialized subject against the expected facts.
///
/// # Errors
///
/// Returns the first [`OracleViolation`] when the subject disagrees with the
/// expected facts or with its own carried kernel coherence.
pub fn assess_subject(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    expected: &ExpectedProgramFacts,
) -> Result<(), OracleViolation> {
    check_kernels(program, expected)?;
    check_launch_order(program, semantics, expected)?;
    check_value_profile(semantics, expected)?;
    check_kernel_read_write(program, semantics, expected)?;
    check_relation(semantics, expected)?;
    check_dependencies(program, semantics)?;
    check_roots(program, semantics)?;
    check_generations(program, semantics)?;
    check_results(program, semantics, expected)?;
    Ok(())
}

/// Forward kernel then companion; plan kinds must match the AIR-derived kinds.
fn check_kernels(
    program: &DeviceProgram,
    expected: &ExpectedProgramFacts,
) -> Result<(), OracleViolation> {
    if program.kernels.len() != expected.kernels.len() {
        return Err(OracleViolation::new(
            OracleViolationKind::KernelSequence,
            format!(
                "expected {} kernels (forward then companion), the materialized program has {}",
                expected.kernels.len(),
                program.kernels.len()
            ),
        ));
    }
    for (index, kernel) in program.kernels.iter().enumerate() {
        let expected_kernel = &expected.kernels[index];
        let actual = expected_plan_kind(&kernel.plan).map_err(|error| {
            OracleViolation::new(OracleViolationKind::KernelPlan, error.message)
        })?;
        if actual != expected_kernel.plan {
            return Err(OracleViolation::new(
                OracleViolationKind::KernelPlan,
                format!(
                    "kernel {index} ({}) carries plan kind {actual:?} but the AIR body derives {:?}",
                    expected_kernel.origin.label(),
                    expected_kernel.plan
                ),
            ));
        }
    }
    Ok(())
}

/// Companion launches follow every forward launch, and the sequence is a
/// topological order of the carried dependency graph.
fn check_launch_order(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    expected: &ExpectedProgramFacts,
) -> Result<(), OracleViolation> {
    let kernel_origins: Vec<OriginFunctionKind> = program
        .kernels
        .iter()
        .enumerate()
        .map(|(index, _)| expected.kernels[index].origin)
        .collect();
    let mut seen_companion = false;
    for launch in &program.launches {
        let Some(&origin) = kernel_origins.get(launch.kernel_index) else {
            return Err(OracleViolation::new(
                OracleViolationKind::KernelSequence,
                format!(
                    "launch {:?} references kernel index {} outside the kernel list",
                    launch.id, launch.kernel_index
                ),
            ));
        };
        if origin == OriginFunctionKind::Companion {
            seen_companion = true;
        } else if seen_companion {
            return Err(OracleViolation::new(
                OracleViolationKind::ForwardAfterCompanion,
                "a forward launch appears after a companion launch in the execution sequence",
            ));
        }
    }
    for edge in &semantics.dependencies {
        let Some(producer_position) = position_of(&program.launches, edge.producer) else {
            continue;
        };
        let Some(consumer_position) = position_of(&program.launches, edge.consumer) else {
            continue;
        };
        if producer_position >= consumer_position {
            return Err(OracleViolation::new(
                OracleViolationKind::LaunchOrder,
                format!(
                    "launch {:?} (producer of buffer {:?} version {}) runs at or after its consumer {:?}",
                    edge.producer, edge.buffer, edge.version, edge.consumer
                ),
            ));
        }
    }
    Ok(())
}

/// Materialized values must match the expected shape multiset, including
/// host-provided count.
///
/// A value with no explicit generation was never written by any launch, so
/// it is host-provided. Constructor origin tags (`HostInput` vs `MirLocal`)
/// are ignored; the write facts are the classification.
fn check_value_profile(
    semantics: &DeviceSemantics,
    expected: &ExpectedProgramFacts,
) -> Result<(), OracleViolation> {
    let expected_shapes: Vec<(TypeId, u64)> = expected
        .values
        .iter()
        .map(|value| (value.element_ty, value.element_count))
        .collect();
    let expected_host_inputs = expected
        .values
        .iter()
        .filter(|value| value.source == ExpectedValueSource::HostInput)
        .count();
    let mut actual_shapes: Vec<(TypeId, u64)> = semantics
        .values
        .iter()
        .map(|value| (value.element_ty.semantic_id(), value.element_count))
        .collect();
    let actual_host_inputs = host_input_ids(semantics).len();
    let (missing, unexpected) = match_shape_multiset(&expected_shapes, &mut actual_shapes);
    if unexpected > 0 || missing > 0 {
        return Err(OracleViolation::new(
            OracleViolationKind::ValueProfile,
            format!(
                "value profile mismatch: {missing} expected value shapes missing, {unexpected} unexpected value shapes present"
            ),
        ));
    }
    if actual_host_inputs != expected_host_inputs {
        return Err(OracleViolation::new(
            OracleViolationKind::ValueProfile,
            format!(
                "expected {expected_host_inputs} host-provided values, the program carries {actual_host_inputs}"
            ),
        ));
    }
    Ok(())
}

/// Values never written by any launch — the host-provided inputs.
fn host_input_ids(semantics: &DeviceSemantics) -> Vec<SemanticValueId> {
    semantics
        .values
        .iter()
        .filter(|value| {
            !semantics
                .generations
                .iter()
                .any(|generation| generation.value == value.id)
        })
        .map(|value| value.id)
        .collect()
}

/// Forward writes the primal return and reads each host input once.
/// Companion writes the gradient values and must read every host input; it
/// may also read the primal return (upstream cotangent). Resources bind
/// through the subject's own value ids, so a same-shape substitution is
/// still caught.
fn check_kernel_read_write(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    expected: &ExpectedProgramFacts,
) -> Result<(), OracleViolation> {
    let return_shape = expected.return_shape();
    let gradient_shapes: Vec<(TypeId, u64)> = expected
        .values
        .iter()
        .filter(|value| {
            value.source == ExpectedValueSource::DeviceProduction
                && (value.element_ty, value.element_count) != return_shape
        })
        .map(|value| (value.element_ty, value.element_count))
        .collect();

    let host_input_ids = host_input_ids(semantics);
    let return_ids: Vec<SemanticValueId> = semantics
        .values
        .iter()
        .filter(|value| {
            !host_input_ids.contains(&value.id)
                && (value.element_ty.semantic_id(), value.element_count) == return_shape
        })
        .map(|value| value.id)
        .collect();
    let gradient_ids: Vec<SemanticValueId> = semantics
        .values
        .iter()
        .filter(|value| {
            !host_input_ids.contains(&value.id)
                && gradient_shapes.contains(&(value.element_ty.semantic_id(), value.element_count))
        })
        .map(|value| value.id)
        .collect();

    let value_of_buffer = |buffer: radix_kir_lower::device_program::BufferId| {
        semantics
            .bindings
            .iter()
            .find(|binding| binding.buffer == buffer)
            .map(|binding| binding.value)
    };

    for (index, kernel) in program.kernels.iter().enumerate() {
        let origin = expected.kernels[index].origin;
        let mut reads: Vec<SemanticValueId> = Vec::new();
        let mut writes: Vec<SemanticValueId> = Vec::new();
        for resource in &kernel.resources {
            let Some(value) = value_of_buffer(resource.buffer.id) else {
                return Err(OracleViolation::new(
                    OracleViolationKind::KernelReadWrite,
                    format!(
                        "kernel {index} binds buffer {:?} which no semantic value is bound to",
                        resource.buffer.id
                    ),
                ));
            };
            match resource.access {
                MirKernelResourceAccess::Read => reads.push(value),
                MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite => {
                    writes.push(value);
                }
            }
        }
        match origin {
            OriginFunctionKind::Primal => {
                if multiset_differ_values(&writes, &return_ids) || return_ids.is_empty() {
                    return Err(OracleViolation::new(
                        OracleViolationKind::KernelReadWrite,
                        format!(
                            "forward kernel writes value ids {writes:?} but must write exactly the primal return value(s) {return_ids:?}"
                        ),
                    ));
                }
                if multiset_differ_values(&reads, &host_input_ids) {
                    return Err(OracleViolation::new(
                        OracleViolationKind::KernelReadWrite,
                        format!(
                            "forward kernel reads value ids {reads:?} but must read exactly the host-provided input values {host_input_ids:?}"
                        ),
                    ));
                }
            }
            OriginFunctionKind::Companion => {
                if multiset_differ_values(&writes, &gradient_ids) {
                    return Err(OracleViolation::new(
                        OracleViolationKind::KernelReadWrite,
                        format!(
                            "companion kernel writes value ids {writes:?} but must write exactly the gradient values {gradient_ids:?}"
                        ),
                    ));
                }
                check_companion_reads(&reads, &host_input_ids, &return_ids)?;
            }
        }
    }
    Ok(())
}

/// A companion kernel must read every host input and nothing else.
///
/// # Errors
///
/// A host input the companion does not read, or a read value that is neither a
/// host input nor the primal return.
fn check_companion_reads(
    reads: &[SemanticValueId],
    host_input_ids: &[SemanticValueId],
    return_ids: &[SemanticValueId],
) -> Result<(), OracleViolation> {
    for host in host_input_ids {
        if !reads.contains(host) {
            return Err(OracleViolation::new(
                OracleViolationKind::KernelReadWrite,
                format!(
                    "companion kernel reads value ids {reads:?} but must read the host-provided input value {host:?}"
                ),
            ));
        }
    }
    for read in reads {
        let allowed = host_input_ids.contains(read) || return_ids.contains(read);
        if !allowed {
            return Err(OracleViolation::new(
                OracleViolationKind::KernelReadWrite,
                format!("companion kernel reads an unexpected value {read:?}"),
            ));
        }
    }
    Ok(())
}

/// Carried relation must be exactly the expected lossless row.
fn check_relation(
    semantics: &DeviceSemantics,
    expected: &ExpectedProgramFacts,
) -> Result<(), OracleViolation> {
    if semantics.relations.len() != 1 {
        return Err(OracleViolation::new(
            OracleViolationKind::Relation,
            format!(
                "expected exactly one carried relation row, found {}",
                semantics.relations.len()
            ),
        ));
    }
    if semantics.relations[0] != expected.relation {
        return Err(OracleViolation::new(
            OracleViolationKind::Relation,
            "the carried relation row disagrees with the expected lossless relation \
             (primal, companion, derivative, device-residency, or the gradient-to-parameter identity)",
        ));
    }
    Ok(())
}

/// Carried producer/consumer edges must be exactly the subject's data-flow
/// pairs: every real flow is declared, and every declared edge is a real
/// produced/consumed buffer version.
fn check_dependencies(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
) -> Result<(), OracleViolation> {
    let pairs = program.buffer_registry().data_flow_pairs();
    let carried: Vec<DataFlowPair> = semantics
        .dependencies
        .iter()
        .map(|edge| DataFlowPair {
            buffer: edge.buffer,
            version: edge.version,
            producer: edge.producer,
            consumer: edge.consumer,
        })
        .collect();
    let (missing, spurious) = unmatched_data_flows(&pairs, &carried);
    if !missing.is_empty() || !spurious.is_empty() {
        return Err(OracleViolation::new(
            OracleViolationKind::Dependency,
            format!(
                "the carried dependency graph is not exactly the subject's data-flow: \
                 {missing:?} produced/consumed flows are missing, {spurious:?} carried edges have no real flow"
            ),
        ));
    }
    Ok(())
}

/// Compare flow occurrences, preserving repeats from repeated resource accesses.
fn unmatched_data_flows(
    expected: &[DataFlowPair],
    actual: &[DataFlowPair],
) -> (Vec<DataFlowPair>, Vec<DataFlowPair>) {
    let mut unmatched_actual = actual.to_vec();
    let mut missing = Vec::new();
    for flow in expected {
        if let Some(index) = unmatched_actual
            .iter()
            .position(|candidate| candidate == flow)
        {
            unmatched_actual.swap_remove(index);
        } else {
            missing.push(*flow);
        }
    }
    (missing, unmatched_actual)
}

/// Carried roots are the launches nothing consumes.
fn check_roots(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
) -> Result<(), OracleViolation> {
    let consumed: Vec<LaunchId> = semantics
        .dependencies
        .iter()
        .map(|edge| edge.consumer)
        .collect();
    let mut expected_roots: Vec<LaunchId> = program
        .launches
        .iter()
        .map(|launch| launch.id)
        .filter(|id| !consumed.contains(id))
        .collect();
    expected_roots.sort();
    let mut actual = semantics.roots.clone();
    actual.sort();
    if actual != expected_roots {
        return Err(OracleViolation::new(
            OracleViolationKind::Root,
            format!(
                "carried roots {actual:?} disagree with the unconsumed launches {expected_roots:?}"
            ),
        ));
    }
    Ok(())
}

/// Each value's generations are the contiguous chain 1..=n in launch order,
/// and each producing launch writes that value's buffer.
fn check_generations(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
) -> Result<(), OracleViolation> {
    let write_launches: Vec<(LaunchId, SemanticValueId)> = program
        .launches
        .iter()
        .flat_map(|launch| {
            let kernel = program.kernels.get(launch.kernel_index);
            kernel.into_iter().flat_map(move |kernel| {
                kernel.resources.iter().filter_map(move |resource| {
                    if !matches!(
                        resource.access,
                        MirKernelResourceAccess::Write | MirKernelResourceAccess::ReadWrite
                    ) {
                        return None;
                    }
                    semantics
                        .bindings
                        .iter()
                        .find(|binding| binding.buffer == resource.buffer.id)
                        .map(|binding| (launch.id, binding.value))
                })
            })
        })
        .collect();

    for value in &semantics.values {
        let mut gens: Vec<&ValueGeneration> = semantics
            .generations
            .iter()
            .filter(|generation| generation.value == value.id)
            .collect();
        gens.sort_by_key(|generation| generation.produced_by.0);
        let expected_gens: Vec<u32> = (1..=u32::try_from(gens.len()).unwrap_or(u32::MAX)).collect();
        let actual_gens: Vec<u32> = gens
            .iter()
            .map(|generation| generation.generation)
            .collect();
        if actual_gens != expected_gens {
            return Err(OracleViolation::new(
                OracleViolationKind::Generation,
                format!(
                    "value {:?} carries generations {actual_gens:?} but must be the contiguous chain {expected_gens:?}",
                    value.id
                ),
            ));
        }
        for generation in gens {
            if !write_launches.contains(&(generation.produced_by, value.id)) {
                return Err(OracleViolation::new(
                    OracleViolationKind::Generation,
                    format!(
                        "value {:?} generation {} names launch {:?}, but that launch's kernel does not write the value's buffer",
                        value.id, generation.generation, generation.produced_by
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Declared results must match the expected observation rows: primal return
/// when not consumed downstream, plus companion gradient fields. Each result
/// row needs an explicit observation fact.
fn check_results(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    expected: &ExpectedProgramFacts,
) -> Result<(), OracleViolation> {
    let return_shape = expected.return_shape();
    let forward_consumed = consumed_by_kernel(program, semantics, return_shape);
    let mut expected_shapes: Vec<(TypeId, u64)> = Vec::new();
    for result in &expected.results {
        if !(forward_consumed && (result.element_ty, result.element_count) == return_shape) {
            expected_shapes.push((result.element_ty, result.element_count));
        }
    }
    let mut actual_shapes: Vec<(TypeId, u64)> = program
        .results
        .iter()
        .map(|result| {
            (
                result.version.element_ty.semantic_id(),
                result.version.element_count,
            )
        })
        .collect();
    let (missing, unexpected) = match_shape_multiset(&expected_shapes, &mut actual_shapes);
    if unexpected > 0 || missing > 0 {
        return Err(OracleViolation::new(
            OracleViolationKind::Result,
            format!(
                "declared results mismatch: {missing} expected observation rows missing, {unexpected} unexpected result rows present"
            ),
        ));
    }
    // Observation coupling: a result row is not enough; the fact must exist.
    for result in &program.results {
        let declared = semantics.observations.iter().any(|observation| {
            observation.buffer == result.buffer.id
                && observation.version == result.version.version
                && observation.at_launch == result.produced_by
        });
        if !declared {
            return Err(OracleViolation::new(
                OracleViolationKind::Result,
                format!(
                    "result row for buffer {:?} version {} has no explicit observation fact",
                    result.buffer.id, result.version.version
                ),
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// AIR plan classification and shape facts
// ---------------------------------------------------------------------------

/// Any Sum / Mean / `SumAxis` collection op makes the kernel a reduction;
/// otherwise the body is elementwise.
fn plan_for(function: &AirFunction) -> ExpectedKernelPlan {
    let has_reduction = function.body.bindings.iter().any(|binding| {
        let AirExpr::TensorOp { op, .. } = &binding.expr else {
            return false;
        };
        matches!(
            ExpectedCollectionOp::from_tensor_op(*op),
            Some(
                ExpectedCollectionOp::Sum
                    | ExpectedCollectionOp::SumAxis
                    | ExpectedCollectionOp::TensorMean
            )
        )
    });
    if has_reduction {
        ExpectedKernelPlan::Reduction
    } else {
        ExpectedKernelPlan::Elementwise
    }
}

/// First tensor parameter's literal element count (`None` for non-literal
/// shapes).
fn tensor_element_count(types: &TypeTable, function: &AirFunction) -> Option<u64> {
    function
        .params
        .iter()
        .find_map(|param| match types.get(param.ty) {
            Type::Tensor(_, shape_id) => literal_element_count(types, *shape_id),
            _ => None,
        })
}

/// Literal tensor element count, or the product of literal dims (empty
/// tuple is rank-0 → 1). Non-tensor / non-literal shapes are `0`.
fn shape_element_count(types: &TypeTable, ty: TypeId) -> u64 {
    match types.get(ty) {
        Type::Tensor(_, shape_id) => literal_element_count(types, *shape_id).unwrap_or(0),
        _ => 0,
    }
}

fn literal_element_count(types: &TypeTable, shape_id: radix_types::IndexId) -> Option<u64> {
    match types.get_index(shape_id) {
        IndexExpr::Literal(count) => Some(*count),
        IndexExpr::Tuple(dims) => {
            let mut product: u64 = 1;
            for &dim in dims {
                match types.get_index(dim) {
                    IndexExpr::Literal(count) => product = product.saturating_mul(*count),
                    _ => return None,
                }
            }
            Some(product)
        }
        _ => None,
    }
}

/// Tensor-typed parameter types, in parameter order.
fn tensor_params(function: &AirFunction, types: &TypeTable) -> Vec<TypeId> {
    function
        .params
        .iter()
        .filter(|param| matches!(types.get(param.ty), Type::Tensor(_, _)))
        .map(|param| param.ty)
        .collect()
}

/// Companion result-tuple field types. Fail-closed when the result is not a
/// tuple.
fn companion_gradient_types(
    function: &AirFunction,
    types: &TypeTable,
) -> Result<Vec<TypeId>, OracleDerivationError> {
    let result = function
        .body
        .bindings
        .last()
        .ok_or_else(|| OracleDerivationError {
            kind: OracleDerivationKind::CompanionNoResultBinding,
            message: "companion body has no result binding".to_owned(),
        })?;
    let AirExpr::Tuple(elements) = &result.expr else {
        return Err(OracleDerivationError {
            kind: OracleDerivationKind::CompanionResultNotTuple,
            message: format!(
                "companion result is not a gradient tuple: {:?}",
                result.expr
            ),
        });
    };
    let Type::Tuple(fields) = types.get(result.ty) else {
        return Err(OracleDerivationError {
            kind: OracleDerivationKind::CompanionResultTypeNotTuple,
            message: "companion result type is not a tuple".to_owned(),
        });
    };
    if fields.len() != elements.len() {
        return Err(OracleDerivationError {
            kind: OracleDerivationKind::CompanionTupleArity,
            message: "companion result tuple arity disagrees with its type".to_owned(),
        });
    }
    Ok(fields.clone())
}

fn expected_value(source: ExpectedValueSource, ty: TypeId, types: &TypeTable) -> ExpectedValue {
    ExpectedValue {
        source,
        element_ty: tensor_element(types, ty).unwrap_or(ty),
        element_count: shape_element_count(types, ty),
    }
}

/// Element type of `tensor<T, shape>`; `None` for a non-tensor type.
fn tensor_element(types: &TypeTable, ty: TypeId) -> Option<TypeId> {
    match types.get(ty) {
        Type::Tensor(element, _) => Some(*element),
        _ => None,
    }
}

fn find_function(air: &AirProgram, def_id: radix_hir::DefId) -> Option<&AirFunction> {
    air.functions
        .iter()
        .find(|function| function.source == def_id)
}

/// Map a materialized plan onto this oracle's plan-kind classification.
fn expected_plan_kind(
    plan: &CollectionKernelPlan,
) -> Result<ExpectedKernelPlan, OracleDerivationError> {
    Ok(match plan {
        // Lane-form, elementwise and per-element recipes all run the
        // elementwise 1D contract (one lane per element; see
        // `device_program_plans`). Rank-2 transpose dispatches one thread per
        // output element, and the softmax/layer-norm, SSM and inference
        // recipe bodies are represented as one AIR tensor operation in the
        // independent table rather than a reduction binding — keep them
        // reachable instead of panicking when a future device fixture carries
        // their concrete materialized plan.
        CollectionKernelPlan::Elementwise
        | CollectionKernelPlan::LaneGrid { .. }
        | CollectionKernelPlan::SingleLane
        | CollectionKernelPlan::Transpose(_)
        | CollectionKernelPlan::Permute(_)
        | CollectionKernelPlan::RowSoftmax(_)
        | CollectionKernelPlan::LayerNormalization(_)
        | CollectionKernelPlan::SsmConv1d(_)
        | CollectionKernelPlan::SsmScan(_)
        | CollectionKernelPlan::Gather(_)
        | CollectionKernelPlan::RmsNormalization(_)
        | CollectionKernelPlan::Rope(_)
        | CollectionKernelPlan::CausalMaskedSoftmax(_)
        | CollectionKernelPlan::BatchedAttention(_) => ExpectedKernelPlan::Elementwise,
        // C4-8: a grid reduction's stages combine through the tree floor. The
        // matmul family, `SumAxis` (the independent oracle's reduction
        // operation), and SFR-5's declared distributed sum all classify in
        // the same reduction class.
        CollectionKernelPlan::GridReduce { .. }
        | CollectionKernelPlan::TreeReduction(_)
        | CollectionKernelPlan::TiledMatMul(_)
        | CollectionKernelPlan::SharedInputGemv(_)
        | CollectionKernelPlan::QuantizedMatMul(_)
        | CollectionKernelPlan::GroupedMatMul(_)
        | CollectionKernelPlan::AxisReduction(_)
        | CollectionKernelPlan::DistributedSum(_) => ExpectedKernelPlan::Reduction,
        // The independent AIR table has no cross-entropy classification; fail closed.
        // The independent AIR oracle does not classify indexed recipes.
        CollectionKernelPlan::ScatterAdd(_) | CollectionKernelPlan::Indexed(_) => {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::UnclassifiedPlan,
                message: "the AIR oracle has no scatter-add or indexed classification".to_owned(),
            });
        }
        CollectionKernelPlan::CruxEntropia(_) | CollectionKernelPlan::IntegerCrossEntropy(_) => {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::UnclassifiedPlan,
                message: "the AIR oracle has no cross-entropy classification for plan CruxEntropia"
                    .to_owned(),
            });
        }
        CollectionKernelPlan::LogSumExp(_) => {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::UnclassifiedPlan,
                message: "the AIR oracle has no logsumexp classification".to_owned(),
            });
        }
        CollectionKernelPlan::Topk(_) => {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::UnclassifiedPlan,
                message: "the AIR oracle has no tensor topk classification".to_owned(),
            });
        }
        // The independent AIR collection-op table has no prefix-scan op, so
        // the oracle can derive neither expected kind for a scan; fail closed
        // rather than classify it as a reduction or an elementwise kernel.
        CollectionKernelPlan::Scan { .. } => {
            return Err(OracleDerivationError {
                kind: OracleDerivationKind::UnclassifiedPlan,
                message: "the AIR oracle has no prefix-scan classification for plan Scan"
                    .to_owned(),
            });
        }
    })
}

/// Greedily remove one occurrence of each expected shape from `actual` and
/// return `(missing, unexpected)`: expected shapes with no match, and actual
/// shapes left over. Matching is a multiset, so duplicate gradients consume
/// duplicate expected entries.
fn match_shape_multiset(
    expected: &[(TypeId, u64)],
    actual: &mut Vec<(TypeId, u64)>,
) -> (usize, usize) {
    let mut missing = 0_usize;
    for shape in expected {
        if let Some(index) = actual.iter().position(|candidate| candidate == shape) {
            actual.swap_remove(index);
        } else {
            missing += 1;
        }
    }
    (missing, actual.len())
}

/// Order-independent inequality of value-id multisets.
fn multiset_differ_values(left: &[SemanticValueId], right: &[SemanticValueId]) -> bool {
    if left.len() != right.len() {
        return true;
    }
    let mut right = right.to_vec();
    for item in left {
        if let Some(index) = right.iter().position(|candidate| candidate == item) {
            right.swap_remove(index);
        } else {
            return true;
        }
    }
    !right.is_empty()
}

/// True when a buffer of this shape is read by another launch (forward
/// output becomes an intermediate, not an observation).
fn consumed_by_kernel(
    program: &DeviceProgram,
    semantics: &DeviceSemantics,
    shape: (TypeId, u64),
) -> bool {
    let buffers: Vec<radix_kir_lower::device_program::BufferId> = semantics
        .values
        .iter()
        .filter(|value| (value.element_ty.semantic_id(), value.element_count) == shape)
        .filter_map(|value| {
            semantics
                .bindings
                .iter()
                .find(|binding| binding.value == value.id)
                .map(|binding| binding.buffer)
        })
        .collect();
    for launch in &program.launches {
        let Some(kernel) = program.kernels.get(launch.kernel_index) else {
            continue;
        };
        for resource in &kernel.resources {
            if resource.access == MirKernelResourceAccess::Read
                && buffers.contains(&resource.buffer.id)
            {
                return true;
            }
        }
    }
    false
}

fn position_of(
    launches: &[radix_kir_lower::device_program::LaunchUnit],
    id: LaunchId,
) -> Option<usize> {
    launches.iter().position(|launch| launch.id == id)
}

#[cfg(test)]
#[path = "device_program_oracle_test.rs"]
mod device_program_oracle_tests;
