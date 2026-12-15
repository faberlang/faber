//! 3R U6 actual-program equivalence gate tests (stage-3r-delivery.md §4 U6,
//! G6/R8).
//!
//! The gate takes the **materialized [`DeviceProgram`] + [`DeviceSemantics`]**
//! as subject and compares it with the **independent semantic oracle**
//! (`device_program_oracle.rs`), which derives the expected facts directly
//! from AIR — never through the production AIR→MIR path. Proven here:
//!
//! 1. **The gate passes** on the materialized Mul+Mean program and on a
//!    dependent two-launch materialization (companion consumes the forward's
//!    output).
//! 2. **The mutation suite fails the gate** for every named mutation:
//!    kernel removed, kernel reordered, resource/generation substituted,
//!    dependency dropped, result changed, and gradient associated with the
//!    wrong parameter.
//! 3. **The oracle is independent**: the oracle and the gate live in the
//!    test-side crate `radix-air-oracle`, which has no dependency edge to
//!    `radix-air` — re-entering `to_mir_program` is a compile error there,
//!    not a source-scan claim (defect-audit P0-1 / design note).
//! 4. The canonical-facts and numeric gates from validation step 3 stay green.

use crate::test_support::{make_simple_loss_primal, setup_mul_mean_types};
use handroll::FxHashMap;
use radix_air::{AirNameAllocator, AirProgram, reverse_ad::transform_reverse_ad};
use radix_air_oracle::device_program_oracle::{
    ExpectedKernelPlan, ExpectedValueSource, derive_expected_facts,
};
use radix_air_oracle::origin_preservation::{
    EquivalenceViolationKind, MaterializedProgram, prove_actual_program_equivalence,
};
use radix_hir::DefId;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceProgram,
    DeviceProgramLifetime, DeviceResource, KernelLaunchPlan, KernelUnit, LaunchId, LaunchUnit,
    ObservationCadence, ResultBuffer,
};
use radix_kir_lower::device_semantics::{
    DependencyEdge, DeviceSemantics, InitializationFact, InitializationPolicy,
    LosslessMirCompanionEntry, MirCompanionSelectedInput, MirCompanionSelectedOutput,
    ObservationFact, SemanticValue, SemanticValueId, SemanticValueOrigin, ValueBinding,
    ValueGeneration,
};
use radix_kir_lower::{
    BarrierPhase, BarrierPoint, CollectionKernelPlan, OobPaddingPolicy, ReduceOp, ReductionPlan,
    SharedMemoryLayout,
};
use radix_lexer::Symbol;
use radix_mir::device::{MirCompanionDerivativeKind, MirCompanionMap};
use radix_mir::{
    MirFunctionId, MirKernelDispatchSize, MirKernelResourceAccess, MirKernelWorkgroupCount,
    MirTensorStorageLayout, MirType, MirWorkgroupSize,
};
use radix_types::{Type, TypeId, TypeTable};

/// The S3-B1 fixture element count (`N = 1000`, non-power-of-two).
const N: u64 = 1000;

/// Reduction workgroup lane count (power of two).
const WORKGROUP_X: u32 = 64;

/// A freshly allocated `DefId` for the generated companion.
const COMPANION_DEF_ID: DefId = DefId(900);

/// The complete fixture: the canonical AIR program, the type table, the
/// primal/companion `DefId`s, and the lossless relation carrier.
struct Fixture {
    program: AirProgram,
    types: TypeTable,
    primal: DefId,
    companion: DefId,
    carrier: MirCompanionMap,
    tensor_ty: TypeId,
    f32_ty: TypeId,
}

fn build_fixture() -> Fixture {
    let (types, tensor_ty, scalar_ty) = setup_mul_mean_types(N);
    let f32_ty = match types.get(tensor_ty) {
        Type::Tensor(element, _) => *element,
        _ => unreachable!("fixture tensor type"),
    };
    let primal = make_simple_loss_primal(tensor_ty, scalar_ty);
    let primal_def = primal.source;
    let mut names = AirNameAllocator::new();
    let companion = transform_reverse_ad(
        &primal,
        &mut names,
        &types,
        &FxHashMap::default(),
        COMPANION_DEF_ID,
        Symbol(7),
        &FxHashMap::default(),
    )
    .expect("companion generation for the Mul+Mean fixture");
    let program = AirProgram {
        functions: vec![primal, companion],
    };
    let mut carrier = MirCompanionMap::default();
    carrier.insert(LosslessMirCompanionEntry {
        primal: primal_def,
        companion: COMPANION_DEF_ID,
        derivative: MirCompanionDerivativeKind::ReverseModeVjp,
        device_resident: true,
        selected_inputs: vec![
            MirCompanionSelectedInput {
                param: primal_def,
                position: 0,
                ty: tensor_ty,
                gradient_slot: 0,
                gradient_plan: None,
            },
            MirCompanionSelectedInput {
                param: primal_def,
                position: 1,
                ty: tensor_ty,
                gradient_slot: 1,
                gradient_plan: None,
            },
        ],
        selected_outputs: vec![MirCompanionSelectedOutput {
            position: 0,
            ty: scalar_ty,
            upstream_gradient_ty: scalar_ty,
        }],
    });

    Fixture {
        program,
        types,
        primal: primal_def,
        companion: COMPANION_DEF_ID,
        carrier,
        tensor_ty,
        f32_ty,
    }
}

// ---------------------------------------------------------------------------
// Materialized subject fixtures
// ---------------------------------------------------------------------------

/// A valid tree-reduction plan for a length-`n` mean reduction (the shared
/// recipe the emitters lower from; built to the plan's own validation rules).
fn reduction_plan(n: u64) -> CollectionKernelPlan {
    let partials = n.div_ceil(u64::from(WORKGROUP_X));
    let mut barriers = vec![BarrierPoint {
        after: BarrierPhase::SharedMemoryLoad,
    }];
    for _ in 0..WORKGROUP_X.trailing_zeros() {
        barriers.push(BarrierPoint {
            after: BarrierPhase::ReductionStep,
        });
    }
    CollectionKernelPlan::TreeReduction(ReductionPlan {
        op: ReduceOp::Mean,
        length: n,
        workgroup_x: WORKGROUP_X,
        partials,
        shared_memory: SharedMemoryLayout {
            element_byte_width: 4,
            slot_count: WORKGROUP_X,
            buffer_name: "wg_shared".to_owned(),
        },
        barriers,
        oob_padding: OobPaddingPolicy::ZeroFill,
    })
}

fn launch_plan(n: u64) -> KernelLaunchPlan {
    KernelLaunchPlan {
        workgroup: MirWorkgroupSize {
            x: WORKGROUP_X,
            y: 1,
            z: 1,
        },
        dispatch_size: MirKernelDispatchSize { x: n, y: 1, z: 1 },
        workgroup_count: MirKernelWorkgroupCount {
            x: n.div_ceil(u64::from(WORKGROUP_X)),
            y: 1,
            z: 1,
        },
    }
}

/// One materialized buffer slot (identity + version + binding + access).
#[derive(Clone)]
struct Slot {
    id: BufferId,
    name: &'static str,
    role: BufferRole,
    count: u64,
    binding: u32,
    access: MirKernelResourceAccess,
}

fn slot_resource(f32_ty: TypeId, slot: &Slot, version: u32) -> DeviceResource {
    DeviceResource {
        buffer: BufferIdentity {
            id: slot.id,
            name: slot.name.to_owned(),
            role: slot.role,
            storage: MirTensorStorageLayout::DeviceHandle,
            lifetime: BufferLifetime::PerStep,
        },
        version: BufferVersion {
            version,
            element_ty: MirType::semantic(f32_ty),
            element_count: slot.count,
            shape: None,
            reduced_projection: None,
        },
        binding: Binding {
            group: 0,
            binding: slot.binding,
        },
        access: slot.access,
    }
}

fn value(
    id: u32,
    name: &str,
    f32_ty: TypeId,
    count: u64,
    origin: SemanticValueOrigin,
) -> SemanticValue {
    SemanticValue {
        id: SemanticValueId(id),
        name: name.to_owned(),
        element_ty: MirType::semantic(f32_ty),
        element_count: count,
        origin,
    }
}

/// The materialized Mul+Mean program (U4 constructor shape):
///
/// - kernel 0 (forward): reads x, w; writes the mean scalar.
/// - kernel 1 (companion): reads x, w; writes the two gradients. When
///   `companion_reads_mean`, the companion also reads the forward's mean
///   output as its upstream cotangent (wiring the mean buffer `InOut`), which
///   creates the forward→companion data-flow edge the dependency mutation
///   exercises; otherwise the mean stays an Output result.
fn materialized_subject(fixture: &Fixture, companion_reads_mean: bool) -> MaterializedProgram {
    let f32_ty = fixture.f32_ty;
    let x = Slot {
        id: BufferId(1),
        name: "x",
        role: BufferRole::Input,
        count: N,
        binding: 0,
        access: MirKernelResourceAccess::Read,
    };
    let w = Slot {
        id: BufferId(2),
        name: "w",
        role: BufferRole::Input,
        count: N,
        binding: 1,
        access: MirKernelResourceAccess::Read,
    };
    let mean_role = if companion_reads_mean {
        BufferRole::InOut
    } else {
        BufferRole::Output
    };
    let mean = Slot {
        id: BufferId(3),
        name: "mean",
        role: mean_role,
        count: 1,
        binding: 2,
        access: MirKernelResourceAccess::Write,
    };
    let grad_x = Slot {
        id: BufferId(4),
        name: "grad_x",
        role: BufferRole::Output,
        count: N,
        binding: 2,
        access: MirKernelResourceAccess::Write,
    };
    let grad_w = Slot {
        id: BufferId(5),
        name: "grad_w",
        role: BufferRole::Output,
        count: N,
        binding: 3,
        access: MirKernelResourceAccess::Write,
    };

    let forward = KernelUnit {
        function: MirFunctionId(0),
        entry: "mul_mean_forward".to_owned(),
        library_operation: radix_kir_lower::device_plan_compiler::LibraryOperation::Generated,
        plan: reduction_plan(N),
        resources: vec![
            slot_resource(f32_ty, &x, 1),
            slot_resource(f32_ty, &w, 1),
            slot_resource(f32_ty, &mean, 1),
        ],
        launch: launch_plan(N),
    };
    let mut companion_resources = vec![slot_resource(f32_ty, &x, 1), slot_resource(f32_ty, &w, 1)];
    let mut grad_x_slot = grad_x.clone();
    let mut grad_w_slot = grad_w.clone();
    if companion_reads_mean {
        let mut mean_read = mean.clone();
        mean_read.access = MirKernelResourceAccess::Read;
        companion_resources.push(slot_resource(f32_ty, &mean_read, 1));
        // The mean read occupies binding 2; the gradients shift up.
        grad_x_slot.binding = 3;
        grad_w_slot.binding = 4;
    }
    companion_resources.push(slot_resource(f32_ty, &grad_x_slot, 1));
    companion_resources.push(slot_resource(f32_ty, &grad_w_slot, 1));
    let companion = KernelUnit {
        function: MirFunctionId(1),
        entry: "mul_mean_companion".to_owned(),
        library_operation: radix_kir_lower::device_plan_compiler::LibraryOperation::Generated,
        plan: reduction_plan(N),
        resources: companion_resources,
        launch: launch_plan(N),
    };

    let launch1 = LaunchId(1);
    let launch2 = LaunchId(2);
    let program = DeviceProgram {
        loop_launches: Default::default(),
        kernels: vec![forward, companion],
        launches: vec![
            LaunchUnit {
                id: launch1,
                kernel_index: 0,
            },
            LaunchUnit {
                id: launch2,
                kernel_index: 1,
            },
        ],
        lifetime: DeviceProgramLifetime::SingleRun,
        results: {
            // F6: results name declared observation points only. When the
            // companion consumes the mean, the mean buffer is an InOut
            // intermediate — not a result; the gradients always are.
            let mut results: Vec<ResultBuffer> = Vec::new();
            if !companion_reads_mean {
                results.push(ResultBuffer {
                    buffer: BufferIdentity {
                        id: mean.id,
                        name: mean.name.to_owned(),
                        role: mean.role,
                        storage: MirTensorStorageLayout::DeviceHandle,
                        lifetime: BufferLifetime::PerStep,
                    },
                    version: BufferVersion {
                        version: 1,
                        element_ty: MirType::semantic(f32_ty),
                        element_count: mean.count,
                        shape: None,
                        reduced_projection: None,
                    },
                    role: mean.role,
                    produced_by: launch1,
                    cadence: ObservationCadence::EndOfRun,
                });
            }
            for slot in [&grad_x, &grad_w] {
                results.push(ResultBuffer {
                    buffer: BufferIdentity {
                        id: slot.id,
                        name: slot.name.to_owned(),
                        role: slot.role,
                        storage: MirTensorStorageLayout::DeviceHandle,
                        lifetime: BufferLifetime::PerStep,
                    },
                    version: BufferVersion {
                        version: 1,
                        element_ty: MirType::semantic(f32_ty),
                        element_count: slot.count,
                        shape: None,
                        reduced_projection: None,
                    },
                    role: slot.role,
                    produced_by: launch2,
                    cadence: ObservationCadence::EndOfRun,
                });
            }
            results
        },
    };

    let relations: Vec<LosslessMirCompanionEntry> = fixture.carrier.iter().cloned().collect();
    let mut observations = Vec::new();
    if !companion_reads_mean {
        observations.push(ObservationFact {
            buffer: mean.id,
            version: 1,
            at_launch: launch1,
        });
    }
    for slot in [&grad_x, &grad_w] {
        observations.push(ObservationFact {
            buffer: slot.id,
            version: 1,
            at_launch: launch2,
        });
    }
    let dependencies = if companion_reads_mean {
        vec![DependencyEdge {
            producer: launch1,
            consumer: launch2,
            buffer: mean.id,
            version: 1,
        }]
    } else {
        Vec::new()
    };
    let roots = if companion_reads_mean {
        vec![launch1]
    } else {
        vec![launch1, launch2]
    };

    let semantics = DeviceSemantics {
        resident_steps: Vec::new(),
        values: vec![
            // The constructor mints MirLocal origins from the slot's source
            // local for named param reads (distinct locals → distinct
            // identities, F1); the outputs are anonymous-writer Synthetic.
            value(
                1,
                "x",
                f32_ty,
                N,
                SemanticValueOrigin::MirLocal {
                    function: MirFunctionId(0),
                    local: 0,
                },
            ),
            value(
                2,
                "w",
                f32_ty,
                N,
                SemanticValueOrigin::MirLocal {
                    function: MirFunctionId(0),
                    local: 1,
                },
            ),
            value(
                3,
                "mean",
                f32_ty,
                1,
                SemanticValueOrigin::Synthetic {
                    label: "buffer-3".to_owned(),
                },
            ),
            value(
                4,
                "grad_x",
                f32_ty,
                N,
                SemanticValueOrigin::Synthetic {
                    label: "buffer-4".to_owned(),
                },
            ),
            value(
                5,
                "grad_w",
                f32_ty,
                N,
                SemanticValueOrigin::Synthetic {
                    label: "buffer-5".to_owned(),
                },
            ),
        ],
        bindings: vec![
            ValueBinding {
                value: SemanticValueId(1),
                buffer: BufferId(1),
            },
            ValueBinding {
                value: SemanticValueId(2),
                buffer: BufferId(2),
            },
            ValueBinding {
                value: SemanticValueId(3),
                buffer: BufferId(3),
            },
            ValueBinding {
                value: SemanticValueId(4),
                buffer: BufferId(4),
            },
            ValueBinding {
                value: SemanticValueId(5),
                buffer: BufferId(5),
            },
        ],
        generations: vec![
            ValueGeneration {
                value: SemanticValueId(3),
                generation: 1,
                element_ty: MirType::semantic(f32_ty),
                element_count: 1,
                produced_by: launch1,
            },
            ValueGeneration {
                value: SemanticValueId(4),
                generation: 1,
                element_ty: MirType::semantic(f32_ty),
                element_count: N,
                produced_by: launch2,
            },
            ValueGeneration {
                value: SemanticValueId(5),
                generation: 1,
                element_ty: MirType::semantic(f32_ty),
                element_count: N,
                produced_by: launch2,
            },
        ],
        roots,
        dependencies,
        ordering_dependencies: Vec::new(),
        relations,
        initializations: vec![
            InitializationFact {
                buffer: BufferId(1),
                policy: InitializationPolicy::HostProvided,
            },
            InitializationFact {
                buffer: BufferId(2),
                policy: InitializationPolicy::HostProvided,
            },
            InitializationFact {
                buffer: BufferId(3),
                policy: InitializationPolicy::KernelInitialized,
            },
            InitializationFact {
                buffer: BufferId(4),
                policy: InitializationPolicy::KernelInitialized,
            },
            InitializationFact {
                buffer: BufferId(5),
                policy: InitializationPolicy::KernelInitialized,
            },
        ],
        observations,
    };

    MaterializedProgram { program, semantics }
}

// ---------------------------------------------------------------------------
// The gate passes on the materialized programs
// ---------------------------------------------------------------------------

#[test]
fn equivalence_gate_passes_for_the_materialized_mul_mean_program() {
    let fixture = build_fixture();
    let subject = materialized_subject(&fixture, false);

    let proof = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .expect("the materialized Mul+Mean program must match the independent oracle");

    assert_eq!(proof.primal, fixture.primal);
    assert_eq!(proof.companion, fixture.companion);
    assert_eq!(
        proof.gradient_associations,
        [
            radix_air_oracle::origin_preservation::GradientAssociation {
                parameter_position: 0,
                gradient_slot: 0,
            },
            radix_air_oracle::origin_preservation::GradientAssociation {
                parameter_position: 1,
                gradient_slot: 1,
            },
        ],
        "the gradient-to-parameter identity survives into the materialized program (F4)"
    );
    assert_eq!(proof.kernel_count, 2, "forward + companion kernels");
    assert_eq!(proof.value_count, 5, "x, w, mean, grad_x, grad_w");
    assert_eq!(proof.result_count, 3, "mean + the two gradients");
    assert_eq!(proof.dependency_count, 0);
    assert_eq!(proof.generation_count, 3);
    assert!(proof.relation_carried);
}

#[test]
fn equivalence_gate_passes_for_the_dependent_materialized_program() {
    let fixture = build_fixture();
    // The companion consumes the forward's mean output as its upstream
    // cotangent: the mean buffer is InOut and a forward→companion edge is
    // carried.
    let subject = materialized_subject(&fixture, true);

    let proof = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .expect("the dependent materialization must match the independent oracle");

    assert_eq!(proof.kernel_count, 2);
    assert_eq!(
        proof.result_count, 2,
        "the consumed mean is not a result (F6)"
    );
    assert_eq!(
        proof.dependency_count, 1,
        "the forward→companion edge is carried"
    );
}

// ---------------------------------------------------------------------------
// Fail-closed oracle derivation
// ---------------------------------------------------------------------------

#[test]
fn gate_fails_closed_on_an_empty_carrier() {
    let fixture = build_fixture();
    let subject = materialized_subject(&fixture, false);
    let empty = MirCompanionMap::default();
    let error =
        prove_actual_program_equivalence(&fixture.program, &empty, &subject, &fixture.types)
            .unwrap_err();
    assert!(
        matches!(error.kind, EquivalenceViolationKind::OracleDerivation(_)),
        "an empty carrier is a derivation failure, got {error:?}"
    );
}

#[test]
fn gate_fails_closed_on_a_non_device_resident_relation() {
    let fixture = build_fixture();
    let subject = materialized_subject(&fixture, false);
    let mut carrier = MirCompanionMap::default();
    carrier.insert(LosslessMirCompanionEntry {
        primal: fixture.primal,
        companion: fixture.companion,
        derivative: MirCompanionDerivativeKind::ReverseModeVjp,
        device_resident: false,
        selected_inputs: Vec::new(),
        selected_outputs: Vec::new(),
    });

    let error =
        prove_actual_program_equivalence(&fixture.program, &carrier, &subject, &fixture.types)
            .unwrap_err();
    assert!(
        matches!(error.kind, EquivalenceViolationKind::OracleDerivation(_)),
        "a non-device-resident primal is a derivation failure, got {error:?}"
    );
}

#[test]
fn gate_fails_closed_when_the_relation_disagrees_with_the_primal_parameters() {
    let fixture = build_fixture();
    let subject = materialized_subject(&fixture, false);
    let mut carrier = MirCompanionMap::default();
    carrier.insert(LosslessMirCompanionEntry {
        primal: fixture.primal,
        companion: fixture.companion,
        derivative: MirCompanionDerivativeKind::ReverseModeVjp,
        device_resident: true,
        selected_inputs: vec![
            // Only ONE selected input for a two-parameter primal.
            MirCompanionSelectedInput {
                param: fixture.primal,
                position: 0,
                ty: fixture.tensor_ty,
                gradient_slot: 0,
                gradient_plan: None,
            },
        ],
        selected_outputs: Vec::new(),
    });

    let error =
        prove_actual_program_equivalence(&fixture.program, &carrier, &subject, &fixture.types)
            .unwrap_err();
    assert!(
        matches!(error.kind, EquivalenceViolationKind::OracleDerivation(_)),
        "a relation that does not match the primal's tensor parameters is a derivation failure, got {error:?}"
    );
}

// ---------------------------------------------------------------------------
// The oracle derivation covers the required fact surface
// ---------------------------------------------------------------------------

#[test]
fn oracle_derives_the_expected_fact_surface() {
    let fixture = build_fixture();
    let expected = derive_expected_facts(&fixture.program, &fixture.carrier, &fixture.types)
        .expect("oracle derivation");

    // Kernels: forward (reduction) then companion (reduction).
    assert_eq!(expected.kernels.len(), 2);
    assert_eq!(expected.kernels[0].plan, ExpectedKernelPlan::Reduction);
    assert_eq!(expected.kernels[1].plan, ExpectedKernelPlan::Reduction);

    // Values: two host inputs [N], the mean scalar, two gradients [N].
    let host_inputs: Vec<_> = expected
        .values
        .iter()
        .filter(|value| value.source == ExpectedValueSource::HostInput)
        .collect();
    assert_eq!(host_inputs.len(), 2);
    assert_eq!(host_inputs[0].element_count, N);
    let produced: Vec<_> = expected
        .values
        .iter()
        .filter(|value| value.source == ExpectedValueSource::DeviceProduction)
        .collect();
    assert_eq!(produced.len(), 3, "mean scalar + the two gradients");

    // Results: the mean scalar and the two gradients.
    assert_eq!(expected.results.len(), 3);
    assert_eq!(expected.results[0].element_count, 1);

    // Relation: the gradient-to-parameter identity is carried.
    assert_eq!(expected.relation.selected_inputs.len(), 2);
    assert_eq!(expected.relation.selected_inputs[0].gradient_slot, 0);
    assert_eq!(expected.relation.selected_inputs[1].gradient_slot, 1);
}

// ---------------------------------------------------------------------------
// Mutation suite — each mutation independently fails the gate
// ---------------------------------------------------------------------------

#[test]
fn mutation_kernel_removed_fails_the_gate() {
    let fixture = build_fixture();
    let mut subject = materialized_subject(&fixture, false);
    // The companion kernel and its launch are gone; the gradients it produced
    // are no longer results, values, or generations (a coherent materializer
    // that forgot the companion).
    subject.program.kernels.remove(1);
    subject.program.launches.remove(1);
    subject
        .program
        .results
        .retain(|result| result.produced_by != LaunchId(2));
    subject
        .semantics
        .observations
        .retain(|observation| observation.at_launch != LaunchId(2));
    subject
        .semantics
        .generations
        .retain(|generation| generation.produced_by != LaunchId(2));
    subject.semantics.values.retain(|value| value.id.0 <= 3);
    subject
        .semantics
        .bindings
        .retain(|binding| binding.value.0 <= 3);
    subject.semantics.roots = vec![LaunchId(1)];

    let error = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .unwrap_err();
    assert!(
        matches!(
            error.kind,
            EquivalenceViolationKind::OracleMismatch(
                radix_air_oracle::device_program_oracle::OracleViolation {
                    kind:
                        radix_air_oracle::device_program_oracle::OracleViolationKind::KernelSequence,
                    ..
                }
            )
        ),
        "removing the companion kernel must fail the gate, got {error:?}"
    );
}

#[test]
fn mutation_kernel_reordered_fails_the_gate() {
    let fixture = build_fixture();
    let mut subject = materialized_subject(&fixture, false);
    // Swap the launch order: the companion now runs before the forward.
    subject.program.launches.swap(0, 1);

    let error = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .unwrap_err();
    assert!(
        matches!(
            error.kind,
            EquivalenceViolationKind::OracleMismatch(
                radix_air_oracle::device_program_oracle::OracleViolation {
                    kind: radix_air_oracle::device_program_oracle::OracleViolationKind::ForwardAfterCompanion,
                    ..
                }
            )
        ),
        "reordering the launches must fail the gate, got {error:?}"
    );
}

#[test]
fn mutation_generation_substituted_fails_the_gate() {
    let fixture = build_fixture();
    let mut subject = materialized_subject(&fixture, false);
    // grad_x's generation is "substituted": written as generation 2 instead
    // of generation 1 (the F2 explicit chain is broken).
    for generation in &mut subject.semantics.generations {
        if generation.value == SemanticValueId(4) {
            generation.generation = 2;
        }
    }

    let error = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .unwrap_err();
    assert!(
        matches!(
            error.kind,
            EquivalenceViolationKind::OracleMismatch(
                radix_air_oracle::device_program_oracle::OracleViolation {
                    kind: radix_air_oracle::device_program_oracle::OracleViolationKind::Generation,
                    ..
                }
            )
        ),
        "substituting a generation must fail the gate, got {error:?}"
    );
}

#[test]
fn mutation_resource_substituted_fails_the_gate() {
    let fixture = build_fixture();
    let mut subject = materialized_subject(&fixture, false);
    // The forward kernel's x read is "substituted" to read w again: both
    // reads bind the same semantic value (same shape — identity, not
    // name/shape coincidence, must catch it).
    let forward_resources = &mut subject.program.kernels[0].resources;
    forward_resources[0].buffer = BufferIdentity {
        id: BufferId(2),
        name: "w".to_owned(),
        role: BufferRole::Input,
        storage: MirTensorStorageLayout::DeviceHandle,
        lifetime: BufferLifetime::PerStep,
    };

    let error = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .unwrap_err();
    assert!(
        matches!(
            error.kind,
            EquivalenceViolationKind::OracleMismatch(
                radix_air_oracle::device_program_oracle::OracleViolation {
                    kind: radix_air_oracle::device_program_oracle::OracleViolationKind::KernelReadWrite,
                    ..
                }
            )
        ),
        "substituting a kernel resource must fail the gate, got {error:?}"
    );
}

#[test]
fn mutation_dependency_dropped_fails_the_gate() {
    let fixture = build_fixture();
    let mut subject = materialized_subject(&fixture, true);
    // The forward→companion carried edge is dropped (and the roots are
    // recomputed from the graph the materializer carries — the bug is the
    // missing edge, not stale roots).
    subject.semantics.dependencies.clear();
    subject.semantics.roots = vec![LaunchId(1), LaunchId(2)];

    let error = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .unwrap_err();
    assert!(
        matches!(
            error.kind,
            EquivalenceViolationKind::OracleMismatch(
                radix_air_oracle::device_program_oracle::OracleViolation {
                    kind: radix_air_oracle::device_program_oracle::OracleViolationKind::Dependency,
                    ..
                }
            )
        ),
        "dropping a carried dependency must fail the gate, got {error:?}"
    );
}

#[test]
fn mutation_result_changed_fails_the_gate() {
    let fixture = build_fixture();
    let mut subject = materialized_subject(&fixture, false);
    // The grad_w result row (and its observation fact) is dropped — a
    // declared observation point went missing.
    subject
        .program
        .results
        .retain(|result| result.buffer.id != BufferId(5));
    subject
        .semantics
        .observations
        .retain(|observation| observation.buffer != BufferId(5));

    let error = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .unwrap_err();
    assert!(
        matches!(
            error.kind,
            EquivalenceViolationKind::OracleMismatch(
                radix_air_oracle::device_program_oracle::OracleViolation {
                    kind: radix_air_oracle::device_program_oracle::OracleViolationKind::Result,
                    ..
                }
            )
        ),
        "changing the declared results must fail the gate, got {error:?}"
    );
}

#[test]
fn mutation_wrong_gradient_association_fails_the_gate() {
    let fixture = build_fixture();
    let mut subject = materialized_subject(&fixture, false);
    // x's gradient is associated with w's result-tuple slot (gradient_slot 1)
    // instead of its own (slot 0) — the F4 identity is corrupted.
    subject.semantics.relations[0].selected_inputs[0].gradient_slot = 1;

    let error = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .unwrap_err();
    assert!(
        matches!(
            error.kind,
            EquivalenceViolationKind::OracleMismatch(
                radix_air_oracle::device_program_oracle::OracleViolation {
                    kind: radix_air_oracle::device_program_oracle::OracleViolationKind::Relation,
                    ..
                }
            )
        ),
        "associating a gradient with the wrong parameter must fail the gate, got {error:?}"
    );
}

// ---------------------------------------------------------------------------
// Independence guards
// ---------------------------------------------------------------------------
//
// `oracle_never_reenters_the_production_path` (the substring scan over the
// oracle and gate sources) is retired: the two modules now live in the
// test-side crate `radix-air-oracle`, whose dependency set has no edge to
// `radix-air`, so calling `to_mir_program` / `to_mir_bridge` from there is an
// unresolvable-name compile error (defect-audit P0-1 / design note). The structural
// fact replaces the text scan; the discrimination test below stays (P0-2).

/// The independence guard scans the independent modules' own source for the
/// production AIR→MIR bridge identifier, wherever the modules live (the
/// reference in the `radix-air-nodes` leaf, the oracle in the test-side
/// `radix-air-oracle` crate). Matching is by identifier over code only, not
/// by the `to_mir_program(` call spelling, so an aliased or whitespace-
/// separated re-entry fails here (defect-audit P2-3). The assertion that
/// pinned the production proof file's own call spelling is dropped with the
/// same ruling — the guard's target is the bridge name, not how production
/// writes the call.
#[test]
fn independence_guard_detects_the_production_bridge_call() {
    // Moved to the `radix-air-nodes` leaf (defect-audit P0-1); the guard still
    // scans the reference's own source, wherever it lives.
    let reference = include_str!("../../radix-air-nodes/src/independent_reference.rs");
    assert!(
        !mir_bridge_reentry_mentioned(reference),
        "the independent reference must not re-enter the production MIR bridge"
    );
    // Moved to the `radix-air-oracle` test-side crate (defect-audit P0-1 /
    // design note); same rule — the guard scans the oracle's own source, wherever
    // it lives.
    let oracle = include_str!("../../radix-air-oracle/src/device_program_oracle.rs");
    assert!(
        !mir_bridge_reentry_mentioned(oracle),
        "the independent oracle must not re-enter the production MIR bridge"
    );
}

/// P2-3 pin: the guard must fire on every spelling of a re-entry, not only
/// the exact `to_mir_program(` call form. Against the old paren-bound
/// substring needle, an alias binding or a whitespace-separated call kept the
/// guard green while the module re-entered the production path; this test is
/// red on that matcher and green on the identifier matcher.
#[test]
fn independence_guard_catches_aliased_or_spaced_bridge_reentry() {
    for reentry in [
        // `use … as` alias: the name appears, the call spelling never does.
        "use crate::to_mir::to_mir_program as lower;\nlet mir = lower(&air, ctx);",
        // Local binding through the fully-qualified path.
        "let lower = crate::to_mir::to_mir_program;\nlet mir = lower(&air, ctx);",
        // Whitespace-separated call.
        "let mir = to_mir_program (program, ctx);",
    ] {
        assert!(
            mir_bridge_reentry_mentioned(reentry),
            "re-entry must be detected regardless of spelling: {reentry}"
        );
    }
    // Word boundary both ways: a distinct symbol that merely contains the
    // bridge name as a substring is not a mention.
    assert!(
        !mir_bridge_reentry_mentioned("fn to_mir_program_shim() {}"),
        "a distinct symbol sharing the name must not trip the guard"
    );
}

/// Code-only scan for the production AIR→MIR bridge identifier
/// (`to_mir_program`). Comments (line, doc, and nested block) and string /
/// char literal contents are dropped first, so prose naming the bridge — the
/// reference and oracle module docs state they never call it — does not trip
/// the guard, while any code-level mention does, with a word boundary on both
/// sides so `to_mir_program_shim` does not count.
fn mir_bridge_reentry_mentioned(source: &str) -> bool {
    let code = code_only(source);
    let ident = "to_mir_program";
    let is_ident_char = |c: char| c.is_ascii_alphanumeric() || c == '_';
    code.match_indices(ident).any(|(index, _)| {
        let left_ok = code[..index]
            .chars()
            .next_back()
            .is_none_or(|c| !is_ident_char(c));
        let right_ok = code[index + ident.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_ident_char(c));
        left_ok && right_ok
    })
}

/// Rust source with comments (line, doc, and nested block) and string / char
/// literal contents removed; code tokens are kept, and each stripped region
/// leaves a space so two tokens can never fuse into a false mention.
fn code_only(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '/' if chars.peek() == Some(&'/') => {
                chars.next();
                for c in chars.by_ref() {
                    if c == '\n' {
                        break;
                    }
                }
                out.push(' ');
            }
            '/' if chars.peek() == Some(&'*') => {
                chars.next();
                let mut depth = 1usize;
                let mut prev = '\0';
                for c in chars.by_ref() {
                    if prev == '/' && c == '*' {
                        depth += 1;
                    } else if prev == '*' && c == '/' {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    prev = c;
                }
                out.push(' ');
            }
            '"' => {
                let mut prev = '\0';
                for c in chars.by_ref() {
                    if c == '"' && prev != '\\' {
                        break;
                    }
                    prev = if prev == '\\' { '\0' } else { c };
                }
                out.push(' ');
            }
            '\'' => {
                // Lifetime (`&'a`): a quote followed by an identifier run that
                // does not close at a second quote is not a char literal.
                let lifetime = {
                    let mut look = chars.clone();
                    match look.next() {
                        Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                            while matches!(look.peek(), Some(c) if c.is_ascii_alphanumeric() || *c == '_')
                            {
                                look.next();
                            }
                            look.next() != Some('\'')
                        }
                        _ => false,
                    }
                };
                if lifetime {
                    out.push('\'');
                } else {
                    let mut prev = '\0';
                    for c in chars.by_ref() {
                        if c == '\'' && prev != '\\' {
                            break;
                        }
                        prev = if prev == '\\' { '\0' } else { c };
                    }
                    out.push(' ');
                }
            }
            _ => out.push(c),
        }
    }
    out
}

/// Regression guard for a device-side structural MIR relowering: the crates
/// tree must contain no `to_device_mir`-style module. The check matches
/// module *content* (declaration constructs), not filename spellings; it has
/// no depth cutoff; and an unreadable directory or file is a finding, not a
/// silent pass (defect-audit P0-3 — an IO error must not read as success).
#[test]
fn no_device_specific_relowering_module_in_crates() {
    let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let crates_root = manifest_dir
        .parent()
        .expect("radix-air sits one level under crates/");
    assert_eq!(
        crates_root.file_name().and_then(|n| n.to_str()),
        Some("crates"),
        "CARGO_MANIFEST_DIR layout: crates/radix-air -> crates/"
    );

    let mut found = Vec::new();
    collect_device_relowering_findings(crates_root, &mut found);
    assert!(
        found.is_empty(),
        "a device-specific structural MIR relowering module was introduced: {found:?} — \
         exit-gate bullet 4 forbids it"
    );
}

/// Module and function names whose declaration constructs a device-specific
/// structural MIR relowering (exit-gate bullet 4).
const FORBIDDEN_RELOWERING_NAMES: &[&str] = &["to_device_mir", "device_mir", "to_device"];

/// Walk `dir` for device-specific MIR relowering modules. No depth cutoff;
/// `target` and `.git` directories are skipped at any depth. A directory or
/// file that cannot be read is recorded as a finding — an IO error must not
/// read as success (defect-audit P0-3).
fn collect_device_relowering_findings(dir: &std::path::Path, found: &mut Vec<String>) {
    let entries = match std::fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            found.push(format!("{}: unreadable directory: {err}", dir.display()));
            return;
        }
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if name == "target" || name == ".git" {
                continue;
            }
            collect_device_relowering_findings(&path, found);
            continue;
        }
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if FORBIDDEN_RELOWERING_NAMES
            .iter()
            .any(|forbidden| name == format!("{forbidden}.rs"))
        {
            found.push(path.display().to_string());
            continue;
        }
        if path.extension().is_some_and(|ext| ext == "rs") {
            match std::fs::read_to_string(&path) {
                Ok(source) if declares_device_relowering(&strip_comments(&source)) => {
                    found.push(format!(
                        "{}: declares a device-specific MIR relowering",
                        path.display()
                    ));
                }
                Ok(_) => {}
                Err(err) => found.push(format!("{}: unreadable file: {err}", path.display())),
            }
        }
    }
}

/// True when `source` declares a forbidden construct: `mod <name>` or
/// `fn <name>` at an identifier boundary. Matching declarations rather than
/// bare substrings catches a `mod device_mir { .. }` inline in an existing
/// file, while prose and test-name mentions (e.g.
/// `accepts_tensor_ops_supported_in_device_mir`) and near-names
/// (`fn device_mir_helper`) do not trip the guard.
fn declares_device_relowering(source: &str) -> bool {
    FORBIDDEN_RELOWERING_NAMES.iter().any(|name| {
        declares_construct(source, &format!("mod {name}"))
            || declares_construct(source, &format!("fn {name}"))
    })
}

/// Strip comments so the construct scan sees code, not prose — a doc
/// mention of a forbidden construct must not read as a declaration
/// (defect-audit P0-1's false-positive class). Line comments end at the
/// newline; block comments nest. String literals are not stripped, so a
/// fixture string carrying a forbidden construct reads as content.
fn strip_comments(source: &str) -> String {
    let mut out = String::with_capacity(source.len());
    let mut chars = source.chars().peekable();
    let mut block_depth = 0usize;
    while let Some(c) = chars.next() {
        if block_depth > 0 {
            if c == '/' && chars.peek() == Some(&'*') {
                chars.next();
                block_depth += 1;
            } else if c == '*' && chars.peek() == Some(&'/') {
                chars.next();
                block_depth -= 1;
            }
            continue;
        }
        match (c, chars.peek().copied()) {
            ('/', Some('/')) => {
                chars.next();
                for line_char in chars.by_ref() {
                    if line_char == '\n' {
                        out.push('\n');
                        break;
                    }
                }
            }
            ('/', Some('*')) => {
                chars.next();
                block_depth = 1;
            }
            _ => out.push(c),
        }
    }
    out
}

fn declares_construct(source: &str, construct: &str) -> bool {
    source.match_indices(construct).any(|(index, _)| {
        source[index + construct.len()..].starts_with(|c: char| !c.is_alphanumeric() && c != '_')
    })
}

/// P0-3 pin: the walk has no depth cutoff — a forbidden module six
/// directories deep (past the retired `depth > 4` return) is still found.
#[test]
fn device_relowering_walk_has_no_depth_cutoff() {
    let root = device_relowering_pin_root("depth");
    std::fs::create_dir_all(root.join("a/b/c/d/e")).expect("deep temp tree");
    std::fs::write(root.join("a/b/c/d/e/device_mir.rs"), "// forbidden\n").expect("write file");
    let mut found = Vec::new();
    collect_device_relowering_findings(&root, &mut found);
    std::fs::remove_dir_all(&root).expect("clean up temp tree");
    assert!(
        found.iter().any(|f| f.contains("device_mir.rs")),
        "a forbidden module six directories deep must be found, got {found:?}"
    );
}

/// P0-3 pin: the check matches module *content*, not filename spellings — a
/// `mod device_mir` declared inside an ordinary file is a finding, and the
/// same relowering under a different filename (`device_lowering.rs`)
/// declaring `fn to_device_mir` is a finding too.
#[test]
fn device_relowering_walk_matches_declarations_not_filenames() {
    // Assemble the forbidden constructs from fragments: this file is itself
    // inside the walked tree and string literals are scanned as content, so
    // the constructs must not appear verbatim here.
    let mir = "mir";
    let root = device_relowering_pin_root("content");
    std::fs::create_dir_all(&root).expect("temp dir");
    std::fs::write(
        root.join("ordinary.rs"),
        format!("pub mod device_{mir} {{ pub fn helper() {{}} }}\n"),
    )
    .expect("write inline module");
    std::fs::write(
        root.join("device_lowering.rs"),
        format!("pub fn to_device_{mir}(input: u8) -> u8 {{ input }}\n"),
    )
    .expect("write renamed module");
    let mut found = Vec::new();
    collect_device_relowering_findings(&root, &mut found);
    std::fs::remove_dir_all(&root).expect("clean up temp tree");
    assert_eq!(
        found.len(),
        2,
        "both declaration sites must be findings, got {found:?}"
    );
}

/// P0-3 pin: an unreadable directory is reported as a finding, not treated
/// as "nothing there". Exercises the IO-error path as an input (a sealed
/// directory); environments that can still read a 0o000 directory (e.g.
/// running as root) cannot exercise it and are skipped after probing.
#[test]
fn device_relowering_walk_reports_unreadable_directory() {
    use std::os::unix::fs::PermissionsExt;
    let root = device_relowering_pin_root("io");
    std::fs::create_dir_all(root.join("sealed")).expect("temp dir");
    std::fs::set_permissions(root.join("sealed"), std::fs::Permissions::from_mode(0o000))
        .expect("seal the directory");
    let denied = std::fs::read_dir(root.join("sealed")).is_err();
    let mut found = Vec::new();
    collect_device_relowering_findings(&root, &mut found);
    let reported = found.iter().any(|f| f.contains("sealed"));
    std::fs::set_permissions(root.join("sealed"), std::fs::Permissions::from_mode(0o755))
        .expect("unseal for cleanup");
    std::fs::remove_dir_all(&root).expect("clean up temp tree");
    if denied {
        assert!(
            reported,
            "an unreadable directory must be a finding, not a silent pass, got {found:?}"
        );
    } else {
        eprintln!(
            "device_relowering_walk_reports_unreadable_directory: read not denied; assert skipped"
        );
    }
}

fn device_relowering_pin_root(pin: &str) -> std::path::PathBuf {
    let root = std::env::temp_dir().join(format!("radix_air_p0_3_{pin}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    root
}

// ---------------------------------------------------------------------------
// Preserved validation step 3 gates (canonical facts + numeric)
// ---------------------------------------------------------------------------

/// Canonical-facts equivalence: the device path's kernel derivation (the
/// canonical collection-MIR facts) matches the independent reference's
/// re-derivation from the AIR bodies, element for element in order.
#[test]
fn canonical_facts_equivalence_matches_independent_reference() {
    let fixture = build_fixture();
    let companion_fn = &fixture.program.functions[1];
    let sequence = radix_air::independent_reference::derive_expected_kernel_sequence(
        &fixture.program.functions[0],
        companion_fn,
        &fixture.types,
    );
    let expected_labels = sequence.expected_collection_op_labels();
    let canonical_labels = canonical_program_collection_ops(&fixture.program, &fixture.types);
    assert_eq!(
        canonical_labels, expected_labels,
        "the canonical collection-MIR result (shared by CPU and GPU) matches the \
         independent reference's re-derivation"
    );
    assert_eq!(
        sequence.result_tuple_slots, 2,
        "the reference's tuple contract matches the two gradient slots"
    );
}

/// Collect every collection runtime call across the canonical MIR program,
/// in function order then statement order (the full kernel-fact sequence).
fn canonical_program_collection_ops(program: &AirProgram, types: &TypeTable) -> Vec<String> {
    use crate::AirToMirContext;
    use crate::to_mir_program;
    use radix_mir::MirIntrinsic;
    let mir = to_mir_program(
        program,
        &AirToMirContext {
            interner: None,
            types: Some(types),
            fusion_table: None,
        },
    )
    .expect("canonical lowering");
    let mut ops = Vec::new();
    for function in &mir.functions {
        for block in &function.blocks {
            for statement in &block.statements {
                if let radix_mir::MirStatementKind::RuntimeCall { call, .. } = &statement.kind
                    && let MirIntrinsic::Collection(op) = call.intrinsic
                {
                    ops.push(format!("{op:?}"));
                }
            }
        }
    }
    ops
}

/// The numeric gate: the independent reference's f32 gradients match the
/// pinned analytic oracle within the numeric-policy v1.0.0 gradient row.
#[test]
fn numeric_gate_companion_gradient_matches_independent_reference_within_1e_4() {
    use crate::test_support::{mul_mean_analytic_gradients, mul_mean_inputs};
    let fixture = build_fixture();
    let companion_fn = &fixture.program.functions[1];
    let (x, w) = mul_mean_inputs(usize::try_from(N).unwrap());
    let reference = radix_air::independent_reference::reference_gradients_f32(
        companion_fn,
        &[x, w],
        1.0,
        1000,
        None,
    )
    .expect("reference interpretation");

    let (oracle_grad_x, oracle_grad_w) = mul_mean_analytic_gradients(1000);
    assert!(
        pinned_oracle_samples_match_formula_reproduction(),
        "the recomputed oracle must match the S3-B1 pinned capture"
    );

    let atol = 1e-4_f64;
    let rtol = 1e-4_f64;
    let mut worst_delta = 0.0_f64;
    let mut over_bound = 0_usize;
    let mut non_zero_deltas = 0_usize;

    let mut check = |observed: &[f32], expected: &[f64], slot: &str| {
        for (i, (&obs, &exp)) in observed.iter().zip(expected.iter()).enumerate() {
            assert!(obs.is_finite(), "{slot}[{i}] observed {obs} is not finite");
            assert!(exp.is_finite(), "{slot}[{i}] reference {exp} is not finite");
            let delta = f64::from(obs) - exp;
            let bound = atol + rtol * exp.abs();
            if delta.abs() > worst_delta {
                worst_delta = delta.abs();
            }
            if delta.abs() > bound {
                over_bound += 1;
            }
            if delta != 0.0 {
                non_zero_deltas += 1;
            }
            assert!(
                delta.abs() <= bound,
                "{slot}[{i}]: observed {obs} vs reference {exp} (delta {delta} > bound {bound})"
            );
        }
    };

    check(&reference[0], &oracle_grad_x, "grad_x");
    check(&reference[1], &oracle_grad_w, "grad_w");

    assert!(
        over_bound == 0 && non_zero_deltas > 0,
        "the numeric floor must be exercised: {non_zero_deltas} non-zero deltas, \
         {over_bound} over the gradient row bound; worst delta {worst_delta:e}"
    );
    assert!(
        worst_delta < 1e-5,
        "expected f32-vs-f64 deltas far inside the 1e-4 floor, got worst {worst_delta:e}"
    );
}

/// Cross-check the analytic gradients against the recorded S3-B1 samples.
fn pinned_oracle_samples_match_formula_reproduction() -> bool {
    use crate::test_support::mul_mean_analytic_gradients;
    let samples = [
        (0, "0.00017", "0.00013000000000000002"),
        (1, "0.00027", "0.00023"),
        (2, "0.00037", "0.00033"),
        (499, "0.05007", "0.050030000000000005"),
        (500, "0.05017", "0.05013"),
        (501, "0.05027", "0.05023"),
        (999, "0.10006999999999999", "0.10003000000000001"),
    ];
    let (grad_x, grad_w) = mul_mean_analytic_gradients(1000);
    samples.iter().all(|&(i, pinned_gx, pinned_gw)| {
        format!("{:?}", grad_x[i]) == pinned_gx && format!("{:?}", grad_w[i]) == pinned_gw
    })
}

/// The full U6 evidence record is assembled for the gate note.
#[test]
fn gate_evidence_record_assembles() {
    use radix_air_oracle::origin_preservation::GradientAssociation;
    let fixture = build_fixture();
    let subject = materialized_subject(&fixture, false);
    let proof = prove_actual_program_equivalence(
        &fixture.program,
        &fixture.carrier,
        &subject,
        &fixture.types,
    )
    .expect("the materialized program must match the independent oracle");

    assert_eq!(proof.kernel_count, 2);
    assert_eq!(proof.value_count, 5);
    assert_eq!(proof.result_count, 3);
    assert!(proof.relation_carried);
    assert_eq!(
        proof.gradient_associations,
        [
            GradientAssociation {
                parameter_position: 0,
                gradient_slot: 0
            },
            GradientAssociation {
                parameter_position: 1,
                gradient_slot: 1
            },
        ]
    );
}
