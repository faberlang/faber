use super::super::wire::{
    WireAxisReductionPlan, WireBinding, WireBufferIdentity, WireBufferLifetime, WireBufferRole,
    WireBufferVersion, WireCollectionKernelPlan, WireDeviceProgram, WireDeviceResource,
    WireDispatchSize, WireInitializationPolicy, WireKernelLaunchPlan, WireKernelUnit,
    WireLaunchUnit, WireObservationCadence, WireObservationFact, WireProgramLifetime, WireReduceOp,
    WireReducedProjection, WireResourceAccess, WireResultBuffer, WireSemanticValue,
    WireSemanticValueOrigin, WireStorageLayout, WireWorkgroupCount, WireWorkgroupSize,
};
use super::*;

/// One-kernel axis-reduction program (`[8, 8]` → 8 elements along axis
/// 0, `Sum`). The reduced output version and the plan carry the same
/// projection; F1–F7 facts are otherwise well-formed so the fixture
/// isolates the projection under test.
fn reduced_projection_fixture() -> WireDeviceProgram {
    let w = WireBufferIdentity {
        id: 1,
        name: "w".to_owned(),
        role: WireBufferRole::Input,
        storage: WireStorageLayout::DeviceHandle,
        lifetime: WireBufferLifetime::PerProgram,
        semantic_value: 1,
    };
    let o = WireBufferIdentity {
        id: 2,
        name: "o".to_owned(),
        role: WireBufferRole::Output,
        storage: WireStorageLayout::DeviceHandle,
        lifetime: WireBufferLifetime::ObservationPoint,
        semantic_value: 2,
    };
    let v_w = WireBufferVersion {
        version: 1,
        element_ty: "f32".to_owned(),
        element_count: 64,
        shape: None,
        reduced_projection: None,
    };
    let v_o = WireBufferVersion {
        version: 1,
        element_ty: "f32".to_owned(),
        element_count: 8,
        shape: None,
        reduced_projection: Some(WireReducedProjection {
            axis_extent: 8,
            inner_stride: 8,
        }),
    };
    let launch = WireKernelLaunchPlan {
        workgroup: WireWorkgroupSize { x: 8, y: 1, z: 1 },
        dispatch_size: WireDispatchSize { x: 1, y: 1, z: 1 },
        workgroup_count: WireWorkgroupCount { x: 1, y: 1, z: 1 },
    };
    WireDeviceProgram {
        kernels: vec![WireKernelUnit {
            function: 0,
            entry: "reduce".to_owned(),
            plan: WireCollectionKernelPlan::AxisReduction(WireAxisReductionPlan {
                op: WireReduceOp::Sum,
                axis: 0,
                projection: WireReducedProjection {
                    axis_extent: 8,
                    inner_stride: 8,
                },
            }),
            resources: vec![
                WireDeviceResource {
                    buffer: w.clone(),
                    version: v_w.clone(),
                    binding: WireBinding {
                        group: 0,
                        binding: 0,
                    },
                    access: WireResourceAccess::Read,
                    generation: 0,
                    initialization: WireInitializationPolicy::HostProvided,
                },
                WireDeviceResource {
                    buffer: o.clone(),
                    version: v_o.clone(),
                    binding: WireBinding {
                        group: 0,
                        binding: 1,
                    },
                    access: WireResourceAccess::Write,
                    generation: 1,
                    initialization: WireInitializationPolicy::KernelInitialized,
                },
            ],
            launch,
        }],
        launches: vec![WireLaunchUnit {
            id: 1,
            kernel_index: 0,
        }],
        lifetime: WireProgramLifetime::SingleRun,
        results: vec![WireResultBuffer {
            buffer: o.clone(),
            version: v_o.clone(),
            role: WireBufferRole::Output,
            produced_by: 1,
            observation: WireObservationFact {
                at_launch: 1,
                cadence: WireObservationCadence::PerStep,
            },
        }],
        semantic_values: vec![
            WireSemanticValue {
                id: 1,
                name: "w".to_owned(),
                origin: WireSemanticValueOrigin::HostInput,
            },
            WireSemanticValue {
                id: 2,
                name: "o".to_owned(),
                origin: WireSemanticValueOrigin::Synthetic {
                    label: "reduce-output".to_owned(),
                },
            },
        ],
        roots: vec![1],
        dependencies: Vec::new(),
        relations: Vec::new(),
    }
}

/// A source-provided initial value has generation 0, distinct from the first
/// kernel write; its explicit initialization fact admits the read.
#[test]
fn sequential_buffer_reuse_initial_generation_zero_admits_host_read() {
    validate_wire_program(&reduced_projection_fixture())
        .expect("generation 0 names the initialized caller-provided value");
}

/// A read-write generation starts at 1 while its read side consumes the
/// zero-filled initial generation 0.
#[test]
fn sequential_buffer_reuse_read_write_generation_one_consumes_initial_zero() {
    let mut wire = reduced_projection_fixture();
    let resource = &mut wire.kernels[0].resources[0];
    resource.buffer.role = WireBufferRole::InOut;
    resource.access = WireResourceAccess::ReadWrite;
    resource.generation = 1;
    resource.initialization = WireInitializationPolicy::ZeroFill;
    validate_wire_program(&wire)
        .expect("read-write generation 1 consumes the independently initialized generation 0");
}

/// Generation 0 is reserved for an initial read, never a claimed producer.
#[test]
fn sequential_buffer_reuse_rejects_zero_write_generation() {
    for access in [WireResourceAccess::Write, WireResourceAccess::ReadWrite] {
        let mut wire = reduced_projection_fixture();
        let resource = &mut wire.kernels[0].resources[0];
        resource.buffer.role = WireBufferRole::InOut;
        resource.access = access;
        resource.generation = 0;
        resource.initialization = WireInitializationPolicy::ZeroFill;
        let error = validate_wire_program(&wire)
            .expect_err("a write cannot claim the initial-read generation");
        assert!(
            matches!(
                &error,
                crate::error::FmirImageError::WireProgramInvalid { .. }
            ),
            "the decoder rejects zero on {access:?}: {error}"
        );
    }
}

/// The initial value cannot reuse generation 1: that number belongs to a
/// kernel write, even when this fixture has no such producer.
#[test]
fn sequential_buffer_reuse_does_not_treat_generation_one_as_initial() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].generation = 1;
    let error = validate_wire_program(&wire)
        .expect_err("a read cannot use a write generation without its producer");
    assert!(
        matches!(
            &error,
            crate::error::FmirImageError::WireProgramInvalid { .. }
        ),
        "the decoder rejects the missing write-generation producer: {error}"
    );
}

/// A write slot elsewhere is not enough to justify a read of its generation:
/// without the carried producer-to-consumer edge, an independently rooted
/// later writer cannot initialize the earlier read.
#[test]
fn sequential_buffer_reuse_rejects_a_read_without_its_producer_edge() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].generation = 1;
    let (buffer, version, launch) = {
        let input = &wire.kernels[0].resources[0];
        (
            input.buffer.clone(),
            input.version.clone(),
            wire.kernels[0].launch.clone(),
        )
    };
    wire.kernels.push(WireKernelUnit {
        function: 1,
        entry: "late-writer".to_owned(),
        plan: WireCollectionKernelPlan::Elementwise,
        resources: vec![WireDeviceResource {
            buffer,
            version,
            binding: WireBinding {
                group: 0,
                binding: 0,
            },
            access: WireResourceAccess::Write,
            generation: 1,
            initialization: WireInitializationPolicy::HostProvided,
        }],
        launch,
    });
    wire.launches.push(WireLaunchUnit {
        id: 2,
        kernel_index: 1,
    });
    wire.roots.push(2);

    let error = validate_wire_program(&wire)
        .expect_err("the later writer is not a producer dependency of the earlier read");
    assert!(
        matches!(
            &error,
            crate::error::FmirImageError::WireProgramInvalid { .. }
        ),
        "the decoder rejects a read without its producer edge: {error}"
    );
}

/// A write in the same launch cannot satisfy the read side of another slot;
/// that read observes the generation before the launch writes.
#[test]
fn sequential_buffer_reuse_rejects_same_launch_producer() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].buffer.role = WireBufferRole::InOut;
    wire.kernels[0].resources[0].generation = 1;
    let mut writer = wire.kernels[0].resources[0].clone();
    writer.binding.binding = 2;
    writer.access = WireResourceAccess::Write;
    wire.kernels[0].resources.push(writer);

    let error = validate_wire_program(&wire)
        .expect_err("a same-launch write is not the generation read by that launch");
    assert!(
        matches!(
            &error,
            crate::error::FmirImageError::WireProgramInvalid { .. }
        ),
        "the decoder rejects a same-launch producer: {error}"
    );
}

/// A declared writer with no launch cannot produce a generation consumed by
/// an active reader.
#[test]
fn sequential_buffer_reuse_rejects_unlaunched_producer() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].buffer.role = WireBufferRole::InOut;
    wire.kernels[0].resources[0].generation = 1;
    let (buffer, version, launch) = {
        let input = &wire.kernels[0].resources[0];
        (
            input.buffer.clone(),
            input.version.clone(),
            wire.kernels[0].launch.clone(),
        )
    };
    wire.kernels.push(WireKernelUnit {
        function: 1,
        entry: "unlaunched-writer".to_owned(),
        plan: WireCollectionKernelPlan::Elementwise,
        resources: vec![WireDeviceResource {
            buffer,
            version,
            binding: WireBinding {
                group: 0,
                binding: 0,
            },
            access: WireResourceAccess::Write,
            generation: 1,
            initialization: WireInitializationPolicy::HostProvided,
        }],
        launch,
    });

    let error = validate_wire_program(&wire)
        .expect_err("an unlaunched kernel does not produce a consumed generation");
    assert!(
        matches!(
            &error,
            crate::error::FmirImageError::WireProgramInvalid { .. }
        ),
        "the decoder rejects an unlaunched producer: {error}"
    );
}

/// A nonzero read on an unlaunched kernel is not a valid consumer, even when
/// a different launched kernel claims its generation.
#[test]
fn sequential_buffer_reuse_rejects_unlaunched_consumer() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].buffer.role = WireBufferRole::InOut;
    let (buffer, version, launch) = {
        let input = &wire.kernels[0].resources[0];
        (
            input.buffer.clone(),
            input.version.clone(),
            wire.kernels[0].launch.clone(),
        )
    };
    wire.kernels.push(WireKernelUnit {
        function: 1,
        entry: "writer".to_owned(),
        plan: WireCollectionKernelPlan::Elementwise,
        resources: vec![WireDeviceResource {
            buffer: buffer.clone(),
            version: version.clone(),
            binding: WireBinding {
                group: 0,
                binding: 0,
            },
            access: WireResourceAccess::Write,
            generation: 1,
            initialization: WireInitializationPolicy::HostProvided,
        }],
        launch: launch.clone(),
    });
    wire.launches.push(WireLaunchUnit {
        id: 2,
        kernel_index: 1,
    });
    wire.roots.push(2);
    wire.kernels.push(WireKernelUnit {
        function: 2,
        entry: "unlaunched-reader".to_owned(),
        plan: WireCollectionKernelPlan::Elementwise,
        resources: vec![WireDeviceResource {
            buffer,
            version,
            binding: WireBinding {
                group: 0,
                binding: 0,
            },
            access: WireResourceAccess::Read,
            generation: 1,
            initialization: WireInitializationPolicy::HostProvided,
        }],
        launch,
    });

    let error = validate_wire_program(&wire)
        .expect_err("an unlaunched kernel cannot consume a produced generation");
    assert!(
        matches!(
            &error,
            crate::error::FmirImageError::WireProgramInvalid { .. }
        ),
        "the decoder rejects an unlaunched consumer: {error}"
    );
}

/// Generation 0 is not a general bypass: a kernel-initialized buffer cannot
/// satisfy a read that occurs before its first write.
#[test]
fn sequential_buffer_reuse_requires_initialization_for_generation_zero() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].initialization = WireInitializationPolicy::KernelInitialized;
    let error = validate_wire_program(&wire)
        .expect_err("an initial read without a host or zero initialization fails closed");
    assert!(
        matches!(
            &error,
            crate::error::FmirImageError::WireProgramInvalid { .. }
        ),
        "the decoder rejects an uninitialized initial read: {error}"
    );
}

/// A consistent reduced-resource projection admits at the decode boundary.
#[test]
fn valid_reduced_projection_admits() {
    validate_wire_program(&reduced_projection_fixture())
        .expect("a consistent reduced-resource projection admits fail-closed");
}

/// A zero plan `axis_extent` and a zero buffer `inner_stride` both
/// reject with the positivity diagnostic.
#[test]
fn zero_reduced_projection_extent_rejected() {
    let mut wire = reduced_projection_fixture();
    let WireCollectionKernelPlan::AxisReduction(plan) = &mut wire.kernels[0].plan else {
        panic!("fixture carries an axis-reduction plan");
    };
    plan.projection.axis_extent = 0;
    let error = validate_wire_program(&wire)
        .expect_err("a zero axis extent fails the projection admission closed");
    assert!(
        error.to_string().contains("non-positive"),
        "the fail-closed diagnostic names the positivity rule: {error}"
    );

    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[1].version.reduced_projection = Some(WireReducedProjection {
        axis_extent: 8,
        inner_stride: 0,
    });
    let error = validate_wire_program(&wire)
        .expect_err("a zero inner stride fails the projection admission closed");
    assert!(
        error.to_string().contains("non-positive"),
        "the fail-closed diagnostic names the positivity rule: {error}"
    );
}

/// The plan projection and the reduced output version must stamp the
/// same producer fact.
#[test]
fn mismatched_plan_vs_buffer_projection_rejected() {
    let mut wire = reduced_projection_fixture();
    let WireCollectionKernelPlan::AxisReduction(plan) = &mut wire.kernels[0].plan else {
        panic!("fixture carries an axis-reduction plan");
    };
    plan.projection.inner_stride = 4;
    let error = validate_wire_program(&wire)
        .expect_err("a plan projection that disagrees with the buffer version fails closed");
    assert!(
        error.to_string().contains("disagrees"),
        "the fail-closed diagnostic names the plan-vs-buffer mismatch: {error}"
    );
}

/// A reduced element count that is not a multiple of `inner_stride`
/// cannot address the buffer.
#[test]
fn non_divisible_reduced_element_count_rejected() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[1].version.element_count = 9;
    let error = validate_wire_program(&wire)
        .expect_err("a non-divisible reduced element count fails the projection admission");
    assert!(
        error.to_string().contains("not divisible"),
        "the fail-closed diagnostic names the divisibility rule: {error}"
    );
}

/// Axis-reduction plans admit `Sum` only; other ops would pass decode
/// and hit an unimplemented emitter.
#[test]
fn non_sum_axis_reduction_op_rejected() {
    let mut wire = reduced_projection_fixture();
    let WireCollectionKernelPlan::AxisReduction(plan) = &mut wire.kernels[0].plan else {
        panic!("fixture carries an axis-reduction plan");
    };
    plan.op = WireReduceOp::Mean;
    let error = validate_wire_program(&wire)
        .expect_err("a non-Sum axis-reduction op fails the admission closed");
    assert!(
        error.to_string().contains("only Sum"),
        "the fail-closed diagnostic names the op allow-list: {error}"
    );
}

/// An overflowing `axis_extent · inner_stride` fails closed. Plan and
/// buffer/result projections are stamped identically so agreement does
/// not shadow saturation.
#[test]
fn saturated_overflowing_projection_rejected() {
    let mut wire = reduced_projection_fixture();
    let WireCollectionKernelPlan::AxisReduction(plan) = &mut wire.kernels[0].plan else {
        panic!("fixture carries an axis-reduction plan");
    };
    let saturated = WireReducedProjection {
        axis_extent: u64::MAX,
        inner_stride: 2,
    };
    plan.projection = saturated;
    wire.kernels[0].resources[1].version.reduced_projection = Some(saturated);
    wire.kernels[0].resources[1].version.element_count = u64::MAX;
    wire.results[0].version.reduced_projection = Some(saturated);
    wire.results[0].version.element_count = u64::MAX;
    let error = validate_wire_program(&wire)
        .expect_err("an overflowing block width fails the projection admission");
    assert!(
        error.to_string().contains("saturates u64"),
        "the fail-closed diagnostic names the saturation rule: {error}"
    );
}

/// A zero-element reduced buffer cannot hold a reduction output and
/// would pass divisibility vacuously.
#[test]
fn zero_element_reduced_buffer_rejected() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[1].version.element_count = 0;
    let error = validate_wire_program(&wire)
        .expect_err("a zero-element reduced buffer fails the projection admission");
    assert!(
        error.to_string().contains("zero-element"),
        "the fail-closed diagnostic names the degenerate-count rule: {error}"
    );
}

/// A carried parameter shape vector whose product equals the carried
/// element count admits (the wire-shape widening).
#[test]
fn carried_shape_vector_admits_when_product_matches_count() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].version.shape = Some(vec![8, 8]);
    validate_wire_program(&wire).expect("a shape vector consistent with the element count admits");
}

/// A carried shape vector whose product disagrees with the element count
/// rejects: the vector and the count are two views of one declaration.
#[test]
fn shape_vector_product_mismatch_rejected() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].resources[0].version.shape = Some(vec![32, 4]);
    let error = validate_wire_program(&wire)
        .expect_err("a shape vector that disagrees with the flattened count fails closed");
    assert!(
        error
            .to_string()
            .contains("does not equal its element count"),
        "the fail-closed diagnostic names the count disagreement: {error}"
    );
}

/// The widened buffer version round-trips the wire JSON with its shape
/// vector and dtype intact.
#[test]
fn wire_buffer_version_shape_round_trips_json() {
    let version = WireBufferVersion {
        version: 1,
        element_ty: "f32".to_owned(),
        element_count: 16,
        shape: Some(vec![4, 4]),
        reduced_projection: None,
    };
    let bytes = serde_json::to_vec(&version).expect("buffer version serializes");
    let reloaded: WireBufferVersion =
        serde_json::from_slice(&bytes).expect("buffer version reloads");
    assert_eq!(
        reloaded.shape,
        Some(vec![4, 4]),
        "shape vector survives the wire"
    );
    assert_eq!(reloaded.element_ty, "f32", "dtype survives the wire");
    assert_eq!(reloaded.element_count, 16);
}

/// Table guard: the validate not-yet detail ends in `_not_yet` (the rendered
/// `detail` fact of the wire-program diagnostic), while a broken-rule detail
/// keeps its own text.
#[test]
fn not_yet_details_carry_the_not_yet_suffix() {
    for (error, suffixed) in [
        (not_yet("an unimplemented emitter path".to_owned()), true),
        (wire_invalid("a broken rule".to_owned()), false),
    ] {
        let crate::error::FmirImageError::WireProgramInvalid { detail } = error else {
            panic!("both producers build the wire-program diagnostic");
        };
        assert_eq!(detail.ends_with("_not_yet"), suffixed, "{detail}");
    }
    let crate::error::FmirImageError::WireProgramInvalid { detail } =
        not_yet("an unimplemented emitter path".to_owned())
    else {
        panic!("not_yet builds the wire-program diagnostic");
    };
    assert!(detail.ends_with("_not_yet"), "{detail}");
}

#[cfg(feature = "kir")]
#[test]
fn permute_wire_roundtrip_and_admission_reject_invalid_facts() {
    use super::super::wire::WirePermutePlan;
    let mut wire = reduced_projection_fixture();
    let plan = WirePermutePlan {
        dims: vec![2, 3, 4],
        map: vec![1, 2, 0],
        elements: 24,
        workgroup: 64,
    };
    let kernel = &mut wire.kernels[0];
    kernel.plan = WireCollectionKernelPlan::Permute(plan);
    kernel.resources[0].version.element_count = 24;
    kernel.resources[0].version.shape = Some(vec![2, 3, 4]);
    kernel.resources[1].version.element_count = 24;
    kernel.resources[1].version.shape = Some(vec![3, 4, 2]);
    kernel.resources[1].version.reduced_projection = None;
    kernel.launch.workgroup.x = 64;
    kernel.launch.dispatch_size.x = 24;
    kernel.launch.workgroup_count.x = 1;
    wire.results[0].version = kernel.resources[1].version.clone();
    validate_wire_program(&wire).unwrap();
    let bytes = postcard::to_allocvec(&wire).unwrap();
    let decoded: WireDeviceProgram = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(decoded, wire);
    validate_wire_program(&decoded).unwrap();
    let text = serde_json::to_string(&wire).unwrap();
    let decoded_text: WireDeviceProgram = serde_json::from_str(&text).unwrap();
    assert_eq!(decoded_text, wire);
    validate_wire_program(&decoded_text).unwrap();
    let reconstructed = super::super::distributed::wire_program_to_program(&wire).unwrap();
    assert_eq!(
        reconstructed.kernels[0].plan,
        radix_kir_lower::kernel_plan::CollectionKernelPlan::Permute(
            radix_kir_lower::kernel_plan::PermutePlan {
                dims: vec![2, 3, 4],
                map: vec![1, 2, 0],
                elements: 24,
                workgroup: 64,
            }
        )
    );

    // Binding order does not change the input/output access roles.
    let mut reordered = wire.clone();
    reordered.kernels[0].resources.swap(0, 1);
    validate_wire_program(&reordered).unwrap();
    // A non-multiple of the workgroup width requires a ceiling-divided grid.
    let mut larger = wire.clone();
    let WireCollectionKernelPlan::Permute(plan) = &mut larger.kernels[0].plan else {
        unreachable!()
    };
    plan.dims = vec![2, 3, 17];
    plan.elements = 102;
    let kernel = &mut larger.kernels[0];
    kernel.resources[0].version.shape = Some(vec![2, 3, 17]);
    kernel.resources[1].version.shape = Some(vec![3, 17, 2]);
    kernel.resources[0].version.element_count = 102;
    kernel.resources[1].version.element_count = 102;
    kernel.launch.dispatch_size.x = 102;
    kernel.launch.workgroup_count.x = 2;
    larger.results[0].version = kernel.resources[1].version.clone();
    validate_wire_program(&larger).unwrap();
    larger.kernels[0].launch.workgroup_count.x = 1;
    assert!(validate_wire_program(&larger).is_err());

    let mut bad = wire.clone();
    let WireCollectionKernelPlan::Permute(plan) = &mut bad.kernels[0].plan else {
        unreachable!()
    };
    plan.map = vec![1, 1, 0];
    assert!(validate_wire_program(&bad).is_err());
    let mut bad = wire.clone();
    bad.kernels[0].resources[1].version.shape = Some(vec![2, 3, 4]);
    assert!(validate_wire_program(&bad).is_err());
    let mut bad = wire.clone();
    bad.kernels[0].resources[1].buffer.id = bad.kernels[0].resources[0].buffer.id;
    assert!(validate_wire_permute_facts(&bad).is_err());
    let mut bad = wire.clone();
    bad.kernels[0].launch.workgroup_count.x = 2;
    assert!(validate_wire_program(&bad).is_err());
}

#[cfg(not(feature = "kir"))]
#[test]
fn permute_wire_refused_without_kir_validation() {
    let mut wire = reduced_projection_fixture();
    wire.kernels[0].plan = WireCollectionKernelPlan::Permute(super::super::wire::WirePermutePlan {
        dims: vec![2, 3, 4],
        map: vec![1, 2, 0],
        elements: 24,
        workgroup: 64,
    });
    let error = validate_wire_permute_facts(&wire).unwrap_err();
    assert!(error.to_string().contains("requiring KIR validation"));
}

#[test]
fn graph_index_preserves_admission_and_error_order() {
    use super::super::wire::WireDependencyEdge;
    let edge = |producer, consumer| WireDependencyEdge {
        producer,
        consumer,
        buffer: 0,
        version: 0,
    };
    for n in [1000, 2000] {
        let mut wire = reduced_projection_fixture();
        wire.launches = (1..=n)
            .map(|id| WireLaunchUnit {
                id,
                kernel_index: 0,
            })
            .collect();
        wire.dependencies = (1..n).map(|id| edge(id, id + 1)).collect();
        let launches: Vec<_> = (1..=n).collect();
        assert!(validate_wire_graph(&wire, &launches).is_ok());
        wire.dependencies.push(edge(1, 3)); // diamond
        assert!(validate_wire_graph(&wire, &launches).is_ok());
        wire.dependencies.push(edge(1, 2));
        wire.dependencies.push(edge(n, n + 1));
        assert!(
            format!("{}", validate_wire_graph(&wire, &launches).unwrap_err())
                .contains("dependency edge 1 → 2 is declared more than once")
        );
        wire.dependencies.pop();
        wire.dependencies.pop();
        wire.dependencies.push(edge(n, n + 1));
        assert!(
            format!("{}", validate_wire_graph(&wire, &launches).unwrap_err())
                .contains("consumer launch")
        );
        wire.dependencies.pop();
        wire.dependencies.push(edge(n, 2));
        assert!(
            format!("{}", validate_wire_graph(&wire, &launches).unwrap_err())
                .contains("cycle through launch 1")
        );
        wire.dependencies.clear();
        assert!(
            format!("{}", validate_wire_graph(&wire, &launches).unwrap_err())
                .contains("launch 2 produces a value but is not reachable")
        );
    }
}
