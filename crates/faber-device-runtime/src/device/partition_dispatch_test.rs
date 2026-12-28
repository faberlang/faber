//! Adapter tests for the private lane-grid projection: the exact call-site
//! shape law, the linear element count, and the refusal facts.

use super::*;
use crate::device::element::{ElementKind, ScalarKind, UnsupportedElement};
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::PartitionOperation;
use radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::{
    LaneReadMap, MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize,
};
use radix_mir::layout::MirTensorStorageLayout;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

const K: MirFunctionId = MirFunctionId(1);

const PTX: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry k(
    .param .u64 a,
    .param .u64 b
)
{
    ret;
}
";

fn session() -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
        vec![CudaDeviceInfo {
            ordinal: 0,
            name: "fake".into(),
            uuid: "00000000-0000-0000-0000-000000000000".into(),
            total_bytes: 1 << 24,
            compute_capability: (12, 0),
            sm_count: 48,
            max_threads_per_block: 1024,
            shared_memory_min_bytes: 49_152,
            shared_memory_max_bytes: 101_376,
            warp_size: 32,
            integrated: false,
            driver_version: 13_030,
            degraded: None,
        }],
    ))));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(1 << 24),
    )
    .expect("fake cuda session")
}

fn lane_grid_unit(types: &mut radix::module::semantic::TypeTable, shape: &[u64]) -> KernelUnit {
    let scalar = types.sized_numeric(radix_types::Primitive::Int, radix_types::NumericWidth::I32);
    let element_ty = MirType::semantic(scalar);
    let element_count: u64 = shape.iter().product();
    let resources = [
        MirKernelResourceAccess::Read,
        MirKernelResourceAccess::Write,
    ]
    .iter()
    .copied()
    .enumerate()
    .map(|(index, access)| {
        let index = u32::try_from(index).expect("small resource index");
        DeviceResource {
            buffer: BufferIdentity {
                id: BufferId(index),
                name: format!("b{index}"),
                role: if access == MirKernelResourceAccess::Read {
                    BufferRole::Input
                } else {
                    BufferRole::Output
                },
                storage: MirTensorStorageLayout::DeviceHandle,
                lifetime: BufferLifetime::PerProgram,
            },
            binding: Binding {
                group: 0,
                binding: index,
            },
            access,
            version: BufferVersion {
                version: 1,
                element_ty,
                element_count,
                shape: Some(shape.to_vec()),
                reduced_projection: None,
            },
        }
    })
    .collect();
    KernelUnit {
        function: K,
        entry: "k".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::LaneGrid {
            source_resource: Some(0),
            rank: u8::try_from(shape.len()).expect("small rank"),
            nested_workgroup: None,
            group_outer_axes: None,
            head_axes: vec![],
        },
        resources,
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 1, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 1, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn dispatcher_with_maps() -> Rc<RefCell<SessionKernelDispatcher>> {
    let mut types = radix::module::semantic::TypeTable::new();
    let kernels = vec![lane_grid_unit(&mut types, &[9, 13])];
    let dispatcher =
        SessionKernelDispatcher::new(session(), PTX.as_bytes().to_vec(), kernels, &types)
            .expect("dispatcher");
    let reads = BTreeMap::from([(
        K,
        vec![
            LaneReadMap {
                binding: 0,
                min_offset: Some(-13),
                max_offset: Some(13),
                access: MirKernelResourceAccess::Read,
                writes_full_lane_domain: false,
                bounds_guard_required: true,
            },
            LaneReadMap {
                binding: 1,
                min_offset: None,
                max_offset: None,
                access: MirKernelResourceAccess::Write,
                writes_full_lane_domain: true,
                bounds_guard_required: false,
            },
        ],
    )]);
    dispatcher
        .borrow_mut()
        .set_partition_facts(reads, BTreeMap::new());
    dispatcher
}

fn kinds() -> Vec<Result<ElementKind, UnsupportedElement>> {
    vec![
        Ok(ElementKind {
            scalar: ScalarKind::I32,
            lanes: None,
        }),
        Ok(ElementKind {
            scalar: ScalarKind::I32,
            lanes: None,
        }),
    ]
}

fn assert_unproven(error: radix_device_core::error::HostError) {
    assert_eq!(
        error.code,
        radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
    );
    assert!(
        error
            .args
            .contains(&("refusal", "private_partition_facts_unproven".to_owned())),
        "wrong refusal facts: {:?}",
        error.args
    );
}

fn packed_kind() -> Result<ElementKind, UnsupportedElement> {
    Ok(ElementKind {
        scalar: ScalarKind::PackedWord {
            bits: 6,
            signed: false,
        },
        lanes: None,
    })
}

#[test]
fn count_one_packed_tensor_resolves_words_from_resource_metadata() {
    let mut types = radix::module::semantic::TypeTable::new();
    let u6 = types.sized_numeric(
        radix_types::Primitive::Int,
        radix_types::NumericWidth::UnsignedBits(6),
    );
    let packed_ty = MirType::semantic(u6);
    // A rank-2 singleton tensor is still a tensor: its metadata shape makes
    // one four-byte packed word, not a narrow scalar slot.
    let mut tensor_unit = lane_grid_unit(&mut types, &[1, 1]);
    for resource in &mut tensor_unit.resources {
        resource.version.element_ty = packed_ty;
    }
    let tensor_dispatcher = SessionKernelDispatcher::new(
        session(),
        PTX.as_bytes().to_vec(),
        vec![tensor_unit],
        &types,
    )
    .expect("packed tensor dispatcher");
    let tensor_kinds = tensor_dispatcher.borrow().kernels.get(&K).unwrap()[0]
        .kinds
        .clone();
    assert_eq!(
        tensor_kinds[0].as_ref().expect("packed tensor kind").scalar,
        ScalarKind::PackedWord {
            bits: 6,
            signed: false
        }
    );
    assert_eq!(tensor_kinds[0].as_ref().unwrap().width(), 4);

    // A shape-less resource is a standalone `u6` scalar slot: one `U8` byte.
    let mut scalar_unit = lane_grid_unit(&mut types, &[]);
    scalar_unit.resources.truncate(1);
    scalar_unit.resources[0].version.element_ty = packed_ty;
    let scalar_dispatcher = SessionKernelDispatcher::new(
        session(),
        PTX.as_bytes().to_vec(),
        vec![scalar_unit],
        &types,
    )
    .expect("packed scalar dispatcher");
    let scalar_kinds = scalar_dispatcher.borrow().kernels.get(&K).unwrap()[0]
        .kinds
        .clone();
    assert_eq!(scalar_kinds[0].as_ref().unwrap().scalar, ScalarKind::U8);
    assert_eq!(scalar_kinds[0].as_ref().unwrap().width(), 1);
}

#[test]
fn packed_grid_source_refuses_private_lane_facts() {
    let dispatcher = dispatcher_with_maps();
    let unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
    let mut packed = kinds();
    packed[0] = packed_kind();
    let error = dispatcher
        .borrow()
        .private_partition_operation(
            &unit,
            &packed,
            &[vec![9, 13], vec![9, 13]],
            &[0, 1],
            0,
            None,
        )
        .expect_err("a packed lane source has no logical-lane coordinates");
    assert_unproven(error);
}

#[test]
fn packed_read_beside_a_native_grid_source_refuses_private_lane_facts() {
    let dispatcher = dispatcher_with_maps();
    let mut unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
    // Both bindings are read-only, so the packed one is an ordinary input of a
    // native grid source rather than the written binding.
    unit.resources[1].access = MirKernelResourceAccess::Read;
    let reads = BTreeMap::from([(
        K,
        vec![
            LaneReadMap {
                binding: 0,
                min_offset: Some(-13),
                max_offset: Some(13),
                access: MirKernelResourceAccess::Read,
                writes_full_lane_domain: false,
                bounds_guard_required: true,
            },
            LaneReadMap {
                binding: 1,
                min_offset: Some(0),
                max_offset: Some(0),
                access: MirKernelResourceAccess::Read,
                writes_full_lane_domain: false,
                bounds_guard_required: true,
            },
        ],
    )]);
    dispatcher
        .borrow_mut()
        .set_partition_facts(reads, BTreeMap::new());
    let mut packed = kinds();
    packed[1] = packed_kind();
    let error = dispatcher
        .borrow()
        .private_partition_operation(
            &unit,
            &packed,
            &[vec![9, 13], vec![9, 13]],
            &[0, 1],
            0,
            None,
        )
        .expect_err("a packed read cannot become a private logical-lane binding");
    assert_unproven(error);
}

#[test]
fn packed_read_cannot_become_a_stream_lane_slice() {
    use super::stream_dispatch::{StreamDecision, StreamFallback};
    let dispatcher = dispatcher_with_maps();
    let mut unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 1300]);
    // Two read-only inputs, no halo, so only the packed element decides streaming.
    unit.resources[1].access = MirKernelResourceAccess::Read;
    let reads = BTreeMap::from([(
        K,
        vec![
            LaneReadMap {
                binding: 0,
                min_offset: Some(0),
                max_offset: Some(0),
                access: MirKernelResourceAccess::Read,
                writes_full_lane_domain: false,
                bounds_guard_required: true,
            },
            LaneReadMap {
                binding: 1,
                min_offset: Some(0),
                max_offset: Some(0),
                access: MirKernelResourceAccess::Read,
                writes_full_lane_domain: false,
                bounds_guard_required: true,
            },
        ],
    )]);
    {
        let mut dispatcher = dispatcher.borrow_mut();
        dispatcher.set_partition_facts(reads, BTreeMap::new());
        dispatcher.set_streaming(std::num::NonZeroU64::new(8192), 1);
        dispatcher.set_span(BTreeMap::from([("k".to_owned(), 0_u32)]), BTreeMap::new());
    }
    let shape = vec![9_i64, 1300];
    let tensor_for = |kind: ElementKind| {
        let storage = match kind.scalar {
            ScalarKind::PackedWord { bits, signed } => {
                DenseStorage::packed_zeros(bits, signed, &[9, 1300]).expect("packed zeros")
            }
            _ => DenseStorage::I32(vec![0; 11_700]),
        };
        Value::Tensor(Rc::new(RefCell::new(
            TensorValue::try_contiguous_typed(storage, shape.clone()).expect("tensor"),
        )))
    };
    let native_kinds = kinds();
    let native_element = |slot: usize| *native_kinds[slot].as_ref().expect("native kind");
    let native_args = [tensor_for(native_element(0)), tensor_for(native_element(1))];
    let admitted =
        dispatcher
            .borrow()
            .stream_decision(&unit, &native_kinds, &native_args, &[], None);
    assert!(
        matches!(admitted, StreamDecision::Stream { .. }),
        "native elements keep their lane stream: {admitted:?}"
    );

    let mut packed = native_kinds.clone();
    packed[1] = packed_kind();
    let packed_args = [
        tensor_for(native_element(0)),
        tensor_for(packed_kind().expect("packed kind")),
    ];
    let decision = dispatcher
        .borrow()
        .stream_decision(&unit, &packed, &packed_args, &[], None);
    match decision {
        StreamDecision::Fallback(StreamFallback::FactsUnproven(reason)) => {
            assert_eq!(reason.as_deref(), Some("private_partition_facts_unproven"));
        }
        other => panic!("a packed read must stay out of the lane slicer: {other:?}"),
    }
}

#[test]
fn native_lane_grid_still_admits_after_the_packed_guard() {
    // The refusal is about the packed element, not about the call: the same
    // facts with native elements keep their private lane operation.
    let dispatcher = dispatcher_with_maps();
    let unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
    let operation = dispatcher
        .borrow()
        .private_partition_operation(
            &unit,
            &kinds(),
            &[vec![9, 13], vec![9, 13]],
            &[0, 1],
            0,
            None,
        )
        .expect("native elements keep their lane plan");
    assert!(matches!(operation, PartitionOperation::Lanes { .. }));
}

#[test]
fn exact_call_site_shapes_admit_the_lane_domain_with_linear_elements() {
    let dispatcher = dispatcher_with_maps();
    let unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
    let operation = dispatcher
        .borrow()
        .private_partition_operation(
            &unit,
            &kinds(),
            &[vec![9, 13], vec![9, 13]],
            &[0, 1],
            0,
            None,
        )
        .expect("equal shapes admit the lane grid");
    match operation {
        PartitionOperation::Lanes {
            lanes,
            bindings,
            fault_binding,
        } => {
            assert_eq!(lanes, 117);
            assert_eq!(bindings.len(), 2);
            assert_eq!(bindings[0].elements, 117);
            assert_eq!(bindings[0].read_offsets, Some((-13, 13)));
            assert!(!bindings[0].written);
            assert!(bindings[1].written);
            assert_eq!(fault_binding, None);
        }
        other => panic!("expected lane work, got {other:?}"),
    }
}

#[test]
fn equal_extent_products_with_different_shapes_refuse() {
    let dispatcher = dispatcher_with_maps();
    for binding_shape in [vec![117], vec![13, 9]] {
        let unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
        let error = dispatcher
            .borrow()
            .private_partition_operation(
                &unit,
                &kinds(),
                &[vec![9, 13], binding_shape.clone()],
                &[0, 1],
                0,
                None,
            )
            .expect_err("a mixed shape must refuse");
        assert_unproven(error);
    }
}

#[test]
fn mismatched_proof_access_refuses() {
    let dispatcher = dispatcher_with_maps();
    let mut unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
    unit.resources[0].access = MirKernelResourceAccess::Write;
    let error = dispatcher
        .borrow()
        .private_partition_operation(
            &unit,
            &kinds(),
            &[vec![9, 13], vec![9, 13]],
            &[0, 1],
            0,
            None,
        )
        .expect_err("proof access must match the call's resource declaration");
    assert_unproven(error);
}

#[test]
fn an_empty_call_site_shape_refuses() {
    let dispatcher = dispatcher_with_maps();
    let unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
    let error = dispatcher
        .borrow()
        .private_partition_operation(&unit, &kinds(), &[vec![], vec![]], &[0, 1], 0, None)
        .expect_err("an empty shape is not a lane grid");
    assert_unproven(error);
}

/// A KIR stage has no private partition operation yet: each span kind is
/// refused by name, naming the entry, the stage and what the stage states.
#[test]
fn a_kir_stage_is_refused_by_name_with_its_span() {
    use radix_kir::{Launch, Size, SpanReason, StageRecord, StageSpan};
    let dispatcher = dispatcher_with_maps();
    let unit = lane_grid_unit(&mut radix::module::semantic::TypeTable::new(), &[9, 13]);
    let stage = |span| StageRecord {
        no_buffer_reads: false,
        wide_buffers: Vec::new(),
        entry: "row_main".to_owned(),
        launch: Launch::linear(Size::lit(128), Size::lit(4)),
        bindings: Vec::new(),
        span,
    };
    for (span, says) in [
        (
            StageSpan::SplitWorkgroups {
                range: "rows".to_owned(),
                workgroups_per_unit: 1,
                owned: Vec::new(),
                reads: Vec::new(),
            },
            "split_workgroups",
        ),
        (
            StageSpan::SplitLanes {
                range: "rows".to_owned(),
                lanes: Size::lit(4),
                owned: Vec::new(),
                reads: Vec::new(),
            },
            "split_lanes",
        ),
        (StageSpan::Replicate, "replicate"),
        (
            StageSpan::First {
                reason: SpanReason::Recipe,
            },
            "first",
        ),
    ] {
        let error = dispatcher
            .borrow()
            .kir_partition_operation(&unit, &stage(span))
            .expect_err("no KIR stage has a private operation");
        assert_eq!(
            error.code,
            radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
        );
        assert!(
            error
                .args
                .contains(&("refusal", "private_kir_stage_unproven".to_owned())),
            "wrong refusal facts: {:?}",
            error.args
        );
        assert_eq!(error.arg("span"), Some(says), "{:?}", error.args);
        assert_eq!(error.arg("stage"), Some("row_main"), "{:?}", error.args);
    }
}
