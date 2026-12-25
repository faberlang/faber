//! Steady-state allocation and scratch-reuse regression tests for KIR launch
//! planning, argument marshaling, and fault-record enqueueing.

use super::*;
use crate::test_support::count_allocations;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};
use radix_kir_lower::device_plan_compiler::LibraryOperation;
use radix_kir_lower::device_program::{
    Binding, BufferId, BufferIdentity, BufferLifetime, BufferRole, BufferVersion, DeviceResource,
    KernelLaunchPlan,
};
use radix_kir_lower::kernel_plan::CollectionKernelPlan;
use radix_mir::MirType;
use radix_mir::abi::{MirKernelDispatchSize, MirKernelWorkgroupCount, MirWorkgroupSize};
use radix_mir::layout::MirTensorStorageLayout;

const TEST_PTX: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry steady(
    .param .u64 b0,
    .param .align 8 .b8 constants[16],
    .param .u64 fault_record
)
{
    ret;
}
";

fn fake_cuda_session() -> DeviceSession {
    let driver = FakeCudaDriver::with_devices(vec![CudaDeviceInfo {
        ordinal: 0,
        name: "fake-perf".into(),
        uuid: "00000000-0000-0000-0000-000000000001".into(),
        total_bytes: 1 << 28,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }]);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(driver)));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(1 << 26),
    )
    .expect("fake cuda session")
}

fn steady_unit(types: &mut TypeTable) -> KernelUnit {
    let element_ty = MirType::semantic(types.sized_numeric(Primitive::Float, NumericWidth::F32));
    KernelUnit {
        function: MirFunctionId(1),
        entry: "steady".to_owned(),
        library_operation: LibraryOperation::Generated,
        plan: CollectionKernelPlan::Elementwise,
        resources: vec![DeviceResource {
            buffer: BufferIdentity {
                id: BufferId(0),
                name: "b0".to_owned(),
                role: BufferRole::Output,
                storage: MirTensorStorageLayout::DeviceHandle,
                lifetime: BufferLifetime::PerProgram,
            },
            version: BufferVersion {
                version: 1,
                element_ty,
                element_count: 64,
                shape: Some(vec![64]),
                reduced_projection: None,
            },
            binding: Binding {
                group: 0,
                binding: 0,
            },
            access: MirKernelResourceAccess::Write,
        }],
        launch: KernelLaunchPlan {
            workgroup: MirWorkgroupSize { x: 64, y: 1, z: 1 },
            dispatch_size: MirKernelDispatchSize { x: 64, y: 1, z: 1 },
            workgroup_count: MirKernelWorkgroupCount { x: 1, y: 1, z: 1 },
        },
    }
}

fn steady_class(unit: &KernelUnit) -> KirClass {
    use radix_kir::{
        Access, BindingSource, BoundParam, ClassPredicate, ConstantsBlock, ExtentMap, Launch,
        Param, ScalarType, Size, StageRecord, StageSpan, TargetId,
    };
    let block = ConstantsBlock::layout(
        "constants",
        &[
            Param::Range {
                name: "window".to_owned(),
            },
            Param::Extent {
                buffer: "b0".to_owned(),
                axis: 0,
            },
        ],
    )
    .expect("constants layout");
    let stage = StageRecord {
        entry: "steady".to_owned(),
        launch: Launch::linear(Size::lit(64), Size::lit(1)),
        bindings: vec![
            radix_kir::Binding {
                slot: 0,
                source: BindingSource::Param(BoundParam::buffer(
                    "b0",
                    ScalarType::F32,
                    Access::Write,
                )),
            },
            radix_kir::Binding {
                slot: 1,
                source: BindingSource::Constants(block),
            },
            radix_kir::Binding {
                slot: 2,
                source: BindingSource::FaultRecord,
            },
        ],
        span: StageSpan::Replicate,
        wide_buffers: Vec::new(),
        no_buffer_reads: false,
    };
    let record = radix_kir::DispatchRecord {
        program: "steady_p0".to_owned(),
        target: TargetId::new("nvptx-sm80"),
        selection: ClassPredicate::Always,
        stages: vec![stage],
        extent_map: ExtentMap::default(),
        scratch: Vec::new(),
    };
    KirClass {
        resolved: record.resolve(&mut |_name: &str| None),
        template: kir_launch_template(&record, &unit.resources, &[]),
        record,
        module: 0,
        class_id: 0,
    }
}

#[test]
fn kir_plan_and_fault_enqueue_steady_state_zero_heap_allocations() {
    let mut types = TypeTable::new();
    let unit = steady_unit(&mut types);
    let class = steady_class(&unit);
    let dispatcher = SessionKernelDispatcher::new(
        fake_cuda_session(),
        TEST_PTX.as_bytes().to_vec(),
        vec![unit.clone()],
        &types,
    )
    .expect("dispatcher");
    let mut d = dispatcher.borrow_mut();
    let buf = d.session.alloc(256).expect("output buffer");
    let bound = [LaunchSlot::Buffer {
        id: buf.id(),
        offset: 0,
        span_bytes: 256,
    }];
    let shapes = [vec![64]];
    let mut extents = radix_kir::ExtentBindings::new();
    fill_kir_extents(&unit.resources, &shapes, &mut extents).expect("extents");
    let refusals = KirRefusal::new(Span::default(), &unit.entry);

    // Warm up scratch buffers, fault arena, entry-name cache, and both pending/pending_scratch queues.
    let d = &mut *d;
    for cycle in 0..2u64 {
        for step in 0..8u64 {
            d.plan_kir_launches(&unit, &class, &bound, &extents, &[], &refusals)
                .expect("warmup plan");
            let planned = d.scratch.kir_planned.pop().expect("planned stage");
            let slots = &d.scratch.kir_slots[planned.slots];
            with_launch_args(slots, |args| {
                assert_eq!(args.len(), 3);
            });
            let record = planned.record.expect("fault record");
            d.faults.enqueue_one(
                unit.function,
                &unit.entry,
                Span::default(),
                record,
                LaunchId::new(cycle * 8 + step),
            );
        }
        let mut settled = true;
        d.faults
            .deliver_tracked(&mut d.session, &mut settled)
            .expect("warmup deliver");
        assert!(settled);
    }

    let planned_ptr = d.scratch.kir_planned.as_ptr();
    let planned_cap = d.scratch.kir_planned.capacity();
    let slots_ptr = d.scratch.kir_slots.as_ptr();
    let slots_cap = d.scratch.kir_slots.capacity();

    let (allocs, ()) = count_allocations(|| {
        for step in 0..8 {
            d.plan_kir_launches(&unit, &class, &bound, &extents, &[], &refusals)
                .expect("steady plan");
            let planned = d.scratch.kir_planned.pop().expect("planned stage");
            let slots = &d.scratch.kir_slots[planned.slots];
            with_launch_args(slots, |args| {
                assert_eq!(args.len(), 3);
            });
            let record = planned.record.expect("fault record");
            d.faults.enqueue_one(
                unit.function,
                &unit.entry,
                Span::default(),
                record,
                LaunchId::new(100 + step),
            );
        }
    });

    assert_eq!(
        allocs, 0,
        "steady-state plan_kir_launches + with_launch_args + FaultChannel::enqueue_one must perform zero heap allocations"
    );
    assert_eq!(d.scratch.kir_planned.as_ptr(), planned_ptr);
    assert_eq!(d.scratch.kir_planned.capacity(), planned_cap);
    assert_eq!(d.scratch.kir_slots.as_ptr(), slots_ptr);
    assert_eq!(d.scratch.kir_slots.capacity(), slots_cap);
}

#[test]
fn launch_kir_bound_streamed_reuses_scratch_buffers_across_calls() {
    let mut types = TypeTable::new();
    let unit = steady_unit(&mut types);
    let class = steady_class(&unit);
    let classes = [class];
    let dispatcher = SessionKernelDispatcher::new(
        fake_cuda_session(),
        TEST_PTX.as_bytes().to_vec(),
        vec![unit.clone()],
        &types,
    )
    .expect("dispatcher");
    let mut d = dispatcher.borrow_mut();
    let module = d.module.expect("compiled module");
    d.kir_modules.push(KirModule {
        source: None,
        compiled: Some(module),
        failure: None,
    });
    let buf = d.session.alloc(256).expect("output buffer");
    let bound = [LaunchSlot::Buffer {
        id: buf.id(),
        offset: 0,
        span_bytes: 256,
    }];
    let shapes = [vec![64]];
    let mut extents = radix_kir::ExtentBindings::new();
    fill_kir_extents(&unit.resources, &shapes, &mut extents).expect("extents");
    let mut scratch_slots = Vec::new();

    // First call initializes scratch capacities and allocates the fault arena.
    d.launch_kir_bound_streamed(
        unit.function,
        &unit,
        &classes,
        &shapes,
        &bound,
        Span::default(),
        &mut extents,
        &mut scratch_slots,
        None,
    )
    .expect("first launch");

    let planned_ptr = d.scratch.kir_planned.as_ptr();
    let planned_cap = d.scratch.kir_planned.capacity();
    let slots_ptr = d.scratch.kir_slots.as_ptr();
    let slots_cap = d.scratch.kir_slots.capacity();
    assert!(planned_cap >= 1);
    assert!(slots_cap >= 3);

    for _ in 0..32 {
        d.launch_kir_bound_streamed(
            unit.function,
            &unit,
            &classes,
            &shapes,
            &bound,
            Span::default(),
            &mut extents,
            &mut scratch_slots,
            None,
        )
        .expect("steady launch");
        assert_eq!(d.scratch.kir_planned.as_ptr(), planned_ptr);
        assert_eq!(d.scratch.kir_planned.capacity(), planned_cap);
        assert_eq!(d.scratch.kir_slots.as_ptr(), slots_ptr);
        assert_eq!(d.scratch.kir_slots.capacity(), slots_cap);
    }

    assert_eq!(d.kir_stage_launches, 33);
    d.deliver_faults().expect("deliver clean faults");
    // Scratch buffers remain available after delivery.
    assert_eq!(d.scratch.kir_planned.capacity(), planned_cap);
    assert_eq!(d.scratch.kir_slots.capacity(), slots_cap);
}
