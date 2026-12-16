use super::*;
use crate::MetalDriver;
use crate::{FakeMetalDriver, MetalDeviceInfo};
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::device_identity::PhysicalDeviceId;
use radix_device_core::discovery::DeviceCapabilities;
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevicePartitionId,
};
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{Arg, LaunchGeometry, LaunchId, ShareLaunch};

fn fake_device_info() -> MetalDeviceInfo {
    MetalDeviceInfo {
        name: "fake metal".into(),
        registry_id: 77,
        api_total_bytes: 96_000_000,
        max_threads_per_workgroup: 768,
        workgroup_shared_memory_min_bytes: 24_576,
        workgroup_shared_memory_max_bytes: 24_576,
        collective_width: 16,
        unified_memory: false,
        macos_major: 0,
        apple_gpu_family: 0,
    }
}

fn fake_device_info_with_id(registry_id: u64) -> MetalDeviceInfo {
    let mut info = fake_device_info();
    info.registry_id = registry_id;
    info
}

fn virtual_partition(
    class: DeviceClass,
    identity: PhysicalDeviceId,
    partition_id: u64,
    budget_bytes: u64,
    capabilities: DeviceCapabilities,
) -> VirtualDevice {
    VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(partition_id),
        class,
        DeviceBinding::Physical(identity),
        capabilities,
        MemoryBudget::new(budget_bytes),
        SafePhysicalLimit::new(budget_bytes),
    )
    .expect("partition is within its safe limit")
}

fn opened() -> MetalRuntime<FakeMetalDriver> {
    opened_with_budget(16)
}

#[test]
fn the_runtime_forwards_a_per_launch_timing_request_to_its_driver() {
    let mut runtime = opened();
    assert!(
        !runtime.driver_mut().gpu_timing_requested(),
        "per-launch timing is off until something asks for it"
    );
    DeviceRuntime::set_gpu_timing(&mut runtime, true);
    assert!(runtime.driver_mut().gpu_timing_requested());
    DeviceRuntime::set_gpu_timing(&mut runtime, false);
    assert!(!runtime.driver_mut().gpu_timing_requested());
}

#[test]
fn shared_metal_errors_use_the_callers_logical_launch_id() {
    use radix_device_core::runtime::LaunchSpan;
    use radix_device_core::span::SpanningRuntime;

    let child = MetalRuntime::new(FakeMetalDriver::with_devices(vec![fake_device_info()]));
    let mut runtime = SpanningRuntime::shared(Box::new(child));
    let snapshot = runtime.discover().unwrap();
    let device = snapshot.devices().values().next().unwrap();
    let partitions = (1..=3)
        .map(|id| {
            virtual_partition(
                DeviceClass::Backend(DeviceBackend::Metal),
                device.identity.clone(),
                id,
                16,
                device.capabilities,
            )
        })
        .collect::<Vec<_>>();
    runtime.open_partitions(&partitions).unwrap();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    let logical = runtime
        .launch_spanned(
            module,
            "run",
            &[Arg::Bytes(&[0; 8])],
            LaunchGeometry::new([3, 1, 1], [1, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: radix_device_core::runtime::InlineWord {
                    argument: 0,
                    offset_bytes: 0,
                },
                lanes: 3,
                own_writes: Vec::new(),
                min_nonzero_u32: Vec::new(),
                fault_records: Vec::new(),
                slab_bindings: Vec::new(),
            },
        )
        .unwrap();
    assert_eq!(logical, LaunchId::new(1));
    let error = runtime
        .launch(
            module,
            "missing",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(error.launch_ids, [LaunchId::new(2)]);
}

fn opened_with_budget(budget_bytes: u64) -> MetalRuntime<FakeMetalDriver> {
    let driver = FakeMetalDriver::with_devices(vec![fake_device_info()]);
    let mut runtime = MetalRuntime::new(driver);
    let snapshot = runtime.discover().unwrap();
    let entry = snapshot.devices().values().next().unwrap();
    assert_eq!(entry.identity, PhysicalDeviceId::metal("77"));
    let partition = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        DeviceClass::Backend(DeviceBackend::Metal),
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(budget_bytes),
        SafePhysicalLimit::new(budget_bytes),
    )
    .unwrap();
    runtime.open_partition(&partition).unwrap();
    runtime
}

#[test]
fn private_window_launch_validates_local_extent_and_forwards_to_metal() {
    use radix_device_core::runtime::{BufferWindow, LaunchWindow};

    let mut runtime = opened_with_budget(1 << 20);
    let source = r"
#include <metal_stdlib>
using namespace metal;
kernel void run(device uint* data [[buffer(0)]],
                constant uint* range [[buffer(1)]],
                constant uint* origin [[buffer(2)]]) {}
";
    let module = runtime
        .compile(&ModuleSource::new(source, vec!["run".to_owned()]))
        .expect("window module");
    let buffer = runtime.alloc(64).expect("backing buffer");
    const LANE_RANGE: [u8; 8] = [4, 0, 0, 0, 8, 0, 0, 0];
    const ORIGIN: [u8; 8] = [1, 0, 0, 0, 0, 0, 0, 0];
    let args = [
        Arg::Buffer {
            id: buffer.id,
            offset_bytes: 0,
            span_bytes: 8,
        },
        Arg::Bytes(&LANE_RANGE),
        Arg::Bytes(&ORIGIN),
    ];
    let mut window = LaunchWindow {
        buffers: vec![BufferWindow {
            binding: 0,
            logical_bytes: 64,
            origin_bytes: 4,
        }],
        lane_start: 4,
        lane_end: 8,
    };
    window.buffers[0].origin_bytes = 63;
    assert!(runtime
        .launch_windowed(
            module,
            "run",
            &args,
            LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
            &window,
        )
        .is_err());
    assert_eq!(runtime.stats().gpu_launch_count, 0);

    window.buffers[0].origin_bytes = 4;
    let launch = runtime
        .launch_windowed(
            module,
            "run",
            &args,
            LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
            &window,
        )
        .expect("validated Metal window launch");
    assert_eq!(launch, LaunchId::new(1));
    runtime.sync().expect("retire Metal launch");
    assert_eq!(runtime.stats().gpu_launch_count, 1);
}

#[test]
fn registry_opens_device_with_driver_probed_facts() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(FakeMetalDriver::with_devices(
        vec![fake_device_info()],
    ))));

    let opened = registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(64))
        .unwrap();
    let entry = opened.snapshot.devices().values().next().unwrap();

    assert_eq!(entry.health, DeviceHealth::Healthy);
    assert_eq!(entry.memory.api_total_bytes, 96_000_000);
    assert_eq!(entry.capabilities.max_threads_per_workgroup, 768);
    assert_eq!(entry.capabilities.workgroup_shared_memory_min_bytes, 24_576);
    assert_eq!(entry.capabilities.workgroup_shared_memory_max_bytes, 24_576);
    assert_eq!(entry.capabilities.collective_width, 16);
    assert!(!entry.capabilities.unified_memory);
    assert_eq!(*opened.device.capabilities(), entry.capabilities);
}

#[test]
fn binding_enforces_budget_ranges_and_commit_at_readback() {
    let mut runtime = opened();
    let source = ModuleSource::new(b"kernel void run() {}".to_vec(), vec!["run".into()]);
    let module = runtime.compile(&source).unwrap();
    assert_eq!(runtime.compile(&source).unwrap(), module);
    let buffer = runtime.alloc(8).unwrap();
    assert_eq!(
        runtime.alloc(9).unwrap_err().code,
        radix_device_core::error::E_DEVICE_OUT_OF_MEMORY
    );
    runtime.write(buffer.clone(), 2, &[7, 8]).unwrap();
    assert_eq!(runtime.read(buffer.clone(), 2, 2).unwrap(), [7, 8]);
    assert_eq!(
        runtime.read(buffer.clone(), 7, 2).unwrap_err().code,
        "E_INVALID_ARGS"
    );
    let launch = runtime
        .launch(
            module,
            "run",
            &[
                Arg::Buffer {
                    id: buffer.id,
                    offset_bytes: 0,
                    span_bytes: 8,
                },
                Arg::Bytes(&[1, 2, 3]),
            ],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(launch.get(), 1);
    let next = runtime
        .launch(
            module,
            "run",
            &[Arg::Bytes(&[4])],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(next.get(), 2);
    assert_eq!(runtime.stats().command_submit_count, 0);
    runtime.sync().unwrap();
    assert_eq!(runtime.stats().command_submit_count, 1);
    assert_eq!(runtime.stats().blocking_wait_count, 1);
}

#[test]
fn open_partitions_pools_budget_and_keeps_handles_on_the_first_partition() {
    let mut runtime = MetalRuntime::new(FakeMetalDriver::with_devices(vec![fake_device_info()]));
    let snapshot = runtime.discover().unwrap();
    let entry = snapshot.devices().values().next().unwrap();
    let identity = entry.identity.clone();
    let partitions = [
        virtual_partition(
            DeviceClass::Backend(DeviceBackend::Metal),
            identity.clone(),
            11,
            16,
            entry.capabilities,
        ),
        virtual_partition(
            DeviceClass::Backend(DeviceBackend::Metal),
            identity.clone(),
            12,
            32,
            entry.capabilities,
        ),
        virtual_partition(
            DeviceClass::Backend(DeviceBackend::Metal),
            identity,
            13,
            64,
            entry.capabilities,
        ),
    ];

    runtime.open_partitions(&partitions).unwrap();
    assert!(!runtime.spans_partitions());

    let buffer = runtime.alloc(112).unwrap();
    assert_eq!(buffer.partition, VirtualDevicePartitionId::new(11));
    assert_eq!(buffer.device, PhysicalDeviceId::metal("77"));
    assert_eq!(runtime.stats().allocated_bytes, 112);
    assert_eq!(
        runtime.alloc(1).unwrap_err().code,
        radix_device_core::error::E_DEVICE_OUT_OF_MEMORY
    );
}

#[test]
fn open_partitions_rejects_invalid_sets_without_poisoning_a_retry() {
    let mut runtime = MetalRuntime::new(FakeMetalDriver::with_devices(vec![
        fake_device_info_with_id(77),
        fake_device_info_with_id(78),
    ]));
    let snapshot = runtime.discover().unwrap();
    let entry_77 = snapshot
        .devices()
        .values()
        .find(|entry| entry.identity == PhysicalDeviceId::metal("77"))
        .unwrap();
    let entry_78 = snapshot
        .devices()
        .values()
        .find(|entry| entry.identity == PhysicalDeviceId::metal("78"))
        .unwrap();
    let e_invalid_args = radix_device_core::error::E_INVALID_ARGS;
    let metal = DeviceClass::Backend(DeviceBackend::Metal);
    let first = virtual_partition(
        metal,
        entry_77.identity.clone(),
        1,
        8,
        entry_77.capabilities,
    );
    let second = virtual_partition(
        metal,
        entry_77.identity.clone(),
        2,
        8,
        entry_77.capabilities,
    );
    let different_discovered_device = virtual_partition(
        metal,
        entry_78.identity.clone(),
        3,
        8,
        entry_78.capabilities,
    );
    let undiscovered_device = virtual_partition(
        metal,
        PhysicalDeviceId::metal("99"),
        4,
        8,
        entry_77.capabilities,
    );
    let wrong_class = virtual_partition(
        DeviceClass::Cpu,
        PhysicalDeviceId::cpu("fake host"),
        5,
        8,
        entry_77.capabilities,
    );
    let overflow = [
        virtual_partition(
            metal,
            entry_77.identity.clone(),
            6,
            u64::MAX,
            entry_77.capabilities,
        ),
        virtual_partition(
            metal,
            entry_77.identity.clone(),
            7,
            1,
            entry_77.capabilities,
        ),
    ];

    assert_eq!(
        runtime.open_partitions(&[]).unwrap_err().code,
        e_invalid_args
    );
    assert_eq!(
        runtime.open_partitions(&[wrong_class]).unwrap_err().code,
        e_invalid_args
    );
    assert_eq!(
        runtime
            .open_partitions(&[undiscovered_device])
            .unwrap_err()
            .code,
        e_invalid_args
    );
    assert_eq!(
        runtime
            .open_partitions(&[first.clone(), different_discovered_device])
            .unwrap_err()
            .code,
        e_invalid_args
    );
    assert_eq!(
        runtime
            .open_partitions(&[first.clone(), first.clone()])
            .unwrap_err()
            .code,
        e_invalid_args
    );
    assert_eq!(
        runtime.open_partitions(&overflow).unwrap_err().code,
        e_invalid_args
    );

    runtime.open_partitions(&[first, second]).unwrap();
    assert_eq!(
        runtime.alloc(16).unwrap().partition,
        VirtualDevicePartitionId::new(1)
    );
}

#[test]
fn module_cache_identity_is_image_bytes_and_entry_list() {
    let mut runtime = opened();
    let source = ModuleSource::new(
        b"kernel void run() {} kernel void other() {}".to_vec(),
        vec!["run".into(), "other".into()],
    );
    let first = runtime.compile(&source).unwrap();
    let repeated = runtime.compile(&source).unwrap();
    assert_eq!(first, repeated);
    assert_eq!(runtime.driver_mut().counters().module_loads, 1);

    let changed_entries = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {} kernel void other() {}".to_vec(),
            vec!["other".into(), "run".into()],
        ))
        .unwrap();
    assert_ne!(changed_entries, first);
    assert_eq!(runtime.driver_mut().counters().module_loads, 2);

    let changed_bytes = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() { } kernel void other() {}".to_vec(),
            vec!["run".into(), "other".into()],
        ))
        .unwrap();
    assert_ne!(changed_bytes, first);
    assert_ne!(changed_bytes, changed_entries);
    assert_eq!(runtime.driver_mut().counters().module_loads, 3);
}

#[test]
fn handles_are_bound_to_device_and_partition_and_mapped_wrap_fails_closed() {
    let mut runtime = opened();
    let buffer = runtime.alloc(4).unwrap();
    let mut forged = buffer.clone();
    forged.device = PhysicalDeviceId::metal("other");
    assert_eq!(
        runtime.read(forged, 0, 1).unwrap_err().code,
        radix_device_core::error::E_DEVICE_INVALID_HANDLE
    );
    assert_eq!(runtime.release(buffer.clone()).unwrap(), ());
    assert_eq!(
        runtime.read(buffer, 0, 1).unwrap_err().code,
        radix_device_core::error::E_DEVICE_INVALID_HANDLE
    );
}

#[test]
fn launch_failures_name_the_launch_call_id() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    let error = runtime
        .launch(
            module,
            "missing",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap_err();
    // host_error maps driver faults other than OOM/invalid-handle to E_INTERNAL.
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(error.launch_ids, vec![LaunchId::new(1)]);
    let id = runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(id.get(), 2);
}

#[test]
fn a_module_the_shader_compiler_refuses_is_recoverable_and_the_runtime_keeps_compiling() {
    let mut runtime = opened();
    let bad = ModuleSource::new(
        b"#error refused\nkernel void run() {}".to_vec(),
        vec!["run".into()],
    );
    let error = runtime.compile(&bad).unwrap_err();
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert!(
        error.is_recoverable(),
        "a compile refusal must not close the session"
    );
    let good = ModuleSource::new(b"kernel void run() {}".to_vec(), vec!["run".into()]);
    runtime.compile(&good).unwrap();
}

#[test]
fn a_misaligned_binding_is_refused_before_the_driver_encodes_anything() {
    let mut runtime = opened();
    let source = ModuleSource::new(b"kernel void run() {}".to_vec(), vec!["run".into()]);
    let module = runtime.compile(&source).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    for offset_bytes in [1, 4, 8, 15, 17] {
        let error = runtime
            .launch(
                module,
                "run",
                &[Arg::Buffer {
                    id: buffer.id,
                    offset_bytes,
                    span_bytes: 4,
                }],
                geometry,
            )
            .unwrap_err();
        assert_eq!(error.code, "E_INVALID_ARGS");
        assert!(
            error.launch_ids.is_empty(),
            "refused before a launch id is spent"
        );
    }
    // No launch id was consumed and nothing is pending: the next launch is id 1.
    let first = runtime
        .launch(
            module,
            "run",
            &[Arg::Buffer {
                id: buffer.id,
                offset_bytes: 0,
                span_bytes: 4,
            }],
            geometry,
        )
        .unwrap();
    assert_eq!(first.get(), 1);
}

#[test]
fn a_released_buffer_is_refused_by_a_same_entry_batch_before_anything_is_encoded() {
    let mut runtime = opened_with_budget(64);
    let source = ModuleSource::new(b"kernel void run() {}".to_vec(), vec!["run".into()]);
    let module = runtime.compile(&source).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let id = buffer.id;
    runtime.release(buffer).unwrap();
    let launches_before = runtime.driver_mut().counters().launches;
    let shares = [
        ShareLaunch {
            range: [0; 8],
            grid: [1, 1, 1],
        },
        ShareLaunch {
            range: [1; 8],
            grid: [1, 1, 1],
        },
    ];
    let mut encoded = Vec::new();
    let error = runtime
        .launch_same_entry(
            module,
            "run",
            &[Arg::Buffer {
                id,
                offset_bytes: 0,
                span_bytes: 16,
            }],
            1,
            [1, 1, 1],
            &shares,
            &mut encoded,
        )
        .unwrap_err();
    assert_eq!(
        error.code,
        radix_device_core::error::E_DEVICE_INVALID_HANDLE
    );
    assert!(encoded.is_empty(), "refused before a share is encoded");
    assert_eq!(
        runtime.driver_mut().counters().launches,
        launches_before,
        "nothing reached the driver"
    );
    assert_eq!(runtime.next_launch, 1, "no launch id was spent");
}

#[test]
fn report_counters_flag_round_trips() {
    set_report_counters(true);
    assert!(report_counters_enabled());
    set_report_counters(false);
    assert!(!report_counters_enabled());
}

#[test]
fn stats_counts_launches_bytes_and_peak() {
    let mut runtime = opened_with_budget(64);
    let first = runtime.alloc(16).unwrap();
    let second = runtime.alloc(32).unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.allocated_bytes, 48);
    assert_eq!(stats.peak_allocated_bytes, 48);

    runtime.release(first).unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.allocated_bytes, 32);
    assert_eq!(
        stats.peak_allocated_bytes, 48,
        "a release lowers the live total, never the high-water mark"
    );

    runtime.write(second.clone(), 0, &[1, 2, 3, 4]).unwrap();
    assert_eq!(runtime.read(second, 0, 4).unwrap(), [1, 2, 3, 4]);
    let stats = runtime.stats();
    assert_eq!(stats.host_to_device_bytes, 4);
    assert_eq!(stats.device_to_host_bytes, 4);

    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    runtime.sync().unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.cpu_launch_count, 0);
    assert_eq!(stats.gpu_launch_count, 1);
    assert_eq!(
        stats.launch_count,
        stats.cpu_launch_count + stats.gpu_launch_count
    );
    assert_eq!(stats.command_submit_count, 1);
    assert_eq!(stats.blocking_wait_count, 1);
}

#[test]
fn runtime_surfaces_last_step_gpu_times() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer, 0, &[1, 2, 3, 4]).unwrap();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert!(
        stats.last_encoder_gpu_start_us.is_empty() && stats.last_encoder_gpu_us.is_empty(),
        "a driver without timestamp support reports no launch times"
    );

    runtime
        .driver_mut()
        .set_last_step_gpu_times(vec![(0, 12), (12, 7)]);
    let stats = runtime.stats();
    assert_eq!(stats.last_encoder_gpu_start_us, [0, 12]);
    assert_eq!(stats.last_encoder_gpu_us, [12, 7]);
}

#[test]
fn stats_accumulates_per_entry_gpu_time_across_steps() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();

    runtime.driver_mut().set_last_step_gpu_times(vec![(0, 5)]);
    runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    runtime.sync().unwrap();

    runtime.driver_mut().set_last_step_gpu_times(vec![(0, 7)]);
    runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.entry_gpu.len(), 1, "one entry was launched");
    let row = &stats.entry_gpu[0];
    assert_eq!(row.entry, "run");
    assert_eq!(row.launches, 2);
    assert_eq!(row.gpu_us, 12);
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.untimed_launch_count, 0);
}

#[test]
fn stats_attributes_available_timing_prefix_and_marks_only_suffix_untimed() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void alpha() {} kernel void zeta() {}".to_vec(),
            vec!["alpha".into(), "zeta".into()],
        ))
        .unwrap();
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);

    // SystemMetalDriver has 2,048 counter slots: start/end for the first
    // 1,024 launches. The final alpha launch has no sample pair.
    runtime
        .driver_mut()
        .set_last_step_gpu_times(vec![(0, 2); 1_024]);
    for _ in 0..1_023 {
        runtime.launch(module, "zeta", &[], geometry).unwrap();
    }
    runtime.launch(module, "alpha", &[], geometry).unwrap();
    runtime.launch(module, "alpha", &[], geometry).unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.gpu_launch_count, 1_025);
    assert_eq!(stats.command_submit_count, 1);
    assert_eq!(stats.blocking_wait_count, 1);
    assert_eq!(stats.timed_launch_count, 1_024);
    assert_eq!(stats.untimed_launch_count, 1);
    assert_eq!(stats.gpu_timer_available, Some(true));
    assert_eq!(stats.gpu_sample_launch_capacity, Some(1_024));
    assert_eq!(
        stats.timed_launch_count + stats.untimed_launch_count,
        stats.launch_count
    );
    assert_eq!(
        stats.entry_gpu.iter().map(|row| row.launches).sum::<u64>(),
        stats.launch_count
    );
    assert_eq!(
        stats
            .entry_gpu
            .iter()
            .map(|row| row.timed_launches)
            .sum::<u64>(),
        stats.timed_launch_count
    );
    assert_eq!(
        stats
            .entry_gpu
            .iter()
            .map(|row| (
                row.entry.as_str(),
                row.launches,
                row.timed_launches,
                row.gpu_ns,
                row.gpu_us,
            ))
            .collect::<Vec<_>>(),
        [
            ("alpha", 2, 1, 2_000, 2),
            ("zeta", 1_023, 1_023, 2_046_000, 2_046)
        ]
    );
}

#[test]
fn stats_accumulates_repeated_entry_names_in_lexical_order() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void zeta() {} kernel void alpha() {}".to_vec(),
            vec!["zeta".into(), "alpha".into()],
        ))
        .unwrap();
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    runtime
        .driver_mut()
        .set_last_step_gpu_times(vec![(0, 3), (3, 5), (8, 7), (15, 11)]);

    for entry in ["zeta", "alpha", "zeta", "alpha"] {
        runtime.launch(module, entry, &[], geometry).unwrap();
    }
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.timed_launch_count, 4);
    assert_eq!(stats.untimed_launch_count, 0);
    assert_eq!(
        stats
            .entry_gpu
            .iter()
            .map(|row| (row.entry.as_str(), row.launches, row.gpu_us))
            .collect::<Vec<_>>(),
        [("alpha", 2, 16), ("zeta", 2, 10)]
    );
}

#[test]
fn stats_discards_excess_samples_that_could_be_stale() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);

    runtime
        .driver_mut()
        .set_last_step_gpu_times(vec![(0, 4), (4, 5)]);
    runtime.launch(module, "run", &[], geometry).unwrap();
    runtime.launch(module, "run", &[], geometry).unwrap();
    runtime.sync().unwrap();

    // The fake keeps returning its previous two samples; one current launch
    // cannot own both, so neither is accepted for this step.
    runtime.launch(module, "run", &[], geometry).unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.gpu_launch_count, 3);
    assert_eq!(stats.command_submit_count, 2);
    assert_eq!(stats.blocking_wait_count, 2);
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.untimed_launch_count, 1);
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].entry, "run");
    assert_eq!(stats.entry_gpu[0].launches, 3);
    assert_eq!(stats.entry_gpu[0].timed_launches, 2);
    assert_eq!(stats.entry_gpu[0].gpu_ns, 9_000);
    assert_eq!(stats.entry_gpu[0].gpu_us, 9);
    assert_eq!(stats.gpu_timer_available, Some(true));
    assert_eq!(
        stats.timed_launch_count + stats.untimed_launch_count,
        stats.launch_count
    );
}

#[test]
fn stats_separate_driver_commits_observed_at_write_and_read_boundaries() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc(4).unwrap();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void alpha() {} kernel void zeta() {}".to_vec(),
            vec!["alpha".into(), "zeta".into()],
        ))
        .unwrap();
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);

    runtime.launch(module, "alpha", &[], geometry).unwrap();
    runtime.driver_mut().set_last_step_gpu_times(vec![(0, 11)]);
    runtime.driver_mut().sync().unwrap();
    let first_commit = runtime.driver_mut().counters();

    runtime.write(buffer.clone(), 0, &[1, 2, 3, 4]).unwrap();
    let launch_ids_retired_at_write = runtime.pending.is_empty();
    let after_write = runtime.driver_mut().counters();

    runtime.launch(module, "zeta", &[], geometry).unwrap();
    runtime.driver_mut().set_last_step_gpu_times(vec![(0, 7)]);
    runtime.driver_mut().sync().unwrap();
    let second_commit = runtime.driver_mut().counters();
    let bytes = runtime.read(buffer, 0, 4).unwrap();
    let launch_ids_retired_at_read = runtime.pending.is_empty();
    let after_read = runtime.driver_mut().counters();

    let stats = runtime.stats();
    assert_eq!(bytes, [1, 2, 3, 4]);
    assert_eq!(stats.gpu_launch_count, 2);
    assert_eq!(
        stats
            .entry_gpu
            .iter()
            .map(|row| (row.entry.as_str(), row.launches, row.gpu_us))
            .collect::<Vec<_>>(),
        [("alpha", 1, 11), ("zeta", 1, 7)]
    );
    assert_eq!(stats.command_submit_count, 2);
    assert_eq!(stats.blocking_wait_count, 2);
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.untimed_launch_count, 0);
    assert!(launch_ids_retired_at_write);
    assert!(launch_ids_retired_at_read);
    assert_eq!(
        (first_commit.command_submits, first_commit.blocking_waits),
        (1, 1)
    );
    assert_eq!(
        (after_write.command_submits, after_write.blocking_waits),
        (1, 1)
    );
    assert_eq!(
        (second_commit.command_submits, second_commit.blocking_waits),
        (2, 2)
    );
    assert_eq!(
        (after_read.command_submits, after_read.blocking_waits),
        (2, 2)
    );
}

#[test]
fn stats_marks_launches_without_device_time() {
    let mut runtime = opened();
    assert_eq!(runtime.stats().gpu_timer_available, None);
    runtime.driver_mut().set_gpu_timer_available(Some(false));
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].entry, "run");
    assert_eq!(stats.entry_gpu[0].launches, 1);
    assert_eq!(stats.entry_gpu[0].timed_launches, 0);
    assert_eq!(stats.entry_gpu[0].gpu_ns, 0);
    assert_eq!(stats.entry_gpu[0].gpu_us, 0);
    assert_eq!(stats.timed_launch_count, 0);
    assert_eq!(stats.untimed_launch_count, 1);
    assert_eq!(stats.gpu_timer_available, Some(false));
    assert_eq!(stats.gpu_sample_launch_capacity, Some(1_024));
    assert_eq!(
        stats.timed_launch_count + stats.untimed_launch_count,
        stats.launch_count
    );
}

#[test]
fn stats_tracks_untimed_entries_and_suffix_launches_separately() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void alpha() {} kernel void tail() {}".to_vec(),
            vec!["alpha".into(), "tail".into()],
        ))
        .unwrap();
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);

    // Only the first 2 launches produce timing samples; the 3rd `alpha` launch
    // and both `tail` launches exceed the sample prefix and remain untimed.
    runtime
        .driver_mut()
        .set_last_step_gpu_times(vec![(0, 6), (6, 4)]);
    runtime.launch(module, "alpha", &[], geometry).unwrap();
    runtime.launch(module, "alpha", &[], geometry).unwrap();
    runtime.launch(module, "alpha", &[], geometry).unwrap();
    runtime.launch(module, "tail", &[], geometry).unwrap();
    runtime.launch(module, "tail", &[], geometry).unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.launch_count, 5);
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.untimed_launch_count, 3);
    assert_eq!(
        stats
            .entry_gpu
            .iter()
            .map(|row| (
                row.entry.as_str(),
                row.launches,
                row.timed_launches,
                row.gpu_ns,
                row.gpu_us,
            ))
            .collect::<Vec<_>>(),
        [("alpha", 3, 2, 10_000, 10), ("tail", 2, 0, 0, 0)]
    );
}

#[test]
fn same_entry_batch_retains_prefix_and_failed_attempt_ids() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    let shares = [
        ShareLaunch {
            range: [0; 8],
            grid: [1, 1, 1],
        },
        ShareLaunch {
            range: [1; 8],
            grid: [0, 1, 1],
        },
        ShareLaunch {
            range: [2; 8],
            grid: [1, 1, 1],
        },
    ];
    let mut encoded = Vec::new();
    let error = runtime
        .launch_same_entry(module, "run", &[], 0, [1, 1, 1], &shares, &mut encoded)
        .unwrap_err();
    assert_eq!(encoded, [LaunchId::new(1)]);
    assert_eq!(error.launch_ids, [LaunchId::new(2)]);
    runtime.driver_mut().set_last_step_gpu_times(vec![(0, 7)]);
    runtime.sync().unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.gpu_launch_count, 1);
    assert_eq!(stats.timed_launch_count, 1);
    assert_eq!(stats.entry_gpu[0].launches, 1);
    assert_eq!(stats.entry_gpu[0].gpu_us, 7);
    runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(runtime.next_launch, 4);
}

#[test]
fn same_entry_batch_preserves_partial_id_exhaustion() {
    let mut runtime = opened();
    runtime.next_launch = u64::MAX - 1;
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    let shares = [ShareLaunch {
        range: [0; 8],
        grid: [1, 1, 1],
    }; 2];
    let mut encoded = Vec::new();
    let error = runtime
        .launch_same_entry(module, "run", &[], 0, [1, 1, 1], &shares, &mut encoded)
        .unwrap_err();
    assert_eq!(encoded, [LaunchId::new(u64::MAX - 1)]);
    assert!(error.launch_ids.is_empty());
    assert_eq!(runtime.next_launch, u64::MAX);
}

#[test]
fn blocking_wait_ns_accessor_sees_a_wait_made_inside_a_launch_before_any_flush() {
    let mut runtime = opened();
    runtime
        .driver_mut()
        .set_launch_wait(std::time::Duration::from_millis(2));
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    assert_eq!(runtime.blocking_wait_ns(), 0);
    runtime
        .launch(
            module,
            "run",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    // A launch does not flush the cached stats, yet the accessor already
    // carries the wait the driver made inside it.
    assert!(runtime.blocking_wait_ns() >= 2_000_000);
}

#[test]
fn a_released_buffer_is_reused_without_a_driver_call_and_reads_as_zeros() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer.clone(), 0, &[1, 2, 3, 4]).unwrap();
    runtime.release(buffer).unwrap();

    let reused = runtime.alloc(16).unwrap();
    let stats = runtime.stats();
    assert_eq!(
        stats.buffer_alloc_count, 1,
        "the reuse allocates nothing at the driver"
    );
    assert_eq!(
        stats.buffer_release_count, 0,
        "parking a released buffer frees nothing at the driver"
    );
    assert_eq!(stats.buffer_pool_hits, 1);
    assert_eq!(stats.buffer_pool_buffers, 0);
    assert_eq!(stats.live_buffers, 1);
    // The pool's zero law: a reused allocation reads exactly like a fresh
    // one, so a fault-truncated kernel output still reads zeros past the
    // last written lane.
    assert_eq!(runtime.read(reused, 0, 4).unwrap(), [0, 0, 0, 0]);
}

#[test]
fn a_release_makes_no_clear_call_and_the_take_clears() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer.clone(), 0, &[1, 2, 3, 4]).unwrap();
    assert_eq!(runtime.driver_mut().counters().clears, 0);
    runtime.release(buffer).unwrap();
    assert_eq!(
        runtime.driver_mut().counters().clears,
        0,
        "release parks the buffer dirty without clearing it"
    );
    // The take pays the deferred clear, so the reuse still reads exactly
    // like a fresh allocation.
    let reused = runtime.alloc(16).unwrap();
    assert_eq!(runtime.driver_mut().counters().clears, 1);
    assert_eq!(runtime.read(reused, 0, 4).unwrap(), [0, 0, 0, 0]);
}

#[test]
fn alloc_zeroed_on_a_fresh_buffer_makes_zero_clears() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc_zeroed(16).unwrap();
    assert_eq!(
        runtime.driver_mut().counters().clears,
        0,
        "a fresh allocation reads zeros already"
    );
    assert_eq!(runtime.read(buffer, 0, 4).unwrap(), [0, 0, 0, 0]);
}

#[test]
fn alloc_zeroed_on_a_clean_reuse_makes_zero_clears() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc_zeroed(16).unwrap();
    // The runtime never dirtied the buffer, so its release parks it clean.
    runtime.release(buffer).unwrap();
    let reused = runtime.alloc_zeroed(16).unwrap();
    assert_eq!(runtime.stats().buffer_pool_hits, 1);
    assert_eq!(
        runtime.driver_mut().counters().clears,
        0,
        "a clean reuse needs no clear, on the host or on the device"
    );
    assert_eq!(runtime.read(reused, 0, 4).unwrap(), [0, 0, 0, 0]);
}

#[test]
fn alloc_zeroed_on_a_dirty_reuse_makes_exactly_one_clear() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer.clone(), 0, &[1, 2, 3, 4]).unwrap();
    runtime.release(buffer).unwrap();
    assert_eq!(runtime.driver_mut().counters().clears, 0);
    let reused = runtime.alloc_zeroed(16).unwrap();
    assert_eq!(
        runtime.driver_mut().counters().clears,
        1,
        "the dirty reuse is cleared exactly once, on the device"
    );
    assert_eq!(runtime.read(reused, 0, 4).unwrap(), [0, 0, 0, 0]);
}

#[test]
fn evicting_a_dirty_parked_buffer_makes_no_clear_call() {
    let mut runtime = opened_with_budget(64);
    let parked = runtime.alloc(16).unwrap();
    runtime.write(parked.clone(), 0, &[1, 2, 3, 4]).unwrap();
    runtime.release(parked).unwrap();
    assert_eq!(runtime.driver_mut().counters().clears, 0);
    // The 64-byte demand cannot fit beside the parked 16 bytes: the
    // eviction frees the parked buffer for real, with no clear on the way
    // out, clean or dirty.
    runtime.alloc(64).unwrap();
    let counters = runtime.driver_mut().counters();
    assert_eq!(counters.clears, 0);
    assert_eq!(counters.buffer_releases, 1);
}

#[test]
fn a_failed_clear_on_take_frees_the_buffer_and_returns_the_error() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer.clone(), 0, &[1, 2, 3, 4]).unwrap();
    runtime.release(buffer).unwrap();
    runtime.driver_mut().set_fail_clears(true);
    let error = runtime.alloc(16).unwrap_err();
    let counters = runtime.driver_mut().counters();
    assert_eq!(
        counters.buffer_releases, 1,
        "the failed take freed the buffer for real"
    );
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(
        error.arg("release_error"),
        None,
        "the free succeeded, so the clear's error carries nothing"
    );
    // The pool no longer holds the buffer, and nothing leaked into the
    // live set: a fresh allocation of the same length works.
    assert_eq!(runtime.stats().buffer_pool_buffers, 0);
    let fresh = runtime.alloc(16).unwrap();
    assert_eq!(runtime.stats().buffer_alloc_count, 2);
    assert_eq!(runtime.read(fresh, 0, 4).unwrap(), [0, 0, 0, 0]);
}

#[test]
fn a_launch_bound_buffer_parks_dirty_without_a_host_write() {
    let mut runtime = opened_with_budget(64);
    let source = ModuleSource::new(b"kernel void run() {}".to_vec(), vec!["run".into()]);
    let module = runtime.compile(&source).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    runtime
        .launch(
            module,
            "run",
            &[Arg::Buffer {
                id: buffer.id,
                offset_bytes: 0,
                span_bytes: 16,
            }],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    runtime.release(buffer).unwrap();
    // No host write ever touched the buffer, but a kernel may write the
    // buffers it is bound to: the take must still clear it.
    let reused = runtime.alloc(16).unwrap();
    assert_eq!(runtime.driver_mut().counters().clears, 1);
    assert_eq!(runtime.read(reused, 0, 4).unwrap(), [0, 0, 0, 0]);
}

#[test]
fn a_released_buffer_is_not_reused_for_another_length() {
    let mut runtime = opened_with_budget(128);
    let buffer = runtime.alloc(16).unwrap();
    runtime.release(buffer).unwrap();
    let other = runtime.alloc(32).unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.buffer_alloc_count, 2);
    assert_eq!(stats.buffer_pool_hits, 0);
    assert_eq!(
        stats.buffer_pool_buffers, 1,
        "the 16-byte buffer stays parked"
    );
    runtime.release(other).unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.buffer_pool_bytes, 48);
    assert_eq!(stats.allocated_bytes, 0, "parked bytes back no live buffer");
}

#[test]
fn budget_pressure_evicts_parked_buffers_through_real_releases() {
    let mut runtime = opened_with_budget(64);
    let parked = runtime.alloc(16).unwrap();
    runtime.release(parked).unwrap();
    // Live bytes are zero, but the parked 16 bytes still hold the budget:
    // a 64-byte allocation evicts the parked buffer for real first.
    let buffer = runtime.alloc(64).unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.buffer_alloc_count, 2);
    assert_eq!(
        stats.buffer_release_count, 1,
        "the eviction is a real release"
    );
    assert_eq!(stats.buffer_pool_buffers, 0);
    assert_eq!(stats.allocated_bytes, 64);
    runtime.release(buffer).unwrap();
}

#[test]
fn an_allocation_that_cannot_fit_after_eviction_fails_closed_and_leaves_the_runtime_usable() {
    let mut runtime = opened_with_budget(64);
    let parked = runtime.alloc(32).unwrap();
    runtime.release(parked).unwrap();
    let error = runtime.alloc(128).unwrap_err();
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
    // The pool was drained by the failed attempt: the next allocation is an
    // ordinary driver allocation again.
    let buffer = runtime.alloc(8).unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.buffer_pool_buffers, 0);
    assert_eq!(stats.buffer_release_count, 1);
    assert_eq!(stats.buffer_alloc_count, 2);
    runtime.release(buffer).unwrap();
}

/// A Metal not-yet refusal names the gap in its code, but the runtime still
/// maps it to a fatal `E_INTERNAL` like a permanent limit: making it
/// recoverable is a separate decision.
#[test]
fn a_not_yet_driver_refusal_is_named_but_the_session_still_dies() {
    let gap = MetalError::not_yet("mapped regions are unavailable");
    let impossible = MetalError::new(crate::E_METAL_UNSUPPORTED, "a language rule", false);
    assert!(gap.code.ends_with("_not_yet"), "{}", gap.code);
    assert!(
        !impossible.code.ends_with("_not_yet"),
        "{}",
        impossible.code
    );
    assert_ne!(gap.code, impossible.code);
    let gap_host = MetalRuntime::<FakeMetalDriver>::host_error(gap.clone());
    let impossible_host = MetalRuntime::<FakeMetalDriver>::host_error(impossible.clone());
    assert_eq!(gap_host.code, "E_INTERNAL");
    assert_eq!(impossible_host.code, "E_INTERNAL");
    assert!(!gap_host.is_recoverable());
    assert_eq!(
        gap_host.is_recoverable(),
        impossible_host.is_recoverable(),
        "host_error is unchanged for both spellings"
    );
    assert_eq!(
        MetalError::not_yet("again").code,
        crate::E_METAL_UNSUPPORTED_NOT_YET
    );
}

#[test]
fn clear_range_zeroes_its_range_leaves_neighbours_and_moves_no_host_bytes() {
    let mut runtime = opened_with_budget(64);
    let buffer = runtime.alloc(16).expect("buffer");
    runtime
        .write(buffer.clone(), 0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        .expect("write");
    runtime.clear_range(buffer.clone(), 2, 4).expect("clear");
    assert_eq!(
        runtime.read(buffer.clone(), 0, 10).expect("read"),
        vec![1, 2, 0, 0, 0, 0, 7, 8, 9, 10]
    );
    assert_eq!(
        runtime.stats().host_to_device_bytes,
        10,
        "a clear moves no host bytes"
    );
    let error = runtime
        .clear_range(buffer.clone(), 8, 16)
        .expect_err("out of range");
    assert_eq!(error.code, "E_INVALID_ARGS");
    assert_eq!(runtime.stats().host_to_device_bytes, 10);
}

#[test]
fn clear_range_after_an_encoded_launch_reads_back_zero() {
    let mut runtime = opened_with_budget(1 << 20);
    let module = runtime
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .expect("module");
    let buffer = runtime.alloc(16).expect("buffer");
    runtime.write(buffer.clone(), 0, &[9; 16]).expect("write");
    runtime
        .launch(
            module,
            "run",
            &[
                Arg::Buffer {
                    id: buffer.id,
                    offset_bytes: 0,
                    span_bytes: 16,
                },
                Arg::Bytes(&[1, 2, 3]),
            ],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("launch encodes");
    runtime.clear_range(buffer.clone(), 4, 8).expect("clear");
    assert_eq!(
        runtime.read(buffer.clone(), 0, 16).expect("read"),
        vec![9, 9, 9, 9, 0, 0, 0, 0, 0, 0, 0, 0, 9, 9, 9, 9],
        "the clear zeroes [4, 12) and leaves the neighbours intact"
    );
}

#[test]
fn session_trace_reports_metal_adapter_readback_and_sync_separately() {
    use radix_device_core::session::DeviceSession;

    let runtime = MetalRuntime::new(FakeMetalDriver::with_devices(vec![fake_device_info()]));
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(runtime));
    let mut session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Class(DeviceClass::Backend(DeviceBackend::Metal)),
        MemoryBudget::new(1024),
    )
    .unwrap();
    let module = session
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    let buffer = session.alloc(16).unwrap();
    session.write(buffer, 0, &[3, 1, 4, 1]).unwrap();
    session.set_trace(true);
    let args = [Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    }];
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);
    session.launch(module, "run", &args, geometry).unwrap();
    assert_eq!(session.read(buffer, 0, 4).unwrap(), [3, 1, 4, 1]);
    session.launch(module, "run", &args, geometry).unwrap();
    session.sync().unwrap();
    let events = session.take_trace();
    assert_eq!(
        events.iter().map(|e| e.operation).collect::<Vec<_>>(),
        ["launch", "read", "launch", "sync"]
    );
    assert!(events[1]
        .detail
        .contains(&format!("buffer={}", buffer.id())));
    assert_eq!(events[1].downloaded_bytes, 4);
    assert_eq!(events[1].waits, 1);
    assert_eq!(events[3].waits, 1);
    assert_eq!(events[3].downloaded_bytes, 0);
}
