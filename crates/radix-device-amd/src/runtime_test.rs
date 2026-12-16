use super::*;
use crate::fake::{FakeAmdDriver, stand_in_code_object};
use radix_device_core::error::{
    E_DEVICE_INVALID_HANDLE, E_DEVICE_NONE_ADMITTED, E_DEVICE_OUT_OF_MEMORY, E_INVALID_ARGS,
};
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevicePartitionId,
};
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::session::DeviceSession;

const UUID: &str = "0badc0de-1111-2222-3333-444455556666";
const PCI: &str = "0000:c1:00.0";

/// Three buffers and one runtime extent, as the emitter writes them.
fn image() -> Vec<u8> {
    stand_in_code_object(&[("elementwise_add", &[8, 8, 8, 4])])
}

/// One buffer parameter, as a scalar-argument upload binds it.
fn scalar_image() -> Vec<u8> {
    stand_in_code_object(&[("scale", &[8])])
}

fn info() -> AmdDeviceInfo {
    AmdDeviceInfo {
        ordinal: 0,
        name: "AMD Instinct MI300X".into(),
        uuid: UUID.into(),
        pci_bus_id: PCI.into(),
        gcn_arch: "gfx942".into(),
        total_bytes: 12_000_000_000,
        compute_units: 304,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 65_536,
        shared_memory_max_bytes: 65_536,
        warp_size: 64,
        integrated: false,
        driver_version: 60_443_484,
        degraded: None,
    }
}

fn module_source() -> ModuleSource {
    ModuleSource::new(image(), vec!["elementwise_add".into()])
}

fn scalar_source() -> ModuleSource {
    ModuleSource::new(scalar_image(), vec!["scale".into()])
}

fn session_over(driver: FakeAmdDriver, budget: u64) -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(driver)));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(budget),
    )
    .unwrap()
}

fn session(budget: u64) -> DeviceSession {
    session_over(FakeAmdDriver::with_devices(vec![info()]), budget)
}

fn partition_for(runtime: &mut AmdRuntime<FakeAmdDriver>, id: u64, budget: u64) -> VirtualDevice {
    let snapshot = runtime.discover().unwrap();
    let entry = snapshot.devices().values().next().unwrap();
    VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(id),
        AMD_CLASS,
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(budget),
        SafePhysicalLimit::new(budget),
    )
    .unwrap()
}

fn opened(budget: u64) -> AmdRuntime<FakeAmdDriver> {
    opened_over(FakeAmdDriver::with_devices(vec![info()]), 1, budget)
}

#[test]
fn counter_accessors_match_stats_without_changing_step_history() {
    let mut runtime = opened(1 << 20);
    let module = runtime.compile(&scalar_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();

    for _ in 0..8 {
        runtime
            .launch(module, "scale", &[buffer_arg(&buffer, 16)], geometry())
            .unwrap();
        runtime.sync().unwrap();
    }

    assert_eq!(runtime.gpu_steps.len(), 8);
    let history_ptr = runtime.gpu_steps.as_ptr();
    let history_capacity = runtime.gpu_steps.capacity();
    let stats = runtime.stats();
    assert_eq!(runtime.command_submit_count(), stats.command_submit_count);
    assert_eq!(runtime.blocking_wait_ns(), stats.blocking_wait_ns);
    assert_eq!(runtime.gpu_steps.len(), 8);
    assert_eq!(runtime.gpu_steps.as_ptr(), history_ptr);
    assert_eq!(runtime.gpu_steps.capacity(), history_capacity);
}

#[test]
fn private_window_launch_validates_local_extent_and_forwards_to_amd() {
    use radix_device_core::runtime::{BufferWindow, LaunchWindow};

    const LANE_RANGE: [u8; 8] = [4, 0, 0, 0, 8, 0, 0, 0];
    const ORIGIN: [u8; 8] = [1, 0, 0, 0, 0, 0, 0, 0];
    let mut runtime = opened(1 << 20);
    let module = runtime
        .compile(&ModuleSource::new(
            stand_in_code_object(&[("run", &[8, 8, 8])]),
            vec!["run".to_owned()],
        ))
        .expect("window module");
    let buffer = runtime.alloc(64).expect("backing buffer");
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
    assert!(
        runtime
            .launch_windowed(
                module,
                "run",
                &args,
                LaunchGeometry::new([1, 1, 1], [4, 1, 1]),
                &window,
            )
            .is_err()
    );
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
        .expect("validated AMD window launch");
    assert_eq!(launch, LaunchId::new(1));
    runtime.sync().expect("retire AMD launch");
    assert_eq!(runtime.stats().gpu_launch_count, 1);
}

fn opened_over(driver: FakeAmdDriver, partition_id: u64, budget: u64) -> AmdRuntime<FakeAmdDriver> {
    let mut runtime = AmdRuntime::new(driver);
    let partition = partition_for(&mut runtime, partition_id, budget);
    runtime.open_partition(&partition).unwrap();
    runtime
}

fn buffer_arg(handle: &DeviceHandle, span: u64) -> Arg<'static> {
    Arg::Buffer {
        id: handle.id,
        offset_bytes: 0,
        span_bytes: span,
    }
}

fn geometry() -> LaunchGeometry {
    LaunchGeometry::new([1, 1, 1], [4, 1, 1])
}

#[test]
fn the_registry_admits_a_probed_device_under_its_pci_bus_id() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        vec![info()],
    ))));
    let opened = registry
        .open(
            DeviceSelection::Class(AMD_CLASS),
            BudgetRequest::Declared(1 << 20),
        )
        .unwrap();
    let entry = opened.snapshot.devices().values().next().unwrap();

    assert_eq!(entry.health, DeviceHealth::Healthy);
    assert_eq!(
        entry.identity,
        PhysicalDeviceId::amd(PCI, Some(UUID.to_owned()))
    );
    assert_eq!(entry.memory.api_total_bytes, 12_000_000_000);
    // The gfx IP version of gfx942 stands in for a compute capability.
    assert_eq!(entry.capabilities.compute_capability.major, 9);
    assert_eq!(entry.capabilities.compute_capability.minor, 4);
    assert_eq!(entry.capabilities.sm_count, 304);
    assert_eq!(entry.capabilities.max_threads_per_workgroup, 1024);
    assert_eq!(
        entry.capabilities.collective_width, 64,
        "the wavefront width is the device's, not 32"
    );
    assert_eq!(
        entry.probe_provenance.tool_versions,
        "HIP runtime 6.4.43484"
    );
}

#[test]
fn a_device_that_could_not_be_probed_is_refused_not_described_with_zeros() {
    let mut degraded = info();
    degraded.degraded = Some("total memory could not be probed".into());
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        vec![degraded],
    ))));
    let error = registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(1 << 20))
        .err()
        .expect("a degraded device never admits");
    assert_eq!(error.code, E_DEVICE_NONE_ADMITTED);
    assert!(error.has_arg("degraded_reason", "total memory could not be probed"));
}

#[test]
fn a_machine_with_no_driver_fails_closed_at_discovery() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        vec![],
    ))));
    let error = registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(1 << 20))
        .err()
        .expect("no device admits");
    assert_eq!(error.code, E_DEVICE_NONE_ADMITTED);
    assert!(error.has_arg("discovery_failed_class", "amd"));
}

#[test]
fn a_partition_must_name_a_device_this_runtime_discovered() {
    let mut runtime = AmdRuntime::new(FakeAmdDriver::with_devices(vec![info()]));
    let partition = partition_for(&mut runtime, 1, 64);
    let stranger = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(2),
        AMD_CLASS,
        DeviceBinding::Physical(PhysicalDeviceId::amd("0000:ff:00.0", None)),
        *partition.capabilities(),
        MemoryBudget::new(64),
        SafePhysicalLimit::new(64),
    )
    .unwrap();
    let error = runtime.open_partition(&stranger).unwrap_err();
    assert_eq!(error.code, E_INVALID_ARGS);

    runtime.open_partition(&partition).unwrap();
    let again = runtime.open_partition(&partition).unwrap_err();
    assert!(again.has_arg("reason", "partition_already_open"));
}

#[test]
fn an_unopened_runtime_refuses_work() {
    let mut runtime = AmdRuntime::new(FakeAmdDriver::with_devices(vec![info()]));
    assert!(runtime.alloc(4).is_err());
    assert!(runtime.compile(&module_source()).is_err());
}

#[test]
fn compile_caches_by_source_and_entries_and_release_evicts() {
    let mut runtime = opened(64);
    let first = runtime.compile(&module_source()).unwrap();
    assert_eq!(runtime.compile(&module_source()).unwrap(), first);
    assert_eq!(runtime.stats().live_modules, 1);

    let handle = runtime
        .handle(first.get(), DeviceHandleKind::Module)
        .unwrap();
    runtime.release(handle).unwrap();
    assert_eq!(runtime.stats().live_modules, 0);
    let again = runtime.compile(&module_source()).unwrap();
    assert_ne!(again, first, "an evicted module is compiled afresh");
}

#[test]
fn module_entry_lists_must_be_nonempty_unique_and_present() {
    let mut runtime = opened(64);
    for entries in [
        vec![],
        vec!["elementwise_add".to_owned(), "elementwise_add".to_owned()],
    ] {
        let error = runtime
            .compile(&ModuleSource::new(image(), entries))
            .unwrap_err();
        assert_eq!(error.code, E_INVALID_ARGS);
    }
    let missing = runtime
        .compile(&ModuleSource::new(image(), vec!["nope".into()]))
        .unwrap_err();
    assert_eq!(missing.code, E_INVALID_ARGS);
    assert!(missing.is_recoverable(), "a refused image changes nothing");
}

#[test]
fn exceeding_the_budget_is_a_recoverable_out_of_memory() {
    let mut runtime = opened(64);
    let first = runtime.alloc(48).unwrap();
    let error = runtime.alloc(32).unwrap_err();
    assert_eq!(error.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(error.is_recoverable());

    runtime.alloc(16).unwrap();
    runtime.release(first).unwrap();
    runtime
        .alloc(48)
        .expect("a release returns its bytes to the budget");
}

#[test]
fn a_device_that_runs_out_before_the_budget_does_is_recoverable_too() {
    let mut runtime = opened_over(
        FakeAmdDriver::with_devices(vec![info()]).with_capacity(8),
        1,
        1024,
    );
    let error = runtime.alloc(16).unwrap_err();
    assert_eq!(error.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(error.has_arg("requested_bytes", "16"));
    runtime.alloc(8).expect("the runtime stays usable");
}

#[test]
fn reads_and_writes_are_range_limited() {
    let mut runtime = opened(64);
    let buffer = runtime.alloc(8).unwrap();
    runtime.write(buffer.clone(), 2, &[1, 2, 3]).unwrap();
    assert_eq!(runtime.read(buffer.clone(), 1, 5).unwrap(), [0, 1, 2, 3, 0]);
    for result in [
        runtime.write(buffer.clone(), 6, &[0; 3]).err(),
        runtime.read(buffer.clone(), 0, 9).err(),
        runtime.read(buffer.clone(), u64::MAX, 2).err(),
    ] {
        assert_eq!(result.unwrap().code, E_INVALID_ARGS);
    }
}

#[test]
fn launch_buffer_arguments_must_fit_the_live_allocation() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(8).unwrap();
    let extent = 1_u32.to_ne_bytes();

    for (index, (offset_bytes, span_bytes)) in [(4, 8), (u64::MAX, 2)].into_iter().enumerate() {
        let arg = Arg::Buffer {
            id: buffer.id,
            offset_bytes,
            span_bytes,
        };
        let error = runtime
            .launch(
                module,
                "elementwise_add",
                &[
                    arg,
                    buffer_arg(&buffer, 8),
                    buffer_arg(&buffer, 8),
                    Arg::Bytes(&extent),
                ],
                geometry(),
            )
            .unwrap_err();
        assert_eq!(error.code, E_INVALID_ARGS);
        assert_eq!(error.launch_ids, [LaunchId::new(index as u64 + 1)]);
    }
    assert_eq!(runtime.driver.launches(), []);
}

#[test]
fn runtime_write_async_is_stream_ordered_and_lands() {
    let mut runtime = opened(1024);
    let module = runtime.compile(&scalar_source()).unwrap();
    let buffer = runtime.alloc(64).unwrap();
    // Buffer ids are runtime-local, so the driver handle the launches bind is
    // resolved through the runtime rather than assumed to equal `buffer.id`.
    let driver_handle = runtime.driver_buffer_id_for_test(&buffer).unwrap();
    let bind = |offset: u64| Arg::Buffer {
        id: buffer.id,
        offset_bytes: offset,
        span_bytes: 8,
    };

    runtime
        .launch(module, "scale", &[bind(0)], geometry())
        .unwrap();
    assert_eq!(
        runtime.stats().blocking_wait_count,
        0,
        "a launch never waits"
    );

    let first = 0x11_u32.to_ne_bytes();
    let second = 0x22_u32.to_ne_bytes();
    runtime.write_async(buffer.clone(), 0, &first).unwrap();
    runtime.write_async(buffer.clone(), 16, &second).unwrap();
    assert_eq!(runtime.stats().host_to_device_bytes, 8);
    assert_eq!(
        runtime.stats().blocking_wait_count,
        0,
        "asynchronous uploads count bytes without retiring work"
    );

    runtime
        .launch(module, "scale", &[bind(16)], geometry())
        .unwrap();
    let launches = runtime.driver.launches();
    assert_eq!(launches.len(), 2);
    assert_eq!(
        launches[0].buffer_bindings,
        [BufferBinding {
            handle: driver_handle,
            offset: 0,
            span: 8,
        }]
    );
    assert_eq!(
        launches[1].buffer_bindings,
        [BufferBinding {
            handle: driver_handle,
            offset: 16,
            span: 8,
        }]
    );

    runtime.sync().unwrap();
    assert_eq!(runtime.stats().blocking_wait_count, 1);
    assert_eq!(runtime.read(buffer.clone(), 0, 4).unwrap(), first);
    assert_eq!(runtime.read(buffer.clone(), 16, 4).unwrap(), second);
    assert_eq!(
        runtime.stats().blocking_wait_count,
        1,
        "reading a retired queue waits for nothing"
    );
}

#[test]
fn async_write_owns_source_bytes_and_counts_only_accepted_transfers() {
    let mut runtime = opened(1024);
    let buffer = runtime.alloc(8).unwrap();
    let mut source = vec![1, 2, 3, 4];

    runtime.write_async(buffer.clone(), 2, &source).unwrap();
    source.fill(9);
    assert_eq!(runtime.stats().host_to_device_bytes, 4);

    assert_eq!(runtime.read(buffer.clone(), 2, 4).unwrap(), [1, 2, 3, 4]);
    assert!(runtime.write_async(buffer, 7, &[5, 6]).is_err());
    assert_eq!(
        runtime.stats().host_to_device_bytes,
        4,
        "a rejected range is not reported as transferred"
    );
}

#[test]
fn async_readback_owns_bytes_and_accounts_at_enqueue_without_waiting() {
    let mut session = session(1024);
    let buffer = session.alloc(8).unwrap();
    session.write_async(buffer, 2, &[3, 4, 5, 6]).unwrap();

    let readback = session.read_async(buffer, 2, 4).unwrap();
    assert_eq!(session.stats().host_to_device_bytes, 4);
    assert_eq!(session.stats().device_to_host_bytes, 4);
    assert_eq!(session.stats().blocking_wait_count, 0);
    assert!(session.read_async(buffer, 7, 2).is_err());
    assert_eq!(
        session.stats().device_to_host_bytes,
        4,
        "a rejected range is not reported as transferred"
    );
    assert_eq!(session.complete_readback(readback).unwrap(), [3, 4, 5, 6]);
    assert_eq!(session.stats().device_to_host_bytes, 4);
}

#[test]
fn a_handle_from_another_partition_is_refused() {
    let mut mine = opened(64);
    let mut theirs = opened_over(FakeAmdDriver::with_devices(vec![info()]), 2, 64);
    let foreign = theirs.alloc(8).unwrap();
    let error = mine.read(foreign, 0, 4).unwrap_err();
    assert_eq!(error.code, E_DEVICE_INVALID_HANDLE);
}

#[test]
fn a_released_buffer_can_never_be_read_or_launched() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    runtime.release(buffer.clone()).unwrap();

    assert_eq!(
        runtime.read(buffer.clone(), 0, 4).unwrap_err().code,
        E_DEVICE_INVALID_HANDLE
    );
    assert_eq!(
        runtime.release(buffer.clone()).unwrap_err().code,
        E_DEVICE_INVALID_HANDLE
    );
    let extent = 4_u32.to_ne_bytes();
    let launch = runtime
        .launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                Arg::Bytes(&extent),
            ],
            geometry(),
        )
        .unwrap_err();
    assert_eq!(launch.code, E_DEVICE_INVALID_HANDLE);
    assert!(launch.is_recoverable());
}

#[test]
fn a_batch_of_launches_costs_one_wait_and_launches_never_wait() {
    let mut session = session(1024);
    let module = session.compile(&module_source()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        Arg::Buffer {
            id: buffer.id(),
            offset_bytes: 0,
            span_bytes: 16,
        },
        Arg::Buffer {
            id: buffer.id(),
            offset_bytes: 0,
            span_bytes: 16,
        },
        Arg::Buffer {
            id: buffer.id(),
            offset_bytes: 0,
            span_bytes: 16,
        },
        Arg::Bytes(&extent),
    ];
    let ids: Vec<_> = (0..3)
        .map(|_| {
            session
                .launch(module, "elementwise_add", &args, geometry())
                .unwrap()
                .get()
        })
        .collect();
    assert_eq!(ids, [1, 2, 3]);
    assert_eq!(session.stats().command_submit_count, 0);
    assert_eq!(session.stats().blocking_wait_count, 0);

    session.read(buffer, 0, 16).unwrap();
    assert_eq!(
        session.stats().command_submit_count,
        1,
        "one wait, three launches"
    );
    assert_eq!(session.stats().blocking_wait_count, 1);

    session.sync().unwrap();
    assert_eq!(
        session.stats().blocking_wait_count,
        1,
        "syncing an idle queue waits for nothing"
    );
}

#[test]
fn an_undeclared_entry_is_a_recoverable_rejection_attributed_to_its_launch() {
    let mut session = session(1024);
    let module = session.compile(&module_source()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let before = session.live_handle_count();

    let error = session
        .launch(module, "injected_missing_entry", &[], geometry())
        .unwrap_err();
    assert_eq!(error.code, E_INVALID_ARGS);
    assert_eq!(error.launch_ids, [LaunchId::new(1)]);
    assert!(error.is_recoverable());
    assert_eq!(
        session.live_handle_count(),
        before,
        "a refused launch leaves the session and its buffers alone"
    );
    session.read(buffer, 0, 4).expect("the session carries on");
}

#[test]
fn an_extent_of_the_wrong_width_is_refused_before_it_reaches_the_driver() {
    let mut runtime = opened(1024);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let wide = 4_u64.to_ne_bytes();
    let error = runtime
        .launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                Arg::Bytes(&wide),
            ],
            geometry(),
        )
        .unwrap_err();
    assert_eq!(error.code, E_INVALID_ARGS);
    assert!(error.has_arg("parameter_width_bytes", "4"));
    assert_eq!(runtime.driver.launches(), []);
}

#[test]
fn launch_geometry_is_validated_against_the_device() {
    let mut runtime = opened(1024);
    let module = runtime.compile(&module_source()).unwrap();
    for geometry in [
        LaunchGeometry::new([0, 1, 1], [1, 1, 1]),
        LaunchGeometry::new([1, 1, 1], [1, 0, 1]),
        LaunchGeometry::new([1, 1, 1], [1024, 2, 1]),
        // The product of three `u32` dimensions overflows `u64` (it wrapped to a small
        // number, or panicked in a debug build).
        LaunchGeometry::new([1, 1, 1], [u32::MAX, u32::MAX, u32::MAX]),
    ] {
        let error = runtime
            .launch(module, "elementwise_add", &[], geometry)
            .unwrap_err();
        assert_eq!(error.code, E_INVALID_ARGS);
        assert_eq!(error.launch_ids.len(), 1);
    }
    assert_eq!(runtime.driver.launches(), []);
}

#[test]
fn a_lost_context_is_fatal_attributed_to_the_queue_and_tears_the_session_down() {
    let fault = AmdError::new(AmdErrorClass::ContextLost, "an illegal memory access");
    let mut session = session_over(
        FakeAmdDriver::with_devices(vec![info()]).with_fault_at_wait(fault),
        1024,
    );
    let module = session.compile(&module_source()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let arg = Arg::Buffer {
        id: buffer.id(),
        offset_bytes: 0,
        span_bytes: 16,
    };
    for _ in 0..2 {
        session
            .launch(
                module,
                "elementwise_add",
                &[arg.clone(), arg.clone(), arg.clone(), Arg::Bytes(&extent)],
                geometry(),
            )
            .unwrap();
    }

    let error = session.read(buffer, 0, 4).unwrap_err();
    assert_eq!(error.code, crate::E_AMD_CONTEXT_LOST);
    assert_eq!(error.launch_ids, [LaunchId::new(1), LaunchId::new(2)]);
    assert!(
        !error.is_recoverable(),
        "the context and every resident buffer are gone"
    );
    assert_eq!(
        session.live_handle_count(),
        0,
        "teardown reaches zero even though the driver can free nothing"
    );
    assert!(session.alloc(4).is_err(), "the session is closed");
}

#[test]
fn after_a_loss_the_runtime_refuses_work_with_the_original_code() {
    let fault = AmdError::new(AmdErrorClass::ContextLost, "an illegal memory access");
    let mut runtime = opened_over(
        FakeAmdDriver::with_devices(vec![info()]).with_fault_at_wait(fault),
        1,
        1024,
    );
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    runtime
        .launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                Arg::Bytes(&extent),
            ],
            geometry(),
        )
        .unwrap();
    assert_eq!(runtime.sync().unwrap_err().code, crate::E_AMD_CONTEXT_LOST);

    for error in [
        runtime.alloc(4).unwrap_err(),
        runtime.compile(&module_source()).unwrap_err(),
        runtime.read(buffer.clone(), 0, 4).unwrap_err(),
        runtime.sync().unwrap_err(),
    ] {
        assert_eq!(error.code, crate::E_AMD_CONTEXT_LOST);
        assert!(error.has_arg("reason", "context_lost_earlier"));
    }
    runtime
        .release(buffer)
        .expect("a release only drops bookkeeping");
    assert_eq!(runtime.stats().live_buffers, 0);
}

#[test]
fn stats_track_live_modules_and_buffers() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let a = runtime.alloc(8).unwrap();
    let _b = runtime.alloc(8).unwrap();
    let stats = runtime.stats();
    assert_eq!((stats.live_modules, stats.live_buffers), (1, 2));
    runtime.release(a).unwrap();
    let handle = runtime
        .handle(module.get(), DeviceHandleKind::Module)
        .unwrap();
    runtime.release(handle).unwrap();
    let stats = runtime.stats();
    assert_eq!((stats.live_modules, stats.live_buffers), (0, 1));
}

#[test]
fn runtime_surfaces_last_step_gpu_times() {
    let mut runtime = opened(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer.clone(), 0, &[1, 2, 3, 4]).unwrap();
    let module = runtime.compile(&module_source()).unwrap();
    let extent = 4_u32.to_ne_bytes();
    runtime
        .launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                Arg::Bytes(&extent),
            ],
            geometry(),
        )
        .unwrap();
    runtime.sync().unwrap();
    runtime.driver.set_last_step_gpu_times(vec![(0, 5), (5, 9)]);

    let stats = runtime.stats();
    assert_eq!(stats.last_encoder_gpu_start_us, vec![0, 5]);
    assert_eq!(stats.last_encoder_gpu_us, vec![5, 9]);
}

#[test]
fn stats_accumulates_per_entry_gpu_time_across_steps() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        Arg::Bytes(&extent),
    ];

    runtime.driver.set_last_step_gpu_times(vec![(0, 5)]);
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime.sync().unwrap();
    runtime.driver.set_last_step_gpu_times(vec![(0, 7)]);
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].entry, "elementwise_add");
    assert_eq!(stats.entry_gpu[0].launches, 2);
    assert_eq!(stats.entry_gpu[0].gpu_us, 12);
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.gpu_steps.len(), 2);
    assert_eq!(stats.gpu_steps[0].gpu_busy_ns, 5_000);
    assert_eq!(stats.gpu_steps[1].gpu_busy_ns, 7_000);
}

#[test]
fn stats_marks_launches_without_device_time() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    runtime
        .launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                Arg::Bytes(&extent),
            ],
            geometry(),
        )
        .unwrap();
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].entry, "elementwise_add");
    assert_eq!(stats.entry_gpu[0].launches, 1);
    assert_eq!(stats.entry_gpu[0].gpu_us, 0);
    assert_eq!(stats.untimed_launch_count, 1);
}

#[test]
fn stats_keeps_partial_event_results_aligned_and_reports_step_idle_time() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        Arg::Bytes(&extent),
    ];
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime
        .driver
        .set_last_step_gpu_timing(crate::driver::GpuStepTiming {
            launches: vec![
                Some(crate::driver::GpuLaunchTiming {
                    start_us: 0,
                    gpu_us: 5,
                    gpu_ns: 5_000,
                }),
                None,
                Some(crate::driver::GpuLaunchTiming {
                    start_us: 11,
                    gpu_us: 9,
                    gpu_ns: 9_000,
                }),
            ],
            wall_ns: Some(20_000),
        });
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.untimed_launch_count, 1);
    assert_eq!(stats.gpu_busy_ns, 14_000);
    assert_eq!(stats.last_encoder_gpu_start_us, vec![0, 0, 11]);
    assert_eq!(stats.last_encoder_gpu_us, vec![5, 0, 9]);
    assert_eq!(stats.gpu_steps.len(), 1);
    assert_eq!(stats.gpu_steps[0].wall_ns, Some(20_000));
    assert_eq!(stats.gpu_steps[0].idle_ns, None);
    assert_eq!(stats.gpu_timer_available, Some(false));
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].launches, 3);
    assert_eq!(stats.entry_gpu[0].gpu_us, 14);
}

#[test]
fn a_short_timing_vector_only_marks_the_missing_launch_untimed() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        Arg::Bytes(&extent),
    ];
    for _ in 0..3 {
        runtime
            .launch(module, "elementwise_add", &args, geometry())
            .unwrap();
    }
    runtime.driver.set_last_step_gpu_times(vec![(0, 5), (5, 9)]);
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.untimed_launch_count, 1);
    assert_eq!(stats.gpu_busy_ns, 14_000);
    assert_eq!(stats.entry_gpu[0].launches, 3);
    assert_eq!(stats.entry_gpu[0].gpu_us, 14);
    assert_eq!(stats.gpu_steps[0].timed_launches, 2);
    assert_eq!(stats.gpu_steps[0].idle_ns, None);
}

#[test]
fn timing_accounting_covers_batches_larger_than_the_old_event_cap() {
    const LAUNCHES: usize = 2_050;
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        Arg::Bytes(&extent),
    ];
    for _ in 0..LAUNCHES {
        runtime
            .launch(module, "elementwise_add", &args, geometry())
            .unwrap();
    }
    let times = (0..LAUNCHES).map(|index| ((index * 3) as u64, 2)).collect();
    runtime.driver.set_last_step_gpu_times(times);
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.timed_launch_count, LAUNCHES as u64);
    assert_eq!(stats.untimed_launch_count, 0);
    assert_eq!(stats.gpu_busy_ns, (LAUNCHES as u64) * 2_000);
    assert_eq!(stats.entry_gpu[0].launches, LAUNCHES as u64);
    assert_eq!(stats.entry_gpu[0].gpu_us, (LAUNCHES as u64) * 2);
    assert_eq!(stats.last_encoder_gpu_us.len(), LAUNCHES);
}

#[test]
fn stats_reports_step_idle_when_every_launch_has_a_duration() {
    let mut runtime = opened(64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        Arg::Bytes(&extent),
    ];
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime
        .driver
        .set_last_step_gpu_timing(crate::driver::GpuStepTiming {
            launches: vec![Some(crate::driver::GpuLaunchTiming {
                start_us: 0,
                gpu_us: 5,
                gpu_ns: 5_000,
            })],
            wall_ns: Some(8_000),
        });
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.gpu_steps.len(), 1);
    assert_eq!(stats.gpu_steps[0].wall_ns, Some(8_000));
    assert_eq!(stats.gpu_steps[0].idle_ns, Some(3_000));
}

#[test]
fn stats_reports_blocking_wait_ns() {
    let mut runtime = opened(64);
    runtime.driver.set_blocking_wait_ns(1234);

    assert_eq!(runtime.stats().blocking_wait_ns, 1234);
}

#[test]
fn stats_counts_launches_bytes_and_peak() {
    let mut runtime = opened(64);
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
    assert_eq!(runtime.read(second.clone(), 0, 4).unwrap(), [1, 2, 3, 4]);
    let stats = runtime.stats();
    assert_eq!(stats.host_to_device_bytes, 4);
    assert_eq!(stats.device_to_host_bytes, 4);

    let module = runtime.compile(&module_source()).unwrap();
    let extent = 4_u32.to_ne_bytes();
    runtime
        .launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&second, 16),
                buffer_arg(&second, 16),
                buffer_arg(&second, 16),
                Arg::Bytes(&extent),
            ],
            geometry(),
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
    assert_eq!(
        stats.blocking_wait_ns, 0,
        "the fake reports no wait wall time until its knob is set"
    );
}

#[test]
fn a_released_buffer_is_reused_without_a_driver_call_and_reads_as_zeros() {
    let mut runtime = opened(256);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer.clone(), 0, &[7; 8]).unwrap();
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
    // A reused buffer returns under a fresh runtime id, but reads as zeros —
    // the pool's clear law — like a fresh allocation.
    assert_ne!(reused.id, 0);
    assert_eq!(runtime.read(reused, 0, 8).unwrap(), vec![0; 8]);
    // A second alloc of another length is an ordinary driver allocation.
    let other = runtime.alloc(32).unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.buffer_alloc_count, 2);
    assert_eq!(stats.buffer_pool_buffers, 0);
    runtime.release(other).unwrap();
}

#[test]
fn amd_budget_pressure_evicts_parked_buffers_through_real_releases() {
    let mut runtime = opened(64);
    let parked = runtime.alloc(16).unwrap();
    runtime.release(parked).unwrap();
    // The parked 16 bytes still hold the budget: a 64-byte allocation evicts
    // the parked buffer for real first.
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
    // An allocation that cannot fit even with an empty pool still fails
    // closed, recoverably, and the runtime keeps working.
    let error = runtime.alloc(128).unwrap_err();
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
    let after = runtime.alloc(8).unwrap();
    assert_eq!(runtime.stats().buffer_alloc_count, 3);
    runtime.release(after).unwrap();
}

fn admit(
    devices: Vec<AmdDeviceInfo>,
) -> Result<radix_device_core::registry::OpenedDevice, radix_device_core::HostError> {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(AmdRuntime::new(FakeAmdDriver::with_devices(
        devices,
    ))));
    registry.open(DeviceSelection::Auto, BudgetRequest::Declared(1 << 20))
}

/// The wavefront width is read from the device and carried to admission: an
/// RDNA part reports 32, a CDNA part 64, and nothing in the runtime picks one.
#[test]
fn the_collective_width_is_whatever_the_device_reports() {
    for (arch, lanes, major) in [("gfx942", 64, 9), ("gfx90a", 64, 9), ("gfx1100", 32, 11)] {
        let mut device = info();
        device.gcn_arch = arch.into();
        device.warp_size = lanes;
        let opened = admit(vec![device]).unwrap();
        let entry = opened.snapshot.devices().values().next().unwrap();
        assert_eq!(entry.capabilities.collective_width, lanes, "{arch}");
        assert_eq!(entry.capabilities.compute_capability.major, major, "{arch}");
    }
}

#[test]
fn a_device_without_a_pci_id_or_a_parsable_architecture_is_degraded_not_described() {
    let mut no_pci = info();
    no_pci.pci_bus_id = String::new();
    no_pci.degraded = Some("PCI bus id could not be probed".into());
    let error = admit(vec![no_pci]).err().unwrap();
    assert_eq!(error.code, E_DEVICE_NONE_ADMITTED);
    assert!(error.has_arg("degraded_reason", "PCI bus id could not be probed"));

    let mut odd_arch = info();
    odd_arch.gcn_arch = "gfx9-generic".into();
    let error = admit(vec![odd_arch]).err().unwrap();
    assert_eq!(error.code, E_DEVICE_NONE_ADMITTED);
    assert!(
        error.has_arg(
            "degraded_reason",
            "gfx architecture `gfx9-generic` is not recognised"
        ),
        "{error:?}"
    );
}

/// Identity is the PCI bus id: two devices with different ids are two
/// devices, a replaced device at the same ordinal is a new identity, and the
/// UUID only corroborates.
#[test]
fn devices_are_told_apart_by_pci_bus_id() {
    let mut second = info();
    second.ordinal = 1;
    second.pci_bus_id = "0000:c2:00.0".into();
    second.uuid = String::new();
    let opened = admit(vec![info(), second]).unwrap();
    let identities: Vec<_> = opened
        .snapshot
        .devices()
        .values()
        .map(|entry| entry.identity.clone())
        .collect();
    assert_eq!(identities.len(), 2);
    assert!(identities.contains(&PhysicalDeviceId::amd(PCI, Some(UUID.to_owned()))));
    assert!(identities.contains(&PhysicalDeviceId::amd("0000:c2:00.0", None)));
}

/// A not-yet driver refusal names the gap in its class and code, and the
/// runtime still treats it as recoverable like an impossible refusal: only
/// the spelling differs.
#[test]
fn a_not_yet_driver_refusal_is_a_recoverable_gap_with_its_own_code() {
    use radix_device_core::error::{E_DEVICE_UNSUPPORTED, E_DEVICE_UNSUPPORTED_NOT_YET};
    let gap = AmdError::not_yet("asynchronous readback is not implemented");
    let impossible = AmdError::new(AmdErrorClass::Unsupported, "a language rule forbids it");
    assert_eq!(gap.class, AmdErrorClass::UnsupportedNotYet);
    assert_eq!(impossible.class, AmdErrorClass::Unsupported);
    assert!(gap.code().ends_with("_not_yet"), "{}", gap.code());
    assert!(
        !impossible.code().ends_with("_not_yet"),
        "{}",
        impossible.code()
    );
    assert_ne!(gap.code(), impossible.code());
    let gap_host = AmdRuntime::<FakeAmdDriver>::host_error(&gap);
    let impossible_host = AmdRuntime::<FakeAmdDriver>::host_error(&impossible);
    assert_eq!(gap_host.code, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(impossible_host.code, E_DEVICE_UNSUPPORTED);
    assert!(gap_host.is_recoverable());
    assert_eq!(
        gap_host.is_recoverable(),
        impossible_host.is_recoverable(),
        "a gap and a permanent limit leave the session equally intact"
    );
}

/// The offload-bundle refusal is a gap: a code object inside the bundle would
/// load, so the caller sees the not-yet spelling, not a malformed image.
#[test]
fn an_offload_bundle_reaches_the_caller_as_a_gap() {
    let error = AmdError::not_yet(
        "the image is a clang offload bundle; supply the device code object itself",
    );
    assert!(error.code().ends_with("_not_yet"));
    assert_eq!(
        AmdRuntime::<FakeAmdDriver>::host_error(&error).code,
        radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
    );
}

#[test]
fn pointer_backed_inline_arguments_upload_before_amd_launch() {
    use crate::fake::FakeTransferOp;
    let mut runtime = opened(1 << 20);
    let module = runtime
        .compile(&ModuleSource::new(
            crate::codeobject::tests::FIXTURE,
            vec!["scale".into()],
        ))
        .unwrap();
    let output = runtime.alloc(16).unwrap();
    let input = [7u8; 16];
    let n = 4u32.to_ne_bytes();
    let extent = 4u64.to_ne_bytes();
    runtime
        .launch(
            module,
            "scale",
            &[
                buffer_arg(&output, 16),
                Arg::Bytes(&input),
                Arg::Bytes(&n),
                Arg::Bytes(&extent),
            ],
            geometry(),
        )
        .unwrap();
    let launch = &runtime.driver.launches()[0];
    assert_eq!(launch.buffer_bindings.len(), 2);
    let uploaded = launch.buffer_bindings[1];
    assert_eq!(uploaded.span, 16);
    assert_eq!(
        runtime.driver.transfer_ops(),
        &[
            FakeTransferOp::Write {
                buffer: uploaded.handle,
                offset: 0,
                len: 16
            },
            FakeTransferOp::Launch {
                entry: "scale".into()
            },
        ]
    );
    assert_eq!(runtime.stats().host_to_device_bytes, 16);
    // A zero-length pointer block is refused, without a launch or leaked live buffer.
    assert!(
        runtime
            .launch(
                module,
                "scale",
                &[
                    buffer_arg(&output, 16),
                    Arg::Bytes(&[]),
                    Arg::Bytes(&n),
                    Arg::Bytes(&extent),
                ],
                geometry()
            )
            .is_err()
    );
    assert_eq!(runtime.driver.launches().len(), 1);
    assert_eq!(runtime.allocated_bytes, 16);
}
