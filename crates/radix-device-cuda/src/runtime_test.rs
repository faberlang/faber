use super::*;
use crate::fake::FakeCudaDriver;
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

/// Three buffers and one runtime extent, as the emitter writes them.
const PTX: &str = r"
.version 8.7
.target sm_80
.address_size 64
.visible .entry elementwise_add(
	.param .u64 elementwise_add_param_0,
	.param .u64 elementwise_add_param_1,
	.param .u64 elementwise_add_param_2,
	.param .u32 elementwise_add_param_3
)
{
	ret;
}
";

/// One buffer parameter, as a scalar-argument upload binds it.
const SCALAR_PTX: &str = r"
.version 8.7
.target sm_80
.address_size 64
.visible .entry scale(
	.param .u64 scale_param_0
)
{
	ret;
}
";

fn info() -> CudaDeviceInfo {
    CudaDeviceInfo {
        ordinal: 0,
        name: "NVIDIA GeForce RTX 5070".into(),
        uuid: UUID.into(),
        total_bytes: 12_000_000_000,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }
}

fn module_source() -> ModuleSource {
    ModuleSource::new(PTX, vec!["elementwise_add".into()])
}

fn scalar_source() -> ModuleSource {
    ModuleSource::new(SCALAR_PTX, vec!["scale".into()])
}

fn session_over(driver: FakeCudaDriver, budget: u64) -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(driver)));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(budget),
    )
    .unwrap()
}

fn session(budget: u64) -> DeviceSession {
    session_over(FakeCudaDriver::with_devices(vec![info()]), budget)
}

fn partition_for(runtime: &mut CudaRuntime<FakeCudaDriver>, id: u64, budget: u64) -> VirtualDevice {
    let snapshot = runtime.discover().unwrap();
    let entry = snapshot.devices().values().next().unwrap();
    VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(id),
        CUDA_CLASS,
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(budget),
        SafePhysicalLimit::new(budget),
    )
    .unwrap()
}

fn opened(budget: u64) -> CudaRuntime<FakeCudaDriver> {
    opened_over(FakeCudaDriver::with_devices(vec![info()]), 1, budget)
}

#[test]
fn module_compile_timing_times_only_the_driver_load_and_cache_hits_add_nothing() {
    const DELAY_NS: u64 = 5_000_000;
    let driver = FakeCudaDriver::with_devices(vec![info()])
        .with_module_load_delay(std::time::Duration::from_nanos(DELAY_NS));
    let mut runtime = opened_over(driver, 1, 1 << 20);

    runtime.compile(&scalar_source()).unwrap();
    let after_first = runtime.module_compile_timing();
    assert!(
        after_first.driver_module_load_ns >= DELAY_NS,
        "the driver-load window covers the configured delay: {after_first:?}"
    );
    assert_eq!(after_first.library_compile_ns, 0);
    assert_eq!(after_first.pipeline_compile_ns, 0);

    runtime.compile(&scalar_source()).unwrap();
    assert_eq!(runtime.module_compile_timing(), after_first);
}

#[test]
fn counter_accessors_match_stats_without_changing_step_history() {
    let mut runtime = opened(1 << 20);
    runtime.set_gpu_timing(true);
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
fn private_window_launch_validates_local_extent_and_forwards_to_cuda() {
    use radix_device_core::runtime::{BufferWindow, LaunchWindow};

    const PTX_WINDOW: &str = r"
.version 8.7
.target sm_80
.address_size 64
.visible .entry run(
    .param .u64 run_param_0,
    .param .u64 run_param_1,
    .param .u64 run_param_2
)
{
    ret;
}
";
    let mut runtime = opened(1 << 20);
    let module = runtime
        .compile(&ModuleSource::new(PTX_WINDOW, vec!["run".to_owned()]))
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
        .expect("validated CUDA window launch");
    assert_eq!(launch, LaunchId::new(1));
    runtime.sync().expect("retire CUDA launch");
    assert_eq!(runtime.stats().gpu_launch_count, 1);
}

fn opened_over(
    driver: FakeCudaDriver,
    partition_id: u64,
    budget: u64,
) -> CudaRuntime<FakeCudaDriver> {
    let mut runtime = CudaRuntime::new(driver);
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
fn the_registry_admits_a_probed_device_under_its_driver_uuid() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
        vec![info()],
    ))));
    let opened = registry
        .open(
            DeviceSelection::Class(CUDA_CLASS),
            BudgetRequest::Declared(1 << 20),
        )
        .unwrap();
    let entry = opened.snapshot.devices().values().next().unwrap();

    assert_eq!(entry.health, DeviceHealth::Healthy);
    assert_eq!(
        entry.identity,
        PhysicalDeviceId::cuda(format!("GPU-{UUID}"), Some(UUID.to_owned()))
    );
    assert_eq!(entry.memory.api_total_bytes, 12_000_000_000);
    assert_eq!(entry.capabilities.compute_capability.major, 12);
    assert_eq!(entry.capabilities.max_threads_per_workgroup, 1024);
    assert_eq!(entry.capabilities.collective_width, 32);
    assert_eq!(entry.probe_provenance.tool_versions, "CUDA driver API 13.3");
}

#[test]
fn a_device_that_could_not_be_probed_is_refused_not_described_with_zeros() {
    let mut degraded = info();
    degraded.degraded = Some("total memory could not be probed".into());
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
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
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
        vec![],
    ))));
    let error = registry
        .open(DeviceSelection::Auto, BudgetRequest::Declared(1 << 20))
        .err()
        .expect("no device admits");
    assert_eq!(error.code, E_DEVICE_NONE_ADMITTED);
    assert!(error.has_arg("discovery_failed_class", "cuda"));
}

#[test]
fn a_partition_must_name_a_device_this_runtime_discovered() {
    let mut runtime = CudaRuntime::new(FakeCudaDriver::with_devices(vec![info()]));
    let partition = partition_for(&mut runtime, 1, 64);
    let stranger = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(2),
        CUDA_CLASS,
        DeviceBinding::Physical(PhysicalDeviceId::cuda("GPU-someone-else", None)),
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
    let mut runtime = CudaRuntime::new(FakeCudaDriver::with_devices(vec![info()]));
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
            .compile(&ModuleSource::new(PTX, entries))
            .unwrap_err();
        assert_eq!(error.code, E_INVALID_ARGS);
    }
    let missing = runtime
        .compile(&ModuleSource::new(PTX, vec!["nope".into()]))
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
        FakeCudaDriver::with_devices(vec![info()]).with_capacity(8),
        1,
        1024,
    );
    let error = runtime.alloc(16).unwrap_err();
    assert_eq!(error.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(error.has_arg("requested_bytes", "16"));
    runtime.alloc(8).expect("the runtime stays usable");
}

#[test]
fn a_driver_refusal_reports_the_drivers_free_and_total_not_the_budget() {
    let mut runtime = opened_over(
        FakeCudaDriver::with_devices(vec![info()]).with_capacity(100),
        1,
        1024,
    );
    runtime.alloc(60).unwrap();
    let error = runtime.alloc(70).unwrap_err();
    assert_eq!(error.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(error.has_arg("requested_bytes", "70"));
    assert!(error.has_arg("free_bytes", "40"));
    assert!(error.has_arg("total_bytes", "100"));
    assert!(error.has_arg("budget_bytes", "1024"));
    // The driver's own figures are the named facts above; a partition-budget refusal carries
    // neither `free_bytes` nor `total_bytes`.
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
    assert!(runtime.driver.launches().is_empty());
}

#[test]
fn zeroed_allocation_first_launch_avoids_upload_and_clears_reused_memory() {
    let mut runtime = opened(1024);
    let module = runtime.compile(&scalar_source()).unwrap();
    let dirty = runtime.alloc(16).unwrap();
    let driver_buffer = runtime.driver_buffer_id_for_test(&dirty).unwrap();
    runtime.release(dirty).unwrap();
    // Model uninitialized device memory: release normally clears the pool,
    // so poison its backing directly before testing alloc_zeroed's clear.
    runtime.driver.write(driver_buffer, 0, &[7; 16]).unwrap();
    let uploaded_before = runtime.stats().host_to_device_bytes;

    let output = runtime.alloc_zeroed(16).unwrap();
    assert_eq!(runtime.stats().buffer_pool_hits, 1);
    runtime
        .launch(module, "scale", &[buffer_arg(&output, 16)], geometry())
        .unwrap();
    assert_eq!(runtime.stats().host_to_device_bytes, uploaded_before);
    assert_eq!(runtime.driver.launches().len(), 1);
    assert_eq!(runtime.read(output, 0, 16).unwrap(), vec![0; 16]);
}

#[test]
fn zeroed_allocation_first_launch_uploads_only_the_input() {
    let mut runtime = opened(1024);
    let module = runtime.compile(&module_source()).unwrap();
    let input = runtime.alloc(16).unwrap();
    runtime.write(input.clone(), 0, &[5; 16]).unwrap();
    let output = runtime.alloc_zeroed(16).unwrap();
    let extent = 4_u32.to_le_bytes();
    runtime
        .launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&input, 16),
                buffer_arg(&input, 16),
                buffer_arg(&output, 16),
                Arg::Bytes(&extent),
            ],
            geometry(),
        )
        .unwrap();
    assert_eq!(runtime.stats().host_to_device_bytes, 16);
    assert_eq!(runtime.driver.launches().len(), 1);
    assert_eq!(runtime.read(output, 0, 16).unwrap(), vec![0; 16]);
    assert_eq!(runtime.read(input, 0, 16).unwrap(), vec![5; 16]);
}

#[test]
fn launch_argument_scratch_reuses_storage_after_binding_failure() {
    use std::sync::{Arc, Mutex};
    let captured = Arc::new(Mutex::new(Vec::new()));
    let driver =
        FakeCudaDriver::with_devices(vec![info()]).with_launch_bytes(Arc::clone(&captured));
    let mut runtime = opened_over(driver, 1, 1024);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let launch = |runtime: &mut CudaRuntime<FakeCudaDriver>, value: u32| {
        runtime.launch(
            module,
            "elementwise_add",
            &[
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                buffer_arg(&buffer, 16),
                Arg::Bytes(&value.to_le_bytes()),
            ],
            geometry(),
        )
    };
    launch(&mut runtime, 7).unwrap();
    let ptr = runtime.launch_driver_args.as_ptr();
    let capacity = runtime.launch_driver_args.capacity();
    assert!(capacity >= 4);
    assert!(runtime.launch_driver_args.is_empty());
    assert!(
        runtime
            .launch(
                module,
                "elementwise_add",
                &[
                    buffer_arg(&buffer, 16),
                    Arg::Buffer {
                        id: u64::MAX,
                        offset_bytes: 0,
                        span_bytes: 4
                    },
                ],
                geometry()
            )
            .is_err()
    );
    assert_eq!(runtime.launch_driver_args.as_ptr(), ptr);
    assert!(runtime.launch_driver_args.is_empty());
    launch(&mut runtime, 19).unwrap();
    assert_eq!(runtime.launch_driver_args.as_ptr(), ptr);
    assert_eq!(runtime.launch_driver_args.capacity(), capacity);
    let captured = captured.lock().unwrap();
    assert_eq!(captured.len(), 2);
    assert_eq!(captured[0][3], 7u32.to_le_bytes());
    assert_eq!(captured[1][3], 19u32.to_le_bytes());
}

#[test]
fn constants_pointer_uploads_bytes_and_preserves_other_inline_arguments() {
    const IMAGE: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry k(
    .param .u64 k_p0,
    .param .u64 k_p1__radix_constants,
    .param .u32 k_p2,
    .param .u64 k_p3
) { ret; }
";
    let mut runtime = opened(1024);
    let module = runtime
        .compile(&ModuleSource::new(IMAGE, vec!["k".into()]))
        .unwrap();
    let input = runtime.alloc(16).unwrap();
    for bytes in [&[7u8; 24][..], &[9u8; 8][..], &[5u8; 32][..]] {
        runtime
            .launch(
                module,
                "k",
                &[
                    buffer_arg(&input, 16),
                    Arg::Bytes(bytes),
                    Arg::Bytes(&3u32.to_le_bytes()),
                    Arg::Bytes(&42u64.to_le_bytes()),
                ],
                geometry(),
            )
            .unwrap();
        let bindings = &runtime.driver.launches().last().unwrap().buffer_bindings;
        assert_eq!(bindings.len(), 2, "the ordinary u64 stays inline");
        let binding = bindings[1];
        assert_eq!(binding.span, bytes.len() as u64);
        assert_eq!(
            runtime
                .driver
                .read(binding.handle, 0, binding.span)
                .unwrap(),
            bytes
        );
        // Each launch uploads and releases its constants block: only the
        // input buffer stays live between launches.
        assert_eq!(runtime.stats().live_buffers, 1);
    }
    assert_eq!(runtime.driver.launches().len(), 3);
    // The ordinary u32 remains inline and is still subject to signature validation.
    assert!(
        runtime
            .launch(
                module,
                "k",
                &[
                    buffer_arg(&input, 16),
                    Arg::Bytes(&[0; 8]),
                    Arg::Bytes(&[0; 8]),
                    Arg::Bytes(&[0; 8]),
                ],
                geometry()
            )
            .is_err()
    );
    assert_eq!(runtime.driver.launches().len(), 3);
    assert_eq!(
        runtime.stats().live_buffers,
        1,
        "rejected launch releases its block"
    );
    assert!(
        runtime
            .launch(
                module,
                "k",
                &[
                    buffer_arg(&input, 16),
                    Arg::Bytes(&[1; 8]),
                    Arg::Buffer {
                        id: u64::MAX,
                        offset_bytes: 0,
                        span_bytes: 4
                    },
                    Arg::Bytes(&[0; 8]),
                ],
                geometry()
            )
            .is_err()
    );
    assert_eq!(
        runtime.stats().live_buffers,
        1,
        "binding failure releases its block"
    );
}

#[test]
fn interleaving_constants_free_and_constants_entries_refills_the_index_scratch() {
    // One entry carries a pointer-backed constants parameter, the other is
    // plain; alternating launches covers the empty -> filled -> empty
    // transitions of the reused constants-index scratch.
    const IMAGE: &str = r"
.version 8.0
.target sm_80
.address_size 64
.visible .entry k(
    .param .u64 k_p0,
    .param .u64 k_p1__radix_constants,
    .param .u32 k_p2,
    .param .u64 k_p3
) { ret; }
.visible .entry plain(
    .param .u64 plain_p0,
    .param .u32 plain_p1
) { ret; }
";
    let mut runtime = opened(1024);
    let module = runtime
        .compile(&ModuleSource::new(IMAGE, vec!["k".into(), "plain".into()]))
        .unwrap();
    let input = runtime.alloc(16).unwrap();
    for _ in 0..3 {
        runtime
            .launch(
                module,
                "k",
                &[
                    buffer_arg(&input, 16),
                    Arg::Bytes(&[7u8; 24]),
                    Arg::Bytes(&3u32.to_le_bytes()),
                    Arg::Bytes(&42u64.to_le_bytes()),
                ],
                geometry(),
            )
            .unwrap();
        let bindings = &runtime.driver.launches().last().unwrap().buffer_bindings;
        // The input binding plus exactly one constants upload; the u32 and
        // u64 stay inline.
        assert_eq!(bindings.len(), 2);
        assert_eq!(bindings[1].span, 24);
        assert_eq!(
            runtime.driver.read(bindings[1].handle, 0, 24).unwrap(),
            &[7u8; 24]
        );

        runtime
            .launch(
                module,
                "plain",
                &[buffer_arg(&input, 16), Arg::Bytes(&9u32.to_le_bytes())],
                geometry(),
            )
            .unwrap();
        let bindings = &runtime.driver.launches().last().unwrap().buffer_bindings;
        // The constants-free entry uploads nothing: only its buffer binds.
        assert_eq!(bindings.len(), 1);
        assert_eq!(runtime.stats().live_buffers, 1);
    }
    assert_eq!(runtime.driver.launches().len(), 6);
}

#[test]
fn spanned_printed_constants_patch_each_partition_window_and_slab() {
    use radix_device_core::runtime::{
        InlineWord, LaunchSpan, Layout, SlabBinding, SlabSpec, UnitExtent, UnitWrite,
    };
    use radix_device_core::span::SpanningRuntime;
    use std::sync::{Arc, Mutex};

    // Pre-printed PTX matching the `split_constants` constants block ABI
    // (extent u32 at 0, f32 scalar at 4, window [u32; 2] at 8, slab origin
    // [u64; 2] at 16; 32 bytes total). The printer layout itself is checked in
    // `faber-emit-cuda`'s ABI suite.
    const SPLIT_CONSTANTS_PTX: &str = "\
.version 7.8
.target sm_80
.address_size 64
.visible .entry kir_split_constants(
    .param .u64 kir_split_constants_p0,
    .param .align 8 .b8 kir_split_constants_p1_constants[32]
)
.maxntid 8, 1, 1
{
    ret;
}
";
    let entry = "kir_split_constants".to_owned();
    let window = 8usize;
    let origin = 16usize;
    let mut bytes = vec![0u8; 32];
    bytes[..4].copy_from_slice(&8u32.to_le_bytes());
    bytes[4..8].copy_from_slice(&7f32.to_le_bytes());
    bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes());

    let capture = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&capture);
    let mut second = info();
    second.ordinal = 1;
    second.uuid = "0badc0de-1111-2222-3333-444455556667".into();
    let devices = vec![info(), second];
    let mut runtime = SpanningRuntime::across_devices(Box::new(move || {
        Ok(Box::new(CudaRuntime::new(
            FakeCudaDriver::with_devices(devices.clone()).with_launch_bytes(Arc::clone(&seen)),
        )) as Box<dyn DeviceRuntime>)
    }))
    .unwrap();
    let snapshot = runtime.discover().unwrap();
    let partitions: Vec<_> = snapshot
        .devices()
        .values()
        .enumerate()
        .map(|(index, entry)| {
            VirtualDevice::implicit_local(
                VirtualDevicePartitionId::new(index as u64 + 1),
                CUDA_CLASS,
                DeviceBinding::Physical(entry.identity.clone()),
                entry.capabilities,
                MemoryBudget::new(1 << 20),
                SafePhysicalLimit::new(1 << 20),
            )
            .unwrap()
        })
        .collect();
    assert_eq!(partitions.len(), 2);
    runtime.open_partitions(&partitions).unwrap();
    let module = runtime
        .compile(&ModuleSource::new(SPLIT_CONSTANTS_PTX, vec![entry.clone()]))
        .unwrap();
    let slab = runtime
        .alloc_laid_out(
            32,
            &Layout::Slab(SlabSpec {
                row_bytes: 4,
                align_rows: 1,
                halo_bytes: 0,
            }),
        )
        .unwrap();
    runtime
        .launch_spanned(
            module,
            &entry,
            &[
                Arg::Buffer {
                    id: slab.id,
                    offset_bytes: 0,
                    span_bytes: 32,
                },
                Arg::Bytes(&bytes),
            ],
            LaunchGeometry::new([2, 1, 1], [4, 1, 1]),
            &LaunchSpan::Split {
                lane_range_arg: InlineWord {
                    argument: 1,
                    offset_bytes: window,
                },
                lanes: 8,
                own_writes: vec![UnitWrite {
                    argument: 0,
                    base_bytes: 0,
                    bytes_per_unit: 4,
                    extent: UnitExtent::Whole,
                }],
                min_nonzero_u32: vec![],
                fault_records: vec![],
                slab_bindings: vec![SlabBinding {
                    argument: 0,
                    origin_argument: InlineWord {
                        argument: 1,
                        offset_bytes: origin,
                    },
                    element_bytes: 4,
                    local_stride: (1u64 << 32) + 9,
                    read_window: None,
                }],
            },
        )
        .unwrap();
    let captured = capture.lock().unwrap();
    assert_eq!(captured.len(), 2);
    for (index, launch) in captured.iter().enumerate() {
        let mut expected = bytes.clone();
        expected[window..window + 4].copy_from_slice(&(index as u32 * 4).to_le_bytes());
        expected[window + 4..window + 8].copy_from_slice(&(index as u32 * 4 + 4).to_le_bytes());
        expected[origin..origin + 8].copy_from_slice(&(index as u64 * 4).to_le_bytes());
        expected[origin + 8..origin + 16].copy_from_slice(&((1u64 << 32) + 9).to_le_bytes());
        assert_eq!(launch, &[vec![0; 16], expected]);
    }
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
    let mut theirs = opened_over(FakeCudaDriver::with_devices(vec![info()]), 2, 64);
    let foreign = theirs.alloc(8).unwrap();
    let error = mine.read(foreign, 0, 4).unwrap_err();
    assert_eq!(error.code, E_DEVICE_INVALID_HANDLE);
}

#[test]
fn a_readback_from_another_runtime_is_refused() {
    let mut mine = opened(64);
    let mut theirs = opened_over(FakeCudaDriver::with_devices(vec![info()]), 2, 64);
    let mine_buffer = mine.alloc(8).unwrap();
    let theirs_buffer = theirs.alloc(8).unwrap();
    mine.write(mine_buffer.clone(), 0, &[1, 2, 3, 4]).unwrap();
    theirs
        .write(theirs_buffer.clone(), 0, &[5, 6, 7, 8])
        .unwrap();

    let mine_readback = mine.read_async(mine_buffer, 0, 4).unwrap();
    let theirs_readback = theirs.read_async(theirs_buffer, 0, 4).unwrap();
    let error = theirs.complete_readback(mine_readback).unwrap_err();
    assert_eq!(error.code, E_DEVICE_INVALID_HANDLE);
    assert_eq!(
        theirs.complete_readback(theirs_readback).unwrap(),
        [5, 6, 7, 8],
        "a refused foreign token leaves this runtime's own readback intact"
    );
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
fn rejected_launch_does_not_intern_the_entry_name() {
    let mut runtime = opened(1024);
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
    let ids = runtime.entry_ids.clone();
    let names = runtime.entry_names.clone();
    let totals = runtime.entry_gpu_totals.clone();

    for entry in ["missing_one", "missing_two"] {
        let error = runtime.launch(module, entry, &[], geometry()).unwrap_err();
        assert_eq!(error.code, E_INVALID_ARGS);
        assert_eq!(runtime.entry_ids, ids);
        assert_eq!(runtime.entry_names, names);
        assert_eq!(runtime.entry_gpu_totals, totals);
    }
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    assert_eq!(runtime.entry_ids, ids);
    assert_eq!(runtime.entry_names, names);
    runtime.sync().unwrap();
    assert_eq!(runtime.entry_gpu_totals[0].0, 2);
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
    let fault = CudaError::new(CudaErrorClass::ContextLost, "an illegal memory access");
    let mut session = session_over(
        FakeCudaDriver::with_devices(vec![info()]).with_fault_at_wait(fault),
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
    assert_eq!(error.code, crate::E_CUDA_CONTEXT_LOST);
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
    let fault = CudaError::new(CudaErrorClass::ContextLost, "an illegal memory access");
    let mut runtime = opened_over(
        FakeCudaDriver::with_devices(vec![info()]).with_fault_at_wait(fault),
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
    assert_eq!(runtime.sync().unwrap_err().code, crate::E_CUDA_CONTEXT_LOST);

    for error in [
        runtime.alloc(4).unwrap_err(),
        runtime.compile(&module_source()).unwrap_err(),
        runtime.read(buffer.clone(), 0, 4).unwrap_err(),
        runtime.sync().unwrap_err(),
    ] {
        assert_eq!(error.code, crate::E_CUDA_CONTEXT_LOST);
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
    runtime.set_gpu_timing(true);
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
    runtime.set_gpu_timing(true);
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
    runtime.set_gpu_timing(true);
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
    runtime.set_gpu_timing(true);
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
    runtime.set_gpu_timing(true);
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
fn alloc_zeroed_clears_a_fresh_buffer_once() {
    let mut runtime = opened(64);
    let buffer = runtime.alloc_zeroed(16).unwrap();
    assert_eq!(
        runtime.driver.clear_calls(),
        1,
        "a fresh zeroed allocation issues exactly one clear"
    );
    runtime.release(buffer).unwrap();
    assert_eq!(
        runtime.driver.clear_calls(),
        1,
        "release parks a buffer without clearing it"
    );
}

#[test]
fn alloc_zeroed_clears_a_reused_buffer_once() {
    let mut runtime = opened(64);
    let buffer = runtime.alloc_zeroed(16).unwrap();
    runtime.write(buffer.clone(), 0, &[7; 16]).unwrap();
    runtime.release(buffer).unwrap();

    let reused = runtime.alloc_zeroed(16).unwrap();
    assert_eq!(
        runtime.driver.clear_calls(),
        2,
        "the reuse clears the parked buffer exactly once"
    );
    assert_eq!(runtime.stats().buffer_alloc_count, 1);
    assert_eq!(runtime.read(reused, 0, 16).unwrap(), vec![0; 16]);
}

#[test]
fn a_reused_plain_alloc_reads_zeros() {
    let mut runtime = opened(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.write(buffer.clone(), 0, &[7; 16]).unwrap();
    runtime.release(buffer).unwrap();

    let reused = runtime.alloc(16).unwrap();
    assert_eq!(
        runtime.driver.clear_calls(),
        2,
        "a fresh allocation and the dirty take each clear once"
    );
    assert_eq!(runtime.stats().buffer_alloc_count, 1);
    assert_eq!(runtime.read(reused, 0, 16).unwrap(), vec![0; 16]);
}

#[test]
fn a_failed_lazy_clear_frees_the_buffer_and_keeps_the_budget() {
    let mut runtime = opened(64);
    let buffer = runtime.alloc(16).unwrap();
    runtime.release(buffer).unwrap();
    assert_eq!(runtime.stats().allocated_bytes, 0);

    runtime
        .driver
        .set_failing_clear(Some(crate::driver::CudaError::new(
            crate::driver::CudaErrorClass::Driver,
            "cuMemsetD8Async rejected",
        )));
    let error = runtime.alloc(16).unwrap_err();
    assert_eq!(error.code, "E_CUDA_DRIVER");
    let stats = runtime.stats();
    assert_eq!(
        stats.buffer_release_count, 1,
        "the failed clear frees the buffer for real"
    );
    assert_eq!(stats.buffer_pool_buffers, 0, "it is not parked dirty");
    assert_eq!(stats.live_buffers, 0);
    assert_eq!(stats.allocated_bytes, 0, "the take adds no live bytes");
    assert_eq!(runtime.driver.live_handles(), 0);

    // The budget was not charged, so the next allocation is an ordinary one.
    let after = runtime.alloc(16).unwrap();
    assert_eq!(runtime.stats().buffer_alloc_count, 2);
    runtime.release(after).unwrap();
}

#[test]
fn cuda_budget_pressure_evicts_parked_buffers_through_real_releases() {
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

/// A not-yet driver refusal names the gap in its class and code, and the
/// runtime still treats it as recoverable like an impossible refusal: only
/// the spelling differs.
#[test]
fn a_not_yet_driver_refusal_is_a_recoverable_gap_with_its_own_code() {
    use radix_device_core::error::{E_DEVICE_UNSUPPORTED, E_DEVICE_UNSUPPORTED_NOT_YET};
    let gap = CudaError::not_yet("asynchronous readback is not implemented");
    let impossible = CudaError::impossible("a language rule forbids it");
    assert_eq!(gap.class, CudaErrorClass::UnsupportedNotYet);
    assert_eq!(impossible.class, CudaErrorClass::Unsupported);
    assert!(gap.code().ends_with("_not_yet"), "{}", gap.code());
    assert!(
        !impossible.code().ends_with("_not_yet"),
        "{}",
        impossible.code()
    );
    assert_ne!(gap.code(), impossible.code());
    let gap_host = CudaRuntime::<FakeCudaDriver>::host_error(&gap);
    let impossible_host = CudaRuntime::<FakeCudaDriver>::host_error(&impossible);
    assert_eq!(gap_host.code, E_DEVICE_UNSUPPORTED_NOT_YET);
    assert_eq!(impossible_host.code, E_DEVICE_UNSUPPORTED);
    assert!(gap_host.is_recoverable());
    assert_eq!(
        gap_host.is_recoverable(),
        impossible_host.is_recoverable(),
        "a gap and a permanent limit leave the session equally intact"
    );
}

/// A driver that declines peer operations reaches the caller as the gap, not
/// as a permanent limit.
#[test]
fn a_driver_without_peer_operations_reports_the_gap() {
    let error = CudaError::not_yet("this CUDA driver has no device-to-device copies");
    assert!(error.code().ends_with("_not_yet"));
    assert_eq!(
        CudaRuntime::<FakeCudaDriver>::host_error(&error).code,
        radix_device_core::error::E_DEVICE_UNSUPPORTED_NOT_YET
    );
}

#[test]
fn open_partition_refuses_devices_below_sm_80_with_device_unsupported() {
    let mut turing = info();
    turing.compute_capability = (7, 5);
    let mut runtime = CudaRuntime::new(FakeCudaDriver::with_devices(vec![turing]));
    let partition = partition_for(&mut runtime, 1, 1 << 20);
    let error = runtime.open_partition(&partition).unwrap_err();
    assert_eq!(error.code, radix_device_core::error::E_DEVICE_UNSUPPORTED);
    assert_eq!(runtime.driver.bound_ordinal(), None);
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "compute_capability" && value == "7.5"),
        "expected compute_capability=7.5 arg, got: {:?}",
        error.args
    );
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "min_compute_capability" && value == "8.0"),
        "expected min_compute_capability=8.0 arg, got: {:?}",
        error.args
    );
}

#[test]
fn open_partition_accepts_sm_80_and_compiles() {
    let mut ampere = info();
    ampere.compute_capability = (8, 0);
    let mut runtime = CudaRuntime::new(FakeCudaDriver::with_devices(vec![ampere]));
    let partition = partition_for(&mut runtime, 1, 1 << 20);
    runtime.open_partition(&partition).unwrap();
    runtime.compile(&scalar_source()).unwrap();
}

#[test]
fn clear_range_zeroes_its_range_leaves_neighbours_and_moves_no_host_bytes() {
    let mut runtime = opened(1024);
    let buffer = runtime.alloc(16).unwrap();
    runtime
        .write(buffer.clone(), 0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
        .unwrap();
    runtime.clear_range(buffer.clone(), 2, 4).unwrap();
    assert_eq!(
        runtime.read(buffer.clone(), 0, 10).unwrap(),
        [1, 2, 0, 0, 0, 0, 7, 8, 9, 10]
    );
    assert_eq!(
        runtime.stats().host_to_device_bytes,
        10,
        "a clear moves no host bytes"
    );
    let error = runtime.clear_range(buffer.clone(), 8, 16).unwrap_err();
    assert_eq!(error.code, E_INVALID_ARGS);
    assert_eq!(runtime.stats().host_to_device_bytes, 10);
}

#[test]
fn clear_range_after_an_encoded_launch_reads_back_zero() {
    let mut session = session(1024);
    let module = session.compile(&module_source()).unwrap();
    let buffer = session.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    session
        .launch(
            module,
            "elementwise_add",
            &[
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
            ],
            geometry(),
        )
        .unwrap();
    session.clear_range(buffer.clone(), 4, 8).unwrap();
    assert_eq!(session.read(buffer.clone(), 0, 16).unwrap(), vec![0; 16]);
}

#[test]
fn timing_defaults_off_and_interns_repeated_entries_across_toggle() {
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
    for _ in 0..2 {
        runtime
            .launch(module, "elementwise_add", &args, geometry())
            .unwrap();
    }
    runtime.sync().unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.untimed_launch_count, 2);
    assert!(stats.gpu_steps.is_empty());
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].launches, 2);
    runtime.set_gpu_timing(true);
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime.sync().unwrap();
    let stats = runtime.stats();
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].launches, 3);
    assert_eq!(stats.timed_launch_count, 1);
    assert_eq!(stats.gpu_steps.len(), 1);
}

#[test]
fn mixed_launch_batch_keeps_submission_timing_and_counts_every_launch() {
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

    runtime.set_gpu_timing(true);
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime.set_gpu_timing(false);
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    runtime.set_gpu_timing(true);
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
                Some(crate::driver::GpuLaunchTiming {
                    start_us: 5,
                    gpu_us: 9,
                    gpu_ns: 9_000,
                }),
                Some(crate::driver::GpuLaunchTiming {
                    start_us: 14,
                    gpu_us: 9,
                    gpu_ns: 9_000,
                }),
            ],
            wall_ns: Some(23_000),
        });
    runtime.sync().unwrap();

    let stats = runtime.stats();
    assert_eq!(stats.timed_launch_count, 2);
    assert_eq!(stats.untimed_launch_count, 1);
    assert_eq!(stats.gpu_busy_ns, 14_000);
    assert_eq!(stats.gpu_steps.len(), 1);
    assert_eq!(stats.gpu_steps[0].launches, 3);
    assert_eq!(stats.gpu_steps[0].timed_launches, 2);
    assert_eq!(stats.gpu_steps[0].idle_ns, None);
    assert_eq!(stats.entry_gpu.len(), 1);
    assert_eq!(stats.entry_gpu[0].entry, "elementwise_add");
    assert_eq!(stats.entry_gpu[0].launches, 3);
    assert_eq!(stats.entry_gpu[0].gpu_us, 14);
}

#[test]
fn stream_idle_accumulates_batch_idle_and_gap_and_resets() {
    let mut runtime = opened(64);
    runtime.set_gpu_timing(true);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        Arg::Bytes(&extent),
    ];
    runtime.begin_stream_idle().unwrap();
    for (count, wall, gap) in [(2, 15_000, None), (1, 13_000, Some(7_000))] {
        for _ in 0..count {
            runtime
                .launch(module, "elementwise_add", &args, geometry())
                .unwrap();
        }
        runtime
            .driver
            .set_last_step_gpu_timing(crate::driver::GpuStepTiming {
                launches: vec![
                    Some(crate::driver::GpuLaunchTiming {
                        start_us: 0,
                        gpu_us: 5,
                        gpu_ns: 5_000,
                    });
                    count
                ],
                wall_ns: Some(wall),
            });
        runtime.driver.set_stream_gap_ns(gap);
        runtime.sync().unwrap();
    }
    assert_eq!(runtime.end_stream_idle().unwrap(), Some(20_000));
    runtime.begin_stream_idle().unwrap();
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
            wall_ns: Some(5_000),
        });
    assert_eq!(runtime.end_stream_idle().unwrap(), Some(0));
}

#[test]
fn stream_idle_missing_timing_or_gap_poisons_bracket() {
    for missing_gap in [false, true] {
        let mut runtime = opened(64);
        runtime.set_gpu_timing(true);
        let module = runtime.compile(&module_source()).unwrap();
        let buffer = runtime.alloc(16).unwrap();
        let extent = 4_u32.to_ne_bytes();
        let args = [
            buffer_arg(&buffer, 16),
            buffer_arg(&buffer, 16),
            buffer_arg(&buffer, 16),
            Arg::Bytes(&extent),
        ];
        runtime.begin_stream_idle().unwrap();
        for index in 0..2 {
            runtime
                .launch(module, "elementwise_add", &args, geometry())
                .unwrap();
            runtime
                .driver
                .set_last_step_gpu_timing(crate::driver::GpuStepTiming {
                    launches: vec![if !missing_gap && index == 1 {
                        None
                    } else {
                        Some(crate::driver::GpuLaunchTiming {
                            start_us: 0,
                            gpu_us: 5,
                            gpu_ns: 5_000,
                        })
                    }],
                    wall_ns: Some(5_000),
                });
            runtime
                .driver
                .set_stream_gap_ns(if missing_gap { None } else { Some(1_000) });
            runtime.sync().unwrap();
        }
        assert_eq!(runtime.end_stream_idle().unwrap(), None);
    }
}

#[test]
fn stream_idle_flush_error_still_closes_bracket() {
    let fault = CudaError::new(CudaErrorClass::Rejected, "injected wait failure");
    let driver = FakeCudaDriver::with_devices(vec![info()]).with_fault_at_wait(fault);
    let mut runtime = opened_over(driver, 1, 64);
    let module = runtime.compile(&module_source()).unwrap();
    let buffer = runtime.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        buffer_arg(&buffer, 16),
        Arg::Bytes(&extent),
    ];
    runtime.begin_stream_idle().unwrap();
    runtime
        .launch(module, "elementwise_add", &args, geometry())
        .unwrap();
    assert_eq!(runtime.end_stream_idle().unwrap_err().code, E_INVALID_ARGS);
    assert_eq!(runtime.stream_idle.close(), (None, None));
    runtime.sync().unwrap();
    runtime.begin_stream_idle().unwrap();
    assert_eq!(runtime.end_stream_idle().unwrap(), Some(0));
}

#[test]
fn stream_idle_does_not_attribute_an_earlier_pending_launch() {
    let mut runtime = opened(64);
    runtime.set_gpu_timing(true);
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
    runtime.begin_stream_idle().unwrap();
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
                    gpu_ns: 5_000
                });
                2
            ],
            wall_ns: Some(20_000),
        });
    assert_eq!(runtime.end_stream_idle().unwrap(), None);
}

#[test]
fn printed_inline_block_and_record_capture_exact_bytes_and_reject_bad_lengths() {
    use std::sync::{Arc, Mutex};

    // Pre-printed PTX matching the inline constants block + record parameter ABI
    // (`[8]` constants block and `[16]` record parameter). The printer emission
    // itself is checked in `faber-emit-cuda`'s ABI suite.
    const INLINE_VALUES_PTX: &str = "\
.version 7.8
.target sm_80
.address_size 64
.visible .entry kir_inline_values(
    .param .u64 kir_inline_values_p0,
    .param .align 8 .b8 kir_inline_values_p1_constants[8],
    .param .align 8 .b8 kir_inline_values_p2[16]
)
.maxntid 1, 1, 1
{
    ret;
}
";
    let entry = "kir_inline_values".to_owned();
    let capture = Arc::new(Mutex::new(Vec::new()));
    let driver = FakeCudaDriver::with_devices(vec![info()]).with_launch_bytes(Arc::clone(&capture));
    let mut runtime = opened_over(driver, 1, 1024);
    let module = runtime
        .compile(&ModuleSource::new(INLINE_VALUES_PTX, vec![entry.clone()]))
        .unwrap();
    let buffer = runtime.alloc(4).unwrap();
    let block = [0x80, 0xff, 0, 0, 0, 0, 0, 0];
    let record = [
        0xff, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57, 0xef, 0xcd, 0xab, 0x89, 0x67, 0x45, 0x23,
        0x01,
    ];
    runtime
        .launch(
            module,
            &entry,
            &[
                buffer_arg(&buffer, 4),
                Arg::Bytes(&block),
                Arg::Bytes(&record),
            ],
            geometry(),
        )
        .unwrap();
    assert_eq!(
        capture.lock().unwrap().as_slice(),
        &[vec![vec![0; 4], block.to_vec(), record.to_vec()]]
    );
    assert_eq!(runtime.driver.launches()[0].buffer_bindings.len(), 1);
    assert_eq!(runtime.stats().live_buffers, 1);
    assert!(
        runtime
            .launch(
                module,
                &entry,
                &[
                    buffer_arg(&buffer, 4),
                    Arg::Bytes(&block[..7]),
                    Arg::Bytes(&record)
                ],
                geometry()
            )
            .is_err()
    );
    assert!(
        runtime
            .launch(
                module,
                &entry,
                &[
                    buffer_arg(&buffer, 4),
                    Arg::Bytes(&block),
                    Arg::Bytes(&record[..15])
                ],
                geometry()
            )
            .is_err()
    );
    assert_eq!(runtime.driver.launches().len(), 1);
}
