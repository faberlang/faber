use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use radix_device_core::registry::OpenedDevice;
use radix_device_core::runtime::{Arg, DeviceRuntime, LaunchGeometry, ModuleSource};
use radix_device_core::session::DeviceSession;
use radix_device_metal::runtime::MetalRuntime;
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo};

#[test]
fn session_drives_module_buffer_launch_read_and_release_through_metal_runtime() {
    let driver = FakeMetalDriver::with_devices(vec![MetalDeviceInfo {
        name: "session fake".into(),
        registry_id: 19,
        api_total_bytes: 96_000_000,
        max_threads_per_workgroup: 768,
        workgroup_shared_memory_min_bytes: 24_576,
        workgroup_shared_memory_max_bytes: 24_576,
        collective_width: 16,
        unified_memory: false,
        macos_major: 0,
        apple_gpu_family: 0,
    }]);
    let mut runtime = MetalRuntime::new(driver);
    let snapshot = runtime.discover().unwrap();
    let entry = snapshot.devices().values().next().unwrap();
    let device = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        DeviceClass::Backend(DeviceBackend::Metal),
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(64),
        SafePhysicalLimit::new(64),
    )
    .unwrap();
    runtime.open_partition(&device).unwrap();
    let opened = OpenedDevice {
        snapshot: snapshot.clone(),
        device,
        spanned: Vec::new(),
        runtime: Box::new(runtime),
    };
    let mut session = DeviceSession::from_opened(opened).unwrap();

    let module = session
        .compile(&ModuleSource::new(
            b"kernel void run() {}".to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    assert_eq!(
        session.module_compile_timing(),
        Default::default(),
        "fake driver has no compiler clock"
    );
    let buffer = session.alloc(8).unwrap();
    session.write(buffer, 0, &[1, 2, 3, 4]).unwrap();
    let launch = session
        .launch(
            module,
            "run",
            &[Arg::Buffer {
                id: buffer.id(),
                offset_bytes: 0,
                span_bytes: 8,
            }],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(launch.get(), 1);
    assert_eq!(session.read(buffer, 0, 4).unwrap(), [1, 2, 3, 4]);
    assert_eq!(session.stats().command_submit_count, 1);
    session.release(buffer).unwrap();
    session.release(module).unwrap();
    assert_eq!(session.live_handle_count(), 0);
    assert_eq!(session.stats().live_modules, 0);
    assert_eq!(session.stats().live_buffers, 0);
}
