use super::*;

#[test]
fn fake_discovery_returns_all_devices_without_implicit_selection() {
    let probed = |name: &str, registry_id: u64| MetalDeviceInfo {
        name: name.into(),
        registry_id,
        api_total_bytes: 36_123_000_000,
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 32_768,
        workgroup_shared_memory_max_bytes: 32_768,
        collective_width: 32,
        unified_memory: true,
        macos_major: 0,
        apple_gpu_family: 0,
    };
    let mut driver = FakeMetalDriver::with_devices(vec![probed("first", 1), probed("second", 2)]);
    assert_eq!(driver.discover().unwrap().devices.len(), 2);
}

#[test]
fn fake_driver_validates_ranges_and_releases_opaque_handles() {
    let mut driver = FakeMetalDriver::default();
    let module = driver.load_module(b"kernel void entry() {} ").unwrap();
    let buffer = driver.alloc(8).unwrap();
    assert!(validate_binding(
        BufferBinding {
            handle: buffer,
            offset: 4,
            span: 5
        },
        8
    )
    .is_err());
    assert!(driver
        .launch(
            module,
            b"entry",
            &[DriverArg::Buffer(BufferBinding {
                handle: buffer,
                offset: 4,
                span: 4
            })],
            [1, 1, 1],
            [1, 1, 1]
        )
        .is_ok());
    assert!(driver.has_pending_commands());
    driver.sync().unwrap();
    assert!(!driver.has_pending_commands());
    driver.release(buffer).unwrap();
    assert_eq!(
        driver.read(buffer, 0, 1).unwrap_err().code,
        E_METAL_INVALID_HANDLE
    );
    driver.release(module).unwrap();
    assert_eq!(driver.live_handles(), 0);
    assert_eq!(driver.counters().command_submits, 1);
}

#[test]
fn fake_driver_reads_only_the_requested_range_and_checks_handle_kind() {
    let mut driver = FakeMetalDriver::default();
    let module = driver.load_module(b"kernel void entry() {} ").unwrap();
    let buffer = driver.alloc(5).unwrap();
    driver.write(buffer, 1, &[10, 20, 30]).unwrap();
    assert_eq!(driver.read(buffer, 1, 2).unwrap(), [10, 20]);
    assert_eq!(driver.counters().command_submits, 0);
    assert_eq!(driver.read(buffer, 4, 2).unwrap_err().code, E_METAL_DRIVER);
    assert_eq!(
        driver.write(module, 0, &[1]).unwrap_err().code,
        E_METAL_INVALID_HANDLE
    );
    assert_eq!(
        driver.read(module, 0, 1).unwrap_err().code,
        E_METAL_INVALID_HANDLE
    );
}

#[test]
fn mapped_wrap_is_typed_fail_closed_without_mmap() {
    let mut driver = FakeMetalDriver::default();
    assert_eq!(
        driver
            .wrap_mapped(&MappedRegion { _private: () })
            .unwrap_err()
            .code,
        E_METAL_UNSUPPORTED_NOT_YET
    );
}
