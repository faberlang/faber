//! Physical Metal enumeration probe — the donor pattern
//! (`hosts/macos-arm64/tests/physical_discovery_test.rs`):
//! `#[ignore]`-gated hardware tests with fail-closed behaviour. The
//! enumeration report is what admission reads, so every row must carry
//! probed capability and memory facts, never zeros. Run on an admitted
//! Metal host:
//!
//! ```text
//! cargo test -p radix-device-metal --test integration physical_enumeration_test:: \
//!   -- --ignored --nocapture
//! ```

#![cfg(target_os = "macos")]

use radix_device_metal::{MetalDriver, SystemMetalDriver};

#[test]
#[ignore = "physical probe: requires a real Metal device"]
fn enumeration_reports_probed_capability_and_memory_facts() {
    let devices = radix_device_metal::system_devices();
    if devices.is_empty() {
        // Fail-closed: an empty enumeration is a fact, not a failure; the
        // registry must refuse admission downstream.
        eprintln!("enumeration receipt: count=0 (not admitted)");
        return;
    }
    for (ordinal, info) in devices.iter().enumerate() {
        assert!(!info.name.is_empty(), "device name is probed");
        assert_ne!(info.registry_id, 0, "registry id is probed");
        assert!(
            info.api_total_bytes > 0,
            "recommendedMaxWorkingSetSize is probed"
        );
        assert!(
            info.max_threads_per_workgroup > 0,
            "maxThreadsPerThreadgroup is probed"
        );
        assert!(
            info.workgroup_shared_memory_min_bytes > 0,
            "maxThreadgroupMemoryLength is probed"
        );
        assert_eq!(
            info.workgroup_shared_memory_max_bytes, info.workgroup_shared_memory_min_bytes,
            "Metal exposes one threadgroup-memory ceiling"
        );
        assert_eq!(info.collective_width, 32, "simdgroup width is 32");
        assert!(info.unified_memory, "Apple Silicon unified memory");
        eprintln!(
            "enumeration receipt: ordinal={ordinal} registry_id={} model={:?} \
             api_total_bytes={} max_threads_per_workgroup={} \
             threadgroup_memory_bytes={} collective_width={} unified={}",
            info.registry_id,
            info.name,
            info.api_total_bytes,
            info.max_threads_per_workgroup,
            info.workgroup_shared_memory_min_bytes,
            info.collective_width,
            info.unified_memory
        );
    }

    // The driver-level report — the one the runtime binding consumes —
    // carries the same probed rows.
    let mut driver = SystemMetalDriver::open(devices[0].registry_id).expect("first device opens");
    let report = driver.discover().expect("driver discovery is fail-closed");
    assert_eq!(
        report.devices, devices,
        "the driver report carries the probed enumeration rows"
    );
}
