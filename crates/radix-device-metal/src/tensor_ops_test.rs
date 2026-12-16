use super::*;
use crate::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};
use radix_device_core::discovery::ComputeCapability;
use radix_device_core::runtime::DeviceRuntime;

fn device_with(macos_major: u32, apple_gpu_family: u32) -> MetalDeviceInfo {
    MetalDeviceInfo {
        name: "Apple GPU".into(),
        registry_id: 42,
        api_total_bytes: 16 * 1024 * 1024 * 1024,
        max_threads_per_workgroup: 1024,
        workgroup_shared_memory_min_bytes: 32 * 1024,
        workgroup_shared_memory_max_bytes: 32 * 1024,
        collective_width: 32,
        unified_memory: true,
        macos_major,
        apple_gpu_family,
    }
}

#[test]
fn probe_admits_metal4_from_macos26_and_apple7() {
    assert_eq!(MetalTensorOps::probe(26, 7), MetalTensorOps::Metal4Matmul2d);
    assert_eq!(MetalTensorOps::probe(27, 9), MetalTensorOps::Metal4Matmul2d);
    assert_eq!(
        MetalTensorOps::probe(26, 10),
        MetalTensorOps::Metal4Matmul2d
    );
}

#[test]
fn probe_falls_back_on_pre_metal4_os_or_gpu_family() {
    assert_eq!(
        MetalTensorOps::probe(25, 9),
        MetalTensorOps::SimdgroupMatrix
    );
    assert_eq!(
        MetalTensorOps::probe(15, 9),
        MetalTensorOps::SimdgroupMatrix
    );
    assert_eq!(
        MetalTensorOps::probe(26, 6),
        MetalTensorOps::SimdgroupMatrix
    );
    assert_eq!(
        MetalTensorOps::probe(26, 0),
        MetalTensorOps::SimdgroupMatrix
    );
    assert_eq!(MetalTensorOps::probe(0, 0), MetalTensorOps::SimdgroupMatrix);
}

#[test]
fn parse_os_product_version_major_handles_valid_and_invalid_strings() {
    assert_eq!(parse_os_product_version_major("26.0"), 26);
    assert_eq!(parse_os_product_version_major("27.2.1"), 27);
    assert_eq!(parse_os_product_version_major("15"), 15);
    assert_eq!(parse_os_product_version_major(" 26.4\n"), 26);
    assert_eq!(parse_os_product_version_major(""), 0);
    assert_eq!(parse_os_product_version_major(".26"), 0);
    assert_eq!(parse_os_product_version_major("26a.1"), 0);
    assert_eq!(parse_os_product_version_major("macos26"), 0);
}

#[test]
fn discovery_maps_tensor_ops_probe_into_compute_capability() {
    let mut metal4_rt = MetalRuntime::new(FakeMetalDriver::with_devices(vec![device_with(27, 9)]));
    let metal4_entries = metal4_rt.discover().expect("discover metal4");
    assert_eq!(
        metal4_entries
            .devices()
            .values()
            .next()
            .expect("metal4 device")
            .capabilities
            .compute_capability,
        ComputeCapability { major: 4, minor: 0 }
    );

    let mut fallback_rt =
        MetalRuntime::new(FakeMetalDriver::with_devices(vec![device_with(15, 9)]));
    let fallback_entries = fallback_rt.discover().expect("discover fallback");
    assert_eq!(
        fallback_entries
            .devices()
            .values()
            .next()
            .expect("fallback device")
            .capabilities
            .compute_capability,
        ComputeCapability { major: 0, minor: 0 }
    );
}
