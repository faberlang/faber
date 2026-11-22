//! Regression coverage for explicit Cranelift device admission.

use super::*;
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::registry::DeviceRegistry;
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo, MetalRuntime};

#[test]
fn explicit_clif_jit_route_admits_a_non_cpu_device_and_names_an_unavailable_one() {
    let driver = FakeMetalDriver::with_devices(vec![MetalDeviceInfo {
        name: "fake metal".into(),
        registry_id: 77,
        api_total_bytes: 96_000_000,
        max_threads_per_workgroup: 768,
        workgroup_shared_memory_min_bytes: 24_576,
        workgroup_shared_memory_max_bytes: 24_576,
        collective_width: 16,
        unified_memory: false,
    }]);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(MetalRuntime::new(driver)));
    let admitted = open_selected_device_session_from_registry(
        Path::new("explicit-metal.fab"),
        DeviceSelection::Metal,
        CpuDeviceShape::default(),
        &mut registry,
    )
    .expect("the explicit JIT route admits the selected Metal runtime");
    assert_eq!(
        admitted.device.0,
        DeviceClass::Backend(DeviceBackend::Metal)
    );
    assert!(
        admitted
            .receipt
            .starts_with("device: selected backend `metal`")
    );

    let mut unavailable = DeviceRegistry::new();
    let diagnostic = match open_selected_device_session_from_registry(
        Path::new("explicit-metal.fab"),
        DeviceSelection::Metal,
        CpuDeviceShape::default(),
        &mut unavailable,
    ) {
        Err(diagnostic) => diagnostic,
        Ok(_) => panic!("an unavailable explicit device must fail closed"),
    };
    assert_eq!(diagnostic[0].issue(), Some("E_DEVICE_UNAVAILABLE"));
    assert!(
        diagnostic[0]
            .args
            .iter()
            .any(|arg| { arg.name == "device_class" && arg.value == "metal" })
    );
}
