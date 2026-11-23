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

/// The JIT route reports the sources its image carries, so stats rows keep the origin
/// function rather than only the per-build entry ID.
#[test]
fn jit_device_stats_report_image_entry_sources() {
    let receipt = crate::package::device::DispatcherReceipt {
        runtime: Default::default(),
        transfers: Default::default(),
        transfer_timing: Default::default(),
        peak_host_transfer_staging_bytes: 0,
        host_transfer_memory_scope: Default::default(),
        host_fresh_output_bytes: 0,
        launch_log: Vec::new(),
        host_encode_ns: 0,
        launch_plan_ns: 0,
        launch_submit_ns: 0,
        host_blocked_ns: 0,
        span_avoidable: Vec::new(),
        kir_launches: Vec::new(),
        kir_not_yet: Vec::new(),
        kir_stage_launches: 0,
        old_path: Vec::new(),
    };
    let phases = JitBuildPhases {
        image_entry_sources: [("k17".to_owned(), "integra".to_owned())]
            .into_iter()
            .collect(),
        ..JitBuildPhases::default()
    };
    let reported = Rc::new(RefCell::new(None));
    let reporter: JitStatsReporter = {
        let reported = Rc::clone(&reported);
        Rc::new(move |receipt, _, _| *reported.borrow_mut() = Some(receipt))
    };
    emit_jit_device_stats(&reporter, &receipt, None, 0, &phases);
    let reported = reported.borrow().clone().expect("reported receipt");
    assert_eq!(
        reported.image_entry_sources.get("k17").map(String::as_str),
        Some("integra")
    );
}
