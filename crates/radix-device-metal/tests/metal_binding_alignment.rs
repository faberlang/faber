//! P6, Metal half: every buffer binding (`base + offset_bytes`) is 16-byte aligned.
//!
//! Pins (1) the base-address alignment of a Metal buffer across a size spread,
//! on shared storage, and (2) the runtime's refusal of a misaligned binding
//! before anything is encoded. Runs on a real Metal device; with none present
//! it reports and returns (fail-closed enumeration, same as the physical probe).

#![cfg(target_os = "macos")]

use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use radix_device_core::runtime::{
    Arg, DeviceRuntime, LaunchGeometry, ModuleSource, BUFFER_BINDING_ALIGNMENT_BYTES,
};
use radix_device_metal::runtime::MetalRuntime;
use radix_device_metal::SystemMetalDriver;

const KERNEL: &str = "kernel void run(device float* a [[buffer(0)]]) {}";

#[test]
fn shared_buffer_base_is_at_least_16_byte_aligned_over_a_size_spread() {
    let Some(device) = metal::Device::system_default() else {
        eprintln!("alignment receipt: no Metal device (not run)");
        return;
    };
    let mut sizes: Vec<u64> = (1..=64).collect();
    sizes.extend([
        255,
        256,
        257,
        1000,
        4095,
        4096,
        4097,
        16_384,
        65_535,
        65_536,
        1 << 20,
        3 << 20,
        (4 << 20) + 1,
        8 << 20,
    ]);
    let mut min_alignment = u64::MAX;
    for len in sizes {
        let buffer = device.new_buffer(len, metal::MTLResourceOptions::StorageModeShared);
        let base = buffer.contents() as u64;
        assert_ne!(base, 0, "shared buffer of {len} bytes has CPU contents");
        assert_eq!(
            base % BUFFER_BINDING_ALIGNMENT_BYTES,
            0,
            "shared buffer of {len} bytes has base {base:#x}, not 16-byte aligned"
        );
        min_alignment = min_alignment.min(1 << base.trailing_zeros());
    }
    assert!(min_alignment >= BUFFER_BINDING_ALIGNMENT_BYTES);
    eprintln!(
        "alignment receipt: shared-storage min base alignment over spread = {min_alignment} bytes"
    );
}

#[test]
fn a_misaligned_binding_is_refused_before_any_encode_and_an_aligned_one_is_admitted() {
    let devices = radix_device_metal::system_devices();
    let Some(info) = devices.first() else {
        eprintln!("alignment receipt: no Metal device (not run)");
        return;
    };
    let driver = SystemMetalDriver::open(info.registry_id).unwrap();
    let mut runtime = MetalRuntime::new(driver);
    let snapshot = runtime.discover().unwrap();
    let entry = snapshot.devices().values().next().unwrap();
    let partition = VirtualDevice::implicit_local(
        VirtualDevicePartitionId::new(1),
        DeviceClass::Backend(DeviceBackend::Metal),
        DeviceBinding::Physical(entry.identity.clone()),
        entry.capabilities,
        MemoryBudget::new(1 << 20),
        SafePhysicalLimit::new(1 << 20),
    )
    .unwrap();
    runtime.open_partition(&partition).unwrap();
    let module = runtime
        .compile(&ModuleSource::new(
            KERNEL.as_bytes().to_vec(),
            vec!["run".into()],
        ))
        .unwrap();
    let buffer = runtime.alloc(256).unwrap();
    let geometry = LaunchGeometry::new([1, 1, 1], [1, 1, 1]);

    for offset_bytes in [1, 4, 8, 12, 17, 100] {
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
        assert_eq!(error.code, "E_INVALID_ARGS", "offset {offset_bytes}");
    }
    // Nothing was encoded: a sync commits no command buffer.
    runtime.sync().unwrap();
    assert_eq!(runtime.stats().command_submit_count, 0);

    runtime
        .launch(
            module,
            "run",
            &[Arg::Buffer {
                id: buffer.id,
                offset_bytes: 16,
                span_bytes: 4,
            }],
            geometry,
        )
        .unwrap();
    runtime.sync().unwrap();
    assert_eq!(runtime.stats().command_submit_count, 1);
}
