//! End-to-end Metal acceptance oracle.
//!
//! Run on macOS with Metal hardware:
//! `cargo test -p radix-device-metal --release --test integration metal_port_parity:: -- --ignored --nocapture`

use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{Arg, LaunchGeometry, LaunchId, ModuleSource};
use radix_device_core::session::DeviceSession;
use radix_device_metal::{FakeMetalDriver, MetalDeviceInfo};

const ELEMENTS: usize = 8;
const KERNEL: &[u8] = br#"
#include <metal_stdlib>
using namespace metal;
kernel void elementwise_add(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
    output[index] = left[index] + right[index];
}
"#;

fn inputs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let left = vec![1.25_f32, -2.0, 3.5, 0.0, 9.0, -4.25, 0.5, 12.0];
    let right = vec![2.5_f32, 7.0, -1.5, -0.0, 0.125, 4.0, -0.25, -3.0];
    let expected = left.iter().zip(&right).map(|(a, b)| *a + *b).collect();
    (left, right, expected)
}

fn as_bytes(values: &[f32]) -> &[u8] {
    // f32 has no padding and the target is little-endian on supported Metal hosts.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast(), std::mem::size_of_val(values)) }
}

fn from_bytes(bytes: &[u8]) -> Vec<f32> {
    assert_eq!(bytes.len() % std::mem::size_of::<f32>(), 0);
    bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_ne_bytes(chunk.try_into().unwrap()))
        .collect()
}

fn fake_device() -> MetalDeviceInfo {
    MetalDeviceInfo {
        name: "C1 parity fake".into(),
        registry_id: 19,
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

fn fake_session(budget: u64) -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(radix_device_metal::runtime::MetalRuntime::new(
        FakeMetalDriver::with_devices(vec![fake_device()]),
    )));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(budget),
    )
    .unwrap()
}

// Portable twin: checks the same session/handle, budgeting, lazy submit, launch
// attribution, and teardown laws without claiming the sequencing fake computes MSL.
#[test]
fn fake_driver_parity_contract_and_lifecycle() {
    let mut session = fake_session(1024);
    let module = session
        .compile(&ModuleSource::new(
            KERNEL.to_vec(),
            vec!["elementwise_add".into()],
        ))
        .unwrap();
    let buffer = session.alloc(16).unwrap();
    session.write(buffer, 0, &[1, 2, 3, 4]).unwrap();
    let launch = session
        .launch(
            module,
            "elementwise_add",
            &[Arg::Buffer {
                id: buffer.id(),
                offset_bytes: 0,
                span_bytes: 16,
            }],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap();
    assert_eq!(launch.get(), 1);
    assert_eq!(
        session.stats().command_submit_count,
        0,
        "launch encoding is lazy"
    );
    assert_eq!(session.read(buffer, 0, 4).unwrap(), [1, 2, 3, 4]);
    assert_eq!(
        session.stats().command_submit_count,
        1,
        "readback flushes once"
    );
    let error = session
        .launch(
            module,
            "injected_missing_entry",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(error.launch_ids, [LaunchId::new(2)]);
    assert_eq!(
        session.live_handle_count(),
        0,
        "failed operation tears down handles"
    );

    let mut oom_session = fake_session(1024);
    let error = oom_session.alloc(1025).unwrap_err();
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
    assert_eq!(oom_session.live_handle_count(), 0);
}

#[cfg(target_os = "macos")]
#[test]
#[ignore = "physical Metal acceptance oracle: requires a real Metal device"]
fn metal_port_parity() {
    use radix_device_metal::{system_devices, SystemMetalDriver};

    let devices = system_devices();
    assert!(
        !devices.is_empty(),
        "no physical Metal devices were enumerated"
    );
    for device in &devices {
        eprintln!(
            "Metal device: {} registry_id={} total_bytes={} max_threads={} threadgroup_bytes={}",
            device.name,
            device.registry_id,
            device.api_total_bytes,
            device.max_threads_per_workgroup,
            device.workgroup_shared_memory_max_bytes
        );
    }
    let selected = &devices[0];
    let driver =
        SystemMetalDriver::open(selected.registry_id).expect("selected Metal device opens");
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(radix_device_metal::runtime::MetalRuntime::new(
        driver,
    )));
    let budget = 64 * 1024 * 1024;
    let mut session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(budget),
    )
    .expect("probed device admits");

    let (left, right, expected) = inputs();
    let module = session
        .compile(&ModuleSource::new(
            KERNEL.to_vec(),
            vec!["elementwise_add".into()],
        ))
        .expect("self-contained MSL kernel compiles");
    let left_buffer = session.alloc((ELEMENTS * 4) as u64).unwrap();
    let right_buffer = session.alloc((ELEMENTS * 4) as u64).unwrap();
    let output_buffer = session.alloc((ELEMENTS * 4) as u64).unwrap();
    session.write(left_buffer, 0, as_bytes(&left)).unwrap();
    session.write(right_buffer, 0, as_bytes(&right)).unwrap();
    let launch = session
        .launch(
            module,
            "elementwise_add",
            &[
                Arg::Buffer {
                    id: left_buffer.id(),
                    offset_bytes: 0,
                    span_bytes: (ELEMENTS * 4) as u64,
                },
                Arg::Buffer {
                    id: right_buffer.id(),
                    offset_bytes: 0,
                    span_bytes: (ELEMENTS * 4) as u64,
                },
                Arg::Buffer {
                    id: output_buffer.id(),
                    offset_bytes: 0,
                    span_bytes: (ELEMENTS * 4) as u64,
                },
            ],
            LaunchGeometry::new([ELEMENTS as u32, 1, 1], [ELEMENTS as u32, 1, 1]),
        )
        .expect("kernel launch encodes");
    assert_eq!(launch.get(), 1);
    assert_eq!(
        session.stats().command_submit_count,
        0,
        "encoding must not submit"
    );
    let actual = from_bytes(
        &session
            .read(output_buffer, 0, (ELEMENTS * 4) as u64)
            .unwrap(),
    );
    assert_eq!(
        actual
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        expected
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        "readback must bitwise match independently computed CPU expectations"
    );
    assert_eq!(
        session.stats().command_submit_count,
        1,
        "one readback flush, one submit"
    );

    // An invalid entry is an injected driver-side launch fault. The runtime must
    // attach the failed call's own launch id and the session must clean up.
    let error = session
        .launch(
            module,
            "injected_missing_entry",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .unwrap_err();
    assert_eq!(error.code, "E_INTERNAL");
    assert_eq!(error.launch_ids, [LaunchId::new(2)]);
    assert_eq!(session.live_handle_count(), 0);

    let oom_driver = SystemMetalDriver::open(selected.registry_id)
        .expect("selected Metal device opens for OOM check");
    let mut oom_registry = DeviceRegistry::new();
    oom_registry.register(Box::new(radix_device_metal::runtime::MetalRuntime::new(
        oom_driver,
    )));
    let mut oom_session = DeviceSession::open(
        &mut oom_registry,
        DeviceSelection::Auto,
        MemoryBudget::new(budget),
    )
    .expect("probed device admits for OOM check");
    let error = oom_session.alloc(budget + 1).unwrap_err();
    assert_eq!(error.code, "E_DEVICE_OUT_OF_MEMORY");
    assert_eq!(oom_session.live_handle_count(), 0);
    eprintln!(
        "parity receipt: device={} elements={} bitwise=pass submits=1 fault_launch=launch:2 oom=recoverable live_handles=0",
        selected.name, ELEMENTS
    );
}

#[cfg(not(target_os = "macos"))]
#[test]
#[ignore = "physical Metal acceptance oracle is available only on macOS"]
fn metal_port_parity() {
    panic!("physical Metal acceptance oracle requires macOS");
}
