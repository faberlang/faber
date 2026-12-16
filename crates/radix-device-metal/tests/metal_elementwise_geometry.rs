//! Launch-geometry acceptance for generic one-dimensional kernels on Metal.
//!
//! The device program now launches a generic elementwise kernel with
//! `GENERIC_1D_WORKGROUP_X` (128) threads per threadgroup instead of one
//! (`radix_kir_lower::device_program::generic_1d_workgroup`). That was measured on an
//! RTX 5070, where it is worth 34× for identical output. This test is the
//! Metal counterpart: the same index-guarded elementwise add at one thread per
//! threadgroup and at 128, outputs compared bitwise, with the cost printed.
//!
//! It only compiles on macOS; elsewhere it is an empty stub. Run it on a Mac:
//!
//! ```text
//! cargo test -p radix-device-metal --release --test integration metal_elementwise_geometry:: -- --ignored --nocapture
//! ```
//!
//! A pass confirms the policy for Metal. A failure (a mismatch, or the driver
//! refusing 128 threads for this pipeline) means the policy should stay
//! CUDA-only until Metal's threadgroup size is chosen per pipeline.
//!
//! Measured on an Apple M5 Max (2026-10-06): bitwise identical from 1 to 1024
//! threads per threadgroup; throughput is flat from 64 to 1024 (~536-544 GB/s)
//! and the one-thread geometry is only 10-30% slower, so 128 stands.

#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    reason = "test data generation over a known element count"
)]

#[cfg(target_os = "macos")]
mod mac {
    use std::time::Instant;

    use radix_device_core::partition::MemoryBudget;
    use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
    use radix_device_core::runtime::{Arg, LaunchGeometry, ModuleSource};
    use radix_device_core::session::DeviceSession;
    use radix_device_metal::runtime::MetalRuntime;
    use radix_device_metal::{system_devices, SystemMetalDriver};

    const COUNT: u32 = 16_777_216;
    const REPEATS: u32 = 20;

    /// The shape the Metal emitter produces for a generic kernel: a global
    /// invocation index and the shared out-of-bounds early return.
    const KERNEL: &[u8] = br#"
#include <metal_stdlib>
using namespace metal;
kernel void elementwise_add(
    device const float* left [[buffer(0)]],
    device const float* right [[buffer(1)]],
    device float* output [[buffer(2)]],
    uint index [[thread_position_in_grid]]) {
  if (index >= 16777216u) {
    return;
  }
  output[index] = left[index] + right[index];
}
"#;

    #[test]
    #[ignore = "physical Metal measurement: requires a real Metal device"]
    fn generic_elementwise_is_threadgroup_size_independent() {
        let devices = system_devices();
        assert!(!devices.is_empty(), "no physical Metal devices enumerated");
        let selected = &devices[0];
        eprintln!(
            "Metal device: {} max_threads={}",
            selected.name, selected.max_threads_per_workgroup
        );
        let driver = SystemMetalDriver::open(selected.registry_id).expect("device opens");
        let mut registry = DeviceRegistry::new();
        registry.register(Box::new(MetalRuntime::new(driver)));
        let bytes = u64::from(COUNT) * 4;
        let mut session = DeviceSession::open(
            &mut registry,
            DeviceSelection::Auto,
            MemoryBudget::new(bytes * 3 + (1 << 20)),
        )
        .expect("the device admits");

        let module = session
            .compile(&ModuleSource::new(
                KERNEL.to_vec(),
                vec!["elementwise_add".into()],
            ))
            .expect("the kernel compiles");
        let left: Vec<u8> = (0..COUNT)
            .flat_map(|i| (i as f32 * 0.25).to_ne_bytes())
            .collect();
        let right: Vec<u8> = (0..COUNT)
            .flat_map(|i| ((i % 13) as f32 + 0.5).to_ne_bytes())
            .collect();
        let expected: Vec<u8> = (0..COUNT)
            .flat_map(|i| ((i as f32 * 0.25) + ((i % 13) as f32 + 0.5)).to_ne_bytes())
            .collect();
        let a = session.alloc(bytes).unwrap();
        let b = session.alloc(bytes).unwrap();
        let out = session.alloc(bytes).unwrap();
        session.write(a, 0, &left).unwrap();
        session.write(b, 0, &right).unwrap();
        let args = [a, b, out].map(|handle| Arg::Buffer {
            id: handle.id(),
            offset_bytes: 0,
            span_bytes: bytes,
        });

        // The first row is the old geometry; 128 is the policy. The other sizes
        // show whether Apple has a better one, up to the device maximum (1024).
        let mut baseline = None;
        let geometries = [
            ("1 thread/threadgroup (old)".to_string(), 1),
            ("32 threads/threadgroup".to_string(), 32),
            ("64 threads/threadgroup".to_string(), 64),
            ("128 threads/threadgroup (policy)".to_string(), 128),
            ("256 threads/threadgroup".to_string(), 256),
            ("512 threads/threadgroup".to_string(), 512),
            ("1024 threads/threadgroup".to_string(), 1024),
        ]
        .map(|(label, block)| {
            (
                label,
                LaunchGeometry::new([COUNT.div_ceil(block), 1, 1], [block, 1, 1]),
            )
        });
        for (label, geometry) in geometries {
            session.write(out, 0, &vec![0; bytes as usize]).unwrap();
            for _ in 0..3 {
                session
                    .launch(module, "elementwise_add", &args, geometry)
                    .unwrap();
            }
            session.sync().unwrap();
            let started = Instant::now();
            for _ in 0..REPEATS {
                session
                    .launch(module, "elementwise_add", &args, geometry)
                    .unwrap();
            }
            session.sync().unwrap();
            let per_launch = started.elapsed().as_secs_f64() / f64::from(REPEATS);
            assert!(
                session.read(out, 0, bytes).unwrap() == expected,
                "{label}: output differs from the CPU result"
            );
            let gbps = (bytes * 3) as f64 / per_launch / 1e9;
            let speedup = baseline.map_or(String::new(), |base: f64| {
                format!("  {:.1}x vs old", base / per_launch)
            });
            baseline.get_or_insert(per_launch);
            eprintln!(
                "{label:<34} {:>9.3} ms/launch {gbps:>8.1} GB/s{speedup}",
                per_launch * 1e3
            );
        }
    }
}
