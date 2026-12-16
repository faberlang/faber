//! The device-gated chunked dispatch over the Metal runtime and its fake
//! driver: one command-buffer commit per chunk boundary, never per step;
//! ordered encoding; submission before the next chunk encodes; stop and failure
//! propagation.
use crate::{FakeMetalDriver, MetalDeviceInfo, MetalDriver, MetalRuntime};
use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::device_identity::PhysicalDeviceId;
use radix_device_core::gated_dispatch::{dispatch_gated_steps, GatedChunkConfig};
use radix_device_core::partition::{
    DeviceBinding, MemoryBudget, SafePhysicalLimit, VirtualDevice, VirtualDevicePartitionId,
};
use radix_device_core::runtime::{Arg, DeviceRuntime, LaunchGeometry, ModuleSource, RuntimeStats};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

fn fake_device_info() -> MetalDeviceInfo {
    MetalDeviceInfo {
        name: "fake metal".into(),
        registry_id: 77,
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

fn opened() -> MetalRuntime<FakeMetalDriver> {
    let mut runtime = MetalRuntime::new(FakeMetalDriver::with_devices(vec![fake_device_info()]));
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
    assert_eq!(entry.identity, PhysicalDeviceId::metal("77"));
    runtime
}

const STEP_KERNEL: &str = r"
#include <metal_stdlib>
using namespace metal;
kernel void step(device uint* state [[buffer(0)]], constant uint* n [[buffer(1)]]) {}
";

fn geometry() -> LaunchGeometry {
    LaunchGeometry::new([1, 1, 1], [1, 1, 1])
}

#[test]
fn metal_commits_one_command_buffer_at_chunk_boundaries_only() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(STEP_KERNEL, vec!["step".to_owned()]))
        .unwrap();
    let state = runtime.alloc_zeroed(32).unwrap();
    let mut pending_seen = Vec::new();
    let mut submissions_seen = Vec::new();
    let mut waits_seen = Vec::new();
    let report = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig {
            chunk_steps: 4,
            max_in_flight: 2,
        },
        state.clone(),
        0,
        9,
        |runtime, step| {
            pending_seen.push(runtime.driver_mut().has_pending_commands());
            submissions_seen.push(runtime.driver_mut().submission_events());
            waits_seen.push(runtime.driver_mut().counters().blocking_waits);
            runtime.launch(
                module,
                "step",
                &[
                    Arg::Buffer {
                        id: state.id,
                        offset_bytes: 0,
                        span_bytes: 32,
                    },
                    Arg::Bytes(&(step as u32).to_le_bytes()),
                ],
                geometry(),
            )
        },
    )
    .unwrap();
    assert_eq!(report.steps.len(), 9);
    assert_eq!(report.chunks_sealed, 3);
    assert_eq!(report.settlements, 3);
    // Each complete chunk is submitted before encoding the next; the first
    // two chunks submit without any intervening wait.
    assert_eq!(
        pending_seen,
        [false, true, true, true, false, true, true, true, false]
    );
    assert_eq!(submissions_seen, [0, 0, 0, 0, 1, 1, 1, 1, 2]);
    assert_eq!(waits_seen, [0, 0, 0, 0, 0, 0, 0, 0, 1]);
    let stats: RuntimeStats = runtime.stats();
    assert_eq!(stats.command_submit_count, 3);
    let counters = runtime.driver_mut().counters();
    assert_eq!(counters.launches, 9);
    assert_eq!(counters.command_submits, 3);
}

#[test]
fn metal_stop_flag_read_at_a_boundary_ends_the_dispatch() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(STEP_KERNEL, vec!["step".to_owned()]))
        .unwrap();
    let state = runtime.alloc_zeroed(32).unwrap();
    let report = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig::default(),
        state.clone(),
        0,
        32,
        |runtime, step| {
            let launch = runtime.launch(
                module,
                "step",
                &[Arg::Buffer {
                    id: state.id,
                    offset_bytes: 0,
                    span_bytes: 32,
                }],
                geometry(),
            )?;
            if step == 1 {
                // The step kernel raises the predicate (modelled as a host write
                // the fake driver's readback observes after the boundary sync).
                runtime.write(state.clone(), 0, &1u32.to_le_bytes())?;
            }
            Ok(launch)
        },
    )
    .unwrap();
    assert!(report.stopped);
    // Two chunks fill the window before the boundary reads the flag.
    assert_eq!(report.steps.len(), 8);
    assert_eq!(report.settlements, 2);
    // Both chunks were submitted separately before the boundary wait.
    assert_eq!(runtime.stats().command_submit_count, 2);
    assert_eq!(runtime.driver_mut().counters().launches, 8);
}

#[test]
fn metal_launch_failure_surfaces_without_committing_unfinished_work() {
    let mut runtime = opened();
    let module = runtime
        .compile(&ModuleSource::new(STEP_KERNEL, vec!["step".to_owned()]))
        .unwrap();
    let state = runtime.alloc_zeroed(32).unwrap();
    let fail = Arc::new(AtomicBool::new(false));
    runtime.driver_mut().mirror_fail_launches(fail.clone());
    let error = dispatch_gated_steps(
        &mut runtime,
        GatedChunkConfig {
            chunk_steps: 4,
            max_in_flight: 2,
        },
        state.clone(),
        0,
        16,
        |runtime, step| {
            if step == 5 {
                fail.store(true, Ordering::SeqCst);
            }
            runtime.launch(
                module,
                "step",
                &[Arg::Buffer {
                    id: state.id,
                    offset_bytes: 0,
                    span_bytes: 32,
                }],
                geometry(),
            )
        },
    )
    .unwrap_err();
    assert_eq!(error.launch_ids.len(), 1);
    assert_eq!(error.launch_ids[0].get(), 6);
    assert_eq!(runtime.driver_mut().counters().launches, 5);
    // The first chunk was submitted; the unfinished second was not.
    assert_eq!(runtime.driver_mut().submission_events(), 1);
}
