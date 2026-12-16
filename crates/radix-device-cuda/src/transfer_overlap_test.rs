//! Controlled single-stream / transfer-stream measurement on one physical GPU.
//! No CUDA toolkit is needed: the driver JITs the fixture's PTX. See
//! `crates/radix-device-cuda/TRANSFER_OVERLAP.md` for the bounded device proof.

use super::{Bound, Opaque, SystemCudaDriver, allocate_retain_id};
use crate::{CudaDriver, CudaRuntime};
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{Arg, GpuStepStats, LaunchGeometry, ModuleSource};
use radix_device_core::session::{DeviceSession, SessionHandle};
use serde_json::{Value, json};
use std::time::Instant;

const ELEMENTS: u32 = 1 << 21;
const BYTES: u64 = ELEMENTS as u64 * 4;
const TICKS: u32 = 16;
const ROUNDS: u32 = 64;
const PAIRS: usize = 3;
const ENTRY: &str = "transfer_tick";

// Each tick has a distinct input word, so a missing upload wait, producer wait,
// or a readback overtaken by buffer reuse changes the checked result.
const PTX: &str = r"
.version 7.0
.target sm_70
.address_size 64
.visible .entry transfer_tick(
    .param .u64 buffer,
    .param .u32 count,
    .param .u32 rounds
)
{
    .reg .pred %p<2>;
    .reg .b32 %r<10>;
    .reg .b64 %rd<4>;
    ld.param.u64 %rd1, [buffer];
    ld.param.u32 %r1, [count];
    ld.param.u32 %r2, [rounds];
    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.u32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;
    cvta.to.global.u64 %rd2, %rd1;
    mul.wide.u32 %rd3, %r6, 4;
    add.u64 %rd2, %rd2, %rd3;
    ld.global.u32 %r7, [%rd2];
    mov.u32 %r8, 0;
LOOP:
    mad.lo.u32 %r7, %r7, 1664525, 1013904223;
    add.u32 %r8, %r8, 1;
    setp.lt.u32 %p1, %r8, %r2;
    @%p1 bra LOOP;
    st.global.u32 [%rd2], %r7;
DONE:
    ret;
}
";

fn expected_word(tick: u32) -> [u8; 4] {
    let mut word = tick + 1;
    for _ in 0..ROUNDS {
        word = word.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    }
    word.to_le_bytes()
}

fn sample(step: GpuStepStats, host_wall_ns: u64) -> Value {
    assert_eq!(step.launches, u64::from(TICKS));
    assert_eq!(step.timed_launches, step.launches, "incomplete GPU timing");
    let wall_ns = step.wall_ns.expect("GPU window must be measured");
    let idle_ns = step.idle_ns.expect("GPU idle must be measured");
    assert!(step.gpu_busy_ns > 0);
    assert!(wall_ns >= step.gpu_busy_ns);
    assert_eq!(idle_ns, wall_ns - step.gpu_busy_ns);
    json!({
        "launches": step.launches,
        "timed_launches": step.timed_launches,
        "gpu_busy_ns": step.gpu_busy_ns,
        "gpu_wall_ns": wall_ns,
        "gpu_idle_ns": idle_ns,
        "host_wall_ns": host_wall_ns,
        "h2d_bytes": BYTES * u64::from(TICKS),
        "d2h_bytes": BYTES * u64::from(TICKS),
        "output_verified": true,
    })
}

fn batch(
    session: &mut DeviceSession,
    module: SessionHandle,
    buffers: [SessionHandle; 2],
    inputs: &[Vec<u8>],
) -> Value {
    let before = session.stats();
    let started = Instant::now();
    let mut readbacks = Vec::new();
    let count = ELEMENTS.to_le_bytes();
    let rounds = ROUNDS.to_le_bytes();
    for (tick, input) in inputs.iter().enumerate() {
        let buffer = buffers[tick % 2];
        // Upload k while compute k-1 runs on the other buffer. The previous
        // download of this buffer is ahead of this upload on the copy stream.
        session.write_async(buffer, 0, input).unwrap();
        session
            .launch(
                module,
                ENTRY,
                &[
                    Arg::Buffer {
                        id: buffer.id(),
                        offset_bytes: 0,
                        span_bytes: BYTES,
                    },
                    Arg::Bytes(&count),
                    Arg::Bytes(&rounds),
                ],
                LaunchGeometry::new([ELEMENTS / 256, 1, 1], [256, 1, 1]),
            )
            .unwrap();
        if tick > 0 {
            readbacks.push(
                session
                    .read_async(buffers[(tick - 1) % 2], 0, BYTES)
                    .unwrap(),
            );
        }
    }
    readbacks.push(
        session
            .read_async(buffers[(inputs.len() - 1) % 2], 0, BYTES)
            .unwrap(),
    );
    // One batch: no host completion waits may split the GPU timing window.
    session.sync().unwrap();
    let host_wall_ns = u64::try_from(started.elapsed().as_nanos()).unwrap();
    let after = session.stats();
    assert_eq!(after.gpu_steps.len(), before.gpu_steps.len() + 1);
    assert_eq!(
        after.gpu_launch_count - before.gpu_launch_count,
        u64::from(TICKS)
    );
    assert_eq!(
        after.host_to_device_bytes - before.host_to_device_bytes,
        BYTES * u64::from(TICKS)
    );
    assert_eq!(
        after.device_to_host_bytes - before.device_to_host_bytes,
        BYTES * u64::from(TICKS)
    );
    assert_eq!(after.gpu_timer_available, Some(true));
    assert_eq!(readbacks.len(), TICKS as usize);
    let step = *after.gpu_steps.last().unwrap();
    assert_eq!(after.gpu_busy_ns - before.gpu_busy_ns, step.gpu_busy_ns);
    for (tick, readback) in (0..TICKS).zip(readbacks) {
        let bytes = session.complete_readback(readback).unwrap();
        assert_eq!(bytes.len() as u64, BYTES);
        let expected = expected_word(tick);
        assert!(
            bytes.chunks_exact(4).all(|word| word == expected),
            "tick {tick}: wrong download"
        );
    }
    sample(step, host_wall_ns)
}

fn measure(single_stream: bool, inputs: &[Vec<u8>]) -> Value {
    let mut driver = SystemCudaDriver::new();
    driver.transfers_on_compute_stream = single_stream;
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(driver)));
    let mut session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(BYTES * 2 + (1 << 20)),
    )
    .expect("one physical CUDA device must admit");
    let module = session
        .compile(&ModuleSource::new(PTX, vec![ENTRY.to_owned()]))
        .unwrap();
    let buffers = [session.alloc(BYTES).unwrap(), session.alloc(BYTES).unwrap()];
    session.sync().unwrap();
    // Exclude JIT, allocations, and a complete warm-up batch from the sample.
    let _warmup = batch(&mut session, module, buffers, inputs);
    batch(&mut session, module, buffers, inputs)
}

fn medians(samples: &[Value]) -> Value {
    let mut result = json!({});
    for key in ["gpu_busy_ns", "gpu_wall_ns", "gpu_idle_ns", "host_wall_ns"] {
        let mut values: Vec<_> = samples
            .iter()
            .map(|row| row[key].as_u64().unwrap())
            .collect();
        values.sort_unstable();
        result[key] = json!(values[values.len() / 2]);
    }
    result
}

#[test]
#[ignore = "physical CUDA before/after measurement; run alone on a one-GPU host"]
fn transfer_stream_busy_idle_before_after() {
    let devices = SystemCudaDriver::new().discover().expect("CUDA discovery");
    assert_eq!(
        devices.len(),
        1,
        "measurement requires exactly one visible GPU"
    );
    let gpu = &devices[0];
    assert!(!gpu.integrated, "measurement requires a discrete GPU");
    assert!(gpu.degraded.is_none());
    let inputs: Vec<_> = (1..=TICKS)
        .map(|tick| tick.to_le_bytes().repeat(ELEMENTS as usize))
        .collect();
    let mut before = Vec::new();
    let mut after = Vec::new();
    // Alternate order to avoid consistently giving either mode a colder GPU.
    for pair in 0..PAIRS {
        if pair % 2 == 0 {
            before.push(measure(true, &inputs));
            after.push(measure(false, &inputs));
        } else {
            after.push(measure(false, &inputs));
            before.push(measure(true, &inputs));
        }
    }
    let receipt = json!({
        "schema_version": 1,
        "fixture": "double-buffer-transfer-tick",
        "gpu": { "name": gpu.name, "uuid": gpu.uuid,
            "driver_version": gpu.driver_version, "compute_capability": gpu.compute_capability },
        "elements": ELEMENTS, "ticks": TICKS, "rounds": ROUNDS,
        "warmup_batches_per_sample": 1,
        "before_mode": "pinned-copies-on-compute-stream",
        "after_mode": "pinned-copies-on-transfer-stream",
        "before_median_ns": medians(&before),
        "after_median_ns": medians(&after),
        "before": before, "after": after,
    });
    // Stable one-line artifact; performance ratios are observations, not gates.
    println!("cuda-transfer-overlap: {receipt}");
}

#[test]
fn measurement_control_selects_only_the_copy_stream() {
    let mut token = 0_u8;
    let stream = Opaque(std::ptr::from_mut(&mut token).cast());
    let mut driver = SystemCudaDriver::new();
    driver.bound = Some(Bound {
        ordinal: 0,
        device: 0,
        context: Opaque(std::ptr::null_mut()),
        retain_id: allocate_retain_id(),
        transfer_stream: stream,
    });
    // No API is loaded; these sentinel handles are never passed to CUDA.
    assert_eq!(driver.transfer_stream().unwrap().0, stream.0);
    driver.transfers_on_compute_stream = true;
    assert!(driver.transfer_stream().unwrap().0.is_null());
    assert_eq!(driver.bound.as_ref().unwrap().transfer_stream.0, stream.0);
    driver.bound = None;
    assert!(driver.transfer_stream().is_err());
}

#[test]
fn measurement_reports_busy_idle_and_raw_sample_medians() {
    let row = sample(
        GpuStepStats {
            launches: u64::from(TICKS),
            timed_launches: u64::from(TICKS),
            gpu_busy_ns: 700,
            wall_ns: Some(1000),
            idle_ns: Some(300),
        },
        2000,
    );
    assert_eq!(row["gpu_busy_ns"], 700);
    assert_eq!(row["gpu_idle_ns"], 300);
    assert_eq!(row["h2d_bytes"], BYTES * u64::from(TICKS));
    let mut shorter = row.clone();
    shorter["gpu_wall_ns"] = json!(800);
    let mut longer = row.clone();
    longer["gpu_wall_ns"] = json!(1400);
    assert_eq!(medians(&[longer, shorter, row])["gpu_wall_ns"], 1000);
}

#[test]
#[should_panic]
fn measurement_refuses_partial_gpu_timing() {
    sample(
        GpuStepStats {
            launches: u64::from(TICKS),
            timed_launches: u64::from(TICKS) - 1,
            gpu_busy_ns: 700,
            wall_ns: Some(1000),
            idle_ns: None,
        },
        2000,
    );
}
