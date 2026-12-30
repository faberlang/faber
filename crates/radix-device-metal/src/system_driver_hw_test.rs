//! Physical Metal test: per-launch GPU timestamps while counter sampling is on.
//!
//! The sample buffer is created lazily on the first launch, so this test can
//! only learn whether the device supports sampling after it has launched. On a
//! device that refuses the buffer the launch path stays plain and the timing
//! assertions are skipped with a note; the result and counter assertions still
//! hold, which is what proves sampling did not disturb the work. Apple GPUs
//! sample at encoder (stage) boundaries; they do not support dispatch-boundary
//! sampling at all (M5 Max: `AtStageBoundary` only), so the stage path is the
//! one these tests normally exercise.

use super::*;

/// One in-place increment of a single `float`.
const BUMP_MSL: &str = "kernel void bump(device float* io) { io[0] = io[0] + 1.0f; }";

#[test]
fn system_driver_reports_per_launch_gpu_times() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let registry_id = device.registry_id;
    let mut driver = match SystemMetalDriver::open(registry_id) {
        Ok(driver) => driver,
        Err(error) => {
            eprintln!("skipping: Metal device {registry_id} did not open: {error}");
            return;
        }
    };
    driver.set_gpu_timing(true);
    assert_eq!(driver.gpu_timer_available(), None);
    assert_eq!(
        driver.gpu_sample_launch_capacity(),
        Some(GPU_SAMPLE_LAUNCH_CAPACITY)
    );
    let module = driver
        .load_module(BUMP_MSL.as_bytes())
        .expect("MSL bump kernel compiles");
    let buffer = driver.alloc(4).expect("4-byte buffer allocates");
    driver
        .write(buffer, 0, &1.0f32.to_ne_bytes())
        .expect("initial value writes");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];
    const LAUNCHES: u32 = 3;
    for _ in 0..LAUNCHES {
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .expect("bump kernel launches");
        assert!(
            driver.pending_compute().is_none(),
            "timed encoders end per launch"
        );
    }
    driver.sync().expect("the step commits");

    let bytes = driver.read(buffer, 0, 4).expect("result reads back");
    let value = f32::from_ne_bytes(bytes.as_slice().try_into().expect("4 bytes"));
    // 1.0 written plus one increment per launch: sampling must not change it.
    assert_eq!(
        value,
        1.0 + LAUNCHES as f32,
        "sampling must keep the results"
    );

    let counters = driver.counters();
    assert_eq!(counters.launches, u64::from(LAUNCHES));
    assert_eq!(counters.command_submits, 1);
    assert!(counters.blocking_wait_ns > 0);
    assert_eq!(
        driver.gpu_timer_available(),
        Some(driver.counter_samples_enabled())
    );

    if !driver.counter_samples_enabled() {
        eprintln!(
            "skipping timestamp assertions: Metal device {registry_id} does not support \
             dispatch-boundary counter sampling"
        );
        return;
    }

    let times = driver.last_step_gpu_times();
    assert_eq!(times.len(), LAUNCHES as usize, "one window per launch");
    assert_eq!(times[0].0, 0, "the first launch of a step starts at zero");
    for pair in times.windows(2) {
        assert!(
            pair[0].0 <= pair[1].0,
            "launch starts never decrease: {times:?}"
        );
    }
    // Durations come from saturating subtraction, so they are always in range;
    // the informative checks are the starts and the total device time.
    let total: u64 = times.iter().map(|(_, gpu_us)| *gpu_us).sum();
    assert!(total > 0, "the step spent positive device time: {times:?}");
}

/// A step longer than one sample window keeps every launch timed: full windows
/// are committed without a wait and resolved together at the sync, or when too
/// many are in flight.
#[test]
fn system_driver_times_every_launch_of_a_step_longer_than_one_window() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    driver.set_gpu_timing(true);
    let module = driver
        .load_module(BUMP_MSL.as_bytes())
        .expect("MSL bump kernel compiles");
    let buffer = driver.alloc(4).expect("4-byte buffer allocates");
    driver
        .write(buffer, 0, &0.0f32.to_ne_bytes())
        .expect("initial value writes");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];
    // Past the in-flight window cap, so the mid-step settle runs too.
    let launches = GPU_SAMPLE_LAUNCH_CAPACITY * (MAX_IN_FLIGHT_WINDOWS as u64 + 2) + 5;
    for _ in 0..launches {
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .expect("bump kernel launches");
    }
    driver.sync().expect("the step commits");
    let bytes = driver.read(buffer, 0, 4).expect("result reads back");
    let value = f32::from_ne_bytes(bytes.as_slice().try_into().expect("4 bytes"));
    assert_eq!(value, launches as f32, "windowing must keep the results");
    assert_eq!(driver.counters().launches, launches);
    if !driver.counter_samples_enabled() {
        eprintln!("skipping timestamp assertions: no counter sampling on this device");
        return;
    }
    assert_eq!(
        driver.counters().command_submits,
        MAX_IN_FLIGHT_WINDOWS as u64 + 3,
        "one command buffer per window"
    );
    assert_eq!(driver.counters().blocking_waits, 1, "one counted host wait");
    let times = driver.last_step_gpu_times();
    assert_eq!(times.len() as u64, launches, "one window per launch");
    for pair in times.windows(2) {
        assert!(
            pair[0].0 <= pair[1].0,
            "launch starts never decrease across windows"
        );
    }
}

/// Per-launch timing is off until asked for: no encoder carries a counter
/// sample, the host observation point is one wait with no timestamp resolve,
/// and a long batch commits a window every `UNTIMED_WINDOW_LAUNCHES` launches
/// so the GPU starts while the host is still encoding. Skips without a Metal
/// device.
#[test]
fn system_driver_untimed_batches_still_commit_windows_and_settle_on_read() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    let module = driver
        .load_module(BUMP_MSL.as_bytes())
        .expect("MSL bump kernel compiles");
    let buffer = driver.alloc(4).expect("4-byte buffer allocates");
    driver
        .write(buffer, 0, &0.0f32.to_ne_bytes())
        .expect("initial value writes");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];
    // Two full windows seal while the third is still open.
    let launches = UNTIMED_WINDOW_LAUNCHES * 2 + 3;
    let mut previous_encoder = None;
    for launch in 0..launches {
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .expect("bump kernel launches");
        let encoder = driver
            .pending_compute()
            .as_ref()
            .expect("untimed encoder stays open")
            .as_ptr();
        if launch % UNTIMED_WINDOW_LAUNCHES != 0 {
            assert_eq!(
                Some(encoder),
                previous_encoder,
                "one encoder per untimed window"
            );
        }
        previous_encoder = Some(encoder);
        assert_eq!(
            driver.open_launch_count(),
            launch % UNTIMED_WINDOW_LAUNCHES + 1
        );
    }
    assert!(
        !driver.counter_samples_enabled(),
        "timing is off by default, so no counter sample buffer exists"
    );
    assert_eq!(
        driver.counters().command_submits,
        0,
        "sealed windows are in flight, not yet an observation point"
    );
    let bytes = driver.read(buffer, 0, 4).expect("result reads back");
    assert!(
        driver.pending_compute().is_none(),
        "read closes the encoder"
    );
    let value = f32::from_ne_bytes(bytes.as_slice().try_into().expect("4 bytes"));
    assert_eq!(
        value, launches as f32,
        "every launch ran, in order, before the read returned"
    );
    let counters = driver.counters();
    assert_eq!(counters.launches, launches);
    assert_eq!(
        counters.command_submits, 3,
        "two sealed windows and the last"
    );
    assert_eq!(
        counters.blocking_waits, 1,
        "the read is the one counted wait"
    );
    assert!(
        driver.last_step_gpu_times().is_empty(),
        "an untimed step reports no per-launch times"
    );
    assert_eq!(driver.gpu_timer_available(), None);
    assert!(
        driver.gpu_busy_ns() > 0,
        "command buffers still report device time"
    );
}

fn completion_count_matches(observed: u32, expected: u32) -> bool {
    observed == expected
}

#[test]
fn read_completion_oracle_rejects_stale_and_partial_results() {
    let expected = u32::try_from(GPU_SAMPLE_LAUNCH_CAPACITY + 2)
        .expect("launch capacity and final launches fit in a u32");
    assert!(completion_count_matches(expected, expected));
    for observed in 0..expected {
        assert!(
            !completion_count_matches(observed, expected),
            "completion oracle accepted partial count {observed} of {expected}"
        );
    }
}

/// Rotating the oldest window must not wait for the newest window's GPU work:
/// the resolve blit is submitted to a separate queue, so an intentionally long
/// 16th window can remain in flight while rotation reclaims the first one.
#[test]
fn system_driver_rotation_does_not_wait_for_the_newest_window() {
    const ROTATION_MSL: &str = "kernel void bump(device float* io) { io[0] = io[0] + 1.0f; } \
        kernel void spin(device float* io [[buffer(0)]], \
        uint t [[thread_position_in_grid]]) { float x = io[t]; \
        for (signed i = 0; i < 100000; i++) { x = x * 1.0000001f + 0.0000001f; } io[t] = x; }";
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    driver.set_gpu_timing(true);
    let module = driver
        .load_module(ROTATION_MSL.as_bytes())
        .expect("MSL rotation kernels compile");
    let buffer = driver.alloc(4 * 65_536).expect("buffer allocates");
    driver
        .write(buffer, 0, &vec![0; 4 * 65_536])
        .expect("buffer initializes");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4 * 65_536,
    })];
    let bump_grid = [1, 1, 1];
    let bump_block = [1, 1, 1];
    driver
        .launch(module, b"bump", &args, bump_grid, bump_block)
        .expect("first bump launches");
    if !driver.counter_samples_enabled() {
        eprintln!("skipping rotation timing: this device cannot sample counters");
        return;
    }

    // Fill 15 windows with trivial work, then make the 16th window take long
    // enough to distinguish waiting on the oldest window from draining the
    // queue. The next launch seals window 16 and triggers rotation at the cap.
    let preceding_launches = GPU_SAMPLE_LAUNCH_CAPACITY * (MAX_IN_FLIGHT_WINDOWS as u64 - 1);
    for _ in 1..preceding_launches {
        driver
            .launch(module, b"bump", &args, bump_grid, bump_block)
            .expect("bump launches");
    }
    let spin_grid = [64, 1, 1];
    let spin_block = [1024, 1, 1];
    for _ in 0..GPU_SAMPLE_LAUNCH_CAPACITY {
        driver
            .launch(module, b"spin", &args, spin_grid, spin_block)
            .expect("long spin launches");
    }

    let rotation_started = std::time::Instant::now();
    driver
        .launch(module, b"bump", &args, bump_grid, bump_block)
        .expect("launch sealing the full window triggers rotation");
    let rotation_elapsed = rotation_started.elapsed();
    driver.sync().expect("the step settles");

    let times = driver.last_step_gpu_times();
    let newest_window_gpu_ns: u64 = times
        [preceding_launches as usize..(preceding_launches + GPU_SAMPLE_LAUNCH_CAPACITY) as usize]
        .iter()
        .map(|(_, duration_us)| duration_us.saturating_mul(1_000))
        .sum();
    assert!(
        newest_window_gpu_ns >= 50_000_000,
        "the deliberately long newest window must provide a useful timing reference; got {newest_window_gpu_ns} ns"
    );
    let rotation_ns = u64::try_from(rotation_elapsed.as_nanos()).unwrap_or(u64::MAX);
    eprintln!(
        "rotation timing: host {rotation_ns} ns; newest window GPU {newest_window_gpu_ns} ns"
    );
    assert!(
        rotation_ns < newest_window_gpu_ns / 2,
        "rotation took {rotation_ns} ns while the newest in-flight window used {newest_window_gpu_ns} ns of GPU time"
    );
}

/// A host read issued while a sealed window is still executing must wait for
/// that window and see its writes: `read` commits the queue and settles every
/// in-flight window before copying bytes, so the value it returns is the
/// kernels', never the buffer's stale content. This pins the observation-point
/// rule the device run route rests on (the host reads only after the work
/// that writes what it reads has completed), which a loaded machine exercises
/// with every window in flight. Skips without a Metal device.
#[test]
fn system_driver_read_settles_windows_still_in_flight() {
    // Heavy enough that the sealed first window is still executing when the
    // host reaches the read: per launch about a millisecond of device work,
    // a second of it per window, against microseconds of host encoding.
    const SPIN_MSL: &str = "kernel void spin(device float* io [[buffer(0)]], \
        device uint* completed [[buffer(1)]], uint t [[thread_position_in_grid]]) { float x = io[t]; \
        for (signed i = 0; i < 100000; i++) { x = x * 1.0000001f + 0.0000001f; } io[t] = x; \
        if (t == 0) { completed[0] += 1; } }";
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    driver.set_gpu_timing(true);
    let module = driver
        .load_module(SPIN_MSL.as_bytes())
        .expect("MSL spin kernel compiles");
    let buffer = driver.alloc(4 * 65_536).expect("buffer allocates");
    let completed = driver.alloc(4).expect("completion word allocates");
    driver
        .write(buffer, 0, &0.0f32.to_ne_bytes())
        .expect("initial value writes");
    driver
        .write(completed, 0, &0u32.to_ne_bytes())
        .expect("completion word initializes");
    let args = [
        DriverArg::Buffer(BufferBinding {
            handle: buffer,
            offset: 0,
            span: 4 * 65_536,
        }),
        DriverArg::Buffer(BufferBinding {
            handle: completed,
            offset: 0,
            span: 4,
        }),
    ];
    let geometry = ([64, 1, 1], [1024, 1, 1]);
    // The first launch decides the sampling capability; the capacity seal in
    // `launch` needs it, so it must have been decided for the scenario below
    // to exist. A device that cannot sample reduces to the plain
    // read-after-sync case, which the other tests pin.
    driver
        .launch(module, b"spin", &args, geometry.0, geometry.1)
        .expect("spin kernel launches");
    if !driver.counter_samples_enabled() {
        eprintln!("skipping: no counter sampling on this device, so no window seals in flight");
        return;
    }
    // The window seals while encoding launch `capacity + 1`, so the first
    // window holds `capacity` launches and is committed without a wait; the
    // rest stay open until the read commits them.
    for _ in 0..GPU_SAMPLE_LAUNCH_CAPACITY + 1 {
        driver
            .launch(module, b"spin", &args, geometry.0, geometry.1)
            .expect("spin kernel launches");
    }
    // Nothing has waited yet: the sealed window is in flight, unobserved.
    assert_eq!(
        driver.counters().command_submits,
        0,
        "the sealed window must be in flight, uncommitted and unwritten"
    );
    let started = std::time::Instant::now();
    // The read IS the first observation point: it must commit the queue and
    // wait for both windows before copying the completion word.
    let completion_bytes = driver
        .read(completed, 0, 4)
        .expect("read settles and copies completion word");
    let waited = started.elapsed();
    let completed_launches = u32::from_ne_bytes(
        completion_bytes
            .as_slice()
            .try_into()
            .expect("4-byte completion word"),
    );
    let expected_launches = u32::try_from(GPU_SAMPLE_LAUNCH_CAPACITY + 2)
        .expect("launch capacity and final launches fit in a u32");
    assert!(
        completion_count_matches(completed_launches, expected_launches),
        "read must observe all {expected_launches} completed launches, got {completed_launches}"
    );
    let bytes = driver.read(buffer, 0, 4).expect("result reads back");
    let value = f32::from_ne_bytes(bytes.as_slice().try_into().expect("4 bytes"));
    assert!(
        value.is_finite(),
        "completed kernel result must be finite: {value}"
    );
    assert_eq!(
        driver.counters().command_submits,
        2,
        "the read commits the sealed window and its own"
    );
    assert_eq!(driver.counters().blocking_waits, 1, "one counted host wait");
    assert_eq!(
        driver.counters().launches,
        GPU_SAMPLE_LAUNCH_CAPACITY + 2,
        "every launch is accounted"
    );
    if waited.as_millis() < 100 {
        eprintln!(
            "note: the read returned in {} ms; the first window had likely \
             already drained, so this run proves less than intended",
            waited.as_millis()
        );
    }
}

/// A long kernel's per-launch time agrees with the command buffer's own GPU
/// clock, which pins the timestamp unit (nanoseconds) and the resolve path:
/// the host-side resolve returns zeros on Apple GPUs, and unresolved ticks
/// would be off by a large factor.
#[test]
fn per_launch_gpu_time_matches_the_command_buffer_clock() {
    const SPIN_MSL: &str = "kernel void spin(device float* io [[buffer(0)]], \
        uint t [[thread_position_in_grid]]) { float x = io[t]; \
        for (signed i = 0; i < 20000; i++) { x = x * 1.0000001f + 0.0000001f; } io[t] = x; }";
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    driver.set_gpu_timing(true);
    let module = driver
        .load_module(SPIN_MSL.as_bytes())
        .expect("MSL spin kernel compiles");
    let buffer = driver.alloc(4 * 65_536).expect("buffer allocates");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4 * 65_536,
    })];
    for _ in 0..3 {
        driver
            .launch(module, b"spin", &args, [64, 1, 1], [1024, 1, 1])
            .expect("spin kernel launches");
    }
    driver.sync().expect("the step commits");
    if !driver.counter_samples_enabled() {
        eprintln!("skipping timestamp assertions: no counter sampling on this device");
        return;
    }
    let total_us: u64 = driver
        .last_step_gpu_times()
        .iter()
        .map(|(_, gpu_us)| *gpu_us)
        .sum();
    let busy_us = driver.gpu_busy_ns() / 1000;
    assert!(busy_us > 0, "the command buffer reported GPU time");
    // Generous on purpose: the two clocks bracket slightly different spans.
    assert!(
        total_us * 2 >= busy_us && total_us <= busy_us * 2,
        "per-launch total {total_us} us vs command buffer {busy_us} us"
    );
}

/// A stream-ordered upload (`write_async`) into a buffer that encoded launches
/// still bind must neither commit the queue nor race them: the counters show
/// no submit, and the bytes land in program order — the upload follows the
/// launches encoded before it, so the final value is the uploaded one, not
/// the launches applied to it. Skips without a Metal device.
#[test]
fn system_driver_write_async_orders_after_encoded_launches_without_a_commit() {
    const OVERWRITE: f32 = 100.0;
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    let module = driver
        .load_module(BUMP_MSL.as_bytes())
        .expect("MSL bump kernel compiles");
    let buffer = driver.alloc(4).expect("4-byte buffer allocates");
    driver
        .write(buffer, 0, &1.0f32.to_ne_bytes())
        .expect("initial value writes");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];
    for _ in 0..2 {
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .expect("bump kernel launches");
    }
    // The bumps are encoded and still queued: the upload must not retire them.
    driver
        .write_async(buffer, 0, &OVERWRITE.to_ne_bytes())
        .expect("stream-ordered upload stages without a wait");
    assert_eq!(
        driver.counters().command_submits,
        0,
        "a stream-ordered upload must not commit the queue"
    );
    assert!(driver.pending_compute().is_none(), "blit closes compute");
    driver
        .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
        .unwrap();
    assert!(
        driver.pending_compute().is_some(),
        "compute resumes after the blit"
    );
    driver.sync().expect("the step commits");
    let bytes = driver.read(buffer, 0, 4).expect("result reads back");
    let value = f32::from_ne_bytes(bytes.as_slice().try_into().expect("4 bytes"));
    assert_eq!(
        value,
        OVERWRITE + 1.0,
        "the upload lands between the launches before and after it"
    );
}

#[test]
fn system_driver_staging_ring_many_uploads() {
    const COUNT: usize = 1000;
    const STRIDE: usize = 4096;
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        return;
    };
    let module = driver.load_module(BUMP_MSL.as_bytes()).unwrap();
    let buffer = driver.alloc(COUNT * STRIDE).unwrap();
    // Open a window so even the first upload uses staging.
    let first = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];
    driver
        .launch(module, b"bump", &first, [1, 1, 1], [1, 1, 1])
        .unwrap();
    for i in 0..COUNT {
        let mut bytes = vec![0u8; STRIDE];
        bytes[..4].copy_from_slice(&(i as f32).to_ne_bytes());
        driver.write_async(buffer, i * STRIDE, &bytes).unwrap();
        let args = [DriverArg::Buffer(BufferBinding {
            handle: buffer,
            offset: (i * STRIDE) as u64,
            span: 4,
        })];
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .unwrap();
    }
    assert!(driver.counters().staging_allocations <= 4);
    driver.sync().unwrap();
    let bytes = driver.read(buffer, 0, COUNT * STRIDE).unwrap();
    for i in 0..COUNT {
        let value = f32::from_ne_bytes(bytes[i * STRIDE..i * STRIDE + 4].try_into().unwrap());
        assert_eq!(value, i as f32 + 1.0, "upload {i}");
        assert!(bytes[i * STRIDE + 4..(i + 1) * STRIDE]
            .iter()
            .all(|&b| b == 0));
    }
}

#[test]
fn system_driver_staging_ring_recycles_and_drops_oversized() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        return;
    };
    let module = driver.load_module(BUMP_MSL.as_bytes()).unwrap();
    let size = super::STAGING_CHUNK_BYTES as usize + 16;
    let buffer = driver.alloc(size).unwrap();
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];
    driver
        .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
        .unwrap();
    driver.write_async(buffer, 0, &[1; 3]).unwrap();
    driver.write_async(buffer, 16, &[2; 3]).unwrap();
    assert_eq!(driver.staging.chunks[0].used, 19);
    driver.write_async(buffer, 0, &vec![7; size]).unwrap();
    assert_eq!(driver.counters().staging_allocations, 2);
    driver.sync().unwrap();
    assert_eq!(driver.read(buffer, 0, size).unwrap(), vec![7; size]);
    assert_eq!(driver.staging.chunks.len(), 1);
    assert_eq!(driver.staging.chunks[0].used, 0);
    driver
        .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
        .unwrap();
    driver.write_async(buffer, 0, &[3; 4]).unwrap();
    assert_eq!(driver.counters().staging_allocations, 2);
    driver.sync().unwrap();
    assert_eq!(driver.read(buffer, 0, 4).unwrap(), vec![3; 4]);
}

/// The resolution arithmetic is device-independent, so it is proved here even
/// on a device that cannot sample counters at a dispatch boundary.
#[test]
fn resolved_counter_points_become_microsecond_launch_windows() {
    let times = launch_times_from_samples(&[10_000, 15_000, 12_000, 12_500]);
    assert_eq!(times, [(0, 5), (2, 0)]);

    // A counter that steps backwards must saturate, never wrap.
    let times = launch_times_from_samples(&[9_000, 9_000, 8_000, 7_000]);
    assert_eq!(times, [(0, 0), (0, 0)]);

    assert!(launch_times_from_samples(&[]).is_empty());

    // A sample the GPU could not take reads as `MTLCounterErrorValue`; it
    // becomes an empty window, never a huge duration.
    let error = u64::MAX;
    let times = launch_times_from_samples(&[10_000, 15_000, error, error, 20_000, 26_000]);
    assert_eq!(times, [(0, 5), (0, 0), (10, 6)]);
}

/// An empty tensor is a legal run-time shape and uploads as a zero-length
/// buffer. Metal returns nil for a zero-length buffer, which used to abort the
/// process on the drop of the nil object; the driver now backs it with the
/// minimum buffer, so the allocation, an empty write and an empty read all
/// succeed. Skips without a Metal device.
#[test]
fn system_driver_allocates_a_zero_length_buffer() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    let buffer = driver.alloc(0).expect("a zero-length buffer allocates");
    driver
        .write(buffer, 0, &[])
        .expect("an empty write is in range");
    assert!(
        driver.read(buffer, 0, 0).expect("an empty read").is_empty(),
        "an empty read returns no bytes"
    );
}

/// Diagnostic only: compare both launch entry points with and without stage
/// sampling. Time completed work, not just encoding, and check every result.
/// Run alone on an idle GPU with `--ignored --nocapture --test-threads=1`.
#[test]
#[ignore = "physical GPU timing receipt; run alone on an idle device"]
fn system_driver_launch_window_timings() {
    let device = crate::system_devices()
        .into_iter()
        .next()
        .expect("Metal device");
    const LAUNCHES: u64 = 16_384;
    for timed in [false, true] {
        for batched in [false, true] {
            let mut driver = SystemMetalDriver::open(device.registry_id).unwrap();
            driver.set_gpu_timing(timed);
            let module = driver.load_module(BUMP_MSL.as_bytes()).unwrap();
            let buffer = driver.alloc(4).unwrap();
            let range = [0; 8];
            let args = [
                DriverArg::Buffer(BufferBinding {
                    handle: buffer,
                    offset: 0,
                    span: 4,
                }),
                DriverArg::Bytes(&range),
            ];
            let shares = vec![
                radix_device_core::runtime::ShareLaunch {
                    range,
                    grid: [1, 1, 1],
                };
                UNTIMED_WINDOW_LAUNCHES as usize
            ];
            // Discard the first completed window of runs as warmup.
            for sample in 0..6 {
                driver.write(buffer, 0, &0.0f32.to_ne_bytes()).unwrap();
                let before = driver.gpu_busy_ns();
                let started = std::time::Instant::now();
                if batched {
                    for _ in 0..LAUNCHES / UNTIMED_WINDOW_LAUNCHES {
                        let mut encoded = 0;
                        driver
                            .launch_same_entry(
                                module,
                                b"bump",
                                &args,
                                1,
                                [1, 1, 1],
                                &shares,
                                &mut encoded,
                            )
                            .unwrap();
                        assert_eq!(encoded, shares.len());
                    }
                } else {
                    for _ in 0..LAUNCHES {
                        driver
                            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
                            .unwrap();
                    }
                }
                driver.sync().unwrap();
                let host_ns = started.elapsed().as_nanos();
                let gpu_ns = driver.gpu_busy_ns() - before;
                let bytes = driver.read(buffer, 0, 4).unwrap();
                assert_eq!(
                    f32::from_ne_bytes(bytes.try_into().unwrap()),
                    LAUNCHES as f32
                );
                if sample > 0 {
                    eprintln!(
                        "launch-window timed={timed} batched={batched} sample={sample} launches={LAUNCHES} host_ns={host_ns} gpu_ns={gpu_ns}"
                    );
                }
            }
        }
    }
}

#[test]
fn system_driver_blit_clears_interrupt_and_resume_compute() {
    let Some(device) = crate::system_devices().into_iter().next() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    const MSL: &str = "kernel void bump(device float* io) { io[0] += 1.0f; }
        kernel void remember(device const float* src [[buffer(0)]],
                             device float* dst [[buffer(1)]]) { dst[0] = src[0]; }";
    for timed in [false, true] {
        for force_device in [false, true] {
            let mut driver = SystemMetalDriver::open(device.registry_id).unwrap();
            driver.set_gpu_timing(timed);
            let module = driver.load_module(MSL.as_bytes()).unwrap();
            let buffer = driver.alloc(4).unwrap();
            let snapshot = driver.alloc(4).unwrap();
            driver.write(buffer, 0, &7.0f32.to_ne_bytes()).unwrap();
            let bind = |handle| {
                DriverArg::Buffer(BufferBinding {
                    handle,
                    offset: 0,
                    span: 4,
                })
            };
            driver
                .launch(module, b"bump", &[bind(buffer)], [1, 1, 1], [1, 1, 1])
                .unwrap();
            driver
                .launch(
                    module,
                    b"remember",
                    &[bind(buffer), bind(snapshot)],
                    [1, 1, 1],
                    [1, 1, 1],
                )
                .unwrap();
            if force_device {
                driver.clear_on_device(buffer).unwrap();
            } else {
                driver.clear(buffer).unwrap();
            }
            if timed {
                assert!(
                    driver.pending_compute().is_none(),
                    "a timed window clears through a blit and closes compute"
                );
            } else {
                assert!(
                    driver.pending_compute().is_some(),
                    "an untimed internal zero-fill keeps the serial encoder open"
                );
            }
            assert_eq!(driver.counters().blocking_waits, 0, "clear must not wait");
            assert_eq!(
                driver.counters().command_submits,
                0,
                "clear must not commit"
            );
            driver
                .launch(module, b"bump", &[bind(buffer)], [1, 1, 1], [1, 1, 1])
                .unwrap();
            let before = driver.read(snapshot, 0, 4).unwrap();
            let after = driver.read(buffer, 0, 4).unwrap();
            assert_eq!(f32::from_ne_bytes(before.try_into().unwrap()), 8.0);
            assert_eq!(f32::from_ne_bytes(after.try_into().unwrap()), 1.0);
            assert_eq!(driver.counters().blocking_waits, 1);
            assert!(driver.pending_compute().is_none());
            if driver.counter_samples_enabled() {
                assert_eq!(driver.last_step_gpu_times().len(), 3);
            }
        }
    }
}

#[test]
fn system_driver_clear_on_device_zeroes_a_length_that_is_not_a_multiple_of_sixteen() {
    let Some(device) = crate::system_devices().into_iter().next() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let mut driver = SystemMetalDriver::open(device.registry_id).unwrap();
    let buffer = driver.alloc(29).unwrap();
    driver.write(buffer, 0, &[0xFF; 29]).unwrap();
    driver.clear_on_device(buffer).unwrap();
    assert!(
        driver.pending_compute().is_some(),
        "the untimed internal zero-fill keeps the serial encoder open"
    );
    driver.sync().unwrap();
    assert_eq!(
        driver.read(buffer, 0, 29).unwrap(),
        vec![0; 29],
        "the word stores and the byte tail both zero the dirty buffer"
    );
    assert_eq!(driver.counters().launches, 0, "a clear is not a launch");
}

#[test]
fn system_driver_clear_range_after_a_launch_zeroes_only_its_unaligned_range() {
    let Some(device) = crate::system_devices().into_iter().next() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    for (offset, len) in [(5, 5), (5, 11), (13, 7)] {
        let mut driver = SystemMetalDriver::open(device.registry_id).unwrap();
        let module = driver
            .load_module(b"kernel void touch(device uchar* io [[buffer(0)]]) { io[0] = io[0]; }")
            .unwrap();
        let buffer = driver.alloc(32).unwrap();
        let dirty: Vec<u8> = (1..=32).collect();
        driver.write(buffer, 0, &dirty).unwrap();
        driver
            .launch(
                module,
                b"touch",
                &[DriverArg::Buffer(BufferBinding {
                    handle: buffer,
                    offset: 0,
                    span: 32,
                })],
                [1, 1, 1],
                [1, 1, 1],
            )
            .unwrap();
        driver.clear_range(buffer, offset, len).unwrap();
        assert!(driver.pending_compute().is_some());
        driver.sync().unwrap();
        let mut expected = dirty;
        expected[offset..offset + len].fill(0);
        assert_eq!(
            driver.read(buffer, 0, 32).unwrap(),
            expected,
            "range {offset}..{}",
            offset + len
        );
    }
}

#[test]
fn system_driver_host_write_waits_for_a_blit_only_window() {
    let Some(device) = crate::system_devices().into_iter().next() else {
        return;
    };
    let mut driver = SystemMetalDriver::open(device.registry_id).unwrap();
    let buffer = driver.alloc(4).unwrap();
    driver.clear_on_device(buffer).unwrap();
    assert!(driver.pending_bound.contains(&buffer));
    driver.write(buffer, 0, &7.0f32.to_ne_bytes()).unwrap();
    assert_eq!(driver.counters().blocking_waits, 1);
    let bytes = driver.read(buffer, 0, 4).unwrap();
    assert_eq!(f32::from_ne_bytes(bytes.try_into().unwrap()), 7.0);
}

#[test]
fn system_driver_same_entry_reuses_compute_and_keeps_valid_shares_after_failure() {
    let Some(device) = crate::system_devices().into_iter().next() else {
        return;
    };
    let mut driver = SystemMetalDriver::open(device.registry_id).unwrap();
    // Each share adds its replacement argument to an in-place dependency.
    let module = driver.load_module(b"kernel void add(device uint* io [[buffer(0)]], constant uint2& range [[buffer(1)]]) { io[0] += range.x; }").unwrap();
    let buffer = driver.alloc(4).unwrap();
    driver.write(buffer, 0, &0u32.to_ne_bytes()).unwrap();
    let range = [0; 8];
    let args = [
        DriverArg::Buffer(BufferBinding {
            handle: buffer,
            offset: 0,
            span: 4,
        }),
        DriverArg::Bytes(&range),
    ];
    let shares = [
        radix_device_core::runtime::ShareLaunch {
            range: 2u64.to_le_bytes(),
            grid: [1, 1, 1],
        },
        radix_device_core::runtime::ShareLaunch {
            range: 3u64.to_le_bytes(),
            grid: [1, 1, 1],
        },
        radix_device_core::runtime::ShareLaunch {
            range,
            grid: [0, 1, 1],
        },
    ];
    // Ordinary launch and batch shares share the same encoder too.
    driver
        .launch(module, b"add", &args, [1, 1, 1], [1, 1, 1])
        .unwrap();
    let encoder = driver.pending_compute().as_ref().unwrap().as_ptr();
    let mut encoded = 0;
    let error = driver
        .launch_same_entry(module, b"add", &args, 1, [1, 1, 1], &shares, &mut encoded)
        .unwrap_err();
    assert_eq!(error.code, E_METAL_DRIVER);
    assert_eq!(encoded, 2);
    assert_eq!(driver.pending_compute().as_ref().unwrap().as_ptr(), encoder);
    assert_eq!(driver.counters().blocking_waits, 0);
    let bytes = driver.read(buffer, 0, 4).unwrap();
    assert_eq!(u32::from_ne_bytes(bytes.try_into().unwrap()), 5);
}

#[test]
fn system_driver_can_drop_an_uncommitted_compute_encoder() {
    let Some(device) = crate::system_devices().into_iter().next() else {
        return;
    };
    let mut driver = SystemMetalDriver::open(device.registry_id).unwrap();
    let module = driver.load_module(BUMP_MSL.as_bytes()).unwrap();
    let buffer = driver.alloc(4).unwrap();
    driver.write(buffer, 0, &0.0f32.to_ne_bytes()).unwrap();
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];
    driver
        .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
        .unwrap();
    assert!(driver.pending_compute().is_some());
    drop(driver);
}

/// Compilation clocks cover separate backend calls and never advance during launches.
#[test]
fn system_driver_separates_library_and_pipeline_compilation() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let mut driver = SystemMetalDriver::open(device.registry_id).expect("Metal device opens");
    assert_eq!(driver.module_compile_timing(), Default::default());
    let started = std::time::Instant::now();
    let module = driver
        .load_module(BUMP_MSL.as_bytes())
        .expect("bump compiles");
    let elapsed = u64::try_from(started.elapsed().as_nanos()).expect("test duration fits");
    let timing = driver.module_compile_timing();
    assert!(timing.library_compile_ns > 0);
    assert!(timing.pipeline_compile_ns > 0);
    assert!(timing.library_compile_ns + timing.pipeline_compile_ns <= elapsed);
    driver.release(module).expect("module releases");
    assert_eq!(
        driver.module_compile_timing(),
        timing,
        "release does not compile"
    );
}

/// Multi-partition Metal workers share one window command queue, one separate
/// counter-resolve queue, and one compiled pipeline cache while preserving
/// private per-partition buffers and concurrent batch submission.
#[test]
fn shared_metal_context_shares_compiled_pipelines_and_keeps_buffers_isolated() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let shared =
        crate::SharedMetalContext::open_for_partitions(device.registry_id, 4).expect("shared ctx");
    assert_ne!(
        shared.queue.as_ptr(),
        shared.resolve_queue.as_ptr(),
        "SharedMetalContext must keep resolve_queue distinct from the shared window queue"
    );
    let mut drivers: Vec<SystemMetalDriver> = (0..4)
        .map(|slot| SystemMetalDriver::open_shared(&shared, slot))
        .collect();
    for (idx, driver) in drivers.iter().enumerate() {
        assert_eq!(
            driver.queue.as_ptr(),
            shared.queue.as_ptr(),
            "partition {idx} must share the window command queue"
        );
        assert_eq!(
            driver.resolve_queue.as_ptr(),
            shared.resolve_queue.as_ptr(),
            "partition {idx} must share the dedicated resolve queue"
        );
        assert_ne!(
            driver.queue.as_ptr(),
            driver.resolve_queue.as_ptr(),
            "partition {idx} resolve_queue must differ from its window queue"
        );
    }

    let mut modules = Vec::with_capacity(4);
    let mut buffers = Vec::with_capacity(4);
    for (idx, driver) in drivers.iter_mut().enumerate() {
        let module = driver
            .load_module(BUMP_MSL.as_bytes())
            .expect("module loads");
        if idx == 0 {
            assert!(driver.module_compile_timing().library_compile_ns > 0);
        } else {
            assert_eq!(
                driver.module_compile_timing(),
                Default::default(),
                "secondary partition {idx} should reuse cached Metal pipelines"
            );
        }
        let buf = driver.alloc(4).expect("alloc private buffer");
        let seed = (idx as f32) + 1.0;
        driver.write(buf, 0, &seed.to_ne_bytes()).expect("write");
        let args = [DriverArg::Buffer(BufferBinding {
            handle: buf,
            offset: 0,
            span: 4,
        })];
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .expect("launch bump");
        modules.push(module);
        buffers.push(buf);
    }

    for driver in &mut drivers {
        driver.submit().expect("non-blocking submit");
    }
    for (idx, (driver, buf)) in drivers.iter_mut().zip(buffers).enumerate() {
        let raw = driver.read(buf, 0, 4).expect("read bumped float");
        let got = f32::from_ne_bytes(raw.try_into().expect("4 bytes"));
        let expected = (idx as f32) + 2.0;
        assert_eq!(got, expected, "partition {idx} buffer isolation mismatch");
        driver.release(buf).expect("release buffer");
    }
    for (driver, module) in drivers.iter_mut().zip(modules) {
        driver.release(module).expect("release module");
    }
}

/// A timed resolve on one shared-context driver completes without waiting behind
/// a blocked command buffer queued on the shared window queue.
#[test]
fn shared_metal_context_resolves_timed_windows_off_window_queue() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let shared =
        crate::SharedMetalContext::open_for_partitions(device.registry_id, 2).expect("shared ctx");
    assert_ne!(shared.queue.as_ptr(), shared.resolve_queue.as_ptr());

    let mut driver = SystemMetalDriver::open_shared(&shared, 0);
    driver.set_gpu_timing(true);
    let module = driver
        .load_module(BUMP_MSL.as_bytes())
        .expect("module loads");
    let buf = driver.alloc(4).expect("alloc private buffer");
    driver.write(buf, 0, &1.0f32.to_ne_bytes()).expect("write");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buf,
        offset: 0,
        span: 4,
    })];
    driver
        .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
        .expect("timed launch");
    driver.submit().expect("submit timed window");

    // Hold the shared window queue behind an unsignaled Metal shared event after
    // committing the timed launch command buffer. On a shared queue this stalls
    // the counter-resolve blit until the event is signaled.
    let (event, blocker) = autoreleasepool(|| {
        let event = shared.device.new_shared_event();
        let blocker = shared.queue.new_command_buffer().to_owned();
        blocker.encode_wait_for_event(&event, 1);
        blocker.commit();
        (event, blocker)
    });

    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        let sync_result = driver.sync();
        let _ = done_tx.send((driver, sync_result));
    });

    let wait_result = done_rx.recv_timeout(std::time::Duration::from_secs(2));
    let blocker_still_blocked = blocker.status() != metal::MTLCommandBufferStatus::Completed;
    // Always signal the event so the blocker command buffer drains cleanly.
    event.set_signaled_value(1);
    blocker.wait_until_completed();

    let (mut driver, sync_result) = match wait_result {
        Ok(pair) => pair,
        Err(_) => {
            worker.join().expect("sync worker joins after unblocking");
            panic!("timed resolve stalled behind a command buffer on the shared window queue");
        }
    };
    worker.join().expect("sync worker joins");
    assert!(
        blocker_still_blocked,
        "blocker command buffer must still be waiting on the event when timed resolve returns"
    );
    sync_result.expect("timed resolve succeeds");

    let raw = driver.read(buf, 0, 4).expect("read bumped float");
    assert_eq!(f32::from_ne_bytes(raw.try_into().expect("4 bytes")), 2.0);
    if driver.counter_samples_enabled() {
        assert_eq!(driver.last_step_gpu_times().len(), 1);
    } else {
        eprintln!("skipping timestamp assertion: no counter sampling on this device");
    }
    driver.release(buf).expect("release buffer");
    driver.release(module).expect("release module");
}

/// Query current resident memory (`resident_size`) in bytes via Mach `task_info`.
fn current_resident_bytes() -> Option<u64> {
    #[repr(C)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time_seconds: i32,
        user_time_microseconds: i32,
        system_time_seconds: i32,
        system_time_microseconds: i32,
        policy: i32,
        suspend_count: i32,
    }
    const MACH_TASK_BASIC_INFO: u32 = 20;
    const MACH_TASK_BASIC_INFO_COUNT: u32 = 12;
    const KERN_SUCCESS: i32 = 0;

    const { assert!(std::mem::size_of::<MachTaskBasicInfo>() == 48) };

    unsafe extern "C" {
        static mach_task_self_: u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut i32,
            task_info_count: *mut u32,
        ) -> i32;
    }

    let mut info = std::mem::MaybeUninit::<MachTaskBasicInfo>::zeroed();
    let mut count = MACH_TASK_BASIC_INFO_COUNT;
    let status = unsafe {
        task_info(
            mach_task_self_,
            MACH_TASK_BASIC_INFO,
            info.as_mut_ptr().cast::<i32>(),
            &mut count,
        )
    };
    if status == KERN_SUCCESS {
        // SAFETY: `task_info` returned `KERN_SUCCESS` and populated `info`.
        let info = unsafe { info.assume_init() };
        Some(info.resident_size)
    } else {
        None
    }
}

/// Repeated command-buffer commits and encoder scopes must drain Objective-C
/// autorelease pools rather than leaking `MTLCommandBuffer` or encoder objects
/// across iterations on worker threads that have no outer pool.
/// Run only this test on an idle GPU with
/// `cargo test --locked -p radix-device-metal --lib system_driver_autoreleasepool_bounds_rss_across_many_commits -- --ignored --test-threads=1`.
#[test]
#[ignore = "process-wide RSS measurement; run alone on an idle device"]
fn system_driver_autoreleasepool_bounds_rss_across_many_commits() {
    let devices = crate::system_devices();
    let Some(device) = devices.first() else {
        eprintln!("skipping: no Metal device enumerated");
        return;
    };
    let Ok(mut driver) = SystemMetalDriver::open(device.registry_id) else {
        eprintln!("skipping: Metal device did not open");
        return;
    };
    let module = driver
        .load_module(BUMP_MSL.as_bytes())
        .expect("MSL bump kernel compiles");
    let buffer = driver.alloc(4).expect("4-byte buffer allocates");
    driver
        .write(buffer, 0, &0.0f32.to_ne_bytes())
        .expect("initial value writes");
    let args = [DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 4,
    })];

    const WARMUP_ITERS: usize = 128;
    const COMMIT_ITERS: usize = 20_000;
    const MAX_RSS_GROWTH_BYTES: u64 = 32 * 1024 * 1024;

    for i in 0..WARMUP_ITERS {
        driver.set_gpu_timing(!i.is_multiple_of(2));
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .expect("warmup bump launches");
        driver.sync().expect("warmup step commits");
    }

    let rss_before = current_resident_bytes().expect("mach task_info succeeds on macOS");

    for i in 0..COMMIT_ITERS {
        // Exercise both untimed serial-encoder and timed pass-descriptor/blit-resolve paths.
        driver.set_gpu_timing(i.is_multiple_of(16));
        driver
            .launch(module, b"bump", &args, [1, 1, 1], [1, 1, 1])
            .expect("bump launches");
        driver.sync().expect("step commits");
    }

    let rss_after = current_resident_bytes().expect("mach task_info succeeds on macOS");
    let growth = rss_after.saturating_sub(rss_before);
    assert!(
        growth <= MAX_RSS_GROWTH_BYTES,
        "resident memory grew by {growth} bytes across {COMMIT_ITERS} Metal commits/syncs \
         (before={rss_before}, after={rss_after}, limit={MAX_RSS_GROWTH_BYTES})"
    );
}
