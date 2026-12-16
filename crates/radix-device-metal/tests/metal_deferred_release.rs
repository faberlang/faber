//! Deferred release: releasing a device buffer or module never commits or
//! waits on the open command buffer. Runs on a real Metal device through the
//! system driver; with none present it reports and returns.
//!
//! Pins (1) kernel B reading kernel A's output needs no host wait between the
//! two and the values are right after one readback, (2) dead handles released
//! while their launches are still open do not corrupt those launches, (3) a
//! host write into a buffer the open command buffer binds waits first, so an
//! earlier launch still sees the old bytes, (4) a long chain with churn
//! (fresh output per launch, previous one released) is bit-identical across
//! repeats and waits far less often than it launches, and (5) retiring well
//! past the old retired-byte cap (256 MiB) commits and waits nothing, and
//! still reads back correct values.

#![cfg(target_os = "macos")]

use radix_device_metal::{BufferBinding, DriverArg, HandleId, MetalDriver, SystemMetalDriver};

const MSL: &str = "
#include <metal_stdlib>
using namespace metal;
kernel void add_one(device const float* src [[buffer(0)]],
                    device float* dst [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) {
    dst[i] = src[i] + 1.0f;
}
kernel void times_two(device const float* src [[buffer(0)]],
                      device float* dst [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    dst[i] = src[i] * 2.0f;
}
";

const N: usize = 256;
const BYTES: usize = N * 4;

fn open() -> Option<(SystemMetalDriver, HandleId)> {
    let device = metal::Device::system_default()?;
    let mut driver = SystemMetalDriver::open(device.registry_id()).expect("open driver");
    let module = driver.load_module(MSL.as_bytes()).expect("load module");
    Some((driver, module))
}

fn floats(values: impl Iterator<Item = f32>) -> Vec<u8> {
    values.flat_map(f32::to_ne_bytes).collect()
}

fn decode(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

fn launch(
    driver: &mut SystemMetalDriver,
    module: HandleId,
    entry: &str,
    src: HandleId,
    dst: HandleId,
) {
    let bind = |handle| {
        DriverArg::Buffer(BufferBinding {
            handle,
            offset: 0,
            span: BYTES as u64,
        })
    };
    driver
        .launch(
            module,
            entry.as_bytes(),
            &[bind(src), bind(dst)],
            [(N / 64) as u32, 1, 1],
            [64, 1, 1],
        )
        .expect("launch");
}

#[test]
fn chained_launches_with_released_intermediates_wait_once_and_read_correctly() {
    let Some((mut driver, module)) = open() else {
        eprintln!("deferred release receipt: no Metal device (not run)");
        return;
    };
    let input = driver.alloc(BYTES).unwrap();
    let mid = driver.alloc(BYTES).unwrap();
    let out = driver.alloc(BYTES).unwrap();
    driver
        .write(input, 0, &floats((0..N).map(|i| i as f32)))
        .unwrap();
    launch(&mut driver, module, "add_one", input, mid);
    launch(&mut driver, module, "times_two", mid, out);
    // Both buffers feed launches that have not been committed: release must
    // neither commit nor wait, and must not free storage under them.
    driver.release(input).unwrap();
    driver.release(mid).unwrap();
    let before_read = driver.counters();
    assert_eq!(before_read.launches, 2);
    assert_eq!(before_read.blocking_waits, 0, "release must not wait");
    assert_eq!(before_read.command_submits, 0, "release must not commit");
    assert_eq!(before_read.buffer_releases, 2);

    let values = decode(&driver.read(out, 0, BYTES).unwrap());
    let expected: Vec<f32> = (0..N).map(|i| (i as f32 + 1.0) * 2.0).collect();
    assert_eq!(values, expected);
    let after = driver.counters();
    assert_eq!(after.blocking_waits, 1);
    assert!(after.blocking_waits < after.launches);
    driver.release(out).unwrap();
    driver.release(module).unwrap();
}

#[test]
fn host_write_into_a_bound_buffer_waits_so_earlier_launches_see_old_bytes() {
    let Some((mut driver, module)) = open() else {
        eprintln!("deferred release receipt: no Metal device (not run)");
        return;
    };
    let input = driver.alloc(BYTES).unwrap();
    let out = driver.alloc(BYTES).unwrap();
    driver
        .write(input, 0, &floats(std::iter::repeat(1.0).take(N)))
        .unwrap();
    launch(&mut driver, module, "add_one", input, out);
    assert_eq!(driver.counters().blocking_waits, 0);
    // The launch above is open and reads `input`: this write must commit and
    // wait for it first, or the launch would read 100.0 instead of 1.0.
    driver
        .write(input, 0, &floats(std::iter::repeat(100.0).take(N)))
        .unwrap();
    assert_eq!(driver.counters().blocking_waits, 1);
    assert_eq!(decode(&driver.read(out, 0, BYTES).unwrap()), vec![2.0; N]);
    // A fresh, never-bound buffer is written without any wait.
    let fresh = driver.alloc(BYTES).unwrap();
    driver
        .write(fresh, 0, &floats(std::iter::repeat(3.0).take(N)))
        .unwrap();
    assert_eq!(driver.counters().blocking_waits, 1);
}

fn churn_chain(driver: &mut SystemMetalDriver, module: HandleId, steps: usize) -> Vec<f32> {
    let mut current = driver.alloc(BYTES).unwrap();
    driver
        .write(current, 0, &floats((0..N).map(|i| (i % 7) as f32)))
        .unwrap();
    for step in 0..steps {
        let next = driver.alloc(BYTES).unwrap();
        let entry = if step % 2 == 0 {
            "add_one"
        } else {
            "times_two"
        };
        launch(driver, module, entry, current, next);
        // The previous result is dead the moment its consumer is encoded.
        driver.release(current).unwrap();
        current = next;
    }
    let bytes = driver.read(current, 0, BYTES).unwrap();
    driver.release(current).unwrap();
    decode(&bytes)
}

#[test]
fn long_churn_chain_is_bit_identical_across_repeats_and_waits_less_than_it_launches() {
    let Some((mut driver, module)) = open() else {
        eprintln!("deferred release receipt: no Metal device (not run)");
        return;
    };
    // Few steps keep f32 values finite and exact: x -> (x + 1) * 2 per pair.
    let steps = 16;
    let mut expected: Vec<f32> = (0..N).map(|i| (i % 7) as f32).collect();
    for step in 0..steps {
        for v in &mut expected {
            *v = if step % 2 == 0 { *v + 1.0 } else { *v * 2.0 };
        }
    }
    let launches_before = driver.counters().launches;
    let waits_before = driver.counters().blocking_waits;
    let first = churn_chain(&mut driver, module, steps);
    let second = churn_chain(&mut driver, module, steps);
    assert_eq!(first, expected);
    assert_eq!(
        first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        second.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    let counters = driver.counters();
    let launches = counters.launches - launches_before;
    let waits = counters.blocking_waits - waits_before;
    assert_eq!(launches, 2 * steps as u64);
    assert_eq!(waits, 2, "one wait per readback, none per release");
    eprintln!(
        "deferred release receipt: launches={launches} waits={waits} wait_ms={:.3}",
        counters.blocking_wait_ns as f64 / 1e6
    );
}

/// Retirement replaces a byte cap whose crossing forced a commit-and-wait
/// (the retired cap was 256 MiB) with asynchronous reclamation: retiring far
/// past that much dead-but-bound storage must add no wait and no commit, and
/// the launches that still named the retired buffers must read back correct
/// values once the host observes.
#[test]
fn retiring_well_past_the_old_byte_cap_never_waits_and_stays_correct() {
    let Some((mut driver, module)) = open() else {
        eprintln!("deferred release receipt: no Metal device (not run)");
        return;
    };
    // 8 MiB per step, 40 steps: 320 MiB retired, past the old 256 MiB cap.
    const BIG: usize = 8 << 20;
    const STEPS: usize = 40;
    let out = driver.alloc(BYTES).unwrap();
    driver
        .write(out, 0, &floats(std::iter::repeat(0.0).take(N)))
        .unwrap();
    for step in 0..STEPS {
        let big = driver.alloc(BIG).unwrap();
        driver
            .write(
                big,
                0,
                &floats(std::iter::repeat((step % 7) as f32).take(N)),
            )
            .unwrap();
        launch(&mut driver, module, "add_one", big, out);
        // The buffer is dead the moment its consumer is encoded; release
        // retires it behind a fence instead of freeing or waiting.
        driver.release(big).unwrap();
    }
    let before_read = driver.counters();
    assert_eq!(before_read.launches, STEPS as u64);
    assert_eq!(
        before_read.blocking_waits, 0,
        "retirement past the old cap must not wait"
    );
    assert_eq!(
        before_read.command_submits, 0,
        "retirement past the old cap must not commit"
    );
    assert_eq!(before_read.buffer_releases, STEPS as u64);
    let values = decode(&driver.read(out, 0, BYTES).unwrap());
    let expected = vec![((STEPS - 1) % 7) as f32 + 1.0; N];
    assert_eq!(values, expected);
    assert_eq!(driver.counters().blocking_waits, 1, "one wait, at the read");
    driver.release(out).unwrap();
    driver.release(module).unwrap();
}
