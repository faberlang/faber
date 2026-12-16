//! End-to-end acceptance for the in-process CUDA runtime.
//!
//! The physical tests need a real NVIDIA device and driver, so they are
//! `#[ignore]`d. Run them on a CUDA machine with:
//!
//! ```text
//! cargo test -p radix-device-cuda --release --test cuda_port_parity -- --ignored --nocapture --test-threads=1
//! ```
//!
//! They allocate a few megabytes, so they coexist with a resident inference
//! server. They run single-threaded because every session in a process shares
//! the device's primary context.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "test data generation over small, known element counts"
)]

use std::process::Command;
use std::time::Instant;

use radix_device_core::backend::{DeviceBackend, DeviceClass};
use radix_device_core::error::{E_DEVICE_OUT_OF_MEMORY, E_INVALID_ARGS, HostError};
use radix_device_core::partition::MemoryBudget;
use radix_device_core::policy::BudgetRequest;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_core::runtime::{Arg, LaunchGeometry, LaunchId, ModuleSource};
use radix_device_core::session::{DeviceSession, SessionHandle};
use radix_device_cuda::{
    CudaDeviceInfo, CudaDriver, CudaErrorClass, CudaRuntime, DriverArg, E_CUDA_CONTEXT_LOST,
    FakeCudaDriver, SystemCudaDriver, system_runtime,
};

const CUDA: DeviceClass = DeviceClass::Backend(DeviceBackend::Cuda);
const COUNT: usize = 1000;

/// `output[i] = left[i] + right[i]` for `i < count`, one thread per element.
/// `count` is a runtime extent bound inline, not a buffer.
const VECTOR_ADD: &str = r"
.version 7.0
.target sm_70
.address_size 64

.visible .entry elementwise_add(
	.param .u64 left,
	.param .u64 right,
	.param .u64 output,
	.param .u32 count
)
{
	.reg .pred %p<2>;
	.reg .b32 %r<6>;
	.reg .f32 %f<4>;
	.reg .b64 %rd<10>;

	ld.param.u64 %rd1, [left];
	ld.param.u64 %rd2, [right];
	ld.param.u64 %rd3, [output];
	ld.param.u32 %r1, [count];
	mov.u32 %r2, %ctaid.x;
	mov.u32 %r3, %ntid.x;
	mov.u32 %r4, %tid.x;
	mad.lo.s32 %r5, %r2, %r3, %r4;
	setp.ge.u32 %p1, %r5, %r1;
	@%p1 bra DONE;
	cvta.to.global.u64 %rd4, %rd1;
	cvta.to.global.u64 %rd5, %rd2;
	cvta.to.global.u64 %rd6, %rd3;
	mul.wide.u32 %rd7, %r5, 4;
	add.s64 %rd8, %rd4, %rd7;
	add.s64 %rd9, %rd5, %rd7;
	ld.global.f32 %f1, [%rd8];
	ld.global.f32 %f2, [%rd9];
	add.f32 %f3, %f1, %f2;
	add.s64 %rd8, %rd6, %rd7;
	st.global.f32 [%rd8], %f3;
DONE:
	ret;
}
";

/// Stores to address zero: an asynchronous illegal-address fault.
const FAULT: &str = r"
.version 7.0
.target sm_70
.address_size 64

.visible .entry fault()
{
	.reg .b64 %rd<2>;
	.reg .b32 %r<2>;
	mov.u64 %rd1, 0;
	mov.u32 %r1, 7;
	st.global.u32 [%rd1], %r1;
	ret;
}
";

fn add_module() -> ModuleSource {
    ModuleSource::new(VECTOR_ADD, vec!["elementwise_add".into()])
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_ne_bytes())
        .collect()
}

fn f32_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_ne_bytes(*chunk))
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

fn gpu_session(budget: u64) -> DeviceSession {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(system_runtime()));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Class(CUDA),
        MemoryBudget::new(budget),
    )
    .expect("a CUDA device admits on this machine")
}

fn buffer(handle: SessionHandle, offset_bytes: u64, span_bytes: u64) -> Arg<'static> {
    Arg::Buffer {
        id: handle.id(),
        offset_bytes,
        span_bytes,
    }
}

fn blocks_for(count: u32, block: u32) -> LaunchGeometry {
    LaunchGeometry::new([count.div_ceil(block), 1, 1], [block, 1, 1])
}

/// The portable twin: the same public path over the sequencing fake, so the
/// crate's surface is proven sufficient to build a session on any machine.
#[test]
fn fake_driver_twin_builds_a_session_through_the_public_surface() {
    let device = CudaDeviceInfo {
        ordinal: 0,
        name: "fake".into(),
        uuid: "00000000-0000-0000-0000-00000000000f".into(),
        total_bytes: 1 << 30,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    };
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(FakeCudaDriver::with_devices(
        vec![device],
    ))));
    let mut session = DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(4096),
    )
    .unwrap();
    let module = session.compile(&add_module()).unwrap();
    let a = session.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    session
        .launch(
            module,
            "elementwise_add",
            &[
                buffer(a, 0, 16),
                buffer(a, 0, 16),
                buffer(a, 0, 16),
                Arg::Bytes(&extent),
            ],
            blocks_for(4, 4),
        )
        .unwrap();
    session.read(a, 0, 16).unwrap();
    assert_eq!(session.stats().command_submit_count, 1);
}

#[test]
#[ignore = "physical CUDA acceptance: requires an NVIDIA device and driver"]
#[allow(
    clippy::too_many_lines,
    reason = "one sequential acceptance narrative; splitting it would hide the order that matters"
)]
fn cuda_port_parity() {
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(system_runtime()));
    let opened = registry
        .open(
            DeviceSelection::Class(CUDA),
            BudgetRequest::Declared(256 << 20),
        )
        .expect("a CUDA device admits");
    let entry = opened.snapshot.devices().values().next().unwrap();
    eprintln!(
        "CUDA device: {} identity={} sm_{}{} sms={} total_bytes={} max_threads={} warp={} ({})",
        entry.device_model.as_deref().unwrap_or("?"),
        entry.identity,
        entry.capabilities.compute_capability.major,
        entry.capabilities.compute_capability.minor,
        entry.capabilities.sm_count,
        entry.memory.api_total_bytes,
        entry.capabilities.max_threads_per_workgroup,
        entry.capabilities.collective_width,
        entry.probe_provenance.tool_versions,
    );
    let device_total_bytes = entry.memory.api_total_bytes;
    drop(opened);

    let mut session = gpu_session(256 << 20);

    // A count that is not a multiple of the block size exercises the bounds
    // guard, and a runtime extent travels inline with the launch.
    let left: Vec<f32> = (0..COUNT).map(|i| i as f32 * 0.5 - 100.0).collect();
    let right: Vec<f32> = (0..COUNT).map(|i| (i % 7) as f32 + 0.125).collect();
    let expected: Vec<f32> = left.iter().zip(&right).map(|(a, b)| a + b).collect();
    let bytes = (COUNT * 4) as u64;

    let module = session.compile(&add_module()).expect("PTX compiles");
    let left_buffer = session.alloc(bytes).unwrap();
    let right_buffer = session.alloc(bytes).unwrap();
    let output = session.alloc(bytes).unwrap();
    session.write(left_buffer, 0, &f32_bytes(&left)).unwrap();
    session.write(right_buffer, 0, &f32_bytes(&right)).unwrap();

    let extent = u32::try_from(COUNT).unwrap().to_ne_bytes();
    let launch = session
        .launch(
            module,
            "elementwise_add",
            &[
                buffer(left_buffer, 0, bytes),
                buffer(right_buffer, 0, bytes),
                buffer(output, 0, bytes),
                Arg::Bytes(&extent),
            ],
            blocks_for(COUNT as u32, 256),
        )
        .unwrap();
    assert_eq!(launch, LaunchId::new(1));
    assert_eq!(
        session.stats().command_submit_count,
        0,
        "a launch is queued, never waited on"
    );
    let actual = f32_values(&session.read(output, 0, bytes).unwrap());
    assert_eq!(
        bits(&actual),
        bits(&expected),
        "device readback must match the CPU result bitwise"
    );
    assert_eq!(session.stats().command_submit_count, 1);
    assert_eq!(session.stats().blocking_wait_count, 1);

    // Offset bindings: add the middle 100 elements into a sub-range.
    let (start, len) = (400_u64, 100_u64);
    let sub_extent = u32::try_from(len).unwrap().to_ne_bytes();
    session.write(output, 0, &vec![0; COUNT * 4]).unwrap();
    session
        .launch(
            module,
            "elementwise_add",
            &[
                buffer(left_buffer, start * 4, len * 4),
                buffer(right_buffer, start * 4, len * 4),
                buffer(output, start * 4, len * 4),
                Arg::Bytes(&sub_extent),
            ],
            blocks_for(len as u32, 64),
        )
        .unwrap();
    let after = f32_values(&session.read(output, 0, bytes).unwrap());
    assert_eq!(
        bits(&after[start as usize..(start + len) as usize]),
        bits(&expected[start as usize..(start + len) as usize]),
    );
    assert!(
        after[..start as usize].iter().all(|v| *v == 0.0)
            && after[(start + len) as usize..].iter().all(|v| *v == 0.0),
        "a bound sub-range writes nowhere else"
    );

    // Refusals leave the session usable.
    let wide = 4_u64.to_ne_bytes();
    let wrong_width = session
        .launch(
            module,
            "elementwise_add",
            &[
                buffer(left_buffer, 0, bytes),
                buffer(right_buffer, 0, bytes),
                buffer(output, 0, bytes),
                Arg::Bytes(&wide),
            ],
            blocks_for(1, 1),
        )
        .unwrap_err();
    assert_eq!(wrong_width.code, E_INVALID_ARGS);
    assert!(wrong_width.is_recoverable());
    let undeclared = session
        .launch(module, "no_such_entry", &[], blocks_for(1, 1))
        .unwrap_err();
    assert_eq!(undeclared.code, E_INVALID_ARGS);
    let too_many_threads = session
        .launch(
            module,
            "elementwise_add",
            &[
                buffer(left_buffer, 0, bytes),
                buffer(right_buffer, 0, bytes),
                buffer(output, 0, bytes),
                Arg::Bytes(&extent),
            ],
            LaunchGeometry::new([1, 1, 1], [1024, 2, 1]),
        )
        .unwrap_err();
    assert_eq!(too_many_threads.code, E_INVALID_ARGS);

    // The device cannot hold this, whatever the budget says: a recoverable
    // out-of-memory from the driver itself, not a lost context. The budget is
    // the device's own reported total — the ceiling the admission policy
    // allows — and the allocation asks for that whole total: within the
    // budget, beyond what the driver can grant while this process's context
    // already holds memory.
    let mut big = gpu_session(device_total_bytes);
    let oom = big.alloc(device_total_bytes).unwrap_err();
    assert_eq!(oom.code, E_DEVICE_OUT_OF_MEMORY);
    assert!(oom.is_recoverable());
    assert!(
        oom.arg("free_bytes").is_some() && oom.arg("total_bytes").is_some(),
        "the driver's own free/total report accompanies the refusal: {oom}"
    );
    let small = big
        .alloc(1024)
        .expect("the session survives a refused allocation");
    big.write(small, 0, &[1, 2, 3, 4]).unwrap();
    assert_eq!(big.read(small, 0, 4).unwrap(), [1, 2, 3, 4]);

    // A refused PTX image names the JIT's complaint and changes nothing.
    let bad = session
        .compile(&ModuleSource::new(
            ".version 7.0\n.target sm_70\n.visible .entry broken( {\n",
            vec!["broken".into()],
        ))
        .unwrap_err();
    assert_eq!(bad.code, E_INVALID_ARGS);
    assert!(bad.has_arg("driver_call", "cuModuleLoadDataEx"), "{bad}");
    eprintln!("refused image diagnostic: {bad}");

    // An empty tensor's buffer is a real, zero-length handle.
    let empty = session.alloc(0).unwrap();
    assert_eq!(session.read(empty, 0, 0).unwrap(), Vec::<u8>::new());

    let live = session.live_handle_count();
    assert!(live >= 5, "handles registered: {live}");
    drop(session);
    eprintln!(
        "cuda parity receipt: bitwise=pass offset_bindings=pass refusals=recoverable \
         device_oom=recoverable submits_per_batch=1 empty_buffer=pass"
    );
}

/// The driver's own classification of a bad launch configuration, which the
/// runtime's pre-check would otherwise hide.
#[test]
#[ignore = "physical CUDA acceptance: requires an NVIDIA device and driver"]
fn the_real_driver_reports_a_bad_launch_as_a_refusal_not_a_lost_context() {
    let mut driver = SystemCudaDriver::new();
    let devices = driver.discover().expect("a CUDA device is present");
    driver.bind(devices[0].ordinal).unwrap();
    let module = driver
        .load_module(VECTOR_ADD.as_bytes(), &["elementwise_add".to_owned()])
        .unwrap();
    assert_eq!(
        module.entries["elementwise_add"].param_sizes,
        [8, 8, 8, 4],
        "the driver reports the kernel's real parameter widths"
    );
    let buffer = driver.alloc(64).unwrap();
    let binding = DriverArg::Buffer(radix_device_cuda::BufferBinding {
        handle: buffer,
        offset: 0,
        span: 64,
    });
    let extent = 16_u32.to_ne_bytes();
    let error = driver
        .launch(
            module.id,
            "elementwise_add",
            &[binding, binding, binding, DriverArg::Bytes(&extent)],
            [1, 1, 1],
            [2048, 1, 1],
        )
        .unwrap_err();
    assert_eq!(error.class, CudaErrorClass::Rejected, "{error}");
    assert_eq!(error.result, Some(1), "CUDA_ERROR_INVALID_VALUE");
    driver
        .alloc(4)
        .expect("a refused launch does not disturb the context");
}

/// What one step of N launches costs when the host waits once, against
/// waiting after every launch (the shape of a launch-per-call adapter).
#[test]
#[ignore = "physical CUDA measurement: requires an NVIDIA device and driver"]
fn one_wait_per_batch_against_one_wait_per_launch() {
    const COUNT: usize = 1024;
    const LAUNCHES: usize = 5000;
    let bytes = (COUNT * 4) as u64;
    let mut session = gpu_session(64 << 20);
    let module = session.compile(&add_module()).unwrap();
    let a = session.alloc(bytes).unwrap();
    let b = session.alloc(bytes).unwrap();
    let out = session.alloc(bytes).unwrap();
    session.write(a, 0, &f32_bytes(&vec![1.5; COUNT])).unwrap();
    session.write(b, 0, &f32_bytes(&vec![2.25; COUNT])).unwrap();
    let extent = u32::try_from(COUNT).unwrap().to_ne_bytes();
    let args = [
        buffer(a, 0, bytes),
        buffer(b, 0, bytes),
        buffer(out, 0, bytes),
        Arg::Bytes(&extent),
    ];
    let geometry = blocks_for(COUNT as u32, 256);

    // Warm up the JIT and the clocks.
    for _ in 0..200 {
        session
            .launch(module, "elementwise_add", &args, geometry)
            .unwrap();
    }
    session.sync().unwrap();

    let waits_before = session.stats().blocking_wait_count;
    let started = Instant::now();
    for _ in 0..LAUNCHES {
        session
            .launch(module, "elementwise_add", &args, geometry)
            .unwrap();
    }
    session.sync().unwrap();
    let batched = started.elapsed();
    let batch_waits = session.stats().blocking_wait_count - waits_before;

    let waits_before = session.stats().blocking_wait_count;
    let started = Instant::now();
    for _ in 0..LAUNCHES {
        session
            .launch(module, "elementwise_add", &args, geometry)
            .unwrap();
        session.sync().unwrap();
    }
    let per_launch = started.elapsed();
    let each_waits = session.stats().blocking_wait_count - waits_before;

    let micros = |elapsed: std::time::Duration| elapsed.as_secs_f64() * 1e6 / LAUNCHES as f64;
    eprintln!(
        "launches={LAUNCHES} elements={COUNT}\n  \
         one wait per batch:  {:>8.2} us/launch ({batch_waits} wait)\n  \
         one wait per launch: {:>8.2} us/launch ({each_waits} waits)\n  \
         ratio: {:.1}x",
        micros(batched),
        micros(per_launch),
        micros(per_launch) / micros(batched),
    );
    assert_eq!(batch_waits, 1);
    assert_eq!(each_waits, LAUNCHES as u64);
    let result = f32_values(&session.read(out, 0, bytes).unwrap());
    assert!(
        result
            .iter()
            .all(|value| value.to_bits() == 3.75_f32.to_bits())
    );
}

/// An asynchronous illegal address poisons the process-wide primary context,
/// so it runs in a child process and cannot disturb the other tests.
#[test]
#[ignore = "physical CUDA acceptance: requires an NVIDIA device and driver"]
fn an_illegal_address_loses_the_context_and_is_fatal() {
    let output = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "child_triggers_an_illegal_address",
            "--ignored",
            "--nocapture",
        ])
        .env("RADIX_CUDA_FAULT_CHILD", "1")
        .output()
        .expect("the test binary re-executes itself");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && stdout.contains("FAULT_OK"),
        "child failed\n--- stdout\n{stdout}\n--- stderr\n{stderr}"
    );
    eprintln!(
        "{}",
        stdout
            .lines()
            .find(|line| line.contains("FAULT_OK"))
            .unwrap_or_default()
    );
}

#[test]
#[ignore = "child half of an_illegal_address_loses_the_context_and_is_fatal"]
fn child_triggers_an_illegal_address() {
    if std::env::var_os("RADIX_CUDA_FAULT_CHILD").is_none() {
        return;
    }
    let mut session = gpu_session(1 << 20);
    let module = session
        .compile(&ModuleSource::new(FAULT, vec!["fault".into()]))
        .unwrap();
    let buffer_handle = session.alloc(64).unwrap();
    session
        .launch(
            module,
            "fault",
            &[],
            LaunchGeometry::new([1, 1, 1], [1, 1, 1]),
        )
        .expect("the launch is accepted; the fault is asynchronous");
    let error: HostError = session.read(buffer_handle, 0, 4).unwrap_err();
    assert_eq!(error.code, E_CUDA_CONTEXT_LOST, "{error}");
    assert_eq!(error.launch_ids, [LaunchId::new(1)]);
    assert!(!error.is_recoverable(), "every resident buffer is gone");
    assert_eq!(
        session.live_handle_count(),
        0,
        "teardown reaches zero on a dead context"
    );
    println!("FAULT_OK code={} message={}", error.code, error.message);
}
