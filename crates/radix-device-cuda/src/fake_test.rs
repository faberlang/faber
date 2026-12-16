use super::*;
use crate::driver::{BufferBinding, DriverArg};

/// What the KIR PTX printer writes for a three-buffer kernel with one runtime
/// extent: pointers are 8 bytes, the extent is a 4-byte scalar.
const EMITTED: &str = r"
.version 8.7
.target sm_80
.address_size 64

.visible .entry elementwise_add(
	.param .u64 elementwise_add_param_0,
	.param .u64 elementwise_add_param_1,
	.param .u64 elementwise_add_param_2,
	.param .u32 elementwise_add_param_3
)
{
	ret;
}

.visible .entry bare()
{
	ret;
}

.entry packed(
	.param .align 8 .b8 packed_param_0[24],
	.param .u8 packed_param_1,
	.param .f16 packed_param_2
)
{
	ret;
}
";

fn device() -> CudaDeviceInfo {
    CudaDeviceInfo {
        ordinal: 0,
        name: "fake".into(),
        uuid: "00000000-0000-0000-0000-000000000000".into(),
        total_bytes: 1 << 20,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }
}

fn bound() -> FakeCudaDriver {
    let mut driver = FakeCudaDriver::with_devices(vec![device()]);
    driver.bind(0).unwrap();
    driver
}

fn loaded(driver: &mut FakeCudaDriver) -> LoadedModule {
    driver
        .load_module(EMITTED.as_bytes(), &["elementwise_add".to_owned()])
        .unwrap()
}

#[test]
fn function_attributes_round_trip_through_the_fake_and_default_to_unsupported() {
    let mut driver = bound();
    let module = loaded(&mut driver);
    // Without a set value the fake reports the trait's not-yet default.
    let error = driver
        .function_attributes(module.id, "elementwise_add")
        .unwrap_err();
    assert_eq!(error.class, CudaErrorClass::UnsupportedNotYet);

    let expected = FunctionAttributes {
        registers: 40,
        static_shared_bytes: 8192,
        local_bytes: 0,
        max_threads_per_block: 1024,
    };
    driver.set_function_attributes(expected);
    assert_eq!(
        driver
            .function_attributes(module.id, "elementwise_add")
            .unwrap(),
        expected
    );
    // An entry the module was not loaded with is refused, not answered.
    let error = driver
        .function_attributes(module.id, "missing")
        .unwrap_err();
    assert_eq!(error.class, CudaErrorClass::Rejected);
}

#[test]
fn ptx_signatures_read_scalar_array_and_empty_parameter_lists() {
    let signatures = ptx_entry_signatures(EMITTED);
    assert_eq!(
        signatures["elementwise_add"].param_sizes,
        [8, 8, 8, 4],
        "three pointers and one 32-bit extent"
    );
    assert_eq!(signatures["bare"].param_sizes, Vec::<u32>::new());
    assert_eq!(
        signatures["packed"].param_sizes,
        [24, 1, 2],
        "an array parameter is its byte count"
    );
}

#[test]
fn text_that_is_not_ptx_has_no_entries() {
    assert!(ptx_entry_signatures("not a module").is_empty());
}

#[test]
fn a_declared_entry_missing_from_the_module_is_rejected() {
    let mut driver = bound();
    let error = driver
        .load_module(EMITTED.as_bytes(), &["missing".to_owned()])
        .unwrap_err();
    assert_eq!(error.class, CudaErrorClass::Rejected);
    assert_eq!(driver.live_handles(), 0, "a failed load leaves nothing");
}

#[test]
fn zero_length_buffers_allocate_and_bound_every_range_at_zero() {
    let mut driver = bound();
    let empty = driver.alloc(0).unwrap();
    assert_eq!(driver.read(empty, 0, 0).unwrap(), Vec::<u8>::new());
    driver.write(empty, 0, &[]).unwrap();
    assert_eq!(
        driver.read(empty, 0, 1).unwrap_err().class,
        CudaErrorClass::Rejected
    );
}

#[test]
fn capacity_exhaustion_is_out_of_memory_and_leaves_the_driver_usable() {
    let mut driver = bound().with_capacity(16);
    let first = driver.alloc(12).unwrap();
    assert_eq!(
        driver.alloc(8).unwrap_err().class,
        CudaErrorClass::OutOfMemory
    );
    driver.release(first).unwrap();
    driver.alloc(8).unwrap();
}

#[test]
fn launches_queue_and_one_blocking_call_retires_the_batch() {
    let mut driver = bound();
    let module = loaded(&mut driver);
    let buffer = driver.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let args = [
        DriverArg::Buffer(BufferBinding {
            handle: buffer,
            offset: 0,
            span: 16,
        }),
        DriverArg::Buffer(BufferBinding {
            handle: buffer,
            offset: 0,
            span: 16,
        }),
        DriverArg::Buffer(BufferBinding {
            handle: buffer,
            offset: 0,
            span: 16,
        }),
        DriverArg::Bytes(&extent),
    ];
    for _ in 0..3 {
        driver
            .launch(module.id, "elementwise_add", &args, [1, 1, 1], [4, 1, 1])
            .unwrap();
    }
    assert_eq!(driver.pending_launches(), 3);
    assert_eq!(driver.counters().command_submits, 0, "a launch never waits");
    driver.read(buffer, 0, 16).unwrap();
    assert_eq!(driver.pending_launches(), 0);
    assert_eq!(driver.counters().launches, 3);
    assert_eq!(
        driver.counters().command_submits,
        1,
        "one wait for three launches"
    );
    assert_eq!(driver.counters().blocking_waits, 1);
}

/// Two pointer parameters for the slot-discipline probe, and one scalar
/// parameter for a launch whose only argument is inline bytes.
const BINDING_PROBE: &str = r"
.version 8.7
.target sm_80
.address_size 64

.visible .entry pair(
	.param .u64 pair_param_0,
	.param .u64 pair_param_1
)
{
	ret;
}

.visible .entry scalar(
	.param .u32 scalar_param_0
)
{
	ret;
}
";

#[test]
fn fake_launch_records_buffer_bindings() {
    let mut driver = bound();
    let module = driver
        .load_module(
            BINDING_PROBE.as_bytes(),
            &["pair".to_owned(), "scalar".to_owned()],
        )
        .unwrap();
    let buffer = driver.alloc(64).unwrap();
    let first = BufferBinding {
        handle: buffer,
        offset: 0,
        span: 16,
    };
    let second = BufferBinding {
        handle: buffer,
        offset: 16,
        span: 32,
    };
    driver
        .launch(
            module.id,
            "pair",
            &[DriverArg::Buffer(first), DriverArg::Buffer(second)],
            [1, 1, 1],
            [1, 1, 1],
        )
        .unwrap();
    let extent = 4_u32.to_ne_bytes();
    driver
        .launch(
            module.id,
            "scalar",
            &[DriverArg::Bytes(&extent)],
            [1, 1, 1],
            [1, 1, 1],
        )
        .unwrap();

    let launches = driver.launches();
    assert_eq!(
        launches[0].buffer_bindings,
        vec![first, second],
        "the bound ranges are recorded in parameter order"
    );
    assert!(
        launches[1].buffer_bindings.is_empty(),
        "inline bytes bind no buffer"
    );
}

#[test]
fn argument_widths_are_checked_against_the_entry_signature() {
    let mut driver = bound();
    let module = loaded(&mut driver);
    let buffer = driver.alloc(16).unwrap();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 16,
    });
    let wide_extent = 4_u64.to_ne_bytes();
    let launch = |driver: &mut FakeCudaDriver, args: &[DriverArg<'_>]| {
        driver.launch(module.id, "elementwise_add", args, [1, 1, 1], [1, 1, 1])
    };

    let too_few = launch(&mut driver, &[binding]).unwrap_err();
    assert_eq!(too_few.class, CudaErrorClass::Rejected);

    let wrong_width = launch(
        &mut driver,
        &[binding, binding, binding, DriverArg::Bytes(&wide_extent)],
    )
    .unwrap_err();
    assert_eq!(wrong_width.class, CudaErrorClass::Rejected);
    assert!(
        wrong_width
            .args
            .contains(&("parameter_width_bytes", "4".to_owned()))
    );

    // Inline bytes on a pointer-width parameter must fill all eight bytes.
    let short_for_pointer = launch(
        &mut driver,
        &[
            DriverArg::Bytes(&wide_extent[..4]),
            binding,
            binding,
            DriverArg::Bytes(&wide_extent[..4]),
        ],
    )
    .unwrap_err();
    assert_eq!(short_for_pointer.class, CudaErrorClass::Rejected);

    // A buffer cannot bind a 4-byte parameter.
    let buffer_for_extent = launch(&mut driver, &[binding, binding, binding, binding]).unwrap_err();
    assert_eq!(buffer_for_extent.class, CudaErrorClass::Rejected);
    assert_eq!(
        driver.pending_launches(),
        0,
        "a rejected launch queues nothing"
    );
}

#[test]
fn a_binding_past_its_allocation_is_rejected() {
    let mut driver = bound();
    let module = loaded(&mut driver);
    let buffer = driver.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    // Offset 16 is aligned (so this isolates the range check) and leaves no room
    // for a 16-byte span in a 16-byte allocation.
    let beyond = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 16,
        span: 16,
    });
    let error = driver
        .launch(
            module.id,
            "elementwise_add",
            &[beyond, beyond, beyond, DriverArg::Bytes(&extent)],
            [1, 1, 1],
            [1, 1, 1],
        )
        .unwrap_err();
    assert_eq!(error.class, CudaErrorClass::Rejected);
}

#[test]
fn an_injected_context_loss_poisons_every_later_call() {
    let fault = CudaError::new(CudaErrorClass::ContextLost, "illegal address");
    let mut driver = bound().with_fault_at_wait(fault);
    let module = loaded(&mut driver);
    let buffer = driver.alloc(16).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 16,
    });
    driver
        .launch(
            module.id,
            "elementwise_add",
            &[binding, binding, binding, DriverArg::Bytes(&extent)],
            [1, 1, 1],
            [1, 1, 1],
        )
        .unwrap();
    assert_eq!(
        driver.sync().unwrap_err().class,
        CudaErrorClass::ContextLost
    );
    assert_eq!(
        driver.alloc(4).unwrap_err().class,
        CudaErrorClass::ContextLost,
        "the context does not come back"
    );
}

/// Real NVPTX back-end output, as the emitter produces it: pointer
/// parameters carry `.ptr .global .align N` qualifiers.
const EMITTED_ADD: &str = include_str!("../tests/fixtures/addita.ptx");
const EMITTED_MATMUL: &str = include_str!("../tests/fixtures/glyph-matmul.ptx");

#[test]
fn signatures_of_real_emitter_output_are_all_pointers() {
    let add = ptx_entry_signatures(EMITTED_ADD);
    assert_eq!(add["addita"].param_sizes, [8, 8, 8]);
    let matmul = ptx_entry_signatures(EMITTED_MATMUL);
    assert_eq!(matmul["multiplico"].param_sizes, [8, 8, 8]);
}

#[test]
fn real_emitter_ptx_loads_and_launches_through_the_fake() {
    let mut driver = bound();
    let module = driver
        .load_module(EMITTED_ADD.as_bytes(), &["addita".to_owned()])
        .unwrap();
    let buffer = driver.alloc(1024).unwrap();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 1024,
    });
    driver
        .launch(
            module.id,
            "addita",
            &[binding, binding, binding],
            [256, 1, 1],
            [1, 1, 1],
        )
        .unwrap();
    assert_eq!(driver.launches().len(), 1);
}

/// A misaligned device access is an asynchronous fault that loses the context, so
/// a binding off the 16-byte invariant is refused before anything is enqueued,
/// and an aligned one at the same spot launches.
#[test]
fn a_misaligned_binding_is_rejected_before_it_is_enqueued() {
    let mut driver = bound();
    let module = loaded(&mut driver);
    let buffer = driver.alloc(64).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let at = |offset: u64| {
        DriverArg::Buffer(BufferBinding {
            handle: buffer,
            offset,
            span: 16,
        })
    };
    for misaligned in [1, 4, 8, 12, 17] {
        let error = driver
            .launch(
                module.id,
                "elementwise_add",
                &[at(misaligned), at(0), at(0), DriverArg::Bytes(&extent)],
                [1, 1, 1],
                [1, 1, 1],
            )
            .unwrap_err();
        assert_eq!(error.class, CudaErrorClass::Rejected, "offset {misaligned}");
    }
    assert_eq!(
        driver.pending_launches(),
        0,
        "a rejected launch queues nothing"
    );
    driver
        .launch(
            module.id,
            "elementwise_add",
            &[at(16), at(32), at(48), DriverArg::Bytes(&extent)],
            [1, 1, 1],
            [1, 1, 1],
        )
        .unwrap();
    assert_eq!(driver.pending_launches(), 1);
}

/// A scalar upload must not retire the launches already on the stream: the copy
/// is ordered after them and before the next launch, not a host wait.
#[test]
fn fake_write_async_does_not_retire_queued_launches() {
    let mut driver = bound();
    let module = loaded(&mut driver);
    let buffer = driver.alloc(32).unwrap();
    let extent = 4_u32.to_ne_bytes();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 16,
    });
    driver
        .launch(
            module.id,
            "elementwise_add",
            &[binding, binding, binding, DriverArg::Bytes(&extent)],
            [1, 1, 1],
            [1, 1, 1],
        )
        .unwrap();
    assert_eq!(driver.pending_launches(), 1);

    driver
        .write_async(buffer, 16, &7_u32.to_ne_bytes())
        .unwrap();

    assert_eq!(
        driver.pending_launches(),
        1,
        "a stream-ordered copy retires nothing"
    );
    assert_eq!(driver.counters().blocking_waits, 0);
    assert_eq!(driver.counters().command_submits, 0);
    assert_eq!(driver.counters().async_writes, 1);
}

/// The copied bytes are the bytes the stream sees, at the offset they were
/// written to.
#[test]
fn fake_write_async_bytes_land() {
    let mut driver = bound();
    let buffer = driver.alloc(32).unwrap();
    driver.write_async(buffer, 0, &1_u32.to_ne_bytes()).unwrap();
    driver
        .write_async(buffer, 16, &2_u32.to_ne_bytes())
        .unwrap();
    driver.sync().unwrap();

    assert_eq!(
        driver.read(buffer, 0, 4).unwrap(),
        1_u32.to_ne_bytes().to_vec()
    );
    assert_eq!(
        driver.read(buffer, 16, 4).unwrap(),
        2_u32.to_ne_bytes().to_vec()
    );
    assert_eq!(driver.counters().async_writes, 2);
}

#[test]
fn fake_async_transfer_completion_preserves_stream_order_without_early_wait() {
    let mut driver = bound();
    let module = loaded(&mut driver);
    let buffer = driver.alloc(16).unwrap();
    let input = [1_u8, 2, 3, 4];
    driver.write_async(buffer, 0, &input).unwrap();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 16,
    });
    let extent = 4_u32.to_ne_bytes();
    driver
        .launch(
            module.id,
            "elementwise_add",
            &[binding, binding, binding, DriverArg::Bytes(&extent)],
            [1, 1, 1],
            [1, 1, 1],
        )
        .unwrap();
    let transfer = driver.read_async(buffer, 0, input.len() as u64).unwrap();

    assert_eq!(driver.pending_launches(), 1);
    assert_eq!(driver.counters().blocking_waits, 0);
    assert_eq!(driver.counters().async_reads, 1);
    assert_eq!(
        driver.transfer_ops(),
        [
            FakeTransferOp::Write {
                buffer,
                offset: 0,
                len: 4,
            },
            FakeTransferOp::Launch {
                entry: "elementwise_add".into(),
            },
            FakeTransferOp::Read {
                transfer,
                buffer,
                offset: 0,
                len: 4,
            },
        ]
    );

    assert_eq!(driver.complete_readback(transfer).unwrap(), input);
    assert_eq!(driver.pending_launches(), 0);
    assert_eq!(driver.counters().blocking_waits, 1);
    assert_eq!(
        driver.transfer_ops().last(),
        Some(&FakeTransferOp::Complete { transfer })
    );
}

#[test]
fn bind_refuses_devices_below_sm_80_and_accepts_sm_80_or_higher() {
    let mut turing = device();
    turing.compute_capability = (7, 5);
    let mut driver = FakeCudaDriver::with_devices(vec![turing]);
    let error = driver.bind(0).unwrap_err();
    assert_eq!(error.class, CudaErrorClass::Unsupported);
    assert_eq!(driver.bound_ordinal(), None);
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "compute_capability" && value == "7.5"),
        "expected compute_capability=7.5 arg, got: {:?}",
        error.args
    );
    assert!(
        error
            .args
            .iter()
            .any(|(name, value)| *name == "min_compute_capability" && value == "8.0"),
        "expected min_compute_capability=8.0 arg, got: {:?}",
        error.args
    );

    let mut ampere = device();
    ampere.compute_capability = (8, 0);
    let mut driver = FakeCudaDriver::with_devices(vec![ampere]);
    driver.bind(0).unwrap();
    assert_eq!(driver.bound_ordinal(), Some(0));

    let mut blackwell = device();
    blackwell.compute_capability = (12, 0);
    let mut driver = FakeCudaDriver::with_devices(vec![blackwell]);
    driver.bind(0).unwrap();
    assert_eq!(driver.bound_ordinal(), Some(0));
}

#[test]
fn halo_fixture_is_opt_in_and_rejects_invalid_windows_without_writes() {
    let mut driver = bound();
    let image = include_str!("../../../fixtures/halo_copy.ptx");
    let plain = image.replace("// fake-cuda: halo-copy-v1", "// ordinary PTX");
    let entries = ["consume_halo".to_owned()];
    let ordinary = driver.load_module(plain.as_bytes(), &entries).unwrap();
    let marked = driver.load_module(image.as_bytes(), &entries).unwrap();
    let buffer = driver.alloc(96).unwrap();
    let initial: Vec<u8> = (0..96).collect();
    driver.write(buffer, 0, &initial).unwrap();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 16,
        span: 64,
    });
    let origin = [0u8; 16];
    let mut range = [0u8; 8];
    range[4..].copy_from_slice(&2u32.to_le_bytes());
    driver
        .launch(
            ordinary.id,
            "consume_halo",
            &[binding, DriverArg::Bytes(&range), DriverArg::Bytes(&origin)],
            [1; 3],
            [1; 3],
        )
        .unwrap();
    assert_eq!(driver.read(buffer, 0, 96).unwrap(), initial);
    let mut invalid_range = [0u8; 8];
    invalid_range[..4].copy_from_slice(&1u32.to_le_bytes());
    invalid_range[4..].copy_from_slice(&3u32.to_le_bytes());
    let err = driver
        .launch(
            marked.id,
            "consume_halo",
            &[
                binding,
                DriverArg::Bytes(&invalid_range),
                DriverArg::Bytes(&origin),
            ],
            [1; 3],
            [1; 3],
        )
        .unwrap_err();
    assert_eq!(err.class, CudaErrorClass::Rejected);
    assert_eq!(driver.read(buffer, 0, 96).unwrap(), initial);
    driver
        .launch(
            marked.id,
            "consume_halo",
            &[binding, DriverArg::Bytes(&range), DriverArg::Bytes(&origin)],
            [1; 3],
            [1; 3],
        )
        .unwrap();
    let actual = driver.read(buffer, 0, 96).unwrap();
    assert_eq!(&actual[..16], &initial[..16]);
    assert_eq!(
        &actual[16..48],
        &initial[48..80].iter().map(|b| b ^ 0xa5).collect::<Vec<_>>()
    );
    assert_eq!(&actual[48..], &initial[48..]);
}
