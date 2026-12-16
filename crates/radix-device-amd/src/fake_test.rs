use super::*;
use crate::driver::{BufferBinding, DriverArg};

/// A three-buffer kernel with one runtime extent, as the emitter declares it:
/// pointers are 8 bytes, the extent is a 4-byte scalar. Plus a parameterless
/// entry and one with odd widths.
fn emitted() -> Vec<u8> {
    stand_in_code_object(&[
        ("elementwise_add", &[8, 8, 8, 4]),
        ("bare", &[]),
        ("packed", &[24, 1, 2]),
    ])
}

fn device_of(ordinal: u32, gcn_arch: &str, warp_size: u32) -> AmdDeviceInfo {
    AmdDeviceInfo {
        ordinal,
        name: "fake".into(),
        uuid: "00000000-0000-0000-0000-000000000000".into(),
        pci_bus_id: format!("0000:{:02x}:00.0", 0xc1 + ordinal),
        gcn_arch: gcn_arch.into(),
        total_bytes: 1 << 20,
        compute_units: 304,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 65_536,
        shared_memory_max_bytes: 65_536,
        warp_size,
        integrated: false,
        driver_version: 60_443_484,
        degraded: None,
    }
}

fn device() -> AmdDeviceInfo {
    device_of(0, "gfx942", 64)
}

fn bound() -> FakeAmdDriver {
    let mut driver = FakeAmdDriver::with_devices(vec![device()]);
    driver.bind(0).unwrap();
    driver
}

fn loaded(driver: &mut FakeAmdDriver) -> LoadedModule {
    driver
        .load_module(&emitted(), &["elementwise_add".to_owned()])
        .unwrap()
}

#[test]
fn stand_in_signatures_read_scalar_array_and_empty_parameter_lists() {
    let signatures = stand_in_entry_signatures(&emitted()).unwrap();
    assert_eq!(
        signatures["elementwise_add"].param_sizes,
        [8, 8, 8, 4],
        "three pointers and one 32-bit extent"
    );
    assert_eq!(signatures["bare"].param_sizes, Vec::<u32>::new());
    assert_eq!(
        signatures["packed"].param_sizes,
        [24, 1, 2],
        "a parameter is its byte count"
    );
}

#[test]
fn an_image_that_is_neither_a_code_object_nor_a_stand_in_is_rejected() {
    for image in [
        &b"not a module"[..],
        b".version 8.7\n.target sm_80\n.visible .entry add()\n{ ret; }",
        &[0xff, 0xfe, 0x00],
        b"AMDGCN-STAND-IN 1\nentry add eight\n",
        b"AMDGCN-STAND-IN 1\nkernel add 8\n",
    ] {
        let error = stand_in_entry_signatures(image).unwrap_err();
        assert_eq!(error.class, AmdErrorClass::Rejected);
        let mut driver = bound();
        assert_eq!(
            driver
                .load_module(image, &["add".to_owned()])
                .unwrap_err()
                .class,
            AmdErrorClass::Rejected
        );
    }
}

#[test]
fn a_declared_entry_missing_from_the_module_is_rejected() {
    let mut driver = bound();
    let error = driver
        .load_module(&emitted(), &["missing".to_owned()])
        .unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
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
        AmdErrorClass::Rejected
    );
}

#[test]
fn capacity_exhaustion_is_out_of_memory_and_leaves_the_driver_usable() {
    let mut driver = bound().with_capacity(16);
    let first = driver.alloc(12).unwrap();
    assert_eq!(
        driver.alloc(8).unwrap_err().class,
        AmdErrorClass::OutOfMemory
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
fn binding_probe() -> Vec<u8> {
    stand_in_code_object(&[("pair", &[8, 8]), ("scalar", &[4])])
}

#[test]
fn fake_launch_records_buffer_bindings() {
    let mut driver = bound();
    let module = driver
        .load_module(&binding_probe(), &["pair".to_owned(), "scalar".to_owned()])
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
    let launch = |driver: &mut FakeAmdDriver, args: &[DriverArg<'_>]| {
        driver.launch(module.id, "elementwise_add", args, [1, 1, 1], [1, 1, 1])
    };

    let too_few = launch(&mut driver, &[binding]).unwrap_err();
    assert_eq!(too_few.class, AmdErrorClass::Rejected);

    let wrong_width = launch(
        &mut driver,
        &[binding, binding, binding, DriverArg::Bytes(&wide_extent)],
    )
    .unwrap_err();
    assert_eq!(wrong_width.class, AmdErrorClass::Rejected);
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
    assert_eq!(short_for_pointer.class, AmdErrorClass::Rejected);

    // A buffer cannot bind a 4-byte parameter.
    let buffer_for_extent = launch(&mut driver, &[binding, binding, binding, binding]).unwrap_err();
    assert_eq!(buffer_for_extent.class, AmdErrorClass::Rejected);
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
    assert_eq!(error.class, AmdErrorClass::Rejected);
}

#[test]
fn an_injected_context_loss_poisons_every_later_call() {
    let fault = AmdError::new(AmdErrorClass::ContextLost, "illegal address");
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
    assert_eq!(driver.sync().unwrap_err().class, AmdErrorClass::ContextLost);
    assert_eq!(
        driver.alloc(4).unwrap_err().class,
        AmdErrorClass::ContextLost,
        "the context does not come back"
    );
}

/// A real code object from the AMDGPU back-end (`fixtures/scale_noop.ll`,
/// built for gfx942): the fake reads its kernel metadata exactly as the system
/// driver does.
use crate::codeobject::tests::FIXTURE;

#[test]
fn a_real_code_object_loads_with_its_explicit_signature_and_launches() {
    let mut driver = bound();
    let module = driver
        .load_module(FIXTURE, &["scale".to_owned(), "noop".to_owned()])
        .unwrap();
    assert_eq!(module.entries["scale"].param_sizes, [8, 8, 4, 8]);
    assert_eq!(module.entries["noop"].param_sizes, Vec::<u32>::new());
    let buffer = driver.alloc(1024).unwrap();
    let binding = DriverArg::Buffer(BufferBinding {
        handle: buffer,
        offset: 0,
        span: 1024,
    });
    let n = 256_u32.to_ne_bytes();
    let extent = 256_u64.to_ne_bytes();
    driver
        .launch(
            module.id,
            "scale",
            &[
                binding,
                binding,
                DriverArg::Bytes(&n),
                DriverArg::Bytes(&extent),
            ],
            [4, 1, 1],
            [64, 1, 1],
        )
        .unwrap();
    // The hidden compiler arguments are not the caller's to supply.
    let hidden_included = driver.launch(
        module.id,
        "scale",
        &[binding, binding, DriverArg::Bytes(&n)],
        [1, 1, 1],
        [1, 1, 1],
    );
    assert_eq!(hidden_included.unwrap_err().class, AmdErrorClass::Rejected);
    assert_eq!(driver.launches().len(), 1);
}

#[test]
fn a_code_object_for_another_processor_is_refused_naming_both() {
    let mut driver = FakeAmdDriver::with_devices(vec![device_of(0, "gfx1100", 32)]);
    driver.bind(0).unwrap();
    let error = driver
        .load_module(FIXTURE, &["scale".to_owned()])
        .unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    assert!(
        error
            .args
            .contains(&("code_object_processor", "gfx942".to_owned()))
    );
    assert!(
        error
            .args
            .contains(&("device_processor", "gfx1100".to_owned()))
    );
    assert_eq!(driver.live_handles(), 0);

    // The same device with feature flags on its arch name still matches.
    let mut driver = FakeAmdDriver::with_devices(vec![device_of(0, "gfx942:sramecc+:xnack-", 64)]);
    driver.bind(0).unwrap();
    driver.load_module(FIXTURE, &["scale".to_owned()]).unwrap();
}

#[test]
fn a_real_code_object_missing_a_declared_entry_is_rejected() {
    let mut driver = bound();
    let error = driver
        .load_module(FIXTURE, &["scale".to_owned(), "absent".to_owned()])
        .unwrap_err();
    assert_eq!(error.class, AmdErrorClass::Rejected);
    assert_eq!(driver.live_handles(), 0);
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
        assert_eq!(error.class, AmdErrorClass::Rejected, "offset {misaligned}");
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
