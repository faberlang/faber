//! Platform-independent regression tests for the widened fault arena,
//! eliminating mid-decode pipeline drains on 100k+ launch decode loops.

use super::fault::{FAULT_ARENA_BYTES, FaultChannel};
use super::*;
use radix_device_core::error::E_DEVICE_KERNEL_FAULT;
use radix_device_core::partition::MemoryBudget;
use radix_device_core::registry::{DeviceRegistry, DeviceSelection};
use radix_device_cuda::{CudaDeviceInfo, CudaRuntime, FakeCudaDriver};

fn fake_cuda_session() -> DeviceSession {
    let driver = FakeCudaDriver::with_devices(vec![CudaDeviceInfo {
        ordinal: 0,
        name: "fake-fault".into(),
        uuid: "00000000-0000-0000-0000-000000000002".into(),
        total_bytes: 1 << 28,
        compute_capability: (12, 0),
        sm_count: 48,
        max_threads_per_block: 1024,
        shared_memory_min_bytes: 49_152,
        shared_memory_max_bytes: 101_376,
        warp_size: 32,
        integrated: false,
        driver_version: 13_030,
        degraded: None,
    }]);
    let mut registry = DeviceRegistry::new();
    registry.register(Box::new(CudaRuntime::new(driver)));
    DeviceSession::open(
        &mut registry,
        DeviceSelection::Auto,
        MemoryBudget::new(1 << 26),
    )
    .expect("fake cuda session")
}

#[test]
fn fault_arena_holds_100k_plus_kir_launches_without_mid_decode_drain() {
    assert!(
        FAULT_ARENA_BYTES >= 4 << 20,
        "fault arena must be at least 4 MiB to hold >100k 32-byte KIR records"
    );
    let mut session = fake_cuda_session();
    let mut channel = FaultChannel::new();
    const DECODE_LAUNCHES: u64 = 100_000;

    for seq in 0..DECODE_LAUNCHES {
        assert!(
            !channel.needs_kir_delivery_first(1),
            "unexpected mid-decode fault-arena drain at launch {seq}"
        );
        let reservation = channel
            .reserve_kir(&mut session, "decode_step", 0)
            .expect("reserve KIR fault record");
        channel.enqueue_one(
            MirFunctionId(1),
            "decode_step",
            Span::new(1, 5),
            reservation,
            LaunchId::new(seq + 1),
        );
    }

    assert!(channel.has_pending());
    let mut settled = true;
    let delivered = channel
        .deliver_tracked(&mut session, &mut settled)
        .expect("end-of-decode delivery");
    assert!(delivered.is_none());
    assert!(settled, "clean all-zero arena skips clear_range");
    assert!(!channel.has_pending());

    // Fill all the way to capacity (131,072 32-byte KIR records for 4 MiB) and
    // verify the capacity boundary only triggers after the full arena is consumed.
    let capacity_records = FAULT_ARENA_BYTES / 32;
    for seq in 0..capacity_records {
        assert!(!channel.needs_kir_delivery_first(1));
        let reservation = channel
            .reserve_kir(&mut session, "decode_step", 0)
            .expect("reserve up to full capacity");
        channel.enqueue_one(
            MirFunctionId(1),
            "decode_step",
            Span::new(1, 5),
            reservation,
            LaunchId::new(seq + 1),
        );
    }
    assert!(
        channel.needs_kir_delivery_first(1),
        "launch past capacity {capacity_records} must trigger delivery"
    );
    let delivered = channel
        .deliver_tracked(&mut session, &mut settled)
        .expect("capacity boundary delivery");
    assert!(delivered.is_none());
    assert!(!channel.needs_kir_delivery_first(1));
}

#[test]
fn fault_channel_delivers_fault_after_clean_recycle_with_reused_queue() {
    let mut session = fake_cuda_session();
    let mut channel = FaultChannel::new();

    // First clean batch populates pending + pending_scratch.
    for seq in 0..64 {
        let reservation = channel
            .reserve_kir(&mut session, "step", 0)
            .expect("reserve");
        channel.enqueue_one(
            MirFunctionId(2),
            "step",
            Span::new(10, 20),
            reservation,
            LaunchId::new(seq + 1),
        );
    }
    let mut settled = true;
    assert!(
        channel
            .deliver_tracked(&mut session, &mut settled)
            .expect("clean delivery")
            .is_none()
    );
    assert!(settled);

    // Second batch records a KIR bounds fault on launch #3 (index 2).
    channel.set_call(Some(77));
    for seq in 0..5 {
        let reservation = channel
            .reserve_kir(&mut session, "step", 0)
            .expect("reserve");
        if seq == 2 {
            let mut bytes = [0u8; 32];
            bytes[..4].copy_from_slice(&radix_kir::FAULT_FATAL_BOUNDS.to_le_bytes());
            bytes[8..16].copy_from_slice(&9u64.to_le_bytes()); // lane 8 (1-based)
            session
                .write(reservation.arena, reservation.offset, &bytes)
                .expect("write fault record");
        }
        channel.enqueue_one(
            MirFunctionId(2),
            "step",
            Span::new(30, 40),
            reservation,
            LaunchId::new(100 + seq),
        );
    }
    let delivered = channel
        .deliver_tracked(&mut session, &mut settled)
        .expect("fault delivery")
        .expect("expected fatal fault");
    assert!(!settled, "nonzero fault record queues clear_range");
    let Delivered::Fatal(error) = delivered else {
        panic!("expected fatal fault");
    };
    assert_eq!(error.issue, E_DEVICE_KERNEL_FAULT);
    assert_eq!(error.span, Span::new(30, 40));
    assert_eq!(error.arg("kernel"), Some("step"));
    assert_eq!(error.arg("lane"), Some("8"));
    assert_eq!(error.arg("call"), Some("77"));
}
