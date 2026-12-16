//! Device-handle tests: the rule-16 fix (the handle carries device **and**
//! partition identity), kind vocabulary, and the donor's buffer-length
//! accessor.

use crate::backend::{DeviceBackend, DeviceClass};
use crate::device_handle::{DeviceHandle, DeviceHandleKind};
use crate::device_identity::PhysicalDeviceId;
use crate::partition::VirtualDevicePartitionId;

fn handle(kind: DeviceHandleKind) -> DeviceHandle {
    DeviceHandle {
        class: DeviceClass::Backend(DeviceBackend::Metal),
        kind,
        id: 7,
        device: PhysicalDeviceId::metal("registry-1"),
        partition: VirtualDevicePartitionId::new(3),
    }
}

/// The handle carries device and partition identity end to end — the
/// donor's rule-16 gap (a handle with no identity) is fixed at this facade.
#[test]
fn handle_carries_device_and_partition_identity() {
    let h = handle(DeviceHandleKind::Buffer { len_bytes: 128 });

    assert_eq!(h.class, DeviceClass::Backend(DeviceBackend::Metal));
    assert_eq!(h.id, 7);
    assert_eq!(h.device, PhysicalDeviceId::metal("registry-1"));
    assert_eq!(h.partition, VirtualDevicePartitionId::new(3));
    assert_eq!(h.partition.to_string(), "vp:3");
}

/// Kind vocabulary: stable diagnostic spellings, and the byte length is a
/// buffer-only fact.
#[test]
fn kind_spellings_and_lengths() {
    assert_eq!(DeviceHandleKind::Module.spelling(), "module");
    assert_eq!(
        DeviceHandleKind::Buffer { len_bytes: 8 }.spelling(),
        "buffer"
    );

    let module = handle(DeviceHandleKind::Module);
    assert_eq!(module.len_bytes(), None);

    let buffer = handle(DeviceHandleKind::Buffer { len_bytes: 256 });
    assert_eq!(buffer.len_bytes(), Some(256));
}

/// A handle is a carrier, never a payload: the vocabulary exposes identity
/// and kind only — no tensor bytes, module text, or shapes ride the handle.
#[test]
fn handle_is_a_carrier_never_a_payload() {
    let h = handle(DeviceHandleKind::Buffer { len_bytes: 64 });
    let same = handle(DeviceHandleKind::Buffer { len_bytes: 64 });
    let other_partition = DeviceHandle {
        partition: VirtualDevicePartitionId::new(4),
        ..handle(DeviceHandleKind::Buffer { len_bytes: 64 })
    };

    assert_eq!(h, same);
    // Partition identity participates in equality: the same object id on a
    // different partition is a different handle.
    assert_ne!(h, other_partition);
}
