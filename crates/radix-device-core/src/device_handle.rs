//! Opaque device-handle carriers (donor port + rule-16 identity fix,
//! gpu-reset C1-b).
//!
//! A handle is a **carrier, not a payload**: it names the device class, the kind,
//! the session-local opaque id, and — new in this port, the review's
//! rule-16 fix — the bound device and partition identity, so every device
//! object is attributable end to end. Tensor bytes, module text, and shapes
//! never travel inside a handle; they live in the owning session's
//! registry. A released id can never launch or be read back.
//!
//! The donor's `Valor` control-frame impls did not port: wire serialization
//! is bucket (d) and this crate never depends on the `faber` crate.

use crate::backend::DeviceClass;
use crate::device_identity::PhysicalDeviceId;
use crate::partition::VirtualDevicePartitionId;

/// What kind of device object an opaque handle names.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DeviceHandleKind {
    /// A compiled module (MSL or PTX image loaded by the driver).
    Module,
    /// A device buffer of the given byte length.
    Buffer {
        /// Allocated byte length on the device.
        len_bytes: u64,
    },
}

impl DeviceHandleKind {
    /// Stable diagnostic spelling (`"module"` / `"buffer"`).
    #[must_use]
    pub const fn spelling(self) -> &'static str {
        match self {
            Self::Module => "module",
            Self::Buffer { .. } => "buffer",
        }
    }
}

/// Opaque runtime-owned handle identity carried across control boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct DeviceHandle {
    /// The device class that owns the underlying device object.
    pub class: DeviceClass,
    /// What kind of device object the id names.
    pub kind: DeviceHandleKind,
    /// Session-local opaque id (allocated by the owning session's registry).
    pub id: u64,
    /// The bound physical device (rule 16: the handle carries device
    /// identity; the donor handle did not).
    pub device: PhysicalDeviceId,
    /// The partition this object draws from (rule 16: the handle carries
    /// partition identity).
    pub partition: VirtualDevicePartitionId,
}

impl DeviceHandle {
    /// The byte length of a buffer handle; `None` for modules.
    #[must_use]
    pub const fn len_bytes(&self) -> Option<u64> {
        match self.kind {
            DeviceHandleKind::Module => None,
            DeviceHandleKind::Buffer { len_bytes } => Some(len_bytes),
        }
    }
}

#[cfg(test)]
#[path = "device_handle_test.rs"]
mod tests;
