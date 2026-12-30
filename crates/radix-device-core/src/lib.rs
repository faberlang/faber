//! Radix device-core: the platform-neutral device runtime facade.
//!
//! This crate defines the backend-agnostic device vocabulary and runtime
//! contract; concrete drivers live in `radix-device-cpu`, `radix-device-metal`,
//! `radix-device-cuda`, `radix-device-amd`, and `radix-device-cluster`.
//!
//! Surface:
//!
//! - identity/discovery/partition vocabulary ([`device_identity`],
//!   [`discovery`], [`partition`]) with the one byte
//!   [`partition::MemoryBudget`] (review ruling 3);
//! - [`backend::DeviceClass`] extending [`backend::DeviceBackend`] with the
//!   CPU class;
//! - [`device_handle::DeviceHandle`] carrying device **and** partition
//!   identity (the review's rule-16 fix);
//! - [`error::HostError`]/[`error::HostResult`] (the surviving kernel error
//!   vocabulary);
//! - [`runtime::DeviceRuntime`] — compile / alloc / `wrap_mapped` / write /
//!   range-limited read / launch / sync / release / stats, per-launch ids;
//! - [`registry::DeviceRegistry::open`] — discovery, then implicit local
//!   admission binding one logical device to exactly one partition, and
//!   [`registry::DeviceRegistry::open_partitioned`] spanning the CPU class
//!   over N virtual partitions (rule 18).
//!
//! Laws: std-only runtime library; never depends on
//! compiler crates (`radix-mir`, `radix-program`, …), the `faber` crate, or
//! platform GPU SDKs. [`runtime::MappedRegion`] is an opaque contract type.

#![allow(
    clippy::module_name_repetitions,
    reason = "type names are the ported coordinator vocabulary (partition::PartitionState, device_handle::DeviceHandle, …); renaming would break the donor parity this port pins"
)]

pub mod backend;
pub mod buffer_pool;
pub mod cluster_plan;
pub mod device_handle;
pub mod device_identity;
pub mod discovery;
pub mod dylib;
pub mod error;
pub mod gated_dispatch;
pub mod mesh;
pub mod owner_groups;
pub mod partition;
pub mod policy;
pub(crate) mod range_set;
pub mod registry;
pub mod runtime;
pub mod session;
pub mod session_backing;
pub mod span;
pub mod stream;

pub use backend::{DeviceBackend, DeviceClass};
pub use device_handle::{DeviceHandle, DeviceHandleKind};
pub use error::{HostError, HostResult};

#[cfg(test)]
#[path = "fake_runtime_test.rs"]
pub(crate) mod fake_runtime;
