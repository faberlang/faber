//! Cranelift host/device ABI symbol catalogue, shared word-bit IR helpers, and
//! capability/lowering contracts shared across `radix-mir-clif-{lower,kernel}` and
//! `radix-mir-clif`.

/// Runtime import signatures, tagged payload conventions and entry symbol names.
///
/// These declarations describe the matching `runtime/clif` ABI; they do not load or call it.
pub mod abi;
mod abi_device_packed;
#[doc(hidden)]
pub mod device_route;
#[doc(hidden)]
pub mod generator_materialization;
#[doc(hidden)]
pub mod opaque_map;
#[doc(hidden)]
pub mod test_support;
#[doc(hidden)]
pub mod word_bit;

/// The late-decline shape of a value entry that returns no value (a unit result).
pub const NO_VALUE_SHAPE: &str = "value entry returns no value";

pub use device_route::{
    DeviceRoute, device_reachability_edges, device_reachable_from_entries, reachable_from,
    reachable_from_entries_with_device, reachable_from_with_device,
};
pub use generator_materialization::{finite_pure_generator_source, generator_can_be_materialized};
