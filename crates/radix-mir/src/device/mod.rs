//! Shared device identity, composition checks, and conservative MIR lowerability policy.

mod safe;

/// Owned companion map, composition survivors, result-aggregation slots, and device roles
/// re-exported from `radix-mir-core`.
pub use radix_mir_core::device::*;
/// Borrowed device-facing view of a lowered MIR unit re-exported from `radix-mir-validate`.
pub use radix_mir_validate::MirDeviceUnitView;
/// Conservative lowerability classifiers for ordinary and target-entry policy, defined in `safe`.
pub use safe::*;

#[cfg(test)]
mod fragments_test;
#[cfg(test)]
mod safe_cfg_test;
#[cfg(test)]
mod tests;
