//! Shared device identity, composition checks, and conservative MIR lowerability policy.
//!
//! HIR-derived definition roles and explicit per-function metadata enter through `roles`; consumers
//! must keep them in the same identity namespace as the MIR program. A role describes device work,
//! not necessarily a launchable entry: visibility and metadata determine launch admission
//! separately. `safe` classifies validated MIR with its validation/layout context and device facts,
//! returning lowerability gaps for unsupported host-only or device shapes before target-specific
//! emission. Passing that gate does not prove backend availability or successful device execution.
//!
//! `companion` owns the primal-to-derivative relation map and the lossless row and selection types;
//! `crate::device_semantics` re-exports those types for its sidecar. `fragments` reports calls or
//! symbols left after composition for role-aware validation and emission guards. Missing roles
//! cannot be reconstructed by those guards; callers must carry them across lowering and linking.
//! Structured CFG admission lives in `crate::structurize`, composition in `radix-mir-lower`, and
//! launch/resource construction in `crate::device_program`, not in this facade.
//!
//! These APIs inspect or construct in-memory facts; they do not launch kernels, invoke toolchains,
//! or write files. Rejection is returned as gap/error data. Annotation lookups require the matching
//! interner and can panic on invalid symbols; companion insertion also has an explicitly panicking
//! convenience method. Each re-export retains its owning module's contract.
//!
//! A consumer normally collects composition or entry roles, attaches explicit function metadata,
//! then applies the relevant checks to the same program snapshot. Those role maps are not
//! interchangeable: composition must see private helpers, while launch selection must not promote
//! them. Attaching metadata restores its full composition role without a visibility filter; use
//! the metadata's `entry_role` when selecting entries. The target-entry lowerability classifier
//! relaxes host-owned tensor layouts; it neither selects entries nor transfers storage.

mod companion;
mod fragments;
mod result_aggregation;
mod roles;
mod safe;

/// Owned companion map, compact routing rows, derivative kinds, and insertion errors.
pub use companion::*;
/// Composition-survivor records, stable issue identity, and role-aware rejection scans.
pub use fragments::{
    FragmentSurvivor, FragmentSurvivorKind, NUCLEUM_FRAGMENT_SURVIVED,
    first_surviving_fragment_call, reject_nucleum_fragment_survivors, surviving_nucleum_fragments,
};
/// Structural result-aggregation recognition and its slot sets; owned by `result_aggregation`.
pub use result_aggregation::*;
/// Device roles, metadata contexts, and HIR/imported-entry role selection, defined in `roles`.
pub use roles::*;
/// Conservative lowerability classifiers for ordinary and target-entry policy, defined in `safe`.
pub use safe::*;

#[cfg(test)]
mod safe_cfg_test;
#[cfg(test)]
mod tests;
