//! Shared callable, runtime-helper, and device-kernel ABI facts derived from MIR.
//!
//! This module connects execution-shaped MIR to target-neutral signatures, resource reflection,
//! host launch descriptions, and fault metadata. It does not lower HIR, validate an entire MIR
//! program, choose target syntax, or launch tools/devices. A signature describes admitted calling
//! shapes; reflection describes their layout and launch facts; a launch plan orders the resources
//! for a host. None of these records is a `ValidatedMir` proof token or a device-support guarantee.
//!
//! Inputs are MIR functions and the matching validation type/index/layout/field tables, with an
//! interner where source names or throw text are needed. Local IDs belong to a function; semantic
//! and index IDs belong to those arenas. Signatures and reflection must stay attached to the same
//! snapshot, including after package identity remapping. Callers must supply valid arena IDs and
//! terminating type aliases; these analyses are not a recovery boundary for malformed tables.
//! Unsupported ABI shapes and layout/count failures return `MirAbiError`; optional analyses also
//! use `None` or empty collections for inapplicable or unrecognized forms, as their APIs document.
//! These routines construct in-memory facts without emitting diagnostics or performing I/O.
//!
//! `types.rs` owns callable/runtime vocabulary; `signature.rs` recognizes kernel forms and assigns
//! resources. `resource.rs` resolves element/count/layout facts, while `contract.rs` and
//! `broadcast.rs` derive collection shape/dispatch obligations. `kernel_vocabulary.rs` owns the
//! tile, lane, reduction-layout, row-admission, attention-kind, and decode-selection constants the
//! signature and contract are built from; `recipe_shape.rs` owns the transformer shape readers,
//! row-call layout, epsilon representation, and layer-norm admission they share with the plan
//! builders. `reflection.rs` assembles those
//! facts for consumers; `launch.rs` projects host descriptors and checks graphics-stage agreement.
//! `lane_index.rs`, `throw_sites.rs`, and `d64_fault.rs` identify checks/faults that signature and
//! reflection must enumerate consistently. MIR validation lives in [`crate::validate`]; emitters
//! and product hosts consume these facts after establishing their own supported forms and limits.

mod broadcast;
mod checked_sites;
mod contract;
mod d64_fault;
mod error;
mod expanded_return;
pub mod kernel_vocabulary;
mod lane_index;
mod launch;
pub mod recipe_shape;
mod reflection;
mod resource;
mod result;
#[doc(hidden)]
pub use result::coordinate_tuple;
mod signature;
#[cfg(test)]
#[path = "mod_test.rs"]
mod tests;
mod throw_sites;
mod types;

/// Typed rank-extension broadcast facts and their MIR resolver; owned by `broadcast.rs`.
pub use broadcast::*;
/// Compiler-inserted run-time check sites (store traps, failable conversions, panics).
pub use checked_sites::{CheckedSite, CheckedSiteKind, checked_site_text, checked_sites};
/// Collection-operation dispatch contracts and shared classification; owned by `contract.rs`.
pub use contract::*;
/// Decimal fault classification and shared fault text; owned by `d64_fault.rs`.
pub use d64_fault::{D64_FAULT_TEXT, d64_fault_site, is_d64_type};
/// Structured ABI refusal surface; owned by `error.rs`.
pub use error::*;
/// Guard selection, fault-site forms, and transfer-slice analysis; owned by `lane_index.rs`.
pub use lane_index::{
    IndexGuard, LaneIndexProof, LaneReadMap, LaneWriteMap, LaneWriteSelector, UnprovenIndex,
    UnprovenVectorIndex, lane_identity_sum, lane_read_maps, lane_write_maps, unproven_indexes,
    unproven_vector_indexes,
};
/// Host launch/graphics descriptions and descriptor projections; owned by `launch.rs`.
pub use launch::*;
/// Kernel resource, layout, count, and grid facts, including the runtime-count sentinel;
/// owned by `resource.rs`.
pub use resource::*;
/// Kernel result layout and its presence carrier; owned by `result.rs`.
pub use result::*;
/// Kernel form recognition and parameter-copy alias analysis; owned by `signature.rs`.
pub use signature::{ParameterAliases, grid_reduce_helper_tensors, same_output_domain};
/// Signature assembly details shared within MIR, not additional public entry recognition APIs.
pub use signature::{
    append_gather_axis_extent_resources, append_matmul_runtime_extent_resources,
    append_tensor_axis_extent_resources, grid_reduce_node, grid_reduce_partial_layout, scan_node,
    scan_partial_layout,
};
/// Constant-throw site recovery in MIR order; owned by `throw_sites.rs`.
pub use throw_sites::{ThrowSite, throw_sites};

/// Builtin/axis vocabulary owned by `radix-types` and also exposed at the crate root.
pub use radix_mir_core::{MirKernelAxis, MirKernelBuiltin};

/// Callable/runtime and aggregate reflection carriers; owned by `types.rs`.
pub use types::*;
