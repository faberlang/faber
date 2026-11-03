//! Module-facing access to structural HIR visitors and walkers.
//!
//! `radix_hir::visit` owns the hooks and recursive coverage; this module only re-exports them.
//! Traversal accepts HIR at any analysis stage and does not validate types or follow arena/side
//! table references. Overrides must call the matching walker when descent should continue.
//! Walk order is structural, not execution order; mutable visitors must preserve IDs and companion
//! facts or arrange their repair. The walkers provide no diagnostic/error channel or I/O of their
//! own: effects and stopping policy belong to each visitor. See `crate::hir` for lowering and
//! `crate::codegen` for consumers that require analyzed rather than merely traversable HIR.

/// Visitor traits and their matching walkers, owned and documented by `radix_hir::visit`.
/// Re-exporting adds no validation, scope tracking, or automatic repair after mutation.
pub use radix_hir::visit::*;
