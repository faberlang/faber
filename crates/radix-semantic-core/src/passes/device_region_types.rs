//! Pure structural capture and launch summary types for `fac machina` device regions.

use radix_hir::DefId;
use radix_types::TypeId;

/// Owned display data for a typed outer binding used by a region.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionBinding {
    /// Name resolved with the analyzed module's interner; not qualified for cross-module lookup.
    pub name: String,
    /// Source-style type text.
    pub ty: String,
}

/// Structural capture and launch summary used by `kernel_requirements` for one region.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RegionFacts {
    /// Captures with no recognized write; preserves their relative first-use order.
    pub inputs: Vec<RegionBinding>,
    /// Captures with a rooted store, copy-into, increment/decrement, or `mut`/`own` argument.
    pub in_outs: Vec<RegionBinding>,
    /// Call sites at loop depth one and with no enclosing `si`/`discerne` guard in the walk.
    pub loop_launches: u32,
    /// Call sites at loop depth one beneath a `si`/`discerne`; guards outside the loop count too.
    pub guarded_launches: u32,
    /// Call sites at loop depth zero, including guarded sites.
    pub other_launches: u32,
    /// Every admitted typed capture, in first-use order, for runtime-extent requirement binding.
    pub captured: Vec<(DefId, TypeId)>,
}
