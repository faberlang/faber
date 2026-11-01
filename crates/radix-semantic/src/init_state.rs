//! Binding-level initialization lattice for definite-assignment analysis.
//!
//! `passes/definite_assignment.rs` owns the HIR walk, binding-to-state map,
//! reachability decisions, and diagnostics. This module only defines states and
//! the pure merge operation for incoming paths: a read is definitely initialized
//! only when every represented path assigned the binding. It neither tracks
//! fields separately nor decides write-once or optional-parameter policy.
//! No arena, mutable side table, diagnostics, or I/O is involved here.

/// Initialization knowledge for one binding at an analysis point.
///
/// The default is `Unassigned`. This value carries no binding ID; the analysis
/// stores it under a root `DefId` and joins states only for that same binding.
/// `MaybeAssigned` cannot justify a read or prove that no prior write occurred.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum InitState {
    /// No represented incoming path has assigned the binding.
    #[default]
    Unassigned,

    /// Every represented incoming path has assigned the binding.
    Assigned,

    /// Assignment is possible but not definite across incoming paths; not safe to read.
    MaybeAssigned,
}

impl InitState {
    /// Whether the state proves initialization on every represented path.
    /// Only `Assigned` qualifies. Binding-specific exemptions such as `sponte`
    /// are the caller's policy, not part of this predicate.
    #[must_use]
    pub fn is_definitely_initialized(self) -> bool {
        matches!(self, Self::Assigned)
    }

    /// Merge two path states at a control-flow join.
    ///
    /// A binding is definitely initialized after the join iff it was definitely
    /// initialized on every incoming path. `Unassigned ∧ Unassigned` stays
    /// `Unassigned` (preserves the pre-join state of untouched bindings); any
    /// mixed pair degrades to `MaybeAssigned`. `MaybeAssigned` is absorbing,
    /// including when joined with itself. The caller must exclude paths that
    /// do not reach the join; this operation has no unreachable-state sentinel.
    #[must_use]
    pub fn join_paths(self, other: Self) -> Self {
        match (self, other) {
            (Self::Assigned, Self::Assigned) => Self::Assigned,
            (Self::Unassigned, Self::Unassigned) => Self::Unassigned,
            _ => Self::MaybeAssigned,
        }
    }
}
