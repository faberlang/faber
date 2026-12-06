//! Binding-level initialization lattice for definite-assignment analysis.
//!
//! `passes/definite_assignment.rs` owns the HIR walk, binding-to-state map,
//! choice of incoming paths, and diagnostics. This module only defines states
//! and their pure merge: a read is definitely initialized only when every
//! represented path assigned the binding. It does not establish which paths
//! actually reach a join, track fields separately, or decide write-once or
//! optional-parameter policy. No arena, mutable side table, diagnostics, or I/O
//! is involved here.

/// Initialization knowledge for one binding at an analysis point.
///
/// The default is `Unassigned`. This value carries no binding ID; the analysis
/// stores it under a root `DefId` and joins states only for that same binding.
/// `MaybeAssigned` cannot justify a read or prove that no prior write occurred.
/// These states summarize the caller's modeled paths, not a count of writes;
/// assigning an already initialized binding does not require a fourth state.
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
    /// including when joined with itself. Joins are commutative, associative,
    /// and idempotent, so incoming-path order does not affect the result.
    ///
    /// There is no unreachable-state sentinel or identity element: in particular,
    /// `Unassigned` is a real incoming-path fact, not an empty accumulator. Fold
    /// nonempty path lists starting with their first state. A caller seeking a
    /// reachability-aware result must exclude paths that cannot reach the join;
    /// this operation does not filter them.
    #[must_use]
    pub fn join_paths(self, other: Self) -> Self {
        match (self, other) {
            (Self::Assigned, Self::Assigned) => Self::Assigned,
            (Self::Unassigned, Self::Unassigned) => Self::Unassigned,
            _ => Self::MaybeAssigned,
        }
    }
}

/// Whether a binding still owns a failable promise on a modeled path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromiseState {
    Pending,
    Consumed,
}

/// Unlike definite initialization, an obligation survives if *any* path has it.
/// An absent binding is the identity, not an uninitialized path.
#[must_use]
pub fn join_pending(a: Option<PromiseState>, b: Option<PromiseState>) -> Option<PromiseState> {
    match (a, b) {
        (Some(PromiseState::Pending), _) | (_, Some(PromiseState::Pending)) => {
            Some(PromiseState::Pending)
        }
        (Some(PromiseState::Consumed), _) | (_, Some(PromiseState::Consumed)) => {
            Some(PromiseState::Consumed)
        }
        (None, None) => None,
    }
}
