//! Backend-neutral obligation identity for aspect verification.
//!
//! A [`HirAspectObligationId`] names one verification obligation: the aspect
//! kind, the HIR node that produced it (when there is one), and an ordinal
//! that keeps multiple obligations from the same node distinct. Coverage
//! summaries key check results by this identity. Everything here is plain
//! data with no behavior.

use crate::hir::HirId;

use super::{HirAspectKind, HirAspectRecord};

/// Uniquely identifies one verification obligation.
///
/// Combines the aspect kind, the originating HIR node (if any), and an
/// explicit ordinal so that multiple obligations from the same node remain
/// distinguishable.
///
/// Ids are stable within one report, not across compilations: the ordinal is
/// the record's position in the sorted report, and node ids are HIR-arena
/// identities of a single compilation run.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct HirAspectObligationId {
    /// Which aspect this obligation discharges.
    pub aspect: HirAspectKind,
    /// HIR node that produced the obligation, or `None` when the obligation
    /// summarizes the whole program instead of one node.
    pub node_id: Option<HirId>,
    /// Distinguishes multiple obligations raised from the same node.
    pub ordinal: usize,
}

/// Backend that a verifier uses to discharge obligations.
///
/// The tag travels on check results and coverage entries so callers can
/// aggregate or display them without depending on a concrete verifier type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirAspectBackendKind {
    /// External Lean toolchain (`lake`/`lean`); see `lean_checker`.
    Lean,
}

/// A typed view of an emit-ready verification record.
///
/// Wraps a report record together with its assigned obligation identity so
/// that backends can consume it without re-deriving the identity from
/// report structure. The in-tree Lean checker returns its results in report
/// order instead of consuming these pairs, so the type currently has no
/// in-tree producer; it is the intended hand-off shape for per-obligation
/// backend dispatch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectObligation {
    /// Identity under which a backend should discharge the obligation.
    pub id: HirAspectObligationId,
    /// The recognized record the obligation was derived from.
    pub record: HirAspectRecord,
}
