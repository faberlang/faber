//! Backend-neutral obligation identity for aspect verification.
//!
//! Coverage uses [`HirAspectObligationId`] to distinguish records from one sorted aspect report;
//! its ordinal is an index among all records, not only those sent to a checker. IDs require the
//! same report and HIR identity namespace to remain meaningful. No allocator or validation enforces
//! uniqueness for caller-built values, and these IDs are not persistent compilation identities.
//!
//! [`HirAspectObligation`] can carry an ID beside its source record, but the current verifier API
//! takes a whole report and returns positional results instead. Recognition belongs to `report`,
//! checking to `verifier`, and ID assignment during summarization to `coverage`. This file defines
//! only owned data: it emits no diagnostics and performs no I/O.

use crate::hir::HirId;

use super::{HirAspectKind, HirAspectRecord};

/// Identifies one verification obligation within a particular report.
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
    /// Originating node in that report's HIR namespace, or `None` when no
    /// individual node applies (for example, a program-level summary).
    pub node_id: Option<HirId>,
    /// Zero-based position among all sorted report records, including skipped
    /// and not-proven records. Recognized obligations can therefore have gaps
    /// in their ordinals; this is not a per-node counter.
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
/// Wraps a recognized report record together with its assigned identity.
/// Callers must keep `id.aspect` and `id.node_id` consistent with `record`,
/// and assign `id.ordinal` in the originating report; public fields enforce
/// none of these relationships. No HIR arenas are borrowed by this carrier.
/// The in-tree Lean checker consumes reports rather than these pairs and
/// returns positional results; coverage derives its own IDs from that report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HirAspectObligation {
    /// Identity under which a backend should discharge the obligation.
    pub id: HirAspectObligationId,
    /// The recognized record the obligation was derived from, including any
    /// proof-model detail. The caller must supply `Recognized` record kind;
    /// wrapping a record does not make it checker-ready.
    pub record: HirAspectRecord,
}
