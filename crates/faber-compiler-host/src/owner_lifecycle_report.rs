//! Lifecycle phase, handle, error, and shutdown-report types for [`super::ManagedOwner`].
use crate::owner_key::{OwnerKey, OwnerKeyError};

/// Monotonic lifecycle phase of a published owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OwnerPhase {
    Open,
    Closing,
    Closed,
}

/// Process-local ephemeral handle bound to one live entry generation.
///
/// Never valid on the wire or across owners/revisions; invalidated on close.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct EntryHandle {
    pub(super) key: OwnerKey,
    pub(super) generation: u64,
}

impl EntryHandle {
    #[must_use]
    pub(super) fn new(key: OwnerKey, generation: u64) -> Self {
        Self { key, generation }
    }

    #[must_use]
    pub fn key(&self) -> &OwnerKey {
        &self.key
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
}

/// Opaque token identifying one registered pending work item on an open owner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PendingToken(pub(super) u64);

/// Explicit rejection returned by owner-local lookup, borrow, and pending-work operations.
#[derive(Debug, PartialEq, Eq)]
pub enum OwnerLifecycleError {
    /// Key validation failed (domain mismatch, invalid point, or unaffordable).
    Key(OwnerKeyError),
    /// Owner is closing or closed; new lookups, mutations, and work are rejected.
    OwnerClosed,
    /// Handle belongs to a different owner/revision, invalid ordinal, or superseded generation.
    StaleHandle,
    /// Entry currently holds an incompatible active borrow (including same-thread re-entrancy).
    ConcurrentMutation,
    /// Entry is no longer available (already closing/closed or poisoned after a panic).
    EntryUnavailable,
}

/// Outcome reported by an entry destructor during shutdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CloseOutcome<C> {
    /// Entry cleanup finished and stop is confirmed.
    Confirmed,
    /// Entry cleanup returned an error, though stop is confirmed.
    Failed(C),
    /// Entry backend/resource stop could not be confirmed.
    Unconfirmed { reason: String, error: Option<C> },
}

/// Outcome reported when cancelling a pending work item during shutdown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PendingCancelOutcome<C> {
    /// Pending work was drained or cancelled cleanly.
    Cancelled,
    /// Cancellation returned an error, though stop is confirmed.
    Failed(C),
    /// Pending work stop could not be confirmed.
    Unconfirmed { reason: String, error: Option<C> },
}

/// Cleanup error captured without aborting remaining LIFO teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CleanupError<C> {
    /// Present for entry teardowns or key-scoped pending work.
    pub key: Option<OwnerKey>,
    pub source: String,
    pub error: C,
}

/// Unconfirmed teardown condition recorded in [`CloseReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnconfirmedTeardown {
    /// Present for entry teardowns or key-scoped pending work.
    pub key: Option<OwnerKey>,
    pub source: String,
    pub reason: String,
}

/// Honest shutdown ledger produced by [`super::ManagedOwner::close`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CloseReport<C> {
    /// Initialized entries whose teardown completed with [`CloseOutcome::Confirmed`].
    pub confirmed_entries: usize,
    /// Pending work items confirmed cancelled/drained during close.
    pub cancelled_pending: usize,
    /// All cleanup errors collected from pending work and entries.
    pub errors: Vec<CleanupError<C>>,
    /// All entries or pending work items whose shutdown remained unconfirmed.
    pub unconfirmed: Vec<UnconfirmedTeardown>,
}

impl<C> CloseReport<C> {
    #[must_use]
    pub(super) fn empty() -> Self {
        Self {
            confirmed_entries: 0,
            cancelled_pending: 0,
            errors: Vec::new(),
            unconfirmed: Vec::new(),
        }
    }

    #[must_use]
    pub(super) fn reentrant_close() -> Self {
        Self {
            confirmed_entries: 0,
            cancelled_pending: 0,
            errors: Vec::new(),
            unconfirmed: vec![UnconfirmedTeardown {
                key: None,
                source: "owner".to_owned(),
                reason: "re-entrant close while shutdown is in progress".to_owned(),
            }],
        }
    }

    /// True only when zero cleanup errors and zero unconfirmed teardowns occurred.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.errors.is_empty() && self.unconfirmed.is_empty()
    }
}

pub(super) fn record_unconfirmed<C>(
    key: Option<OwnerKey>,
    source: String,
    reason: String,
    error: Option<C>,
    report: &mut CloseReport<C>,
) {
    if let Some(error) = error {
        report.errors.push(CleanupError {
            key: key.clone(),
            source: source.clone(),
            error,
        });
    }
    report.unconfirmed.push(UnconfirmedTeardown {
        key,
        source,
        reason,
    });
}

pub(super) fn record_pending_outcome<C>(
    key: Option<OwnerKey>,
    label: String,
    outcome: PendingCancelOutcome<C>,
    report: &mut CloseReport<C>,
) {
    match outcome {
        PendingCancelOutcome::Cancelled => report.cancelled_pending += 1,
        PendingCancelOutcome::Failed(error) => report.errors.push(CleanupError {
            key,
            source: label,
            error,
        }),
        PendingCancelOutcome::Unconfirmed { reason, error } => {
            record_unconfirmed(key, label, reason, error, report);
        }
    }
}
