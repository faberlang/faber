//! Owner-local exclusive mutation and deterministic idempotent shutdown.
//!
//! Builds on [`EagerOwner`] and [`OwnerDomain`] without altering eager init or
//! pulling lazy construction (#4451) or hosted session adaptation (#4453) into
//! this layer. Metadata locks are never held while executing user callbacks,
//! pending-work cancellation hooks, or entry destructors.
use crate::agent_address::RuntimeId;
use crate::owner_key::{EagerInitError, EagerOwner, OwnerDomain, OwnerKey, OwnerKeyError};
use radix_types::SpaceRef;
use radix_types::space::SpaceAxisValue;
use radix_types::space_count::SpaceCount;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, TryLockError};
use std::thread::ThreadId;

#[path = "owner_lifecycle_report.rs"]
pub(crate) mod report;

pub use report::{
    CleanupError, CloseOutcome, CloseReport, EntryHandle, OwnerLifecycleError, OwnerPhase,
    PendingCancelOutcome, PendingToken, UnconfirmedTeardown,
};
use report::{record_pending_outcome, record_unconfirmed};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum EntryStatus {
    Ready,
    Closing,
    Closed,
    Unconfirmed,
}

struct EntrySlot<T> {
    value: Arc<RwLock<Option<T>>>,
    generation: u64,
    status: EntryStatus,
    teardown_invoked: bool,
    active_readers: usize,
    active_writer: Option<ThreadId>,
    reader_threads: Vec<ThreadId>,
}

struct PendingItem<C> {
    key: Option<OwnerKey>,
    label: String,
    cancel: Box<dyn FnOnce() -> PendingCancelOutcome<C> + Send>,
}

struct OwnerState<T, C> {
    phase: OwnerPhase,
    closing_thread: Option<ThreadId>,
    entries: Vec<EntrySlot<T>>,
    next_pending_id: u64,
    pending: Vec<(PendingToken, PendingItem<C>)>,
    close_report: Option<CloseReport<C>>,
}

/// Published point-keyed owner enforcing serialized entry mutation and
/// deterministic, idempotent reverse-order shutdown.
///
/// Decoupled from `OwnerDomain<'a>` (`TypeTable` is `!Sync`) so handles and
/// owner-local synchronization can be shared across threads without `unsafe`.
pub struct ManagedOwner<T, C> {
    owner_id: RuntimeId,
    revision: RuntimeId,
    state: Mutex<OwnerState<T, C>>,
    condvar: Condvar,
}

impl<T, C: Clone> ManagedOwner<T, C> {
    /// Eagerly construct all admitted entries via [`EagerOwner::init`] and publish
    /// them under lifecycle guards. Failed init rolls back LIFO without publishing.
    pub fn init<'a, F, D, E, R>(
        domain: OwnerDomain<'a>,
        create: F,
        destroy: D,
    ) -> Result<(OwnerDomain<'a>, Self), EagerInitError<E, R>>
    where
        F: FnMut(&OwnerKey, &[SpaceAxisValue]) -> Result<T, E>,
        D: FnMut(&OwnerKey, T) -> Result<(), R>,
    {
        Ok(Self::from_eager(EagerOwner::init(domain, create, destroy)?))
    }

    /// Wrap an already-published [`EagerOwner`] with checked handles and shutdown,
    /// returning its pinned [`OwnerDomain`] separately so `Self` stays `Send + Sync`.
    #[must_use]
    pub fn from_eager<'a>(eager: EagerOwner<'a, T>) -> (OwnerDomain<'a>, Self) {
        let (domain, values) = eager.into_parts();
        let owner_id = domain.owner().clone();
        let revision = domain.revision().clone();
        let entries = values
            .into_iter()
            .map(|value| EntrySlot {
                value: Arc::new(RwLock::new(Some(value))),
                generation: 1,
                status: EntryStatus::Ready,
                teardown_invoked: false,
                active_readers: 0,
                active_writer: None,
                reader_threads: Vec::new(),
            })
            .collect();
        (
            domain,
            Self {
                owner_id,
                revision,
                state: Mutex::new(OwnerState {
                    phase: OwnerPhase::Open,
                    closing_thread: None,
                    entries,
                    next_pending_id: 1,
                    pending: Vec::new(),
                    close_report: None,
                }),
                condvar: Condvar::new(),
            },
        )
    }

    #[must_use]
    pub fn phase(&self) -> OwnerPhase {
        self.lock_state().phase
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.lock_state().entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Validate `source` membership and normalize a proven subset key into this owner.
    pub fn key(
        &self,
        domain: &OwnerDomain<'_>,
        source: &SpaceRef,
        coordinates: &[SpaceAxisValue],
    ) -> Result<OwnerKey, OwnerLifecycleError> {
        if domain.owner() != &self.owner_id || domain.revision() != &self.revision {
            return Err(OwnerLifecycleError::Key(OwnerKeyError::DomainMismatch));
        }
        if self.lock_state().phase != OwnerPhase::Open {
            return Err(OwnerLifecycleError::OwnerClosed);
        }
        domain
            .key(source, coordinates)
            .map_err(OwnerLifecycleError::Key)
    }

    /// Resolve a checked key to a process-local [`EntryHandle`] without invoking any factory.
    pub fn handle(&self, key: &OwnerKey) -> Result<EntryHandle, OwnerLifecycleError> {
        let state = self.lock_state();
        if !self.key_matches_domain(key) {
            return Err(OwnerLifecycleError::Key(OwnerKeyError::DomainMismatch));
        }
        if state.phase != OwnerPhase::Open {
            return Err(OwnerLifecycleError::OwnerClosed);
        }
        let index = ordinal_to_index(key).map_err(OwnerLifecycleError::Key)?;
        let Some(entry) = state.entries.get(index) else {
            return Err(OwnerLifecycleError::Key(OwnerKeyError::InvalidPoint));
        };
        if entry.status != EntryStatus::Ready {
            return Err(OwnerLifecycleError::EntryUnavailable);
        }
        Ok(EntryHandle::new(key.clone(), entry.generation))
    }

    /// Borrow an entry immutably for the duration of `f` without holding metadata locks.
    pub fn with_ref<R>(
        &self,
        handle: &EntryHandle,
        f: impl FnOnce(&T) -> R,
    ) -> Result<R, OwnerLifecycleError> {
        let (cell, guard) = self.acquire_borrow(handle, false)?;
        let read_guard = match cell.try_read() {
            Ok(read_guard) => read_guard,
            Err(TryLockError::WouldBlock) => return Err(OwnerLifecycleError::ConcurrentMutation),
            Err(TryLockError::Poisoned(_)) => return Err(OwnerLifecycleError::EntryUnavailable),
        };
        let Some(value) = read_guard.as_ref() else {
            return Err(OwnerLifecycleError::EntryUnavailable);
        };
        let result = f(value);
        drop(read_guard);
        drop(guard);
        Ok(result)
    }

    /// Borrow an entry exclusively for the duration of `f`.
    ///
    /// Rejects stale handles, closing/closed owners, simultaneous readers/writers,
    /// and same-thread re-entrant mutation cleanly without deadlocking or panicking.
    pub fn with_mut<R>(
        &self,
        handle: &EntryHandle,
        f: impl FnOnce(&mut T) -> R,
    ) -> Result<R, OwnerLifecycleError> {
        let (cell, guard) = self.acquire_borrow(handle, true)?;
        let mut write_guard = match cell.try_write() {
            Ok(write_guard) => write_guard,
            Err(TryLockError::WouldBlock) => return Err(OwnerLifecycleError::ConcurrentMutation),
            Err(TryLockError::Poisoned(_)) => return Err(OwnerLifecycleError::EntryUnavailable),
        };
        let Some(value) = write_guard.as_mut() else {
            return Err(OwnerLifecycleError::EntryUnavailable);
        };
        let result = f(value);
        drop(write_guard);
        drop(guard);
        Ok(result)
    }

    fn acquire_borrow(
        &self,
        handle: &EntryHandle,
        is_write: bool,
    ) -> Result<(Arc<RwLock<Option<T>>>, BorrowGuard<'_, T, C>), OwnerLifecycleError> {
        let thread = std::thread::current().id();
        let (index, cell) = {
            let mut state = self.lock_state();
            if !self.key_matches_domain(&handle.key) {
                return Err(OwnerLifecycleError::StaleHandle);
            }
            if state.phase != OwnerPhase::Open {
                return Err(OwnerLifecycleError::OwnerClosed);
            }
            let index =
                ordinal_to_index(&handle.key).map_err(|_| OwnerLifecycleError::StaleHandle)?;
            let Some(entry) = state.entries.get_mut(index) else {
                return Err(OwnerLifecycleError::StaleHandle);
            };
            if entry.status != EntryStatus::Ready {
                return Err(OwnerLifecycleError::EntryUnavailable);
            }
            if entry.generation != handle.generation {
                return Err(OwnerLifecycleError::StaleHandle);
            }
            if entry.active_writer.is_some() || (is_write && entry.active_readers > 0) {
                return Err(OwnerLifecycleError::ConcurrentMutation);
            }
            if is_write {
                entry.active_writer = Some(thread);
            } else {
                entry.active_readers += 1;
                entry.reader_threads.push(thread);
            }
            (index, Arc::clone(&entry.value))
        };
        Ok((
            cell,
            BorrowGuard {
                owner: self,
                index,
                is_write,
                thread,
            },
        ))
    }

    /// Register pending work to be cancelled/drained before entries close.
    pub fn begin_pending(
        &self,
        key: Option<&OwnerKey>,
        label: impl Into<String>,
        cancel: impl FnOnce() -> PendingCancelOutcome<C> + Send + 'static,
    ) -> Result<PendingToken, OwnerLifecycleError> {
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return Err(OwnerLifecycleError::OwnerClosed);
        }
        if let Some(key) = key {
            if !self.key_matches_domain(key) {
                return Err(OwnerLifecycleError::Key(OwnerKeyError::DomainMismatch));
            }
            let index = ordinal_to_index(key).map_err(OwnerLifecycleError::Key)?;
            if index >= state.entries.len() {
                return Err(OwnerLifecycleError::Key(OwnerKeyError::InvalidPoint));
            }
        }
        let id = state.next_pending_id;
        let Some(next) = id.checked_add(1) else {
            return Err(OwnerLifecycleError::Key(OwnerKeyError::Unaffordable));
        };
        state.next_pending_id = next;
        let token = PendingToken(id);
        state.pending.push((
            token,
            PendingItem {
                key: key.cloned(),
                label: label.into(),
                cancel: Box::new(cancel),
            },
        ));
        Ok(token)
    }

    /// Mark a pending work item complete before shutdown. Returns `false` if
    /// already completed, unknown, or drained by [`Self::close`].
    pub fn complete_pending(&self, token: PendingToken) -> bool {
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return false;
        }
        let Some(pos) = state.pending.iter().position(|(t, _)| *t == token) else {
            return false;
        };
        state.pending.remove(pos);
        true
    }

    /// Seal admission, cancel pending work in LIFO order, wait for active
    /// borrows on other threads, and destroy each initialized entry at most once
    /// in deterministic reverse creation order (LIFO). Idempotent.
    pub fn close(
        &self,
        mut destroy: impl FnMut(&OwnerKey, T) -> CloseOutcome<C>,
    ) -> CloseReport<C> {
        let thread = std::thread::current().id();
        let (pending, entry_count) = match self.begin_close(thread) {
            Ok(work) => work,
            Err(report) => return report,
        };
        let mut report = CloseReport::empty();
        for (_, item) in pending.into_iter().rev() {
            record_pending_outcome(item.key, item.label, (item.cancel)(), &mut report);
        }
        for index in (0..entry_count).rev() {
            self.close_entry(index, thread, &mut destroy, &mut report);
        }
        let mut state = self.lock_state();
        state.phase = OwnerPhase::Closed;
        state.closing_thread = None;
        state.close_report = Some(report.clone());
        self.condvar.notify_all();
        report
    }

    fn begin_close(
        &self,
        thread: ThreadId,
    ) -> Result<(Vec<(PendingToken, PendingItem<C>)>, usize), CloseReport<C>> {
        let mut state = self.lock_state();
        loop {
            match state.phase {
                OwnerPhase::Closed => {
                    return Err(state
                        .close_report
                        .clone()
                        .unwrap_or_else(CloseReport::empty));
                }
                OwnerPhase::Closing if state.closing_thread == Some(thread) => {
                    return Err(CloseReport::reentrant_close());
                }
                OwnerPhase::Closing => {
                    state = self
                        .condvar
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                OwnerPhase::Open => {
                    state.phase = OwnerPhase::Closing;
                    state.closing_thread = Some(thread);
                    for entry in &mut state.entries {
                        entry.status = EntryStatus::Closing;
                        if let Some(next_gen) = entry.generation.checked_add(1) {
                            entry.generation = next_gen;
                        }
                    }
                    return Ok((std::mem::take(&mut state.pending), state.entries.len()));
                }
            }
        }
    }

    /// Return the recorded close report once shutdown has finalized.
    #[must_use]
    pub fn report(&self) -> Option<CloseReport<C>> {
        self.lock_state().close_report.clone()
    }

    /// Record independent confirmation that an unconfirmed entry's teardown has
    /// stopped. Refuses entries whose destructor was never invoked or that were
    /// already confirmed. Any recorded cleanup error remains preserved.
    pub fn confirm_unconfirmed(&self, key: &OwnerKey) -> bool {
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Closed || !self.key_matches_domain(key) {
            return false;
        }
        let Ok(index) = ordinal_to_index(key) else {
            return false;
        };
        if !state
            .entries
            .get(index)
            .is_some_and(|e| e.status == EntryStatus::Unconfirmed && e.teardown_invoked)
        {
            return false;
        }
        let Some(report) = state.close_report.as_mut() else {
            return false;
        };
        let Some(pos) = report
            .unconfirmed
            .iter()
            .position(|item| item.key.as_ref() == Some(key) && item.source == "entry")
        else {
            return false;
        };
        report.unconfirmed.remove(pos);
        if !report
            .errors
            .iter()
            .any(|err| err.key.as_ref() == Some(key) && err.source == "entry")
        {
            report.confirmed_entries += 1;
        }
        state.entries[index].status = EntryStatus::Closed;
        true
    }

    fn close_entry(
        &self,
        index: usize,
        closing_thread: ThreadId,
        destroy: &mut impl FnMut(&OwnerKey, T) -> CloseOutcome<C>,
        report: &mut CloseReport<C>,
    ) {
        let key = OwnerKey::new(
            self.owner_id.clone(),
            self.revision.clone(),
            SpaceCount::from(index as u128),
        );
        let (cell, self_borrowed) = {
            let mut state = self.lock_state();
            loop {
                let entry = &state.entries[index];
                if entry.active_writer.is_none() && entry.active_readers == 0 {
                    break (Arc::clone(&entry.value), false);
                }
                if entry.active_writer == Some(closing_thread)
                    || entry.reader_threads.contains(&closing_thread)
                {
                    break (Arc::clone(&entry.value), true);
                }
                state = self
                    .condvar
                    .wait(state)
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
            }
        };
        if self_borrowed {
            self.mark_unconfirmed(
                index,
                key,
                "entry actively borrowed on closing thread",
                report,
            );
            return;
        }
        let value = match cell.try_write() {
            Ok(mut guard) => guard.take(),
            Err(TryLockError::WouldBlock) => {
                self.mark_unconfirmed(index, key, "entry lock busy during close", report);
                return;
            }
            Err(TryLockError::Poisoned(_)) => {
                self.mark_unconfirmed(index, key, "entry lock poisoned after panic", report);
                return;
            }
        };
        let Some(value) = value else {
            self.lock_state().entries[index].status = EntryStatus::Closed;
            return;
        };
        self.lock_state().entries[index].teardown_invoked = true;
        let final_status = match destroy(&key, value) {
            CloseOutcome::Confirmed => {
                report.confirmed_entries += 1;
                EntryStatus::Closed
            }
            CloseOutcome::Failed(error) => {
                report.errors.push(CleanupError {
                    key: Some(key),
                    source: "entry".to_owned(),
                    error,
                });
                EntryStatus::Closed
            }
            CloseOutcome::Unconfirmed { reason, error } => {
                record_unconfirmed(Some(key), "entry".to_owned(), reason, error, report);
                EntryStatus::Unconfirmed
            }
        };
        self.lock_state().entries[index].status = final_status;
    }

    fn mark_unconfirmed(
        &self,
        index: usize,
        key: OwnerKey,
        reason: &str,
        report: &mut CloseReport<C>,
    ) {
        self.lock_state().entries[index].status = EntryStatus::Unconfirmed;
        record_unconfirmed(
            Some(key),
            "entry".to_owned(),
            reason.to_owned(),
            None,
            report,
        );
    }

    fn key_matches_domain(&self, key: &OwnerKey) -> bool {
        key.owner() == &self.owner_id && key.revision() == &self.revision
    }

    fn lock_state(&self) -> MutexGuard<'_, OwnerState<T, C>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

struct BorrowGuard<'o, T, C: Clone> {
    owner: &'o ManagedOwner<T, C>,
    index: usize,
    is_write: bool,
    thread: ThreadId,
}

impl<T, C: Clone> Drop for BorrowGuard<'_, T, C> {
    fn drop(&mut self) {
        let mut state = self.owner.lock_state();
        if let Some(entry) = state.entries.get_mut(self.index) {
            if self.is_write {
                entry.active_writer = None;
            } else {
                entry.active_readers = entry.active_readers.saturating_sub(1);
                if let Some(pos) = entry.reader_threads.iter().position(|t| *t == self.thread) {
                    entry.reader_threads.remove(pos);
                }
            }
        }
        if state.phase == OwnerPhase::Closing {
            self.owner.condvar.notify_all();
        }
    }
}

fn ordinal_to_index(key: &OwnerKey) -> Result<usize, OwnerKeyError> {
    let raw = key.ordinal().to_u128().ok_or(OwnerKeyError::Unaffordable)?;
    usize::try_from(raw).map_err(|_| OwnerKeyError::Unaffordable)
}

#[cfg(test)]
#[path = "owner_lifecycle_test.rs"]
mod tests;
