//! Lazy point-keyed owner construction, waiter cancellation, and explicit retries.
//!
//! Builds on [`OwnerKey`]/[`OwnerDomain`] and the lifecycle report types from
//! [`crate::owner_lifecycle`]. Metadata locks are never held while executing
//! factories, user borrow callbacks, or entry destructors.
//!
//! Lock order: `destroy_lock` -> `state` -> `AttemptCancel` (leaf).
//! Entry `RwLock`s are acquired only via `try_read`/`try_write` outside `state`.
use crate::agent_address::RuntimeId;
use crate::owner_key::{OwnerDomain, OwnerKey, OwnerKeyError};
pub use crate::owner_lifecycle::report::{
    CleanupError, CloseOutcome, CloseReport, EntryHandle, OwnerPhase, UnconfirmedTeardown,
};
use radix_types::SpaceRef;
use radix_types::space::SpaceAxisValue;
use radix_types::space_count::SpaceCount;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, RwLock, TryLockError};
use std::thread::ThreadId;

#[path = "owner_lazy_close.rs"]
mod close;
#[path = "owner_lazy_types.rs"]
mod types;

use close::{LateOutcome, apply_late_outcome, remove_entry_unconfirmed};
use types::WaitOutcome;
pub use types::{
    AttemptCancel, AttemptGuard, InitFailure, LazyClaim, LazyEntryState, LazyOwnerError,
    WaiterTicket,
};

type DestroyFn<C, T> = Box<dyn FnMut(&OwnerKey, T) -> CloseOutcome<C> + Send>;

struct WaiterEntry {
    id: u64,
}

struct InFlight {
    attempt_id: u64,
    owner_thread: Option<ThreadId>,
    cancel: AttemptCancel,
    waiters: Vec<WaiterEntry>,
}

struct ReadySlot<T> {
    value: Arc<RwLock<Option<T>>>,
    active_readers: usize,
    active_writer: Option<ThreadId>,
    reader_threads: Vec<ThreadId>,
}

enum SlotStatus<T, E> {
    Constructing(InFlight),
    Ready(ReadySlot<T>),
    Failed(InitFailure<E>),
    Closed {
        teardown_invoked: bool,
        unconfirmed: bool,
    },
}

struct EntrySlot<T, E> {
    key: OwnerKey,
    generation: u64,
    status: SlotStatus<T, E>,
}

struct LazyState<T, E, C> {
    phase: OwnerPhase,
    closing_thread: Option<ThreadId>,
    next_generation: u64,
    next_attempt_id: u64,
    next_waiter_id: u64,
    slots: HashMap<SpaceCount, EntrySlot<T, E>>,
    creation_order: Vec<SpaceCount>,
    waiting_on: HashMap<ThreadId, SpaceCount>,
    waiter_outcomes: HashMap<u64, WaitOutcome<E>>,
    pre_cancelled: HashSet<u64>,
    late_outcomes: Vec<(OwnerKey, LateOutcome<C>)>,
    close_report: Option<CloseReport<C>>,
}

/// Thread-safe point-keyed owner providing single-flight lazy construction,
/// shared result delivery, waiter cancellation, explicit failure retries,
/// cycle rejection, and deterministic idempotent shutdown.
pub struct LazyOwner<T, E, C> {
    owner_id: RuntimeId,
    revision: RuntimeId,
    domain_len: Option<SpaceCount>,
    destroy_lock: Mutex<DestroyFn<C, T>>,
    state: Mutex<LazyState<T, E, C>>,
    condvar: Condvar,
}

impl<T, E, C> LazyOwner<T, E, C> {
    fn lock_state(&self) -> MutexGuard<'_, LazyState<T, E, C>> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

impl<T, E: Clone, C: Clone> LazyOwner<T, E, C> {
    /// Create an open lazy owner bound to `domain`'s namespace and revision.
    /// Allocates zero entry slots and invokes no factory.
    pub fn new(
        domain: &OwnerDomain<'_>,
        destroy: impl FnMut(&OwnerKey, T) -> CloseOutcome<C> + Send + 'static,
    ) -> Self {
        Self {
            owner_id: domain.owner().clone(),
            revision: domain.revision().clone(),
            domain_len: domain.len().ok(),
            destroy_lock: Mutex::new(Box::new(destroy)),
            state: Mutex::new(LazyState {
                phase: OwnerPhase::Open,
                closing_thread: None,
                next_generation: 1,
                next_attempt_id: 1,
                next_waiter_id: 1,
                slots: HashMap::new(),
                creation_order: Vec::new(),
                waiting_on: HashMap::new(),
                waiter_outcomes: HashMap::new(),
                pre_cancelled: HashSet::new(),
                late_outcomes: Vec::new(),
                close_report: None,
            }),
            condvar: Condvar::new(),
        }
    }

    #[must_use]
    pub fn phase(&self) -> OwnerPhase {
        self.lock_state().phase
    }

    /// Number of currently ready (published and not yet closed) entries.
    #[must_use]
    pub fn ready_count(&self) -> usize {
        self.lock_state()
            .slots
            .values()
            .filter(|slot| matches!(slot.status, SlotStatus::Ready(_)))
            .count()
    }

    /// Current state of `key` without starting construction or allocating storage.
    pub fn entry_state(&self, key: &OwnerKey) -> Result<LazyEntryState, LazyOwnerError<E>> {
        self.validate_key(key)?;
        let state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return Ok(LazyEntryState::Closed);
        }
        Ok(match state.slots.get(key.ordinal()).map(|s| &s.status) {
            None => LazyEntryState::Vacant,
            Some(SlotStatus::Constructing(_)) => LazyEntryState::Constructing,
            Some(SlotStatus::Ready(_)) => LazyEntryState::Ready,
            Some(SlotStatus::Failed(_)) => LazyEntryState::Failed,
            Some(SlotStatus::Closed { .. }) => LazyEntryState::Closed,
        })
    }

    /// Number of waiters currently attached to `key`'s active construction attempt.
    #[must_use]
    pub fn waiter_count(&self, key: &OwnerKey) -> usize {
        if !self.key_matches_domain(key) {
            return 0;
        }
        match self
            .lock_state()
            .slots
            .get(key.ordinal())
            .map(|s| &s.status)
        {
            Some(SlotStatus::Constructing(in_flight)) => in_flight.waiters.len(),
            _ => 0,
        }
    }

    /// Block deterministically until `key`'s active attempt has at least
    /// `min_waiters` attached waiters. Returns `false` if the owner closed or
    /// the key is no longer constructing before reaching `min_waiters`.
    pub fn wait_for_waiters(&self, key: &OwnerKey, min_waiters: usize) -> bool {
        if !self.key_matches_domain(key) {
            return false;
        }
        let mut state = self.lock_state();
        loop {
            if state.phase != OwnerPhase::Open {
                return false;
            }
            match state.slots.get(key.ordinal()).map(|s| &s.status) {
                Some(SlotStatus::Constructing(in_flight))
                    if in_flight.waiters.len() >= min_waiters =>
                {
                    return true;
                }
                Some(SlotStatus::Constructing(_)) => {
                    state = self
                        .condvar
                        .wait(state)
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                }
                _ => return false,
            }
        }
    }

    /// Validate `source` membership and normalize a proven subset key into this owner.
    pub fn key(
        &self,
        domain: &OwnerDomain<'_>,
        source: &SpaceRef,
        coordinates: &[SpaceAxisValue],
    ) -> Result<OwnerKey, LazyOwnerError<E>> {
        if domain.owner() != &self.owner_id || domain.revision() != &self.revision {
            return Err(LazyOwnerError::Key(OwnerKeyError::DomainMismatch));
        }
        if self.lock_state().phase != OwnerPhase::Open {
            return Err(LazyOwnerError::OwnerClosed);
        }
        domain.key(source, coordinates).map_err(LazyOwnerError::Key)
    }

    /// Peek a ready entry handle without triggering construction.
    pub fn get(&self, key: &OwnerKey) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.validate_key(key)?;
        let state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return Err(LazyOwnerError::OwnerClosed);
        }
        match state.slots.get(key.ordinal()) {
            None => Err(LazyOwnerError::NotInitialized),
            Some(slot) => match &slot.status {
                SlotStatus::Ready(_) => Ok(EntryHandle::new(key.clone(), slot.generation)),
                SlotStatus::Constructing(_) => Err(LazyOwnerError::NotInitialized),
                SlotStatus::Failed(failure) => Err(LazyOwnerError::InitFailed(failure.clone())),
                SlotStatus::Closed { .. } => Err(LazyOwnerError::OwnerClosed),
            },
        }
    }

    /// Allocate a cancellable waiter ticket bound to this owner.
    pub fn new_waiter(&self) -> Result<WaiterTicket, LazyOwnerError<E>> {
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return Err(LazyOwnerError::OwnerClosed);
        }
        let id = state.next_waiter_id;
        let Some(next) = id.checked_add(1) else {
            return Err(LazyOwnerError::Key(OwnerKeyError::Unaffordable));
        };
        state.next_waiter_id = next;
        Ok(WaiterTicket {
            id,
            owner_id: self.owner_id.clone(),
        })
    }

    /// Cancel a specific waiter. The in-flight attempt keeps running while the
    /// owner stays open, even when cancelling the last attached waiter.
    pub fn cancel_waiter(&self, ticket: &WaiterTicket) -> bool {
        if ticket.owner_id != self.owner_id {
            return false;
        }
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return false;
        }
        for slot in state.slots.values_mut() {
            if let SlotStatus::Constructing(in_flight) = &mut slot.status
                && let Some(pos) = in_flight.waiters.iter().position(|w| w.id == ticket.id)
            {
                in_flight.waiters.remove(pos);
                state
                    .waiter_outcomes
                    .insert(ticket.id, WaitOutcome::Cancelled);
                self.condvar.notify_all();
                return true;
            }
        }
        state.pre_cancelled.insert(ticket.id)
    }

    /// Claim the single in-flight attempt for a `vacant` key, returning an
    /// [`AttemptGuard`] whose execution is decoupled from any waiter.
    pub fn claim_attempt(
        &self,
        key: &OwnerKey,
    ) -> Result<LazyClaim<'_, T, E, C>, LazyOwnerError<E>> {
        self.validate_key(key)?;
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return Err(LazyOwnerError::OwnerClosed);
        }
        match state.slots.get(key.ordinal()) {
            Some(slot) => match &slot.status {
                SlotStatus::Ready(_) => Ok(LazyClaim::Ready(EntryHandle::new(
                    key.clone(),
                    slot.generation,
                ))),
                SlotStatus::Failed(failure) => Err(LazyOwnerError::InitFailed(failure.clone())),
                SlotStatus::Closed { .. } => Err(LazyOwnerError::OwnerClosed),
                SlotStatus::Constructing(_) => {
                    if detect_cycle(&state, key.ordinal(), std::thread::current().id()) {
                        return Err(LazyOwnerError::RecursiveInit);
                    }
                    Ok(LazyClaim::Waiting)
                }
            },
            None => Ok(LazyClaim::Start(self.start_attempt(
                &mut state,
                key,
                Some(std::thread::current().id()),
            )?)),
        }
    }

    /// Join an existing attempt (or return immediately if already `Ready`/`Failed`)
    /// using `ticket` for deterministic waiter cancellation.
    pub fn wait_attempt(
        &self,
        key: &OwnerKey,
        ticket: &WaiterTicket,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.validate_key(key)?;
        self.validate_ticket(ticket)?;
        let thread = std::thread::current().id();
        let mut state = self.lock_state();
        if state.phase != OwnerPhase::Open {
            return Err(LazyOwnerError::OwnerClosed);
        }
        if state.pre_cancelled.remove(&ticket.id) {
            return Err(LazyOwnerError::Cancelled);
        }
        match state.slots.get(key.ordinal()) {
            None => return Err(LazyOwnerError::NotInitialized),
            Some(slot) => match &slot.status {
                SlotStatus::Ready(_) => {
                    return Ok(EntryHandle::new(key.clone(), slot.generation));
                }
                SlotStatus::Failed(failure) => {
                    return Err(LazyOwnerError::InitFailed(failure.clone()));
                }
                SlotStatus::Closed { .. } => return Err(LazyOwnerError::OwnerClosed),
                SlotStatus::Constructing(_) => {}
            },
        }
        if detect_cycle(&state, key.ordinal(), thread) {
            return Err(LazyOwnerError::RecursiveInit);
        }
        if let Some(SlotStatus::Constructing(in_flight)) =
            state.slots.get_mut(key.ordinal()).map(|s| &mut s.status)
        {
            in_flight.waiters.push(WaiterEntry { id: ticket.id });
            self.condvar.notify_all();
        }
        self.wait_for_outcome(state, key, ticket.id, thread)
    }

    /// Look up `key`, starting one factory call if `vacant`, joining the active
    /// attempt if `constructing`, or returning the cached failure if `failed`.
    pub fn get_or_init(
        &self,
        key: &OwnerKey,
        factory: impl FnOnce(&OwnerKey, &AttemptCancel) -> Result<T, E>,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.get_or_init_inner(key, None, factory, false)
    }

    /// Same as [`Self::get_or_init`], accepting a [`WaiterTicket`] so another
    /// thread can cancel this caller while waiting on an in-flight attempt.
    pub fn get_or_init_with_cancel(
        &self,
        key: &OwnerKey,
        ticket: &WaiterTicket,
        factory: impl FnOnce(&OwnerKey, &AttemptCancel) -> Result<T, E>,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.get_or_init_inner(key, Some(ticket), factory, false)
    }

    /// Explicitly retry a `failed` key. Rejects `vacant` (`NotFailed`) and
    /// `ready` (`AlreadyInitialized`), and shares an active retry if already `constructing`.
    pub fn retry(
        &self,
        key: &OwnerKey,
        factory: impl FnOnce(&OwnerKey, &AttemptCancel) -> Result<T, E>,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.get_or_init_inner(key, None, factory, true)
    }

    fn get_or_init_inner(
        &self,
        key: &OwnerKey,
        ticket: Option<&WaiterTicket>,
        factory: impl FnOnce(&OwnerKey, &AttemptCancel) -> Result<T, E>,
        is_retry: bool,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        self.validate_key(key)?;
        if let Some(ticket) = ticket {
            self.validate_ticket(ticket)?;
        }
        let thread = std::thread::current().id();
        let guard = {
            let mut state = self.lock_state();
            if state.phase != OwnerPhase::Open {
                return Err(LazyOwnerError::OwnerClosed);
            }
            if let Some(ticket) = ticket
                && state.pre_cancelled.remove(&ticket.id)
            {
                return Err(LazyOwnerError::Cancelled);
            }
            match state.slots.get(key.ordinal()).map(|s| &s.status) {
                Some(SlotStatus::Ready(_)) => {
                    if is_retry {
                        return Err(LazyOwnerError::AlreadyInitialized);
                    }
                    let generation = state.slots.get(key.ordinal()).map_or(0, |s| s.generation);
                    return Ok(EntryHandle::new(key.clone(), generation));
                }
                Some(SlotStatus::Closed { .. }) => return Err(LazyOwnerError::OwnerClosed),
                Some(SlotStatus::Failed(failure)) if !is_retry => {
                    return Err(LazyOwnerError::InitFailed(failure.clone()));
                }
                Some(SlotStatus::Constructing(_)) => {
                    if detect_cycle(&state, key.ordinal(), thread) {
                        return Err(LazyOwnerError::RecursiveInit);
                    }
                    let waiter_id = match ticket {
                        Some(t) => t.id,
                        None => alloc_waiter_id(&mut state)?,
                    };
                    if let Some(SlotStatus::Constructing(in_flight)) =
                        state.slots.get_mut(key.ordinal()).map(|s| &mut s.status)
                    {
                        in_flight.waiters.push(WaiterEntry { id: waiter_id });
                        self.condvar.notify_all();
                    }
                    return self.wait_for_outcome(state, key, waiter_id, thread);
                }
                None if is_retry => return Err(LazyOwnerError::NotFailed),
                None | Some(SlotStatus::Failed(_)) => {
                    self.start_attempt(&mut state, key, Some(thread))?
                }
            }
        };
        guard.run(factory)
    }

    /// Borrow a ready entry immutably without holding metadata locks.
    pub fn with_ref<R>(
        &self,
        handle: &EntryHandle,
        f: impl FnOnce(&T) -> R,
    ) -> Result<R, LazyOwnerError<E>> {
        let (cell, guard) = self.acquire_borrow(handle, false)?;
        let read_guard = match cell.try_read() {
            Ok(read_guard) => read_guard,
            Err(TryLockError::WouldBlock) => return Err(LazyOwnerError::ConcurrentMutation),
            Err(TryLockError::Poisoned(_)) => return Err(LazyOwnerError::EntryUnavailable),
        };
        let Some(value) = read_guard.as_ref() else {
            return Err(LazyOwnerError::EntryUnavailable);
        };
        let result = f(value);
        drop(read_guard);
        drop(guard);
        Ok(result)
    }

    /// Borrow a ready entry exclusively without holding metadata locks.
    pub fn with_mut<R>(
        &self,
        handle: &EntryHandle,
        f: impl FnOnce(&mut T) -> R,
    ) -> Result<R, LazyOwnerError<E>> {
        let (cell, guard) = self.acquire_borrow(handle, true)?;
        let mut write_guard = match cell.try_write() {
            Ok(write_guard) => write_guard,
            Err(TryLockError::WouldBlock) => return Err(LazyOwnerError::ConcurrentMutation),
            Err(TryLockError::Poisoned(_)) => return Err(LazyOwnerError::EntryUnavailable),
        };
        let Some(value) = write_guard.as_mut() else {
            return Err(LazyOwnerError::EntryUnavailable);
        };
        let result = f(value);
        drop(write_guard);
        drop(guard);
        Ok(result)
    }

    fn start_attempt(
        &self,
        state: &mut LazyState<T, E, C>,
        key: &OwnerKey,
        owner_thread: Option<ThreadId>,
    ) -> Result<AttemptGuard<'_, T, E, C>, LazyOwnerError<E>> {
        let attempt_id = state.next_attempt_id;
        let Some(next) = attempt_id.checked_add(1) else {
            return Err(LazyOwnerError::Key(OwnerKeyError::Unaffordable));
        };
        state.next_attempt_id = next;
        let cancel = AttemptCancel::new();
        let entry = EntrySlot {
            key: key.clone(),
            generation: state.slots.get(key.ordinal()).map_or(0, |s| s.generation),
            status: SlotStatus::Constructing(InFlight {
                attempt_id,
                owner_thread,
                cancel: cancel.clone(),
                waiters: Vec::new(),
            }),
        };
        state.slots.insert(key.ordinal().clone(), entry);
        Ok(AttemptGuard::new(self, key.clone(), attempt_id, cancel))
    }

    pub(super) fn bind_attempt_thread(&self, key: &OwnerKey, attempt_id: u64, thread: ThreadId) {
        let mut state = self.lock_state();
        if let Some(SlotStatus::Constructing(in_flight)) =
            state.slots.get_mut(key.ordinal()).map(|s| &mut s.status)
            && in_flight.attempt_id == attempt_id
        {
            in_flight.owner_thread = Some(thread);
        }
    }

    pub(super) fn finish_attempt(
        &self,
        key: &OwnerKey,
        attempt_id: u64,
        result: Result<T, InitFailure<E>>,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        let (is_closing, value_to_dispose) = {
            let mut state = self.lock_state();
            let matches = matches!(
                state.slots.get(key.ordinal()).map(|s| &s.status),
                Some(SlotStatus::Constructing(in_flight)) if in_flight.attempt_id == attempt_id
            );
            if !matches {
                return Err(LazyOwnerError::OwnerClosed);
            }
            if state.phase == OwnerPhase::Open {
                return match result {
                    Ok(value) => {
                        let generation = state.next_generation;
                        let Some(next) = generation.checked_add(1) else {
                            return self.fail_slot(&mut state, key, InitFailure::Abandoned);
                        };
                        state.next_generation = next;
                        let waiters = replace_slot_status(
                            &mut state,
                            key.ordinal(),
                            generation,
                            SlotStatus::Ready(ReadySlot {
                                value: Arc::new(RwLock::new(Some(value))),
                                active_readers: 0,
                                active_writer: None,
                                reader_threads: Vec::new(),
                            }),
                        );
                        state.creation_order.push(key.ordinal().clone());
                        for waiter in waiters {
                            state
                                .waiter_outcomes
                                .insert(waiter.id, WaitOutcome::Ready(generation));
                        }
                        self.condvar.notify_all();
                        Ok(EntryHandle::new(key.clone(), generation))
                    }
                    Err(failure) => self.fail_slot(&mut state, key, failure),
                };
            }
            // Owner is closing or closed: never publish any late value.
            (true, result.ok())
        };
        if is_closing {
            let (teardown_invoked, unconfirmed, outcome) = match value_to_dispose {
                Some(value) => match self.run_destroy(key, value) {
                    CloseOutcome::Confirmed => (true, false, LateOutcome::Confirmed),
                    CloseOutcome::Failed(error) => (true, false, LateOutcome::Failed(error)),
                    CloseOutcome::Unconfirmed { reason, error } => {
                        (true, true, LateOutcome::Unconfirmed { reason, error })
                    }
                },
                None => (false, false, LateOutcome::Cancelled),
            };
            let mut state = self.lock_state();
            if let Some(slot) = state.slots.get_mut(key.ordinal()) {
                slot.status = SlotStatus::Closed {
                    teardown_invoked,
                    unconfirmed,
                };
            }
            if state.phase == OwnerPhase::Closing {
                state.late_outcomes.push((key.clone(), outcome));
            } else if let Some(report) = state.close_report.as_mut() {
                remove_entry_unconfirmed(report, key);
                apply_late_outcome(key.clone(), outcome, report);
            }
            self.condvar.notify_all();
        }
        Err(LazyOwnerError::OwnerClosed)
    }

    fn fail_slot(
        &self,
        state: &mut LazyState<T, E, C>,
        key: &OwnerKey,
        failure: InitFailure<E>,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        let generation = state.slots.get(key.ordinal()).map_or(0, |s| s.generation);
        let waiters = replace_slot_status(
            state,
            key.ordinal(),
            generation,
            SlotStatus::Failed(failure.clone()),
        );
        for waiter in waiters {
            state
                .waiter_outcomes
                .insert(waiter.id, WaitOutcome::Failed(failure.clone()));
        }
        self.condvar.notify_all();
        Err(LazyOwnerError::InitFailed(failure))
    }

    fn wait_for_outcome(
        &self,
        mut state: MutexGuard<'_, LazyState<T, E, C>>,
        key: &OwnerKey,
        waiter_id: u64,
        thread: ThreadId,
    ) -> Result<EntryHandle, LazyOwnerError<E>> {
        state.waiting_on.insert(thread, key.ordinal().clone());
        let outcome = loop {
            if let Some(outcome) = state.waiter_outcomes.remove(&waiter_id) {
                break outcome;
            }
            if state.phase != OwnerPhase::Open {
                break WaitOutcome::OwnerClosed;
            }
            state = self
                .condvar
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        };
        state.waiting_on.remove(&thread);
        drop(state);
        match outcome {
            WaitOutcome::Ready(generation) => Ok(EntryHandle::new(key.clone(), generation)),
            WaitOutcome::Failed(failure) => Err(LazyOwnerError::InitFailed(failure)),
            WaitOutcome::Cancelled => Err(LazyOwnerError::Cancelled),
            WaitOutcome::OwnerClosed => Err(LazyOwnerError::OwnerClosed),
        }
    }

    fn acquire_borrow(
        &self,
        handle: &EntryHandle,
        is_write: bool,
    ) -> Result<(Arc<RwLock<Option<T>>>, BorrowGuard<'_, T, E, C>), LazyOwnerError<E>> {
        let thread = std::thread::current().id();
        let cell = {
            let mut state = self.lock_state();
            if !self.key_matches_domain(&handle.key) {
                return Err(LazyOwnerError::StaleHandle);
            }
            if state.phase != OwnerPhase::Open {
                return Err(LazyOwnerError::OwnerClosed);
            }
            let Some(slot) = state.slots.get_mut(handle.key.ordinal()) else {
                return Err(LazyOwnerError::StaleHandle);
            };
            if slot.generation != handle.generation {
                return Err(LazyOwnerError::StaleHandle);
            }
            let SlotStatus::Ready(ready) = &mut slot.status else {
                return Err(LazyOwnerError::EntryUnavailable);
            };
            if ready.active_writer.is_some() || (is_write && ready.active_readers > 0) {
                return Err(LazyOwnerError::ConcurrentMutation);
            }
            if is_write {
                ready.active_writer = Some(thread);
            } else {
                ready.active_readers += 1;
                ready.reader_threads.push(thread);
            }
            Arc::clone(&ready.value)
        };
        Ok((
            cell,
            BorrowGuard {
                owner: self,
                ordinal: handle.key.ordinal().clone(),
                is_write,
                thread,
            },
        ))
    }

    fn validate_key(&self, key: &OwnerKey) -> Result<(), LazyOwnerError<E>> {
        if !self.key_matches_domain(key) {
            return Err(LazyOwnerError::Key(OwnerKeyError::DomainMismatch));
        }
        if let Some(len) = &self.domain_len
            && key.ordinal() >= len
        {
            return Err(LazyOwnerError::Key(OwnerKeyError::InvalidPoint));
        }
        Ok(())
    }

    fn validate_ticket(&self, ticket: &WaiterTicket) -> Result<(), LazyOwnerError<E>> {
        if ticket.owner_id != self.owner_id {
            return Err(LazyOwnerError::StaleHandle);
        }
        Ok(())
    }

    fn key_matches_domain(&self, key: &OwnerKey) -> bool {
        key.owner() == &self.owner_id && key.revision() == &self.revision
    }
}

struct BorrowGuard<'o, T, E, C: Clone> {
    owner: &'o LazyOwner<T, E, C>,
    ordinal: SpaceCount,
    is_write: bool,
    thread: ThreadId,
}

impl<T, E, C: Clone> Drop for BorrowGuard<'_, T, E, C> {
    fn drop(&mut self) {
        let mut state = self.owner.lock_state();
        if let Some(SlotStatus::Ready(ready)) =
            state.slots.get_mut(&self.ordinal).map(|s| &mut s.status)
        {
            if self.is_write {
                ready.active_writer = None;
            } else {
                ready.active_readers = ready.active_readers.saturating_sub(1);
                if let Some(pos) = ready.reader_threads.iter().position(|t| *t == self.thread) {
                    ready.reader_threads.remove(pos);
                }
            }
        }
        if state.phase == OwnerPhase::Closing {
            self.owner.condvar.notify_all();
        }
    }
}

fn replace_slot_status<T, E, C>(
    state: &mut LazyState<T, E, C>,
    ordinal: &SpaceCount,
    generation: u64,
    next: SlotStatus<T, E>,
) -> Vec<WaiterEntry> {
    let Some(slot) = state.slots.get_mut(ordinal) else {
        return Vec::new();
    };
    slot.generation = generation;
    match std::mem::replace(&mut slot.status, next) {
        SlotStatus::Constructing(in_flight) => in_flight.waiters,
        _ => Vec::new(),
    }
}

fn alloc_waiter_id<T, E, C>(state: &mut LazyState<T, E, C>) -> Result<u64, LazyOwnerError<E>> {
    let id = state.next_waiter_id;
    let Some(next) = id.checked_add(1) else {
        return Err(LazyOwnerError::Key(OwnerKeyError::Unaffordable));
    };
    state.next_waiter_id = next;
    Ok(id)
}

fn detect_cycle<T, E, C>(
    state: &LazyState<T, E, C>,
    target: &SpaceCount,
    current_thread: ThreadId,
) -> bool {
    let mut cursor = target.clone();
    let mut visited = HashSet::new();
    while visited.insert(cursor.clone()) {
        let Some(SlotStatus::Constructing(in_flight)) = state.slots.get(&cursor).map(|s| &s.status)
        else {
            return false;
        };
        let Some(owner_thread) = in_flight.owner_thread else {
            return false;
        };
        if owner_thread == current_thread {
            return true;
        }
        let Some(next_ordinal) = state.waiting_on.get(&owner_thread) else {
            return false;
        };
        cursor = next_ordinal.clone();
    }
    false
}

#[cfg(test)]
#[path = "owner_lazy_test.rs"]
mod tests;
