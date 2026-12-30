//! Cancellable source readiness subscriptions and wait sets for native leaf queues.
//!
//! This module provides two composable primitives backed by [`crate::ready_queue::ReadyQueue`]:
//!
//! - [`WaitSet`]: a thread-safe wait set of ready [`SourceId`] identities with generational
//!   [`WaitKey`] handles, bounded-turn FIFO draining, optional deadlines, close notification,
//!   cancellation, and zero per-registration worker threads.
//! - [`ReadinessHub`]: an owner-side subscription registry keyed by a source-defined predicate
//!   value `K`. Sources mutate their queues and collect [`WakeTicket`] values into a
//!   [`WakeBatch`] under their own lock, then call [`WakeBatch::flush`] **strictly after**
//!   releasing the source lock so no wait-set lock or host wake signal ever runs under it.
//!
//! Payloads and flow-control grants remain entirely inside each source queue. Readiness
//! notifications carry only source identities, subscription leases, and [`WakeReason`] values.

#[cfg(test)]
#[path = "readiness_test.rs"]
mod readiness_test;

use crate::ready_queue::{ReadyQueue, ReadyToken};
use std::collections::HashMap;
use std::fmt;
use std::hash::Hash;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

const NO_SLOT: u32 = u32::MAX;

static NEXT_WAIT_SET_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_HUB_ID: AtomicU64 = AtomicU64::new(1);

/// Caller-assigned identity of a readiness source registered in a [`WaitSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceId(pub u64);

/// Compact generational handle for a registration inside a [`WaitSet`].
///
/// Pairs the wait-set instance identity with the underlying slot index and generation counter so
/// retired, reused-slot, and cross-wait-set notifications are rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WaitKey {
    set_id: u64,
    index: u32,
    generation: u32,
}

impl WaitKey {
    const fn from_token(set_id: u64, token: ReadyToken) -> Self {
        Self {
            set_id,
            index: token.index,
            generation: token.generation,
        }
    }

    const fn to_token(self) -> ReadyToken {
        ReadyToken::new(self.index, self.generation)
    }
}

/// Ready source identity surfaced by [`WaitSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ReadyEvent {
    /// Generational registration key inside the wait set.
    pub key: WaitKey,
    /// Caller-assigned source identity associated with `key`.
    pub source: SourceId,
}

/// Outcome of delivering a readiness notification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NotifyStatus {
    /// Transitioned the registration from idle to ready (or invoked a [`WakeSignal`]).
    Queued,
    /// The registration was already queued as ready; the duplicate was coalesced.
    Coalesced,
    /// Rejected because the lease was cancelled, closed, dropped, reused, or from another set.
    Rejected,
}

impl NotifyStatus {
    /// Whether the notification was accepted (`Queued` or `Coalesced`).
    pub const fn is_accepted(self) -> bool {
        matches!(self, Self::Queued | Self::Coalesced)
    }
}

/// Result of a blocking wait on a [`WaitSet`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitStatus {
    /// Drained the given number of ready source identities into the caller buffer.
    Ready(usize),
    /// The deadline elapsed before any source became ready.
    TimedOut,
    /// The wait set is closed and no already-queued ready entries remain.
    Closed,
}

/// Work and rejection counters tracked by a [`WaitSet`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WaitStats {
    /// Ready entries inspected while popping or draining.
    pub visited: u64,
    /// Live ready entries surfaced to callers.
    pub popped: u64,
    /// Late, cancelled, closed, or cross-set notifications and mutations rejected.
    pub rejected: u64,
    /// Duplicate notifications coalesced onto an already-queued registration.
    pub coalesced: u64,
    /// Entries newly requeued at the FIFO tail by [`WaitSet::finish_turn`].
    pub requeued: u64,
    /// Wakeups observed by waiters parked inside the wait set.
    pub wakeups: u64,
    /// Current number of live registrations.
    pub active: usize,
    /// Current number of distinct ready registrations awaiting drain.
    pub ready: usize,
    /// Whether the wait set has been closed.
    pub closed: bool,
}

struct WaitSetInner {
    queue: ReadyQueue<SourceId>,
    closed: bool,
    waiters: usize,
    wakeups: u64,
    extra_rejected: u64,
}

impl WaitSetInner {
    const fn new() -> Self {
        Self {
            queue: ReadyQueue::new(),
            closed: false,
            waiters: 0,
            wakeups: 0,
            extra_rejected: 0,
        }
    }

    fn with_capacity(capacity: usize) -> Self {
        Self {
            queue: ReadyQueue::with_capacity(capacity),
            closed: false,
            waiters: 0,
            wakeups: 0,
            extra_rejected: 0,
        }
    }
}

struct WaitSetCore {
    id: u64,
    state: Mutex<WaitSetInner>,
    condvar: Condvar,
}

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Thread-safe wait set of ready [`SourceId`] identities backed by [`ReadyQueue`].
///
/// Cloning a [`WaitSet`] shares the same underlying wait set. [`WaitNotifier`] handles hold only a
/// [`Weak`] reference, so retaining a notifier in a source hub never keeps a dropped wait set
/// alive.
#[derive(Clone)]
pub struct WaitSet {
    core: Arc<WaitSetCore>,
}

impl fmt::Debug for WaitSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let stats = self.stats();
        f.debug_struct("WaitSet")
            .field("id", &self.core.id)
            .field("active", &stats.active)
            .field("ready", &stats.ready)
            .field("closed", &stats.closed)
            .finish()
    }
}

impl Default for WaitSet {
    fn default() -> Self {
        Self::new()
    }
}

impl WaitSet {
    /// Create an empty wait set without pre-allocating registration slots.
    pub fn new() -> Self {
        Self {
            core: Arc::new(WaitSetCore {
                id: NEXT_WAIT_SET_ID.fetch_add(1, Ordering::Relaxed),
                state: Mutex::new(WaitSetInner::new()),
                condvar: Condvar::new(),
            }),
        }
    }

    /// Create an empty wait set with pre-allocated slot capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            core: Arc::new(WaitSetCore {
                id: NEXT_WAIT_SET_ID.fetch_add(1, Ordering::Relaxed),
                state: Mutex::new(WaitSetInner::with_capacity(capacity)),
                condvar: Condvar::new(),
            }),
        }
    }

    /// Register a source identity in the idle state and return its generational [`WaitKey`].
    ///
    /// Returns `None` if the wait set is closed or has reached `u32::MAX` slots.
    pub fn register(&self, source: SourceId) -> Option<WaitKey> {
        let mut inner = lock_unpoisoned(&self.core.state);
        if inner.closed {
            return None;
        }
        let token = inner.queue.register(source)?;
        Some(WaitKey::from_token(self.core.id, token))
    }

    /// Create a cloneable [`WaitNotifier`] targeting `key`.
    ///
    /// Holds only a weak reference to this wait set and validates `key` on every notification.
    pub fn notifier(&self, key: WaitKey) -> WaitNotifier {
        WaitNotifier {
            core: Arc::downgrade(&self.core),
            key,
        }
    }

    /// Register a source identity and return both its [`WaitKey`] and a [`WaitNotifier`].
    ///
    /// Returns `None` if the wait set is closed or has reached `u32::MAX` slots.
    pub fn register_with_notifier(&self, source: SourceId) -> Option<(WaitKey, WaitNotifier)> {
        let key = self.register(source)?;
        let notifier = self.notifier(key);
        Some((key, notifier))
    }

    /// Cancel a live registration, unlinking it from the ready queue immediately in O(1) time.
    ///
    /// Returns `false` if `key` is stale, already cancelled, or belongs to a different wait set.
    pub fn cancel(&self, key: WaitKey) -> bool {
        let mut inner = lock_unpoisoned(&self.core.state);
        if key.set_id != self.core.id {
            inner.extra_rejected += 1;
            return false;
        }
        inner.queue.unregister(key.to_token()).is_some()
    }

    /// Mark `key` ready if it is live and the wait set is open.
    ///
    /// Duplicate notifications coalesce in O(1) time. Stale, cancelled, closed, and cross-set
    /// notifications return [`NotifyStatus::Rejected`].
    pub fn notify(&self, key: WaitKey) -> NotifyStatus {
        Self::notify_core(&self.core, key)
    }

    fn notify_core(core: &WaitSetCore, key: WaitKey) -> NotifyStatus {
        let mut inner = lock_unpoisoned(&core.state);
        if key.set_id != core.id || inner.closed {
            inner.extra_rejected += 1;
            return NotifyStatus::Rejected;
        }
        let coalesced_before = inner.queue.stats().coalesced;
        if inner.queue.mark_ready(key.to_token()) {
            if inner.waiters > 0 {
                core.condvar.notify_one();
            }
            return NotifyStatus::Queued;
        }
        if inner.queue.stats().coalesced > coalesced_before {
            NotifyStatus::Coalesced
        } else {
            NotifyStatus::Rejected
        }
    }

    /// Pop up to `max_items` ready entries in FIFO order without blocking.
    ///
    /// Reusing a caller-owned `out` buffer keeps draining allocation-free.
    pub fn try_drain(&self, max_items: usize, out: &mut Vec<ReadyEvent>) -> usize {
        let mut inner = lock_unpoisoned(&self.core.state);
        self.drain_locked(&mut inner, max_items, out)
    }

    /// Pop the oldest ready entry without blocking, if any.
    pub fn pop_ready(&self) -> Option<ReadyEvent> {
        let mut inner = lock_unpoisoned(&self.core.state);
        let token = inner.queue.pop_ready()?;
        let source = *inner.queue.get(token)?;
        Some(ReadyEvent {
            key: WaitKey::from_token(self.core.id, token),
            source,
        })
    }

    /// Conclude a popped registration's bounded turn, optionally requeueing it at the FIFO tail.
    ///
    /// When `still_ready` is `true` and the wait set is open, requeues `key` at the FIFO tail
    /// (coalescing if a self-wake arrived during the turn) and wakes a parked waiter if present.
    /// When `still_ready` is `false`, leaves queue state untouched so any self-wake survives.
    pub fn finish_turn(&self, key: WaitKey, still_ready: bool) -> bool {
        if !still_ready {
            return false;
        }
        let mut inner = lock_unpoisoned(&self.core.state);
        if key.set_id != self.core.id || inner.closed {
            inner.extra_rejected += 1;
            return false;
        }
        let requeued = inner.queue.finish_turn(key.to_token(), true);
        if requeued && inner.waiters > 0 {
            self.core.condvar.notify_one();
        }
        requeued
    }

    /// Block until at least one source is ready, the wait set closes, or `deadline` passes.
    ///
    /// Already-queued ready entries are drained before [`WaitStatus::Closed`] is returned so
    /// wakes racing with [`Self::close`] are never lost. Passing `max_items == 0` checks
    /// readiness without popping entries.
    pub fn wait_until(
        &self,
        deadline: Option<Instant>,
        max_items: usize,
        out: &mut Vec<ReadyEvent>,
    ) -> WaitStatus {
        let mut inner = lock_unpoisoned(&self.core.state);
        loop {
            if inner.queue.has_ready() {
                let count = self.drain_locked(&mut inner, max_items, out);
                if inner.queue.has_ready() && inner.waiters > 0 {
                    self.core.condvar.notify_one();
                }
                return WaitStatus::Ready(count);
            }
            if inner.closed {
                return WaitStatus::Closed;
            }
            inner.waiters += 1;
            match deadline {
                None => {
                    inner = match self.core.condvar.wait(inner) {
                        Ok(guard) => guard,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    inner.waiters -= 1;
                    inner.wakeups += 1;
                }
                Some(dl) => {
                    let now = Instant::now();
                    if now >= dl {
                        inner.waiters -= 1;
                        return WaitStatus::TimedOut;
                    }
                    let remaining = dl.saturating_duration_since(now);
                    let (guard, timeout_result) =
                        match self.core.condvar.wait_timeout(inner, remaining) {
                            Ok(res) => res,
                            Err(poisoned) => poisoned.into_inner(),
                        };
                    inner = guard;
                    inner.waiters -= 1;
                    inner.wakeups += 1;
                    if timeout_result.timed_out() {
                        if inner.queue.has_ready() {
                            let count = self.drain_locked(&mut inner, max_items, out);
                            if inner.queue.has_ready() && inner.waiters > 0 {
                                self.core.condvar.notify_one();
                            }
                            return WaitStatus::Ready(count);
                        }
                        if inner.closed {
                            return WaitStatus::Closed;
                        }
                        return WaitStatus::TimedOut;
                    }
                }
            }
        }
    }

    /// Block for at most `timeout` until a source is ready or the wait set closes.
    pub fn wait_timeout(
        &self,
        timeout: Duration,
        max_items: usize,
        out: &mut Vec<ReadyEvent>,
    ) -> WaitStatus {
        let deadline = Instant::now().checked_add(timeout);
        self.wait_until(deadline, max_items, out)
    }

    /// Block without a deadline until a source is ready or the wait set closes.
    pub fn wait(&self, max_items: usize, out: &mut Vec<ReadyEvent>) -> WaitStatus {
        self.wait_until(None, max_items, out)
    }

    /// Close the wait set, rejecting future registrations and notifications and waking all waiters.
    pub fn close(&self) {
        let mut inner = lock_unpoisoned(&self.core.state);
        if inner.closed {
            return;
        }
        inner.closed = true;
        self.core.condvar.notify_all();
    }

    /// Whether this wait set has been closed.
    pub fn is_closed(&self) -> bool {
        lock_unpoisoned(&self.core.state).closed
    }

    /// Whether `key` currently refers to a live registration in this wait set.
    pub fn is_live(&self, key: WaitKey) -> bool {
        if key.set_id != self.core.id {
            return false;
        }
        lock_unpoisoned(&self.core.state)
            .queue
            .is_live(key.to_token())
    }

    /// Whether `key` currently refers to a live queued ready registration in this wait set.
    pub fn is_queued(&self, key: WaitKey) -> bool {
        if key.set_id != self.core.id {
            return false;
        }
        lock_unpoisoned(&self.core.state)
            .queue
            .is_queued(key.to_token())
    }

    /// Snapshot of work, rejection, and occupancy counters for this wait set.
    pub fn stats(&self) -> WaitStats {
        let inner = lock_unpoisoned(&self.core.state);
        let q = inner.queue.stats();
        WaitStats {
            visited: q.visited,
            popped: q.popped,
            rejected: q.rejected + inner.extra_rejected,
            coalesced: q.coalesced,
            requeued: q.requeued,
            wakeups: inner.wakeups,
            active: inner.queue.len(),
            ready: inner.queue.ready_len(),
            closed: inner.closed,
        }
    }

    /// Reset accumulated work and rejection counters to zero without altering registrations.
    pub fn reset_stats(&self) {
        let mut inner = lock_unpoisoned(&self.core.state);
        inner.queue.reset_stats();
        inner.wakeups = 0;
        inner.extra_rejected = 0;
    }

    fn drain_locked(
        &self,
        inner: &mut WaitSetInner,
        max_items: usize,
        out: &mut Vec<ReadyEvent>,
    ) -> usize {
        let mut count = 0;
        while count < max_items {
            let Some(token) = inner.queue.pop_ready() else {
                break;
            };
            let Some(&source) = inner.queue.get(token) else {
                break;
            };
            out.push(ReadyEvent {
                key: WaitKey::from_token(self.core.id, token),
                source,
            });
            count += 1;
        }
        count
    }

    #[cfg(test)]
    pub(crate) fn waiter_count(&self) -> usize {
        lock_unpoisoned(&self.core.state).waiters
    }
}

/// Cloneable weak handle that notifies one generational [`WaitKey`] in a [`WaitSet`].
///
/// Safe to store inside a [`ReadinessHub`] or pass across threads; notifies only after releasing
/// the source lock.
#[derive(Clone)]
pub struct WaitNotifier {
    core: Weak<WaitSetCore>,
    key: WaitKey,
}

impl fmt::Debug for WaitNotifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WaitNotifier")
            .field("key", &self.key)
            .finish()
    }
}

impl WaitNotifier {
    /// Return the [`WaitKey`] targeted by this notifier.
    pub const fn key(&self) -> WaitKey {
        self.key
    }

    /// Attempt to mark the targeted registration ready.
    ///
    /// Returns [`NotifyStatus::Rejected`] if the wait set was dropped, closed, or `key` is stale.
    pub fn notify(&self) -> NotifyStatus {
        let Some(core) = self.core.upgrade() else {
            return NotifyStatus::Rejected;
        };
        WaitSet::notify_core(&core, self.key)
    }
}

/// Reason a [`WakeTicket`] was emitted by a [`ReadinessHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WakeReason {
    /// At least one matching state transition occurred on the source.
    Ready,
    /// The source closed; no further readiness notifications will be emitted.
    Closed,
}

/// Generational lease identifying one live subscription inside a [`ReadinessHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SubscriptionLease {
    hub_id: u64,
    index: u32,
    generation: u32,
}

/// Retention behavior for a subscription registered in a [`ReadinessHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubscriptionMode {
    /// Automatically retired on immediate readiness, first matching transition, or close.
    OneShot,
    /// Disarmed on notification so bursts do not spam wakeups; re-armed explicitly via
    /// [`ReadinessHub::rearm`] after draining the source queue.
    Persistent,
}

/// Outcome of [`ReadinessHub::register_and_recheck`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegisterStatus {
    /// Registered and armed for the next matching state transition.
    Armed(SubscriptionLease),
    /// Source was already ready during register-and-recheck.
    ///
    /// For [`SubscriptionMode::OneShot`], no slot is retained (`None`). For
    /// [`SubscriptionMode::Persistent`], a disarmed lease (`Some(lease)`) is returned so the
    /// caller can drain and then call [`ReadinessHub::rearm`] without losing subsequent events.
    Ready(Option<SubscriptionLease>),
    /// Hub is already closed; no subscription was retained.
    Closed,
    /// Hub slot capacity (`u32::MAX`) is exhausted.
    Full,
}

/// Outcome of [`ReadinessHub::rearm`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RearmStatus {
    /// Subscription was re-armed for the next matching transition.
    Armed,
    /// Source is already ready; subscription stays disarmed so the caller drains again.
    Ready,
    /// Subscription was already armed.
    AlreadyArmed,
    /// Hub is closed; no further events will arrive.
    Closed,
    /// Lease is stale, cancelled, one-shot, or belongs to a different hub.
    Rejected,
}

/// Non-blocking host wake sink invoked **strictly after** a source releases its lock.
///
/// Used by host adapters (such as retained response dispatchers) that complete waits without
/// parking a thread on a [`WaitSet`]. Implementations must never block or re-enter the notifying
/// source's lock.
pub trait WakeSignal: Send + Sync {
    /// Notify the host that `lease` observed `reason`.
    fn wake(&self, lease: SubscriptionLease, reason: WakeReason);
}

/// Notification destination registered with a [`ReadinessHub`].
#[derive(Clone)]
pub enum WakeTarget {
    /// Mark a registration ready in a [`WaitSet`].
    WaitSet(WaitNotifier),
    /// Invoke a non-blocking [`WakeSignal`] outside the source lock.
    Signal(Arc<dyn WakeSignal>),
}

impl fmt::Debug for WakeTarget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WaitSet(notifier) => f.debug_tuple("WaitSet").field(notifier).finish(),
            Self::Signal(_) => f.write_str("Signal(..)"),
        }
    }
}

/// Pending wake collected under a source lock and delivered after unlock.
#[derive(Debug)]
pub struct WakeTicket {
    lease: SubscriptionLease,
    reason: WakeReason,
    target: WakeTarget,
}

impl WakeTicket {
    /// Subscription lease associated with this notification.
    pub const fn lease(&self) -> SubscriptionLease {
        self.lease
    }

    /// Reason this notification was emitted.
    pub const fn reason(&self) -> WakeReason {
        self.reason
    }

    /// Deliver this notification to its target.
    ///
    /// Must be called strictly after releasing the notifying source's lock.
    pub fn notify(self) -> NotifyStatus {
        match self.target {
            WakeTarget::WaitSet(notifier) => notifier.notify(),
            WakeTarget::Signal(signal) => {
                signal.wake(self.lease, self.reason);
                NotifyStatus::Queued
            }
        }
    }
}

/// Summary returned by [`WakeBatch::flush`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlushStats {
    /// Notifications that transitioned a wait-set slot to ready or invoked a [`WakeSignal`].
    pub queued: u64,
    /// Duplicate wait-set notifications coalesced without adding another entry.
    pub coalesced: u64,
    /// Notifications rejected as stale, cancelled, closed, or dropped.
    pub rejected: u64,
}

/// Reusable batch of [`WakeTicket`] values collected under a source lock.
///
/// Sources populate a `WakeBatch` while holding their lock, release the lock, and then call
/// [`Self::flush`]. Reusing the batch preserves its backing allocation across transitions.
#[derive(Debug, Default)]
pub struct WakeBatch {
    tickets: Vec<WakeTicket>,
}

impl WakeBatch {
    /// Create an empty wake batch without allocating.
    pub const fn new() -> Self {
        Self {
            tickets: Vec::new(),
        }
    }

    /// Create an empty wake batch with pre-allocated capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            tickets: Vec::with_capacity(capacity),
        }
    }

    /// Number of pending tickets waiting to be flushed.
    pub const fn len(&self) -> usize {
        self.tickets.len()
    }

    /// Whether no tickets are currently pending.
    pub const fn is_empty(&self) -> bool {
        self.tickets.is_empty()
    }

    /// Deliver and remove all pending tickets in collection order.
    ///
    /// Call strictly after releasing the notifying source's lock.
    pub fn flush(&mut self) -> FlushStats {
        let mut stats = FlushStats::default();
        for ticket in self.tickets.drain(..) {
            match ticket.notify() {
                NotifyStatus::Queued => stats.queued += 1,
                NotifyStatus::Coalesced => stats.coalesced += 1,
                NotifyStatus::Rejected => stats.rejected += 1,
            }
        }
        stats
    }

    fn push(&mut self, ticket: WakeTicket) {
        self.tickets.push(ticket);
    }
}

/// Work and rejection counters tracked by a [`ReadinessHub`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HubStats {
    /// Armed or retiring subscriptions inspected during collection or close.
    pub visited: u64,
    /// Wake tickets emitted into a [`WakeBatch`].
    pub emitted: u64,
    /// Stale, retired, or cross-hub subscription leases rejected.
    pub rejected: u64,
    /// Register or re-arm calls that immediately observed readiness.
    pub immediate_ready: u64,
    /// Current number of live subscriptions.
    pub active: usize,
    /// Current number of live subscriptions currently armed.
    pub armed: usize,
    /// Whether the hub has been closed.
    pub closed: bool,
}

struct Bucket {
    head: u32,
    tail: u32,
    len: usize,
}

impl Bucket {
    const fn empty() -> Self {
        Self {
            head: NO_SLOT,
            tail: NO_SLOT,
            len: 0,
        }
    }
}

enum HubSlotState<K> {
    Occupied {
        key: K,
        mode: SubscriptionMode,
        armed: bool,
        target: WakeTarget,
        prev_armed: u32,
        next_armed: u32,
    },
    Vacant {
        next_free: u32,
    },
}

struct HubSlot<K> {
    generation: u32,
    state: HubSlotState<K>,
}

/// Source-side subscription registry partitioned by predicate key `K`.
///
/// Embed a `ReadinessHub<K>` inside a source's lock-protected state:
///
/// 1. Under the source lock, evaluate readiness for `key` and call
///    [`Self::register_and_recheck`] (or [`Self::rearm`] after draining).
/// 2. On state transitions under the source lock, call [`Self::collect_key`] for each matching
///    predicate key to move wake tickets into a [`WakeBatch`] without touching unrelated buckets.
/// 3. Release the source lock and call [`WakeBatch::flush`].
///
/// On [`Self::close`], all remaining live subscriptions (armed and disarmed persistent) are
/// retired and emitted with [`WakeReason::Closed`].
pub struct ReadinessHub<K> {
    id: u64,
    slots: Vec<HubSlot<K>>,
    buckets: HashMap<K, Bucket>,
    free_head: u32,
    live_len: usize,
    armed_len: usize,
    closed: bool,
    stats: HubStats,
}

impl<K> Default for ReadinessHub<K>
where
    K: Clone + Eq + Hash,
{
    fn default() -> Self {
        Self::new()
    }
}

impl<K> fmt::Debug for ReadinessHub<K> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReadinessHub")
            .field("id", &self.id)
            .field("active", &self.live_len)
            .field("armed", &self.armed_len)
            .field("closed", &self.closed)
            .finish()
    }
}

impl<K> ReadinessHub<K>
where
    K: Clone + Eq + Hash,
{
    /// Create an empty hub without allocating slot or bucket storage.
    pub fn new() -> Self {
        Self {
            id: NEXT_HUB_ID.fetch_add(1, Ordering::Relaxed),
            slots: Vec::new(),
            buckets: HashMap::new(),
            free_head: NO_SLOT,
            live_len: 0,
            armed_len: 0,
            closed: false,
            stats: HubStats::default(),
        }
    }

    /// Create an empty hub with pre-allocated slot capacity.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            id: NEXT_HUB_ID.fetch_add(1, Ordering::Relaxed),
            slots: Vec::with_capacity(capacity),
            buckets: HashMap::new(),
            free_head: NO_SLOT,
            live_len: 0,
            armed_len: 0,
            closed: false,
            stats: HubStats::default(),
        }
    }

    /// Whether the hub has been closed.
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    /// Snapshot of work, rejection, and occupancy counters for this hub.
    pub const fn stats(&self) -> HubStats {
        HubStats {
            visited: self.stats.visited,
            emitted: self.stats.emitted,
            rejected: self.stats.rejected,
            immediate_ready: self.stats.immediate_ready,
            active: self.live_len,
            armed: self.armed_len,
            closed: self.closed,
        }
    }

    /// Reset accumulated work and rejection counters without changing active subscriptions.
    pub const fn reset_stats(&mut self) {
        self.stats = HubStats {
            visited: 0,
            emitted: 0,
            rejected: 0,
            immediate_ready: 0,
            active: 0,
            armed: 0,
            closed: false,
        };
    }

    /// Register a subscription under the source lock together with its immediate readiness check.
    ///
    /// Pass `is_ready_now` evaluated while holding the same source lock so a producer cannot
    /// interleave between the readiness check and registration.
    pub fn register_and_recheck(
        &mut self,
        key: K,
        mode: SubscriptionMode,
        target: WakeTarget,
        is_ready_now: bool,
    ) -> RegisterStatus {
        if self.closed {
            return RegisterStatus::Closed;
        }
        if is_ready_now {
            self.stats.immediate_ready += 1;
            return match mode {
                SubscriptionMode::OneShot => RegisterStatus::Ready(None),
                SubscriptionMode::Persistent => {
                    let Some(lease) = self.alloc_slot(key, mode, false, target) else {
                        return RegisterStatus::Full;
                    };
                    RegisterStatus::Ready(Some(lease))
                }
            };
        }
        let bucket_key = key.clone();
        let Some(lease) = self.alloc_slot(key, mode, true, target) else {
            return RegisterStatus::Full;
        };
        self.link_to_bucket_tail(bucket_key, lease.index);
        RegisterStatus::Armed(lease)
    }

    /// Re-arm a persistent subscription after draining the source queue under the source lock.
    ///
    /// Pass `is_ready_now` evaluated under the same lock acquisition. If `is_ready_now` is
    /// `true`, the subscription remains disarmed and [`RearmStatus::Ready`] is returned so the
    /// caller drains again without losing a wakeup.
    pub fn rearm(&mut self, lease: SubscriptionLease, is_ready_now: bool) -> RearmStatus {
        if self.closed {
            return RearmStatus::Closed;
        }
        if lease.hub_id != self.id {
            self.stats.rejected += 1;
            return RearmStatus::Rejected;
        }
        let (mode, was_armed, key, prev, next) = {
            let Some(slot) = self.slots.get(lease.index as usize) else {
                self.stats.rejected += 1;
                return RearmStatus::Rejected;
            };
            if slot.generation != lease.generation {
                self.stats.rejected += 1;
                return RearmStatus::Rejected;
            }
            match &slot.state {
                HubSlotState::Occupied {
                    key,
                    mode,
                    armed,
                    prev_armed,
                    next_armed,
                    ..
                } => (*mode, *armed, key.clone(), *prev_armed, *next_armed),
                HubSlotState::Vacant { .. } => {
                    self.stats.rejected += 1;
                    return RearmStatus::Rejected;
                }
            }
        };

        if mode == SubscriptionMode::OneShot {
            self.stats.rejected += 1;
            return RearmStatus::Rejected;
        }

        if is_ready_now {
            self.stats.immediate_ready += 1;
            if was_armed {
                self.unlink_from_bucket(&key, prev, next);
                if let Some(HubSlot {
                    state:
                        HubSlotState::Occupied {
                            armed,
                            prev_armed,
                            next_armed,
                            ..
                        },
                    ..
                }) = self.slots.get_mut(lease.index as usize)
                {
                    *armed = false;
                    *prev_armed = NO_SLOT;
                    *next_armed = NO_SLOT;
                }
            }
            return RearmStatus::Ready;
        }

        if was_armed {
            return RearmStatus::AlreadyArmed;
        }

        self.link_to_bucket_tail(key, lease.index);
        RearmStatus::Armed
    }

    /// Cancel a live subscription in O(1) time and bump its slot generation.
    ///
    /// Returns `false` if `lease` is stale, already cancelled, or belongs to a different hub.
    pub fn cancel(&mut self, lease: SubscriptionLease) -> bool {
        if lease.hub_id != self.id {
            self.stats.rejected += 1;
            return false;
        }
        let (was_armed, key, prev, next) = {
            let Some(slot) = self.slots.get(lease.index as usize) else {
                self.stats.rejected += 1;
                return false;
            };
            if slot.generation != lease.generation {
                self.stats.rejected += 1;
                return false;
            }
            match &slot.state {
                HubSlotState::Occupied {
                    key,
                    armed,
                    prev_armed,
                    next_armed,
                    ..
                } => (*armed, key.clone(), *prev_armed, *next_armed),
                HubSlotState::Vacant { .. } => {
                    self.stats.rejected += 1;
                    return false;
                }
            }
        };

        if was_armed {
            self.unlink_from_bucket(&key, prev, next);
        }

        let Some(slot) = self.slots.get_mut(lease.index as usize) else {
            return false;
        };
        slot.generation = slot.generation.wrapping_add(1);
        slot.state = HubSlotState::Vacant {
            next_free: self.free_head,
        };
        self.free_head = lease.index;
        self.live_len -= 1;
        true
    }

    /// Whether `lease` currently names a live subscription in this hub.
    pub fn is_live(&self, lease: SubscriptionLease) -> bool {
        if lease.hub_id != self.id {
            return false;
        }
        self.slots.get(lease.index as usize).is_some_and(|slot| {
            slot.generation == lease.generation
                && matches!(slot.state, HubSlotState::Occupied { .. })
        })
    }

    /// Collect wake tickets for all armed subscriptions matching `key` without scanning other keys.
    ///
    /// One-shot subscriptions are retired immediately; persistent subscriptions are disarmed until
    /// re-armed via [`Self::rearm`]. Flush `batch` only after releasing the source lock.
    pub fn collect_key(&mut self, key: &K, batch: &mut WakeBatch) -> usize {
        if self.closed {
            return 0;
        }
        let Some(bucket) = self.buckets.remove(key) else {
            return 0;
        };

        let mut count = 0;
        let mut cursor = bucket.head;
        while cursor != NO_SLOT {
            let Some(slot) = self.slots.get_mut(cursor as usize) else {
                break;
            };
            let generation = slot.generation;
            let (mode, next) = match &slot.state {
                HubSlotState::Occupied {
                    mode, next_armed, ..
                } => (*mode, *next_armed),
                HubSlotState::Vacant { .. } => break,
            };

            self.stats.visited += 1;
            self.armed_len -= 1;

            let ticket_target = match mode {
                SubscriptionMode::OneShot => {
                    slot.generation = slot.generation.wrapping_add(1);
                    let prev_state = std::mem::replace(
                        &mut slot.state,
                        HubSlotState::Vacant {
                            next_free: self.free_head,
                        },
                    );
                    self.free_head = cursor;
                    self.live_len -= 1;
                    match prev_state {
                        HubSlotState::Occupied { target, .. } => target,
                        HubSlotState::Vacant { .. } => break,
                    }
                }
                SubscriptionMode::Persistent => {
                    let HubSlotState::Occupied {
                        armed,
                        prev_armed,
                        next_armed,
                        target,
                        ..
                    } = &mut slot.state
                    else {
                        break;
                    };
                    *armed = false;
                    *prev_armed = NO_SLOT;
                    *next_armed = NO_SLOT;
                    target.clone()
                }
            };

            batch.push(WakeTicket {
                lease: SubscriptionLease {
                    hub_id: self.id,
                    index: cursor,
                    generation,
                },
                reason: WakeReason::Ready,
                target: ticket_target,
            });
            self.stats.emitted += 1;
            count += 1;
            cursor = next;
        }
        count
    }

    /// Close the hub, retiring every live subscription and collecting [`WakeReason::Closed`]
    /// tickets into `batch`.
    ///
    /// Flush `batch` only after releasing the source lock.
    pub fn close(&mut self, batch: &mut WakeBatch) -> usize {
        if self.closed {
            return 0;
        }
        self.closed = true;
        self.buckets.clear();

        let mut count = 0;
        for index in 0..self.slots.len() {
            let Ok(slot_index) = u32::try_from(index) else {
                break;
            };
            let Some(slot) = self.slots.get_mut(index) else {
                break;
            };
            if !matches!(slot.state, HubSlotState::Occupied { .. }) {
                continue;
            }
            let generation = slot.generation;
            slot.generation = slot.generation.wrapping_add(1);
            let prev_state = std::mem::replace(
                &mut slot.state,
                HubSlotState::Vacant {
                    next_free: self.free_head,
                },
            );
            self.free_head = slot_index;
            self.live_len -= 1;

            let HubSlotState::Occupied { armed, target, .. } = prev_state else {
                continue;
            };
            if armed {
                self.armed_len -= 1;
            }
            self.stats.visited += 1;
            self.stats.emitted += 1;
            batch.push(WakeTicket {
                lease: SubscriptionLease {
                    hub_id: self.id,
                    index: slot_index,
                    generation,
                },
                reason: WakeReason::Closed,
                target,
            });
            count += 1;
        }
        count
    }

    fn alloc_slot(
        &mut self,
        key: K,
        mode: SubscriptionMode,
        armed: bool,
        target: WakeTarget,
    ) -> Option<SubscriptionLease> {
        if self.free_head != NO_SLOT {
            let index = self.free_head;
            let slot = self.slots.get_mut(index as usize)?;
            let HubSlotState::Vacant { next_free } = slot.state else {
                return None;
            };
            self.free_head = next_free;
            let generation = slot.generation;
            slot.state = HubSlotState::Occupied {
                key,
                mode,
                armed,
                target,
                prev_armed: NO_SLOT,
                next_armed: NO_SLOT,
            };
            self.live_len += 1;
            return Some(SubscriptionLease {
                hub_id: self.id,
                index,
                generation,
            });
        }

        let index = u32::try_from(self.slots.len()).ok()?;
        if index == NO_SLOT {
            return None;
        }
        let generation = 0;
        self.slots.push(HubSlot {
            generation,
            state: HubSlotState::Occupied {
                key,
                mode,
                armed,
                target,
                prev_armed: NO_SLOT,
                next_armed: NO_SLOT,
            },
        });
        self.live_len += 1;
        Some(SubscriptionLease {
            hub_id: self.id,
            index,
            generation,
        })
    }

    fn link_to_bucket_tail(&mut self, key: K, index: u32) {
        let bucket = self.buckets.entry(key).or_insert_with(Bucket::empty);
        let old_tail = bucket.tail;
        if let Some(HubSlot {
            state:
                HubSlotState::Occupied {
                    armed,
                    prev_armed,
                    next_armed,
                    ..
                },
            ..
        }) = self.slots.get_mut(index as usize)
        {
            *armed = true;
            *prev_armed = old_tail;
            *next_armed = NO_SLOT;
        }
        if old_tail == NO_SLOT {
            bucket.head = index;
        } else if let Some(HubSlot {
            state: HubSlotState::Occupied { next_armed, .. },
            ..
        }) = self.slots.get_mut(old_tail as usize)
        {
            *next_armed = index;
        }
        bucket.tail = index;
        bucket.len += 1;
        self.armed_len += 1;
    }

    fn unlink_from_bucket(&mut self, key: &K, prev: u32, next: u32) {
        if prev == NO_SLOT {
            if let Some(bucket) = self.buckets.get_mut(key) {
                bucket.head = next;
            }
        } else if let Some(HubSlot {
            state: HubSlotState::Occupied { next_armed, .. },
            ..
        }) = self.slots.get_mut(prev as usize)
        {
            *next_armed = next;
        }

        if next == NO_SLOT {
            if let Some(bucket) = self.buckets.get_mut(key) {
                bucket.tail = prev;
            }
        } else if let Some(HubSlot {
            state: HubSlotState::Occupied { prev_armed, .. },
            ..
        }) = self.slots.get_mut(next as usize)
        {
            *prev_armed = prev;
        }

        let remove_bucket = if let Some(bucket) = self.buckets.get_mut(key) {
            bucket.len = bucket.len.saturating_sub(1);
            bucket.len == 0
        } else {
            false
        };
        if remove_bucket {
            self.buckets.remove(key);
        }
        self.armed_len = self.armed_len.saturating_sub(1);
    }

    #[cfg(test)]
    pub(crate) fn set_slot_generation(
        &mut self,
        lease: SubscriptionLease,
        generation: u32,
    ) -> bool {
        if lease.hub_id != self.id {
            return false;
        }
        if let Some(slot) = self.slots.get_mut(lease.index as usize)
            && matches!(slot.state, HubSlotState::Occupied { .. })
        {
            slot.generation = generation;
            true
        } else {
            false
        }
    }
}
