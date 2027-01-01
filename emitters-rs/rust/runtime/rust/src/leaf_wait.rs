//! Shared readiness-driven wait owner for non-blocking leaf event queue routes.
//!
//! Instead of spawning one OS thread per blocked `http:server_next_events`,
//! `http:client_next_events`, `channel:next_events`, `mesh:next_events`, or
//! `processus:pool_next_events` request, this module parks pending Sermo
//! [`ResponseSender`] instances on a single lazily-started [`WaitSet`] worker
//! backed by `faber_leaf::readiness` subscriptions.

use crate::{Cancellation, DispatchError, ResponseSender};
use faber_leaf::channel::ChannelReadinessFilter;
use faber_leaf::channel::ChannelWait;
use faber_leaf::mesh::MeshReadinessFilter;
use faber_leaf::mesh::MeshWait;
use faber_leaf::readiness::{
    RegisterStatus, SourceId, SubscriptionLease, SubscriptionMode, WaitKey, WaitNotifier, WaitSet,
    WaitStatus, WakeReason, WakeSignal, WakeTarget,
};
use faber_leaf::{Arg, LeafError, Reply};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const CONTROL_ENTRY_ID: u64 = 0;
const READY_BATCH_LIMIT: usize = 64;
const MAX_IMMEDIATE_REDRAINS: usize = 4;

const SERVER_NEXT_EVENTS_ROUTE: &str = "http:server_next_events";
const CLIENT_NEXT_EVENTS_ROUTE: &str = "http:client_next_events";
const CHANNEL_NEXT_EVENTS_ROUTE: &str = "channel:next_events";
const MESH_NEXT_EVENTS_ROUTE: &str = "mesh:next_events";
const PROCESS_POOL_NEXT_EVENTS_ROUTE: &str = "processus:pool_next_events";

/// Whether `route` (already normalized via `faber_leaf::normalize_route`) is
/// eligible for readiness-driven queue waiting.
pub(crate) fn is_wait_route(route: &str) -> bool {
    matches!(
        route,
        SERVER_NEXT_EVENTS_ROUTE
            | CLIENT_NEXT_EVENTS_ROUTE
            | CHANNEL_NEXT_EVENTS_ROUTE
            | MESH_NEXT_EVENTS_ROUTE
            | PROCESS_POOL_NEXT_EVENTS_ROUTE
    )
}

#[derive(Clone, Debug)]
enum ParsedSource {
    HttpListener(i64),
    HttpClientPool(i64),
    Channel(ChannelReadinessFilter),
    MeshNode(i64, MeshReadinessFilter),
    ProcessPool,
}

#[derive(Clone)]
pub(crate) enum QueueSource {
    HttpListener(i64),
    HttpClientPool(i64),
    Channel(ChannelWait),
    MeshNode(MeshWait),
    ProcessPool(faber_leaf::process::PoolWait),
}

impl QueueSource {
    const fn route(&self) -> &'static str {
        match self {
            Self::HttpListener(_) => SERVER_NEXT_EVENTS_ROUTE,
            Self::HttpClientPool(_) => CLIENT_NEXT_EVENTS_ROUTE,
            Self::Channel(_) => CHANNEL_NEXT_EVENTS_ROUTE,
            Self::MeshNode(_) => MESH_NEXT_EVENTS_ROUTE,
            Self::ProcessPool(_) => PROCESS_POOL_NEXT_EVENTS_ROUTE,
        }
    }

    fn subscribe(
        &self,
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> Result<RegisterStatus, LeafError> {
        Ok(match self {
            Self::HttpListener(id) => {
                faber_leaf::http::subscribe_listener_readiness(*id, mode, target)
            }
            Self::HttpClientPool(id) => {
                faber_leaf::http::subscribe_pool_readiness(*id, mode, target)
            }
            Self::Channel(wait) => wait.subscribe(mode, target),
            Self::MeshNode(wait) => wait.subscribe(mode, target),
            Self::ProcessPool(wait) => wait.subscribe(mode, target),
        })
    }

    fn cancel(&self, lease: SubscriptionLease) -> bool {
        match self {
            Self::HttpListener(id) => faber_leaf::http::cancel_listener_readiness(*id, lease),
            Self::HttpClientPool(id) => faber_leaf::http::cancel_pool_readiness(*id, lease),
            Self::Channel(wait) => wait.cancel(lease),
            Self::MeshNode(wait) => wait.cancel(lease),
            Self::ProcessPool(wait) => wait.cancel(lease),
        }
    }

    fn closed_result(&self) -> Result<Reply, LeafError> {
        match self {
            Self::HttpListener(_) => Err(LeafError::closed(
                SERVER_NEXT_EVENTS_ROUTE,
                "listener closed",
            )),
            Self::HttpClientPool(id) => Err(LeafError::closed(
                CLIENT_NEXT_EVENTS_ROUTE,
                format!("unknown client pool {id}"),
            )),
            _ => Ok(Reply::List(Vec::new())),
        }
    }
}

impl ParsedSource {
    fn bind(self) -> Result<QueueSource, LeafError> {
        Ok(match self {
            Self::HttpListener(id) => QueueSource::HttpListener(id),
            Self::HttpClientPool(id) => QueueSource::HttpClientPool(id),
            Self::Channel(filter) => QueueSource::Channel(faber_leaf::channel::bind_wait(filter)?),
            Self::MeshNode(id, filter) => {
                QueueSource::MeshNode(faber_leaf::mesh::bind_wait(id, filter)?)
            }
            Self::ProcessPool => QueueSource::ProcessPool(faber_leaf::process::bind_pool_wait()?),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WaitTimeout {
    Millis(u64),
    Infinite,
}

impl WaitTimeout {
    fn deadline(self) -> Option<Instant> {
        match self {
            Self::Millis(ms) => Instant::now().checked_add(Duration::from_millis(ms)),
            Self::Infinite => None,
        }
    }
}

#[derive(Clone, Debug)]
struct WaitRequest {
    source: ParsedSource,
    timeout: WaitTimeout,
    max_events: i64,
}

fn parse_optional_timeout(arg: Option<&Arg>, default_ms: u64) -> Option<WaitTimeout> {
    match arg {
        Some(Arg::Int(0)) => None,
        Some(Arg::Int(v)) if *v < 0 => Some(WaitTimeout::Infinite),
        Some(Arg::Int(v)) => Some(WaitTimeout::Millis(u64::try_from(*v).unwrap_or(0))),
        None | Some(Arg::Nil) => Some(WaitTimeout::Millis(default_ms)),
        Some(_) => None,
    }
}

fn parse_wait_request(route: &str, args: &[Arg]) -> Option<WaitRequest> {
    if !cfg!(unix) {
        return None;
    }
    match route {
        SERVER_NEXT_EVENTS_ROUTE => {
            let Some(Arg::Int(listener_id)) = args.first() else {
                return None;
            };
            let timeout_ms = match args.get(1) {
                Some(Arg::Int(ms)) if *ms > 0 => u64::try_from(*ms).unwrap_or(0),
                _ => 0,
            };
            if timeout_ms == 0 {
                return None;
            }
            let max_events = match args.get(2) {
                Some(Arg::Int(n)) if *n > 0 => *n,
                _ => 64,
            };
            Some(WaitRequest {
                source: ParsedSource::HttpListener(*listener_id),
                timeout: WaitTimeout::Millis(timeout_ms),
                max_events,
            })
        }
        CLIENT_NEXT_EVENTS_ROUTE => {
            let (Some(Arg::Int(pool_id)), Some(Arg::Int(timeout_i64)), Some(Arg::Int(max_events))) =
                (args.first(), args.get(1), args.get(2))
            else {
                return None;
            };
            if *timeout_i64 <= 0 {
                return None;
            }
            let timeout_ms = u64::try_from(*timeout_i64).unwrap_or(0);
            Some(WaitRequest {
                source: ParsedSource::HttpClientPool(*pool_id),
                timeout: WaitTimeout::Millis(timeout_ms),
                max_events: *max_events,
            })
        }
        CHANNEL_NEXT_EVENTS_ROUTE => {
            let timeout = parse_optional_timeout(args.first(), 100)?;
            let max_events = match args.get(1) {
                Some(Arg::Int(v)) if *v > 0 => *v,
                None | Some(Arg::Nil | Arg::Int(_)) => 64,
                Some(_) => return None,
            };
            let filter = match args.get(2) {
                None | Some(Arg::Nil) => ChannelReadinessFilter::Unmanaged,
                Some(Arg::Str(s)) if s.is_empty() => ChannelReadinessFilter::Unmanaged,
                Some(Arg::Str(s)) => ChannelReadinessFilter::Listener(s.clone()),
                Some(_) => return None,
            };
            Some(WaitRequest {
                source: ParsedSource::Channel(filter),
                timeout,
                max_events,
            })
        }
        MESH_NEXT_EVENTS_ROUTE => {
            let Some(Arg::Int(handle_id)) = args.first() else {
                return None;
            };
            let timeout = parse_optional_timeout(args.get(1), 50)?;
            let max_events = match args.get(2) {
                Some(Arg::Int(v)) if *v > 0 => *v,
                None | Some(Arg::Nil | Arg::Int(_)) => 128,
                Some(_) => return None,
            };
            let filter = match args.get(3) {
                None | Some(Arg::Nil | Arg::Bool(false)) => MeshReadinessFilter::General,
                Some(Arg::Bool(true)) => MeshReadinessFilter::ServerOnly,
                Some(_) => return None,
            };
            Some(WaitRequest {
                source: ParsedSource::MeshNode(*handle_id, filter),
                timeout,
                max_events,
            })
        }
        PROCESS_POOL_NEXT_EVENTS_ROUTE => {
            let timeout = parse_optional_timeout(args.first(), 100)?;
            let max_events = match args.get(1) {
                Some(Arg::Int(v)) if *v > 0 => *v,
                None | Some(Arg::Nil | Arg::Int(_)) => 64,
                Some(_) => return None,
            };
            Some(WaitRequest {
                source: ParsedSource::ProcessPool,
                timeout,
                max_events,
            })
        }
        _ => None,
    }
}

fn nonblocking_drain(source: &QueueSource, max_events: i64) -> Result<Reply, LeafError> {
    let route = source.route();
    let result = match source {
        QueueSource::HttpListener(id) | QueueSource::HttpClientPool(id) => {
            let drain_args = [Arg::Int(*id), Arg::Int(0), Arg::Int(max_events)];
            faber_leaf::serve(route, &drain_args)
        }
        QueueSource::Channel(wait) => Some(
            wait.drain(usize::try_from(max_events).unwrap_or(64))
                .map(Reply::List),
        ),
        QueueSource::MeshNode(wait) => Some(
            wait.drain(usize::try_from(max_events).unwrap_or(128))
                .map(Reply::List),
        ),
        QueueSource::ProcessPool(wait) => Some(
            wait.drain(usize::try_from(max_events).unwrap_or(64))
                .map(Reply::List),
        ),
    };
    match result {
        Some(result) => result,
        None => Err(LeafError::unavailable(
            route,
            format!("unsupported leaf route `{route}`"),
        )),
    }
}

fn static_wait_route(route: &str) -> &'static str {
    match route {
        SERVER_NEXT_EVENTS_ROUTE => SERVER_NEXT_EVENTS_ROUTE,
        CLIENT_NEXT_EVENTS_ROUTE => CLIENT_NEXT_EVENTS_ROUTE,
        CHANNEL_NEXT_EVENTS_ROUTE => CHANNEL_NEXT_EVENTS_ROUTE,
        MESH_NEXT_EVENTS_ROUTE => MESH_NEXT_EVENTS_ROUTE,
        _ => PROCESS_POOL_NEXT_EVENTS_ROUTE,
    }
}

fn is_earlier_deadline(prev: Option<Instant>, next: Option<Instant>) -> bool {
    matches!((prev, next), (None, Some(_))) || matches!((prev, next), (Some(p), Some(n)) if n < p)
}

fn is_empty_list(reply: &Reply) -> bool {
    matches!(reply, Reply::List(items) if items.is_empty())
}

/// Snapshot of driver occupancy and completion counters.
#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WaitDriverStats {
    pub worker_threads: usize,
    pub total_submitted: u64,
    pub total_registered: u64,
    pub active_registrations: usize,
    pub peak_registrations: usize,
    pub active_leases: usize,
    pub peak_leases: usize,
    pub immediate_completions: u64,
    pub delayed_completions: u64,
    pub timeout_completions: u64,
    pub closed_completions: u64,
    pub cancelled_completions: u64,
}

#[derive(Default)]
struct DriverMetrics {
    worker_threads: AtomicUsize,
    #[cfg(test)]
    total_submitted: AtomicU64,
    total_registered: AtomicU64,
    active_registrations: AtomicUsize,
    peak_registrations: AtomicUsize,
    active_leases: AtomicUsize,
    peak_leases: AtomicUsize,
    immediate_completions: AtomicU64,
    delayed_completions: AtomicU64,
    timeout_completions: AtomicU64,
    closed_completions: AtomicU64,
    cancelled_completions: AtomicU64,
}

impl DriverMetrics {
    #[cfg(test)]
    fn snapshot(&self) -> WaitDriverStats {
        WaitDriverStats {
            worker_threads: self.worker_threads.load(Ordering::Acquire),
            total_submitted: self.total_submitted.load(Ordering::Acquire),
            total_registered: self.total_registered.load(Ordering::Acquire),
            active_registrations: self.active_registrations.load(Ordering::Acquire),
            peak_registrations: self.peak_registrations.load(Ordering::Acquire),
            active_leases: self.active_leases.load(Ordering::Acquire),
            peak_leases: self.peak_leases.load(Ordering::Acquire),
            immediate_completions: self.immediate_completions.load(Ordering::Acquire),
            delayed_completions: self.delayed_completions.load(Ordering::Acquire),
            timeout_completions: self.timeout_completions.load(Ordering::Acquire),
            closed_completions: self.closed_completions.load(Ordering::Acquire),
            cancelled_completions: self.cancelled_completions.load(Ordering::Acquire),
        }
    }

    fn inc_registration(&self) {
        self.total_registered.fetch_add(1, Ordering::AcqRel);
        let active = self.active_registrations.fetch_add(1, Ordering::AcqRel) + 1;
        update_peak(&self.peak_registrations, active);
    }

    fn dec_registration(&self) {
        self.active_registrations.fetch_sub(1, Ordering::AcqRel);
    }

    fn inc_lease(&self) {
        let active = self.active_leases.fetch_add(1, Ordering::AcqRel) + 1;
        update_peak(&self.peak_leases, active);
    }

    fn dec_lease(&self) {
        self.active_leases.fetch_sub(1, Ordering::AcqRel);
    }
}

fn update_peak(peak: &AtomicUsize, value: usize) {
    let mut current = peak.load(Ordering::Acquire);
    while value > current {
        match peak.compare_exchange_weak(current, value, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => break,
            Err(observed) => current = observed,
        }
    }
}

#[derive(Debug, Default)]
struct EntryFlags {
    saw_closed: AtomicBool,
    cancelled: AtomicBool,
    ready: AtomicBool,
}

/// Handle stored on [`Cancellation`] to wake the shared wait driver when a
/// pending wait is cancelled or abandoned.
#[derive(Debug)]
pub(crate) struct CancelRegistration {
    notifier: WaitNotifier,
    flags: Arc<EntryFlags>,
}

impl CancelRegistration {
    fn notify(&self) {
        self.flags.cancelled.store(true, Ordering::Release);
        // Safe to invoke while holding the sermo lock: only touches atomic state
        // and the WaitSet mutex, never a source lock or ResponseSender.
        notify_best_effort(&self.notifier);
    }
}

fn notify_best_effort(notifier: &WaitNotifier) {
    // Late or duplicate notifications are expected when cancellation races
    // completion or shutdown; both WaitSet and source hubs reject stale keys.
    match notifier.notify() {
        faber_leaf::readiness::NotifyStatus::Queued
        | faber_leaf::readiness::NotifyStatus::Coalesced
        | faber_leaf::readiness::NotifyStatus::Rejected => {}
    }
}

struct EntryWakeSignal {
    notifier: WaitNotifier,
    flags: Arc<EntryFlags>,
}

impl WakeSignal for EntryWakeSignal {
    fn wake(&self, _lease: SubscriptionLease, reason: WakeReason) {
        match reason {
            WakeReason::Ready => self.flags.ready.store(true, Ordering::Release),
            WakeReason::Closed => self.flags.saw_closed.store(true, Ordering::Release),
        }
        // Safe to invoke strictly after the source lock is released.
        notify_best_effort(&self.notifier);
    }
}

struct PendingWait {
    source: QueueSource,
    max_events: i64,
    deadline: Option<Instant>,
    wait_key: WaitKey,
    notifier: WaitNotifier,
    lease: Option<SubscriptionLease>,
    flags: Arc<EntryFlags>,
    responses: ResponseSender,
    cancellation: Cancellation,
}

struct DriverState {
    entries: HashMap<u64, PendingWait>,
    deadlines: BTreeMap<(Instant, u64), ()>,
    next_entry_id: u64,
    shutdown: bool,
}

impl DriverState {
    fn new() -> Self {
        Self {
            entries: HashMap::new(),
            deadlines: BTreeMap::new(),
            // Reserve 0 for the internal control wake registration.
            next_entry_id: 1,
            shutdown: false,
        }
    }

    fn earliest_deadline(&self) -> Option<Instant> {
        self.deadlines.keys().next().map(|(instant, _)| *instant)
    }

    fn take_entry(&mut self, entry_id: u64) -> Option<PendingWait> {
        let entry = self.entries.remove(&entry_id)?;
        if let Some(deadline) = entry.deadline {
            self.deadlines.remove(&(deadline, entry_id));
        }
        Some(entry)
    }
}

struct DriverShared {
    wait_set: WaitSet,
    control_key: WaitKey,
    control_notifier: WaitNotifier,
    state: Mutex<DriverState>,
    metrics: DriverMetrics,
}

impl DriverShared {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, DriverState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub(crate) struct WaitDriver {
    shared: Arc<DriverShared>,
    worker: Option<JoinHandle<()>>,
}

impl WaitDriver {
    fn new() -> Result<Self, DispatchError> {
        let wait_set = WaitSet::new();
        let Some((control_key, control_notifier)) =
            wait_set.register_with_notifier(SourceId(CONTROL_ENTRY_ID))
        else {
            return Err(DispatchError::new(
                "leaf_wait_init_failed",
                "could not register control key on leaf wait set",
            ));
        };
        let shared = Arc::new(DriverShared {
            wait_set,
            control_key,
            control_notifier,
            state: Mutex::new(DriverState::new()),
            metrics: DriverMetrics::default(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::Builder::new()
            .name("faber-leaf-wait".to_owned())
            .spawn(move || run_driver(&worker_shared))
            .map_err(|error| {
                shared.wait_set.cancel(control_key);
                DispatchError::new("leaf_wait_spawn_failed", error.to_string())
            })?;
        shared.metrics.worker_threads.store(1, Ordering::Release);
        Ok(Self {
            shared,
            worker: Some(worker),
        })
    }

    #[cfg(test)]
    pub(crate) fn stats(&self) -> WaitDriverStats {
        self.shared.metrics.snapshot()
    }

    fn enqueue(
        &self,
        source: QueueSource,
        max_events: i64,
        deadline: Option<Instant>,
        responses: ResponseSender,
        cancellation: Cancellation,
    ) {
        let entry_id = {
            let mut state = self.shared.lock_state();
            if state.shutdown {
                drop(state);
                self.shared
                    .metrics
                    .cancelled_completions
                    .fetch_add(1, Ordering::AcqRel);
                drop(responses.cancel());
                return;
            }
            let id = state.next_entry_id;
            state.next_entry_id = state.next_entry_id.wrapping_add(1).max(1);
            id
        };
        let Some((wait_key, notifier)) = self
            .shared
            .wait_set
            .register_with_notifier(SourceId(entry_id))
        else {
            self.shared
                .metrics
                .cancelled_completions
                .fetch_add(1, Ordering::AcqRel);
            drop(responses.cancel());
            return;
        };
        let flags = Arc::new(EntryFlags::default());
        self.shared.metrics.inc_registration();
        let pending = PendingWait {
            source,
            max_events,
            deadline,
            wait_key,
            notifier: notifier.clone(),
            lease: None,
            flags: Arc::clone(&flags),
            responses,
            cancellation: cancellation.clone(),
        };
        {
            let mut slot = cancellation
                .wait_cancel
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *slot = Some(CancelRegistration { notifier, flags });
        }
        // Try to arm or complete immediately on the calling thread without
        // blocking; only insert into the driver map if a OneShot lease armed.
        complete_or_arm(&self.shared, entry_id, pending, true);
    }
}

impl Drop for WaitDriver {
    fn drop(&mut self) {
        {
            let mut state = self.shared.lock_state();
            state.shutdown = true;
            notify_best_effort(&self.shared.control_notifier);
        }
        self.shared.wait_set.close();
        if let Some(worker) = self.worker.take() {
            drop(worker.join());
        }
        if !self.shared.wait_set.cancel(self.shared.control_key) {
            // Control key was already retired before Drop.
        }
        self.shared
            .metrics
            .worker_threads
            .store(0, Ordering::Release);
    }
}

fn run_driver(shared: &DriverShared) {
    let mut ready = Vec::with_capacity(READY_BATCH_LIMIT);
    loop {
        let earliest = {
            let state = shared.lock_state();
            if state.shutdown {
                break;
            }
            state.earliest_deadline()
        };
        ready.clear();
        let status = shared
            .wait_set
            .wait_until(earliest, READY_BATCH_LIMIT, &mut ready);
        let now = Instant::now();
        let mut to_process = Vec::new();
        {
            let mut state = shared.lock_state();
            if state.shutdown {
                break;
            }
            for event in ready.drain(..) {
                let entry_id = event.source.0;
                if entry_id == CONTROL_ENTRY_ID {
                    continue;
                }
                if let Some(entry) = state.take_entry(entry_id) {
                    to_process.push((entry_id, entry));
                }
            }
            while let Some((&(deadline, entry_id), ())) = state.deadlines.first_key_value() {
                if deadline > now {
                    break;
                }
                state.deadlines.pop_first();
                if let Some(entry) = state.entries.remove(&entry_id) {
                    to_process.push((entry_id, entry));
                }
            }
        }
        for (entry_id, entry) in to_process {
            complete_or_arm(shared, entry_id, entry, false);
        }
        if status == WaitStatus::Closed {
            break;
        }
    }
    let remaining: Vec<PendingWait> = {
        let mut state = shared.lock_state();
        state.deadlines.clear();
        state.entries.drain().map(|(_, entry)| entry).collect()
    };
    for mut entry in remaining {
        retire_lease(shared, &mut entry);
        drop(entry.responses.cancel());
        shared
            .metrics
            .cancelled_completions
            .fetch_add(1, Ordering::AcqRel);
        retire_registration(shared, &entry);
    }
}

fn retire_lease(shared: &DriverShared, entry: &mut PendingWait) {
    if let Some(lease) = entry.lease.take() {
        if !entry.source.cancel(lease) {
            // Expected when a OneShot lease already fired or the source closed.
        }
        shared.metrics.dec_lease();
    }
}

fn retire_registration(shared: &DriverShared, entry: &PendingWait) {
    clear_cancel_registration(&entry.cancellation);
    if !shared.wait_set.cancel(entry.wait_key) {
        // Expected when the wait key was already retired.
    }
    shared.metrics.dec_registration();
}

fn clear_cancel_registration(cancellation: &Cancellation) {
    let mut slot = cancellation
        .wait_cancel
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    *slot = None;
}

fn is_cancelled(entry: &PendingWait) -> bool {
    entry.cancellation.is_cancelled() || entry.flags.cancelled.load(Ordering::Acquire)
}

fn finish_cancelled(shared: &DriverShared, mut entry: PendingWait) {
    retire_lease(shared, &mut entry);
    drop(entry.responses.cancel());
    shared
        .metrics
        .cancelled_completions
        .fetch_add(1, Ordering::AcqRel);
    retire_registration(shared, &entry);
}

fn finish_closed_after_drain(shared: &DriverShared, entry: PendingWait) {
    let result = match nonblocking_drain(&entry.source, entry.max_events) {
        Ok(reply) if !is_empty_list(&reply) => Ok(reply),
        Err(error) => Err(error),
        Ok(_) => entry.source.closed_result(),
    };
    if is_cancelled(&entry) {
        finish_cancelled(shared, entry);
        return;
    }
    let delivered = crate::leaf::deliver_leaf_result(&entry.responses, &entry.cancellation, result);
    if delivered {
        shared
            .metrics
            .closed_completions
            .fetch_add(1, Ordering::AcqRel);
    } else {
        shared
            .metrics
            .cancelled_completions
            .fetch_add(1, Ordering::AcqRel);
    }
    retire_registration(shared, &entry);
}

fn complete_or_arm(
    shared: &DriverShared,
    entry_id: u64,
    mut entry: PendingWait,
    from_caller: bool,
) {
    let mut immediate_redrains = 0usize;
    loop {
        if is_cancelled(&entry) {
            finish_cancelled(shared, entry);
            return;
        }
        retire_lease(shared, &mut entry);
        // Clear `ready` before draining so any wake emitted after a subsequent
        // re-subscribe is guaranteed to be observed on the next wakeup.
        entry.flags.ready.store(false, Ordering::Release);

        if !from_caller || immediate_redrains > 0 {
            let drained = nonblocking_drain(&entry.source, entry.max_events);
            if is_cancelled(&entry) {
                finish_cancelled(shared, entry);
                return;
            }
            match drained {
                Ok(reply) if !is_empty_list(&reply) => {
                    let delivered = crate::leaf::deliver_leaf_result(
                        &entry.responses,
                        &entry.cancellation,
                        Ok(reply),
                    );
                    if delivered {
                        if from_caller {
                            shared
                                .metrics
                                .immediate_completions
                                .fetch_add(1, Ordering::AcqRel);
                        } else {
                            shared
                                .metrics
                                .delayed_completions
                                .fetch_add(1, Ordering::AcqRel);
                        }
                    } else {
                        shared
                            .metrics
                            .cancelled_completions
                            .fetch_add(1, Ordering::AcqRel);
                    }
                    retire_registration(shared, &entry);
                    return;
                }
                Ok(_) => {}
                Err(error) => {
                    let is_closed = error.kind() == faber_leaf::LeafErrorKind::Closed;
                    let delivered = crate::leaf::deliver_leaf_result(
                        &entry.responses,
                        &entry.cancellation,
                        Err(error),
                    );
                    if !delivered {
                        shared
                            .metrics
                            .cancelled_completions
                            .fetch_add(1, Ordering::AcqRel);
                    } else if is_closed {
                        shared
                            .metrics
                            .closed_completions
                            .fetch_add(1, Ordering::AcqRel);
                    } else {
                        shared
                            .metrics
                            .delayed_completions
                            .fetch_add(1, Ordering::AcqRel);
                    }
                    retire_registration(shared, &entry);
                    return;
                }
            }
            if entry.flags.saw_closed.load(Ordering::Acquire) {
                finish_closed_after_drain(shared, entry);
                return;
            }
            if entry.deadline.is_some_and(|dl| dl <= Instant::now()) {
                let delivered = crate::leaf::deliver_leaf_result(
                    &entry.responses,
                    &entry.cancellation,
                    Ok(Reply::List(Vec::new())),
                );
                if delivered {
                    shared
                        .metrics
                        .timeout_completions
                        .fetch_add(1, Ordering::AcqRel);
                } else {
                    shared
                        .metrics
                        .cancelled_completions
                        .fetch_add(1, Ordering::AcqRel);
                }
                retire_registration(shared, &entry);
                return;
            }
        }

        let target = WakeTarget::Signal(Arc::new(EntryWakeSignal {
            notifier: entry.notifier.clone(),
            flags: Arc::clone(&entry.flags),
        }));
        match entry.source.subscribe(SubscriptionMode::OneShot, target) {
            Ok(RegisterStatus::Armed(lease)) => {
                entry.lease = Some(lease);
                shared.metrics.inc_lease();
                if is_cancelled(&entry) {
                    finish_cancelled(shared, entry);
                    return;
                }
                let (wake_control, renotify) = {
                    let mut state = shared.lock_state();
                    if state.shutdown {
                        drop(state);
                        finish_cancelled(shared, entry);
                        return;
                    }
                    let prev_earliest = state.earliest_deadline();
                    let new_deadline = entry.deadline;
                    if let Some(deadline) = new_deadline {
                        state.deadlines.insert((deadline, entry_id), ());
                    }
                    // Recheck cancel, Ready, and Closed under the driver lock so a
                    // wake emitted between subscribe and insert that run_driver
                    // already popped and skipped cannot strand this entry.
                    let needs_renotify = is_cancelled(&entry)
                        || entry.flags.ready.load(Ordering::Acquire)
                        || entry.flags.saw_closed.load(Ordering::Acquire);
                    let notifier = entry.notifier.clone();
                    state.entries.insert(entry_id, entry);
                    let wake_control = is_earlier_deadline(prev_earliest, new_deadline);
                    (wake_control, needs_renotify.then_some(notifier))
                };
                if let Some(notifier) = renotify {
                    notify_best_effort(&notifier);
                }
                if wake_control {
                    notify_best_effort(&shared.control_notifier);
                }
                return;
            }
            Ok(RegisterStatus::Ready(_)) => {
                immediate_redrains += 1;
                if immediate_redrains > MAX_IMMEDIATE_REDRAINS {
                    // Re-check once more on the driver thread by nudging self.
                    let notifier = entry.notifier.clone();
                    if is_cancelled(&entry) {
                        finish_cancelled(shared, entry);
                        return;
                    }
                    let wake_control = {
                        let mut state = shared.lock_state();
                        if state.shutdown {
                            drop(state);
                            finish_cancelled(shared, entry);
                            return;
                        }
                        let prev_earliest = state.earliest_deadline();
                        let new_deadline = entry.deadline;
                        if let Some(deadline) = new_deadline {
                            state.deadlines.insert((deadline, entry_id), ());
                        }
                        state.entries.insert(entry_id, entry);
                        is_earlier_deadline(prev_earliest, new_deadline)
                    };
                    notify_best_effort(&notifier);
                    if wake_control {
                        notify_best_effort(&shared.control_notifier);
                    }
                    return;
                }
            }
            Ok(RegisterStatus::Closed) => {
                finish_closed_after_drain(shared, entry);
                return;
            }
            Ok(RegisterStatus::Full) => {
                let error = LeafError::unavailable(
                    entry.source.route(),
                    "readiness subscription table is full",
                );
                let delivered = crate::leaf::deliver_leaf_result(
                    &entry.responses,
                    &entry.cancellation,
                    Err(error),
                );
                if delivered {
                    shared
                        .metrics
                        .delayed_completions
                        .fetch_add(1, Ordering::AcqRel);
                } else {
                    shared
                        .metrics
                        .cancelled_completions
                        .fetch_add(1, Ordering::AcqRel);
                }
                retire_registration(shared, &entry);
                return;
            }
            Err(error) => {
                let delivered = crate::leaf::deliver_leaf_result(
                    &entry.responses,
                    &entry.cancellation,
                    Err(error),
                );
                if delivered {
                    shared
                        .metrics
                        .delayed_completions
                        .fetch_add(1, Ordering::AcqRel);
                } else {
                    shared
                        .metrics
                        .cancelled_completions
                        .fetch_add(1, Ordering::AcqRel);
                }
                retire_registration(shared, &entry);
                return;
            }
        }
    }
}

static GLOBAL_DRIVER: OnceLock<WaitDriver> = OnceLock::new();
static GLOBAL_TOTAL_SUBMITTED: AtomicU64 = AtomicU64::new(0);
static GLOBAL_IMMEDIATE_COMPLETIONS: AtomicU64 = AtomicU64::new(0);
static GLOBAL_CANCELLED_COMPLETIONS: AtomicU64 = AtomicU64::new(0);

fn global_driver() -> Result<&'static WaitDriver, DispatchError> {
    if let Some(driver) = GLOBAL_DRIVER.get() {
        return Ok(driver);
    }
    let created = WaitDriver::new()?;
    if GLOBAL_DRIVER.set(created).is_err() {
        // Another thread initialized GLOBAL_DRIVER first; `created` drops and joins cleanly.
    }
    GLOBAL_DRIVER.get().ok_or_else(|| {
        DispatchError::new("leaf_wait_init_failed", "global wait driver unavailable")
    })
}

/// Snapshot global leaf wait driver stats (including requests handled without
/// waking the driver thread).
#[cfg(test)]
pub(crate) fn global_stats() -> WaitDriverStats {
    let mut stats = GLOBAL_DRIVER
        .get()
        .map_or_else(WaitDriverStats::default, WaitDriver::stats);
    stats.total_submitted += GLOBAL_TOTAL_SUBMITTED.load(Ordering::Acquire);
    stats.immediate_completions += GLOBAL_IMMEDIATE_COMPLETIONS.load(Ordering::Acquire);
    stats.cancelled_completions += GLOBAL_CANCELLED_COMPLETIONS.load(Ordering::Acquire);
    stats
}

/// Wake a registered leaf wait entry immediately when its [`Cancellation`] fires.
pub(crate) fn notify_cancellation(cancellation: &Cancellation) {
    let registration = cancellation
        .wait_cancel
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    if let Some(registration) = registration.as_ref() {
        registration.notify();
    }
}

/// Dispatch an eligible queue wait route (`http:server_next_events`,
/// `http:client_next_events`, `channel:next_events`, `mesh:next_events`, or
/// `processus:pool_next_events`) using non-blocking drain and the shared wait set.
pub(crate) fn start(
    route: &str,
    args: &[Arg],
    responses: ResponseSender,
    cancellation: Cancellation,
) -> Result<(), DispatchError> {
    GLOBAL_TOTAL_SUBMITTED.fetch_add(1, Ordering::AcqRel);
    if cancellation.is_cancelled() {
        GLOBAL_CANCELLED_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
        drop(responses.cancel());
        return Ok(());
    }
    let Some(wait_req) = parse_wait_request(route, args) else {
        // Invalid openers, non-Unix platforms, and non-blocking timeout_ms == 0
        // all complete immediately via the authoritative leaf handler.
        let result = match faber_leaf::serve(route, args) {
            Some(result) => result,
            None => Err(LeafError::unavailable(
                static_wait_route(route),
                format!("unsupported leaf route `{route}`"),
            )),
        };
        if crate::leaf::deliver_leaf_result(&responses, &cancellation, result) {
            GLOBAL_IMMEDIATE_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
        } else {
            GLOBAL_CANCELLED_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
        }
        return Ok(());
    };
    let source = match wait_req.source.bind() {
        Ok(source) => source,
        Err(error) => {
            if crate::leaf::deliver_leaf_result(&responses, &cancellation, Err(error)) {
                GLOBAL_IMMEDIATE_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
            } else {
                GLOBAL_CANCELLED_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
            }
            return Ok(());
        }
    };
    let fast_result = nonblocking_drain(&source, wait_req.max_events);
    if cancellation.is_cancelled() {
        GLOBAL_CANCELLED_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
        drop(responses.cancel());
        return Ok(());
    }
    match fast_result {
        Ok(reply) if !is_empty_list(&reply) => {
            if crate::leaf::deliver_leaf_result(&responses, &cancellation, Ok(reply)) {
                GLOBAL_IMMEDIATE_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
            } else {
                GLOBAL_CANCELLED_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
            }
            return Ok(());
        }
        Err(error) => {
            if crate::leaf::deliver_leaf_result(&responses, &cancellation, Err(error)) {
                GLOBAL_IMMEDIATE_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
            } else {
                GLOBAL_CANCELLED_COMPLETIONS.fetch_add(1, Ordering::AcqRel);
            }
            return Ok(());
        }
        Ok(_) => {}
    }
    let deadline = wait_req.timeout.deadline();
    let driver = global_driver()?;
    driver.enqueue(
        source,
        wait_req.max_events,
        deadline,
        responses,
        cancellation,
    );
    Ok(())
}

#[cfg(test)]
#[path = "leaf_wait_test.rs"]
mod leaf_wait_test;
