//! Owner-thread multiplexer over one [`faber_leaf::readiness::WaitSet`] for
//! HTTP listeners, HTTP client pools, shared Mesh endpoints, supervised child
//! process pools, and [`super::driver::HostedDriver`] wakes.
//!
//! Each source retains its own reactor and shard ownership; this module holds
//! only generational readiness leases, bounded drain caps, and fair turn
//! bookkeeping. All mutating and waiting operations assert execution on the
//! thread that constructed [`MixedWaitOwner`].

use faber_leaf::http::{
    cancel_listener_readiness, cancel_pool_readiness, rearm_listener_readiness,
    rearm_pool_readiness, subscribe_listener_readiness, subscribe_pool_readiness,
};
use faber_leaf::mesh::{self, MeshReadinessFilter};
use faber_leaf::process;
use faber_leaf::readiness::{
    ReadyEvent, RearmStatus, RegisterStatus, SourceId, SubscriptionLease, SubscriptionMode,
    WaitKey, WaitNotifier, WaitSet, WaitStats, WaitStatus, WakeTarget,
};
use std::collections::BTreeMap;
use std::thread::{self, ThreadId};
use std::time::Instant;

/// Readiness source family registered with a [`MixedWaitOwner`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    /// Sharded HTTP server listener inbox (preserves listener shard ownership).
    HttpListener {
        /// Handle returned by `http:server_bind`.
        listener_id: i64,
    },
    /// HTTP client connection pool event queue.
    HttpClientPool {
        /// Handle returned by `http:client_open_pool`.
        pool_id: i64,
    },
    /// Filtered readiness subscription on a Mesh node event queue.
    MeshNode {
        /// Handle returned by `mesh:start_node` or [`crate::hosted_mesh::HostedMesh::node_id`].
        node_id: i64,
        /// Readiness filter matching either server-only or general events.
        filter: MeshReadinessFilter,
    },
    /// Global supervised child-process pool event queue.
    ProcessPool,
    /// Wake registration driven by [`super::driver::HostedDriver`]'s notify callback.
    HostedDriverWake,
}

/// Ready source delivered by [`MixedWaitOwner::wait_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadySource {
    /// Caller-facing identifier returned during registration.
    pub source: SourceId,
    /// Kind of readiness source that woke.
    pub kind: SourceKind,
    /// Maximum number of events recommended for this bounded turn.
    pub max_events: usize,
}

/// Per-source fairness and work counters tracked by [`MixedWaitOwner`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SourceStats {
    /// Number of turns on which this source was surfaced as ready.
    pub ready_visits: u64,
    /// Number of turns that yielded via [`WaitSet::finish_turn`] with more work queued.
    pub requeues: u64,
    /// Total events recorded as drained for this source.
    pub drained_events: u64,
    /// Largest single-turn drained batch recorded for this source.
    pub peak_batch: usize,
    /// Configured per-turn event bound.
    pub max_events: usize,
}

struct RegisteredSource {
    kind: SourceKind,
    key: WaitKey,
    lease: Option<SubscriptionLease>,
    stats: SourceStats,
}

/// Single-owner multiplexer binding mixed leaf readiness sources onto one [`WaitSet`].
///
/// The owner performs a single blocking wait via [`Self::wait_into`], drains
/// each surfaced source with a bounded budget, and finishes each turn via
/// [`Self::finish_source_turn`] (or [`Self::finish_driver_turn`]). Continuously
/// ready sources requeue at the FIFO tail so colder peers are never starved.
pub struct MixedWaitOwner {
    owner_thread: ThreadId,
    wait_set: WaitSet,
    sources: BTreeMap<SourceId, RegisteredSource>,
    next_source_id: u64,
    ready_buf: Vec<ReadyEvent>,
}

impl Default for MixedWaitOwner {
    fn default() -> Self {
        Self::new()
    }
}

impl MixedWaitOwner {
    /// Create a new mixed-source owner pinned to the current thread.
    pub fn new() -> Self {
        Self {
            owner_thread: thread::current().id(),
            wait_set: WaitSet::new(),
            sources: BTreeMap::new(),
            next_source_id: 1,
            ready_buf: Vec::with_capacity(16),
        }
    }

    /// Thread ID permitted to register, wait, finish turns, cancel, and shut down.
    pub const fn owner_thread(&self) -> ThreadId {
        self.owner_thread
    }

    /// Shared underlying [`WaitSet`] used for all registered sources.
    pub const fn wait_set(&self) -> &WaitSet {
        &self.wait_set
    }

    /// Number of currently registered live sources.
    pub fn active_sources(&self) -> usize {
        self.sources.len()
    }

    /// Whether `source` is currently registered with this owner.
    pub fn is_registered(&self, source: SourceId) -> bool {
        self.sources.contains_key(&source)
    }

    /// Snapshot of work and rejection counters from the underlying [`WaitSet`].
    pub fn wait_stats(&self) -> WaitStats {
        self.wait_set.stats()
    }

    /// Snapshot of per-source counters for `source`, if currently registered.
    pub fn source_stats(&self, source: SourceId) -> Option<SourceStats> {
        self.sources.get(&source).map(|entry| entry.stats)
    }

    /// Register an HTTP server listener with persistent readiness notifications.
    ///
    /// Preserves the listener's own shard topology inside `faber-leaf`.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread, if `max_events` is zero,
    /// or if the listener is closed or the wait set cannot accept registrations.
    pub fn register_http_listener(
        &mut self,
        listener_id: i64,
        max_events: usize,
    ) -> Result<SourceId, String> {
        let kind = SourceKind::HttpListener { listener_id };
        self.register_subscribed(kind, max_events, |target| {
            Ok(subscribe_listener_readiness(
                listener_id,
                SubscriptionMode::Persistent,
                target,
            ))
        })
    }

    /// Register an HTTP client pool with persistent readiness notifications.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread, if `max_events` is zero,
    /// or if the pool is closed or the wait set cannot accept registrations.
    pub fn register_http_pool(
        &mut self,
        pool_id: i64,
        max_events: usize,
    ) -> Result<SourceId, String> {
        let kind = SourceKind::HttpClientPool { pool_id };
        self.register_subscribed(kind, max_events, |target| {
            Ok(subscribe_pool_readiness(
                pool_id,
                SubscriptionMode::Persistent,
                target,
            ))
        })
    }

    /// Register a shared Mesh endpoint with filtered persistent readiness notifications.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread, if `max_events` is zero,
    /// or if the Mesh node is closed or the wait set cannot accept registrations.
    pub fn register_mesh(
        &mut self,
        node_id: i64,
        filter: MeshReadinessFilter,
        max_events: usize,
    ) -> Result<SourceId, String> {
        let kind = SourceKind::MeshNode { node_id, filter };
        self.register_subscribed(kind, max_events, |target| {
            Ok(mesh::subscribe_readiness(
                node_id,
                filter,
                SubscriptionMode::Persistent,
                target,
            ))
        })
    }

    /// Register the supervised child-process pool with persistent readiness notifications.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread, if `max_events` is zero,
    /// or if the process pool reactor is unavailable or closed.
    pub fn register_process_pool(&mut self, max_events: usize) -> Result<SourceId, String> {
        self.register_subscribed(SourceKind::ProcessPool, max_events, |target| {
            process::subscribe_pool_readiness(SubscriptionMode::Persistent, target)
                .map_err(|err| err.to_string())
        })
    }

    /// Register a generic wake slot for [`super::driver::HostedDriver`] notifications.
    ///
    /// Pass the returned [`WaitNotifier`] into `HostedDriver::new` so session
    /// wakes resume on the same blocking wait as all leaf I/O sources.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread or if the wait set is closed.
    pub fn register_driver_wake(&mut self) -> Result<(SourceId, WaitNotifier), String> {
        self.assert_owner_thread()?;
        let source = self.alloc_source_id();
        let (key, notifier) = self
            .wait_set
            .register_with_notifier(source)
            .ok_or_else(|| "wait set closed or full".to_owned())?;
        self.sources.insert(
            source,
            RegisteredSource {
                kind: SourceKind::HostedDriverWake,
                key,
                lease: None,
                stats: SourceStats {
                    max_events: 1,
                    ..SourceStats::default()
                },
            },
        );
        Ok((source, notifier))
    }

    /// Block on the single shared [`WaitSet`] until at least one source is ready,
    /// `deadline` elapses, or the wait set closes.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread.
    pub fn wait_into(
        &mut self,
        deadline: Option<Instant>,
        max_sources: usize,
        out: &mut Vec<ReadySource>,
    ) -> Result<WaitStatus, String> {
        self.assert_owner_thread()?;
        out.clear();
        self.ready_buf.clear();
        let status = self
            .wait_set
            .wait_until(deadline, max_sources, &mut self.ready_buf);
        for event in self.ready_buf.drain(..) {
            if let Some(entry) = self.sources.get_mut(&event.source) {
                entry.stats.ready_visits += 1;
                out.push(ReadySource {
                    source: event.source,
                    kind: entry.kind,
                    max_events: entry.stats.max_events,
                });
            }
        }
        Ok(status)
    }

    /// Record how many events the owner drained from `source` during the current turn.
    pub fn record_drained(&mut self, source: SourceId, count: usize) {
        if let Some(entry) = self.sources.get_mut(&source) {
            entry.stats.drained_events += count as u64;
            entry.stats.peak_batch = entry.stats.peak_batch.max(count);
        }
    }

    /// Re-arm a persistent leaf source after a bounded drain, requeueing it at the
    /// FIFO tail if more events remain queued.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread, if `source` is not a
    /// subscribed leaf source, or if the process pool reports an error.
    pub fn finish_source_turn(&mut self, source: SourceId) -> Result<RearmStatus, String> {
        self.assert_owner_thread()?;
        let entry = self
            .sources
            .get_mut(&source)
            .ok_or_else(|| "source is not registered".to_owned())?;
        let Some(lease) = entry.lease else {
            return Err("source has no readiness lease".to_owned());
        };
        let status = match entry.kind {
            SourceKind::HttpListener { listener_id } => {
                rearm_listener_readiness(listener_id, lease)
            }
            SourceKind::HttpClientPool { pool_id } => rearm_pool_readiness(pool_id, lease),
            SourceKind::MeshNode { node_id, filter } => {
                mesh::rearm_readiness(node_id, lease, filter)
            }
            SourceKind::ProcessPool => {
                process::rearm_pool_readiness(lease).map_err(|err| err.to_string())?
            }
            SourceKind::HostedDriverWake => {
                return Err("use finish_driver_turn for hosted driver wake sources".to_owned());
            }
        };
        match status {
            RearmStatus::Ready => {
                if self.wait_set.finish_turn(entry.key, true) {
                    entry.stats.requeues += 1;
                }
            }
            RearmStatus::Armed | RearmStatus::AlreadyArmed => {
                self.wait_set.finish_turn(entry.key, false);
            }
            RearmStatus::Closed | RearmStatus::Rejected => {
                entry.lease = None;
            }
        }
        Ok(status)
    }

    /// Conclude a [`SourceKind::HostedDriverWake`] turn, optionally requeueing it at
    /// the FIFO tail when additional sessions remain ready.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread or if `source` is not a
    /// registered driver wake source.
    pub fn finish_driver_turn(
        &mut self,
        source: SourceId,
        still_ready: bool,
    ) -> Result<bool, String> {
        self.assert_owner_thread()?;
        let entry = self
            .sources
            .get_mut(&source)
            .ok_or_else(|| "source is not registered".to_owned())?;
        if entry.kind != SourceKind::HostedDriverWake {
            return Err("source is not a hosted driver wake".to_owned());
        }
        let requeued = self.wait_set.finish_turn(entry.key, still_ready);
        if requeued {
            entry.stats.requeues += 1;
        }
        Ok(requeued)
    }

    /// Cancel one source's readiness lease and wait-set registration without
    /// disturbing sibling sources.
    ///
    /// Returns `Ok(false)` if `source` was already cancelled or unknown.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread.
    pub fn cancel(&mut self, source: SourceId) -> Result<bool, String> {
        self.assert_owner_thread()?;
        let Some(entry) = self.sources.remove(&source) else {
            return Ok(false);
        };
        Ok(cancel_entry(&self.wait_set, entry))
    }

    /// Cancel all live readiness leases, clear all wait-set keys, and close the wait set.
    ///
    /// Returns the number of registered sources whose lease and wait-set key were
    /// both live at shutdown.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread.
    pub fn shutdown(&mut self) -> Result<usize, String> {
        self.assert_owner_thread()?;
        Ok(self.shutdown_inner())
    }

    fn shutdown_inner(&mut self) -> usize {
        let entries = std::mem::take(&mut self.sources);
        let mut cancelled = 0usize;
        for (_, entry) in entries {
            if cancel_entry(&self.wait_set, entry) {
                cancelled += 1;
            }
        }
        self.wait_set.close();
        cancelled
    }

    fn register_subscribed(
        &mut self,
        kind: SourceKind,
        max_events: usize,
        subscribe: impl FnOnce(WakeTarget) -> Result<RegisterStatus, String>,
    ) -> Result<SourceId, String> {
        self.assert_owner_thread()?;
        if max_events == 0 {
            return Err("max_events must be nonzero".to_owned());
        }
        let source = self.alloc_source_id();
        let (key, notifier) = self
            .wait_set
            .register_with_notifier(source)
            .ok_or_else(|| "wait set closed or full".to_owned())?;
        let status = match subscribe(WakeTarget::WaitSet(notifier)) {
            Ok(status) => status,
            Err(err) => {
                self.wait_set.cancel(key);
                return Err(err);
            }
        };
        let lease = match status {
            RegisterStatus::Armed(lease) => lease,
            RegisterStatus::Ready(Some(lease)) => {
                self.wait_set.notify(key);
                lease
            }
            RegisterStatus::Ready(None) => {
                self.wait_set.cancel(key);
                return Err("persistent subscription returned no lease".to_owned());
            }
            RegisterStatus::Closed => {
                self.wait_set.cancel(key);
                return Err("source is closed".to_owned());
            }
            RegisterStatus::Full => {
                self.wait_set.cancel(key);
                return Err("source readiness hub is full".to_owned());
            }
        };
        self.sources.insert(
            source,
            RegisteredSource {
                kind,
                key,
                lease: Some(lease),
                stats: SourceStats {
                    max_events,
                    ..SourceStats::default()
                },
            },
        );
        Ok(source)
    }

    fn alloc_source_id(&mut self) -> SourceId {
        let id = SourceId(self.next_source_id);
        self.next_source_id = self.next_source_id.saturating_add(1);
        id
    }

    fn assert_owner_thread(&self) -> Result<(), String> {
        if thread::current().id() == self.owner_thread {
            Ok(())
        } else {
            Err("mixed wait owner used from non-owner thread".to_owned())
        }
    }
}

impl Drop for MixedWaitOwner {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

fn cancel_entry(wait_set: &WaitSet, entry: RegisteredSource) -> bool {
    let lease_cancelled = match entry.lease {
        Some(lease) => match entry.kind {
            SourceKind::HttpListener { listener_id } => {
                cancel_listener_readiness(listener_id, lease)
            }
            SourceKind::HttpClientPool { pool_id } => cancel_pool_readiness(pool_id, lease),
            SourceKind::MeshNode { node_id, .. } => mesh::cancel_readiness(node_id, lease),
            SourceKind::ProcessPool => process::cancel_pool_readiness(lease).unwrap_or(false),
            SourceKind::HostedDriverWake => true,
        },
        None => true,
    };
    let key_cancelled = wait_set.cancel(entry.key);
    lease_cancelled && key_cancelled
}
