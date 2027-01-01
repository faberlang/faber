//! Thin [`faber_leaf::mixed_wait`] adapter for `faber-compiler-host`,
//! preserving [`SourceKind::HostedDriverWake`] and [`Copy`] ergonomics for
//! [`super::driver::HostedDriver`] and existing host tests.

use faber_leaf::Reply;
use faber_leaf::mesh::MeshReadinessFilter;
pub use faber_leaf::mixed_wait::SourceStats;
use faber_leaf::mixed_wait::{
    MixedWaitOwner as LeafMixedWaitOwner, ReadySource as LeafReadySource,
    SourceKind as LeafSourceKind,
};
use faber_leaf::readiness::{RearmStatus, SourceId, WaitNotifier, WaitSet, WaitStats, WaitStatus};
use std::thread::ThreadId;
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

impl SourceKind {
    const fn from_leaf(kind: &LeafSourceKind) -> Option<Self> {
        match kind {
            LeafSourceKind::HttpListener { listener_id } => Some(Self::HttpListener {
                listener_id: *listener_id,
            }),
            LeafSourceKind::HttpClientPool { pool_id } => {
                Some(Self::HttpClientPool { pool_id: *pool_id })
            }
            LeafSourceKind::MeshNode { node_id, filter } => Some(Self::MeshNode {
                node_id: *node_id,
                filter: *filter,
            }),
            LeafSourceKind::ProcessPool => Some(Self::ProcessPool),
            LeafSourceKind::ExternalWake => Some(Self::HostedDriverWake),
            LeafSourceKind::Channel { .. } => None,
        }
    }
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

/// Single-owner multiplexer binding mixed leaf readiness sources onto one [`WaitSet`].
///
/// Delegates all registration, waiting, fairness tracking, cancellation, and
/// shutdown logic to [`faber_leaf::mixed_wait::MixedWaitOwner`].
pub struct MixedWaitOwner {
    inner: LeafMixedWaitOwner,
    ready_buf: Vec<LeafReadySource>,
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
            inner: LeafMixedWaitOwner::new(),
            ready_buf: Vec::with_capacity(16),
        }
    }

    /// Thread ID permitted to register, wait, finish turns, cancel, and shut down.
    pub const fn owner_thread(&self) -> ThreadId {
        self.inner.owner_thread()
    }

    /// Shared underlying [`WaitSet`] used for all registered sources.
    pub const fn wait_set(&self) -> &WaitSet {
        self.inner.wait_set()
    }

    /// Number of currently registered live sources.
    pub fn active_sources(&self) -> usize {
        self.inner.active_sources()
    }

    /// Whether `source` is currently registered with this owner.
    pub fn is_registered(&self, source: SourceId) -> bool {
        self.inner.is_registered(source)
    }

    /// Snapshot of work and rejection counters from the underlying [`WaitSet`].
    pub fn wait_stats(&self) -> WaitStats {
        self.inner.wait_stats()
    }

    /// Snapshot of per-source counters for `source`, if currently registered.
    pub fn source_stats(&self, source: SourceId) -> Option<SourceStats> {
        self.inner.source_stats(source)
    }

    /// Register an HTTP server listener with persistent readiness notifications.
    ///
    /// # Errors
    ///
    /// Returns an error off the owner thread, if `max_events` is zero, or if
    /// the listener is closed or the wait set cannot accept registrations.
    pub fn register_http_listener(
        &mut self,
        listener_id: i64,
        max_events: usize,
    ) -> Result<SourceId, String> {
        self.inner.register_http_listener(listener_id, max_events)
    }

    /// Register an HTTP client pool with persistent readiness notifications.
    ///
    /// # Errors
    ///
    /// Returns an error off the owner thread, if `max_events` is zero, or if
    /// the pool is closed or the wait set cannot accept registrations.
    pub fn register_http_pool(
        &mut self,
        pool_id: i64,
        max_events: usize,
    ) -> Result<SourceId, String> {
        self.inner.register_http_pool(pool_id, max_events)
    }

    /// Register a shared Mesh endpoint with filtered persistent readiness notifications.
    ///
    /// # Errors
    ///
    /// Returns an error off the owner thread, if `max_events` is zero, or if
    /// the Mesh node is closed or the wait set cannot accept registrations.
    pub fn register_mesh(
        &mut self,
        node_id: i64,
        filter: MeshReadinessFilter,
        max_events: usize,
    ) -> Result<SourceId, String> {
        self.inner.register_mesh(node_id, filter, max_events)
    }

    /// Register the supervised child-process pool with persistent readiness notifications.
    ///
    /// # Errors
    ///
    /// Returns an error off the owner thread, if `max_events` is zero, or if
    /// the process pool reactor is unavailable or closed.
    pub fn register_process_pool(&mut self, max_events: usize) -> Result<SourceId, String> {
        self.inner.register_process_pool(max_events)
    }

    /// Register a generic wake slot for [`super::driver::HostedDriver`] notifications.
    ///
    /// # Errors
    ///
    /// Returns an error off the owner thread or if the wait set is closed or full.
    pub fn register_driver_wake(&mut self) -> Result<(SourceId, WaitNotifier), String> {
        self.inner.register_external_wake()
    }

    /// Block on the shared [`WaitSet`] until at least one source is ready,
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
        out.clear();
        let status = self
            .inner
            .wait_into(deadline, max_sources, &mut self.ready_buf)?;
        for item in self.ready_buf.drain(..) {
            let Some(kind) = SourceKind::from_leaf(&item.kind) else {
                continue;
            };
            out.push(ReadySource {
                source: item.source,
                kind,
                max_events: item.max_events,
            });
        }
        Ok(status)
    }

    /// Record how many events the owner drained from `source` during the current turn.
    pub fn record_drained(&mut self, source: SourceId, count: usize) {
        self.inner.record_drained(source, count);
    }

    /// Drain the bounded event batch from a supported attached source.
    pub fn drain_source(&mut self, source: SourceId) -> Result<Vec<Reply>, String> {
        self.inner.drain_source(source)
    }

    /// Re-arm a persistent leaf source after a bounded drain, requeueing it at
    /// the FIFO tail if more events remain queued.
    ///
    /// # Errors
    ///
    /// Returns an error off the owner thread, if `source` is not a subscribed
    /// leaf source, or if the process pool reports an error.
    pub fn finish_source_turn(&mut self, source: SourceId) -> Result<RearmStatus, String> {
        self.inner.finish_source_turn(source)
    }

    /// Conclude a [`SourceKind::HostedDriverWake`] turn, optionally requeueing
    /// it at the FIFO tail when additional sessions remain ready.
    ///
    /// # Errors
    ///
    /// Returns an error off the owner thread or if `source` is not a registered
    /// driver wake source.
    pub fn finish_driver_turn(
        &mut self,
        source: SourceId,
        still_ready: bool,
    ) -> Result<bool, String> {
        self.inner.finish_external_wake_turn(source, still_ready)
    }

    /// Cancel one source's readiness lease and wait-set registration without
    /// disturbing sibling sources. Returns `Ok(false)` if already cancelled or unknown.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread.
    pub fn cancel(&mut self, source: SourceId) -> Result<bool, String> {
        self.inner.cancel(source)
    }

    /// Cancel all live readiness leases, clear all wait-set keys, and close the wait set.
    ///
    /// # Errors
    ///
    /// Returns an error if called off the owner thread.
    pub fn shutdown(&mut self) -> Result<usize, String> {
        self.inner.shutdown()
    }
}
