//! Explicit batch & async-work state machine for [`crate::system::SystemCudaDriver`].
//!
//! Generic over event handle `E` and free of CUDA FFI so its transitions can be
//! verified by bounded model checking on any platform (including macOS/Linux
//! without a CUDA driver).
//!
//! ## Invariants enforced by construction + bounded model check
//! 1. **No forgotten `sync()`:** Every enqueued async operation (launch, async
//!    upload, async readback, async clear, `alloc_zeroed`, peer copy, or ordering
//!    event) transitions `Idle -> Active` through one choke point. `needs_sync()`
//!    is simply `self.active.is_some()`, making it unrepresentable for `clear()`
//!    or `alloc_zeroed()` to push a transfer event while leaving `sync()` as a no-op.
//! 2. **Atomic retirement:** `retire()` transitions `Active -> Idle` and drains
//!    every launch count, timing event pair, transfer event, and dependency event
//!    together.
//! 3. **Exact launch-event parity:** `step_events.len() == launches` in every state.
//! 4. **Ordered partial retirement:** a transfer event carries the stream it
//!    orders and the sequence number reserved before it was enqueued.
//!    `retire_transfer_stream_through(seq)` drains exactly the transfer-stream
//!    events up to and including `seq`, never an `Other` event, and leaves the
//!    batch active; `retire()` still drains everything.
//! 5. **Watermark-governed markers:** buffer and readback markers carry
//!    `(event, seq, stream)` and are read through `is_live(seq, stream)` /
//!    `live_event(marker)`, so retired markers go dead in O(1) before their
//!    underlying events are returned to a pool or re-recorded.

/// Which stream a pending transfer event orders.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StreamTag {
    /// The stream-ordered copy stream: events complete in enqueue order.
    TransferStream,
    /// Any other stream (the compute stream), unordered relative to copies.
    Other,
}

/// A stream completion marker whose liveness is governed by [`BatchMachine`]
/// retirement watermarks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Marker<E> {
    pub event: E,
    pub seq: u64,
    pub stream: StreamTag,
}

/// One pending transfer event with the stream it orders and its reserved seq.
#[derive(Debug)]
struct TransferEvent<E> {
    event: E,
    stream: StreamTag,
    seq: u64,
}

/// A retired batch drained atomically on `cuCtxSynchronize` or driver drop.
#[derive(Debug)]
pub struct RetiredBatch<E> {
    pub launches: u64,
    pub step_events: Vec<(Option<E>, Option<E>)>,
    pub transfer_events: Vec<E>,
    pub dependency_events: Vec<(E, E)>,
}

impl<E> Default for RetiredBatch<E> {
    fn default() -> Self {
        Self {
            launches: 0,
            step_events: Vec::new(),
            transfer_events: Vec::new(),
            dependency_events: Vec::new(),
        }
    }
}

/// Active batch fields held only while at least one launch or async operation
/// is queued on the CUDA streams.
#[derive(Debug)]
struct ActiveBatch<E> {
    launches: u64,
    step_events: Vec<(Option<E>, Option<E>)>,
    transfer_events: Vec<TransferEvent<E>>,
    dependency_events: Vec<(E, E)>,
}

impl<E> Default for ActiveBatch<E> {
    fn default() -> Self {
        Self {
            launches: 0,
            step_events: Vec::new(),
            transfer_events: Vec::new(),
            dependency_events: Vec::new(),
        }
    }
}

/// Explicit state machine owning CUDA pending launch counts and stream events.
///
/// `active: None` is `Idle`; `active: Some(_)` is `Active`.
#[derive(Debug)]
pub struct BatchMachine<E> {
    active: Option<ActiveBatch<E>>,
    /// The next sequence number an enqueued operation will be tagged with.
    /// Monotonic across retired batches; never reset.
    next_seq: u64,
    /// Completed sequence prefixes, retained across batches.
    transfer_retired_through: u64,
    all_retired_through: u64,
}

impl<E> Default for BatchMachine<E> {
    fn default() -> Self {
        Self {
            active: None,
            next_seq: 1,
            transfer_retired_through: 0,
            all_retired_through: 0,
        }
    }
}

impl<E> BatchMachine<E> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            active: None,
            next_seq: 1,
            transfer_retired_through: 0,
            all_retired_through: 0,
        }
    }

    /// Reserve the sequence number of the operation that is about to be
    /// enqueued. Reserve before enqueueing so the operation's staging can be
    /// tagged with the same number its completion event carries.
    pub const fn reserve_seq(&mut self) -> u64 {
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        seq
    }

    /// Whether a reserved marker is newer than the completed prefix of its stream.
    #[must_use]
    pub const fn is_live(&self, seq: u64, stream: StreamTag) -> bool {
        match stream {
            StreamTag::TransferStream => seq > self.transfer_retired_through,
            StreamTag::Other => seq > self.all_retired_through,
        }
    }

    /// Return the marker's event handle if and only if its sequence number is
    /// still newer than the completed prefix of its stream.
    #[must_use]
    pub fn live_event(&self, marker: Option<Marker<E>>) -> Option<E> {
        marker.and_then(|marker| {
            self.is_live(marker.seq, marker.stream)
                .then_some(marker.event)
        })
    }

    /// Whether any launch or asynchronous stream operation awaits `cuCtxSynchronize`.
    #[must_use]
    pub const fn needs_sync(&self) -> bool {
        self.active.is_some()
    }

    #[must_use]
    pub const fn pending_launches(&self) -> u64 {
        match &self.active {
            None => 0,
            Some(active) => active.launches,
        }
    }

    #[must_use]
    pub fn dependency_event_count(&self) -> usize {
        match &self.active {
            None => 0,
            Some(active) => active.dependency_events.len(),
        }
    }

    #[must_use]
    pub fn last_launch_end_event(&self) -> Option<E>
    where
        E: Copy,
    {
        self.active
            .as_ref()
            .and_then(|active| active.step_events.last().and_then(|(_, end)| *end))
    }

    /// Record an accepted kernel launch and its optional `(start, end)` timing events.
    pub fn record_launch(&mut self, events: (Option<E>, Option<E>)) {
        let active = self.active.get_or_insert_with(ActiveBatch::default);
        active.launches = active.launches.saturating_add(1);
        active.step_events.push(events);
    }

    /// Mark that an asynchronous non-launch stream operation (upload, readback,
    /// clear, or peer copy) was enqueued and requires synchronization.
    pub fn mark_async_op(&mut self) {
        if self.active.is_none() {
            self.active = Some(ActiveBatch::default());
        }
    }

    /// Record a stream-ordering transfer event, tagged with the stream it
    /// orders and the sequence number reserved before it was enqueued
    /// (automatically marks the batch active).
    pub fn push_transfer_event(&mut self, event: E, stream: StreamTag, seq: u64) {
        self.active
            .get_or_insert_with(ActiveBatch::default)
            .transfer_events
            .push(TransferEvent { event, stream, seq });
    }

    /// Drain the transfer-stream events with a sequence number at or below
    /// `through`, leaving every launch, timing event, dependency event and
    /// `Other` event in the batch. The batch stays active.
    ///
    /// Only the transfer stream runs in order, so a completed transfer-stream
    /// event proves every earlier transfer-stream operation finished; an
    /// `Other` event proves nothing about the transfer stream and is kept.
    pub fn retire_transfer_stream_through(&mut self, through: u64) -> Vec<E> {
        self.transfer_retired_through = self
            .transfer_retired_through
            .max(through.min(self.next_seq - 1));
        let Some(active) = self.active.as_mut() else {
            return Vec::new();
        };
        let pending = std::mem::take(&mut active.transfer_events);
        let mut kept = Vec::with_capacity(pending.len());
        let mut drained = Vec::new();
        for entry in pending {
            if entry.stream == StreamTag::TransferStream && entry.seq <= through {
                drained.push(entry.event);
            } else {
                kept.push(entry);
            }
        }
        active.transfer_events = kept;
        drained
    }

    /// Record a peer-copy dependency timing pair (automatically marks the batch active).
    pub fn push_dependency_event(&mut self, start: E, end: E) {
        self.active
            .get_or_insert_with(ActiveBatch::default)
            .dependency_events
            .push((start, end));
    }

    /// Atomically transition `Active -> Idle` and return all queued launch/event records.
    pub fn retire(&mut self) -> RetiredBatch<E> {
        self.all_retired_through = self.next_seq - 1;
        self.transfer_retired_through = self.transfer_retired_through.max(self.all_retired_through);
        match self.active.take() {
            None => RetiredBatch::default(),
            Some(active) => RetiredBatch {
                launches: active.launches,
                step_events: active.step_events,
                transfer_events: active
                    .transfer_events
                    .into_iter()
                    .map(|entry| entry.event)
                    .collect(),
                dependency_events: active.dependency_events,
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn step_event_count(&self) -> usize {
        self.active.as_ref().map_or(0, |a| a.step_events.len())
    }

    #[cfg(test)]
    pub(crate) fn transfer_event_count(&self) -> usize {
        self.active.as_ref().map_or(0, |a| a.transfer_events.len())
    }

    #[cfg(test)]
    pub(crate) fn transfer_events(&self) -> Vec<(E, StreamTag, u64)>
    where
        E: Copy,
    {
        self.active.as_ref().map_or_else(Vec::new, |active| {
            active
                .transfer_events
                .iter()
                .map(|entry| (entry.event, entry.stream, entry.seq))
                .collect()
        })
    }

    #[cfg(test)]
    pub(crate) const fn next_seq(&self) -> u64 {
        self.next_seq
    }
}

#[cfg(test)]
#[path = "batch_machine_proof_test.rs"]
mod proof_tests;
