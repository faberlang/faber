//! Bounded model check of [`BatchMachine`] paired with `CudaRuntime`'s
//! submit-counter retirement tracking, per-flag event pooling, and
//! watermark-governed buffer/readback markers.
//!
//! Two exhaustive BFS model checks run over the pure state machine:
//! 1. `bounded_model_check_verifies_cuda_batch_machine_and_runtime_lockstep`
//!    explores every reachable interleaving under (`MAX_LAUNCHES = 3`,
//!    `MAX_EVENTS = 3`, `dependency_event_count < 2`, `MAX_PUSHES = 6`) of
//!    launches, async uploads, async readbacks, async clears (`clear` /
//!    `alloc_zeroed`), peer copies, driver-side fallback syncs, partial
//!    transfer-stream retirement through a reserved sequence number, and
//!    explicit `sync()` calls.
//! 2. `bounded_model_check_verifies_event_pooling_and_live_markers` pairs
//!    [`BatchMachine`] with per-flag `timing_pool` / `ordering_pool` free-lists
//!    and un-cleared [`Marker`] records to prove across every reachable state
//!    that a live marker never names a pooled event, no event is handed out
//!    twice while live, and creation flags never cross pools.

use super::{BatchMachine, Marker, StreamTag};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct ModelKey {
    needs_sync: bool,
    pending_launches: u64,
    step_events: usize,
    /// Pending transfer events with their stream and reserved sequence number.
    pending_transfer: Vec<(StreamTag, u64)>,
    /// Number of transfer events pushed so far. Bounding it bounds the
    /// monotonic sequence counter, keeping the push/drain cycles finite.
    pushes: usize,
    dependency_events: usize,
    runtime_pending: usize,
    unretired_async_work: bool,
}

#[derive(Clone, Debug)]
struct ModelState {
    batch: BatchMachine<u32>,
    /// Ground truth mirror of the batch's pending transfer events, in push order.
    pending_transfer: Vec<(u32, StreamTag, u64)>,
    next_event: u32,
    pushes: usize,
    driver_submits: u64,
    runtime_flushed_submits: u64,
    runtime_pending: Vec<u64>,
    /// Ground truth: whether any launch or async stream op has been enqueued since
    /// the last `cuCtxSynchronize`.
    unretired_async_work: bool,
    /// Exact event accounting: created - destroyed == live in batch.
    events_created: u64,
    events_destroyed: u64,
}

impl Clone for BatchMachine<u32> {
    fn clone(&self) -> Self {
        Self {
            active: self.active.as_ref().map(|a| super::ActiveBatch {
                launches: a.launches,
                step_events: a.step_events.clone(),
                transfer_events: a
                    .transfer_events
                    .iter()
                    .map(|entry| super::TransferEvent {
                        event: entry.event,
                        stream: entry.stream,
                        seq: entry.seq,
                    })
                    .collect(),
                dependency_events: a.dependency_events.clone(),
            }),
            next_seq: self.next_seq,
            transfer_retired_through: self.transfer_retired_through,
            all_retired_through: self.all_retired_through,
        }
    }
}

impl ModelState {
    fn new() -> Self {
        Self {
            batch: BatchMachine::new(),
            pending_transfer: Vec::new(),
            next_event: 0,
            pushes: 0,
            driver_submits: 0,
            runtime_flushed_submits: 0,
            runtime_pending: Vec::new(),
            unretired_async_work: false,
            events_created: 0,
            events_destroyed: 0,
        }
    }

    fn key(&self) -> ModelKey {
        ModelKey {
            needs_sync: self.batch.needs_sync(),
            pending_launches: self.batch.pending_launches(),
            step_events: self.batch.step_event_count(),
            pending_transfer: self
                .pending_transfer
                .iter()
                .map(|(_, stream, seq)| (*stream, *seq))
                .collect(),
            pushes: self.pushes,
            dependency_events: self.batch.dependency_event_count(),
            runtime_pending: self.runtime_pending.len(),
            unretired_async_work: self.unretired_async_work,
        }
    }

    fn assert_invariants(&self) {
        // 1. No forgotten sync: any unretired launch or async op MUST set needs_sync().
        assert_eq!(
            self.batch.needs_sync(),
            self.unretired_async_work,
            "BatchMachine::needs_sync() diverged from actual unretired stream work"
        );

        // 2. Exact launch-event parity: every launch has one step_events slot.
        assert_eq!(
            self.batch.step_event_count() as u64,
            self.batch.pending_launches(),
            "step_events.len() diverged from pending_launches"
        );

        // 3. Exact CudaRuntime shadow-queue lockstep across both normal syncs
        //    and driver-side fallback syncs (e.g. write_async / clear event OOM).
        assert_eq!(
            self.runtime_pending.len() as u64,
            self.batch.pending_launches(),
            "CudaRuntime pending queue diverged from driver pending_launches"
        );

        // 4. The machine's transfer events match the ground-truth log exactly.
        let observed = self.batch.transfer_events();
        assert_eq!(
            observed, self.pending_transfer,
            "BatchMachine transfer events diverged from the pushed log"
        );

        // 5. Event conservation: no leaked or double-destroyed CUDA events.
        let live_step_events = self.batch.active.as_ref().map_or(0_u64, |a| {
            a.step_events
                .iter()
                .map(|(s, e)| u64::from(s.is_some()) + u64::from(e.is_some()))
                .sum()
        });
        let live_transfer = self.batch.transfer_event_count() as u64;
        let live_dep = (self.batch.dependency_event_count() as u64) * 2;
        assert_eq!(
            self.events_created - self.events_destroyed,
            live_step_events + live_transfer + live_dep,
            "CUDA event leak or double-destroy"
        );
    }

    /// Push one transfer event with a freshly reserved sequence number.
    fn push_transfer(&mut self, stream: StreamTag) -> u64 {
        let seq = self.batch.reserve_seq();
        self.next_event += 1;
        let event = self.next_event;
        self.batch.push_transfer_event(event, stream, seq);
        self.pending_transfer.push((event, stream, seq));
        self.pushes += 1;
        self.events_created += 1;
        seq
    }

    fn driver_retire(&mut self) {
        let retired = self.batch.retire();
        if retired.launches > 0 {
            self.driver_submits += 1;
        }
        for (s, e) in retired.step_events {
            if s.is_some() {
                self.events_destroyed += 1;
            }
            if e.is_some() {
                self.events_destroyed += 1;
            }
        }
        self.events_destroyed += retired.transfer_events.len() as u64;
        self.events_destroyed += (retired.dependency_events.len() as u64) * 2;
        self.pending_transfer.clear();
        self.unretired_async_work = false;
        // `retire()` still drains everything, whatever was already retired.
        assert_eq!(
            self.batch.transfer_event_count(),
            0,
            "retire() left a transfer event pending"
        );
        assert!(!self.batch.needs_sync(), "retire() left the batch active");
    }

    fn apply_partial_drain(&mut self, through: u64) {
        let was_active = self.batch.needs_sync();
        let before = self.pending_transfer.clone();
        let expected: Vec<u32> = before
            .iter()
            .filter(|(_, stream, seq)| *stream == StreamTag::TransferStream && *seq <= through)
            .map(|(event, _, _)| *event)
            .collect();
        let expected_remaining: Vec<(u32, StreamTag, u64)> = before
            .iter()
            .filter(|(_, stream, seq)| !(*stream == StreamTag::TransferStream && *seq <= through))
            .copied()
            .collect();

        let drained = self.batch.retire_transfer_stream_through(through);

        // The drain returns exactly the transfer-stream prefix up to `through`.
        assert_eq!(
            drained, expected,
            "partial drain through {through} did not return the transfer-stream prefix"
        );
        // It never drains an Other event.
        for (event, stream, _) in &before {
            if *stream == StreamTag::Other {
                assert!(
                    !drained.contains(event),
                    "partial drain through {through} drained an Other event"
                );
                assert!(
                    expected_remaining.iter().any(|(kept, _, _)| kept == event),
                    "partial drain through {through} lost an Other event"
                );
            }
        }
        assert_eq!(
            self.batch.transfer_events(),
            expected_remaining,
            "partial drain through {through} left the wrong events behind"
        );
        // The batch stays active with its launches, timing and dependency events.
        assert_eq!(
            self.batch.needs_sync(),
            was_active,
            "partial drain changed whether the batch is active"
        );

        self.pending_transfer = expected_remaining;
        self.events_destroyed += expected.len() as u64;
    }

    fn runtime_sync_retirement(&mut self) {
        if self.driver_submits > self.runtime_flushed_submits {
            self.runtime_flushed_submits = self.driver_submits;
            self.runtime_pending.clear();
        }
    }

    fn apply_launch(&mut self, timed: bool) {
        let events = if timed {
            self.events_created += 2;
            (Some(1), Some(2))
        } else {
            (None, None)
        };
        self.batch.record_launch(events);
        self.unretired_async_work = true;
        self.runtime_pending.push(self.batch.pending_launches());
    }

    fn apply_async_clear_or_upload(&mut self, stream: StreamTag, event_ok: bool) {
        self.unretired_async_work = true;
        if event_ok {
            self.push_transfer(stream);
        } else {
            // Driver-side fallback sync when ordering_event fails.
            self.driver_retire();
        }
        // CudaRuntime calls sync_driver_retirement() after write_async / clear.
        self.runtime_sync_retirement();
    }

    fn apply_peer_copy(&mut self, with_dep_timing: bool, event_ok: bool) {
        self.unretired_async_work = true;
        if with_dep_timing {
            self.events_created += 2;
            self.batch.push_dependency_event(20, 21);
        } else {
            self.batch.mark_async_op();
        }
        if event_ok {
            // The peer copy's ordering event is recorded on the compute stream.
            self.push_transfer(StreamTag::Other);
        } else {
            self.driver_retire();
        }
        self.runtime_sync_retirement();
    }

    fn apply_sync(&mut self) {
        if self.batch.needs_sync() {
            self.driver_retire();
        }
        self.runtime_sync_retirement();
        self.runtime_pending.clear();
    }
}

#[test]
fn bounded_model_check_verifies_cuda_batch_machine_and_runtime_lockstep() {
    const MAX_LAUNCHES: u64 = 3;
    const MAX_EVENTS: usize = 3;
    const MAX_PUSHES: usize = 6;

    let initial = ModelState::new();
    initial.assert_invariants();

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.key());
    queue.push_back(initial);

    while let Some(state) = queue.pop_front() {
        let mut next_states = Vec::new();

        if state.batch.pending_launches() < MAX_LAUNCHES {
            let mut s1 = state.clone();
            s1.apply_launch(true);
            next_states.push(s1);

            let mut s2 = state.clone();
            s2.apply_launch(false);
            next_states.push(s2);
        }

        if state.batch.transfer_event_count() < MAX_EVENTS && state.pushes < MAX_PUSHES {
            for stream in [StreamTag::TransferStream, StreamTag::Other] {
                let mut s_ok = state.clone();
                s_ok.apply_async_clear_or_upload(stream, true);
                next_states.push(s_ok);
            }

            let mut s_fb = state.clone();
            s_fb.apply_async_clear_or_upload(StreamTag::TransferStream, false);
            next_states.push(s_fb);
        }

        if state.batch.dependency_event_count() < 2
            && state.batch.transfer_event_count() < MAX_EVENTS
            && state.pushes < MAX_PUSHES
        {
            let mut s_dep = state.clone();
            s_dep.apply_peer_copy(true, true);
            next_states.push(s_dep);

            let mut s_nodep = state.clone();
            s_nodep.apply_peer_copy(false, false);
            next_states.push(s_nodep);
        }

        // A completed transfer-stream event retires that stream through its
        // sequence number, whatever the compute stream still has queued.
        for through in 0..state.batch.next_seq() {
            let mut s_drain = state.clone();
            s_drain.apply_partial_drain(through);
            next_states.push(s_drain);
        }

        let mut s_sync = state.clone();
        s_sync.apply_sync();
        next_states.push(s_sync);

        for next in next_states {
            next.assert_invariants();
            if visited.insert(next.key()) {
                queue.push_back(next);
            }
        }
    }

    assert_eq!(visited.len(), 1634, "unexpected reachable state count");
    eprintln!(
        "Cuda BatchMachine bounded model check verified {} reachable states",
        visited.len()
    );
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct PoolingModelKey {
    needs_sync: bool,
    pending_launches: u64,
    step_events: usize,
    pending_transfer: Vec<(StreamTag, u64)>,
    next_seq: u64,
    transfer_retired_through: u64,
    all_retired_through: u64,
    timing_pool_len: usize,
    ordering_pool_len: usize,
    dependency_events: usize,
    live_markers: usize,
}

#[derive(Clone, Debug)]
struct PoolingModelState {
    batch: BatchMachine<u32>,
    /// Per-flag free-lists matching `SystemCudaDriver::timing_pool` and `ordering_pool`.
    timing_pool: Vec<u32>,
    ordering_pool: Vec<u32>,
    /// Ground-truth creation-flag ownership sets.
    timing_events: BTreeSet<u32>,
    ordering_events: BTreeSet<u32>,
    /// Every buffer/readback completion marker recorded so far. Retired markers
    /// are intentionally never cleared so the proof verifies watermark liveness.
    markers: Vec<Marker<u32>>,
    next_event: u32,
    events_created: u64,
    reused_timing: bool,
    reused_ordering: bool,
    timed_marker_survived_partial_drain: bool,
}

impl PoolingModelState {
    fn new() -> Self {
        Self {
            batch: BatchMachine::new(),
            timing_pool: Vec::new(),
            ordering_pool: Vec::new(),
            timing_events: BTreeSet::new(),
            ordering_events: BTreeSet::new(),
            markers: Vec::new(),
            next_event: 0,
            events_created: 0,
            reused_timing: false,
            reused_ordering: false,
            timed_marker_survived_partial_drain: false,
        }
    }

    fn key(&self) -> PoolingModelKey {
        let live_markers = self
            .markers
            .iter()
            .filter(|marker| self.batch.is_live(marker.seq, marker.stream))
            .count();
        PoolingModelKey {
            needs_sync: self.batch.needs_sync(),
            pending_launches: self.batch.pending_launches(),
            step_events: self.batch.step_event_count(),
            pending_transfer: self
                .batch
                .transfer_events()
                .into_iter()
                .map(|(_, stream, seq)| (stream, seq))
                .collect(),
            next_seq: self.batch.next_seq(),
            transfer_retired_through: self.batch.transfer_retired_through,
            all_retired_through: self.batch.all_retired_through,
            timing_pool_len: self.timing_pool.len(),
            ordering_pool_len: self.ordering_pool.len(),
            dependency_events: self.batch.dependency_event_count(),
            live_markers,
        }
    }

    fn take_timing_event(&mut self) -> u32 {
        if let Some(event) = self.timing_pool.pop() {
            self.reused_timing = true;
            return event;
        }
        self.next_event += 1;
        let event = self.next_event;
        self.events_created += 1;
        self.timing_events.insert(event);
        event
    }

    fn take_ordering_event(&mut self) -> u32 {
        if let Some(event) = self.ordering_pool.pop() {
            self.reused_ordering = true;
            return event;
        }
        self.next_event += 1;
        let event = self.next_event;
        self.events_created += 1;
        self.ordering_events.insert(event);
        event
    }

    fn has_stale_marker_on_rerecorded_event(&self) -> bool {
        let mut live_events = BTreeSet::new();
        for marker in &self.markers {
            if self.batch.is_live(marker.seq, marker.stream) {
                live_events.insert(marker.event);
            }
        }
        self.markers.iter().any(|marker| {
            !self.batch.is_live(marker.seq, marker.stream) && live_events.contains(&marker.event)
        })
    }

    fn assert_invariants(&self) {
        // 1. No event is handed out twice while live, pools stay flag-pure and
        //    disjoint from live events, and every created event is conserved.
        let mut live_timing = HashSet::new();
        if let Some(active) = &self.batch.active {
            for (start, end) in &active.step_events {
                if let Some(event) = start {
                    assert!(
                        self.timing_events.contains(event),
                        "non-timing event {event} in step_events"
                    );
                    assert!(
                        live_timing.insert(*event),
                        "timing event {event} handed out twice while live"
                    );
                }
                if let Some(event) = end {
                    assert!(
                        self.timing_events.contains(event),
                        "non-timing event {event} in step_events"
                    );
                    assert!(
                        live_timing.insert(*event),
                        "timing event {event} handed out twice while live"
                    );
                }
            }
            for (start, end) in &active.dependency_events {
                for event in [start, end] {
                    assert!(
                        self.timing_events.contains(event),
                        "non-timing event {event} in dependency_events"
                    );
                    assert!(
                        live_timing.insert(*event),
                        "timing event {event} handed out twice while live"
                    );
                }
            }
        }

        let mut live_ordering = HashSet::new();
        for (event, _, _) in self.batch.transfer_events() {
            assert!(
                self.ordering_events.contains(&event),
                "non-ordering event {event} in transfer_events"
            );
            assert!(
                live_ordering.insert(event),
                "ordering event {event} handed out twice while live"
            );
        }

        assert!(
            live_timing.is_disjoint(&live_ordering),
            "event appeared in both timing and ordering live sets"
        );

        let mut pooled_timing = HashSet::new();
        for event in &self.timing_pool {
            assert!(
                self.timing_events.contains(event),
                "non-timing event {event} parked in timing_pool"
            );
            assert!(
                pooled_timing.insert(*event),
                "timing event {event} pushed to timing_pool twice"
            );
            assert!(
                !live_timing.contains(event) && !live_ordering.contains(event),
                "event {event} is simultaneously live and in timing_pool"
            );
        }

        let mut pooled_ordering = HashSet::new();
        for event in &self.ordering_pool {
            assert!(
                self.ordering_events.contains(event),
                "non-ordering event {event} parked in ordering_pool"
            );
            assert!(
                pooled_ordering.insert(*event),
                "ordering event {event} pushed to ordering_pool twice"
            );
            assert!(
                !live_timing.contains(event) && !live_ordering.contains(event),
                "event {event} is simultaneously live and in ordering_pool"
            );
        }

        assert!(
            pooled_timing.is_disjoint(&pooled_ordering),
            "event parked in both timing_pool and ordering_pool"
        );

        let total_accounted =
            (live_timing.len() + live_ordering.len() + pooled_timing.len() + pooled_ordering.len())
                as u64;
        assert_eq!(
            total_accounted, self.events_created,
            "CUDA event leak or duplication across batch and pools"
        );

        // 2. Watermark-governed marker safety: a live marker never names a
        //    pooled event, always names a currently live batch event, and no
        //    two live markers from distinct operations alias the same event.
        let mut live_marker_seq: BTreeMap<u32, u64> = BTreeMap::new();
        for marker in &self.markers {
            if self.batch.is_live(marker.seq, marker.stream) {
                assert_eq!(
                    self.batch.live_event(Some(*marker)),
                    Some(marker.event),
                    "live_event disagreed with is_live for {marker:?}"
                );
                assert!(
                    !pooled_timing.contains(&marker.event)
                        && !pooled_ordering.contains(&marker.event),
                    "live marker {marker:?} names a pooled event"
                );
                assert!(
                    live_timing.contains(&marker.event) || live_ordering.contains(&marker.event),
                    "live marker {marker:?} does not name a live batch event"
                );
                if let Some(prev_seq) = live_marker_seq.insert(marker.event, marker.seq) {
                    assert_eq!(
                        prev_seq, marker.seq,
                        "event {} handed out to two live markers (seq {prev_seq} and {})",
                        marker.event, marker.seq
                    );
                }
            } else {
                assert_eq!(
                    self.batch.live_event(Some(*marker)),
                    None,
                    "live_event returned retired marker {marker:?}"
                );
            }
        }
    }

    fn push_transfer(&mut self, stream: StreamTag) {
        let seq = self.batch.reserve_seq();
        let event = self.take_ordering_event();
        self.batch.push_transfer_event(event, stream, seq);
        self.markers.push(Marker { event, seq, stream });
    }

    fn retire_all(&mut self) {
        let retired = self.batch.retire();
        for (start, end) in retired.step_events {
            if let Some(event) = start {
                self.timing_pool.push(event);
            }
            if let Some(event) = end {
                self.timing_pool.push(event);
            }
        }
        for (start, end) in retired.dependency_events {
            self.timing_pool.push(start);
            self.timing_pool.push(end);
        }
        self.ordering_pool.extend(retired.transfer_events);
    }

    fn apply_partial_drain(&mut self, through: u64) {
        let drained = self.batch.retire_transfer_stream_through(through);
        let drained_any = !drained.is_empty();
        self.ordering_pool.extend(drained);
        if drained_any
            && self.markers.iter().any(|marker| {
                self.timing_events.contains(&marker.event)
                    && self.batch.is_live(marker.seq, marker.stream)
            })
        {
            self.timed_marker_survived_partial_drain = true;
        }
    }

    fn apply_launch(&mut self, timed: bool, fallback_event_ok: bool) {
        if timed {
            let start = self.take_timing_event();
            let end = self.take_timing_event();
            self.batch.record_launch((Some(start), Some(end)));
            // `record_buffer_use` reuses the launch's timing end event and
            // reserves a seq for its `Other` compute marker.
            let end_event = self
                .batch
                .last_launch_end_event()
                .expect("timed launch end");
            let seq = self.batch.reserve_seq();
            self.markers.push(Marker {
                event: end_event,
                seq,
                stream: StreamTag::Other,
            });
        } else {
            self.batch.record_launch((None, None));
            if fallback_event_ok {
                self.push_transfer(StreamTag::Other);
            } else {
                self.retire_all();
            }
        }
    }

    fn apply_peer_copy(&mut self, with_dep_timing: bool, event_ok: bool) {
        if with_dep_timing {
            let start = self.take_timing_event();
            let end = self.take_timing_event();
            self.batch.push_dependency_event(start, end);
        } else {
            self.batch.mark_async_op();
        }
        if event_ok {
            self.push_transfer(StreamTag::Other);
        } else {
            self.retire_all();
        }
    }
}

#[test]
fn bounded_model_check_verifies_event_pooling_and_live_markers() {
    const MAX_LAUNCHES: u64 = 3;
    const MAX_EVENTS: usize = 3;
    const MAX_SEQ: u64 = 6;

    let initial = PoolingModelState::new();
    initial.assert_invariants();

    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(initial.key());
    queue.push_back(initial);

    let mut saw_timing_reuse = false;
    let mut saw_ordering_reuse = false;
    let mut saw_stale_marker_rerecord = false;
    let mut saw_timed_marker_survived_partial_drain = false;

    while let Some(state) = queue.pop_front() {
        let mut next_states = Vec::new();
        let can_reserve = state.batch.next_seq() < MAX_SEQ;

        if state.batch.pending_launches() < MAX_LAUNCHES && can_reserve {
            let mut s1 = state.clone();
            s1.apply_launch(true, true);
            next_states.push(s1);

            if state.batch.transfer_event_count() < MAX_EVENTS {
                let mut s2 = state.clone();
                s2.apply_launch(false, true);
                next_states.push(s2);
            }

            let mut s3 = state.clone();
            s3.apply_launch(false, false);
            next_states.push(s3);
        }

        if state.batch.transfer_event_count() < MAX_EVENTS && can_reserve {
            for stream in [StreamTag::TransferStream, StreamTag::Other] {
                let mut s_ok = state.clone();
                s_ok.push_transfer(stream);
                next_states.push(s_ok);
            }

            let mut s_fb = state.clone();
            s_fb.retire_all();
            next_states.push(s_fb);
        }

        if state.batch.dependency_event_count() < 2
            && state.batch.transfer_event_count() < MAX_EVENTS
            && can_reserve
        {
            let mut s_dep = state.clone();
            s_dep.apply_peer_copy(true, true);
            next_states.push(s_dep);

            let mut s_nodep = state.clone();
            s_nodep.apply_peer_copy(false, false);
            next_states.push(s_nodep);
        }

        for through in 0..state.batch.next_seq() {
            let mut s_drain = state.clone();
            s_drain.apply_partial_drain(through);
            next_states.push(s_drain);
        }

        if state.batch.needs_sync() {
            let mut s_sync = state.clone();
            s_sync.retire_all();
            next_states.push(s_sync);
        }

        for next in next_states {
            next.assert_invariants();
            saw_timing_reuse |= next.reused_timing;
            saw_ordering_reuse |= next.reused_ordering;
            saw_stale_marker_rerecord |= next.has_stale_marker_on_rerecorded_event();
            saw_timed_marker_survived_partial_drain |= next.timed_marker_survived_partial_drain;
            if visited.insert(next.key()) {
                queue.push_back(next);
            }
        }
    }

    assert!(saw_timing_reuse, "BFS never exercised timing_pool reuse");
    assert!(
        saw_ordering_reuse,
        "BFS never exercised ordering_pool reuse"
    );
    assert!(
        saw_stale_marker_rerecord,
        "BFS never exercised re-recording a pooled event while a stale marker remained"
    );
    assert!(
        saw_timed_marker_survived_partial_drain,
        "BFS never exercised a partial transfer drain while a timed compute marker stayed live"
    );
    assert!(
        visited.len() > 1000,
        "unexpectedly small reachable state space: {}",
        visited.len()
    );
    eprintln!(
        "Cuda event pooling + live marker bounded model check verified {} reachable states",
        visited.len()
    );
}

#[test]
fn retirement_watermarks_distinguish_streams_and_batches() {
    let mut batch = BatchMachine::<u32>::new();
    let first = batch.reserve_seq();
    batch.push_transfer_event(1, StreamTag::TransferStream, first);
    let second = batch.reserve_seq();
    batch.push_transfer_event(2, StreamTag::Other, second);
    assert!(batch.is_live(first, StreamTag::TransferStream));
    assert_eq!(batch.retire_transfer_stream_through(first), vec![1]);
    assert!(!batch.is_live(first, StreamTag::TransferStream));
    assert!(batch.is_live(second, StreamTag::Other));
    batch.retire();
    assert!(!batch.is_live(second, StreamTag::Other));
    let third = batch.reserve_seq();
    assert!(batch.is_live(third, StreamTag::TransferStream));
    assert!(batch.is_live(third, StreamTag::Other));
    batch.retire_transfer_stream_through(u64::MAX);
    let fourth = batch.reserve_seq();
    assert!(batch.is_live(fourth, StreamTag::TransferStream));
}
