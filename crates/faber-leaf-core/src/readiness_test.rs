use super::{
    FlushStats, NotifyStatus, ReadinessHub, ReadyEvent, RearmStatus, RegisterStatus, SourceId,
    SubscriptionLease, SubscriptionMode, WaitSet, WaitStatus, WakeBatch, WakeReason, WakeSignal,
    WakeTarget,
};
use std::collections::VecDeque;
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ChannelPredicate {
    Listener(u64),
    Unmanaged,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum MeshPredicate {
    ServerOnly,
    General,
}

#[derive(Debug)]
struct FakeChannel {
    listener_items: std::collections::HashMap<u64, VecDeque<Vec<u8>>>,
    unmanaged_items: VecDeque<Vec<u8>>,
    credit_granted: u64,
    hub: ReadinessHub<ChannelPredicate>,
}

impl FakeChannel {
    fn new() -> Self {
        Self {
            listener_items: std::collections::HashMap::new(),
            unmanaged_items: VecDeque::new(),
            credit_granted: 0,
            hub: ReadinessHub::new(),
        }
    }

    fn has_ready(&self, predicate: ChannelPredicate) -> bool {
        match predicate {
            ChannelPredicate::Listener(id) => self
                .listener_items
                .get(&id)
                .is_some_and(|queue| !queue.is_empty()),
            ChannelPredicate::Unmanaged => !self.unmanaged_items.is_empty(),
        }
    }

    fn push_listener(&mut self, id: u64, payload: Vec<u8>, batch: &mut WakeBatch) {
        self.listener_items
            .entry(id)
            .or_default()
            .push_back(payload);
        self.hub.collect_key(&ChannelPredicate::Listener(id), batch);
    }

    fn push_unmanaged(&mut self, payload: Vec<u8>, batch: &mut WakeBatch) {
        self.unmanaged_items.push_back(payload);
        self.hub.collect_key(&ChannelPredicate::Unmanaged, batch);
    }

    fn pop_listener(&mut self, id: u64) -> Option<Vec<u8>> {
        let item = self.listener_items.get_mut(&id)?.pop_front()?;
        self.credit_granted += item.len() as u64;
        Some(item)
    }

    fn pop_unmanaged(&mut self) -> Option<Vec<u8>> {
        let item = self.unmanaged_items.pop_front()?;
        self.credit_granted += item.len() as u64;
        Some(item)
    }
}

#[derive(Debug)]
struct FakeMesh {
    server_requests: VecDeque<Vec<u8>>,
    replies: VecDeque<Vec<u8>>,
    hub: ReadinessHub<MeshPredicate>,
}

impl FakeMesh {
    fn new() -> Self {
        Self {
            server_requests: VecDeque::new(),
            replies: VecDeque::new(),
            hub: ReadinessHub::new(),
        }
    }

    fn push_server_request(&mut self, payload: Vec<u8>, batch: &mut WakeBatch) {
        self.server_requests.push_back(payload);
        self.hub.collect_key(&MeshPredicate::ServerOnly, batch);
        self.hub.collect_key(&MeshPredicate::General, batch);
    }

    fn push_reply(&mut self, payload: Vec<u8>, batch: &mut WakeBatch) {
        self.replies.push_back(payload);
        self.hub.collect_key(&MeshPredicate::General, batch);
    }

    fn pop_server_request(&mut self) -> Option<Vec<u8>> {
        self.server_requests.pop_front()
    }

    fn pop_reply(&mut self) -> Option<Vec<u8>> {
        self.replies.pop_front()
    }
}

#[derive(Default)]
struct RecordingSignal {
    events: Mutex<Vec<(SubscriptionLease, WakeReason, bool)>>,
    lock_check: Option<Arc<Mutex<FakeChannel>>>,
}

impl WakeSignal for RecordingSignal {
    fn wake(&self, lease: SubscriptionLease, reason: WakeReason) {
        let unlocked = self
            .lock_check
            .as_ref()
            .is_none_or(|source| source.try_lock().is_ok());
        self.events
            .lock()
            .expect("recording signal lock")
            .push((lease, reason, unlocked));
    }
}

#[test]
fn ready_before_registration_one_shot_and_persistent() {
    let wait_set = WaitSet::new();
    let (_, notifier) = wait_set
        .register_with_notifier(SourceId(1))
        .expect("register source");
    let mut channel = FakeChannel::new();
    let mut batch = WakeBatch::new();

    channel.push_listener(7, b"preloaded".to_vec(), &mut batch);
    assert_eq!(batch.len(), 0);

    // One-shot subscription immediately sees readiness without retaining a slot.
    let one_shot = channel.hub.register_and_recheck(
        ChannelPredicate::Listener(7),
        SubscriptionMode::OneShot,
        WakeTarget::WaitSet(notifier.clone()),
        channel.has_ready(ChannelPredicate::Listener(7)),
    );
    assert_eq!(one_shot, RegisterStatus::Ready(None));
    assert_eq!(channel.hub.stats().active, 0);
    assert_eq!(channel.hub.stats().armed, 0);
    assert_eq!(channel.hub.stats().immediate_ready, 1);

    // Persistent subscription returns a disarmed lease so subsequent events are not lost.
    let RegisterStatus::Ready(Some(lease)) = channel.hub.register_and_recheck(
        ChannelPredicate::Listener(7),
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(notifier),
        channel.has_ready(ChannelPredicate::Listener(7)),
    ) else {
        panic!("expected persistent ready lease");
    };
    assert_eq!(channel.hub.stats().active, 1);
    assert_eq!(channel.hub.stats().armed, 0);

    // Payload and credit remain untouched until the consumer explicitly pops.
    assert_eq!(channel.credit_granted, 0);
    assert_eq!(
        channel
            .hub
            .rearm(lease, channel.has_ready(ChannelPredicate::Listener(7))),
        RearmStatus::Ready
    );
    assert_eq!(channel.pop_listener(7), Some(b"preloaded".to_vec()));
    assert_eq!(channel.credit_granted, 9);
    assert_eq!(
        channel
            .hub
            .rearm(lease, channel.has_ready(ChannelPredicate::Listener(7))),
        RearmStatus::Armed
    );
    assert_eq!(
        channel
            .hub
            .rearm(lease, channel.has_ready(ChannelPredicate::Listener(7))),
        RearmStatus::AlreadyArmed
    );
    assert_eq!(channel.hub.stats().armed, 1);
}

#[test]
fn wake_during_registration_no_lost_wakeup() {
    // Phase 1: producer pushes between consumer's optimistic check and locked register-and-recheck.
    let source = Arc::new(Mutex::new(FakeChannel::new()));
    let checked_idle = Arc::new(Barrier::new(2));
    let produced = Arc::new(Barrier::new(2));
    let wait_set = WaitSet::new();
    let (_, notifier) = wait_set
        .register_with_notifier(SourceId(10))
        .expect("register source");

    let producer_source = Arc::clone(&source);
    let producer_checked = Arc::clone(&checked_idle);
    let producer_done = Arc::clone(&produced);
    let producer = thread::spawn(move || {
        producer_checked.wait();
        let mut batch = WakeBatch::new();
        {
            let mut guard = producer_source.lock().expect("producer lock");
            guard.push_unmanaged(b"in-window".to_vec(), &mut batch);
        }
        let flush = batch.flush();
        producer_done.wait();
        flush
    });

    // Optimistic check observes empty queue.
    assert!(
        !source
            .lock()
            .expect("check lock")
            .has_ready(ChannelPredicate::Unmanaged)
    );
    checked_idle.wait();
    produced.wait();

    // Register-and-recheck under the source lock catches the wakeup immediately.
    let status = {
        let mut guard = source.lock().expect("consumer lock");
        let ready = guard.has_ready(ChannelPredicate::Unmanaged);
        guard.hub.register_and_recheck(
            ChannelPredicate::Unmanaged,
            SubscriptionMode::Persistent,
            WakeTarget::WaitSet(notifier.clone()),
            ready,
        )
    };
    let producer_flush = producer.join().expect("producer join");
    assert_eq!(producer_flush, FlushStats::default());
    assert!(matches!(status, RegisterStatus::Ready(Some(_))));

    // Drain the payload so the queue is empty again, then test Phase 2: blocking wait woken
    // by a producer that arrives strictly after armed registration.
    assert_eq!(
        source.lock().expect("drain lock").pop_unmanaged(),
        Some(b"in-window".to_vec())
    );
    let RegisterStatus::Ready(Some(lease)) = status else {
        panic!("expected lease");
    };
    {
        let mut guard = source.lock().expect("rearm lock");
        let ready = guard.has_ready(ChannelPredicate::Unmanaged);
        assert_eq!(guard.hub.rearm(lease, ready), RearmStatus::Armed);
    }

    let armed = Arc::new(Barrier::new(2));
    let producer_source = Arc::clone(&source);
    let producer_armed = Arc::clone(&armed);
    let producer = thread::spawn(move || {
        producer_armed.wait();
        let mut batch = WakeBatch::new();
        {
            let mut guard = producer_source.lock().expect("producer lock");
            guard.push_unmanaged(b"after-arm".to_vec(), &mut batch);
        }
        batch.flush()
    });

    armed.wait();
    let mut ready = Vec::new();
    let outcome = wait_set.wait_timeout(Duration::from_secs(2), 4, &mut ready);
    assert_eq!(outcome, WaitStatus::Ready(1));
    assert_eq!(ready[0].source, SourceId(10));
    let flush = producer.join().expect("producer join");
    assert_eq!(
        flush,
        FlushStats {
            queued: 1,
            coalesced: 0,
            rejected: 0,
        }
    );
    assert_eq!(
        source.lock().expect("consume lock").pop_unmanaged(),
        Some(b"after-arm".to_vec())
    );
}

#[test]
fn duplicate_late_and_cross_instance_wakes_rejected() {
    let wait_a = WaitSet::with_capacity(4);
    let wait_b = WaitSet::with_capacity(4);
    let (key_a, notif_a) = wait_a
        .register_with_notifier(SourceId(1))
        .expect("register a");
    let (key_b, _) = wait_b
        .register_with_notifier(SourceId(2))
        .expect("register b");

    // Duplicate wakes coalesce into one queued entry.
    assert_eq!(notif_a.notify(), NotifyStatus::Queued);
    assert_eq!(notif_a.notify(), NotifyStatus::Coalesced);
    assert_eq!(notif_a.notify(), NotifyStatus::Coalesced);
    assert!(wait_a.is_live(key_a));
    assert!(wait_a.is_queued(key_a));
    assert_eq!(wait_a.stats().ready, 1);
    assert_eq!(wait_a.stats().coalesced, 2);

    // Cross-wait-set key is rejected.
    assert_eq!(wait_a.notify(key_b), NotifyStatus::Rejected);
    assert!(!wait_a.cancel(key_b));
    assert!(!wait_a.is_live(key_b));
    assert!(!wait_a.is_queued(key_b));

    // Cancel + slot reuse rejects the stale notifier without waking the new registration.
    assert!(wait_a.cancel(key_a));
    assert!(!wait_a.cancel(key_a));
    let (reused_key, reused_notif) = wait_a
        .register_with_notifier(SourceId(99))
        .expect("register reused");
    assert_eq!(notif_a.notify(), NotifyStatus::Rejected);
    assert!(!wait_a.is_queued(reused_key));
    assert_eq!(reused_notif.notify(), NotifyStatus::Queued);
    let event = wait_a.pop_ready().expect("pop reused");
    assert_eq!(event.source, SourceId(99));

    // Dropped wait set rejects notifications safely.
    drop(wait_a);
    assert_eq!(reused_notif.notify(), NotifyStatus::Rejected);

    // Hub rejects cross-hub, reused-slot, and generation-wrapped leases.
    let mut hub_a: ReadinessHub<ChannelPredicate> = ReadinessHub::new();
    let mut hub_b: ReadinessHub<ChannelPredicate> = ReadinessHub::new();
    let signal = Arc::new(RecordingSignal::default());
    let RegisterStatus::Armed(lease_a) = hub_a.register_and_recheck(
        ChannelPredicate::Unmanaged,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(signal.clone()),
        false,
    ) else {
        panic!("expected armed lease_a");
    };
    assert!(!hub_b.cancel(lease_a));
    assert_eq!(hub_b.rearm(lease_a, false), RearmStatus::Rejected);
    assert!(!hub_b.is_live(lease_a));

    assert!(hub_a.set_slot_generation(lease_a, u32::MAX));
    let max_lease = SubscriptionLease {
        hub_id: lease_a.hub_id,
        index: lease_a.index,
        generation: u32::MAX,
    };
    assert!(hub_a.is_live(max_lease));
    assert!(hub_a.cancel(max_lease));
    let RegisterStatus::Armed(wrapped) = hub_a.register_and_recheck(
        ChannelPredicate::Unmanaged,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(signal),
        false,
    ) else {
        panic!("expected wrapped lease");
    };
    assert_eq!(wrapped.index, lease_a.index);
    assert_eq!(wrapped.generation, 0);
    assert!(!hub_a.cancel(max_lease));
    assert_eq!(hub_a.rearm(max_lease, false), RearmStatus::Rejected);
    assert!(hub_a.is_live(wrapped));
}

#[test]
fn cancellation_deadline_and_close_semantics() {
    let wait_set = WaitSet::new();
    let (key, notifier) = wait_set
        .register_with_notifier(SourceId(5))
        .expect("register source");

    // Deadline already elapsed returns TimedOut immediately when idle.
    let mut drained = Vec::new();
    assert_eq!(
        wait_set.wait_until(Some(Instant::now()), 4, &mut drained),
        WaitStatus::TimedOut
    );
    assert_eq!(
        wait_set.wait_timeout(Duration::from_millis(5), 4, &mut drained),
        WaitStatus::TimedOut
    );

    // Cancel before drain visits zero entries.
    assert_eq!(notifier.notify(), NotifyStatus::Queued);
    assert!(wait_set.cancel(key));
    wait_set.reset_stats();
    assert_eq!(wait_set.try_drain(4, &mut drained), 0);
    assert_eq!(wait_set.stats().visited, 0);

    // Cancellation racing a collected-but-unflushed WakeBatch rejects the stale ticket.
    let (race_key, race_notif) = wait_set
        .register_with_notifier(SourceId(6))
        .expect("register race");
    let mut channel = FakeChannel::new();
    let RegisterStatus::Armed(lease) = channel.hub.register_and_recheck(
        ChannelPredicate::Unmanaged,
        SubscriptionMode::OneShot,
        WakeTarget::WaitSet(race_notif),
        false,
    ) else {
        panic!("expected armed");
    };
    let mut batch = WakeBatch::new();
    channel.push_unmanaged(b"raced".to_vec(), &mut batch);
    assert!(!channel.hub.is_live(lease));
    assert!(wait_set.cancel(race_key));
    assert_eq!(
        batch.flush(),
        FlushStats {
            queued: 0,
            coalesced: 0,
            rejected: 1,
        }
    );

    // Close wakes a blocked waiter cleanly, and preserves already-queued ready entries first.
    let (keep_key, keep_notif) = wait_set
        .register_with_notifier(SourceId(7))
        .expect("register keep");
    assert_eq!(keep_notif.notify(), NotifyStatus::Queued);
    wait_set.close();
    assert!(wait_set.is_closed());
    assert_eq!(wait_set.register(SourceId(8)), None);
    assert_eq!(keep_notif.notify(), NotifyStatus::Rejected);
    assert!(!wait_set.finish_turn(keep_key, true));
    assert_eq!(wait_set.wait(4, &mut drained), WaitStatus::Ready(1));
    assert_eq!(drained[0].source, SourceId(7));
    drained.clear();
    assert_eq!(wait_set.wait(4, &mut drained), WaitStatus::Closed);

    // Close wakes a thread already blocked inside WaitSet::wait.
    let blocked_set = WaitSet::new();
    let closer = blocked_set.clone();
    let waiter = thread::spawn(move || {
        let mut out = Vec::new();
        blocked_set.wait(4, &mut out)
    });
    while closer.waiter_count() == 0 {
        thread::yield_now();
    }
    closer.close();
    assert_eq!(waiter.join().expect("waiter join"), WaitStatus::Closed);

    // Hub close notifies BOTH armed and disarmed persistent subscribers and retires all slots.
    let signal = Arc::new(RecordingSignal::default());
    let mut hub: ReadinessHub<ChannelPredicate> = ReadinessHub::new();
    let RegisterStatus::Armed(armed_lease) = hub.register_and_recheck(
        ChannelPredicate::Unmanaged,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(signal.clone()),
        false,
    ) else {
        panic!("expected armed");
    };
    let RegisterStatus::Ready(Some(disarmed_lease)) = hub.register_and_recheck(
        ChannelPredicate::Listener(1),
        SubscriptionMode::Persistent,
        WakeTarget::Signal(signal.clone()),
        true,
    ) else {
        panic!("expected disarmed");
    };
    let mut close_batch = WakeBatch::new();
    assert_eq!(hub.close(&mut close_batch), 2);
    assert_eq!(hub.stats().active, 0);
    assert_eq!(hub.stats().armed, 0);
    assert!(hub.is_closed());
    assert_eq!(hub.rearm(armed_lease, false), RearmStatus::Closed);
    assert_eq!(
        hub.register_and_recheck(
            ChannelPredicate::Unmanaged,
            SubscriptionMode::OneShot,
            WakeTarget::Signal(signal.clone()),
            false,
        ),
        RegisterStatus::Closed
    );
    assert_eq!(close_batch.flush().queued, 2);
    let events = signal.events.lock().expect("signal events");
    assert_eq!(events.len(), 2);
    assert!(
        events
            .iter()
            .all(|(_, reason, _)| *reason == WakeReason::Closed)
    );
    assert!(events.iter().any(|(l, _, _)| *l == armed_lease));
    assert!(events.iter().any(|(l, _, _)| *l == disarmed_lease));
}

#[test]
fn partial_bounded_drain_and_fairness() {
    let wait_set = WaitSet::with_capacity(4);
    let (k1, n1) = wait_set
        .register_with_notifier(SourceId(1))
        .expect("register 1");
    let (k2, n2) = wait_set
        .register_with_notifier(SourceId(2))
        .expect("register 2");
    let (k3, n3) = wait_set
        .register_with_notifier(SourceId(3))
        .expect("register 3");

    assert_eq!(n1.notify(), NotifyStatus::Queued);
    assert_eq!(n2.notify(), NotifyStatus::Queued);
    assert_eq!(n3.notify(), NotifyStatus::Queued);

    let mut out = Vec::with_capacity(3);
    assert_eq!(wait_set.try_drain(1, &mut out), 1);
    assert_eq!(
        out[0],
        ReadyEvent {
            key: k1,
            source: SourceId(1)
        }
    );
    assert_eq!(wait_set.stats().ready, 2);

    // Self-wake during k1's turn coalesces with finish_turn(k1, true) at the FIFO tail.
    assert_eq!(n1.notify(), NotifyStatus::Queued);
    assert!(!wait_set.finish_turn(k1, true));
    assert!(!wait_set.finish_turn(k1, false));
    assert_eq!(wait_set.stats().ready, 3);

    out.clear();
    assert_eq!(wait_set.try_drain(2, &mut out), 2);
    assert_eq!(
        out,
        vec![
            ReadyEvent {
                key: k2,
                source: SourceId(2)
            },
            ReadyEvent {
                key: k3,
                source: SourceId(3)
            },
        ]
    );
    assert!(wait_set.finish_turn(k2, true));
    assert_eq!(wait_set.stats().requeued, 1);

    out.clear();
    assert_eq!(wait_set.try_drain(4, &mut out), 2);
    assert_eq!(
        out,
        vec![
            ReadyEvent {
                key: k1,
                source: SourceId(1)
            },
            ReadyEvent {
                key: k2,
                source: SourceId(2)
            },
        ]
    );
}

#[test]
fn two_sources_with_different_predicates_keep_payloads_and_credits() {
    let wait_set = WaitSet::with_capacity(4);
    let (_, ch_listener_notif) = wait_set
        .register_with_notifier(SourceId(101))
        .expect("channel listener 7");
    let (_, ch_unmanaged_notif) = wait_set
        .register_with_notifier(SourceId(102))
        .expect("channel unmanaged");
    let (_, mesh_server_notif) = wait_set
        .register_with_notifier(SourceId(201))
        .expect("mesh server");
    let (_, mesh_general_notif) = wait_set
        .register_with_notifier(SourceId(202))
        .expect("mesh general");

    let mut channel = FakeChannel::new();
    let mut mesh = FakeMesh::new();

    let RegisterStatus::Armed(ch_l7) = channel.hub.register_and_recheck(
        ChannelPredicate::Listener(7),
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(ch_listener_notif),
        false,
    ) else {
        panic!("expected ch_l7 armed");
    };
    let RegisterStatus::Armed(_ch_unm) = channel.hub.register_and_recheck(
        ChannelPredicate::Unmanaged,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(ch_unmanaged_notif),
        false,
    ) else {
        panic!("expected ch_unm armed");
    };
    let RegisterStatus::Armed(mesh_srv) = mesh.hub.register_and_recheck(
        MeshPredicate::ServerOnly,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(mesh_server_notif),
        false,
    ) else {
        panic!("expected mesh_srv armed");
    };
    let RegisterStatus::Armed(mesh_gen) = mesh.hub.register_and_recheck(
        MeshPredicate::General,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(mesh_general_notif),
        false,
    ) else {
        panic!("expected mesh_gen armed");
    };

    // Unrelated listener traffic must not wake Listener(7) or Unmanaged.
    let mut batch = WakeBatch::new();
    channel.push_listener(99, b"ignore".to_vec(), &mut batch);
    assert_eq!(batch.len(), 0);
    assert_eq!(channel.hub.stats().visited, 0);

    // Burst of matching listener messages emits exactly ONE wake (disarmed until rearm).
    channel.push_listener(7, b"one".to_vec(), &mut batch);
    channel.push_listener(7, b"two".to_vec(), &mut batch);
    assert_eq!(batch.len(), 1);
    assert_eq!(batch.flush().queued, 1);

    // Mesh reply wakes General ONLY (never visits ServerOnly).
    mesh.hub.reset_stats();
    mesh.push_reply(b"reply".to_vec(), &mut batch);
    assert_eq!(mesh.hub.stats().visited, 1);
    assert_eq!(batch.flush().queued, 1);

    let mut ready = Vec::new();
    assert_eq!(wait_set.try_drain(4, &mut ready), 2);
    assert_eq!(
        ready.iter().map(|e| e.source).collect::<Vec<_>>(),
        vec![SourceId(101), SourceId(202)]
    );

    // Payloads and flow-control credits are untouched by readiness notification and wait drain.
    assert_eq!(channel.credit_granted, 0);
    assert_eq!(channel.pop_listener(7), Some(b"one".to_vec()));
    assert_eq!(channel.credit_granted, 3);
    assert_eq!(
        channel
            .hub
            .rearm(ch_l7, channel.has_ready(ChannelPredicate::Listener(7))),
        RearmStatus::Ready
    );
    assert_eq!(channel.pop_listener(7), Some(b"two".to_vec()));
    assert_eq!(channel.credit_granted, 6);
    assert_eq!(
        channel
            .hub
            .rearm(ch_l7, channel.has_ready(ChannelPredicate::Listener(7))),
        RearmStatus::Armed
    );

    assert_eq!(mesh.pop_reply(), Some(b"reply".to_vec()));
    assert_eq!(mesh.hub.rearm(mesh_gen, false), RearmStatus::Armed);

    // Mesh server request wakes both ServerOnly and General.
    mesh.push_server_request(b"req".to_vec(), &mut batch);
    assert_eq!(batch.flush().queued, 2);
    ready.clear();
    assert_eq!(wait_set.try_drain(4, &mut ready), 2);
    assert_eq!(
        ready.iter().map(|e| e.source).collect::<Vec<_>>(),
        vec![SourceId(201), SourceId(202)]
    );
    assert_eq!(mesh.pop_server_request(), Some(b"req".to_vec()));
    assert_eq!(mesh.hub.rearm(mesh_srv, false), RearmStatus::Armed);
    assert_eq!(mesh.hub.rearm(mesh_gen, false), RearmStatus::Armed);
}

#[test]
fn sparse_work_no_population_scans_and_unlocked_wake() {
    // WaitSet: 1 ready among 10,000 idle registrations visits exactly 1 entry.
    let wait_set = WaitSet::with_capacity(10_001);
    let mut target_notifier = None;
    for i in 0..=10_000 {
        let (_, notifier) = wait_set
            .register_with_notifier(SourceId(i))
            .expect("register idle");
        if i == 7_777 {
            target_notifier = Some(notifier);
        }
    }
    assert_eq!(wait_set.stats().active, 10_001);
    assert_eq!(
        target_notifier.expect("target").notify(),
        NotifyStatus::Queued
    );
    wait_set.reset_stats();
    let event = wait_set.pop_ready().expect("single ready");
    assert_eq!(event.source, SourceId(7_777));
    assert_eq!(wait_set.pop_ready(), None);
    assert_eq!(wait_set.stats().visited, 1);
    assert_eq!(wait_set.stats().popped, 1);

    // ReadinessHub: 1 target subscriber among 10,000 unrelated subscribers visits exactly 1 entry.
    let source = Arc::new(Mutex::new(FakeChannel::new()));
    let signal = Arc::new(RecordingSignal {
        events: Mutex::new(Vec::new()),
        lock_check: Some(Arc::clone(&source)),
    });
    let mut batch = WakeBatch::new();
    {
        let mut guard = source.lock().expect("populate lock");
        for i in 0..10_000_u64 {
            let status = guard.hub.register_and_recheck(
                ChannelPredicate::Listener(i),
                SubscriptionMode::OneShot,
                WakeTarget::Signal(signal.clone()),
                false,
            );
            assert!(matches!(status, RegisterStatus::Armed(_)));
        }
        guard.hub.reset_stats();
        guard.push_listener(9_876, b"ping".to_vec(), &mut batch);
        assert_eq!(guard.hub.stats().visited, 1);
        assert_eq!(guard.hub.stats().emitted, 1);
        assert_eq!(
            guard
                .hub
                .collect_key(&ChannelPredicate::Unmanaged, &mut batch),
            0
        );
        assert_eq!(guard.hub.stats().visited, 1);
    }

    // Flush strictly after releasing the source lock: signal verifies try_lock() succeeded.
    assert_eq!(batch.flush().queued, 1);
    let recorded = signal.events.lock().expect("recorded events");
    assert_eq!(recorded.len(), 1);
    assert_eq!(recorded[0].1, WakeReason::Ready);
    assert!(
        recorded[0].2,
        "source lock must not be held during WakeSignal::wake"
    );
}
