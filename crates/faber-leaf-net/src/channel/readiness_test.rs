#[cfg(unix)]
use super::types::{ChannelReadinessFilter, EventInbox};
#[cfg(unix)]
use super::{cancel_readiness, rearm_readiness, reset_handles, subscribe_readiness};
#[cfg(unix)]
use crate::readiness::{
    RearmStatus, RegisterStatus, SourceId, SubscriptionLease, SubscriptionMode, WaitSet, WakeBatch,
    WakeReason, WakeSignal, WakeTarget,
};
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use faber_channel_wire::Value;
#[cfg(unix)]
use std::sync::{Arc, Mutex};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
#[derive(Default)]
struct RecordingSignal {
    events: Mutex<Vec<(SubscriptionLease, WakeReason)>>,
}

#[cfg(unix)]
impl RecordingSignal {
    fn take(&self) -> Vec<(SubscriptionLease, WakeReason)> {
        let mut guard = self
            .events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        std::mem::take(&mut *guard)
    }
}

#[cfg(unix)]
impl WakeSignal for RecordingSignal {
    fn wake(&self, lease: SubscriptionLease, reason: WakeReason) {
        self.events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push((lease, reason));
    }
}

#[cfg(unix)]
fn inbound_open(listener: &str, id: i64) -> Value {
    Value::Map(vec![
        ("kind".to_owned(), Value::Str("inbound_open".to_owned())),
        ("listener".to_owned(), Value::Str(listener.to_owned())),
        ("in_id".to_owned(), Value::Int(id)),
    ])
}

#[cfg(unix)]
fn client_item(stream_id: i64, seq: i64, bytes: usize) -> Value {
    Value::Map(vec![
        ("kind".to_owned(), Value::Str("item".to_owned())),
        ("stream_id".to_owned(), Value::Int(stream_id)),
        ("seq".to_owned(), Value::Int(seq)),
        ("data".to_owned(), Value::Bytes(vec![0x42; bytes])),
    ])
}

#[cfg(unix)]
fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Reply::Str(s) => Some(s.as_str()),
            _ => None,
        })
}

#[cfg(unix)]
fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter()
        .find(|(k, _)| k == key)
        .and_then(|(_, v)| match v {
            Reply::Int(n) => Some(*n),
            _ => None,
        })
}

#[cfg(unix)]
#[test]
fn channel_filtered_readiness_mixed_removal_partial_credit_and_stale() {
    // Part 1: deterministic inbox verification of wake isolation, listener removal,
    // partial batches, stale leases, single delivery, and exact credit accounting.
    let mut inbox = EventInbox::default();
    let mut batch = WakeBatch::new();
    inbox.set_managed_listener_with_wakes("alpha".to_owned(), true, &mut batch);
    inbox.set_managed_listener_with_wakes("beta".to_owned(), true, &mut batch);
    batch.flush();

    let sig_alpha = Arc::new(RecordingSignal::default());
    let sig_beta = Arc::new(RecordingSignal::default());
    let sig_unmanaged = Arc::new(RecordingSignal::default());

    let f_alpha = ChannelReadinessFilter::Listener("alpha".to_owned());
    let f_beta = ChannelReadinessFilter::Listener("beta".to_owned());
    let f_unmanaged = ChannelReadinessFilter::Unmanaged;

    let RegisterStatus::Armed(lease_alpha) = inbox.subscribe_readiness(
        &f_alpha,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(Arc::clone(&sig_alpha) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected armed alpha lease");
    };
    let RegisterStatus::Armed(lease_beta) = inbox.subscribe_readiness(
        &f_beta,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(Arc::clone(&sig_beta) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected armed beta lease");
    };
    let RegisterStatus::Armed(lease_unmanaged) = inbox.subscribe_readiness(
        &f_unmanaged,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(Arc::clone(&sig_unmanaged) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected armed unmanaged lease");
    };

    // Wrong-filter rearm/cancel must be rejected structurally.
    assert_eq!(
        inbox.rearm_readiness(lease_alpha, &f_beta),
        RearmStatus::Rejected
    );
    assert!(!inbox.cancel_readiness(lease_alpha, &f_unmanaged));

    // Enqueue 2 managed opens for "alpha" and 1 managed open for "beta".
    // Unmanaged must NOT wake for managed opens, and beta must NOT wake for alpha.
    let mut expected_credit = 0u64;
    let mut consumed_ids = Vec::new();
    let mut returned_credit = 0u64;

    inbox.push_with_wakes(inbound_open("alpha", 1), None, &mut batch);
    inbox.push_with_wakes(inbound_open("alpha", 2), None, &mut batch);
    batch.flush();
    assert_eq!(sig_alpha.take(), vec![(lease_alpha, WakeReason::Ready)]);
    assert!(sig_beta.take().is_empty());
    assert!(sig_unmanaged.take().is_empty());

    // Non-consuming readiness rearm stays Ready and does not wake or grant credit.
    assert_eq!(
        inbox.rearm_readiness(lease_alpha, &f_alpha),
        RearmStatus::Ready
    );
    assert!(!inbox.is_ready(&f_unmanaged));
    assert_eq!(
        inbox.rearm_readiness(lease_unmanaged, &f_unmanaged),
        RearmStatus::AlreadyArmed
    );

    // Push client stream items with credit while alpha opens remain queued.
    // Neither alpha nor beta should wake repeatedly for client items.
    inbox.push_with_wakes(client_item(10, 1, 100), Some((10, 100)), &mut batch);
    expected_credit += 100;
    inbox.push_with_wakes(client_item(10, 2, 250), Some((10, 250)), &mut batch);
    expected_credit += 250;
    inbox.push_with_wakes(inbound_open("beta", 3), None, &mut batch);
    batch.flush();

    assert!(sig_alpha.take().is_empty());
    assert_eq!(sig_beta.take(), vec![(lease_beta, WakeReason::Ready)]);
    assert_eq!(
        sig_unmanaged.take(),
        vec![(lease_unmanaged, WakeReason::Ready)]
    );

    // Zero credit granted until consumption!
    assert_eq!(returned_credit, 0);

    // Drain alpha partially (max_batch = 1): rearm stays Ready until second open is consumed.
    let (a1, a1_credits) = inbox.pop_listener_batch("alpha", 1);
    assert_eq!(a1.len(), 1);
    assert!(a1_credits.is_empty());
    assert_eq!(a1[0].get_i64("in_id"), Some(1));
    consumed_ids.push(1);
    assert_eq!(
        inbox.rearm_readiness(lease_alpha, &f_alpha),
        RearmStatus::Ready
    );

    // Remove managed listener "alpha" while open #2 is still queued:
    // - alpha's disarmed persistent waiter is retired with WakeReason::Closed
    // - unmanaged is notified because open #2 just became unmanaged!
    assert_eq!(
        inbox.rearm_readiness(lease_unmanaged, &f_unmanaged),
        RearmStatus::Ready
    );
    inbox.set_managed_listener_with_wakes("alpha".to_owned(), false, &mut batch);
    batch.flush();
    assert_eq!(sig_alpha.take(), vec![(lease_alpha, WakeReason::Closed)]);
    assert_eq!(
        inbox.rearm_readiness(lease_alpha, &f_alpha),
        RearmStatus::Rejected
    );

    // Now test releasing a managed open to an ARMED unmanaged waiter.
    let sig_unmanaged_release = Arc::new(RecordingSignal::default());
    let (u_drain, u_credits) = inbox.pop_batch(10);
    for (_, c) in u_credits {
        returned_credit += u64::from(c);
    }
    assert_eq!(u_drain.len(), 3); // client #1, client #2, and released alpha open #2
    for ev in &u_drain {
        if ev.get_str("kind") == Some("inbound_open") {
            consumed_ids.push(ev.get_i64("in_id").unwrap());
        }
    }
    assert_eq!(returned_credit, expected_credit);
    assert_eq!(
        inbox.rearm_readiness(lease_unmanaged, &f_unmanaged),
        RearmStatus::Armed
    );

    // Register a one-shot waiter on beta (already has open #3) -> immediate Ready(None).
    let sig_beta_once = Arc::new(RecordingSignal::default());
    assert_eq!(
        inbox.subscribe_readiness(
            &f_beta,
            SubscriptionMode::OneShot,
            WakeTarget::Signal(Arc::clone(&sig_beta_once) as Arc<dyn WakeSignal>),
        ),
        RegisterStatus::Ready(None)
    );
    assert!(sig_beta_once.take().is_empty());

    // Register an extra unmanaged waiter while unmanaged is empty, then stop beta -> wakes it!
    let RegisterStatus::Armed(lease_release) = inbox.subscribe_readiness(
        &f_unmanaged,
        SubscriptionMode::OneShot,
        WakeTarget::Signal(Arc::clone(&sig_unmanaged_release) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected armed release lease");
    };
    assert!(inbox.cancel_readiness(lease_unmanaged, &f_unmanaged));
    assert!(!inbox.cancel_readiness(lease_unmanaged, &f_unmanaged));

    inbox.set_managed_listener_with_wakes("beta".to_owned(), false, &mut batch);
    batch.flush();
    assert_eq!(sig_beta.take(), vec![(lease_beta, WakeReason::Closed)]);
    assert_eq!(
        sig_unmanaged_release.take(),
        vec![(lease_release, WakeReason::Ready)]
    );

    let (released_beta, beta_credits) = inbox.pop_batch(10);
    assert_eq!(released_beta.len(), 1);
    assert!(beta_credits.is_empty());
    consumed_ids.push(released_beta[0].get_i64("in_id").unwrap());
    consumed_ids.sort_unstable();
    assert_eq!(consumed_ids, vec![1, 2, 3]);

    // Disconnect / clear closes remaining live subscriptions cleanly and rejects stale rearm.
    let sig_close = Arc::new(RecordingSignal::default());
    let RegisterStatus::Armed(lease_close) = inbox.subscribe_readiness(
        &f_unmanaged,
        SubscriptionMode::Persistent,
        WakeTarget::Signal(Arc::clone(&sig_close) as Arc<dyn WakeSignal>),
    ) else {
        panic!("expected armed close lease");
    };
    inbox.clear_with_wakes(&mut batch);
    batch.flush();
    assert_eq!(sig_close.take(), vec![(lease_close, WakeReason::Closed)]);
    assert_eq!(
        inbox.rearm_readiness(lease_close, &f_unmanaged),
        RearmStatus::Rejected
    );

    // Part 2: live channel reactor integration via public subscribe/rearm/cancel APIs + WaitSet.
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-rdy-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("svc.sock").to_string_lossy().into_owned();
    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("svc".into()),
                Arg::Str(sock.clone()),
                Arg::Bool(true),
                Arg::Bool(true), // managed
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("svc".into()), Arg::Str(sock)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    let ws = WaitSet::new();
    let (key_svc, notifier_svc) = ws.register_with_notifier(SourceId(1)).unwrap();
    let (key_unmanaged, notifier_unmanaged) = ws.register_with_notifier(SourceId(2)).unwrap();

    let f_svc = ChannelReadinessFilter::Listener("svc".to_owned());
    let RegisterStatus::Armed(live_svc) = subscribe_readiness(
        &f_svc,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(notifier_svc),
    ) else {
        panic!("expected armed live svc subscription");
    };
    let RegisterStatus::Armed(live_unmanaged) = subscribe_readiness(
        &f_unmanaged,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(notifier_unmanaged),
    ) else {
        panic!("expected armed live unmanaged subscription");
    };

    // Open a stream against managed listener "svc".
    let Reply::Int(stream_id) = serve(
        "faber:channel/open",
        &[
            Arg::Str("svc".into()),
            Arg::Str("@test/rdy:stream".into()),
            Arg::Str("go".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream id");
    };

    // Only SourceId(1) (listener "svc") should wake; SourceId(2) (unmanaged) stays idle.
    let mut ready = Vec::new();
    ws.wait_timeout(Duration::from_secs(2), 8, &mut ready);
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].source, SourceId(1));
    assert_eq!(ready[0].key, key_svc);
    assert!(!ws.is_queued(key_unmanaged));

    // Drain managed open for "svc".
    let Reply::List(svc_evs) = serve(
        "faber:channel/next_events",
        &[Arg::Int(0), Arg::Int(8), Arg::Str("svc".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert_eq!(svc_evs.len(), 1);
    let in_id = field_i64(&svc_evs[0], "in_id").unwrap();
    assert_eq!(rearm_readiness(live_svc, &f_svc), RearmStatus::Armed);

    // Server pushes 3 × 300 KiB chunks (900 KiB < 1 MiB) -> 4th push MUST backpressure (Ok(false))
    // until Unmanaged consumes, proving readiness wakes grant ZERO stream credit.
    let big_chunk = Arg::Bytes(vec![0x7Au8; 300 * 1024]);
    for _ in 0..3 {
        assert_eq!(
            serve(
                "faber:channel/push_item",
                &[Arg::Int(in_id), big_chunk.clone(), Arg::Bool(false)],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }
    assert_eq!(
        serve(
            "faber:channel/push_item",
            &[Arg::Int(in_id), big_chunk.clone(), Arg::Bool(false)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(false)
    );

    ready.clear();
    let deadline = Instant::now() + Duration::from_secs(2);
    while ready.is_empty() && Instant::now() < deadline {
        ws.wait_timeout(Duration::from_millis(100), 8, &mut ready);
    }
    assert_eq!(ready.len(), 1);
    assert_eq!(ready[0].source, SourceId(2));
    assert_eq!(ready[0].key, key_unmanaged);
    assert!(!ws.is_queued(key_svc));

    // Wrong-filter drain and non-consuming rearm MUST NOT grant stream credit.
    assert_eq!(
        rearm_readiness(live_unmanaged, &f_unmanaged),
        RearmStatus::Ready
    );
    let Reply::List(wrong_filter_evs) = serve(
        "faber:channel/next_events",
        &[Arg::Int(0), Arg::Int(8), Arg::Str("svc".into())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert!(wrong_filter_evs.is_empty());
    assert_eq!(
        serve(
            "faber:channel/push_item",
            &[Arg::Int(in_id), big_chunk.clone(), Arg::Bool(false)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(false)
    );

    // Consume 1 item (partial batch) -> returns exact chunk credit, unblocking the 4th push.
    let Reply::List(ev1) = serve("faber:channel/next_events", &[Arg::Int(0), Arg::Int(1)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected list");
    };
    assert_eq!(ev1.len(), 1);
    assert_eq!(field_str(&ev1[0], "kind"), Some("item"));
    assert_eq!(field_i64(&ev1[0], "stream_id"), Some(stream_id));
    assert_eq!(
        rearm_readiness(live_unmanaged, &f_unmanaged),
        RearmStatus::Ready
    );

    let deadline = Instant::now() + Duration::from_secs(2);
    let mut unblocked = false;
    while Instant::now() < deadline {
        if serve(
            "faber:channel/push_item",
            &[Arg::Int(in_id), big_chunk.clone(), Arg::Bool(false)],
        )
        .unwrap()
        .unwrap()
            == Reply::Bool(true)
        {
            unblocked = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(unblocked, "consuming chunk must return stream credit");

    // Drain remaining 3 items (total 4 pushed, each seen once).
    let mut remaining_items = 0usize;
    let deadline = Instant::now() + Duration::from_secs(2);
    while remaining_items < 3 && Instant::now() < deadline {
        let Reply::List(batch_evs) =
            serve("faber:channel/next_events", &[Arg::Int(100), Arg::Int(8)])
                .unwrap()
                .unwrap()
        else {
            panic!("expected list");
        };
        for ev in batch_evs {
            assert_eq!(field_str(&ev, "kind"), Some("item"));
            remaining_items += 1;
        }
    }
    assert_eq!(remaining_items, 3);
    assert_eq!(
        rearm_readiness(live_unmanaged, &f_unmanaged),
        RearmStatus::Armed
    );

    // Stop listener "svc" -> retires live_svc lease cleanly.
    assert_eq!(
        serve("faber:channel/stop_listen", &[Arg::Str("svc".into())])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    ready.clear();
    ws.wait_timeout(Duration::from_secs(2), 8, &mut ready);
    assert!(ready.iter().any(|ev| ev.key == key_svc));
    assert_eq!(rearm_readiness(live_svc, &f_svc), RearmStatus::Rejected);

    assert!(cancel_readiness(live_unmanaged, &f_unmanaged));
    assert!(!cancel_readiness(live_unmanaged, &f_unmanaged));

    reset_handles();
}

#[cfg(unix)]
#[test]
fn event_inbox_counters_stay_exact_across_transitions_and_large_mixed_backlog() {
    let mut inbox = EventInbox::default();
    let mut batch = WakeBatch::new();

    assert!(!inbox.has_unmanaged_events());
    assert!(!inbox.has_listener_open("alpha"));
    assert_eq!(inbox.managed_open_count(), 0);
    assert_eq!(inbox.listener_open_keys_len(), 0);

    // Push opens before marking managed, then toggle managed true twice (no double count).
    inbox.push_with_wakes(inbound_open("alpha", 1), None, &mut batch);
    inbox.push_with_wakes(inbound_open("alpha", 2), None, &mut batch);
    inbox.push_with_wakes(inbound_open("beta", 3), None, &mut batch);
    assert_eq!(inbox.listener_open_count("alpha"), 2);
    assert_eq!(inbox.listener_open_count("beta"), 1);
    assert_eq!(inbox.managed_open_count(), 0);
    assert!(inbox.has_unmanaged_events());

    inbox.set_managed_listener_with_wakes("alpha".to_owned(), true, &mut batch);
    assert_eq!(inbox.managed_open_count(), 2);
    inbox.set_managed_listener_with_wakes("alpha".to_owned(), true, &mut batch);
    assert_eq!(inbox.managed_open_count(), 2);
    assert!(inbox.has_unmanaged_events()); // beta is still unmanaged

    // Mark beta managed too -> zero unmanaged events remain.
    inbox.set_managed_listener_with_wakes("beta".to_owned(), true, &mut batch);
    assert_eq!(inbox.managed_open_count(), 3);
    assert!(!inbox.has_unmanaged_events());
    assert_eq!(inbox.pop_batch(8), (Vec::new(), Vec::new()));

    // Inbound open without a listener field counts as unmanaged and never pollutes key map.
    inbox.push_with_wakes(
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("inbound_open".to_owned())),
            ("in_id".to_owned(), Value::Int(999)),
        ]),
        None,
        &mut batch,
    );
    assert!(inbox.has_unmanaged_events());
    assert_eq!(inbox.managed_open_count(), 3);
    assert_eq!(inbox.listener_open_keys_len(), 2);
    let (anon, anon_credits) = inbox.pop_batch(4);
    assert_eq!(anon.len(), 1);
    assert_eq!(anon[0].get_i64("in_id"), Some(999));
    assert!(anon_credits.is_empty());
    assert!(!inbox.has_unmanaged_events());

    // Toggle alpha unmanaged twice (no underflow), then re-manage and clear.
    inbox.set_managed_listener_with_wakes("alpha".to_owned(), false, &mut batch);
    assert_eq!(inbox.managed_open_count(), 1);
    assert!(inbox.has_unmanaged_events());
    inbox.set_managed_listener_with_wakes("alpha".to_owned(), false, &mut batch);
    assert_eq!(inbox.managed_open_count(), 1);

    // Popping unmanaged with managed_listeners non-empty drains alpha opens cleanly.
    let (popped, _) = inbox.pop_batch(10);
    assert_eq!(popped.len(), 2);
    assert_eq!(inbox.listener_open_count("alpha"), 0);
    assert!(!inbox.has_listener_open("alpha"));
    assert_eq!(inbox.listener_open_keys_len(), 1);
    assert!(!inbox.has_unmanaged_events());

    // clear_with_wakes resets all counters and keys.
    inbox.clear_with_wakes(&mut batch);
    assert_eq!(inbox.len(), 0);
    assert_eq!(inbox.managed_open_count(), 0);
    assert_eq!(inbox.listener_open_keys_len(), 0);
    assert!(!inbox.has_unmanaged_events());
    assert!(!inbox.has_listener_open("beta"));

    // Fast path (managed_listeners empty) still maintains listener_open_counts.
    inbox.push_with_wakes(inbound_open("gamma", 10), None, &mut batch);
    assert_eq!(inbox.listener_open_count("gamma"), 1);
    let (g, _) = inbox.pop_batch(1);
    assert_eq!(g.len(), 1);
    assert_eq!(inbox.listener_open_count("gamma"), 0);
    assert_eq!(inbox.listener_open_keys_len(), 0);
    batch.flush();

    // Large mixed backlog: preserve exact FIFO order and credit grants.
    let mut inbox = EventInbox::default();
    let mut batch = WakeBatch::new();
    inbox.set_managed_listener_with_wakes("alpha".to_owned(), true, &mut batch);
    inbox.set_managed_listener_with_wakes("beta".to_owned(), true, &mut batch);

    let mut expected_alpha = Vec::new();
    let mut expected_beta = Vec::new();
    let mut expected_unmanaged = Vec::new();
    let mut expected_credits = Vec::new();

    // Place mixed prefix items before a large unrelated tail.
    let prefix_spec = [
        ("alpha", 1i64),
        ("item", 100),
        ("beta", 2),
        ("alpha", 3),
        ("item", 101),
        ("beta", 4),
        ("item", 102),
        ("gamma", 5),
    ];
    for (kind, id) in prefix_spec {
        match kind {
            "alpha" => {
                inbox.push_with_wakes(inbound_open("alpha", id), None, &mut batch);
                expected_alpha.push(id);
            }
            "beta" => {
                inbox.push_with_wakes(inbound_open("beta", id), None, &mut batch);
                expected_beta.push(id);
            }
            "gamma" => {
                inbox.push_with_wakes(inbound_open("gamma", id), None, &mut batch);
                expected_unmanaged.push(("inbound_open", id));
            }
            _ => {
                let bytes = u32::try_from(id).unwrap();
                inbox.push_with_wakes(client_item(7, id, 4), Some((7, bytes)), &mut batch);
                expected_unmanaged.push(("item", id));
                expected_credits.push((7, bytes));
            }
        }
    }

    const TAIL_ITEMS: i64 = 5_000;
    for i in 0..TAIL_ITEMS {
        let seq = 1_000 + i;
        let bytes = u32::try_from((i % 97) + 1).unwrap();
        inbox.push_with_wakes(client_item(9, seq, 1), Some((9, bytes)), &mut batch);
        expected_unmanaged.push(("item", seq));
        expected_credits.push((9, bytes));
    }
    batch.flush();

    // Drain alpha in prefix order without disturbing beta or unmanaged items.
    let (a_evs, a_credits) = inbox.pop_listener_batch("alpha", 1);
    assert_eq!(a_evs.len(), 1);
    assert_eq!(a_evs[0].get_i64("in_id"), Some(expected_alpha[0]));
    assert!(a_credits.is_empty());
    assert_eq!(inbox.listener_open_count("alpha"), 1);

    let (a_rest, _) = inbox.pop_listener_batch("alpha", 4);
    assert_eq!(a_rest.len(), 1);
    assert_eq!(a_rest[0].get_i64("in_id"), Some(expected_alpha[1]));
    assert!(!inbox.has_listener_open("alpha"));
    assert_eq!(inbox.listener_open_count("alpha"), 0);
    assert!(inbox.pop_listener_batch("missing", 10).0.is_empty());

    // Partial filtered pop_batch skips managed beta opens and preserves FIFO + credits.
    let mut got_unmanaged = Vec::new();
    let mut got_credits = Vec::new();
    let (u1, c1) = inbox.pop_batch(4);
    assert_eq!(u1.len(), 4);
    for ev in u1 {
        let kind = ev.get_str("kind").unwrap();
        let id = if kind == "inbound_open" {
            ev.get_i64("in_id").unwrap()
        } else {
            ev.get_i64("seq").unwrap()
        };
        got_unmanaged.push((
            if kind == "inbound_open" {
                "inbound_open"
            } else {
                "item"
            },
            id,
        ));
    }
    got_credits.extend(c1);

    // Beta opens must still be intact and in exact FIFO order.
    assert_eq!(inbox.listener_open_count("beta"), 2);
    assert_eq!(inbox.managed_open_count(), 2);

    // Drain remaining unmanaged in batches, verifying exact order and credits.
    while inbox.has_unmanaged_events() {
        let (u, c) = inbox.pop_batch(256);
        assert!(!u.is_empty());
        for ev in u {
            let kind = ev.get_str("kind").unwrap();
            let id = if kind == "inbound_open" {
                ev.get_i64("in_id").unwrap()
            } else {
                ev.get_i64("seq").unwrap()
            };
            got_unmanaged.push((
                if kind == "inbound_open" {
                    "inbound_open"
                } else {
                    "item"
                },
                id,
            ));
        }
        got_credits.extend(c);
    }
    assert_eq!(got_unmanaged, expected_unmanaged);
    assert_eq!(got_credits, expected_credits);

    // Now only the 2 managed beta opens remain.
    assert_eq!(inbox.len(), 2);
    assert_eq!(inbox.managed_open_count(), 2);
    assert!(!inbox.has_unmanaged_events());
    let (b_evs, b_credits) = inbox.pop_listener_batch("beta", 10);
    assert_eq!(
        b_evs
            .iter()
            .map(|ev| ev.get_i64("in_id").unwrap())
            .collect::<Vec<_>>(),
        expected_beta
    );
    assert!(b_credits.is_empty());
    assert_eq!(inbox.len(), 0);
    assert_eq!(inbox.managed_open_count(), 0);
    assert_eq!(inbox.listener_open_keys_len(), 0);
}
