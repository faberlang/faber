#[cfg(unix)]
use super::dispatch::queued_item_count;
#[cfg(unix)]
use super::types::{
    MeshReadinessFilter, NodeEventQueue, push_node_event_with_credit,
    push_shutdown_and_close_events,
};
#[cfg(unix)]
use super::{MeshWait, bind_wait};
#[cfg(unix)]
use super::{cancel_readiness, rearm_readiness, reset_handles, subscribe_readiness};
#[cfg(unix)]
use crate::readiness::{
    ReadyEvent, RearmStatus, RegisterStatus, SourceId, SubscriptionLease, SubscriptionMode,
    WaitSet, WakeReason, WakeSignal, WakeTarget,
};
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use faber_channel_wire::Value;
#[cfg(unix)]
use std::sync::{Arc, Condvar, Mutex};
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
fn wait_mesh_route(handle: i64, route: &str, want_hops: i64, want_nh: i64) -> bool {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        if let Some(Ok(Reply::Map(doc))) = serve("faber:mesh/routes", &[Arg::Int(handle)])
            && let Some((_, Reply::List(rows))) = doc.iter().find(|(k, _)| k == "routes")
        {
            for row in rows {
                if field_str(row, "route") == Some(route)
                    && field_i64(row, "hops") == Some(want_hops)
                    && field_i64(row, "next_hop") == Some(want_nh)
                {
                    return true;
                }
            }
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    false
}

#[cfg(unix)]
#[test]
fn mesh_filtered_readiness_mixed_two_hop_partial_credit_and_stale() {
    // Part 1: deterministic queue-level check for wake isolation, wrong-filter rejection,
    // close notification, stale lease rejection, and exact credit accounting.
    let queue = Arc::new((Mutex::new(NodeEventQueue::default()), Condvar::new()));
    let sig_srv = Arc::new(RecordingSignal::default());
    let sig_gen = Arc::new(RecordingSignal::default());

    let (lease_srv, lease_gen) = {
        let mut guard = queue.0.lock().unwrap();
        let RegisterStatus::Armed(ls) = guard.subscribe_readiness(
            MeshReadinessFilter::ServerOnly,
            SubscriptionMode::Persistent,
            WakeTarget::Signal(Arc::clone(&sig_srv) as Arc<dyn WakeSignal>),
        ) else {
            panic!("expected armed server lease");
        };
        let RegisterStatus::Armed(lg) = guard.subscribe_readiness(
            MeshReadinessFilter::General,
            SubscriptionMode::Persistent,
            WakeTarget::Signal(Arc::clone(&sig_gen) as Arc<dyn WakeSignal>),
        ) else {
            panic!("expected armed general lease");
        };
        // Wrong filter rearm must be rejected structurally.
        assert_eq!(
            guard.rearm_readiness(ls, MeshReadinessFilter::General),
            RearmStatus::Rejected
        );
        assert_eq!(
            guard.rearm_readiness(lg, MeshReadinessFilter::ServerOnly),
            RearmStatus::Rejected
        );
        (ls, lg)
    };

    // Push client-side reply and streaming item with credit payload:
    // ONLY General wakes; ServerOnly MUST remain silent (zero spurious wakeups).
    push_node_event_with_credit(
        &queue,
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("reply".to_owned())),
            ("req_id".to_owned(), Value::Int(11)),
        ]),
        None,
    );
    push_node_event_with_credit(
        &queue,
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("item".to_owned())),
            ("stream_id".to_owned(), Value::Int(5)),
        ]),
        Some((5, 321)),
    );
    assert!(sig_srv.take().is_empty());
    assert_eq!(sig_gen.take(), vec![(lease_gen, WakeReason::Ready)]);

    // Non-consuming readiness checks do not clear readiness or grant credit.
    {
        let mut guard = queue.0.lock().unwrap();
        assert!(!guard.is_ready(MeshReadinessFilter::ServerOnly));
        assert!(guard.is_ready(MeshReadinessFilter::General));
        assert_eq!(
            guard.rearm_readiness(lease_gen, MeshReadinessFilter::General),
            RearmStatus::Ready
        );
        // Credit remains queued with the unconsumed item.
        let queued_credit: u64 = guard
            .iter_items()
            .filter_map(|ev| ev.credit.map(|(_, c)| u64::from(c)))
            .sum();
        assert_eq!(queued_credit, 321);
    }

    // Push a server request -> ServerOnly wakes once.
    push_node_event_with_credit(
        &queue,
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("request".to_owned())),
            ("in_id".to_owned(), Value::Int(99)),
        ]),
        None,
    );
    assert_eq!(sig_srv.take(), vec![(lease_srv, WakeReason::Ready)]);
    // General is already disarmed, so no repeated wakeup occurs!
    assert!(sig_gen.take().is_empty());

    // Shutdown closes both hubs and emits WakeReason::Closed for live leases.
    push_shutdown_and_close_events(
        &queue,
        Value::Map(vec![("kind".to_owned(), Value::Str("shutdown".to_owned()))]),
    );
    assert_eq!(sig_srv.take(), vec![(lease_srv, WakeReason::Closed)]);
    assert_eq!(sig_gen.take(), vec![(lease_gen, WakeReason::Closed)]);
    {
        let mut guard = queue.0.lock().unwrap();
        assert_eq!(
            guard.rearm_readiness(lease_srv, MeshReadinessFilter::ServerOnly),
            RearmStatus::Ready
        );
        assert_eq!(
            guard.rearm_readiness(lease_gen, MeshReadinessFilter::General),
            RearmStatus::Ready
        );
        assert_eq!(guard.drain(MeshReadinessFilter::ServerOnly, 8).len(), 2);
        assert_eq!(
            guard.rearm_readiness(lease_srv, MeshReadinessFilter::ServerOnly),
            RearmStatus::Closed
        );
        assert_eq!(guard.drain(MeshReadinessFilter::General, 8).len(), 2);
        assert_eq!(
            guard.rearm_readiness(lease_gen, MeshReadinessFilter::General),
            RearmStatus::Closed
        );
        assert!(!guard.cancel_readiness(lease_srv));
    }

    // Part 2: live 3-node two-hop Mesh (0 <-> 1 <-> 2) with reversed two-hop replies,
    // partial batches, exact single delivery, credit return on consumption, and stop/close.
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-rdy-")
        .tempdir_in("/tmp")
        .unwrap();
    let s0 = dir.path().join("n0.sock").to_string_lossy().into_owned();
    let s1 = dir.path().join("n1.sock").to_string_lossy().into_owned();
    let s2 = dir.path().join("n2.sock").to_string_lossy().into_owned();

    let Reply::Int(h0) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str(s0.clone()),
            Arg::Str("@acme/n0:rev".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected h0");
    };
    let Reply::Int(h1) = serve(
        "faber:mesh/start_node",
        &[Arg::Int(1), Arg::Str(s1.clone()), Arg::Str(String::new())],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected h1");
    };
    let Reply::Int(h2) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(2),
            Arg::Str(s2.clone()),
            Arg::Str("@acme/n2:fwd".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected h2");
    };

    serve(
        "faber:mesh/add_link",
        &[Arg::Int(h0), Arg::Int(1), Arg::Str(s1.clone())],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(h1), Arg::Int(0), Arg::Str(s0)],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(h1), Arg::Int(2), Arg::Str(s2.clone())],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(h2), Arg::Int(1), Arg::Str(s1)],
    )
    .unwrap()
    .unwrap();

    assert!(wait_mesh_route(h0, "@acme/n2:fwd", 2, 1));
    assert!(wait_mesh_route(h2, "@acme/n0:rev", 2, 1));

    let ws = WaitSet::new();
    let (k0_srv, n0_srv) = ws.register_with_notifier(SourceId(10)).unwrap();
    let (k0_gen, n0_gen) = ws.register_with_notifier(SourceId(11)).unwrap();
    let (k2_srv, n2_srv) = ws.register_with_notifier(SourceId(20)).unwrap();
    let (k2_gen, n2_gen) = ws.register_with_notifier(SourceId(21)).unwrap();

    let RegisterStatus::Armed(l0_srv) = subscribe_readiness(
        h0,
        MeshReadinessFilter::ServerOnly,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(n0_srv),
    ) else {
        panic!("expected armed l0_srv");
    };
    let RegisterStatus::Armed(l0_gen) = subscribe_readiness(
        h0,
        MeshReadinessFilter::General,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(n0_gen),
    ) else {
        panic!("expected armed l0_gen");
    };
    let RegisterStatus::Armed(l2_srv) = subscribe_readiness(
        h2,
        MeshReadinessFilter::ServerOnly,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(n2_srv),
    ) else {
        panic!("expected armed l2_srv");
    };
    let RegisterStatus::Armed(l2_gen) = subscribe_readiness(
        h2,
        MeshReadinessFilter::General,
        SubscriptionMode::Persistent,
        WakeTarget::WaitSet(n2_gen),
    ) else {
        panic!("expected armed l2_gen");
    };

    // Send 2 calls in opposite directions across 2 hops:
    // - h0 -> h1 -> h2 (`@acme/n2:fwd`, req_id = 101)
    // - h2 -> h1 -> h0 (`@acme/n0:rev`, req_id = 202)
    serve(
        "faber:mesh/call_async",
        &[
            Arg::Int(h0),
            Arg::Int(101),
            Arg::Str("@acme/n2:fwd".into()),
            Arg::Str("ping-fwd".into()),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/call_async",
        &[
            Arg::Int(h2),
            Arg::Int(202),
            Arg::Str("@acme/n0:rev".into()),
            Arg::Str("ping-rev".into()),
        ],
    )
    .unwrap()
    .unwrap();

    // Both nodes must wake BOTH ServerOnly and General for their inbound requests.
    let mut seen = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while seen.len() < 4 && Instant::now() < deadline {
        ws.wait_timeout(Duration::from_millis(100), 8, &mut seen);
    }
    assert!(seen.iter().any(|e| e.key == k0_srv));
    assert!(seen.iter().any(|e| e.key == k0_gen));
    assert!(seen.iter().any(|e| e.key == k2_srv));
    assert!(seen.iter().any(|e| e.key == k2_gen));

    // Drain server requests via server_only=true on both nodes and reply back across 2 hops!
    let Reply::List(h0_reqs) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h0), Arg::Int(0), Arg::Int(4), Arg::Bool(true)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert_eq!(h0_reqs.len(), 1);
    assert_eq!(field_str(&h0_reqs[0], "kind"), Some("request"));
    assert_eq!(field_i64(&h0_reqs[0], "hops"), Some(2));
    let h0_in = field_i64(&h0_reqs[0], "in_id").unwrap();

    let Reply::List(h2_reqs) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h2), Arg::Int(0), Arg::Int(4), Arg::Bool(true)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert_eq!(h2_reqs.len(), 1);
    assert_eq!(field_str(&h2_reqs[0], "kind"), Some("request"));
    assert_eq!(field_i64(&h2_reqs[0], "hops"), Some(2));
    let h2_in = field_i64(&h2_reqs[0], "in_id").unwrap();

    assert_eq!(
        rearm_readiness(h0, l0_srv, MeshReadinessFilter::ServerOnly),
        RearmStatus::Armed
    );
    assert_eq!(
        rearm_readiness(h0, l0_gen, MeshReadinessFilter::General),
        RearmStatus::Armed
    );
    assert_eq!(
        rearm_readiness(h2, l2_srv, MeshReadinessFilter::ServerOnly),
        RearmStatus::Armed
    );
    assert_eq!(
        rearm_readiness(h2, l2_gen, MeshReadinessFilter::General),
        RearmStatus::Armed
    );

    serve(
        "faber:mesh/reply",
        &[Arg::Int(h0), Arg::Int(h0_in), Arg::Str("pong-rev".into())],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/reply",
        &[Arg::Int(h2), Arg::Int(h2_in), Arg::Str("pong-fwd".into())],
    )
    .unwrap()
    .unwrap();

    // Only General waiters (k0_gen, k2_gen) must wake for the reversed two-hop replies!
    let mut reply_wakes = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while reply_wakes.len() < 2 && Instant::now() < deadline {
        ws.wait_timeout(Duration::from_millis(100), 8, &mut reply_wakes);
    }
    assert!(reply_wakes.iter().any(|e| e.key == k0_gen));
    assert!(reply_wakes.iter().any(|e| e.key == k2_gen));
    assert!(!reply_wakes.iter().any(|e| e.key == k0_srv));
    assert!(!reply_wakes.iter().any(|e| e.key == k2_srv));

    let Reply::List(h0_replies) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h0), Arg::Int(0), Arg::Int(4), Arg::Bool(false)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert_eq!(h0_replies.len(), 1);
    assert_eq!(field_str(&h0_replies[0], "kind"), Some("reply"));
    assert_eq!(field_i64(&h0_replies[0], "req_id"), Some(101));
    assert_eq!(field_str(&h0_replies[0], "data"), Some("pong-fwd"));
    assert_eq!(field_i64(&h0_replies[0], "hops"), Some(2));

    let Reply::List(h2_replies) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h2), Arg::Int(0), Arg::Int(4), Arg::Bool(false)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert_eq!(h2_replies.len(), 1);
    assert_eq!(field_str(&h2_replies[0], "kind"), Some("reply"));
    assert_eq!(field_i64(&h2_replies[0], "req_id"), Some(202));
    assert_eq!(field_str(&h2_replies[0], "data"), Some("pong-rev"));
    assert_eq!(field_i64(&h2_replies[0], "hops"), Some(2));

    // Rearm General on h0 after consuming reply and verify partial batch + credit flow
    // with a 2-hop stream returning 2 payload chunks.
    assert_eq!(
        rearm_readiness(h0, l0_gen, MeshReadinessFilter::General),
        RearmStatus::Armed
    );
    let Reply::Int(stream_id) = serve(
        "faber:mesh/open",
        &[
            Arg::Int(h0),
            Arg::Str("@acme/n2:fwd".into()),
            Arg::Str("open".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream id");
    };

    let mut open_wakes: Vec<ReadyEvent> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while !open_wakes.iter().any(|e| e.key == k2_srv) && Instant::now() < deadline {
        ws.wait_timeout(Duration::from_millis(100), 8, &mut open_wakes);
    }
    assert!(open_wakes.iter().any(|e| e.key == k2_srv));
    let Reply::List(stream_open) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h2), Arg::Int(0), Arg::Int(4), Arg::Bool(true)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    let s_in = field_i64(&stream_open[0], "in_id").unwrap();
    // Push 3 × 300 KiB chunks (900 KiB < 1 MiB) -> 4th push MUST backpressure (Ok(false))
    // until General consumes, proving readiness wakes and server_only checks grant ZERO credit.
    let big_chunk = Arg::Bytes(vec![0x33u8; 300 * 1024]);
    for _ in 0..3 {
        assert_eq!(
            serve(
                "faber:mesh/push_item",
                &[Arg::Int(h2), Arg::Int(s_in), big_chunk.clone()],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }
    assert_eq!(
        serve(
            "faber:mesh/push_item",
            &[Arg::Int(h2), Arg::Int(s_in), big_chunk.clone()],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(false)
    );

    let mut stream_wakes: Vec<ReadyEvent> = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while !stream_wakes.iter().any(|e| e.key == k0_gen) && Instant::now() < deadline {
        ws.wait_timeout(Duration::from_millis(100), 8, &mut stream_wakes);
    }
    assert!(stream_wakes.iter().any(|e| e.key == k0_gen));
    assert!(!stream_wakes.iter().any(|e| e.key == k0_srv));

    // A readiness wake may arrive after the first pushed item; wait until the full
    // three-item backlog exists before checking wrong-filter and partial-drain behavior.
    let deadline = Instant::now() + Duration::from_secs(3);
    while queued_item_count(h0, stream_id) < 3 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    assert_eq!(queued_item_count(h0, stream_id), 3);

    // Wrong-filter drain (server_only = true) and non-consuming rearm MUST NOT grant credit.
    assert_eq!(
        rearm_readiness(h0, l0_gen, MeshReadinessFilter::General),
        RearmStatus::Ready
    );
    let Reply::List(wrong_evs) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h0), Arg::Int(0), Arg::Int(8), Arg::Bool(true)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert!(wrong_evs.is_empty());
    assert_eq!(
        serve(
            "faber:mesh/push_item",
            &[Arg::Int(h2), Arg::Int(s_in), big_chunk.clone()],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(false)
    );

    // Partial batch (max_batch = 1): rearm stays Ready until remaining items are drained,
    // and consuming the first 300 KiB chunk returns credit to unblock the 4th push.
    let Reply::List(si1) = serve(
        "faber:mesh/next_events",
        &[Arg::Int(h0), Arg::Int(0), Arg::Int(1), Arg::Bool(false)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected list");
    };
    assert_eq!(si1.len(), 1);
    assert_eq!(field_str(&si1[0], "kind"), Some("item"));
    assert_eq!(field_i64(&si1[0], "stream_id"), Some(stream_id));
    assert_eq!(
        rearm_readiness(h0, l0_gen, MeshReadinessFilter::General),
        RearmStatus::Ready
    );

    let deadline = Instant::now() + Duration::from_secs(3);
    let mut unblocked = false;
    while Instant::now() < deadline {
        if serve(
            "faber:mesh/push_item",
            &[Arg::Int(h2), Arg::Int(s_in), big_chunk.clone()],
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
    assert!(unblocked, "consuming mesh chunk must return stream credit");

    // Drain remaining 3 items (total 4 pushed, each seen once).
    let mut remaining_items = 0usize;
    let deadline = Instant::now() + Duration::from_secs(3);
    while remaining_items < 3 && Instant::now() < deadline {
        let Reply::List(batch_evs) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(h0), Arg::Int(100), Arg::Int(8), Arg::Bool(false)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected list");
        };
        for ev in batch_evs {
            assert_eq!(field_str(&ev, "kind"), Some("item"));
            remaining_items += 1;
        }
    }
    assert_eq!(remaining_items, 3);
    assert_eq!(
        rearm_readiness(h0, l0_gen, MeshReadinessFilter::General),
        RearmStatus::Armed
    );

    // Stop node h0 -> wakes ServerOnly & General and rejects stale leases cleanly.
    assert!(cancel_readiness(h2, l2_srv));
    assert!(!cancel_readiness(h2, l2_srv));
    assert_eq!(
        serve("faber:mesh/stop_node", &[Arg::Int(h0)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    let mut stop_wakes = Vec::new();
    ws.wait_timeout(Duration::from_secs(2), 8, &mut stop_wakes);
    assert!(stop_wakes.iter().any(|e| e.key == k0_srv));
    assert!(stop_wakes.iter().any(|e| e.key == k0_gen));
    assert_eq!(
        rearm_readiness(h0, l0_srv, MeshReadinessFilter::ServerOnly),
        RearmStatus::Rejected
    );
    assert_eq!(
        subscribe_readiness(
            h0,
            MeshReadinessFilter::General,
            SubscriptionMode::OneShot,
            WakeTarget::WaitSet(ws.notifier(k0_gen)),
        ),
        RegisterStatus::Closed
    );

    let _ = h1;
    reset_handles();
}

#[cfg(unix)]
#[test]
fn server_only_prefix_drain_large_backlog_preserves_fifo_credits_and_count() {
    use super::types::{NodeCmd, NodeHandle};
    use crate::reactor_wake::{DrainOutcome, wake_channel};

    let (cmd_sender, mut cmd_rx) = wake_channel::<NodeCmd>().unwrap();
    let events = Arc::new((Mutex::new(NodeEventQueue::default()), Condvar::new()));
    let worker = std::thread::spawn(|| {});
    let handle = NodeHandle::new(
        cmd_sender,
        Arc::clone(&events),
        worker,
        String::new(),
        false,
    );

    // Enqueue 2,000 non-server items with credit; ServerOnly must stay unready in O(1).
    for i in 0..2000i64 {
        push_node_event_with_credit(
            &events,
            Value::Map(vec![
                ("kind".to_owned(), Value::Str("item".to_owned())),
                ("seq".to_owned(), Value::Int(i)),
            ]),
            Some((10, 1)),
        );
    }
    {
        let guard = events.0.lock().unwrap();
        assert_eq!(guard.server_event_count(), 0);
        assert!(!guard.is_ready(MeshReadinessFilter::ServerOnly));
        assert!(guard.is_ready(MeshReadinessFilter::General));
    }
    assert!(handle.next_events_filtered(0, 8, true).is_empty());

    // Interleave 3 server events with 501 more non-server items.
    push_node_event_with_credit(
        &events,
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("request".to_owned())),
            ("in_id".to_owned(), Value::Int(1)),
        ]),
        None,
    );
    for i in 2000..2250i64 {
        push_node_event_with_credit(
            &events,
            Value::Map(vec![
                ("kind".to_owned(), Value::Str("reply".to_owned())),
                ("seq".to_owned(), Value::Int(i)),
            ]),
            Some((20, 2)),
        );
    }
    push_node_event_with_credit(
        &events,
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("request".to_owned())),
            ("in_id".to_owned(), Value::Int(2)),
        ]),
        None,
    );
    for i in 2250..2500i64 {
        push_node_event_with_credit(
            &events,
            Value::Map(vec![
                ("kind".to_owned(), Value::Str("item".to_owned())),
                ("seq".to_owned(), Value::Int(i)),
            ]),
            Some((30, 3)),
        );
    }
    push_node_event_with_credit(
        &events,
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("inbound_send".to_owned())),
            ("in_id".to_owned(), Value::Int(3)),
        ]),
        None,
    );
    push_node_event_with_credit(
        &events,
        Value::Map(vec![
            ("kind".to_owned(), Value::Str("reply".to_owned())),
            ("seq".to_owned(), Value::Int(2500)),
        ]),
        Some((40, 4)),
    );

    assert_eq!(events.0.lock().unwrap().server_event_count(), 3);
    assert!(
        events
            .0
            .lock()
            .unwrap()
            .is_ready(MeshReadinessFilter::ServerOnly)
    );

    // Partial server_only drain pops only in_id=1, leaving exact count and suffix.
    let first = handle.next_events_filtered(0, 1, true);
    assert_eq!(first.len(), 1);
    assert_eq!(first[0].get_str("kind"), Some("request"));
    assert_eq!(first[0].get_i64("in_id"), Some(1));
    assert_eq!(events.0.lock().unwrap().server_event_count(), 2);

    // Cancel in_id=2 via retain_items and confirm server_event_count decrements accurately.
    events.0.lock().unwrap().retain_items(|ev| {
        !(ev.value.get_str("kind") == Some("request") && ev.value.get_i64("in_id") == Some(2))
    });
    assert_eq!(events.0.lock().unwrap().server_event_count(), 1);

    // Drain remaining server events; must yield only in_id=3 and zero GrantCredit commands.
    let rest_srv = handle.next_events_filtered(0, 8, true);
    assert_eq!(rest_srv.len(), 1);
    assert_eq!(rest_srv[0].get_str("kind"), Some("inbound_send"));
    assert_eq!(rest_srv[0].get_i64("in_id"), Some(3));
    {
        let guard = events.0.lock().unwrap();
        assert_eq!(guard.server_event_count(), 0);
        assert!(!guard.is_ready(MeshReadinessFilter::ServerOnly));
    }

    let mut grants_after_srv = Vec::new();
    let _outcome = cmd_rx.drain_commands(false, |cmd| {
        if let NodeCmd::GrantCredit { grants } = cmd {
            grants_after_srv.extend(grants);
        }
    });
    assert!(
        grants_after_srv.is_empty(),
        "server_only drain must not grant non-server credits"
    );

    // General drain returns all 2,501 non-server events in exact FIFO order and all credits.
    let all_client = handle.next_events_filtered(0, 4000, false);
    assert_eq!(all_client.len(), 2501);
    for (idx, ev) in all_client.iter().enumerate() {
        assert_eq!(ev.get_i64("seq"), Some(i64::try_from(idx).unwrap()));
    }
    let mut grants_after_gen = Vec::new();
    let outcome = cmd_rx.drain_commands(false, |cmd| {
        if let NodeCmd::GrantCredit { grants } = cmd {
            grants_after_gen.extend(grants);
        }
    });
    assert_ne!(outcome, DrainOutcome::Closed);
    let total_credit: u64 = grants_after_gen.iter().map(|&(_, c)| u64::from(c)).sum();
    assert_eq!(total_credit, 2000 + 250 * 2 + 250 * 3 + 4);

    // Verify events_handle helper stays consistent after empty queue.
    assert_eq!(
        handle
            .events_handle()
            .0
            .lock()
            .unwrap()
            .server_event_count(),
        0
    );
    handle.stop();
    cmd_rx.close_read_fd();
}

#[cfg(unix)]
#[test]
fn attached_mesh_waits_survive_stop_all_and_share_one_shutdown_marker() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_handles();
    let Reply::Int(handle) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(4745),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Strs(Vec::new()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected mesh handle");
    };
    let general: MeshWait = bind_wait(handle, MeshReadinessFilter::General).unwrap();
    let server = bind_wait(handle, MeshReadinessFilter::ServerOnly).unwrap();
    reset_handles();
    let events = general.drain(1).unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(field_str(&events[0], "kind"), Some("shutdown"));
    assert!(server.drain(1).unwrap().is_empty());
    assert!(bind_wait(handle, MeshReadinessFilter::General).is_err());
    reset_handles();
}
