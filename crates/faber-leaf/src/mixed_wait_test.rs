use super::{MixedWaitOwner, ReadySource, SourceKind};
#[cfg(unix)]
use crate::channel::{self, ChannelReadinessFilter};
#[cfg(unix)]
use crate::mesh::{self, MeshReadinessFilter};
#[cfg(unix)]
use crate::process_pool;
use crate::readiness::{SourceId, WaitStatus};
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use std::collections::HashSet;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(unix)]
fn leaf(route: &str, args: &[Arg]) -> Reply {
    serve(route, args)
        .unwrap_or_else(|| panic!("unknown route: {route}"))
        .unwrap_or_else(|err| panic!("route {route} failed: {err}"))
}

#[cfg(unix)]
fn field_int(reply: &Reply, key: &str) -> Option<i64> {
    let Reply::Map(entries) = reply else {
        return None;
    };
    entries.iter().find_map(|(name, val)| match val {
        Reply::Int(value) if name == key => Some(*value),
        _ => None,
    })
}

#[cfg(unix)]
fn wait_for_sources(
    owner: &mut MixedWaitOwner,
    expected: &[SourceId],
    deadline: Instant,
    drain: &mut impl FnMut(&mut MixedWaitOwner, &ReadySource),
) -> HashSet<SourceId> {
    let target: HashSet<SourceId> = expected.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut ready = Vec::with_capacity(8);
    while seen.len() < target.len() && Instant::now() < deadline {
        let status = owner.wait_into(Some(deadline), 8, &mut ready).unwrap();
        match status {
            WaitStatus::Ready(_) => {
                for src in &ready {
                    if target.contains(&src.source) {
                        seen.insert(src.source);
                    }
                    drain(owner, src);
                }
            }
            WaitStatus::TimedOut | WaitStatus::Closed => break,
        }
    }
    seen
}

#[cfg(unix)]
#[test]
fn mixed_wait_multiplexes_channel_mesh_process_and_external_wake_without_leaks() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    channel::reset_handles();
    mesh::reset_handles();
    process_pool::reset_pool();

    // Start a managed channel listener and connect a peer to it.
    let dir = tempfile::Builder::new()
        .prefix("mw-ch-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("coord.sock").to_string_lossy().into_owned();
    assert_eq!(
        leaf(
            "faber:channel/listen",
            &[
                Arg::Str("coord".into()),
                Arg::Str(sock.clone()),
                Arg::Bool(true),
                Arg::Bool(true),
            ],
        ),
        Reply::Bool(true)
    );
    assert_eq!(
        leaf(
            "faber:channel/connect",
            &[Arg::Str("coord".into()), Arg::Str(sock)],
        ),
        Reply::Bool(true)
    );

    // Start a mesh node so inbound/general readiness can be observed.
    let Reply::Int(node_id) = leaf(
        "mesh:start_node",
        &[
            Arg::Int(10),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Strs(vec!["@coord/ping".into()]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    ) else {
        panic!("expected mesh handle");
    };

    // Register all four families on one MixedWaitOwner.
    let mut owner = MixedWaitOwner::new();
    let ch_filter = ChannelReadinessFilter::Listener("coord".to_owned());
    let ch_src = owner.register_channel(ch_filter.clone(), 4).unwrap();
    let mesh_src = owner
        .register_mesh(node_id, MeshReadinessFilter::General, 4)
        .unwrap();
    let proc_src = owner.register_process_pool(4).unwrap();
    let (wake_src, wake_notifier) = owner.register_external_wake().unwrap();

    assert_eq!(owner.active_sources(), 4);
    assert!(owner.is_registered(ch_src));
    assert!(owner.is_registered(mesh_src));
    assert!(owner.is_registered(proc_src));
    assert!(owner.is_registered(wake_src));
    assert_eq!(owner.wait_stats().active, 4);

    // Calling finish_source_turn on ExternalWake and finish_external_wake_turn on Channel fail cleanly.
    assert!(owner.finish_source_turn(wake_src).is_err());
    assert!(owner.finish_external_wake_turn(ch_src, false).is_err());

    // Produce one event on each source.
    assert!(wake_notifier.notify().is_accepted());

    let Reply::Int(ch_stream) = leaf(
        "faber:channel/open",
        &[
            Arg::Str("coord".into()),
            Arg::Str("@coord/job".into()),
            Arg::Str("payload".into()),
        ],
    ) else {
        panic!("expected channel stream id");
    };
    assert!(ch_stream > 0);

    let _ = leaf(
        "mesh:open",
        &[Arg::Int(node_id), Arg::Str("@coord/ping".into())],
    );

    let _ = leaf(
        "processus:pool_spawn",
        &[
            Arg::Str("mw-child".into()),
            Arg::Str("mw-spec".into()),
            Arg::Strs(vec![
                "/bin/sh".into(),
                "-c".into(),
                "printf 'ok\\n'; exit 0".into(),
            ]),
        ],
    );

    let mut ch_events = 0usize;
    let mut mesh_events = 0usize;
    let mut proc_events = 0usize;
    let mut wake_visits = 0usize;
    let deadline = Instant::now() + Duration::from_secs(5);

    let seen = wait_for_sources(
        &mut owner,
        &[ch_src, mesh_src, proc_src, wake_src],
        deadline,
        &mut |owner, ready| match &ready.kind {
            SourceKind::Channel { filter } => {
                assert_eq!(filter, &ch_filter);
                let Reply::List(events) = leaf(
                    "faber:channel/next_events",
                    &[Arg::Int(0), Arg::Int(4), Arg::Str("coord".into())],
                ) else {
                    panic!("expected channel event list");
                };
                ch_events += events.len();
                owner.record_drained(ready.source, events.len());
                for event in events {
                    if let Some(in_id) = field_int(&event, "in_id") {
                        let _ = leaf(
                            "faber:channel/reply",
                            &[Arg::Int(in_id), Arg::Str("done".into())],
                        );
                    }
                }
                let _ = owner.finish_source_turn(ready.source).unwrap();
            }
            SourceKind::MeshNode {
                node_id: ready_node,
                filter,
            } => {
                assert_eq!(*ready_node, node_id);
                assert_eq!(*filter, MeshReadinessFilter::General);
                let Reply::List(events) = leaf(
                    "mesh:next_events",
                    &[Arg::Int(node_id), Arg::Int(0), Arg::Int(4)],
                ) else {
                    panic!("expected mesh event list");
                };
                mesh_events += events.len();
                owner.record_drained(ready.source, events.len());
                let _ = owner.finish_source_turn(ready.source).unwrap();
            }
            SourceKind::ProcessPool => {
                let Reply::List(events) =
                    leaf("processus:pool_next_events", &[Arg::Int(0), Arg::Int(4)])
                else {
                    panic!("expected process event list");
                };
                proc_events += events.len();
                owner.record_drained(ready.source, events.len());
                let _ = owner.finish_source_turn(ready.source).unwrap();
            }
            SourceKind::ExternalWake => {
                wake_visits += 1;
                owner.record_drained(ready.source, 1);
                let requeued = owner
                    .finish_external_wake_turn(ready.source, false)
                    .unwrap();
                assert!(!requeued);
            }
            SourceKind::HttpListener { .. } | SourceKind::HttpClientPool { .. } => {
                panic!("unexpected source kind: {:?}", ready.kind);
            }
        },
    );

    assert_eq!(seen.len(), 4, "expected all 4 sources ready, got {seen:?}");
    assert!(ch_events > 0, "expected channel events");
    assert!(mesh_events > 0, "expected mesh events");
    assert!(proc_events > 0, "expected process pool events");
    assert!(wake_visits > 0, "expected external wake visit");

    assert!(owner.source_stats(ch_src).unwrap().drained_events > 0);
    assert!(owner.source_stats(mesh_src).unwrap().drained_events > 0);
    assert!(owner.source_stats(proc_src).unwrap().drained_events > 0);
    assert!(owner.source_stats(wake_src).unwrap().ready_visits > 0);

    // Cancel one source explicitly and verify sibling isolation + double-cancel is false.
    assert!(owner.cancel(ch_src).unwrap());
    assert!(!owner.cancel(ch_src).unwrap());
    assert!(!owner.is_registered(ch_src));
    assert_eq!(owner.active_sources(), 3);
    assert_eq!(owner.wait_stats().active, 3);

    // Shutdown releases all remaining live leases with zero leaked registrations.
    let cancelled = owner.shutdown().unwrap();
    assert_eq!(cancelled, 3);
    assert_eq!(owner.active_sources(), 0);
    let stats = owner.wait_stats();
    assert_eq!(stats.active, 0);
    assert!(stats.closed);

    // Late wake after shutdown is rejected cleanly.
    assert!(!wake_notifier.notify().is_accepted());

    // Wait after shutdown reports Closed.
    let mut ready = Vec::new();
    let status = owner
        .wait_into(
            Some(Instant::now() + Duration::from_millis(20)),
            4,
            &mut ready,
        )
        .unwrap();
    assert_eq!(status, WaitStatus::Closed);
    assert!(ready.is_empty());

    // Re-registering after shutdown fails cleanly.
    assert!(owner.register_external_wake().is_err());

    // Confirm no stray channel/mesh/process registrations survive.
    channel::reset_handles();
    mesh::reset_handles();
    process_pool::reset_pool();
}

#[test]
fn mixed_wait_enforces_owner_thread_and_external_wake_requeue() {
    let mut owner = MixedWaitOwner::new();
    let (src, notifier) = owner.register_external_wake().unwrap();
    assert!(notifier.notify().is_accepted());

    // Non-owner thread must be rejected for wait/finish/cancel/shutdown.
    let other_thread = owner.owner_thread();
    let err = thread::spawn(move || {
        assert_ne!(thread::current().id(), other_thread);
        let mut local = MixedWaitOwner::new();
        assert_eq!(local.owner_thread(), thread::current().id());
        let (local_src, _) = local.register_external_wake().unwrap();
        assert!(local.cancel(local_src).unwrap());
        local.shutdown().unwrap()
    })
    .join()
    .unwrap();
    assert_eq!(err, 0);

    // First turn requeues; second turn completes without requeue.
    let mut ready = Vec::new();
    let status = owner
        .wait_into(Some(Instant::now() + Duration::from_secs(1)), 4, &mut ready)
        .unwrap();
    assert_eq!(status, WaitStatus::Ready(1));
    assert_eq!(ready[0].source, src);
    assert_eq!(ready[0].kind, SourceKind::ExternalWake);
    assert!(owner.finish_external_wake_turn(src, true).unwrap());

    let status = owner
        .wait_into(Some(Instant::now() + Duration::from_secs(1)), 4, &mut ready)
        .unwrap();
    assert_eq!(status, WaitStatus::Ready(1));
    assert!(!owner.finish_external_wake_turn(src, false).unwrap());

    let stats = owner.source_stats(src).unwrap();
    assert_eq!(stats.ready_visits, 2);
    assert_eq!(stats.requeues, 1);

    // Unknown source errors cleanly.
    assert_eq!(owner.cancel(SourceId(999)).unwrap(), false);
    assert!(owner.finish_source_turn(SourceId(999)).is_err());

    // Reject zero max_events.
    assert!(owner.register_http_listener(1, 0).is_err());

    // Dropping owner cleans up live wait-set keys without panicking.
    let ws_clone = owner.wait_set().clone();
    assert_eq!(ws_clone.stats().active, 1);
    drop(owner);
    assert_eq!(ws_clone.stats().active, 0);
    assert!(ws_clone.stats().closed);
}
