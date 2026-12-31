#[cfg(unix)]
use super::tests::{field, field_i64, field_str};
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};

#[cfg(unix)]
#[test]
fn stream_backpressure_shedding_and_lagged_accounting() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-bp-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("bp.sock").to_string_lossy().into_owned();
    serve(
        "faber:channel/listen",
        &[
            Arg::Str("bp".into()),
            Arg::Str(sock.clone()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:channel/connect",
        &[Arg::Str("bp".into()), Arg::Str(sock)],
    )
    .unwrap()
    .unwrap();

    let Reply::Int(stream_id) = serve(
        "faber:channel/open",
        &[
            Arg::Str("bp".into()),
            Arg::Str("@test/bp:flood".into()),
            Arg::Nil,
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream_id");
    };

    let mut in_id = None;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while in_id.is_none() && std::time::Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(32)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open") {
                in_id = field_i64(&ev, "in_id");
            }
        }
    }
    let in_id = in_id.expect("missing inbound_open");

    let chunk = Arg::Bytes(vec![0xCC; 96 * 1024]);
    let mut accepted = 0usize;
    let mut shed = 0usize;
    for _ in 0..20 {
        let Reply::Bool(sent) = serve("faber:channel/push_item", &[Arg::Int(in_id), chunk.clone()])
            .unwrap()
            .unwrap()
        else {
            panic!("expected bool");
        };
        if sent {
            accepted += 1;
        } else {
            shed += 1;
        }
    }
    assert!(accepted > 0);
    assert!(shed > 0);

    serve("faber:channel/finish", &[Arg::Int(in_id)])
        .unwrap()
        .unwrap();

    let mut saw_lagged = None;
    let mut saw_done = false;
    let drain_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !saw_done && std::time::Instant::now() < drain_deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(64)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            if field_i64(&ev, "stream_id") != Some(stream_id) {
                continue;
            }
            match field_str(&ev, "kind") {
                Some("item") => {
                    if let Some(data) = field(&ev, "data")
                        && field_str(data, "stream") == Some("lagged")
                    {
                        saw_lagged = Some((
                            field_i64(data, "dropped_chunks").unwrap_or(0),
                            field_i64(data, "dropped_bytes").unwrap_or(0),
                        ));
                    }
                }
                Some("done") => saw_done = true,
                _ => {}
            }
        }
    }
    assert!(saw_done);
    let (dropped_chunks, dropped_bytes) = saw_lagged.expect("expected lagged notice");
    assert_eq!(usize::try_from(dropped_chunks).unwrap(), shed);
    assert!(dropped_bytes > 0);

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn disconnect_recovery_fails_pending_calls_and_emits_peer_disconnected() {
    use std::os::unix::net::UnixListener;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-disc-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock_path = dir.path().join("flaky.sock");
    let sock_str = sock_path.to_string_lossy().into_owned();
    let raw_listener = UnixListener::bind(&sock_path).unwrap();

    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("flaky".into()), Arg::Str(sock_str.clone())],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    let (accepted, _) = raw_listener.accept().unwrap();

    let pending_call = std::thread::spawn(|| {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("flaky".into()),
                Arg::Str("@test/flaky:hang".into()),
                Arg::Nil,
            ],
        )
        .unwrap()
    });
    std::thread::sleep(std::time::Duration::from_millis(30));

    drop(accepted);
    drop(raw_listener);

    let err = pending_call.join().unwrap().unwrap_err();
    assert_eq!(err.kind(), LeafErrorKind::Io);

    let mut saw_disconnect = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while !saw_disconnect && std::time::Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(32)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("peer_disconnected")
                && field_str(&ev, "peer") == Some("flaky")
            {
                saw_disconnect = true;
            }
        }
    }
    assert!(saw_disconnect);

    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("flaky".into()),
                Arg::Str(sock_str.clone()),
                Arg::Bool(true),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("flaky".into()), Arg::Str(sock_str)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    crate::channel::reset_handles();
}
