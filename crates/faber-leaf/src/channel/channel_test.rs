#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve, serve_external_fallback};

#[cfg(unix)]
pub(super) fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

#[cfg(unix)]
pub(super) fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key)? {
        Reply::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

#[cfg(unix)]
pub(super) fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
    match field(reply, key)? {
        Reply::Int(v) => Some(*v),
        _ => None,
    }
}

#[cfg(unix)]
#[test]
fn channel_listen_discover_call_and_bidirectional_stream_roundtrip() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock_path = dir.path().join("svc.sock");
    let sock_str = sock_path.to_string_lossy().into_owned();
    let dir_str = dir.path().to_string_lossy().into_owned();

    // Plant a stale dead socket to verify self-healing discovery unlinks it.
    let stale_path = dir.path().join("stale.sock");
    {
        let _dead = std::os::unix::net::UnixListener::bind(&stale_path).unwrap();
    }

    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("svc".into()),
                Arg::Str(sock_str.clone()),
                Arg::Bool(true),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    let Reply::List(discovered) = serve("faber:channel/discover", &[Arg::Str(dir_str)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected Reply::List from discover");
    };
    assert_eq!(discovered.len(), 1);
    assert_eq!(field_str(&discovered[0], "peer"), Some("svc"));
    assert!(!stale_path.exists());

    // Single-reply RPC with nested recursive Arg::Map payload on a worker thread.
    let rpc_handle = std::thread::spawn(|| {
        let req = Arg::Map(vec![
            ("op".into(), Arg::Str("add".into())),
            ("a".into(), Arg::Int(19)),
            ("b".into(), Arg::Int(23)),
            ("ratio".into(), Arg::Float(0.5)),
        ]);
        serve(
            "faber:channel/call",
            &[
                Arg::Str("svc".into()),
                Arg::Str("@test/math:add".into()),
                req,
            ],
        )
        .unwrap()
        .unwrap()
    });

    // Server drains inbound_open and replies.
    let mut answered = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !answered && std::time::Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(100), Arg::Int(32)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@test/math:add")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let data = field(&ev, "data").unwrap();
                let a = field_i64(data, "a").unwrap();
                let b = field_i64(data, "b").unwrap();
                serve(
                    "faber:channel/reply",
                    &[
                        Arg::Int(in_id),
                        Arg::Map(vec![("sum".into(), Arg::Int(a + b))]),
                    ],
                )
                .unwrap()
                .unwrap();
                answered = true;
            }
        }
    }
    assert!(answered, "server never saw inbound_open");
    let reply = rpc_handle.join().unwrap();
    assert_eq!(field_i64(&reply, "sum"), Some(42));

    // Bidirectional stream: open -> client send -> server push_item + finish.
    let Reply::Int(stream_id) = serve(
        "faber:channel/open",
        &[
            Arg::Str("svc".into()),
            Arg::Str("@test/stream:echo".into()),
            Arg::Str("init".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected stream_id int");
    };
    serve(
        "faber:channel/send",
        &[Arg::Int(stream_id), Arg::Bytes(vec![1, 2, 3, 4])],
    )
    .unwrap()
    .unwrap();

    let mut srv_in_id = None;
    let mut got_item = None;
    let mut got_done = false;
    let stream_deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !got_done && std::time::Instant::now() < stream_deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(100), Arg::Int(64)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            match field_str(&ev, "kind") {
                Some("inbound_open") => {
                    srv_in_id = field_i64(&ev, "in_id");
                }
                Some("inbound_send") => {
                    let in_id = srv_in_id.unwrap_or_else(|| field_i64(&ev, "in_id").unwrap());
                    let Some(Reply::Bytes(b)) = field(&ev, "data") else {
                        panic!("expected bytes payload");
                    };
                    let mut doubled = b.clone();
                    doubled.extend_from_slice(b);
                    serve(
                        "faber:channel/push_item",
                        &[Arg::Int(in_id), Arg::Bytes(doubled)],
                    )
                    .unwrap()
                    .unwrap();
                    serve("faber:channel/finish", &[Arg::Int(in_id)])
                        .unwrap()
                        .unwrap();
                }
                Some("item") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                    if let Some(Reply::Bytes(b)) = field(&ev, "data") {
                        got_item = Some(b.clone());
                    }
                }
                Some("done") if field_i64(&ev, "stream_id") == Some(stream_id) => {
                    got_done = true;
                }
                _ => {}
            }
        }
    }
    assert!(got_done, "stream never finished");
    assert_eq!(got_item, Some(vec![1, 2, 3, 4, 1, 2, 3, 4]));

    crate::channel::reset_handles();
    assert!(!sock_path.exists());
}

#[cfg(unix)]
#[test]
fn listen_refuses_existing_regular_file_and_live_socket() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-safe-")
        .tempdir_in("/tmp")
        .unwrap();

    // Regular file must never be deleted by `listen`.
    let regular = dir.path().join("keep.sock");
    std::fs::write(&regular, b"important-data").unwrap();
    let err = serve(
        "faber:channel/listen",
        &[
            Arg::Str("reg".into()),
            Arg::Str(regular.to_string_lossy().into_owned()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap_err();
    assert_eq!(err.kind(), LeafErrorKind::AlreadyExists);
    assert_eq!(std::fs::read(&regular).unwrap(), b"important-data");

    // Live Unix socket listener must never be replaced by a second listener on the same path.
    let live_path = dir.path().join("live.sock");
    let _live = std::os::unix::net::UnixListener::bind(&live_path).unwrap();
    let live_err = serve(
        "faber:channel/listen",
        &[
            Arg::Str("hijack".into()),
            Arg::Str(live_path.to_string_lossy().into_owned()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap_err();
    assert_eq!(live_err.kind(), LeafErrorKind::AddrInUse);
    assert!(live_path.exists());
    assert!(std::os::unix::net::UnixStream::connect(&live_path).is_ok());

    // Stale dead socket IS safely replaced by `listen`.
    let stale_path = dir.path().join("stale.sock");
    {
        let _dead = std::os::unix::net::UnixListener::bind(&stale_path).unwrap();
    }
    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("fresh".into()),
                Arg::Str(stale_path.to_string_lossy().into_owned()),
                Arg::Bool(true),
            ],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn discover_unlinks_only_refused_sockets_and_preserves_files_and_permission_errors() {
    use std::os::unix::fs::PermissionsExt;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-disc-")
        .tempdir_in("/tmp")
        .unwrap();
    let dir_str = dir.path().to_string_lossy().into_owned();

    // 1. Regular file named *.sock must be ignored and preserved.
    let regular = dir.path().join("notes.sock");
    std::fs::write(&regular, b"not-a-socket").unwrap();

    // 2. Stale refused socket must be unlinked.
    let stale = dir.path().join("stale.sock");
    {
        let _dead = std::os::unix::net::UnixListener::bind(&stale).unwrap();
    }

    // 3. Live listener must be discovered.
    let live = dir.path().join("live.sock");
    serve(
        "faber:channel/listen",
        &[
            Arg::Str("live".into()),
            Arg::Str(live.to_string_lossy().into_owned()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();

    let Reply::List(found) = serve("faber:channel/discover", &[Arg::Str(dir_str.clone())])
        .unwrap()
        .unwrap()
    else {
        panic!("expected Reply::List");
    };
    assert_eq!(found.len(), 1);
    assert_eq!(field_str(&found[0], "peer"), Some("live"));
    assert!(!stale.exists());
    assert_eq!(std::fs::read(&regular).unwrap(), b"not-a-socket");

    // 4. Permission-denied socket (non-root) must surface error and NOT be unlinked.
    if faber_channel_wire::sys::current_uid() != 0 {
        let locked = dir.path().join("locked.sock");
        let _locked_listener = std::os::unix::net::UnixListener::bind(&locked).unwrap();
        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o000)).unwrap();

        let err = serve("faber:channel/discover", &[Arg::Str(dir_str)])
            .unwrap()
            .unwrap_err();
        assert_eq!(err.kind(), LeafErrorKind::Permission);
        assert!(
            locked.exists(),
            "permission-denied socket must not be unlinked"
        );

        std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o600)).unwrap();
    }

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn default_peer_forwards_unmatched_scoped_route_and_rejects_unscoped() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-def-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("gw.sock").to_string_lossy().into_owned();
    serve(
        "faber:channel/listen",
        &[
            Arg::Str("gw".into()),
            Arg::Str(sock.clone()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:channel/connect",
        &[Arg::Str("gw".into()), Arg::Str(sock)],
    )
    .unwrap()
    .unwrap();
    serve("faber:channel/set_default_peer", &[Arg::Str("gw".into())])
        .unwrap()
        .unwrap();

    // Unscoped routes must NEVER fall back to default peer.
    assert!(serve_external_fallback("unknown:op", &[]).is_none());
    assert!(crate::has_external_fallback("@acme/math:double"));
    assert!(!crate::has_external_fallback("unknown:op"));

    // Scoped unmatched route forwards transparently to `gw`.
    let rpc = std::thread::spawn(|| {
        serve_external_fallback(
            "@acme/math:double",
            &[Arg::Map(vec![("n".into(), Arg::Int(21))])],
        )
        .unwrap()
        .unwrap()
    });

    let mut answered = false;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !answered && std::time::Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(32)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@acme/math:double")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let n = field_i64(field(&ev, "data").unwrap(), "n").unwrap();
                serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(n * 2)])
                    .unwrap()
                    .unwrap();
                answered = true;
            }
        }
    }
    assert!(answered);
    assert_eq!(rpc.join().unwrap(), Reply::Int(42));

    // Clearing default peer stops forwarding.
    serve("faber:channel/set_default_peer", &[Arg::Str(String::new())])
        .unwrap()
        .unwrap();
    assert!(!crate::has_external_fallback("@acme/math:double"));
    assert!(serve_external_fallback("@acme/math:double", &[]).is_none());

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn unmanaged_listener_replacing_managed_listener_delivers_opens_to_next_events() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();
    let dir = tempfile::Builder::new()
        .prefix("fch-swap-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock1 = dir.path().join("s1.sock").to_string_lossy().into_owned();
    let sock2 = dir.path().join("s2.sock").to_string_lossy().into_owned();

    // Bind `"swap"` as a managed listener first, then replace with an unmanaged listener.
    let managed = [
        Arg::Str("swap".into()),
        Arg::Str(sock1),
        Arg::Bool(true),
        Arg::Bool(true),
    ];
    assert_eq!(
        serve("faber:channel/listen", &managed).unwrap().unwrap(),
        Reply::Bool(true)
    );
    let unmanaged = [
        Arg::Str("swap".into()),
        Arg::Str(sock2.clone()),
        Arg::Bool(true),
        Arg::Bool(false),
    ];
    assert_eq!(
        serve("faber:channel/listen", &unmanaged).unwrap().unwrap(),
        Reply::Bool(true)
    );
    let conn = [Arg::Str("swap".into()), Arg::Str(sock2)];
    assert_eq!(
        serve("faber:channel/connect", &conn).unwrap().unwrap(),
        Reply::Bool(true)
    );
    let open = [
        Arg::Str("swap".into()),
        Arg::Str("@acme/swap:ping".into()),
        Arg::Int(1),
    ];
    serve("faber:channel/open", &open).unwrap().unwrap();

    // Unfiltered `next_events` must receive the unmanaged replacement's `inbound_open`.
    let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(500), Arg::Int(16)])
        .unwrap()
        .unwrap()
    else {
        panic!("expected event list");
    };
    assert!(
        evs.iter()
            .any(|ev| field_str(ev, "kind") == Some("inbound_open")
                && field_str(ev, "listener") == Some("swap")),
        "expected unmanaged replacement's inbound_open in next_events, got {evs:?}"
    );
    crate::channel::reset_handles();
}
