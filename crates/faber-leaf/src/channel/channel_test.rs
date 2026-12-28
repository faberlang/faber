#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};

#[cfg(unix)]
fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

#[cfg(unix)]
fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key)? {
        Reply::Str(s) => Some(s.as_str()),
        _ => None,
    }
}

#[cfg(unix)]
fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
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
