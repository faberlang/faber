#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};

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
fn control_frame_overtakes_queued_stream_frames_under_backpressure() {
    use super::conn::WireConn;
    use faber_channel_wire::protocol::{FrameDecoder, FrameKind, RawFrame, Value};
    use faber_channel_wire::reactor::Reactor;
    use faber_channel_wire::sys::{set_nonblocking, tune_socket_buffers};
    use std::io::Read;
    use std::os::unix::io::AsRawFd;
    use std::os::unix::net::UnixStream;

    let (writer, mut reader) = UnixStream::pair().unwrap();
    set_nonblocking(writer.as_raw_fd()).unwrap();
    set_nonblocking(reader.as_raw_fd()).unwrap();
    tune_socket_buffers(writer.as_raw_fd(), 4096);
    tune_socket_buffers(reader.as_raw_fd(), 4096);

    let mut reactor = Reactor::new().unwrap();
    let mut conn = WireConn::new(42, writer);

    // Push 16 KiB stream frames until the kernel socket buffer blocks and frames queue in `data_queue`.
    let big = Value::Bytes(vec![0xAB; 16 * 1024]);
    let mut queued_seq = 0u32;
    for seq in 1..=32u32 {
        let frame = RawFrame::with_value(FrameKind::Item, 0, 1, 10, seq, "", &big);
        assert!(conn.queue_stream_frame(&frame, &mut reactor));
        queued_seq = seq;
        if conn.pending_bytes() > 32 * 1024 {
            break;
        }
    }
    assert!(
        conn.pending_bytes() > 0,
        "expected outbound queue to backpressure"
    );

    // Enqueue one more trailing stream frame and then a high-priority Cancel control frame.
    let tail_seq = queued_seq + 1;
    let tail_item = RawFrame::with_value(FrameKind::Item, 0, 1, 10, tail_seq, "", &big);
    assert!(conn.queue_stream_frame(&tail_item, &mut reactor));

    let cancel = RawFrame::with_value(FrameKind::Cancel, 0, 1, 777, 0, "", &Value::Nil);
    assert!(conn.queue_control_frame(&cancel, &mut reactor));

    // Drain reader while flushing writer until every queued frame is received.
    let mut decoder = FrameDecoder::default();
    let mut received = Vec::new();
    let mut buf = [0u8; 8192];
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while std::time::Instant::now() < deadline {
        assert!(conn.flush_nonblocking(&mut reactor));
        loop {
            match reader.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => decoder.push(&buf[..n]),
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(err) => panic!("read failed: {err}"),
            }
        }
        while let Some(frame) = decoder.next_frame().unwrap() {
            received.push(frame);
        }
        if conn.pending_bytes() == 0 && received.len() == usize::try_from(tail_seq + 1).unwrap() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let cancel_pos = received
        .iter()
        .position(|f| f.kind == FrameKind::Cancel && f.conv_id == 777)
        .expect("Cancel frame never arrived");
    let tail_pos = received
        .iter()
        .position(|f| f.kind == FrameKind::Item && f.seq == tail_seq)
        .expect("trailing stream frame never arrived");
    assert!(
        cancel_pos < tail_pos,
        "control Cancel (pos {cancel_pos}) must overtake unsent stream Item (pos {tail_pos})"
    );
}

#[cfg(unix)]
#[test]
fn nonblocking_connect_does_not_stall_reactor_under_saturated_backlog() {
    use super::conn::{NonBlockingConnect, start_nonblocking_connect};
    use std::os::unix::io::FromRawFd;
    use std::os::unix::net::{UnixListener, UnixStream};

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-sat-")
        .tempdir_in("/tmp")
        .unwrap();
    let sat_path = dir.path().join("sat.sock");
    let sat_str = sat_path.to_string_lossy().into_owned();

    // Create a raw listener with backlog = 1 and never call accept() initially.
    let sat_listener = {
        let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0) };
        assert!(fd >= 0);
        let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
        #[allow(clippy::cast_possible_truncation)]
        {
            addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
        }
        for (dst, &src) in addr.sun_path.iter_mut().zip(sat_str.as_bytes().iter()) {
            #[allow(clippy::cast_possible_wrap)]
            {
                *dst = src as libc::c_char;
            }
        }
        let len = std::mem::offset_of!(libc::sockaddr_un, sun_path) + sat_str.len() + 1;
        let rc = unsafe {
            libc::bind(
                fd,
                std::ptr::from_ref(&addr).cast::<libc::sockaddr>(),
                libc::socklen_t::try_from(len).unwrap(),
            )
        };
        assert_eq!(rc, 0, "bind failed: {}", std::io::Error::last_os_error());
        assert_eq!(unsafe { libc::listen(fd, 1) }, 0);
        unsafe { UnixListener::from_raw_fd(fd) }
    };

    // Saturate the accept queue until a non-blocking connect hits BacklogFull, InProgress,
    // or (on macOS/BSD) ConnectionRefused when the listen queue overflows.
    let mut held: Vec<UnixStream> = Vec::new();
    let mut saturated = false;
    for _ in 0..256 {
        match start_nonblocking_connect(&sat_str) {
            Ok(NonBlockingConnect::Connected(s)) => held.push(s),
            Ok(NonBlockingConnect::InProgress(s)) => {
                held.push(s);
                saturated = true;
                break;
            }
            Ok(NonBlockingConnect::BacklogFull) => {
                saturated = true;
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::ConnectionRefused => {
                saturated = true;
                break;
            }
            Err(err) => panic!("unexpected connect error while saturating backlog: {err}"),
        }
    }
    assert!(saturated, "failed to saturate backlog=1 Unix listener");

    // Start an unrelated fast listener on the SAME channel reactor.
    let fast_path = dir.path().join("fast.sock");
    let fast_str = fast_path.to_string_lossy().into_owned();
    serve(
        "faber:channel/listen",
        &[
            Arg::Str("fast".into()),
            Arg::Str(fast_str.clone()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();

    // Issue channel:connect against the saturated socket on a background thread.
    let sat_str_bg = sat_str.clone();
    let sat_connect = std::thread::spawn(move || {
        serve(
            "faber:channel/connect",
            &[Arg::Str("sat".into()), Arg::Str(sat_str_bg)],
        )
        .unwrap()
    });
    std::thread::sleep(std::time::Duration::from_millis(30));

    // Reactor MUST remain responsive and connect + complete an RPC on `fast` immediately!
    let t0 = std::time::Instant::now();
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("fast".into()), Arg::Str(fast_str)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    assert!(
        t0.elapsed() < std::time::Duration::from_millis(500),
        "reactor stalled while saturated connect was pending"
    );

    // Drain the saturated listener so either a pending retry connect completes cleanly
    // (Linux EAGAIN/EINPROGRESS) or a follow-up connect succeeds immediately (macOS ECONNREFUSED).
    sat_listener.set_nonblocking(true).unwrap();
    let drain_deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    while !sat_connect.is_finished() && std::time::Instant::now() < drain_deadline {
        let mut accepted = Vec::new();
        while let Ok((s, _)) = sat_listener.accept() {
            accepted.push(s);
        }
        drop(accepted);
        held.clear();
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    match sat_connect.join().unwrap() {
        Ok(Reply::Bool(true)) => {}
        Err(err) if err.kind() == LeafErrorKind::ConnectionRefused => {
            // macOS fails saturated AF_UNIX connect fast with ECONNREFUSED; draining must recover.
            while let Ok((s, _)) = sat_listener.accept() {
                drop(s);
            }
            held.clear();
            assert_eq!(
                serve(
                    "faber:channel/connect",
                    &[Arg::Str("sat".into()), Arg::Str(sat_str)],
                )
                .unwrap()
                .unwrap(),
                Reply::Bool(true)
            );
        }
        other => panic!("unexpected saturated connect outcome: {other:?}"),
    }

    drop(sat_listener);
    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn sustained_peer_stream_is_bounded_and_does_not_starve_other_peers() {
    use faber_channel_wire::protocol::{FrameKind, RawFrame, Value, encode_raw_frame};
    use std::io::Write;
    use std::os::unix::net::UnixStream;

    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-fair-")
        .tempdir_in("/tmp")
        .unwrap();
    let flood_sock = dir.path().join("flood.sock");
    let rpc_sock = dir.path().join("rpc.sock");

    serve(
        "faber:channel/listen",
        &[
            Arg::Str("flood".into()),
            Arg::Str(flood_sock.to_string_lossy().into_owned()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:channel/listen",
        &[
            Arg::Str("rpc".into()),
            Arg::Str(rpc_sock.to_string_lossy().into_owned()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:channel/connect",
        &[
            Arg::Str("rpc".into()),
            Arg::Str(rpc_sock.to_string_lossy().into_owned()),
        ],
    )
    .unwrap()
    .unwrap();

    // Raw peer continuously blasting 64 * 16 KiB (1 MiB) frames at `flood`.
    let flood_writer = std::thread::spawn(move || {
        let mut s = UnixStream::connect(&flood_sock).unwrap();
        let mut wire = Vec::new();
        let open = RawFrame::with_value(FrameKind::Open, 0, 1, 1, 0, "@test/flood:in", &Value::Nil);
        encode_raw_frame(&open, &mut wire).unwrap();
        let chunk = Value::Bytes(vec![0x5A; 16 * 1024]);
        for seq in 1..=64u32 {
            let send = RawFrame::with_value(FrameKind::Send, 0, 1, 1, seq, "", &chunk);
            encode_raw_frame(&send, &mut wire).unwrap();
        }
        s.write_all(&wire).unwrap();
        s
    });

    // Simultaneously issue an RPC on `rpc` and verify both complete cleanly.
    let rpc_call = std::thread::spawn(|| {
        serve(
            "faber:channel/call",
            &[
                Arg::Str("rpc".into()),
                Arg::Str("@test/rpc:ping".into()),
                Arg::Str("ok".into()),
            ],
        )
        .unwrap()
        .unwrap()
    });

    let mut rpc_replied = false;
    let mut flood_chunks = 0usize;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while (!rpc_replied || flood_chunks < 64) && std::time::Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(64)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected list");
        };
        for ev in evs {
            match field_str(&ev, "kind") {
                Some("inbound_open") if field_str(&ev, "route") == Some("@test/rpc:ping") => {
                    let in_id = field_i64(&ev, "in_id").unwrap();
                    serve(
                        "faber:channel/reply",
                        &[Arg::Int(in_id), Arg::Str("pong".into())],
                    )
                    .unwrap()
                    .unwrap();
                    rpc_replied = true;
                }
                Some("inbound_send") if field_str(&ev, "listener") == Some("flood") => {
                    flood_chunks += 1;
                }
                _ => {}
            }
        }
    }

    assert!(rpc_replied, "rpc was starved by sustained peer stream");
    assert_eq!(rpc_call.join().unwrap(), Reply::Str("pong".into()));
    assert_eq!(flood_chunks, 64, "all sustained frames must decode intact");
    drop(flood_writer.join().unwrap());

    crate::channel::reset_handles();
}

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

    // Wait for server-side inbound_open.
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

    // Push 20 * 96 KiB (~1.92 MiB) without draining client events -> exceeds 1 MiB credit window.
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
    assert!(accepted > 0, "expected initial chunks within credit window");
    assert!(
        shed > 0,
        "expected backpressure shedding past credit window"
    );

    serve("faber:channel/finish", &[Arg::Int(in_id)])
        .unwrap()
        .unwrap();

    // Drain client events and verify exact lagged notice arrives ahead of `done`.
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
    assert!(saw_done, "stream never finished");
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

    // Issue a pending RPC that will never get a reply before the server crashes.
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

    // Drop the server connection and listener (simulating abrupt crash).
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
    assert!(saw_disconnect, "expected peer_disconnected event");

    // Re-bind via `channel:listen` (auto-replacing stale socket) and reconnect cleanly.
    assert_eq!(
        serve(
            "faber:channel/listen",
            &[
                Arg::Str("flaky".into()),
                Arg::Str(sock_str.clone()),
                Arg::Bool(true)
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
