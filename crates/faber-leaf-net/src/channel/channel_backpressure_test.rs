#[cfg(unix)]
use super::tests::{field_i64, field_str};
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};

#[cfg(unix)]
#[test]
fn control_frame_overtakes_queued_stream_frames_under_backpressure() {
    use super::conn::{TransportStream, WireConn};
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
    let mut conn = WireConn::new(42, TransportStream::Unix(writer));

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
    assert!(conn.pending_bytes() > 0, "expected outbound backpressure");

    // Enqueue one more trailing stream frame and then a high-priority Cancel control frame.
    let tail_seq = queued_seq + 1;
    let tail_item = RawFrame::with_value(FrameKind::Item, 0, 1, 10, tail_seq, "", &big);
    assert!(conn.queue_stream_frame(&tail_item, &mut reactor));

    let cancel = RawFrame::with_value(FrameKind::Cancel, 0, 1, 777, 0, "", &Value::Nil);
    assert!(conn.queue_control_frame(&cancel, &mut reactor));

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
fn finish_preserves_item_before_done_order_under_socket_backpressure() {
    use super::conn::{TransportStream, WireConn};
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
    let mut conn = WireConn::new(43, TransportStream::Unix(writer));

    // Fill kernel buffer so stream items for conv 10 queue in `data_queue`.
    let big = Value::Bytes(vec![0x55; 16 * 1024]);
    let mut last_item_seq = 0u32;
    for seq in 1..=32u32 {
        let frame = RawFrame::with_value(FrameKind::Item, 0, 1, 10, seq, "", &big);
        assert!(conn.queue_stream_frame(&frame, &mut reactor));
        last_item_seq = seq;
        if conn.pending_bytes() > 32 * 1024 {
            break;
        }
    }
    assert!(conn.pending_bytes() > 0);

    // Queue one final accepted Item followed by stream-ordered Done on the SAME conv 10.
    let final_seq = last_item_seq + 1;
    let final_item = RawFrame::with_value(FrameKind::Item, 0, 1, 10, final_seq, "", &big);
    assert!(conn.queue_stream_frame(&final_item, &mut reactor));

    let done = RawFrame::with_value(FrameKind::Done, 0, 1, 10, final_seq + 1, "", &Value::Nil);
    assert!(conn.queue_ordered_control_frame(10, &done, &mut reactor));

    // Meanwhile an unrelated stream's Ping still overtakes conv 10's queued items.
    let ping = RawFrame::with_value(FrameKind::Ping, 0, 1, 99, 0, "", &Value::Nil);
    assert!(conn.queue_control_frame(&ping, &mut reactor));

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
        if conn.pending_bytes() == 0 && received.len() == usize::try_from(final_seq + 2).unwrap() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(1));
    }

    let final_item_pos = received
        .iter()
        .position(|f| f.kind == FrameKind::Item && f.conv_id == 10 && f.seq == final_seq)
        .expect("final accepted Item never arrived");
    let done_pos = received
        .iter()
        .position(|f| f.kind == FrameKind::Done && f.conv_id == 10)
        .expect("Done frame never arrived");
    let ping_pos = received
        .iter()
        .position(|f| f.kind == FrameKind::Ping && f.conv_id == 99)
        .expect("Ping frame never arrived");

    assert!(
        final_item_pos < done_pos,
        "accepted Item (pos {final_item_pos}) must arrive BEFORE Done (pos {done_pos})"
    );
    assert!(
        ping_pos < final_item_pos,
        "unrelated control Ping (pos {ping_pos}) should still overtake queued data"
    );
}

#[cfg(unix)]
#[test]
fn nonblocking_connect_does_not_stall_reactor_under_saturated_backlog() {
    use super::conn::{NonBlockingConnect, TransportStream, start_nonblocking_connect};
    use std::os::unix::io::FromRawFd;
    use std::os::unix::net::UnixListener;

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

    let mut held: Vec<TransportStream> = Vec::new();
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

    let sat_str_bg = sat_str.clone();
    let sat_connect = std::thread::spawn(move || {
        serve(
            "faber:channel/connect",
            &[Arg::Str("sat".into()), Arg::Str(sat_str_bg)],
        )
        .unwrap()
    });
    std::thread::sleep(std::time::Duration::from_millis(30));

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
fn inbox_prefix_drain_preserves_tail_and_grants_credit_once() {
    use super::types::EventInbox;
    use faber_channel_wire::Value;
    let mut q = EventInbox::default();
    for id in 0..8193 {
        q.push(Value::Int(id), (id % 2 == 0).then_some((id, 8)));
    }
    assert_eq!(q.pop_batch(0), (vec![Value::Int(0)], vec![(0, 8)]));
    for first in (1..8193).step_by(16) {
        let (events, credits) = q.pop_batch(16);
        assert_eq!(
            events,
            (first..first + 16).map(Value::Int).collect::<Vec<_>>()
        );
        assert_eq!(
            credits,
            (first + 1..first + 16)
                .step_by(2)
                .map(|id| (id, 8))
                .collect::<Vec<_>>()
        );
    }
    assert_eq!(q.pop_batch(16), (vec![], vec![]));
}

#[cfg(unix)]
#[test]
fn inbox_managed_opens_stay_queued_until_released() {
    use super::types::EventInbox;
    use faber_channel_wire::Value;
    let mut q = EventInbox::default();
    let open = Value::Map(vec![
        ("kind".into(), Value::Str("inbound_open".into())),
        ("listener".into(), Value::Str("svc".into())),
    ]);
    q.push(open.clone(), Some((11, 2)));
    q.push(Value::Int(1), None);
    q.push(open.clone(), Some((12, 3)));
    q.push(Value::Int(2), Some((13, 4)));
    q.set_managed_listener("svc".into(), true);
    assert_eq!(q.pop_batch(1), (vec![Value::Int(1)], vec![]));
    assert_eq!(
        q.pop_listener_batch("svc", 1),
        (vec![open.clone()], vec![(11, 2)])
    );
    q.set_managed_listener("svc".into(), false);
    assert_eq!(
        q.pop_batch(usize::MAX),
        (vec![open, Value::Int(2)], vec![(12, 3), (13, 4)])
    );
}

#[cfg(unix)]
#[test]
fn inbox_reset_and_listener_reuse_advance_wait_identity() {
    use super::types::EventInbox;
    use crate::readiness::WakeBatch;

    let mut inbox = EventInbox::default();
    let first = inbox.bind_listener_identity("reused");
    inbox.register_listener_identity("reused");
    assert!(std::sync::Arc::ptr_eq(
        inbox.listener_identities.get("reused").unwrap(),
        &first
    ));
    let generation = inbox.generation;
    let mut wakes = WakeBatch::new();
    inbox.clear_with_wakes(&mut wakes);
    wakes.flush();
    assert_ne!(inbox.generation, generation);
    assert!(!inbox.listener_identities.contains_key("reused"));
    assert!(!first.load(std::sync::atomic::Ordering::Acquire));
    let replacement = inbox.bind_listener_identity("reused");
    inbox.register_listener_identity("reused");
    assert!(!std::sync::Arc::ptr_eq(&replacement, &first));
}
