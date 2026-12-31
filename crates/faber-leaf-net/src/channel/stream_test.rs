#[cfg(unix)]
use super::tests::{field, field_i64, field_str};
#[cfg(unix)]
use super::{StreamEvent, open_external_stream};
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};

#[cfg(unix)]
fn poll_events(timeout_ms: i64) -> Vec<Reply> {
    match serve("faber:channel/next_events", &[Arg::Int(timeout_ms)])
        .unwrap()
        .unwrap()
    {
        Reply::List(items) => items,
        other => panic!("expected event list, got {other:?}"),
    }
}

#[cfg(unix)]
#[test]
fn channel_stream_bidirectional_send_finish_recv_and_error_roundtrip() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-stream-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock_str = dir.path().join("svc.sock").to_string_lossy().into_owned();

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
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("svc".into()), Arg::Str(sock_str)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    serve("faber:channel/set_default_peer", &[Arg::Str("svc".into())])
        .unwrap()
        .unwrap();

    // 1. Bidirectional stream: opener + 2 sends + finish_send -> server pushes 3 items + finish.
    let stream = open_external_stream("@acme/stream:echo", &[Arg::Str("seed".into())])
        .expect("default peer set")
        .expect("open stream");
    assert_eq!(stream.target_route(), "@acme/stream:echo");
    stream.send(&Arg::Str("alpha".into())).unwrap();
    stream.send(&Arg::Str("beta".into())).unwrap();
    stream.finish_send().unwrap();

    let mut seen = Vec::new();
    let mut in_id = 0i64;
    let mut got_done = false;
    while !got_done {
        for ev in poll_events(1000) {
            match field_str(&ev, "kind") {
                Some("inbound_open") => {
                    in_id = field_i64(&ev, "in_id").unwrap();
                    assert_eq!(field_str(&ev, "route"), Some("@acme/stream:echo"));
                    if let Some(Reply::Str(s)) = field(&ev, "data") {
                        seen.push(format!("open:{s}"));
                    }
                }
                Some("inbound_send") => {
                    assert_eq!(field_i64(&ev, "in_id"), Some(in_id));
                    if let Some(Reply::Str(s)) = field(&ev, "data") {
                        seen.push(format!("send:{s}"));
                    }
                }
                Some("inbound_done") => {
                    assert_eq!(field_i64(&ev, "in_id"), Some(in_id));
                    got_done = true;
                }
                other => panic!("unexpected server event {other:?}"),
            }
        }
    }
    assert_eq!(seen, vec!["open:seed", "send:alpha", "send:beta"]);

    for item in &seen {
        assert_eq!(
            serve(
                "faber:channel/push_item",
                &[Arg::Int(in_id), Arg::Str(item.clone())],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }
    serve("faber:channel/finish", &[Arg::Int(in_id)])
        .unwrap()
        .unwrap();

    // Events routed directly to `ChannelStream` must never leak into `channel.next_events`.
    assert!(poll_events(20).is_empty());

    assert_eq!(
        stream.recv(),
        StreamEvent::Item(Reply::Str("open:seed".into()))
    );
    assert_eq!(
        stream.recv(),
        StreamEvent::Item(Reply::Str("send:alpha".into()))
    );
    assert_eq!(
        stream.recv(),
        StreamEvent::Item(Reply::Str("send:beta".into()))
    );
    assert_eq!(stream.recv(), StreamEvent::Done);
    assert_eq!(stream.recv(), StreamEvent::Done);

    // 2. Remote error propagation into `StreamEvent::Error`.
    let err_stream = open_external_stream("@acme/stream:fail", &[Arg::Int(7)])
        .unwrap()
        .unwrap();
    let open_evs = poll_events(1000);
    let err_in_id = field_i64(&open_evs[0], "in_id").unwrap();
    serve(
        "faber:channel/reply_error",
        &[Arg::Int(err_in_id), Arg::Str("boom".into())],
    )
    .unwrap()
    .unwrap();
    assert_eq!(err_stream.recv(), StreamEvent::Error("boom".into()));

    // 3. Explicit client close notifies server with `inbound_cancel`.
    let cancel_stream = open_external_stream("@acme/stream:cancel", &[Arg::Int(9)])
        .unwrap()
        .unwrap();
    let cancel_open = poll_events(1000);
    let cancel_in_id = field_i64(&cancel_open[0], "in_id").unwrap();
    cancel_stream.close();
    let cancel_evs = poll_events(1000);
    assert_eq!(field_str(&cancel_evs[0], "kind"), Some("inbound_cancel"));
    assert_eq!(field_i64(&cancel_evs[0], "in_id"), Some(cancel_in_id));

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn push_item_non_shedding_retains_on_backpressure_and_completes_after_window_update() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-noshed-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock_str = dir.path().join("svc.sock").to_string_lossy().into_owned();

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
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("svc".into()), Arg::Str(sock_str)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    serve("faber:channel/set_default_peer", &[Arg::Str("svc".into())])
        .unwrap()
        .unwrap();

    let stream = open_external_stream("@acme/stream:big", &[Arg::Int(24)])
        .expect("default peer set")
        .expect("open stream");

    let open_evs = poll_events(1000);
    let in_id = field_i64(&open_evs[0], "in_id").unwrap();

    // 24 x 64 KiB = 1.5 MiB exceeds the 1 MiB initial credit window.
    let pad = "a".repeat(64 * 1024);
    let items: Vec<String> = (0..24).map(|i| format!("{i}:{pad}")).collect();

    let mut next_idx = 0usize;
    while next_idx < items.len() {
        let Reply::Bool(sent) = serve(
            "faber:channel/push_item",
            &[
                Arg::Int(in_id),
                Arg::Str(items[next_idx].clone()),
                Arg::Bool(false),
            ],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected bool from push_item");
        };
        if !sent {
            break;
        }
        next_idx += 1;
    }
    assert!(next_idx > 0, "expected initial window to accept items");
    assert!(
        next_idx < items.len(),
        "expected backpressure before sending all {} items",
        items.len()
    );

    // Drain accepted items in a client thread while server retries retained items on credit refill.
    let remaining: Vec<String> = items[next_idx..].to_vec();
    let producer = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut idx = 0usize;
        while idx < remaining.len() && std::time::Instant::now() < deadline {
            let Reply::Bool(sent) = serve(
                "faber:channel/push_item",
                &[
                    Arg::Int(in_id),
                    Arg::Str(remaining[idx].clone()),
                    Arg::Bool(false),
                ],
            )
            .unwrap()
            .unwrap() else {
                panic!("expected bool from push_item");
            };
            if sent {
                idx += 1;
            } else {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        assert_eq!(idx, remaining.len(), "timed out flushing retained items");
        serve("faber:channel/finish", &[Arg::Int(in_id)])
            .unwrap()
            .unwrap();
    });

    let mut received = Vec::new();
    loop {
        match stream.recv() {
            StreamEvent::Item(Reply::Str(s)) => received.push(s),
            StreamEvent::Item(other) => panic!("unexpected non-string or lagged item: {other:?}"),
            StreamEvent::Done => break,
            StreamEvent::Error(err) => panic!("unexpected stream error: {err}"),
        }
    }
    producer.join().unwrap();
    assert_eq!(received.len(), items.len());
    for (idx, got) in received.iter().enumerate() {
        assert_eq!(got, &items[idx], "mismatch at item {idx}");
    }

    crate::channel::reset_handles();
}

#[cfg(unix)]
#[test]
fn push_item_non_shedding_small_then_oversized_item_completes() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::channel::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fch-oversized-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock_str = dir.path().join("svc.sock").to_string_lossy().into_owned();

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
    assert_eq!(
        serve(
            "faber:channel/connect",
            &[Arg::Str("svc".into()), Arg::Str(sock_str)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    serve("faber:channel/set_default_peer", &[Arg::Str("svc".into())])
        .unwrap()
        .unwrap();

    let stream = open_external_stream("@acme/stream:oversized", &[Arg::Nil])
        .expect("default peer set")
        .expect("open stream");

    let open_evs = poll_events(1000);
    let in_id = field_i64(&open_evs[0], "in_id").unwrap();

    // Small item (< WINDOW_UPDATE_THRESHOLD) followed by a >1 MiB oversized item, then a second
    // small -> oversized -> tail sequence to verify credit recovery across multiple oversized frames.
    let big_one = format!("big1:{}", "x".repeat(1280 * 1024));
    let big_two = format!("big2:{}", "y".repeat(1280 * 1024));
    let expected = vec![
        "small-head".to_owned(),
        big_one,
        "small-mid".to_owned(),
        big_two,
        "small-tail".to_owned(),
    ];

    let to_send = expected.clone();
    let producer = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        let mut idx = 0usize;
        while idx < to_send.len() && std::time::Instant::now() < deadline {
            let Reply::Bool(sent) = serve(
                "faber:channel/push_item",
                &[
                    Arg::Int(in_id),
                    Arg::Str(to_send[idx].clone()),
                    Arg::Bool(false),
                ],
            )
            .unwrap()
            .unwrap() else {
                panic!("expected bool from push_item");
            };
            if sent {
                idx += 1;
            } else {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        assert_eq!(idx, to_send.len(), "timed out flushing oversized stream");
        serve("faber:channel/finish", &[Arg::Int(in_id)])
            .unwrap()
            .unwrap();
    });

    let mut received = Vec::new();
    loop {
        match stream.recv() {
            StreamEvent::Item(Reply::Str(s)) => received.push(s),
            StreamEvent::Item(other) => panic!("unexpected item: {other:?}"),
            StreamEvent::Done => break,
            StreamEvent::Error(err) => panic!("unexpected stream error: {err}"),
        }
    }
    producer.join().unwrap();
    assert_eq!(received.len(), expected.len());
    for (idx, got) in received.iter().enumerate() {
        assert_eq!(got, &expected[idx], "mismatch at item {idx}");
    }

    crate::channel::reset_handles();
}
