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
