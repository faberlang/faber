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
        Reply::Int(n) => Some(*n),
        _ => None,
    }
}

#[cfg(unix)]
fn drain_until_exits(expected_exits: usize) -> (Vec<Reply>, usize) {
    let mut all = Vec::new();
    let mut exits = 0;
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    while exits < expected_exits && std::time::Instant::now() < deadline {
        let Reply::List(batch) = serve(
            "faber:process/pool_next_events",
            &[Arg::Int(100), Arg::Int(256)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected Reply::List from pool_next_events");
        };
        for ev in batch {
            if field_str(&ev, "stream") == Some("exit") {
                exits += 1;
            }
            all.push(ev);
        }
    }
    (all, exits)
}

#[cfg(unix)]
#[test]
fn pool_bidirectional_stdin_replay_and_tombstone_ack() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::process_pool::reset_pool();

    let spawned = serve(
        "faber:process/pool_spawn",
        &[
            Arg::Str("cat-1".into()),
            Arg::Str("v1".into()),
            Arg::Strs(vec!["/bin/cat".into()]),
        ],
    )
    .unwrap()
    .unwrap();
    assert_eq!(field_str(&spawned, "id"), Some("cat-1"));
    assert_eq!(field_str(&spawned, "state"), Some("running"));

    serve(
        "faber:process/pool_send",
        &[Arg::Str("cat-1".into()), Arg::Str("hello ".into())],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:process/pool_send",
        &[Arg::Str("cat-1".into()), Arg::Str("pool\n".into())],
    )
    .unwrap()
    .unwrap();
    serve("faber:process/pool_eof", &[Arg::Str("cat-1".into())])
        .unwrap()
        .unwrap();

    let (events, exits) = drain_until_exits(1);
    assert_eq!(exits, 1);

    let mut combined = Vec::new();
    let mut exit_code = -1;
    for ev in &events {
        match field_str(ev, "stream") {
            Some("stdout") => {
                if let Some(Reply::Bytes(b)) = field(ev, "data") {
                    combined.extend_from_slice(b);
                }
            }
            Some("exit") => {
                exit_code = field_i64(ev, "exit_code").unwrap_or(-1);
            }
            _ => {}
        }
    }
    assert_eq!(combined, b"hello pool\n");
    assert_eq!(exit_code, 0);

    // Ring-buffer replay recovers all chunks after seq 0.
    let Reply::List(replayed) = serve(
        "faber:process/pool_replay",
        &[Arg::Str("cat-1".into()), Arg::Int(0)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected Reply::List from pool_replay");
    };
    let mut replay_bytes = Vec::new();
    for chunk in replayed {
        if let Some(Reply::Bytes(b)) = field(&chunk, "data") {
            replay_bytes.extend_from_slice(b);
        }
    }
    assert_eq!(replay_bytes, b"hello pool\n");

    let acked = serve("faber:process/pool_ack", &[Arg::Str("cat-1".into())])
        .unwrap()
        .unwrap();
    assert_eq!(acked, Reply::Int(0));

    let Reply::List(remaining) = serve("faber:process/pool_list", &[]).unwrap().unwrap() else {
        panic!("expected list");
    };
    assert_eq!(remaining, []);
}

#[cfg(unix)]
#[test]
fn pool_fanout_50_mixed_processes() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::process_pool::reset_pool();

    let count = 50usize;
    for i in 0..count {
        let id = format!("w-{i}");
        let script = if i % 5 == 0 {
            "printf err >&2; exit 42"
        } else {
            "printf ok"
        };
        serve(
            "faber:process/pool_spawn",
            &[
                Arg::Str(id),
                Arg::Str("h".into()),
                Arg::Strs(vec!["/bin/sh".into(), "-c".into(), script.into()]),
            ],
        )
        .unwrap()
        .unwrap();
    }

    let (events, exits) = drain_until_exits(count);
    assert_eq!(exits, count);

    let mut exit_42 = 0usize;
    let mut exit_0 = 0usize;
    for ev in &events {
        if field_str(ev, "stream") == Some("exit") {
            match field_i64(ev, "exit_code") {
                Some(42) => exit_42 += 1,
                Some(0) => exit_0 += 1,
                other => panic!("unexpected exit_code: {other:?}"),
            }
        }
    }
    assert_eq!(exit_42, 10);
    assert_eq!(exit_0, 40);

    for i in 0..count {
        let id = format!("w-{i}");
        serve("faber:process/pool_ack", &[Arg::Str(id)])
            .unwrap()
            .unwrap();
    }
}

#[cfg(unix)]
#[test]
fn pool_cancel_kills_term_ignoring_grandchild_process_group() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::process_pool::reset_pool();

    let spawned = serve(
        "faber:process/pool_spawn",
        &[
            Arg::Str("tree-1".into()),
            Arg::Str("t".into()),
            Arg::Strs(vec![
                "/bin/sh".into(),
                "-c".into(),
                "trap '' TERM; (trap '' TERM; sleep 60) & printf R; wait".into(),
            ]),
        ],
    )
    .unwrap()
    .unwrap();
    let pid = field_i64(&spawned, "pid").unwrap();
    let pgid = field_i64(&spawned, "pgid").unwrap();
    assert_eq!(
        serve("faber:process/pid_alive", &[Arg::Int(pid)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        serve("faber:process/pgid_alive", &[Arg::Int(pgid)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );

    // Wait for readiness byte so the grandchild is spawned before cancel.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    let mut saw_ready = false;
    while !saw_ready && std::time::Instant::now() < deadline {
        let Reply::List(batch) = serve(
            "faber:process/pool_next_events",
            &[Arg::Int(100), Arg::Int(64)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected list");
        };
        for ev in batch {
            if field_str(&ev, "stream") == Some("stdout") {
                saw_ready = true;
            }
        }
    }
    assert!(saw_ready, "child never signalled readiness");

    serve(
        "faber:process/pool_cancel",
        &[Arg::Str("tree-1".into()), Arg::Int(100)],
    )
    .unwrap()
    .unwrap();

    let (events, exits) = drain_until_exits(1);
    assert_eq!(exits, 1);
    let sig = events
        .iter()
        .find(|ev| field_str(ev, "stream") == Some("exit"))
        .and_then(|ev| field_i64(ev, "signal"))
        .unwrap_or(0);
    assert_eq!(sig, i64::from(libc::SIGKILL));

    assert_eq!(
        serve("faber:process/pid_alive", &[Arg::Int(pid)])
            .unwrap()
            .unwrap(),
        Reply::Bool(false)
    );
    // Wait briefly for init/launchd to reap the SIGKILLed orphaned grandchild in `-pgid`.
    let pgid_deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while serve("faber:process/pgid_alive", &[Arg::Int(pgid)])
        .unwrap()
        .unwrap()
        == Reply::Bool(true)
        && std::time::Instant::now() < pgid_deadline
    {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    assert_eq!(
        serve("faber:process/pgid_alive", &[Arg::Int(pgid)])
            .unwrap()
            .unwrap(),
        Reply::Bool(false)
    );

    serve("faber:process/pool_ack", &[Arg::Str("tree-1".into())])
        .unwrap()
        .unwrap();
    assert!(matches!(
        serve("faber:machine/rss_bytes", &[]).unwrap().unwrap(),
        Reply::Int(v) if v > 0
    ));
}
