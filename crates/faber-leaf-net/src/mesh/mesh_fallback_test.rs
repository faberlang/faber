#![cfg(unix)]

use crate::{
    Arg, LeafErrorKind, Reply, TEST_LOCK, has_external_fallback, serve, serve_external_fallback,
};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "faber-mesh-fallback-{tag}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn sock(&self, name: &str) -> String {
        self.path.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(std::fs::remove_dir_all(&self.path));
    }
}

fn reset_channel_and_mesh() {
    crate::channel::reset_handles();
    crate::mesh::reset_handles();
}

struct ResetGuard;
impl Drop for ResetGuard {
    fn drop(&mut self) {
        reset_channel_and_mesh();
    }
}

fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key) {
        Some(Reply::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
    match field(reply, key) {
        Some(Reply::Int(v)) => Some(*v),
        _ => None,
    }
}

fn start_node(id: i64, sock: &str, routes: &[&str]) -> i64 {
    let list = routes.iter().map(|s| Arg::Str((*s).to_owned())).collect();
    let Reply::Int(h) = serve(
        "faber:mesh/start_node",
        &[Arg::Int(id), Arg::Str(sock.to_owned()), Arg::List(list)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected node handle");
    };
    h
}

fn link_pair(h_a: i64, id_a: i64, sock_a: &str, h_b: i64, id_b: i64, sock_b: &str) {
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(h_a), Arg::Int(id_b), Arg::Str(sock_b.to_owned())],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:mesh/add_link",
        &[Arg::Int(h_b), Arg::Int(id_a), Arg::Str(sock_a.to_owned())],
    )
    .unwrap()
    .unwrap();
}

fn wait_for_route(handle: i64, target: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let reply = serve("faber:mesh/routes", &[Arg::Int(handle)])
            .unwrap()
            .unwrap();
        if let Some(Reply::List(rows)) = field(&reply, "routes")
            && rows.iter().any(|r| field_str(r, "route") == Some(target))
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    panic!("route {target} did not converge on handle {handle}");
}

#[test]
fn single_node_auto_fallback_and_clear_policy() {
    let _lock = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_channel_and_mesh();
    let _reset = ResetGuard;
    let dir = TempDir::new("single");

    assert!(!has_external_fallback("@acme/math:echo"));
    let n0 = start_node(0, &dir.sock("n0.sock"), &["@acme/math:echo"]);
    assert!(has_external_fallback("@acme/math:echo"));
    assert!(!has_external_fallback("unknown:op"));

    // Local loopback call via transparent fallback.
    let rpc = std::thread::spawn(|| {
        serve_external_fallback("@acme/math:echo", &[Arg::Str("hello".into())])
            .unwrap()
            .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut answered = false;
    while !answered && Instant::now() < deadline {
        let Reply::List(evs) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(n0), Arg::Int(25), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected events");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("request") {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let payload = field(&ev, "payload").unwrap();
                assert_eq!(payload, &Reply::Str("hello".into()));
                serve(
                    "faber:mesh/reply",
                    &[Arg::Int(n0), Arg::Int(in_id), Arg::Str("world".into())],
                )
                .unwrap()
                .unwrap();
                answered = true;
            }
        }
    }
    assert!(answered);
    assert_eq!(rpc.join().unwrap(), Reply::Str("world".into()));

    // Explicit clear disables auto-single fallback even while node 0 runs.
    serve("faber:mesh/set_default_node", &[Arg::Int(0)])
        .unwrap()
        .unwrap();
    assert!(!has_external_fallback("@acme/math:echo"));
    assert!(serve_external_fallback("@acme/math:echo", &[]).is_none());

    // Re-pinning invalid handle fails with Unavailable; valid handle re-enables.
    let bad = serve("faber:mesh/set_default_node", &[Arg::Int(999_999)])
        .unwrap()
        .unwrap_err();
    assert_eq!(bad.kind(), LeafErrorKind::Unavailable);
    serve("faber:mesh/set_default_node", &[Arg::Int(n0)])
        .unwrap()
        .unwrap();
    assert!(has_external_fallback("@acme/math:echo"));

    serve("faber:mesh/stop_node", &[Arg::Int(n0)])
        .unwrap()
        .unwrap();
    assert!(!has_external_fallback("@acme/math:echo"));
}

#[test]
fn multihop_mesh_fallback_roundtrip_and_structured_errors() {
    let _lock = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_channel_and_mesh();
    let _reset = ResetGuard;
    let dir = TempDir::new("multihop");

    let s0 = dir.sock("n0.sock");
    let s1 = dir.sock("n1.sock");
    let s2 = dir.sock("n2.sock");
    let n0 = start_node(0, &s0, &["@acme/edge:local"]);
    let n1 = start_node(1, &s1, &[]);
    let n2 = start_node(
        2,
        &s2,
        &["@acme/math:scale", "@acme/math:hold", "@acme/math:fail"],
    );
    link_pair(n0, 0, &s0, n1, 1, &s1);
    link_pair(n1, 1, &s1, n2, 2, &s2);
    wait_for_route(n0, "@acme/math:scale");

    // Multiple nodes without explicit pin stay ambiguous (fail closed).
    assert!(!has_external_fallback("@acme/math:scale"));
    serve("faber:mesh/set_default_node", &[Arg::Int(n0)])
        .unwrap()
        .unwrap();
    assert!(has_external_fallback("@acme/math:scale"));

    // 1. Lossless nested Arg::Map / Bytes / Float / List roundtrip over 2 hops.
    let rpc = std::thread::spawn(|| {
        serve_external_fallback(
            "@acme/math:scale",
            &[Arg::Map(vec![
                ("factor".into(), Arg::Float(2.5)),
                ("raw".into(), Arg::Bytes(vec![1, 2, 3, 4])),
                ("items".into(), Arg::List(vec![Arg::Int(4), Arg::Int(8)])),
            ])],
        )
        .unwrap()
        .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut served = false;
    while !served && Instant::now() < deadline {
        let Reply::List(evs) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(n2), Arg::Int(25), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected events");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("request")
                && field_str(&ev, "route") == Some("@acme/math:scale")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let payload = field(&ev, "payload").unwrap();
                assert_eq!(field(payload, "factor"), Some(&Reply::Float(2.5)));
                assert_eq!(field(payload, "raw"), Some(&Reply::Bytes(vec![1, 2, 3, 4])));
                serve(
                    "faber:mesh/reply",
                    &[
                        Arg::Int(n2),
                        Arg::Int(in_id),
                        Arg::Map(vec![
                            ("sum".into(), Arg::Int(30)),
                            ("raw".into(), Arg::Bytes(vec![9, 8])),
                        ]),
                    ],
                )
                .unwrap()
                .unwrap();
                served = true;
            }
        }
    }
    assert!(served);
    assert_eq!(
        rpc.join().unwrap(),
        Reply::Map(vec![
            ("sum".into(), Reply::Int(30)),
            ("raw".into(), Reply::Bytes(vec![9, 8])),
        ])
    );

    // 2. Unroutable target produces NotFound with the target route as path.
    let missing = serve_external_fallback("@acme/missing:op", &[])
        .unwrap()
        .unwrap_err();
    assert_eq!(missing.kind(), LeafErrorKind::NotFound);
    assert_eq!(missing.path(), "@acme/missing:op");

    // 3. Remote handler error produces Io with the target route as path.
    let fail_rpc = std::thread::spawn(|| serve_external_fallback("@acme/math:fail", &[]).unwrap());
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let Reply::List(evs) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(n2), Arg::Int(25), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected events");
        };
        if let Some(ev) = evs
            .iter()
            .find(|e| field_str(e, "route") == Some("@acme/math:fail"))
        {
            let in_id = field_i64(ev, "in_id").unwrap();
            serve(
                "faber:mesh/reply_error",
                &[Arg::Int(n2), Arg::Int(in_id), Arg::Str("boom".into())],
            )
            .unwrap()
            .unwrap();
            break;
        }
    }
    let fail_err = fail_rpc.join().unwrap().unwrap_err();
    assert_eq!(fail_err.kind(), LeafErrorKind::Io);
    assert_eq!(fail_err.path(), "@acme/math:fail");

    // 4. Mid-flight link teardown fails caller with ConnectionReset + target path.
    let hold_rpc = std::thread::spawn(|| serve_external_fallback("@acme/math:hold", &[]).unwrap());
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut held = false;
    while !held && Instant::now() < deadline {
        let Reply::List(evs) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(n2), Arg::Int(25), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected events");
        };
        if evs
            .iter()
            .any(|e| field_str(e, "route") == Some("@acme/math:hold"))
        {
            held = true;
        }
    }
    assert!(held);
    serve("faber:mesh/drop_link", &[Arg::Int(n1), Arg::Int(2)])
        .unwrap()
        .unwrap();
    let drop_err = hold_rpc.join().unwrap().unwrap_err();
    assert_eq!(drop_err.kind(), LeafErrorKind::ConnectionReset);
    assert_eq!(drop_err.path(), "@acme/math:hold");

    // 5. Stopping pinned node n0 does NOT silently hijack traffic to surviving nodes.
    serve("faber:mesh/stop_node", &[Arg::Int(n0)])
        .unwrap()
        .unwrap();
    assert!(!has_external_fallback("@acme/math:scale"));
}

#[test]
fn channel_default_peer_takes_precedence_over_active_mesh_node() {
    let _lock = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_channel_and_mesh();
    let _reset = ResetGuard;
    let dir = TempDir::new("precedence");

    let ch_sock = dir.sock("ch.sock");
    serve(
        "faber:channel/listen",
        &[
            Arg::Str("svc".into()),
            Arg::Str(ch_sock.clone()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    serve(
        "faber:channel/connect",
        &[Arg::Str("gw".into()), Arg::Str(ch_sock)],
    )
    .unwrap()
    .unwrap();
    serve("faber:channel/set_default_peer", &[Arg::Str("gw".into())])
        .unwrap()
        .unwrap();

    let n0 = start_node(0, &dir.sock("n0.sock"), &["@acme/both:ping"]);

    // With both active, channel default peer answers first.
    let via_channel = std::thread::spawn(|| {
        serve_external_fallback("@acme/both:ping", &[])
            .unwrap()
            .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut answered = false;
    while !answered && Instant::now() < deadline {
        let Reply::List(evs) = serve("faber:channel/next_events", &[Arg::Int(25), Arg::Int(16)])
            .unwrap()
            .unwrap()
        else {
            panic!("expected events");
        };
        if let Some(ev) = evs
            .iter()
            .find(|e| field_str(e, "kind") == Some("inbound_open"))
        {
            let in_id = field_i64(ev, "in_id").unwrap();
            serve(
                "faber:channel/reply",
                &[Arg::Int(in_id), Arg::Str("from-channel".into())],
            )
            .unwrap()
            .unwrap();
            answered = true;
        }
    }
    assert!(answered);
    assert_eq!(
        via_channel.join().unwrap(),
        Reply::Str("from-channel".into())
    );

    // Clearing channel default peer falls through cleanly to active mesh node.
    serve("faber:channel/set_default_peer", &[Arg::Str(String::new())])
        .unwrap()
        .unwrap();
    assert!(has_external_fallback("@acme/both:ping"));
    let via_mesh = std::thread::spawn(|| {
        serve_external_fallback("@acme/both:ping", &[])
            .unwrap()
            .unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    answered = false;
    while !answered && Instant::now() < deadline {
        let Reply::List(evs) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(n0), Arg::Int(25), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected events");
        };
        if let Some(ev) = evs.iter().find(|e| field_str(e, "kind") == Some("request")) {
            let in_id = field_i64(ev, "in_id").unwrap();
            serve(
                "faber:mesh/reply",
                &[Arg::Int(n0), Arg::Int(in_id), Arg::Str("from-mesh".into())],
            )
            .unwrap()
            .unwrap();
            answered = true;
        }
    }
    assert!(answered);
    assert_eq!(via_mesh.join().unwrap(), Reply::Str("from-mesh".into()));
}

#[test]
fn hosted_fallback_isolation_and_inbound_with_reply_backlog() {
    let _lock = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_channel_and_mesh();
    let _reset = ResetGuard;
    let dir = TempDir::new("hosted");
    let s0 = dir.sock("host.sock");
    let s1 = dir.sock("user.sock");
    let limits = Arg::Map(vec![
        ("per_connection".into(), Arg::Int(3)),
        ("global".into(), Arg::Int(3)),
        ("payload_bytes".into(), Arg::Int(4096)),
    ]);
    let Reply::Int(host) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(21),
            Arg::Str(s0.clone()),
            Arg::Strs(vec!["@fixture/host:call".into()]),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(false),
            limits,
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("host node")
    };
    assert!(!has_external_fallback("@fixture/host:call"));
    assert_eq!(
        serve("faber:mesh/set_default_node", &[Arg::Int(host)])
            .unwrap()
            .unwrap_err()
            .kind(),
        LeafErrorKind::Unavailable
    );
    let user = start_node(22, &s1, &["@fixture/user:call"]);
    assert!(has_external_fallback("@fixture/host:call"));
    serve("faber:mesh/set_default_node", &[Arg::Int(user)])
        .unwrap()
        .unwrap();
    assert_eq!(
        serve("faber:mesh/set_default_node", &[Arg::Int(host)])
            .unwrap()
            .unwrap_err()
            .kind(),
        LeafErrorKind::Unavailable
    );
    assert!(has_external_fallback("@fixture/host:call"));
    link_pair(host, 21, &s0, user, 22, &s1);
    wait_for_route(host, "@fixture/user:call");
    wait_for_route(user, "@fixture/host:call");
    for id in 1..=3 {
        serve(
            "faber:mesh/call_async",
            &[
                Arg::Int(host),
                Arg::Int(id),
                Arg::Str("@fixture/user:call".into()),
                Arg::Str("outbound".into()),
            ],
        )
        .unwrap()
        .unwrap();
    }
    let deadline = Instant::now() + Duration::from_secs(4);
    let mut answered = 0;
    while answered < 3 {
        assert!(Instant::now() < deadline, "outbound requests timed out");
        let Reply::List(events) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(user), Arg::Int(20), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("events")
        };
        for event in events {
            if field_str(&event, "kind") == Some("request") {
                serve(
                    "faber:mesh/reply",
                    &[
                        Arg::Int(user),
                        Arg::Int(field_i64(&event, "in_id").unwrap()),
                        Arg::Bool(true),
                    ],
                )
                .unwrap()
                .unwrap();
                answered += 1;
            }
        }
    }
    while super::dispatch::queued_replies(host) < 3 {
        assert!(Instant::now() < deadline, "reply backlog did not arrive");
        std::thread::sleep(Duration::from_millis(5));
    }
    serve(
        "faber:mesh/call_async",
        &[
            Arg::Int(user),
            Arg::Int(44),
            Arg::Str("@fixture/host:call".into()),
            Arg::Str("inbound".into()),
        ],
    )
    .unwrap()
    .unwrap();
    let inbound = loop {
        assert!(
            Instant::now() < deadline,
            "inbound request refused behind reply backlog"
        );
        let Reply::List(events) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(host), Arg::Int(20), Arg::Int(16), Arg::Bool(true)],
        )
        .unwrap()
        .unwrap() else {
            panic!("events")
        };
        if let Some(event) = events
            .into_iter()
            .find(|event| field_str(event, "kind") == Some("request"))
        {
            break event;
        }
    };
    assert_eq!(
        field(&inbound, "payload"),
        Some(&Reply::Str("inbound".into()))
    );
    assert_eq!(super::dispatch::queued_replies(host), 3);
    serve(
        "faber:mesh/reply",
        &[
            Arg::Int(host),
            Arg::Int(field_i64(&inbound, "in_id").unwrap()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    let response = loop {
        assert!(Instant::now() < deadline, "inbound reply timed out");
        let Reply::List(events) = serve(
            "faber:mesh/next_events",
            &[Arg::Int(user), Arg::Int(20), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("events")
        };
        if let Some(event) = events
            .into_iter()
            .find(|event| field_i64(event, "req_id") == Some(44))
        {
            break event;
        }
    };
    assert_eq!(field(&response, "ok"), Some(&Reply::Bool(true)));
    assert_eq!(super::dispatch::queued_replies(host), 3);
    serve("faber:mesh/stop_node", &[Arg::Int(host)])
        .unwrap()
        .unwrap();
    assert!(has_external_fallback("@fixture/host:call"));
    serve("faber:mesh/stop_node", &[Arg::Int(user)])
        .unwrap()
        .unwrap();
    assert!(!has_external_fallback("@fixture/host:call"));
}
