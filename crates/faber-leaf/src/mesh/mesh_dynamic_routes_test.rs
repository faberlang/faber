//! Unit tests for dynamic post-startup mesh route registration and withdrawal
//! (`mesh:add_route` / `mesh:remove_route`) with live OSPF-lite propagation.

#[cfg(unix)]
use super::tests::{field_i64, field_str};
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve, serve_external_fallback};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
fn wait_for_route(handle: i64, route: &str, want_present: bool, timeout_ms: u64) -> bool {
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    while Instant::now() < deadline {
        if let Some(Ok(Reply::Map(rows))) = serve("mesh:routes", &[Arg::Int(handle)])
            && let Some((_, Reply::List(entries))) = rows.iter().find(|(k, _)| k == "routes")
        {
            let present = entries
                .iter()
                .any(|entry| field_str(entry, "route") == Some(route));
            if present == want_present {
                return true;
            }
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    false
}

#[cfg(unix)]
#[test]
fn dynamic_add_and_remove_route_converges_across_multihop_mesh() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::reset_handles();

    let dir = std::env::temp_dir().join(format!(
        "faber-mesh-dyn-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let s0 = dir.join("n0.sock").to_string_lossy().into_owned();
    let s1 = dir.join("n1.sock").to_string_lossy().into_owned();
    let s2 = dir.join("n2.sock").to_string_lossy().into_owned();

    // Start 3 nodes with zero initial routes (explicit opt-in posture).
    let h0 = match serve(
        "mesh:start_node",
        &[Arg::Int(0), Arg::Str(s0.clone()), Arg::Strs(Vec::new())],
    )
    .unwrap()
    .unwrap()
    {
        Reply::Int(id) => id,
        other => panic!("unexpected start_node reply: {other:?}"),
    };
    let h1 = match serve(
        "mesh:start_node",
        &[Arg::Int(1), Arg::Str(s1.clone()), Arg::Strs(Vec::new())],
    )
    .unwrap()
    .unwrap()
    {
        Reply::Int(id) => id,
        other => panic!("unexpected start_node reply: {other:?}"),
    };
    let h2 = match serve(
        "mesh:start_node",
        &[Arg::Int(2), Arg::Str(s2.clone()), Arg::Strs(Vec::new())],
    )
    .unwrap()
    .unwrap()
    {
        Reply::Int(id) => id,
        other => panic!("unexpected start_node reply: {other:?}"),
    };

    // Wire chain n0 <-> n1 <-> n2.
    for (h, peer, sock) in [
        (h0, 1, s1.as_str()),
        (h1, 0, s0.as_str()),
        (h1, 2, s2.as_str()),
        (h2, 1, s1.as_str()),
    ] {
        assert_eq!(
            serve(
                "mesh:add_link",
                &[Arg::Int(h), Arg::Int(peer), Arg::Str(sock.to_owned())],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
    }

    let route = "@acme/math:double";
    assert_eq!(
        serve("mesh:set_default_node", &[Arg::Int(h0)])
            .unwrap()
            .unwrap(),
        Reply::Unit
    );

    // Before add_route, transparent fallback fails with NotFound (`no_route`).
    let err = serve_external_fallback(route, &[Arg::Int(21)])
        .unwrap()
        .unwrap_err();
    assert_eq!(err.kind(), LeafErrorKind::NotFound);

    // Dynamically advertise `route` on n2; idempotent second call returns false.
    assert_eq!(
        serve(
            "mesh:add_route",
            &[Arg::Int(h2), Arg::Str(route.to_owned())]
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        serve(
            "mesh:add_route",
            &[Arg::Int(h2), Arg::Str(route.to_owned())]
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(false)
    );
    assert!(
        wait_for_route(h0, route, true, 3000),
        "n0 did not learn dynamically added 2-hop route via OSPF-lite"
    );

    // Execute a live 2-hop call from n0 through n1 to n2.
    let worker = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Some(Ok(Reply::List(evs))) = serve(
                "mesh:next_events",
                &[Arg::Int(h2), Arg::Int(50), Arg::Int(16)],
            ) {
                for ev in evs {
                    if field_str(&ev, "kind") == Some("request")
                        && field_str(&ev, "route") == Some(route)
                    {
                        let in_id = field_i64(&ev, "in_id").unwrap();
                        let val = match super::tests::field(&ev, "payload") {
                            Some(Reply::Int(n)) => *n,
                            other => panic!("unexpected payload: {other:?}"),
                        };
                        serve(
                            "mesh:reply",
                            &[Arg::Int(h2), Arg::Int(in_id), Arg::Int(val * 2)],
                        )
                        .unwrap()
                        .unwrap();
                        return;
                    }
                }
            }
        }
        panic!("worker timed out waiting for dynamic-route request");
    });

    let reply = serve_external_fallback(route, &[Arg::Int(21)])
        .unwrap()
        .unwrap();
    assert_eq!(reply, Reply::Int(42));
    worker.join().unwrap();

    // Withdraw `route` dynamically on n2; n0 must observe withdrawal and fail with NotFound.
    assert_eq!(
        serve(
            "mesh:remove_route",
            &[Arg::Int(h2), Arg::Str(route.to_owned())],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );
    assert_eq!(
        serve(
            "mesh:remove_route",
            &[Arg::Int(h2), Arg::Str(route.to_owned())],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(false)
    );
    assert!(
        wait_for_route(h0, route, false, 3000),
        "n0 did not withdraw dynamically removed route via OSPF-lite"
    );
    let after_withdraw = serve_external_fallback(route, &[Arg::Int(21)])
        .unwrap()
        .unwrap_err();
    assert_eq!(after_withdraw.kind(), LeafErrorKind::NotFound);

    // Reject empty routes with InvalidArgument.
    let bad = serve(
        "mesh:add_route",
        &[Arg::Int(h2), Arg::Str("   ".to_owned())],
    )
    .unwrap()
    .unwrap_err();
    assert_eq!(bad.kind(), LeafErrorKind::InvalidArgument);

    super::reset_handles();
    drop(std::fs::remove_dir_all(&dir));
}

#[cfg(unix)]
#[test]
fn stop_node_wakes_next_events_with_shutdown() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::reset_handles();

    let dir = std::env::temp_dir().join(format!(
        "faber-mesh-stop-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("n0.sock").to_string_lossy().into_owned();
    let handle = match serve(
        "mesh:start_node",
        &[Arg::Int(0), Arg::Str(sock), Arg::Strs(Vec::new())],
    )
    .unwrap()
    .unwrap()
    {
        Reply::Int(id) => id,
        other => panic!("unexpected start_node reply: {other:?}"),
    };

    let waiter = std::thread::spawn(move || {
        serve(
            "mesh:next_events",
            &[Arg::Int(handle), Arg::Int(2000), Arg::Int(16)],
        )
    });
    std::thread::sleep(Duration::from_millis(20));
    assert_eq!(
        serve("mesh:stop_node", &[Arg::Int(handle)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    let evs = match waiter.join().unwrap().unwrap().unwrap() {
        Reply::List(evs) => evs,
        other => panic!("unexpected next_events reply: {other:?}"),
    };
    assert!(
        evs.iter()
            .any(|ev| field_str(ev, "kind") == Some("shutdown")),
        "expected shutdown event on stop_node, got {evs:?}"
    );

    super::reset_handles();
    drop(std::fs::remove_dir_all(&dir));
}

#[cfg(unix)]
#[test]
fn server_only_next_events_preserves_outbound_replies() {
    let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    super::reset_handles();

    let dir = std::env::temp_dir().join(format!(
        "faber-mesh-filter-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let sock = dir.join("n0.sock").to_string_lossy().into_owned();
    let handle = match serve(
        "mesh:start_node",
        &[
            Arg::Int(0),
            Arg::Str(sock),
            Arg::Strs(vec!["@acme/x:op".to_owned()]),
        ],
    )
    .unwrap()
    .unwrap()
    {
        Reply::Int(id) => id,
        other => panic!("unexpected start_node reply: {other:?}"),
    };

    // Call an unknown route first so a `"reply"` error event enters the inbox immediately.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(handle),
            Arg::Int(77),
            Arg::Str("@acme/x:missing".to_owned()),
            Arg::Int(1),
        ],
    )
    .unwrap()
    .unwrap();
    // Call the local route so a `"request"` event enters the inbox behind the reply.
    serve(
        "mesh:call_async",
        &[
            Arg::Int(handle),
            Arg::Int(78),
            Arg::Str("@acme/x:op".to_owned()),
            Arg::Int(2),
        ],
    )
    .unwrap()
    .unwrap();

    // `server_only = true` pops only the `"request"`, preserving `"reply"` req_id=77.
    let server_evs = match serve(
        "mesh:next_events",
        &[
            Arg::Int(handle),
            Arg::Int(500),
            Arg::Int(16),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap()
    {
        Reply::List(evs) => evs,
        other => panic!("unexpected next_events reply: {other:?}"),
    };
    assert_eq!(server_evs.len(), 1);
    assert_eq!(field_str(&server_evs[0], "kind"), Some("request"));

    // Unfiltered `next_events` still sees the preserved `"reply"` req_id=77.
    let client_evs = match serve(
        "mesh:next_events",
        &[Arg::Int(handle), Arg::Int(500), Arg::Int(16)],
    )
    .unwrap()
    .unwrap()
    {
        Reply::List(evs) => evs,
        other => panic!("unexpected next_events reply: {other:?}"),
    };
    assert!(
        client_evs
            .iter()
            .any(|ev| field_str(ev, "kind") == Some("reply") && field_i64(ev, "req_id") == Some(77)),
        "expected preserved reply req_id=77, got {client_evs:?}"
    );

    super::reset_handles();
    drop(std::fs::remove_dir_all(&dir));
}
