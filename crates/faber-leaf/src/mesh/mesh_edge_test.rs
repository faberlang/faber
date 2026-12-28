#[cfg(unix)]
use super::node::spawn_node_instance;
#[cfg(unix)]
use super::tests::{
    add_bidirectional_link_ids, field_i64, find_route_entry, query_routes, query_stats,
};
#[cfg(unix)]
use super::types::NodeCmd;
#[cfg(unix)]
use crate::{Arg, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use faber_channel_wire::Value;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
#[test]
fn node_id_65535_routes_and_splices_multihop_traffic() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-maxid-")
        .tempdir_in("/tmp")
        .unwrap();
    let s0 = dir.path().join("n-0.sock").to_string_lossy().into_owned();
    let smax = dir
        .path()
        .join("n-65535.sock")
        .to_string_lossy()
        .into_owned();
    let s2 = dir.path().join("n-2.sock").to_string_lossy().into_owned();

    // Chain: n0 -- n65535 (u16::MAX transit router) -- n2.
    let n0 = spawn_node_instance(0, s0.clone(), vec!["@mesh/n-0:compute".to_owned()]).unwrap();
    let nmax = spawn_node_instance(
        u16::MAX,
        smax.clone(),
        vec!["@mesh/n-65535:compute".to_owned()],
    )
    .unwrap();
    let n2 = spawn_node_instance(2, s2.clone(), vec!["@mesh/n-2:compute".to_owned()]).unwrap();

    add_bidirectional_link_ids(&n0, 0, &s0, &nmax, u16::MAX, &smax);
    add_bidirectional_link_ids(&nmax, u16::MAX, &smax, &n2, 2, &s2);

    let deadline = Instant::now() + Duration::from_secs(5);
    let mut converged = false;
    while Instant::now() < deadline {
        let r0 = query_routes(&n0);
        if let Some(entry) = find_route_entry(&r0, "@mesh/n-2:compute")
            && entry.get_i64("hops") == Some(2)
            && entry.get_i64("next_hop") == Some(i64::from(u16::MAX))
        {
            converged = true;
            break;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        converged,
        "route through transit node 65535 failed to converge"
    );

    assert!(n0.send_cmd(NodeCmd::CallAsync {
        req_id: 505,
        route: "@mesh/n-2:compute".to_owned(),
        payload: Value::Str("via-max".to_owned()),
    }));

    let mut reply = None;
    let rpc_deadline = Instant::now() + Duration::from_secs(5);
    while reply.is_none() && Instant::now() < rpc_deadline {
        for ev in n2.next_events(20, 8) {
            if ev.get_str("kind") == Some("request") {
                let in_id = ev.get_i64("in_id").unwrap();
                assert_eq!(ev.get_i64("hops"), Some(2));
                assert!(n2.send_cmd(NodeCmd::Reply {
                    in_id,
                    payload: Value::Str("reached-via-65535".to_owned()),
                }));
            }
        }
        for ev in n0.next_events(20, 8) {
            if ev.get_str("kind") == Some("reply") && ev.get_i64("req_id") == Some(505) {
                reply = Some(ev);
            }
        }
    }
    let reply = reply.expect("RPC through node 65535 timed out");
    assert_eq!(reply.get_bool("ok"), Some(true));
    assert_eq!(reply.get_i64("hops"), Some(2));
    assert_eq!(reply.get_str("data"), Some("reached-via-65535"));
    assert!(query_stats(&nmax).get_i64("transit_forwarded").unwrap_or(0) >= 2);

    n0.stop();
    nmax.stop();
    n2.stop();
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn route_digest_rejects_oversized_and_negative_node_counts() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-oom-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock = dir.path().join("n0.sock").to_string_lossy().into_owned();
    let Reply::Int(handle) = serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(0),
            Arg::Str(sock.clone()),
            Arg::Str("@mesh/n-0:compute".into()),
        ],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected handle");
    };
    assert_eq!(
        serve(
            "faber:mesh/admin_connect",
            &[Arg::Str("n0".into()), Arg::Str(sock)],
        )
        .unwrap()
        .unwrap(),
        Reply::Bool(true)
    );

    // Oversized node_count above u16 ID space must be rejected cleanly without aborting.
    let big_err = serve(
        "faber:mesh/admin_call",
        &[
            Arg::Str("n0".into()),
            Arg::Str("admin:route_digest".into()),
            Arg::Map(vec![("node_count".into(), Arg::Int(1_000_000_000))]),
        ],
    )
    .unwrap();
    assert!(big_err.is_err(), "oversized node_count must be rejected");

    // Negative node_count must also be rejected cleanly.
    let neg_err = serve(
        "faber:mesh/admin_call",
        &[
            Arg::Str("n0".into()),
            Arg::Str("admin:route_digest".into()),
            Arg::Map(vec![("node_count".into(), Arg::Int(-5))]),
        ],
    )
    .unwrap();
    assert!(neg_err.is_err(), "negative node_count must be rejected");

    // Node must remain completely healthy and serve a valid digest afterward.
    let ok = serve(
        "faber:mesh/admin_call",
        &[
            Arg::Str("n0".into()),
            Arg::Str("admin:route_digest".into()),
            Arg::Map(vec![("node_count".into(), Arg::Int(1))]),
        ],
    )
    .unwrap()
    .unwrap();
    assert_eq!(field_i64(&ok, "routes_count"), Some(1));

    serve("faber:mesh/stop_node", &[Arg::Int(handle)])
        .unwrap()
        .unwrap();
    crate::mesh::reset_handles();
}

#[cfg(unix)]
#[test]
fn stop_and_immediate_restart_on_same_socket_path_preserves_new_socket() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();

    let dir = tempfile::Builder::new()
        .prefix("fmesh-restart-")
        .tempdir_in("/tmp")
        .unwrap();
    let sock_path = dir.path().join("reuse.sock");
    let sock_str = sock_path.to_string_lossy().into_owned();

    for iter in 0..10i64 {
        let Reply::Int(handle) = serve(
            "faber:mesh/start_node",
            &[
                Arg::Int(0),
                Arg::Str(sock_str.clone()),
                Arg::Str("@mesh/n-0:compute".into()),
            ],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected handle on iter {iter}");
        };
        assert_eq!(
            serve("faber:mesh/stop_node", &[Arg::Int(handle)])
                .unwrap()
                .unwrap(),
            Reply::Bool(true)
        );
        // Immediately restart on the exact same socket path while the old thread finishes exiting.
        let Reply::Int(next_handle) = serve(
            "faber:mesh/start_node",
            &[
                Arg::Int(0),
                Arg::Str(sock_str.clone()),
                Arg::Str("@mesh/n-0:compute".into()),
            ],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected restarted handle on iter {iter}");
        };
        std::thread::sleep(Duration::from_millis(15));
        assert!(
            sock_path.exists(),
            "old reactor removed live restarted socket on iter {iter}"
        );
        assert_eq!(
            serve(
                "faber:mesh/admin_connect",
                &[Arg::Str("re".into()), Arg::Str(sock_str.clone())],
            )
            .unwrap()
            .unwrap(),
            Reply::Bool(true)
        );
        let info = serve(
            "faber:mesh/admin_call",
            &[
                Arg::Str("re".into()),
                Arg::Str("admin:info".into()),
                Arg::Nil,
            ],
        )
        .unwrap()
        .unwrap();
        assert_eq!(field_i64(&info, "routes_count"), Some(1));
        serve("faber:mesh/admin_disconnect", &[Arg::Str("re".into())])
            .unwrap()
            .unwrap();
        serve("faber:mesh/stop_node", &[Arg::Int(next_handle)])
            .unwrap()
            .unwrap();
    }

    crate::mesh::reset_handles();
}
