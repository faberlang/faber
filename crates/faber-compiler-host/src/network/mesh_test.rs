#[cfg(unix)]
use crate::network::{NetworkConfig, register_network_tools};
#[cfg(unix)]
use crate::{CliDispatch, register_task_tools};
#[cfg(unix)]
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
#[cfg(unix)]
use serde_json::{Value, json};

#[cfg(unix)]
fn test_dispatch() -> (CliDispatch, crate::network::NetworkHandle) {
    let config = ServerConfig {
        roots: WorkspaceRoots::new(vec![std::env::temp_dir()]).expect("temp dir root"),
        ..ServerConfig::default()
    };
    let dispatch = CliDispatch::with_options(Server::new(config), false);
    register_task_tools(&dispatch);
    let handle = register_network_tools(&dispatch, NetworkConfig::default());
    (dispatch, handle)
}

#[cfg(unix)]
fn call_json(dispatch: &CliDispatch, tool: &str, args: Value) -> Value {
    let raw = dispatch.call_tool(tool, &args);
    assert!(
        !raw.starts_with("error:"),
        "expected Ok from {tool}, got: {raw}"
    );
    serde_json::from_str(&raw).expect("valid JSON response")
}

#[cfg(unix)]
fn submit_batch(dispatch: &CliDispatch, calls: Value) -> Value {
    let wire = json!({ "calls": calls }).to_string();
    let text = dispatch
        .answer_tasks_submit(&wire)
        .expect("tasks_submit dispatch");
    serde_json::from_str(&text).expect("tasks_submit JSON")
}

#[cfg(unix)]
#[test]
fn mesh_two_nodes_auto_reply_and_echo_rpc() {
    let (dispatch, handle) = test_dispatch();

    let server = call_json(
        &dispatch,
        "mesh_node_start",
        json!({
            "routes": ["@test/math:add", "@test/echo:ping"],
            "auto_replies_by_route": {
                "@test/math:add": { "sum": 42 }
            },
            "echo": true
        }),
    );
    let server_handle = server["handle"].as_i64().unwrap();
    let server_node_id = server["node_id"].as_u64().unwrap();
    let server_addr = server["addr"].as_str().unwrap().to_owned();

    let child = dispatch.fork_child(
        false,
        None,
        crate::TaskControl::new(),
        Default::default(),
        Default::default(),
    );
    assert_eq!(
        call_json(&child, "mesh_events", json!({}))["nodes"],
        json!([])
    );
    for tool in ["mesh_events", "mesh_node_stop"] {
        let error = child.call_tool(tool, &json!({"handle":server_handle}));
        assert!(error.contains("unknown mesh node"), "{tool}: {error}");
    }

    let client = call_json(&dispatch, "mesh_node_start", json!({}));
    let client_handle = client["handle"].as_i64().unwrap();

    let linked = call_json(
        &dispatch,
        "mesh_link",
        json!({
            "handle": client_handle,
            "peer_id": server_node_id,
            "peer_endpoint": server_addr,
            "wait_for_route": "@test/math:add"
        }),
    );
    assert_eq!(linked["linked"], true);
    assert_eq!(linked["converged"], true);

    let add = call_json(
        &dispatch,
        "mesh_call",
        json!({
            "handle": client_handle,
            "route": "@test/math:add",
            "payload": { "a": 20, "b": 22 }
        }),
    );
    assert_eq!(add["ok"], true);
    assert_eq!(add["hops"], 1);
    assert_eq!(add["data"]["sum"], 42);

    let echo = call_json(
        &dispatch,
        "mesh_call",
        json!({
            "handle": client_handle,
            "route": "@test/echo:ping",
            "payload": "hello mesh"
        }),
    );
    assert_eq!(echo["ok"], true);
    assert_eq!(echo["data"]["route"], "@test/echo:ping");
    assert_eq!(echo["data"]["payload"], "hello mesh");

    let events = call_json(&dispatch, "mesh_events", json!({ "handle": server_handle }));
    assert_eq!(events["events"].as_array().unwrap().len(), 2);

    assert_eq!(
        call_json(
            &dispatch,
            "mesh_node_stop",
            json!({ "handle": client_handle })
        )["stopped"],
        true
    );
    assert_eq!(
        call_json(
            &dispatch,
            "mesh_node_stop",
            json!({ "handle": server_handle })
        )["stopped"],
        true
    );
    handle.shutdown_all();
}

#[cfg(unix)]
use faber_leaf::{Arg, Reply};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
fn start_raw_leaf_client(
    node_id: i64,
    server_handle: i64,
    peer_node_id: u64,
    peer_addr: &str,
    route: &str,
) -> i64 {
    let Reply::Int(handle) = faber_leaf::serve(
        "mesh:start_node",
        &[
            Arg::Int(node_id),
            Arg::Str("tcp://127.0.0.1:0".to_owned()),
            Arg::Strs(Vec::new()),
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(true),
        ],
    )
    .expect("mesh:start_node leaf")
    .expect("start raw client") else {
        panic!("unexpected mesh:start_node reply");
    };
    let Reply::Str(raw_addr) = faber_leaf::serve("mesh:addr", &[Arg::Int(handle)])
        .expect("mesh:addr leaf")
        .expect("raw client addr")
    else {
        panic!("unexpected mesh:addr reply");
    };
    faber_leaf::serve(
        "mesh:add_link",
        &[
            Arg::Int(handle),
            Arg::Int(i64::try_from(peer_node_id).expect("node_id fits i64")),
            Arg::Str(peer_addr.to_owned()),
            Arg::Nil,
            Arg::Nil,
        ],
    )
    .expect("mesh:add_link leaf")
    .expect("link raw client");
    faber_leaf::serve(
        "mesh:add_link",
        &[
            Arg::Int(server_handle),
            Arg::Int(node_id),
            Arg::Str(raw_addr),
            Arg::Nil,
            Arg::Nil,
        ],
    )
    .expect("mesh:add_link leaf")
    .expect("reciprocal link from server");
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if let Some(Ok(reply)) = faber_leaf::serve("mesh:routes", &[Arg::Int(handle)]) {
            let routes = crate::network::leaf_reply_to_json(&reply);
            if routes["routes"]
                .as_array()
                .is_some_and(|rows| rows.iter().any(|r| r["route"].as_str() == Some(route)))
            {
                return handle;
            }
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for route {route} on raw client"
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
fn wait_for_events<F>(dispatch: &CliDispatch, handle: i64, pending_only: bool, pred: F) -> Value
where
    F: Fn(&Value) -> bool,
{
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let snap = call_json(
            dispatch,
            "mesh_events",
            json!({ "handle": handle, "pending_only": pending_only, "limit": 256 }),
        );
        if pred(&snap) {
            return snap;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for mesh_events condition; last snapshot node={}",
            snap["node"]
        );
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[cfg(unix)]
#[test]
fn mesh_manual_inbound_request_notify_and_reply() {
    let (dispatch, handle) = test_dispatch();

    let server = call_json(
        &dispatch,
        "mesh_node_start",
        json!({
            "routes": ["@test/manual:ask"],
            "notify_on_request": true
        }),
    );
    let server_handle = server["handle"].as_i64().unwrap();
    let server_node_id = server["node_id"].as_u64().unwrap();
    let server_addr = server["addr"].as_str().unwrap().to_owned();

    let client = call_json(&dispatch, "mesh_node_start", json!({}));
    let client_handle = client["handle"].as_i64().unwrap();

    let linked = call_json(
        &dispatch,
        "mesh_link",
        json!({
            "handle": client_handle,
            "peer_id": server_node_id,
            "peer_endpoint": server_addr,
            "wait_for_route": "@test/manual:ask"
        }),
    );
    assert_eq!(linked["converged"], true);

    // Submit detached outbound mesh_call so server can answer it interactively.
    let batch = submit_batch(
        &dispatch,
        json!([{
            "id": "m1",
            "name": "mesh_call",
            "arguments": {
                "handle": client_handle,
                "route": "@test/manual:ask",
                "payload": { "q": "status" },
                "detached": true,
                "notify": true
            }
        }]),
    );
    let receipt: Value =
        serde_json::from_str(batch["results"][0]["output"].as_str().unwrap()).unwrap();
    assert_eq!(receipt["status"], "running");
    let call_task_id = receipt["task_id"].as_str().unwrap().to_owned();

    // Server inbox wakes on the inbound mesh request.
    let inbox = dispatch.tasks().wait_inbox(None);
    assert!(
        inbox
            .messages
            .iter()
            .any(|m| m.contains("@test/manual:ask") && m.contains("awaiting mesh_reply")),
        "expected inbound mesh request notification, got: {:?}",
        inbox.messages
    );

    let pending = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true }),
    );
    let items = pending["events"].as_array().unwrap();
    assert_eq!(items.len(), 1);
    let in_id = items[0]["in_id"].as_i64().unwrap();
    assert_eq!(items[0]["payload"]["q"], "status");

    let replied = call_json(
        &dispatch,
        "mesh_reply",
        json!({
            "handle": server_handle,
            "inbound_request_id": in_id,
            "payload": { "answer": "all green" }
        }),
    );
    assert_eq!(replied["replied"], true);

    let call_inbox = dispatch.tasks().wait_inbox(None);
    assert!(
        call_inbox
            .messages
            .iter()
            .any(|m| m.contains(&call_task_id) && m.contains("all green")),
        "expected completed mesh_call notification, got: {:?}",
        call_inbox.messages
    );

    // Also verify mesh_reply error propagation.
    let err_batch = submit_batch(
        &dispatch,
        json!([{
            "id": "m2",
            "name": "mesh_call",
            "arguments": {
                "handle": client_handle,
                "route": "@test/manual:ask",
                "payload": "forbidden-op",
                "detached": true,
                "notify": true
            }
        }]),
    );
    let err_receipt: Value =
        serde_json::from_str(err_batch["results"][0]["output"].as_str().unwrap()).unwrap();
    let err_task_id = err_receipt["task_id"].as_str().unwrap().to_owned();

    let _ = dispatch.tasks().wait_inbox(None);
    let err_pending = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true }),
    );
    let err_in_id = err_pending["events"][0]["in_id"].as_i64().unwrap();
    let _ = call_json(
        &dispatch,
        "mesh_reply",
        json!({
            "handle": server_handle,
            "inbound_request_id": err_in_id,
            "error": "access denied"
        }),
    );
    let err_inbox = dispatch.tasks().wait_inbox(None);
    assert!(
        err_inbox
            .messages
            .iter()
            .any(|m| m.contains(&err_task_id) && m.contains("access denied")),
        "expected mesh_call error reply notification, got: {:?}",
        err_inbox.messages
    );

    handle.shutdown_all();
    assert_eq!(dispatch.tasks().drain_inbox().pending_notify, 0);
}

#[cfg(unix)]
#[test]
fn mesh_pending_manual_request_survives_history_eviction() {
    let (dispatch, handle) = test_dispatch();

    let server = call_json(
        &dispatch,
        "mesh_node_start",
        json!({
            "routes": ["@test/manual:ask", "@test/auto:ping"],
            "auto_replies_by_route": {
                "@test/auto:ping": { "ok": true }
            },
            "notify_on_request": false
        }),
    );
    let server_handle = server["handle"].as_i64().unwrap();
    let server_node_id = server["node_id"].as_u64().unwrap();
    let server_addr = server["addr"].as_str().unwrap().to_owned();

    let client = call_json(&dispatch, "mesh_node_start", json!({}));
    let client_handle = client["handle"].as_i64().unwrap();
    let linked = call_json(
        &dispatch,
        "mesh_link",
        json!({
            "handle": client_handle,
            "peer_id": server_node_id,
            "peer_endpoint": server_addr,
            "wait_for_route": "@test/manual:ask"
        }),
    );
    assert_eq!(linked["converged"], true);

    // Send 1 early manual request while server notifications are off.
    let batch = submit_batch(
        &dispatch,
        json!([{
            "id": "early",
            "name": "mesh_call",
            "arguments": {
                "handle": client_handle,
                "route": "@test/manual:ask",
                "payload": { "marker": "early-manual" },
                "detached": true,
                "notify": true
            }
        }]),
    );
    let receipt: Value =
        serde_json::from_str(batch["results"][0]["output"].as_str().unwrap()).unwrap();
    let early_task_id = receipt["task_id"].as_str().unwrap().to_owned();

    let initial = wait_for_events(&dispatch, server_handle, true, |snap| {
        snap["node"]["pending_requests"].as_u64() == Some(1)
    });
    let early_seq = initial["events"][0]["seq"].as_u64().unwrap();
    let early_in_id = initial["events"][0]["in_id"].as_i64().unwrap();
    assert_eq!(initial["events"][0]["payload"]["marker"], "early-manual");

    // Flood 260 auto-replied events to evict the early manual request from history.
    let raw_client = start_raw_leaf_client(
        100,
        server_handle,
        server_node_id,
        &server_addr,
        "@test/auto:ping",
    );
    for i in 1..=260i64 {
        faber_leaf::serve(
            "mesh:call_async",
            &[
                Arg::Int(raw_client),
                Arg::Int(i),
                Arg::Str("@test/auto:ping".to_owned()),
                Arg::Map(vec![("n".to_owned(), Arg::Int(i))]),
            ],
        )
        .expect("mesh:call_async leaf")
        .expect("send auto-reply request");
    }

    let history = wait_for_events(&dispatch, server_handle, false, |snap| {
        snap["events"]
            .as_array()
            .and_then(|evs| evs.last())
            .and_then(|e| e["seq"].as_u64())
            .is_some_and(|seq| seq >= early_seq + 260)
    });
    let history_events = history["events"].as_array().unwrap();
    assert_eq!(history["node"]["recorded_events"], 256);
    assert_eq!(history["node"]["pending_requests"], 1);
    assert_eq!(history_events.len(), 256);
    assert!(
        history_events
            .iter()
            .all(|e| e["in_id"].as_i64() != Some(early_in_id)),
        "expected early manual request to be evicted from bounded history"
    );
    assert!(
        history_events
            .windows(2)
            .all(|w| w[0]["seq"].as_u64().unwrap() < w[1]["seq"].as_u64().unwrap()),
        "history events must preserve ascending seq order"
    );

    // History pagination respects since_seq and limit.
    let first_retained_seq = history_events[0]["seq"].as_u64().unwrap();
    let page = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "since_seq": first_retained_seq, "limit": 10 }),
    );
    let page_events = page["events"].as_array().unwrap();
    assert_eq!(page_events.len(), 10);
    assert_eq!(
        page_events[0]["seq"].as_u64().unwrap(),
        history_events[1]["seq"].as_u64().unwrap()
    );

    // The evicted manual request remains discoverable in pending_only with exact fields.
    let pending = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true }),
    );
    assert_eq!(pending["node"]["pending_requests"], 1);
    assert_eq!(pending["node"]["recorded_events"], 256);
    let pending_events = pending["events"].as_array().unwrap();
    assert_eq!(pending_events.len(), 1);
    assert_eq!(pending_events[0]["seq"], early_seq);
    assert_eq!(pending_events[0]["in_id"], early_in_id);
    assert_eq!(pending_events[0]["route"], "@test/manual:ask");
    assert_eq!(pending_events[0]["payload"]["marker"], "early-manual");
    assert_eq!(pending_events[0]["pending"], true);

    let after_early = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true, "since_seq": early_seq }),
    );
    assert_eq!(after_early["events"].as_array().unwrap().len(), 0);

    // Pending index is owner-scoped.
    let child = dispatch.fork_child(
        false,
        None,
        crate::TaskControl::new(),
        Default::default(),
        Default::default(),
    );
    let child_reply = child.call_tool(
        "mesh_reply",
        &json!({
            "handle": server_handle,
            "inbound_request_id": early_in_id,
            "payload": { "answer": "nope" }
        }),
    );
    assert!(
        child_reply.contains("unknown mesh node"),
        "expected owner isolation on mesh_reply, got: {child_reply}"
    );

    // Settle the evicted manual request and verify caller receives the reply.
    let replied = call_json(
        &dispatch,
        "mesh_reply",
        json!({
            "handle": server_handle,
            "inbound_request_id": early_in_id,
            "payload": { "answer": "survived-eviction" }
        }),
    );
    assert_eq!(replied["replied"], true);

    let call_inbox = dispatch.tasks().wait_inbox(None);
    assert!(
        call_inbox
            .messages
            .iter()
            .any(|m| m.contains(&early_task_id) && m.contains("survived-eviction")),
        "expected settled mesh_call notification, got: {:?}",
        call_inbox.messages
    );

    let settled = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true }),
    );
    assert_eq!(settled["node"]["pending_requests"], 0);
    assert_eq!(settled["events"].as_array().unwrap().len(), 0);

    drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(raw_client)]));
    handle.shutdown_all();
}

#[cfg(unix)]
#[test]
fn mesh_pending_overflow_pagination_cancel_and_stop() {
    let (dispatch, handle) = test_dispatch();

    let server = call_json(
        &dispatch,
        "mesh_node_start",
        json!({
            "routes": ["@test/manual:ask", "@test/auto:ping"],
            "auto_replies_by_route": {
                "@test/auto:ping": { "pong": true }
            },
            "notify_on_request": false
        }),
    );
    let server_handle = server["handle"].as_i64().unwrap();
    let server_node_id = server["node_id"].as_u64().unwrap();
    let server_addr = server["addr"].as_str().unwrap().to_owned();

    let client = call_json(&dispatch, "mesh_node_start", json!({}));
    let client_handle = client["handle"].as_i64().unwrap();
    let linked = call_json(
        &dispatch,
        "mesh_link",
        json!({
            "handle": client_handle,
            "peer_id": server_node_id,
            "peer_endpoint": server_addr,
            "wait_for_route": "@test/manual:ask"
        }),
    );
    assert_eq!(linked["converged"], true);

    // Fill the bounded pending index (256) using a raw leaf client.
    let flood_client = start_raw_leaf_client(
        101,
        server_handle,
        server_node_id,
        &server_addr,
        "@test/manual:ask",
    );
    for i in 0..256i64 {
        faber_leaf::serve(
            "mesh:call_async",
            &[
                Arg::Int(flood_client),
                Arg::Int(i + 1),
                Arg::Str("@test/manual:ask".to_owned()),
                Arg::Map(vec![("idx".to_owned(), Arg::Int(i))]),
            ],
        )
        .expect("mesh:call_async leaf")
        .expect("send manual request");
    }

    let full = wait_for_events(&dispatch, server_handle, true, |snap| {
        snap["node"]["pending_requests"].as_u64() == Some(256)
    });
    assert_eq!(full["node"]["recorded_events"], 256);

    // Paginate through all 256 pending requests in ascending seq order.
    let mut since_seq = 0u64;
    let mut page_sizes = Vec::new();
    let mut seen_idx = Vec::new();
    let mut first_in_id = 0i64;
    let mut first_seq = 0u64;
    loop {
        let page = call_json(
            &dispatch,
            "mesh_events",
            json!({
                "handle": server_handle,
                "pending_only": true,
                "since_seq": since_seq,
                "limit": 50
            }),
        );
        assert_eq!(page["node"]["pending_requests"], 256);
        let items = page["events"].as_array().unwrap();
        if items.is_empty() {
            break;
        }
        page_sizes.push(items.len());
        for item in items {
            let seq = item["seq"].as_u64().unwrap();
            assert!(seq > since_seq, "pending pagination must strictly advance");
            since_seq = seq;
            if first_seq == 0 {
                first_seq = seq;
                first_in_id = item["in_id"].as_i64().unwrap();
            }
            seen_idx.push(item["payload"]["idx"].as_i64().unwrap());
        }
    }
    assert_eq!(page_sizes, vec![50, 50, 50, 50, 50, 6]);
    seen_idx.sort_unstable();
    assert_eq!(seen_idx, (0..256).collect::<Vec<i64>>());

    // The 257th manual request gets a deterministic overload error without evicting live pending state.
    let overflow = call_json(
        &dispatch,
        "mesh_call",
        json!({
            "handle": client_handle,
            "route": "@test/manual:ask",
            "payload": { "idx": 999 }
        }),
    );
    assert_eq!(overflow["ok"], false);
    assert_eq!(overflow["hops"], 1);
    assert_eq!(
        overflow["error"],
        "mesh node pending request capacity exceeded"
    );

    let after_overflow = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": false, "limit": 256 }),
    );
    assert_eq!(after_overflow["node"]["pending_requests"], 256);
    assert_eq!(after_overflow["node"]["recorded_events"], 256);
    let last_event = after_overflow["events"].as_array().unwrap().last().unwrap();
    assert_eq!(last_event["payload"]["idx"], 999);
    assert_eq!(last_event["pending"], false);
    assert_eq!(last_event["replied"], true);

    // Earliest pending request was evicted from history by event #257, yet stays in pending_only.
    let still_pending = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true, "limit": 1 }),
    );
    assert_eq!(still_pending["events"][0]["in_id"], first_in_id);
    assert_eq!(still_pending["events"][0]["seq"], first_seq);

    // Auto-reply routes remain healthy while pending manual capacity is exhausted.
    let auto = call_json(
        &dispatch,
        "mesh_call",
        json!({
            "handle": client_handle,
            "route": "@test/auto:ping",
            "payload": {}
        }),
    );
    assert_eq!(auto["ok"], true);
    assert_eq!(auto["data"]["pong"], true);

    // Answering one evicted request frees exactly one pending slot.
    let _ = call_json(
        &dispatch,
        "mesh_reply",
        json!({
            "handle": server_handle,
            "inbound_request_id": first_in_id,
            "payload": { "freed": true }
        }),
    );
    let freed = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true, "limit": 1 }),
    );
    assert_eq!(freed["node"]["pending_requests"], 255);

    // A new manual request from a separate peer occupies the freed slot.
    let second_client = start_raw_leaf_client(
        102,
        server_handle,
        server_node_id,
        &server_addr,
        "@test/manual:ask",
    );
    faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(second_client),
            Arg::Int(1),
            Arg::Str("@test/manual:ask".to_owned()),
            Arg::Map(vec![("marker".to_owned(), Arg::Str("survivor".to_owned()))]),
        ],
    )
    .expect("mesh:call_async leaf")
    .expect("send survivor request");
    wait_for_events(&dispatch, server_handle, true, |snap| {
        snap["node"]["pending_requests"].as_u64() == Some(256)
    });

    // Disconnecting flood_client triggers inbound_cancel for all 255 of its pending requests,
    // including those already evicted from history.
    drop(faber_leaf::serve(
        "mesh:stop_node",
        &[Arg::Int(flood_client)],
    ));
    let after_cancel = wait_for_events(&dispatch, server_handle, true, |snap| {
        snap["node"]["pending_requests"].as_u64() == Some(1)
    });
    assert_eq!(after_cancel["events"].as_array().unwrap().len(), 1);
    assert_eq!(after_cancel["events"][0]["payload"]["marker"], "survivor");
    let survivor_in_id = after_cancel["events"][0]["in_id"].as_i64().unwrap();

    // Stopping the server clears remaining pending state and marks still-retained history cancelled.
    assert_eq!(
        call_json(
            &dispatch,
            "mesh_node_stop",
            json!({ "handle": server_handle })
        )["stopped"],
        true
    );
    let stopped_pending = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": true }),
    );
    assert_eq!(stopped_pending["node"]["running"], false);
    assert_eq!(stopped_pending["node"]["pending_requests"], 0);
    assert_eq!(stopped_pending["events"].as_array().unwrap().len(), 0);

    let stopped_history = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": false, "limit": 256 }),
    );
    let survivor_history = stopped_history["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["in_id"].as_i64() == Some(survivor_in_id))
        .expect("survivor should still be in bounded history");
    assert_eq!(survivor_history["pending"], false);
    assert_eq!(survivor_history["cancelled"], true);

    drop(faber_leaf::serve(
        "mesh:stop_node",
        &[Arg::Int(second_client)],
    ));
    handle.shutdown_all();
}

#[cfg(unix)]
#[test]
fn mesh_reply_rejects_unknown_duplicate_cancelled_and_races_cleanly() {
    use std::sync::{Arc, Barrier};

    let (dispatch, handle) = test_dispatch();
    let server = call_json(
        &dispatch,
        "mesh_node_start",
        json!({
            "routes": ["@test/ack:ask"],
            "notify_on_request": false
        }),
    );
    let server_handle = server["handle"].as_i64().unwrap();
    let server_node_id = server["node_id"].as_u64().unwrap();
    let server_addr = server["addr"].as_str().unwrap().to_owned();

    // Unknown ID is rejected.
    let unknown = dispatch.call_tool(
        "mesh_reply",
        &json!({
            "handle": server_handle,
            "inbound_request_id": 4242,
            "payload": { "ok": true }
        }),
    );
    assert!(
        unknown.starts_with("error:"),
        "expected rejection for unknown ID, got: {unknown}"
    );

    let raw_client = start_raw_leaf_client(
        110,
        server_handle,
        server_node_id,
        &server_addr,
        "@test/ack:ask",
    );

    // 1. Live success reply, followed by duplicate rejection.
    faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(raw_client),
            Arg::Int(1),
            Arg::Str("@test/ack:ask".to_owned()),
            Arg::Str("first".to_owned()),
        ],
    )
    .unwrap()
    .unwrap();
    let snap = wait_for_events(&dispatch, server_handle, true, |s| {
        s["node"]["pending_requests"].as_u64() == Some(1)
    });
    let in_ok = snap["events"][0]["in_id"].as_i64().unwrap();
    let replied = call_json(
        &dispatch,
        "mesh_reply",
        json!({
            "handle": server_handle,
            "inbound_request_id": in_ok,
            "payload": { "ok": true }
        }),
    );
    assert_eq!(replied["replied"], true);
    let dup = dispatch.call_tool(
        "mesh_reply",
        &json!({
            "handle": server_handle,
            "inbound_request_id": in_ok,
            "payload": { "dup": true }
        }),
    );
    assert!(
        dup.starts_with("error:"),
        "expected rejection for duplicate reply, got: {dup}"
    );

    // 2. Live error reply, followed by duplicate error rejection.
    faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(raw_client),
            Arg::Int(2),
            Arg::Str("@test/ack:ask".to_owned()),
            Arg::Str("second".to_owned()),
        ],
    )
    .unwrap()
    .unwrap();
    let snap = wait_for_events(&dispatch, server_handle, true, |s| {
        s["node"]["pending_requests"].as_u64() == Some(1)
    });
    let in_err = snap["events"][0]["in_id"].as_i64().unwrap();
    let replied_err = call_json(
        &dispatch,
        "mesh_reply",
        json!({
            "handle": server_handle,
            "inbound_request_id": in_err,
            "error": "nope"
        }),
    );
    assert_eq!(replied_err["replied"], true);
    let dup_err = dispatch.call_tool(
        "mesh_reply",
        &json!({
            "handle": server_handle,
            "inbound_request_id": in_err,
            "error": "dup"
        }),
    );
    assert!(
        dup_err.starts_with("error:"),
        "expected rejection for duplicate error reply, got: {dup_err}"
    );

    // 3. Race two concurrent mesh_reply calls on one live request: exactly one wins.
    faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(raw_client),
            Arg::Int(3),
            Arg::Str("@test/ack:ask".to_owned()),
            Arg::Str("race".to_owned()),
        ],
    )
    .unwrap()
    .unwrap();
    let snap = wait_for_events(&dispatch, server_handle, true, |s| {
        s["node"]["pending_requests"].as_u64() == Some(1)
    });
    let in_race = snap["events"][0]["in_id"].as_i64().unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let d1 = dispatch.clone();
    let b1 = Arc::clone(&barrier);
    let t1 = std::thread::spawn(move || {
        b1.wait();
        d1.call_tool(
            "mesh_reply",
            &json!({
                "handle": server_handle,
                "inbound_request_id": in_race,
                "payload": { "winner": "ok" }
            }),
        )
    });
    let d2 = dispatch.clone();
    let b2 = Arc::clone(&barrier);
    let t2 = std::thread::spawn(move || {
        b2.wait();
        d2.call_tool(
            "mesh_reply",
            &json!({
                "handle": server_handle,
                "inbound_request_id": in_race,
                "error": "winner-err"
            }),
        )
    });
    let o1 = t1.join().unwrap();
    let o2 = t2.join().unwrap();
    let ok_count = usize::from(!o1.starts_with("error:")) + usize::from(!o2.starts_with("error:"));
    assert_eq!(ok_count, 1, "race outputs: o1={o1}, o2={o2}");

    // 4. Cancelled request rejects mesh_reply and stays replied=false, cancelled=true.
    faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(raw_client),
            Arg::Int(4),
            Arg::Str("@test/ack:ask".to_owned()),
            Arg::Str("cancel-me".to_owned()),
        ],
    )
    .unwrap()
    .unwrap();
    let snap = wait_for_events(&dispatch, server_handle, true, |s| {
        s["node"]["pending_requests"].as_u64() == Some(1)
    });
    let in_cancel = snap["events"][0]["in_id"].as_i64().unwrap();
    assert_eq!(
        faber_leaf::serve("mesh:cancel_call", &[Arg::Int(raw_client), Arg::Int(4)])
            .unwrap()
            .unwrap(),
        Reply::Bool(true)
    );
    wait_for_events(&dispatch, server_handle, true, |s| {
        s["node"]["pending_requests"].as_u64() == Some(0)
    });
    let late = dispatch.call_tool(
        "mesh_reply",
        &json!({
            "handle": server_handle,
            "inbound_request_id": in_cancel,
            "payload": { "late": true }
        }),
    );
    assert!(
        late.starts_with("error:"),
        "expected rejection for cancelled ID, got: {late}"
    );
    let history = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": false, "limit": 50 }),
    );
    let cancel_ev = history["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["in_id"].as_i64() == Some(in_cancel))
        .expect("cancelled event present");
    assert_eq!(cancel_ev["replied"], false);
    assert_eq!(cancel_ev["cancelled"], true);

    // 5. Concurrent mesh_reply + mesh_node_stop does not deadlock and never marks rejected reply as replied.
    faber_leaf::serve(
        "mesh:call_async",
        &[
            Arg::Int(raw_client),
            Arg::Int(5),
            Arg::Str("@test/ack:ask".to_owned()),
            Arg::Str("shutdown-race".to_owned()),
        ],
    )
    .unwrap()
    .unwrap();
    let snap = wait_for_events(&dispatch, server_handle, true, |s| {
        s["node"]["pending_requests"].as_u64() == Some(1)
    });
    let in_stop = snap["events"][0]["in_id"].as_i64().unwrap();
    let stop_barrier = Arc::new(Barrier::new(2));
    let ds = dispatch.clone();
    let bs = Arc::clone(&stop_barrier);
    let ts = std::thread::spawn(move || {
        bs.wait();
        ds.call_tool("mesh_node_stop", &json!({ "handle": server_handle }))
    });
    let dr = dispatch.clone();
    let br = Arc::clone(&stop_barrier);
    let tr = std::thread::spawn(move || {
        br.wait();
        dr.call_tool(
            "mesh_reply",
            &json!({
                "handle": server_handle,
                "inbound_request_id": in_stop,
                "payload": { "during_stop": true }
            }),
        )
    });
    let stop_res = ts.join().unwrap();
    let reply_res = tr.join().unwrap();
    assert!(
        !stop_res.starts_with("error:"),
        "expected clean stop without deadlock, got: {stop_res}"
    );
    let after_stop = call_json(
        &dispatch,
        "mesh_events",
        json!({ "handle": server_handle, "pending_only": false, "limit": 50 }),
    );
    let stop_ev = after_stop["events"]
        .as_array()
        .unwrap()
        .iter()
        .find(|e| e["in_id"].as_i64() == Some(in_stop))
        .expect("shutdown-race event present");
    if reply_res.starts_with("error:") {
        assert_eq!(stop_ev["replied"], false);
    } else {
        assert_eq!(stop_ev["replied"], true);
        assert_eq!(stop_ev["cancelled"], false);
    }

    // Explicit post-stop rejection leaves state stopped and never marks replied.
    let post_stop = dispatch.call_tool(
        "mesh_reply",
        &json!({
            "handle": server_handle,
            "inbound_request_id": in_stop,
            "payload": { "after_stop": true }
        }),
    );
    assert!(
        post_stop.starts_with("error:"),
        "expected post-stop rejection, got: {post_stop}"
    );

    drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(raw_client)]));
    handle.shutdown_all();
}
