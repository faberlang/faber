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
