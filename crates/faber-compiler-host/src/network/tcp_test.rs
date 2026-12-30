use crate::network::{NetworkConfig, register_network_tools};
use crate::{CliDispatch, register_task_tools};
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::{Value, json};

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

fn call_json(dispatch: &CliDispatch, tool: &str, args: Value) -> Value {
    let raw = dispatch.call_tool(tool, &args);
    assert!(
        !raw.starts_with("error:"),
        "expected Ok from {tool}, got: {raw}"
    );
    serde_json::from_str(&raw).expect("valid JSON response")
}

#[test]
fn cancellation_interrupts_a_blocked_connection_before_confirmation() {
    use std::io::Read;
    use std::time::Duration;
    let (dispatch, handle) = test_dispatch();
    let listener = call_json(
        &dispatch,
        "tcp_listen",
        json!({"read_timeout_ms": 60000, "notify_on_connection":true}),
    );
    let child = dispatch.fork_child(
        false,
        None,
        crate::TaskControl::new(),
        Default::default(),
        Default::default(),
    );
    assert_eq!(
        call_json(&child, "tcp_events", json!({}))["listeners"],
        json!([])
    );
    for tool in ["tcp_events", "tcp_stop"] {
        let error = child.call_tool(tool, &json!({"listener_id":listener["listener_id"]}));
        assert!(error.contains("unknown TCP listener"), "{tool}: {error}");
    }
    let addr = listener["addr"].as_str().unwrap();
    let mut client = std::net::TcpStream::connect(addr).unwrap();
    client
        .set_read_timeout(Some(Duration::from_secs(1)))
        .unwrap();
    // A second connection completes after the first has been accepted.
    let reply = call_json(
        &dispatch,
        "tcp_request",
        json!({"address":addr, "data":"ok", "shutdown_write":true}),
    );
    assert_eq!(reply["eof"], true);
    let id = listener["task_id"].as_str().unwrap();
    assert_eq!(
        dispatch.tasks().cancel_task(id).unwrap()["status"],
        "cancelling"
    );
    assert!(dispatch.tasks().wait_for_idle(Duration::from_secs(2)));
    assert_eq!(
        dispatch.tasks().status_json(Some(id)).unwrap()["status"],
        "cancelled"
    );
    assert_eq!(client.read(&mut [0; 1]).unwrap(), 0);
    handle.shutdown_all();
}

#[test]
fn tcp_echo_listener_roundtrip_and_notify() {
    let (dispatch, handle) = test_dispatch();

    let started = call_json(
        &dispatch,
        "tcp_listen",
        json!({ "echo": true, "notify_on_connection": true }),
    );
    let listener_id = started["listener_id"].as_str().unwrap().to_owned();
    let addr = started["addr"].as_str().unwrap().to_owned();

    let reply = call_json(
        &dispatch,
        "tcp_request",
        json!({
            "address": addr,
            "data": "ping over tcp",
            "shutdown_write": true
        }),
    );
    assert_eq!(reply["bytes_sent"], 13);
    assert_eq!(reply["bytes_received"], 13);
    assert_eq!(reply["data"], "ping over tcp");
    assert_eq!(reply["eof"], true);

    let inbox = dispatch.tasks().wait_inbox(None);
    assert!(
        inbox
            .messages
            .iter()
            .any(|m| m.contains(&listener_id) && m.contains("ping over tcp")),
        "expected TCP inbox notification, got: {:?}",
        inbox.messages
    );

    let events = call_json(
        &dispatch,
        "tcp_events",
        json!({ "listener_id": listener_id }),
    );
    assert_eq!(events["events"].as_array().unwrap().len(), 1);
    assert_eq!(events["events"][0]["data"], "ping over tcp");

    let stopped = call_json(&dispatch, "tcp_stop", json!({ "listener_id": listener_id }));
    assert_eq!(stopped["stopped"], true);
    assert_eq!(dispatch.tasks().drain_inbox().pending_notify, 0);
    handle.shutdown_all();
}

#[test]
fn tcp_banner_first_and_hex_roundtrip() {
    let (dispatch, handle) = test_dispatch();

    let banner_srv = call_json(
        &dispatch,
        "tcp_listen",
        json!({
            "reply": "220 READY\r\n",
            "read_before_reply": false,
            "stop_after_connections": 1
        }),
    );
    let banner_addr = banner_srv["addr"].as_str().unwrap().to_owned();
    let banner = call_json(&dispatch, "tcp_request", json!({ "address": banner_addr }));
    assert_eq!(banner["data"], "220 READY\r\n");
    assert_eq!(banner["eof"], true);

    let hex_srv = call_json(&dispatch, "tcp_listen", json!({ "echo": true }));
    let hex_addr = hex_srv["addr"].as_str().unwrap().to_owned();
    let hex_reply = call_json(
        &dispatch,
        "tcp_request",
        json!({
            "address": hex_addr,
            "data": "de ad be ef",
            "encoding": "hex",
            "shutdown_write": true
        }),
    );
    assert_eq!(hex_reply["bytes_sent"], 4);
    assert_eq!(hex_reply["bytes_received"], 4);
    assert_eq!(hex_reply["hex"], "deadbeef");

    handle.shutdown_all();
}
