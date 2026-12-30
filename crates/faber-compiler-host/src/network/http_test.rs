use crate::network::{NetworkConfig, register_network_tools};
use crate::{CliDispatch, register_task_tools};
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::{Value, json};

fn test_dispatch(read_only: bool) -> (CliDispatch, crate::network::NetworkHandle) {
    let config = ServerConfig {
        roots: WorkspaceRoots::new(vec![std::env::temp_dir()]).expect("temp dir root"),
        ..ServerConfig::default()
    };
    let dispatch = CliDispatch::with_options(Server::new(config), read_only);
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

fn submit_batch(dispatch: &CliDispatch, calls: Value) -> Value {
    let wire = json!({ "calls": calls }).to_string();
    let text = dispatch
        .answer_tasks_submit(&wire)
        .expect("tasks_submit dispatch");
    serde_json::from_str(&text).expect("tasks_submit JSON")
}

#[test]
fn http_server_routes_echo_and_client_roundtrip() {
    let (dispatch, handle) = test_dispatch(false);

    let started = call_json(
        &dispatch,
        "http_server_start",
        json!({
            "routes": {
                "GET /health": { "status": 200, "headers": { "X-Kind": "health" }, "body": "ok" },
                "POST /items": { "status": 201, "body": "created" }
            },
            "echo_unmatched_requests": true
        }),
    );
    let server_id = started["server_id"].as_str().unwrap().to_owned();
    let url = started["url"].as_str().unwrap().to_owned();
    assert_eq!(started["notify"], false);

    let health = call_json(
        &dispatch,
        "http_request",
        json!({ "url": format!("{url}/health") }),
    );
    assert_eq!(health["status"], 200);
    assert_eq!(health["body"], "ok");
    assert_eq!(health["headers"]["x-kind"], "health");

    let created = call_json(
        &dispatch,
        "http_request",
        json!({
            "method": "POST",
            "url": format!("{url}/items"),
            "body": "widget"
        }),
    );
    assert_eq!(created["status"], 201);
    assert_eq!(created["body"], "created");

    let echoed = call_json(
        &dispatch,
        "http_request",
        json!({
            "method": "PUT",
            "url": format!("{url}/echo?x=1"),
            "headers": { "X-Trace": "abc123" },
            "body": "hello world"
        }),
    );
    assert_eq!(echoed["status"], 200);
    let echo_body: Value = serde_json::from_str(echoed["body"].as_str().unwrap()).unwrap();
    assert_eq!(echo_body["method"], "PUT");
    assert_eq!(echo_body["path"], "/echo?x=1");
    assert_eq!(echo_body["body"], "hello world");

    let log = call_json(
        &dispatch,
        "http_server_requests",
        json!({ "server_id": server_id }),
    );
    assert_eq!(log["requests"].as_array().unwrap().len(), 3);
    assert_eq!(log["server"]["requests_served"], 3);

    let stopped = call_json(
        &dispatch,
        "http_server_stop",
        json!({ "server_id": server_id }),
    );
    assert_eq!(stopped["stopped"], true);

    let after_stop = dispatch.call_tool("http_request", &json!({ "url": format!("{url}/health") }));
    assert!(
        after_stop.starts_with("error:"),
        "expected connection refusal after stop, got: {after_stop}"
    );
    handle.shutdown_all();
}

#[test]
fn http_server_manual_mode_with_detached_client_and_inbox_notify() {
    let (dispatch, handle) = test_dispatch(false);

    // Submit http_server_start through tasks_submit to verify manages_own_task()
    // returns the bound URL immediately while keeping notify=true on the server.
    let batch = submit_batch(
        &dispatch,
        json!([{
            "id": "c1",
            "name": "http_server_start",
            "arguments": { "manual_response": true, "notify_on_request": true }
        }]),
    );
    let started: Value =
        serde_json::from_str(batch["results"][0]["output"].as_str().unwrap()).unwrap();
    let server_id = started["server_id"].as_str().unwrap().to_owned();
    let url = started["url"].as_str().unwrap().to_owned();
    assert_eq!(started["mode"], "manual");
    assert_eq!(started["notify"], true);

    // Fire an outbound http_request detached so server & client run concurrently.
    let client_batch = submit_batch(
        &dispatch,
        json!([{
            "id": "c2",
            "name": "http_request",
            "arguments": {
                "method": "POST",
                "url": format!("{url}/approve"),
                "body": "please-approve",
                "detached": true,
                "notify": true
            }
        }]),
    );
    let receipt: Value =
        serde_json::from_str(client_batch["results"][0]["output"].as_str().unwrap()).unwrap();
    assert_eq!(receipt["status"], "running");
    let client_task_id = receipt["task_id"].as_str().unwrap().to_owned();

    // Inbox wakes when the inbound request hits the manual HTTP server.
    let inbox = dispatch.tasks().wait_inbox(None);
    assert!(!inbox.done);
    assert!(
        inbox
            .messages
            .iter()
            .any(|m| m.contains("POST /approve") && m.contains("awaiting http_server_respond")),
        "expected inbound HTTP notification, got: {:?}",
        inbox.messages
    );

    let pending = call_json(
        &dispatch,
        "http_server_requests",
        json!({ "server_id": server_id, "pending_only": true }),
    );
    let reqs = pending["requests"].as_array().unwrap();
    assert_eq!(reqs.len(), 1);
    let req_id = reqs[0]["request_id"].as_str().unwrap().to_owned();
    assert_eq!(reqs[0]["body"], "please-approve");

    let child = dispatch.fork_child(
        false,
        None,
        crate::TaskControl::new(),
        Default::default(),
        Default::default(),
    );
    assert_eq!(
        call_json(&child, "http_server_requests", json!({}))["servers"],
        json!([])
    );
    for (tool, args) in [
        ("http_server_requests", json!({"server_id":server_id})),
        ("http_server_stop", json!({"server_id":server_id})),
        ("http_server_respond", json!({"request_id":req_id})),
    ] {
        let error = child.call_tool(tool, &args);
        assert!(error.starts_with("error:"), "{tool}: {error}");
    }

    let responded = call_json(
        &dispatch,
        "http_server_respond",
        json!({
            "request_id": req_id,
            "status": 202,
            "headers": { "X-Responder": "agent" },
            "body": "approved!"
        }),
    );
    assert_eq!(responded["sent"], true);

    // Inbox now wakes with the completed detached http_request output.
    let client_inbox = dispatch.tasks().wait_inbox(None);
    assert!(
        client_inbox
            .messages
            .iter()
            .any(|m| m.contains(&client_task_id) && m.contains("approved!") && m.contains("202")),
        "expected completed http_request notification, got: {:?}",
        client_inbox.messages
    );

    let _ = call_json(
        &dispatch,
        "http_server_stop",
        json!({ "server_id": server_id }),
    );
    let final_batch = dispatch.tasks().drain_inbox();
    assert_eq!(final_batch.pending_notify, 0);
    handle.shutdown_all();
}

#[test]
fn http_server_max_requests_and_task_cancel_cleanup() {
    let (dispatch, handle) = test_dispatch(false);

    let started = call_json(
        &dispatch,
        "http_server_start",
        json!({
            "default_response_body": "once",
            "notify_on_request": true,
            "stop_after_requests": 1
        }),
    );
    let url = started["url"].as_str().unwrap().to_owned();
    let res = call_json(&dispatch, "http_request", json!({ "url": url }));
    assert_eq!(res["body"], "once");

    // Server should finish automatically after serving 1 request.
    let mut settled = false;
    for _ in 0..40 {
        let batch = dispatch.tasks().drain_inbox();
        if batch.pending_notify == 0 {
            settled = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    assert!(settled, "max_requests=1 server did not auto-stop");

    // Verify task_cancel stops a live server too.
    let second = call_json(
        &dispatch,
        "http_server_start",
        json!({ "default_response_body": "alive", "notify_on_request": true }),
    );
    let task_id = second["task_id"].as_str().unwrap().to_owned();
    let second_url = second["url"].as_str().unwrap().to_owned();
    let cancelled = call_json(&dispatch, "task_cancel", json!({ "task_id": task_id }));
    assert_eq!(cancelled["status"], "cancelling");
    let parsed = task_id.parse::<crate::AgentHandle>().expect("tagged task");
    assert!(parsed.is_kind(crate::HandleKind::Task));
    assert_eq!(parsed.to_string(), task_id);

    let mut confirmed = false;
    for _ in 0..40 {
        let status = call_json(&dispatch, "task_status", json!({ "task_id": task_id }));
        if status["status"] == "cancelled" {
            confirmed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    assert!(confirmed, "server task did not confirm cancellation");

    let mut closed = false;
    for _ in 0..30 {
        let probe = dispatch.call_tool("http_request", &json!({ "url": second_url }));
        if probe.starts_with("error:") {
            closed = true;
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(15));
    }
    assert!(closed, "cancelled server did not release listening port");
    handle.shutdown_all();
}

#[test]
fn network_tools_respect_read_only_and_validate_inputs() {
    let (ro_dispatch, ro_handle) = test_dispatch(true);
    let listed = ro_dispatch.tools_list().to_string();
    for tool in [
        "http_request",
        "http_server_start",
        "http_server_requests",
        "http_server_respond",
        "http_server_stop",
        "tcp_request",
        "tcp_listen",
        "tcp_events",
        "tcp_stop",
        "mesh_node_start",
        "mesh_link",
        "mesh_call",
        "mesh_reply",
        "mesh_events",
        "mesh_node_stop",
    ] {
        assert!(
            !listed.contains(&format!("\"{tool}\"")),
            "read-only tools_list leaked {tool}"
        );
        let refused = ro_dispatch.call_tool(tool, &json!({}));
        assert!(
            refused.contains("read-only"),
            "expected read-only refusal for {tool}, got: {refused}"
        );
    }
    ro_handle.shutdown_all();

    let (rw_dispatch, rw_handle) = test_dispatch(false);
    let bad_scheme = rw_dispatch.call_tool("http_request", &json!({ "url": "file:///etc/hosts" }));
    assert!(bad_scheme.contains("http://"));

    let crlf_header = rw_dispatch.call_tool(
        "http_request",
        &json!({
            "url": "http://127.0.0.1:1/",
            "headers": { "X-Evil": "val\r\nInjected: 1" }
        }),
    );
    assert!(crlf_header.contains("forbidden control characters"));
    rw_handle.shutdown_all();
}
