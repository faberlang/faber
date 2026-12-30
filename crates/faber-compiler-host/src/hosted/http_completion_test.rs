use super::*;
use crate::CliDispatch;
use crate::history::{HistoryBudget, HistorySession};
use crate::hosted::completion::{CompletionSession, Settlement};
use radix_mcp::{Server, ServerConfig};
use std::time::{Duration, Instant};

fn transport_error_fixture(truncated: bool) {
    use std::io::Write;
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let (release, wait) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        if truncated {
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nshort")
                .unwrap();
        } else {
            let _ = wait.recv_timeout(Duration::from_secs(3));
        }
    });
    let mut adapter = HttpCompletionAdapter::open(HttpCompletionConfig {
        url: format!("http://{address}/v1/chat/completions"),
        headers: vec![],
        slots: 1,
        max_queued: 1,
        max_request_bytes: 4096,
        max_response_bytes: 4096,
        timeout_ms: 100,
    })
    .unwrap();
    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: 128,
        max_references: 1,
    });
    let host = CliDispatch::new(Server::new(ServerConfig::default()));
    let session =
        CompletionSession::new(history.view(), host.tool_catalog(false), 1, |_| {}).unwrap();
    let ticket = session.submit(settings()).unwrap();
    assert!(adapter.enqueue(session.admit_next().unwrap()).is_ok());
    let deadline = Instant::now() + Duration::from_secs(3);
    loop {
        adapter.pump(5).unwrap();
        if let Ok(result) = ticket.try_recv() {
            let Settlement::Completed(Err(error)) = result else {
                panic!("expected transport failure")
            };
            assert!(error.starts_with("gateway transport "));
            eprintln!(
                "{} response: {error}",
                if truncated { "truncated" } else { "timed-out" }
            );
            break;
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(adapter.in_flight(), 0);
    assert_eq!(adapter.in_flight_bytes(), 0);
    let _ = release.send(());
    server.join().unwrap();
}

fn int(reply: Reply) -> i64 {
    if let Reply::Int(n) = reply {
        n
    } else {
        panic!("expected integer")
    }
}
fn field<'a>(reply: &'a Reply, name: &str) -> &'a Reply {
    if let Reply::Map(fields) = reply {
        &fields.iter().find(|(key, _)| key == name).unwrap().1
    } else {
        panic!("expected event")
    }
}
fn server_events(server: i64) -> Vec<Reply> {
    if let Reply::List(events) = call(
        "http:server_next_events",
        &[Arg::Int(server), Arg::Int(1), Arg::Int(16)],
    )
    .unwrap()
    {
        events
    } else {
        panic!("expected events")
    }
}
fn settings() -> GenerationSettings {
    GenerationSettings {
        model: "fixture".into(),
        max_tokens: Some(42),
        tools_enabled: false,
    }
}
fn add(session: &mut CompletionSession, content: Content) {
    session.append(content).unwrap();
}
fn msg(role: Role, body: &str) -> Content {
    Content::Message {
        role,
        origin: "fixture".into(),
        body: body.as_bytes().to_vec(),
    }
}

#[test]
fn http_completion_single_slot_order_and_cancel() {
    let server = int(call(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
        ])],
    )
    .unwrap());
    let port = int(call("http:port", &[Arg::Int(server)]).unwrap());
    let config = HttpCompletionConfig {
        url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
        headers: vec![("content-type".into(), "application/json".into())],
        slots: 1,
        max_queued: 2,
        max_request_bytes: 65536,
        max_response_bytes: 4096,
        timeout_ms: 2000,
    };
    let mut adapter = HttpCompletionAdapter::open(config).unwrap();
    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: 4096,
        max_references: 16,
    });
    let host = CliDispatch::new(Server::new(ServerConfig::default()));
    let mut session =
        CompletionSession::new(history.view(), host.tool_catalog(false), 2, |_| {}).unwrap();
    add(&mut session, msg(Role::User, "question"));
    add(&mut session, msg(Role::Assistant, "looking"));
    for (id, name) in [("a", "read"), ("b", "find")] {
        add(
            &mut session,
            Content::AssistantCall {
                origin: "model".into(),
                call_id: id.into(),
                name: name.into(),
                arguments: b"{}".to_vec(),
            },
        );
    }
    for (id, body) in [("b", "second"), ("a", "first")] {
        add(
            &mut session,
            Content::ToolResult {
                origin: "tool".into(),
                call_id: id.into(),
                body: body.as_bytes().to_vec(),
            },
        );
    }
    let raw_wire = br#"{ "role" : "assistant", "content":"raw", "vendor":{"x":1} }"#;
    add(
        &mut session,
        Content::raw_message(raw_wire.to_vec()).unwrap(),
    );
    let first = session.submit(settings()).unwrap();
    let mut peer =
        CompletionSession::new(history.view(), host.tool_catalog(false), 1, |_| {}).unwrap();
    add(&mut peer, msg(Role::User, "peer"));
    let second = peer.submit(settings()).unwrap();
    assert!(adapter.enqueue(session.admit_next().unwrap()).is_ok());
    assert!(adapter.enqueue(peer.admit_next().unwrap()).is_ok());
    assert_eq!(adapter.queued(), 2);
    assert_eq!(adapter.in_flight_bytes(), 0);
    adapter.pump(0).unwrap();
    assert_eq!(adapter.in_flight(), 1);
    assert_eq!(adapter.queued(), 1);
    eprintln!(
        "http completion: one queued capability retains 0 serialized request bytes; one in-flight request occupies {} serialized bytes",
        adapter.in_flight_bytes()
    );
    let deadline = Instant::now() + Duration::from_secs(3);
    let event = loop {
        if let Some(event) = server_events(server)
            .into_iter()
            .find(|e| matches!(field(e,"kind"),Reply::Str(s) if s == "request"))
        {
            break event;
        }
        assert!(Instant::now() < deadline);
    };
    let Reply::Bytes(body) = field(&event, "body") else {
        panic!("no body")
    };
    let payload: Value = serde_json::from_slice(body).unwrap();
    assert!(
        body.windows(raw_wire.len())
            .any(|window| window == raw_wire)
    );
    assert_eq!(
        payload,
        json!({"model":"fixture","max_tokens":42,"messages":[{"role":"user","content":"question"},{"role":"assistant","content":"looking","tool_calls":[{"id":"a","type":"function","function":{"name":"read","arguments":"{}"}},{"id":"b","type":"function","function":{"name":"find","arguments":"{}"}}]},{"role":"tool","tool_call_id":"b","content":"second"},{"role":"tool","tool_call_id":"a","content":"first"},{"role":"assistant","content":"raw","vendor":{"x":1}}]})
    );
    let Reply::Str(id) = field(&event, "id") else {
        panic!("no id")
    };
    call(
        "http:server_reply",
        &[
            Arg::Str(id.clone()),
            Arg::Int(200),
            Arg::Nil,
            Arg::Str(
                r#"{"choices":[{"message":{"role":"assistant","content":"done","vendor_extension":{"x":1}},"finish_reason":"stop"}]}"#.into(),
            ),
        ],
    )
    .unwrap();
    loop {
        adapter.pump(1).unwrap();
        if let Ok(result) = first.try_recv() {
            let Settlement::Completed(Ok(reply)) = result else {
                panic!("expected completion")
            };
            assert_eq!(reply.content, "done");
            assert_eq!(
                reply.raw_message.as_deref(),
                Some(r#"{"role":"assistant","content":"done","vendor_extension":{"x":1}}"#)
            );
            let raw: Value = serde_json::from_str(reply.raw_message.as_deref().unwrap()).unwrap();
            assert_eq!(
                raw,
                json!({"role":"assistant", "content":"done", "vendor_extension":{"x":1}})
            );
            break;
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(adapter.in_flight(), 1);
    assert!(adapter.cancel(second.correlation()));
    assert_eq!(second.recv().unwrap(), Settlement::Cancelled);
    loop {
        adapter.pump(1).unwrap();
        if adapter.in_flight() == 0 {
            break;
        }
        assert!(Instant::now() < deadline);
    }
    assert_eq!(adapter.in_flight_bytes(), 0);
    let mut third =
        CompletionSession::new(history.view(), host.tool_catalog(true), 1, |_| {}).unwrap();
    add(&mut third, msg(Role::User, "third"));
    let mut enabled = settings();
    enabled.tools_enabled = true;
    let failure = third.submit(enabled).unwrap();
    assert!(adapter.enqueue(third.admit_next().unwrap()).is_ok());
    adapter.pump(0).unwrap();
    let event = loop {
        let found = server_events(server).into_iter().find(|e| {
            if !matches!(field(e,"kind"),Reply::Str(s) if s == "request") {
                return false;
            }
            matches!(field(e,"body"),Reply::Bytes(b) if b.windows(5).any(|w| w == b"third"))
        });
        if let Some(event) = found {
            break event;
        }
        assert!(Instant::now() < deadline);
    };
    let Reply::Bytes(body) = field(&event, "body") else {
        panic!("no body")
    };
    let payload: Value = serde_json::from_slice(body).unwrap();
    let expected_tools: Value =
        serde_json::from_str(&host.tool_catalog(true).model_tools_wire(true)).unwrap();
    assert_eq!(payload["tools"], expected_tools);
    assert_eq!(payload["tool_choice"], "auto");
    let Reply::Str(id) = field(&event, "id") else {
        panic!("no id")
    };
    call(
        "http:server_reply",
        &[
            Arg::Str(id.clone()),
            Arg::Int(503),
            Arg::Nil,
            Arg::Str("provider unavailable".into()),
        ],
    )
    .unwrap();
    loop {
        adapter.pump(1).unwrap();
        if let Ok(result) = failure.try_recv() {
            assert_eq!(
                result,
                Settlement::Completed(Err("gateway HTTP 503: provider unavailable".into()))
            );
            break;
        }
        assert!(Instant::now() < deadline);
    }
    assert!(parse_reply(br#"{"choices":["#).is_err());
    let empty = CompletionSession::new(
        history.view(),
        crate::catalog::intern(json!({"tools":[]})),
        1,
        |_| {},
    )
    .unwrap();
    let mut enabled = settings();
    enabled.tools_enabled = true;
    let empty_ticket = empty.submit(enabled).unwrap();
    let empty_call = empty.admit_next().unwrap();
    let rendered = empty_call
        .with_request(|history, catalog, settings| render(history, catalog, settings, 4096))
        .unwrap()
        .unwrap();
    let value: Value = serde_json::from_slice(&rendered).unwrap();
    assert!(value.get("tools").is_none());
    assert!(value.get("tool_choice").is_none());
    assert!(empty_call.cancel());
    assert_eq!(empty_ticket.recv().unwrap(), Settlement::Cancelled);
    transport_error_fixture(true);
    transport_error_fixture(false);
    drop(adapter);
    let mut wide = HttpCompletionAdapter::open(HttpCompletionConfig {
        url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
        headers: vec![],
        slots: 2,
        max_queued: 2,
        max_request_bytes: 4096,
        max_response_bytes: 4096,
        timeout_ms: 2000,
    })
    .unwrap();
    let mut left =
        CompletionSession::new(history.view(), host.tool_catalog(false), 1, |_| {}).unwrap();
    let mut right =
        CompletionSession::new(history.view(), host.tool_catalog(false), 1, |_| {}).unwrap();
    add(&mut left, msg(Role::User, "left"));
    add(&mut right, msg(Role::User, "right"));
    let left_result = left.submit(settings()).unwrap();
    let right_result = right.submit(settings()).unwrap();
    assert!(wide.enqueue(left.admit_next().unwrap()).is_ok());
    assert!(wide.enqueue(right.admit_next().unwrap()).is_ok());
    wide.pump(0).unwrap();
    let mut requests = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while requests.len() < 2 {
        requests.extend(server_events(server).into_iter().filter(|event| {
            if !matches!(field(event,"kind"),Reply::Str(kind) if kind == "request") { return false; }
            matches!(field(event,"body"), Reply::Bytes(body) if body.windows(4).any(|w| w == b"left") || body.windows(5).any(|w| w == b"right"))
        }));
        assert!(Instant::now() < deadline);
    }
    for request in requests.into_iter().rev() {
        let Reply::Bytes(body) = field(&request, "body") else {
            panic!("no body")
        };
        let payload: Value = serde_json::from_slice(body).unwrap();
        let text = payload["messages"][0]["content"].as_str().unwrap();
        let Reply::Str(id) = field(&request, "id") else {
            panic!("no id")
        };
        let reply = json!({"choices":[{"message":{"role":"assistant","content":text},"finish_reason":"stop"}]}).to_string();
        call(
            "http:server_reply",
            &[
                Arg::Str(id.clone()),
                Arg::Int(200),
                Arg::Nil,
                Arg::Str(reply),
            ],
        )
        .unwrap();
    }
    let mut responses = Vec::new();
    while responses.len() < 2 {
        wide.pump(1).unwrap();
        for ticket in [&left_result, &right_result] {
            if let Ok(result) = ticket.try_recv() {
                responses.push(result);
            }
        }
        assert!(Instant::now() < deadline);
    }
    assert!(
        responses.contains(&Settlement::Completed(Ok(CompletionReply {
            raw_message: Some(r#"{"content":"left","role":"assistant"}"#.into()),
            content: "left".into(),
            finish_reason: "stop".into(),
            ..CompletionReply::default()
        })))
    );
    assert!(
        responses.contains(&Settlement::Completed(Ok(CompletionReply {
            raw_message: Some(r#"{"content":"right","role":"assistant"}"#.into()),
            content: "right".into(),
            finish_reason: "stop".into(),
            ..CompletionReply::default()
        })))
    );
    drop(wide);
    drop(call("http:stop", &[Arg::Int(server)]));
}

#[test]
fn http_completion_close_waits_for_terminal_cancellation() {
    let server = int(call(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
        ])],
    )
    .unwrap());
    let port = int(call("http:port", &[Arg::Int(server)]).unwrap());
    let mut adapter = HttpCompletionAdapter::open(HttpCompletionConfig {
        url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
        headers: vec![],
        slots: 1,
        max_queued: 2,
        max_request_bytes: 4096,
        max_response_bytes: 4096,
        timeout_ms: 2000,
    })
    .unwrap();
    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: 128,
        max_references: 1,
    });
    let host = CliDispatch::new(Server::new(ServerConfig::default()));
    let session =
        CompletionSession::new(history.view(), host.tool_catalog(false), 3, |_| {}).unwrap();
    let active = session.submit(settings()).unwrap();
    let queued = session.submit(settings()).unwrap();
    assert!(adapter.enqueue(session.admit_next().unwrap()).is_ok());
    assert!(adapter.enqueue(session.admit_next().unwrap()).is_ok());
    adapter.pump(0).unwrap();
    assert_eq!(adapter.in_flight(), 1);
    assert_eq!(adapter.queued(), 1);
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if server_events(server)
            .into_iter()
            .any(|event| matches!(field(&event,"kind"),Reply::Str(kind) if kind == "request"))
        {
            break;
        }
        assert!(Instant::now() < deadline);
    }
    adapter.close();
    assert_eq!(active.recv().unwrap(), Settlement::Cancelled);
    assert_eq!(queued.recv().unwrap(), Settlement::Cancelled);
    assert_eq!(adapter.queued(), 0);
    assert_eq!(adapter.in_flight(), 1);
    let rejected = session.submit(settings()).unwrap();
    let request = session.admit_next().unwrap();
    assert!(adapter.enqueue(request.clone()).is_err());
    assert!(request.cancel());
    assert_eq!(rejected.recv().unwrap(), Settlement::Cancelled);
    while adapter.in_flight() > 0 {
        adapter.pump(5).unwrap();
        assert!(Instant::now() < deadline);
    }
    assert_eq!(adapter.in_flight_bytes(), 0);
    assert!(adapter.take_cleanup_errors().is_empty());
    adapter.close_pool().unwrap();
    drop(call("http:stop", &[Arg::Int(server)]));
}

#[test]
fn http_completion_teardown_waits_for_terminal_event() {
    use crate::hosted::HostedSession;
    use crate::hosted::children::HostedChildren;
    use crate::hosted::driver::HostedDriver;
    use crate::subagent::{SubagentConfig, register_hosted_subagent_tool};
    use std::sync::{Arc, Mutex};

    let server = int(call(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
        ])],
    )
    .unwrap());
    let port = int(call("http:port", &[Arg::Int(server)]).unwrap());
    let mut adapter = HttpCompletionAdapter::open(HttpCompletionConfig {
        url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
        headers: vec![],
        slots: 1,
        max_queued: 2,
        max_request_bytes: 4096,
        max_response_bytes: 4096,
        timeout_ms: 2000,
    })
    .unwrap();

    let (wake_tx, wake_rx) = std::sync::mpsc::channel();
    let child_wake = wake_tx.clone();
    let (queue, mut children) = HostedChildren::new(1, move || {
        let _ = child_wake.send(());
    });
    let mut driver = HostedDriver::new(1, move || {
        let _ = wake_tx.send(());
    });
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    register_hosted_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)), queue);

    let receipt: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"http child"})),
    )
    .unwrap();
    let id = receipt["task_id"].as_str().unwrap();
    let task: crate::AgentHandle = id.parse().unwrap();
    wake_rx.recv_timeout(Duration::from_secs(2)).unwrap();

    let captured = Arc::new(Mutex::new(None));
    let slot = Arc::clone(&captured);
    assert!(children.admit_next(&mut driver, |start| {
        start.teardown.attach();
        *slot.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    let teardown = captured.lock().unwrap().take().unwrap();

    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: 128,
        max_references: 1,
    });
    let mut session =
        CompletionSession::new(history.view(), parent.tool_catalog(false), 2, |_| {}).unwrap();
    session.set_teardown(teardown);

    // Queued completion cancelled before client_start confirms immediately.
    let queued = session.submit(settings()).unwrap();
    assert!(adapter.enqueue(session.admit_next().unwrap()).is_ok());
    assert!(adapter.cancel(queued.correlation()));
    assert_eq!(queued.recv().unwrap(), Settlement::Cancelled);
    assert_eq!(adapter.queued(), 0);
    assert_eq!(adapter.in_flight(), 0);

    // Active HTTP flight stays unconfirmed after cancel until terminal event.
    let active = session.submit(settings()).unwrap();
    assert!(adapter.enqueue(session.admit_next().unwrap()).is_ok());
    adapter.pump(0).unwrap();
    assert_eq!(adapter.in_flight(), 1);
    let deadline = Instant::now() + Duration::from_secs(2);
    loop {
        if server_events(server)
            .into_iter()
            .any(|event| matches!(field(&event, "kind"), Reply::Str(kind) if kind == "request"))
        {
            break;
        }
        assert!(Instant::now() < deadline);
    }

    parent.tasks().cancel_task(id).unwrap();
    assert!(children.cancel_next(&mut driver));
    assert!(adapter.cancel(active.correlation()));
    assert_eq!(active.recv().unwrap(), Settlement::Cancelled);
    assert_eq!(adapter.in_flight(), 1);
    assert!(
        children.drain_confirmed().is_empty(),
        "child confirmed before HTTP terminal event"
    );
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"blocked"}))
            .contains("capacity")
    );

    while adapter.in_flight() > 0 {
        adapter.pump(5).unwrap();
        assert!(Instant::now() < deadline);
    }
    assert_eq!(children.drain_confirmed(), vec![task]);
    assert!(children.drain_confirmed().is_empty());
    assert!(children.confirm_teardown(task));
    assert!(!children.confirm_teardown(task));
    assert!(
        serde_json::from_str::<Value>(
            &parent.call_tool("spawn_agent", &json!({"task_instructions":"after reclaim"}))
        )
        .is_ok()
    );

    adapter.close_pool().unwrap();
    drop(call("http:stop", &[Arg::Int(server)]));
}
