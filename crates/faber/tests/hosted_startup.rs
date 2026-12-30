use faber_cli::agent::{AgentOptions, hosted::prepare_hosted};
use faber_compiler_host::history::{Content, Role};
use faber_compiler_host::{AgentTool, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, AtomicUsize, Ordering},
    mpsc,
};
use std::time::{Duration, Instant};

struct Echo(Arc<AtomicUsize>);
impl AgentTool for Echo {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "host_echo".into(),
            description: "fixture echo".into(),
            input_schema: json!({"type":"object"}),
            annotations: ToolAnnotations::read_only("echo"),
        }
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok("fixture echo".into())
    }
}
fn request(stream: TcpStream) -> (TcpStream, Value) {
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut reader = BufReader::new(stream);
    let mut length = 0;
    let mut authorized = false;
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':')
            && key.eq_ignore_ascii_case("content-length")
        {
            length = value.trim().parse().unwrap();
        }
        if let Some((key, value)) = line.split_once(':')
            && key.eq_ignore_ascii_case("authorization")
        {
            authorized = value.trim() == "Bearer fixture-secret";
        }
    }
    assert!(authorized);
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    (reader.into_inner(), serde_json::from_slice(&body).unwrap())
}
fn reply(mut stream: TcpStream, message: Value) {
    let body = json!({"choices":[{"message":message,"finish_reason":"stop"}]}).to_string();
    write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",body.len(),body).unwrap();
}
fn call(id: &str, name: &str, args: Value) -> Value {
    json!({"id":id,"type":"function","function":{"name":name,"arguments":args.to_string()}})
}

#[test]
fn hosted_startup_scripted_scoped_services_and_child() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("hello.txt"), "workspace fixture").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();
    let server = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut root_count = 0;
        let mut child_count = 0;
        let mut root_done = false;
        let mut root_history = Value::Null;
        let mut child_history = Value::Null;
        while !root_done || child_count < 2 {
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && Instant::now() < deadline =>
                {
                    std::thread::yield_now();
                    continue;
                }
                Err(error) => panic!("gateway accept: {error}"),
            };
            let (stream, body) = request(stream);
            let is_child = body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .any(|m| m["role"] == "user" && m["content"] == "child task");
            if is_child {
                child_count += 1;
                if child_count == 1 {
                    let names: Vec<_> = body["tools"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter_map(|v| v["function"]["name"].as_str())
                        .collect();
                    assert_eq!(names, vec!["host_echo"]);
                    reply(
                        stream,
                        json!({"role":"assistant","content":null,"tool_calls":[call("child-echo","host_echo",json!({})),call("child-denied","read_file",json!({"path":"hello.txt"}))]}),
                    );
                } else {
                    child_history = body;
                    reply(
                        stream,
                        json!({"role":"assistant","content":"child complete"}),
                    );
                }
            } else {
                root_count += 1;
                if root_count == 1 {
                    assert_eq!(body["model"], "fixture");
                    assert_eq!(body["messages"][1]["role"], "user");
                    assert_eq!(body["messages"][1]["content"], "root task");
                    assert!(
                        body["messages"][0]["content"]
                            .as_str()
                            .unwrap()
                            .contains("--model=decoy")
                    );
                    reply(
                        stream,
                        json!({"role":"assistant","content":null,"tool_calls":[call("compile","faber_check_source",json!({"source":"main { let signed x ← 1 }"})),call("echo","host_echo",json!({})),call("read","read_file",json!({"path":"hello.txt"})),call("spawn","spawn_agent",json!({"task_instructions":"child task","allowed_tools":["host_echo"],"read_only":true}))]}),
                    );
                } else {
                    if body.to_string().contains("child complete") {
                        root_history = body;
                        root_done = true;
                        reply(
                            stream,
                            json!({"role":"assistant","content":"root complete"}),
                        );
                    } else {
                        reply(
                            stream,
                            json!({"role":"assistant","content":"waiting for child"}),
                        );
                    }
                }
            }
        }
        (root_history, child_history)
    });
    let options = AgentOptions {
        roots: vec![dir.path().to_path_buf()],
        argv: vec![
            format!("--gateway=http://{address}/v1"),
            "--model=fixture".into(),
            "--api-key=fixture-secret".into(),
            "--system".into(),
            "--model=decoy".into(),
            "--read-only".into(),
            "root task".into(),
        ],
        ..AgentOptions::default()
    };
    let agent = prepare_hosted(options).unwrap();
    let history_access = agent.history_access();
    let dispatch = agent.dispatch().clone();
    let count = Arc::new(AtomicUsize::new(0));
    agent
        .dispatch()
        .register_tool(Arc::new(Echo(Arc::clone(&count))));
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_after = Arc::clone(&cancel);
    let (finished, done) = mpsc::channel();
    let watchdog = std::thread::spawn(move || {
        if done.recv_timeout(Duration::from_secs(6)).is_err() {
            cancel_after.store(true, Ordering::Release);
        }
    });
    let output = agent.run_with_cancel(cancel).unwrap();
    let _ = finished.send(());
    watchdog.join().unwrap();
    assert_eq!(output.session.result, Ok(0), "{}", output.session.stderr);
    assert_eq!(output.session.stdout.trim(), "root complete");
    let (root, child) = server.join().unwrap();
    let root_text = root.to_string();
    let compile = root["messages"]
        .as_array()
        .unwrap()
        .iter()
        .find(|message| message["tool_call_id"] == "compile")
        .unwrap();
    assert!(!compile["content"].as_str().unwrap().starts_with("error:"));
    assert!(root_text.contains("workspace fixture"));
    assert!(root_text.contains("fixture echo"));
    assert!(!root_text.contains("fixture-secret"));
    let child_text = child.to_string();
    assert!(child_text.contains("fixture echo"));
    assert!(child_text.contains("unknown MCP tool"));
    assert_eq!(count.load(Ordering::SeqCst), 2);
    let snapshot = history_access.snapshot();
    let tool_ref = snapshot
        .iter()
        .find_map(|(reference, content)| match content {
            Content::RawMessage {
                role: Role::Tool, ..
            } => Some(reference),
            _ => None,
        })
        .unwrap();
    let query = json!({"action":"read", "reference":tool_ref.raw()});
    assert!(
        dispatch
            .call_tool("history_lookup", &query)
            .starts_with("error:")
    );
    history_access.grant_result(tool_ref);
    assert!(
        !dispatch
            .call_tool("history_lookup", &query)
            .starts_with("error:")
    );
    history_access.revoke_result(tool_ref);
    assert!(
        dispatch
            .call_tool("history_lookup", &query)
            .starts_with("error:")
    );
    let cancelled = prepare_hosted(AgentOptions {
        roots: vec![dir.path().to_path_buf()],
        argv: vec![
            "--gateway".into(),
            format!("http://{address}/v1"),
            "--no-tools".into(),
            "cancelled task".into(),
        ],
        ..AgentOptions::default()
    })
    .unwrap();
    let stopped = cancelled
        .run_with_cancel(Arc::new(AtomicBool::new(true)))
        .unwrap();
    assert_eq!(
        stopped.session.result,
        Err("hosted session cancelled".into())
    );
    assert_eq!(stopped.unconfirmed_http, 0);
}

type AsyncDone = Box<dyn FnOnce(Result<String, String>) + Send>;

struct GateTool {
    pending: Arc<Mutex<HashMap<String, AsyncDone>>>,
    started: mpsc::Sender<String>,
}
impl AgentTool for GateTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "gate_async".into(),
            description: "async gate fixture".into(),
            input_schema: json!({"type":"object","properties":{"label":{"type":"string"}},"required":["label"]}),
            annotations: ToolAnnotations::read_only("gate"),
        }
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Err("expected hosted async path".into())
    }
    fn supports_hosted_async(&self) -> bool {
        true
    }
    fn start_hosted_async(&self, _: ToolCtx, args: Value, complete: AsyncDone) {
        let label = args["label"].as_str().unwrap_or_default().to_owned();
        self.pending.lock().unwrap().insert(label.clone(), complete);
        let _ = self.started.send(label);
    }
}

fn task_id_for_call(body: &Value, call_id: &str) -> Option<String> {
    body["messages"]
        .as_array()?
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == call_id)
        .and_then(|m| serde_json::from_str::<Value>(m["content"].as_str()?).ok())
        .and_then(|v| v["task_id"].as_str().map(str::to_owned))
}

fn tool_content<'a>(body: &'a Value, call_id: &str) -> Option<&'a str> {
    body["messages"]
        .as_array()?
        .iter()
        .find(|m| m["role"] == "tool" && m["tool_call_id"] == call_id)
        .and_then(|m| m["content"].as_str())
}

fn notification_count(body: &Value, task_id: &str) -> usize {
    let prefix = format!("[Task {task_id} (");
    body["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|m| {
            m["role"] == "user"
                && m["content"]
                    .as_str()
                    .is_some_and(|text| text.contains(&prefix))
        })
        .count()
}

fn has_tool_result(body: &Value, call_id: &str) -> bool {
    tool_content(body, call_id).is_some()
}

#[test]
fn hosted_reclaims_confirmed_child_slots_and_holds_pending_backend() {
    const CANCEL_CYCLES: usize = 35;
    const PARK_COUNT: usize = 31;

    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    let pending: Arc<Mutex<HashMap<String, AsyncDone>>> = Arc::new(Mutex::new(HashMap::new()));
    let pending_srv = Arc::clone(&pending);
    let (started_tx, started_rx) = mpsc::channel::<String>();

    let server = std::thread::spawn(move || {
        enum Phase {
            CancelSpawn(usize),
            CancelWaitId(usize),
            CancelWaitStarted(usize, String),
            CancelWaitCancelled(usize, String),
            CancelWaitSettled(usize, String),
            FinalWaitId,
            FinalWaitDone(String),
            HoldWaitId,
            HoldWaitStarted(String),
            HoldWaitCancelled(String),
            HoldWaitSettled(String),
            ParkWaitReceipts(String),
            OverflowCheck(String, Vec<String>),
            RetryAttempt(String, Vec<String>, usize),
            DrainWait(Vec<String>),
        }

        let deadline = Instant::now() + Duration::from_secs(20);
        let mut phase = Phase::CancelSpawn(0);
        let mut started_set = std::collections::HashSet::<String>::new();
        let mut parked_root: Option<(TcpStream, Value)> = None;
        let mut tracked_ids = Vec::<String>::new();
        let mut release_all_parks = false;
        let mut final_body = Value::Null;
        let mut overflow_verified = false;
        let mut retry_verified = false;
        let mut done = false;

        let release_label = |label: &str| {
            let done_cb = pending_srv.lock().unwrap().remove(label);
            if let Some(cb) = done_cb {
                cb(Ok(format!("gate-ok:{label}")));
                true
            } else {
                false
            }
        };
        let release_parks = || {
            let mut guard = pending_srv.lock().unwrap();
            let keys: Vec<String> = guard
                .keys()
                .filter(|k| k.starts_with("park-") || k == &"after-release")
                .cloned()
                .collect();
            for k in keys {
                if let Some(cb) = guard.remove(&k) {
                    cb(Ok(format!("gate-ok:{k}")));
                }
            }
        };

        while !done {
            assert!(Instant::now() < deadline, "fixture server timed out");
            while let Ok(label) = started_rx.try_recv() {
                started_set.insert(label);
            }
            if release_all_parks {
                release_parks();
            }

            // Resume parked root request once its target child's async gate started.
            if let Some((stream, body)) = parked_root.take() {
                match &phase {
                    Phase::CancelWaitStarted(i, task_id) => {
                        let label = format!("cycle-{i}");
                        if started_set.contains(&label) {
                            let tid = task_id.clone();
                            let i = *i;
                            reply(
                                stream,
                                json!({"role":"assistant","content":null,"tool_calls":[
                                    call(&format!("cancel-{i}"), "task_cancel", json!({"task_id": tid}))
                                ]}),
                            );
                            phase = Phase::CancelWaitCancelled(i, tid);
                        } else {
                            parked_root = Some((stream, body));
                        }
                    }
                    Phase::HoldWaitStarted(task_id) => {
                        if started_set.contains("hold-capacity") {
                            let tid = task_id.clone();
                            reply(
                                stream,
                                json!({"role":"assistant","content":null,"tool_calls":[
                                    call("cancel-hold", "task_cancel", json!({"task_id": tid}))
                                ]}),
                            );
                            phase = Phase::HoldWaitCancelled(tid);
                        } else {
                            parked_root = Some((stream, body));
                        }
                    }
                    _ => unreachable!("unexpected parked root phase"),
                }
            }

            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                Err(error) => panic!("gateway accept: {error}"),
            };
            let (stream, body) = request(stream);
            let prompt = body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["role"] == "user")
                .and_then(|m| m["content"].as_str())
                .unwrap_or_default()
                .to_owned();

            if prompt != "long-session-root" {
                let has_tool = body["messages"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|m| m["role"] == "tool");
                if !has_tool && prompt != "final-child" {
                    reply(
                        stream,
                        json!({"role":"assistant","content":null,"tool_calls":[
                            call(&format!("gate-{prompt}"), "gate_async", json!({"label": prompt}))
                        ]}),
                    );
                } else {
                    reply(
                        stream,
                        json!({"role":"assistant","content":format!("child-done:{prompt}")}),
                    );
                }
                continue;
            }

            // Root request state machine.
            for id in &tracked_ids {
                let count = notification_count(&body, id);
                assert!(count <= 1, "duplicate notification for task {id}: {count}");
            }

            match phase {
                Phase::CancelSpawn(i) => {
                    reply(
                        stream,
                        json!({"role":"assistant","content":null,"tool_calls":[
                            call(&format!("spawn-{i}"), "spawn_agent", json!({
                                "task_instructions": format!("cycle-{i}"),
                                "allowed_tools": ["gate_async"],
                                "read_only": true,
                                "notify_on_completion": true,
                                "max_agent_turns": 4
                            }))
                        ]}),
                    );
                    phase = Phase::CancelWaitId(i);
                }
                Phase::CancelWaitId(i) => {
                    let task_id = task_id_for_call(&body, &format!("spawn-{i}"))
                        .unwrap_or_else(|| panic!("missing task_id for cycle {i}: {body}"));
                    tracked_ids.push(task_id.clone());
                    let label = format!("cycle-{i}");
                    if started_set.contains(&label) {
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls":[
                                call(&format!("cancel-{i}"), "task_cancel", json!({"task_id": task_id}))
                            ]}),
                        );
                        phase = Phase::CancelWaitCancelled(i, task_id);
                    } else {
                        parked_root = Some((stream, body));
                        phase = Phase::CancelWaitStarted(i, task_id);
                    }
                }
                Phase::CancelWaitStarted(..) => unreachable!("root already parked"),
                Phase::CancelWaitCancelled(i, task_id) => {
                    assert!(
                        has_tool_result(&body, &format!("cancel-{i}")),
                        "expected cancel-{i} result"
                    );
                    let label = format!("cycle-{i}");
                    assert!(release_label(&label), "gate {label} was not pending");
                    if notification_count(&body, &task_id) == 1 {
                        phase = if i + 1 < CANCEL_CYCLES {
                            reply(
                                stream,
                                json!({"role":"assistant","content":null,"tool_calls":[
                                    call(&format!("spawn-{}", i + 1), "spawn_agent", json!({
                                        "task_instructions": format!("cycle-{}", i + 1),
                                        "allowed_tools": ["gate_async"],
                                        "read_only": true,
                                        "notify_on_completion": true,
                                        "max_agent_turns": 4
                                    }))
                                ]}),
                            );
                            Phase::CancelWaitId(i + 1)
                        } else {
                            reply(
                                stream,
                                json!({"role":"assistant","content":null,"tool_calls":[
                                    call("spawn-final", "spawn_agent", json!({
                                        "task_instructions": "final-child",
                                        "allowed_tools": ["gate_async"],
                                        "read_only": true,
                                        "notify_on_completion": true,
                                        "max_agent_turns": 4
                                    }))
                                ]}),
                            );
                            Phase::FinalWaitId
                        };
                    } else {
                        reply(stream, json!({"role":"assistant","content":"waiting"}));
                        phase = Phase::CancelWaitSettled(i, task_id);
                    }
                }
                Phase::CancelWaitSettled(i, task_id) => {
                    if notification_count(&body, &task_id) == 1 {
                        if i + 1 < CANCEL_CYCLES {
                            let next = i + 1;
                            reply(
                                stream,
                                json!({"role":"assistant","content":null,"tool_calls":[
                                    call(&format!("spawn-{next}"), "spawn_agent", json!({
                                        "task_instructions": format!("cycle-{next}"),
                                        "allowed_tools": ["gate_async"],
                                        "read_only": true,
                                        "notify_on_completion": true,
                                        "max_agent_turns": 4
                                    }))
                                ]}),
                            );
                            phase = Phase::CancelWaitId(next);
                        } else {
                            reply(
                                stream,
                                json!({"role":"assistant","content":null,"tool_calls":[
                                    call("spawn-final", "spawn_agent", json!({
                                        "task_instructions": "final-child",
                                        "allowed_tools": ["gate_async"],
                                        "read_only": true,
                                        "notify_on_completion": true,
                                        "max_agent_turns": 4
                                    }))
                                ]}),
                            );
                            phase = Phase::FinalWaitId;
                        }
                    } else {
                        reply(stream, json!({"role":"assistant","content":"waiting"}));
                        phase = Phase::CancelWaitSettled(i, task_id);
                    }
                }
                Phase::FinalWaitId => {
                    let task_id = task_id_for_call(&body, "spawn-final")
                        .unwrap_or_else(|| panic!("missing task_id for final child: {body}"));
                    tracked_ids.push(task_id.clone());
                    if notification_count(&body, &task_id) == 1 {
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls":[
                                call("spawn-hold", "spawn_agent", json!({
                                    "task_instructions": "hold-capacity",
                                    "allowed_tools": ["gate_async"],
                                    "read_only": true,
                                    "notify_on_completion": true,
                                    "max_agent_turns": 4
                                }))
                            ]}),
                        );
                        phase = Phase::HoldWaitId;
                    } else {
                        reply(stream, json!({"role":"assistant","content":"waiting"}));
                        phase = Phase::FinalWaitDone(task_id);
                    }
                }
                Phase::FinalWaitDone(task_id) => {
                    if notification_count(&body, &task_id) == 1 {
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls":[
                                call("spawn-hold", "spawn_agent", json!({
                                    "task_instructions": "hold-capacity",
                                    "allowed_tools": ["gate_async"],
                                    "read_only": true,
                                    "notify_on_completion": true,
                                    "max_agent_turns": 4
                                }))
                            ]}),
                        );
                        phase = Phase::HoldWaitId;
                    } else {
                        reply(stream, json!({"role":"assistant","content":"waiting"}));
                        phase = Phase::FinalWaitDone(task_id);
                    }
                }
                Phase::HoldWaitId => {
                    let task_id = task_id_for_call(&body, "spawn-hold")
                        .unwrap_or_else(|| panic!("missing task_id for hold child: {body}"));
                    tracked_ids.push(task_id.clone());
                    if started_set.contains("hold-capacity") {
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls":[
                                call("cancel-hold", "task_cancel", json!({"task_id": task_id}))
                            ]}),
                        );
                        phase = Phase::HoldWaitCancelled(task_id);
                    } else {
                        parked_root = Some((stream, body));
                        phase = Phase::HoldWaitStarted(task_id);
                    }
                }
                Phase::HoldWaitStarted(..) => unreachable!("root already parked"),
                Phase::HoldWaitCancelled(task_id) => {
                    assert!(has_tool_result(&body, "cancel-hold"));
                    if notification_count(&body, &task_id) == 1 {
                        let calls: Vec<Value> = (0..PARK_COUNT)
                            .map(|j| {
                                call(
                                    &format!("spawn-park-{j}"),
                                    "spawn_agent",
                                    json!({
                                        "task_instructions": format!("park-{j}"),
                                        "allowed_tools": ["gate_async"],
                                        "read_only": true,
                                        "notify_on_completion": true,
                                        "max_agent_turns": 4
                                    }),
                                )
                            })
                            .collect();
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls": calls}),
                        );
                        phase = Phase::ParkWaitReceipts(task_id);
                    } else {
                        reply(stream, json!({"role":"assistant","content":"waiting"}));
                        phase = Phase::HoldWaitSettled(task_id);
                    }
                }
                Phase::HoldWaitSettled(task_id) => {
                    if notification_count(&body, &task_id) == 1 {
                        let calls: Vec<Value> = (0..PARK_COUNT)
                            .map(|j| {
                                call(
                                    &format!("spawn-park-{j}"),
                                    "spawn_agent",
                                    json!({
                                        "task_instructions": format!("park-{j}"),
                                        "allowed_tools": ["gate_async"],
                                        "read_only": true,
                                        "notify_on_completion": true,
                                        "max_agent_turns": 4
                                    }),
                                )
                            })
                            .collect();
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls": calls}),
                        );
                        phase = Phase::ParkWaitReceipts(task_id);
                    } else {
                        reply(stream, json!({"role":"assistant","content":"waiting"}));
                        phase = Phase::HoldWaitSettled(task_id);
                    }
                }
                Phase::ParkWaitReceipts(hold_id) => {
                    let mut wait_ids = Vec::with_capacity(PARK_COUNT + 1);
                    for j in 0..PARK_COUNT {
                        let tid = task_id_for_call(&body, &format!("spawn-park-{j}"))
                            .unwrap_or_else(|| panic!("missing park-{j} receipt: {body}"));
                        tracked_ids.push(tid.clone());
                        wait_ids.push(tid);
                    }
                    reply(
                        stream,
                        json!({"role":"assistant","content":null,"tool_calls":[
                            call("spawn-overflow", "spawn_agent", json!({
                                "task_instructions": "overflow",
                                "allowed_tools": ["gate_async"],
                                "read_only": true,
                                "notify_on_completion": true,
                                "max_agent_turns": 4
                            }))
                        ]}),
                    );
                    phase = Phase::OverflowCheck(hold_id, wait_ids);
                }
                Phase::OverflowCheck(hold_id, wait_ids) => {
                    let overflow = tool_content(&body, "spawn-overflow").unwrap();
                    assert!(
                        overflow.contains("hosted child capacity reached"),
                        "pending backend did not hold capacity: {overflow}"
                    );
                    overflow_verified = true;
                    assert!(
                        release_label("hold-capacity"),
                        "hold-capacity gate was not pending"
                    );
                    // Wait briefly for the owner loop wakeup to drain and confirm hold-capacity.
                    std::thread::sleep(Duration::from_millis(20));
                    reply(
                        stream,
                        json!({"role":"assistant","content":null,"tool_calls":[
                            call("spawn-retry-0", "spawn_agent", json!({
                                "task_instructions": "after-release",
                                "allowed_tools": ["gate_async"],
                                "read_only": true,
                                "notify_on_completion": true,
                                "max_agent_turns": 4
                            }))
                        ]}),
                    );
                    phase = Phase::RetryAttempt(hold_id, wait_ids, 0);
                }
                Phase::RetryAttempt(hold_id, mut wait_ids, attempt) => {
                    let call_id = format!("spawn-retry-{attempt}");
                    if let Some(tid) = task_id_for_call(&body, &call_id) {
                        tracked_ids.push(tid.clone());
                        wait_ids.push(tid);
                        retry_verified = true;
                        release_all_parks = true;
                        release_parks();
                        if wait_ids.iter().all(|id| notification_count(&body, id) == 1) {
                            final_body = body;
                            reply(
                                stream,
                                json!({"role":"assistant","content":"reclaim complete"}),
                            );
                            done = true;
                            phase = Phase::DrainWait(wait_ids);
                        } else {
                            reply(stream, json!({"role":"assistant","content":"waiting"}));
                            phase = Phase::DrainWait(wait_ids);
                        }
                    } else {
                        let content = tool_content(&body, &call_id).unwrap_or_default();
                        assert!(
                            attempt < 20 && content.contains("capacity"),
                            "retry failed after releasing held backend (attempt {attempt}): {content}"
                        );
                        std::thread::sleep(Duration::from_millis(10));
                        let next = attempt + 1;
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls":[
                                call(&format!("spawn-retry-{next}"), "spawn_agent", json!({
                                    "task_instructions": "after-release",
                                    "allowed_tools": ["gate_async"],
                                    "read_only": true,
                                    "notify_on_completion": true,
                                    "max_agent_turns": 4
                                }))
                            ]}),
                        );
                        phase = Phase::RetryAttempt(hold_id, wait_ids, next);
                    }
                }
                Phase::DrainWait(wait_ids) => {
                    release_parks();
                    if wait_ids.iter().all(|id| notification_count(&body, id) == 1) {
                        final_body = body;
                        reply(
                            stream,
                            json!({"role":"assistant","content":"reclaim complete"}),
                        );
                        done = true;
                    } else {
                        reply(stream, json!({"role":"assistant","content":"waiting"}));
                    }
                    phase = Phase::DrainWait(wait_ids);
                }
            }
        }
        assert!(overflow_verified);
        assert!(retry_verified);
        for id in &tracked_ids {
            assert_eq!(
                notification_count(&final_body, id),
                1,
                "expected exactly one notification for {id}"
            );
        }
        tracked_ids.len()
    });

    let options = AgentOptions {
        roots: vec![dir.path().to_path_buf()],
        argv: vec![
            format!("--gateway=http://{address}/v1"),
            "--model=fixture".into(),
            "--api-key=fixture-secret".into(),
            "--max-steps=300".into(),
            "--context-budget-chars=0".into(),
            "--read-only".into(),
            "long-session-root".into(),
        ],
        ..AgentOptions::default()
    };
    let agent = prepare_hosted(options).unwrap();
    agent.dispatch().register_tool(Arc::new(GateTool {
        pending: Arc::clone(&pending),
        started: started_tx,
    }));
    let cancel = Arc::new(AtomicBool::new(false));
    let cancel_after = Arc::clone(&cancel);
    let (finished, done_rx) = mpsc::channel();
    let watchdog = std::thread::spawn(move || {
        if done_rx.recv_timeout(Duration::from_secs(20)).is_err() {
            cancel_after.store(true, Ordering::Release);
        }
    });
    let output = agent.run_with_cancel(cancel).unwrap();
    let _ = finished.send(());
    watchdog.join().unwrap();
    let total_children = server.join().unwrap();
    assert_eq!(total_children, CANCEL_CYCLES + 1 + 1 + PARK_COUNT + 1);
    assert_eq!(output.session.result, Ok(0), "{}", output.session.stderr);
    assert_eq!(output.session.stdout.trim(), "reclaim complete");
    assert!(output.unconfirmed_children.is_empty());
    assert_eq!(output.unconfirmed_plugins, 0);
    assert_eq!(output.unconfirmed_http, 0);
    assert!(output.tasks_confirmed);
    assert!(output.shutdown_errors.is_empty());
}

struct BlockingTool {
    entered: mpsc::Sender<()>,
    release: Mutex<mpsc::Receiver<()>>,
    finished: mpsc::Sender<()>,
    runs: Arc<AtomicUsize>,
}
impl AgentTool for BlockingTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "blocking_gate".into(),
            description: "blocking gate fixture".into(),
            input_schema: json!({"type":"object"}),
            annotations: ToolAnnotations::read_only("blocking gate"),
        }
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        self.runs.fetch_add(1, Ordering::SeqCst);
        let _ = self.entered.send(());
        let received = self
            .release
            .lock()
            .unwrap()
            .recv_timeout(Duration::from_secs(10));
        let _ = self.finished.send(());
        received
            .map(|()| "late-tool-result".into())
            .map_err(|_| "blocking gate timed out".into())
    }
}

#[test]
fn hosted_cancel_reports_unconfirmed_active_tool_and_child_without_leaking() {
    let dir = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    listener.set_nonblocking(true).unwrap();

    let (entered_tx, entered_rx) = mpsc::channel();
    let (release_tx, release_rx) = mpsc::channel();
    let (finished_tx, finished_rx) = mpsc::channel();
    let (child_id_tx, child_id_rx) = mpsc::channel();
    let (root_parked_tx, root_parked_rx) = mpsc::channel();
    let runs = Arc::new(AtomicUsize::new(0));

    let server = std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(15);
        let mut root_turns = 0usize;
        let mut followup_turns = 0usize;
        let mut followup_body = Value::Null;
        while followup_turns < 2 {
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && Instant::now() < deadline =>
                {
                    std::thread::sleep(Duration::from_millis(1));
                    continue;
                }
                Err(error) => panic!("gateway accept: {error}"),
            };
            let (stream, body) = request(stream);
            let prompt = body["messages"]
                .as_array()
                .unwrap()
                .iter()
                .find(|m| m["role"] == "user")
                .and_then(|m| m["content"].as_str())
                .unwrap_or_default()
                .to_owned();
            match prompt.as_str() {
                "cancel-during-active-tool" => {
                    root_turns += 1;
                    if root_turns == 1 {
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls":[
                                call("spawn-blocked", "spawn_agent", json!({
                                    "task_instructions": "blocked-child",
                                    "allowed_tools": ["blocking_gate"],
                                    "read_only": true,
                                    "notify_on_completion": true,
                                    "max_agent_turns": 4
                                }))
                            ]}),
                        );
                    } else {
                        if let Some(tid) = task_id_for_call(&body, "spawn-blocked") {
                            let _ = child_id_tx.send(tid);
                        }
                        reply(
                            stream,
                            json!({"role":"assistant","content":"waiting for child"}),
                        );
                        let _ = root_parked_tx.send(());
                    }
                }
                "blocked-child" => {
                    reply(
                        stream,
                        json!({"role":"assistant","content":null,"tool_calls":[
                            call("call-blocked", "blocking_gate", json!({}))
                        ]}),
                    );
                }
                "followup-root" => {
                    followup_turns += 1;
                    if followup_turns == 1 {
                        reply(
                            stream,
                            json!({"role":"assistant","content":null,"tool_calls":[
                                call("followup-echo", "host_echo", json!({}))
                            ]}),
                        );
                    } else {
                        followup_body = body;
                        reply(
                            stream,
                            json!({"role":"assistant","content":"followup complete"}),
                        );
                    }
                }
                other => panic!("unexpected prompt: {other}"),
            }
        }
        followup_body
    });

    let agent = prepare_hosted(AgentOptions {
        roots: vec![dir.path().to_path_buf()],
        argv: vec![
            format!("--gateway=http://{address}/v1"),
            "--model=fixture".into(),
            "--api-key=fixture-secret".into(),
            "--read-only".into(),
            "cancel-during-active-tool".into(),
        ],
        ..AgentOptions::default()
    })
    .unwrap();
    let root_dispatch = agent.dispatch().clone();
    agent.dispatch().register_tool(Arc::new(BlockingTool {
        entered: entered_tx,
        release: Mutex::new(release_rx),
        finished: finished_tx,
        runs: Arc::clone(&runs),
    }));

    let cancel = Arc::new(AtomicBool::new(false));
    let runner_cancel = Arc::clone(&cancel);
    let (done_tx, done_rx) = mpsc::channel();
    let runner = std::thread::spawn(move || {
        let _ = done_tx.send(agent.run_with_cancel(runner_cancel));
    });

    let child_task_id = child_id_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("spawn_agent receipt not observed");
    root_parked_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("root never parked");
    entered_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("blocking tool never started");

    let cancel_started = Instant::now();
    cancel.store(true, Ordering::Release);
    let output = done_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("run_with_cancel stalled on active blocking tool")
        .unwrap();
    let elapsed = cancel_started.elapsed();
    runner.join().unwrap();

    assert!(
        elapsed < Duration::from_secs(3),
        "run_with_cancel took too long to return after cancel: {elapsed:?}"
    );
    assert_eq!(
        output.session.result,
        Err("hosted session cancelled".into())
    );
    assert!(
        output.unconfirmed_plugins > 0,
        "expected unconfirmed_plugins > 0 while blocking tool is still running"
    );
    assert_eq!(output.unconfirmed_plugins, 1);
    assert_eq!(
        output.unconfirmed_children,
        vec![child_task_id.parse().unwrap()]
    );
    assert_eq!(output.unconfirmed_http, 0);
    assert!(!output.tasks_confirmed);
    assert!(output.shutdown_errors.is_empty());
    assert!(
        finished_rx.try_recv().is_err(),
        "blocking tool finished before test released it"
    );

    // Note: prepared.dispatch.with_hosted_inbox() creates a child Inner dropped at
    // the end of run(), so spawn_agent fails with "error: parent session closed".
    // Direct HostedChildQueue / HostedPluginPool post-close admission denial is
    // covered in faber-compiler-host::hosted::{children,plugins}::tests.
    let denied_child =
        root_dispatch.call_tool("spawn_agent", &json!({"task_instructions": "after-close"}));
    assert!(
        denied_child.starts_with("error:"),
        "expected post-close child admission to fail, got: {denied_child}"
    );

    // Release the still-running tool and confirm it settles cleanly without rerunning.
    release_tx.send(()).unwrap();
    finished_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("blocking tool did not settle after release");
    assert_eq!(runs.load(Ordering::SeqCst), 1);

    // Subsequent session starts clean and observes no leaked tool result or child ID.
    let followup = prepare_hosted(AgentOptions {
        roots: vec![dir.path().to_path_buf()],
        argv: vec![
            format!("--gateway=http://{address}/v1"),
            "--model=fixture".into(),
            "--api-key=fixture-secret".into(),
            "--read-only".into(),
            "followup-root".into(),
        ],
        ..AgentOptions::default()
    })
    .unwrap();
    let echo_count = Arc::new(AtomicUsize::new(0));
    followup
        .dispatch()
        .register_tool(Arc::new(Echo(Arc::clone(&echo_count))));
    let followup_cancel = Arc::new(AtomicBool::new(false));
    let followup_cancel_after = Arc::clone(&followup_cancel);
    let (followup_tx, followup_rx) = mpsc::channel();
    let watchdog = std::thread::spawn(move || {
        if followup_rx.recv_timeout(Duration::from_secs(6)).is_err() {
            followup_cancel_after.store(true, Ordering::Release);
        }
    });
    let followup_output = followup.run_with_cancel(followup_cancel).unwrap();
    let _ = followup_tx.send(());
    watchdog.join().unwrap();
    let followup_body = server.join().unwrap();

    assert_eq!(
        followup_output.session.result,
        Ok(0),
        "{}",
        followup_output.session.stderr
    );
    assert_eq!(followup_output.session.stdout.trim(), "followup complete");
    assert!(followup_output.unconfirmed_children.is_empty());
    assert_eq!(followup_output.unconfirmed_plugins, 0);
    assert_eq!(followup_output.unconfirmed_http, 0);
    assert!(followup_output.tasks_confirmed);
    assert!(followup_output.shutdown_errors.is_empty());
    assert_eq!(echo_count.load(Ordering::SeqCst), 1);
    let followup_text = followup_body.to_string();
    assert!(followup_text.contains("fixture echo"));
    assert!(!followup_text.contains("late-tool-result"));
    assert!(!followup_text.contains(&child_task_id));
}
