use faber_cli::agent::{AgentOptions, hosted::prepare_hosted};
use faber_compiler_host::history::{Content, Role};
use faber_compiler_host::{AgentTool, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{
    Arc,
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
