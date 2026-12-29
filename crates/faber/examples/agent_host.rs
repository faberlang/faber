//! A second host for the generated agent, driven by a local scripted gateway.
//! See `agent_host.md` for setup and process-wide limitations.

use faber_cli::agent::{AgentOptions, prepare};
use faber_compiler_host::{AgentTool, ToolCtx};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::Command;
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};
use std::thread;
use std::time::{Duration, Instant};

struct Echo(Arc<AtomicUsize>);
impl AgentTool for Echo {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "host_echo".into(),
            description: "Echo a synthetic host value".into(),
            input_schema: json!({"type":"object", "properties":{"text":{"type":"string"}}, "required":["text"]}),
            annotations: ToolAnnotations::read_only("Host echo"),
        }
    }
    fn call(&self, _: &ToolCtx, args: &Value) -> Result<String, String> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Ok(format!(
            "host:{}",
            args["text"].as_str().unwrap_or_default()
        ))
    }
}

fn request(stream: &mut TcpStream) -> Value {
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    let mut reader = BufReader::new(stream);
    let mut length = 0;
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':') {
            if key.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse().unwrap();
            }
        }
    }
    let mut body = vec![0; length];
    reader.read_exact(&mut body).unwrap();
    serde_json::from_slice(&body).unwrap()
}

fn reply(stream: &mut TcpStream, body: Value) {
    let body = body.to_string();
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
}

fn tool(id: &str, name: &str, args: Value) -> Value {
    json!({"id": id, "type":"function", "function":{"name":name, "arguments":args.to_string()}})
}

fn gateway(listener: TcpListener) -> Vec<Value> {
    listener.set_nonblocking(true).unwrap();
    let deadline = Instant::now() + Duration::from_secs(30);
    let mut requests = Vec::new();
    while requests.len() < 2 {
        let mut stream = match listener.accept() {
            Ok((stream, _)) => stream,
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                thread::sleep(Duration::from_millis(10));
                continue;
            }
            Err(e) => panic!("gateway accept: {e}"),
        };
        requests.push(request(&mut stream));
        let message = if requests.len() == 1 {
            json!({"role":"assistant", "content":null, "tool_calls":[
                tool("call_check", "faber_check_source", json!({"source":"main { let signed x ← 1 }"})),
                tool("call_echo", "host_echo", json!({"text":"fixture"})),
                tool("call_read", "read_file", json!({"path":"hello.txt"})),
                tool("call_write", "write_file", json!({"path":"denied.txt", "content":"no"})),
                tool("call_unknown", "missing_fixture_tool", json!({}))
            ]})
        } else {
            json!({"role":"assistant", "content":"scripted synthesis complete"})
        };
        reply(
            &mut stream,
            json!({"choices":[{"finish_reason":if requests.len() == 1 {"tool_calls"} else {"stop"}, "message":message}]}),
        );
    }
    requests
}

fn start_gateway() -> (String, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    (url, thread::spawn(move || gateway(listener)))
}

fn args(url: String, events: &std::path::Path) -> Vec<String> {
    vec![
        "--gateway".into(),
        url,
        "--model".into(),
        "fixture/model".into(),
        "--api-key".into(),
        "fixture-key".into(),
        "--events-file".into(),
        events.to_str().unwrap().into(),
        "--read-only".into(),
        "--max-steps".into(),
        "2".into(),
        "run scripted turn".into(),
    ]
}

fn verify_synthesis(events: &std::path::Path) {
    let text = std::fs::read_to_string(events).unwrap();
    let events: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect();
    let matches = events
        .iter()
        .filter(|event| event["type"] == "text" && event["text"] == "scripted synthesis complete")
        .count();
    assert_eq!(matches, 1);
    assert_eq!(events.iter().filter(|event| event["type"] == "max_steps_reached" && event["final_synthesis"] == true).count(), 1);
    for name in [
        "faber_check_source",
        "host_echo",
        "read_file",
        "write_file",
        "missing_fixture_tool",
    ] {
        assert_eq!(
            events
                .iter()
                .filter(|event| event["type"] == "tool_use" && event["name"] == name)
                .count(),
            1
        );
    }
}

fn verify(requests: &[Value], host: bool) {
    let tools = requests[0]["tools"].as_array().unwrap();
    for name in ["faber_check_source", "read_file"] {
        assert!(tools.iter().any(|t| t["function"]["name"] == name));
    }
    assert_eq!(
        tools.iter().any(|t| t["function"]["name"] == "host_echo"),
        host
    );
    assert!(!tools.iter().any(|t| t["function"]["name"] == "write_file"));
    assert!(requests[1].get("tools").is_none() || requests[1]["tools"] == json!([]));
    let messages = requests[1]["messages"].as_array().unwrap();
    let output = |id: &str| {
        let matches: Vec<_> = messages
            .iter()
            .filter(|m| m["role"] == "tool" && m["tool_call_id"] == id)
            .collect();
        assert_eq!(matches.len(), 1, "result count for {id}");
        matches[0]["content"].as_str().unwrap().to_owned()
    };
    let check: Value = serde_json::from_str(&output("call_check")).unwrap();
    assert_eq!(check["ok"], true);
    assert_eq!(check["error_count"], 0);
    if host {
        assert_eq!(output("call_echo"), "host:fixture");
    } else {
        assert!(output("call_echo").contains("unknown"));
    }
    assert_eq!(output("call_read"), "hello from fixture\n");
    assert!(output("call_write").contains("not available in read-only mode"));
    assert!(output("call_unknown").contains("unknown"));
}

fn main() {
    assert!(
        faber_gen_agent::is_available(),
        "generated agent sources are required"
    );
    let cli = std::env::args_os()
        .nth(1)
        .expect("pass the path to an agent-enabled faber-bare executable");
    if std::env::var_os("FABER_AGENT_FIXTURE_CHILD").is_none() {
        let cli = std::fs::canonicalize(cli).unwrap();
        let isolated = tempfile::tempdir().unwrap();
        let status = Command::new(std::env::current_exe().unwrap())
            .arg(cli)
            .env_clear()
            .env("HOME", isolated.path())
            .env("USERPROFILE", isolated.path())
            .env("FABER_AGENT_FIXTURE_CHILD", "1")
            .current_dir(isolated.path())
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    std::fs::write(workspace.path().join("hello.txt"), "hello from fixture\n").unwrap();
    assert!(
        prepare(AgentOptions {
            roots: vec![workspace.path().join("missing")],
            ..AgentOptions::default()
        })
        .is_err()
    );
    let events = workspace.path().join("host-events.jsonl");
    let (url, server) = start_gateway();
    let prepared = prepare(AgentOptions {
        roots: vec![workspace.path().into()],
        argv: args(url, &events),
        ..AgentOptions::default()
    })
    .unwrap();
    let count = Arc::new(AtomicUsize::new(0));
    prepared
        .dispatch()
        .register_tool(Arc::new(Echo(Arc::clone(&count))));
    assert_eq!(prepared.run().unwrap(), 0);
    assert_eq!(count.load(Ordering::SeqCst), 1);
    verify(&server.join().unwrap(), true);
    verify_synthesis(&events);
    assert!(!workspace.path().join("denied.txt").exists());
    // Reaching this point proves the embedding caller regained control.
    let events = workspace.path().join("cli-events.jsonl");
    let (url, server) = start_gateway();
    let status = Command::new(cli)
        .arg("agent")
        .arg("--root")
        .arg(workspace.path())
        .args(args(url, &events))
        .current_dir(workspace.path())
        .status()
        .unwrap();
    assert!(status.success());
    verify(&server.join().unwrap(), false);
    verify_synthesis(&events);
    assert!(!workspace.path().join("denied.txt").exists());
    println!("second host and CLI completed scripted turns");
}
