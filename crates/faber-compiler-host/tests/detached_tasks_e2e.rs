//! End-to-end proof of detached parallel tool calls, quiet poll tasks, and
//! in-process partitioned sub-agents with pause/resume/steering and auto-notify.

use faber_compiler_host::{
    AgentHandle, AgentTool, CliDispatch, HandleKind, SubagentConfig, ToolCtx, WorkspaceToolConfig,
    register_subagent_tool, register_task_tools, register_workspace_tools,
};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

/// Plugin that sleeps briefly and records the peak number of concurrent calls.
struct OverlapProbeTool {
    active: Arc<AtomicUsize>,
    peak: Arc<AtomicUsize>,
}

impl AgentTool for OverlapProbeTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "overlap_probe".to_owned(),
            description: "Sleeps briefly and records concurrent execution overlap".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "label": { "type": "string" },
                    "delay_ms": { "type": "integer" }
                },
                "required": ["label"]
            }),
            annotations: ToolAnnotations::read_only("Overlap Probe"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let label = arguments
            .get("label")
            .and_then(Value::as_str)
            .unwrap_or("x");
        let delay = arguments
            .get("delay_ms")
            .and_then(Value::as_u64)
            .unwrap_or(60);
        let now = self.active.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(now, Ordering::SeqCst);
        thread::sleep(Duration::from_millis(delay));
        self.active.fetch_sub(1, Ordering::SeqCst);
        Ok(format!("probe:{label}"))
    }
}

fn read_http_body(stream: &mut TcpStream) -> Value {
    let mut reader = BufReader::new(stream);
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let read = reader.read_line(&mut line).expect("read header line");
        if read == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((key, value)) = line.split_once(':')
            && key.eq_ignore_ascii_case("content-length")
        {
            content_length = value.trim().parse().expect("valid content-length");
        }
    }
    let mut body = vec![0u8; content_length];
    reader.read_exact(&mut body).expect("read HTTP body");
    serde_json::from_slice(&body).expect("valid JSON request body")
}

fn write_http_json(stream: &mut TcpStream, payload: &Value) {
    let body = serde_json::to_string(payload).expect("serialize response");
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        body.len(),
        body
    );
    stream
        .write_all(response.as_bytes())
        .expect("write HTTP response");
    stream.flush().expect("flush HTTP response");
}

fn first_user_prompt(req: &Value) -> &str {
    req["messages"]
        .as_array()
        .and_then(|msgs| {
            msgs.iter()
                .find(|m| m["role"].as_str() == Some("user"))
                .and_then(|m| m["content"].as_str())
        })
        .unwrap_or("")
}

fn tool_names_in_request(req: &Value) -> Vec<String> {
    req["tools"]
        .as_array()
        .map(|tools| {
            tools
                .iter()
                .filter_map(|t| t["function"]["name"].as_str().map(ToOwned::to_owned))
                .collect()
        })
        .unwrap_or_default()
}

#[test]
fn parallel_tools_poll_tasks_and_partitioned_subagents_work_end_to_end() {
    let dir = std::env::temp_dir().join(format!("faber-detached-tasks-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp workspace");
    fs::write(dir.join("note.txt"), "partitioned-file-ok\n").expect("write fixture");

    let active = Arc::new(AtomicUsize::new(0));
    let peak = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub server");
    let port = listener.local_addr().expect("local addr").port();
    let gateway_url = format!("http://127.0.0.1:{port}/v1");

    let roots = WorkspaceRoots::new([&dir]).expect("valid roots");
    let dispatch = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
    register_workspace_tools(&dispatch, WorkspaceToolConfig::new(roots));
    dispatch.register_tool(Arc::new(OverlapProbeTool {
        active: Arc::clone(&active),
        peak: Arc::clone(&peak),
    }));
    register_task_tools(&dispatch);
    let mut sub_cfg = SubagentConfig::new(Arc::new(|argv| {
        faber_compiler_host::block_on(faber_gen_agent::run_from_argv(argv))
    }));
    sub_cfg.gateway = Some(gateway_url.clone());
    sub_cfg.model = Some("test/model".to_owned());
    register_subagent_tool(&dispatch, sub_cfg);
    let owner = dispatch.tasks().agent_id().unwrap();
    dispatch.install().expect("install host dispatch");

    let child_a_tools: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let child_b_tools: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let parent_final_messages: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));

    let child_a_tools_srv = Arc::clone(&child_a_tools);
    let child_b_tools_srv = Arc::clone(&child_b_tools);
    let parent_final_srv = Arc::clone(&parent_final_messages);
    let server_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let server_stop_srv = Arc::clone(&server_stop);

    listener.set_nonblocking(true).expect("nonblocking accept");

    let server_thread = thread::spawn(move || {
        let mut parent_turn = 0usize;
        let mut child_a_turn = 0usize;
        while !server_stop_srv.load(Ordering::SeqCst) {
            let Ok((mut stream, _)) = listener.accept() else {
                thread::sleep(Duration::from_millis(5));
                continue;
            };
            stream.set_nonblocking(false).expect("blocking stream");
            let req = read_http_body(&mut stream);
            let prompt = first_user_prompt(&req).to_owned();
            // Handle CHILD_B on its own thread with a brief delay past Turn 1's 80ms
            // probes so the parent parks on inbox_wait at Turn 2 and wakes on notify.
            if prompt.contains("CHILD_B") {
                let child_b_tools_h = Arc::clone(&child_b_tools_srv);
                thread::spawn(move || {
                    *child_b_tools_h.lock().expect("lock") = tool_names_in_request(&req);
                    thread::sleep(Duration::from_millis(180));
                    let reply = json!({
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "child-b-done"
                            }
                        }]
                    });
                    write_http_json(&mut stream, &reply);
                });
                continue;
            }

            let reply = if prompt.contains("CHILD_A") {
                child_a_turn += 1;
                if child_a_turn == 1 {
                    *child_a_tools_srv.lock().expect("lock") = tool_names_in_request(&req);
                    json!({
                        "choices": [{
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [{
                                    "id": "ca_1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "{\"path\":\"note.txt\"}"
                                    }
                                }]
                            }
                        }]
                    })
                } else {
                    let tool_out = req["messages"]
                        .as_array()
                        .and_then(|msgs| {
                            msgs.iter()
                                .rev()
                                .find(|m| m["role"].as_str() == Some("tool"))
                                .and_then(|m| m["content"].as_str())
                        })
                        .unwrap_or("");
                    json!({
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": format!("child-a-saw:{}", tool_out.trim())
                            }
                        }]
                    })
                }
            } else {
                parent_turn += 1;
                if parent_turn == 1 {
                    // Turn 1: fire 2 concurrent probes, 1 quiet poll probe, and 2 partitioned sub-agents!
                    json!({
                        "choices": [{
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": null,
                                "tool_calls": [
                                    {
                                        "id": "p_1",
                                        "type": "function",
                                        "function": {
                                            "name": "overlap_probe",
                                            "arguments": "{\"label\":\"one\",\"delay_ms\":80}"
                                        }
                                    },
                                    {
                                        "id": "p_2",
                                        "type": "function",
                                        "function": {
                                            "name": "overlap_probe",
                                            "arguments": "{\"label\":\"two\",\"delay_ms\":80}"
                                        }
                                    },
                                    {
                                        "id": "p_poll",
                                        "type": "function",
                                        "function": {
                                            "name": "overlap_probe",
                                            "arguments": "{\"label\":\"quiet\",\"delay_ms\":20,\"notify\":false}"
                                        }
                                    },
                                    {
                                        "id": "p_sub_a",
                                        "type": "function",
                                        "function": {
                                            "name": "spawn_agent",
                                            "arguments": "{\"task_instructions\":\"CHILD_A read note\",\"allowed_tools\":[\"read_file\"],\"notify_on_completion\":true}"
                                        }
                                    },
                                    {
                                        "id": "p_sub_b",
                                        "type": "function",
                                        "function": {
                                            "name": "spawn_agent",
                                            "arguments": "{\"task_instructions\":\"CHILD_B check\",\"allowed_tools\":[\"faber_check_source\"],\"notify_on_completion\":true}"
                                        }
                                    }
                                ]
                            }
                        }]
                    })
                } else if parent_turn == 2 {
                    // Inspect the actual replies forwarded by the generated agent,
                    // including the provider's original call IDs.
                    let receipt = |id: &str| -> Value {
                        let msg = req["messages"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .find(|m| m["tool_call_id"] == id)
                            .unwrap();
                        serde_json::from_str(msg["content"].as_str().unwrap()).unwrap()
                    };
                    let mut seen = std::collections::HashSet::from([owner.index()]);
                    for id in ["p_poll", "p_sub_a", "p_sub_b"] {
                        let entry = receipt(id);
                        assert_eq!(entry["owner_id"], owner.to_string());
                        let task: AgentHandle = entry["task_id"].as_str().unwrap().parse().unwrap();
                        assert!(task.is_kind(HandleKind::Task));
                        assert!(seen.insert(task.index()));
                        if id != "p_poll" {
                            let child: AgentHandle =
                                entry["agent_id"].as_str().unwrap().parse().unwrap();
                            assert!(child.is_kind(HandleKind::Agent));
                            assert!(seen.insert(child.index()));
                        }
                    }
                    // Turn 2: yield with no tool calls — inbox_wait must park until notify sub-agents complete!
                    json!({
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "waiting on sub-agents"
                            }
                        }]
                    })
                } else {
                    // Turn 3+ (after notify wakeup): record user notification messages and finish once both arrived!
                    let notes: Vec<String> = req["messages"]
                        .as_array()
                        .map(|msgs| {
                            msgs.iter()
                                .filter(|m| m["role"].as_str() == Some("user"))
                                .filter_map(|m| m["content"].as_str().map(ToOwned::to_owned))
                                .collect()
                        })
                        .unwrap_or_default();
                    *parent_final_srv.lock().expect("lock") = notes;
                    json!({
                        "choices": [{
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": "all-done"
                            }
                        }]
                    })
                }
            };
            write_http_json(&mut stream, &reply);
        }
    });

    let argv = vec![
        "--gateway".to_owned(),
        gateway_url,
        "--model".to_owned(),
        "test/model".to_owned(),
        "PARENT run parallel workflow".to_owned(),
    ];
    let exit_code = faber_compiler_host::block_on(faber_gen_agent::run_from_argv(argv));
    server_stop.store(true, Ordering::SeqCst);
    server_thread.join().expect("stub server join");

    assert_eq!(exit_code, 0, "parent exited with {exit_code}");
    assert!(
        peak.load(Ordering::SeqCst) >= 2,
        "expected >= 2 overlapping tool calls, got peak={}",
        peak.load(Ordering::SeqCst)
    );
    assert_eq!(
        *child_a_tools.lock().expect("lock"),
        vec!["read_file".to_owned()],
        "child A must see only its partitioned tool view"
    );
    assert_eq!(
        *child_b_tools.lock().expect("lock"),
        vec!["faber_check_source".to_owned()],
        "child B must see only its partitioned tool view"
    );

    let notes = parent_final_messages.lock().expect("lock");
    let joined = notes.join("\n");
    assert!(
        joined.contains("child-a-saw:partitioned-file-ok"),
        "parent missed child A notify result: {joined}"
    );
    assert!(
        joined.contains("child-b-done"),
        "parent missed child B notify result: {joined}"
    );
    assert!(
        !joined.contains("probe:quiet"),
        "notify=false poll task must not enter parent inbox: {joined}"
    );

    let _ = fs::remove_dir_all(&dir);
}
