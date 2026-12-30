//! End-to-end proof: the compiled Stage-1 `native/agent` loop discovers a
//! dynamically registered `AgentTool` plugin + workspace plugins + compiler
//! tools from `faber:compiler/tools_list`, advertises them to an OpenAI-format
//! stub server, and invokes them via `faber:compiler/tools_call`.

use faber_compiler_host::{
    AgentTool, CliDispatch, ToolCtx, WorkspaceToolConfig, register_workspace_tools,
};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use radix_mcp::{Server, ServerConfig, WorkspaceRoots};
use serde_json::{Value, json};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;

struct DynamicEchoPlugin;

impl AgentTool for DynamicEchoPlugin {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "dynamic_echo".to_owned(),
            description: "Dynamically registered test plugin".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "text": { "type": "string", "description": "Payload to echo" }
                },
                "required": ["text"]
            }),
            annotations: ToolAnnotations::read_only("Dynamic Echo"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let text = arguments
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default();
        Ok(format!("dynamic-echo:{text}"))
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

#[test]
fn compiled_agent_discovers_and_calls_dynamic_and_workspace_plugins() {
    let dir = std::env::temp_dir().join(format!("faber-dynamic-plugin-e2e-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp workspace");
    fs::write(dir.join("hello.txt"), "hello from workspace root\n").expect("write fixture");

    let roots = WorkspaceRoots::new([&dir]).expect("valid roots");
    let dispatch = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
    register_workspace_tools(&dispatch, WorkspaceToolConfig::new(roots));
    dispatch.register_tool(Arc::new(DynamicEchoPlugin));
    dispatch.install().expect("install host dispatch");

    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub server");
    let port = listener.local_addr().expect("local addr").port();
    let recorded: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let recorded_server = Arc::clone(&recorded);

    let server_thread = thread::spawn(move || {
        for turn in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept request");
            let req = read_http_body(&mut stream);
            recorded_server.lock().expect("lock").push(req);
            let reply = if turn == 0 {
                json!({
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [
                                {
                                    "id": "call_plugin",
                                    "type": "function",
                                    "function": {
                                        "name": "dynamic_echo",
                                        "arguments": "{\"text\":\"from-registry\"}"
                                    }
                                },
                                {
                                    "id": "call_read",
                                    "type": "function",
                                    "function": {
                                        "name": "read_file",
                                        "arguments": "{\"path\":\"hello.txt\"}"
                                    }
                                }
                            ]
                        }
                    }]
                })
            } else {
                json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "verified dynamic plugins"
                        }
                    }]
                })
            };
            write_http_json(&mut stream, &reply);
        }
    });

    let argv = vec![
        "--gateway".to_owned(),
        format!("http://127.0.0.1:{port}/v1"),
        "--model".to_owned(),
        "test/model".to_owned(),
        "run dynamic tools".to_owned(),
    ];
    let exit_code = faber_compiler_host::block_on(faber_gen_agent::run_from_argv(argv));
    server_thread.join().expect("stub server join");

    assert_eq!(exit_code, 0, "agent exited with {exit_code}");
    let requests = recorded.lock().expect("lock recorded");
    assert_eq!(requests.len(), 2);

    // Turn 1: dynamic plugin + workspace tools + compiler tools all advertised from tools_list.
    let tools = requests[0]["tools"].as_array().expect("turn 1 tools array");
    let tool_names: Vec<&str> = tools
        .iter()
        .filter_map(|tool| tool["function"]["name"].as_str())
        .collect();
    assert!(
        tool_names.contains(&"dynamic_echo"),
        "tools: {tool_names:?}"
    );
    assert!(tool_names.contains(&"read_file"), "tools: {tool_names:?}");
    assert!(tool_names.contains(&"shell"), "tools: {tool_names:?}");
    assert!(
        tool_names.contains(&"faber_definition"),
        "tools: {tool_names:?}"
    );
    // Schema comes directly from radix-mcp (no static drift on faber_definition).
    let def_tool = tools
        .iter()
        .find(|tool| tool["function"]["name"].as_str() == Some("faber_definition"))
        .expect("faber_definition tool");
    assert!(
        def_tool["function"]["parameters"]["properties"]
            .get("symbol")
            .is_some(),
        "faber_definition schema: {def_tool}"
    );

    // Turn 2: both tool results came back through `faber:compiler/tools_call`.
    let messages = requests[1]["messages"].as_array().expect("turn 2 messages");
    let tool_outputs: Vec<&str> = messages
        .iter()
        .filter(|msg| msg["role"].as_str() == Some("tool"))
        .filter_map(|msg| msg["content"].as_str())
        .collect();
    assert!(
        tool_outputs.contains(&"dynamic-echo:from-registry"),
        "outputs: {tool_outputs:?}"
    );
    assert!(
        tool_outputs.contains(&"hello from workspace root\n"),
        "outputs: {tool_outputs:?}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn disabled_tools_reject_unsolicited_run_before_submission() {
    use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
    use faber::{FaberZero, Valor};
    use faber_compiler_host::hosted::{COMPLETE_ROUTE, HostedSession};

    struct Unsolicited;
    impl HostDispatch for Unsolicited {
        fn start(
            &self,
            request: SermoRequest,
            sender: ResponseSender,
            _: Cancellation,
        ) -> Result<(), DispatchError> {
            let reply = match request.route.as_str() {
                faber_compiler_host::INBOX_DRAIN_ROUTE => json!({"messages":[]}),
                COMPLETE_ROUTE => json!({"choices":[{"finish_reason":"tool_calls","message":{
                    "role":"assistant","content":null,"tool_calls":[{
                        "type":"function","id":"run","function":{
                            "name":"faber_run","arguments":json!({"path":"."}).to_string()
                        }
                    }]
                }}]}),
                other => panic!("unexpected host dispatch while tools disabled: {other}"),
            };
            sender.item(Valor::Textus(reply.to_string())).unwrap();
            sender.done().unwrap();
            Ok(())
        }
    }
    let cfg = faber_gen_agent::config::Config {
        hosted: true,
        enable_tools: false,
        prompt: "text only".into(),
        max_steps: 3,
        ..faber_gen_agent::config::Config::faber_zero()
    };
    let session = HostedSession::new(Arc::new(Unsolicited), faber_gen_agent::agent::run(cfg));
    assert!(faber_compiler_host::block_on(session).result.is_err());
}
