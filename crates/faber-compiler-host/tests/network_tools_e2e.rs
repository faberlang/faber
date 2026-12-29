//! Stage-1 end-to-end proof that the compiled Faber agent discovers network
//! plugins dynamically, starts a local HTTP server, calls it with
//! `http_request`, inspects incoming requests, and stops it cleanly.

use faber_compiler_host::{
    CliDispatch, NetworkConfig, register_network_tools, register_task_tools,
};
use radix_mcp::{Server, ServerConfig};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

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

fn last_tool_output(req: &Value) -> String {
    req["messages"]
        .as_array()
        .and_then(|msgs| {
            msgs.iter()
                .rev()
                .find(|m| m["role"].as_str() == Some("tool"))
                .and_then(|m| m["content"].as_str())
        })
        .unwrap_or("")
        .to_owned()
}

#[test]
fn compiled_agent_starts_local_http_server_and_calls_it() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind stub gateway");
    let port = listener.local_addr().expect("local addr").port();
    let gateway_url = format!("http://127.0.0.1:{port}/v1");

    let dispatch = CliDispatch::with_options(Server::new(ServerConfig::default()), false);
    register_task_tools(&dispatch);
    let net_handle = register_network_tools(&dispatch, NetworkConfig::default());
    let tasks = dispatch.tasks().clone();
    dispatch.install().expect("install host dispatch");

    let observed_http_response: Arc<Mutex<String>> = Arc::new(Mutex::new(String::new()));
    let observed_for_srv = Arc::clone(&observed_http_response);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_srv = Arc::clone(&stop);

    listener.set_nonblocking(true).expect("nonblocking");
    let server_thread = thread::spawn(move || {
        let mut turn = 0usize;
        let mut server_id = String::new();
        while !stop_srv.load(Ordering::SeqCst) {
            let Ok((mut stream, _)) = listener.accept() else {
                thread::sleep(Duration::from_millis(5));
                continue;
            };
            stream.set_nonblocking(false).expect("blocking stream");
            let req = read_http_body(&mut stream);
            turn += 1;

            let reply = if turn == 1 {
                json!({
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_start",
                                "type": "function",
                                "function": {
                                    "name": "http_server_start",
                                    "arguments": "{\"routes\":{\"/ping\":{\"status\":200,\"body\":\"pong-from-agent\"}}}"
                                }
                            }]
                        }
                    }]
                })
            } else if turn == 2 {
                let start_json: Value =
                    serde_json::from_str(&last_tool_output(&req)).expect("server_start JSON");
                server_id = start_json["server_id"].as_str().unwrap().to_owned();
                let url = start_json["url"].as_str().unwrap();
                let call_args = json!({ "url": format!("{url}/ping") }).to_string();
                json!({
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_get",
                                "type": "function",
                                "function": {
                                    "name": "http_request",
                                    "arguments": call_args
                                }
                            }]
                        }
                    }]
                })
            } else if turn == 3 {
                *observed_for_srv.lock().expect("lock") = last_tool_output(&req);
                let stop_args = json!({ "server_id": server_id }).to_string();
                json!({
                    "choices": [{
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": null,
                            "tool_calls": [{
                                "id": "call_stop",
                                "type": "function",
                                "function": {
                                    "name": "http_server_stop",
                                    "arguments": stop_args
                                }
                            }]
                        }
                    }]
                })
            } else {
                json!({
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "network-e2e-ok"
                        }
                    }]
                })
            };
            write_http_json(&mut stream, &reply);
        }
    });

    let argv = vec![
        "--gateway".to_owned(),
        gateway_url,
        "--model".to_owned(),
        "test/model".to_owned(),
        "Start a local server and curl it".to_owned(),
    ];
    let code = faber_compiler_host::block_on(faber_gen_agent::run_from_argv(argv));
    tasks.cancel_all();
    net_handle.shutdown_all();
    stop.store(true, Ordering::SeqCst);
    server_thread.join().expect("gateway join");

    assert_eq!(code, 0, "agent exited with {code}");
    let observed = observed_http_response.lock().expect("lock");
    assert!(
        observed.contains("pong-from-agent"),
        "expected HTTP response body in agent tool output, got: {observed}"
    );
}
