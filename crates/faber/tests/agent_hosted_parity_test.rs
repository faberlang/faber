//! Production agent parity with a bounded local provider and an owned workspace.
#![cfg(feature = "agent")]

use faber_cli::agent::{AgentOptions, hosted::prepare_hosted};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::{
    Arc,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;
use std::time::{Duration, Instant};

fn request(stream: TcpStream) -> (TcpStream, Value) {
    stream.set_nonblocking(false).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    let mut reader = BufReader::new(stream);
    let mut len = None;
    loop {
        let mut line = String::new();
        assert_ne!(reader.read_line(&mut line).unwrap(), 0);
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            len = Some(value.trim().parse::<usize>().unwrap());
        }
    }
    let len = len.expect("request content length");
    assert!(len <= 1_000_000);
    let mut bytes = vec![0; len];
    reader.read_exact(&mut bytes).unwrap();
    (reader.into_inner(), serde_json::from_slice(&bytes).unwrap())
}
fn call(id: &str, name: &str, args: Value) -> Value {
    json!({"id":id,"type":"function","function":{"name":name,"arguments":args.to_string()}})
}
fn gateway() -> (String, thread::JoinHandle<Vec<Value>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut requests = Vec::new();
        while requests.len() < 2 {
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                }
                Err(e) => panic!("local provider accept: {e}"),
            };
            let (mut stream, body) = request(stream);
            requests.push(body);
            let first = requests.len() == 1;
            let message = if first {
                json!({"role":"assistant","content":null,"tool_calls":[
                    call("call-check", "faber_check_source", json!({"source":"main { let signed x ← 1 }"})),
                    call("call-read", "read_file", json!({"path":"hello.txt"})),
                    call("call-write", "write_file", json!({"path":"denied.txt","content":"no"}))
                ]})
            } else {
                json!({"role":"assistant","content":"parity complete"})
            };
            let body = json!({"choices":[{"message":message,"finish_reason":if first {"tool_calls"} else {"stop"}}],"usage":{"prompt_tokens":3,"completion_tokens":4}}).to_string();
            write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
        }
        requests
    });
    (url, worker)
}
fn argv(url: &str, events: &Path) -> Vec<String> {
    [
        "--gateway",
        url,
        "--model",
        "fixture/model",
        "--api-key",
        "fixture-key",
        "--events-file",
        events.to_str().unwrap(),
        "--read-only",
        "--max-steps",
        "2",
        "run parity fixture",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}
fn cli(hosted: bool, workspace: &Path, isolated_home: &Path, argv: &[String]) -> String {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_faber-bare"));
    cmd.arg("agent");
    if hosted {
        cmd.arg("--hosted");
    }
    let mut child = cmd
        .arg("--root")
        .arg(workspace)
        .args(argv)
        .env_clear()
        .env("HOME", isolated_home)
        .env("USERPROFILE", isolated_home)
        .current_dir(workspace)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(12);
    loop {
        if child.try_wait().unwrap().is_some() {
            break;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            let _ = child.wait();
            panic!("agent CLI watchdog expired");
        }
        thread::sleep(Duration::from_millis(2));
    }
    let output = child.wait_with_output().unwrap();
    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}
fn events(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}
fn normalized(requests: &[Value]) -> (Vec<String>, Vec<(String, String)>, Value, Value) {
    assert_eq!(requests.len(), 2);
    assert_eq!(requests[0]["model"], "fixture/model");
    let catalog: Vec<String> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v["function"]["name"].as_str().unwrap().to_owned())
        .collect();
    assert!(catalog.iter().any(|name| name == "faber_check_source"));
    assert!(catalog.iter().any(|name| name == "read_file"));
    assert!(!catalog.iter().any(|name| name == "write_file"));
    assert!(requests[1].get("tools").is_none() || requests[1]["tools"] == json!([]));
    let messages = requests[1]["messages"].as_array().unwrap();
    let outcomes: Vec<(String, String)> = messages
        .iter()
        .filter(|m| m["role"] == "tool")
        .map(|m| {
            (
                m["tool_call_id"].as_str().unwrap().into(),
                m["content"].as_str().unwrap().into(),
            )
        })
        .collect();
    assert_eq!(
        outcomes
            .iter()
            .map(|(id, _)| id.as_str())
            .collect::<Vec<_>>(),
        ["call-check", "call-read", "call-write"]
    );
    let check: Value = serde_json::from_str(&outcomes[0].1).unwrap();
    assert_eq!(check["ok"], true);
    assert_eq!(outcomes[1].1, "hello from fixture\n");
    assert!(outcomes[2].1.contains("not available in read-only mode"));
    let assistant = messages
        .iter()
        .find(|m| m["role"] == "assistant" && m["tool_calls"].is_array())
        .unwrap();
    let calls = assistant["tool_calls"].as_array().unwrap();
    assert_eq!(
        calls
            .iter()
            .map(|call| call["id"].as_str().unwrap())
            .collect::<Vec<_>>(),
        ["call-check", "call-read", "call-write"]
    );
    (
        catalog,
        outcomes,
        requests[0]["messages"].clone(),
        assistant.clone(),
    )
}
fn verify_events(events: &[Value]) {
    let usage: Vec<_> = events
        .iter()
        .filter(|e| e["type"] == "turn_usage")
        .collect();
    assert_eq!(usage.len(), 2);
    assert_eq!(usage[1]["cumulative_prompt_tokens"], 6);
    assert_eq!(usage[1]["cumulative_completion_tokens"], 8);
    assert_eq!(
        events
            .iter()
            .filter(|e| e["type"] == "text" && e["text"] == "parity complete")
            .count(),
        1
    );
}

fn isolate(test_name: &str) -> bool {
    if std::env::var_os("FABER_PARITY_CHILD").is_none() {
        let home = tempfile::tempdir().unwrap();
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture"])
            .env_clear()
            .env("HOME", home.path())
            .env("USERPROFILE", home.path())
            .env("FABER_PARITY_CHILD", "1")
            .current_dir(home.path())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(45);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success());
                return true;
            }
            if Instant::now() >= deadline {
                child.kill().unwrap();
                let _ = child.wait();
                panic!("isolated parity fixture watchdog expired");
            }
            thread::sleep(Duration::from_millis(5));
        }
    }
    false
}

fn embedded(workspace: &Path, args: Vec<String>) -> String {
    let prepared = prepare_hosted(AgentOptions {
        roots: vec![workspace.to_owned()],
        argv: args,
        ..AgentOptions::default()
    })
    .unwrap();
    prepared.register_test_tool(env!("CARGO_BIN_EXE_faber-bare").into());
    prepared.register_run_tool(env!("CARGO_BIN_EXE_faber-bare").into());
    let cancel = Arc::new(AtomicBool::new(false));
    let trigger = Arc::clone(&cancel);
    let (done, wait) = mpsc::channel();
    let watchdog = thread::spawn(move || {
        if wait.recv_timeout(Duration::from_secs(12)).is_err() {
            trigger.store(true, Ordering::Release);
        }
    });
    let result = prepared.run_with_cancel(cancel).unwrap();
    let _ = done.send(());
    watchdog.join().unwrap();
    assert_eq!(result.session.result, Ok(0));
    assert!(result.unconfirmed_children.is_empty());
    assert_eq!(result.unconfirmed_plugins, 0);
    assert_eq!(result.unconfirmed_http, 0);
    assert!(result.tasks_confirmed);
    assert!(
        result.shutdown_errors.is_empty(),
        "shutdown errors: {:?}",
        result.shutdown_errors
    );
    result.session.stdout
}

#[test]
fn ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler() {
    if isolate(
        "agent_hosted_parity_test::ordinary_hosted_and_embedded_use_the_same_real_workspace_and_compiler",
    ) {
        return;
    }
    let workspace = tempfile::tempdir().unwrap();
    let home = tempfile::tempdir().unwrap();
    std::fs::write(workspace.path().join("hello.txt"), "hello from fixture\n").unwrap();
    let mut captures = Vec::new();
    for mode in ["ordinary", "hosted", "embedded"] {
        let event_path = workspace.path().join(format!("{mode}-events.jsonl"));
        let (url, server) = gateway();
        let args = argv(&url, &event_path);
        let output = if mode == "embedded" {
            embedded(workspace.path(), args)
        } else {
            cli(mode == "hosted", workspace.path(), home.path(), &args)
        };
        assert_eq!(output.trim(), "parity complete");
        verify_events(&events(&event_path));
        assert!(!workspace.path().join("denied.txt").exists());
        captures.push(normalized(&server.join().unwrap()));
    }
    assert_eq!(captures[0].1, captures[1].1);
    assert_eq!(captures[1].1, captures[2].1);
    assert_eq!(captures[0].2, captures[1].2);
    assert_eq!(captures[1].2, captures[2].2);
    assert_eq!(captures[0].3, captures[1].3);
    assert_eq!(captures[1].3, captures[2].3);
    assert_eq!(captures[1].0, captures[2].0);
    for (mode, (catalog, _, _, _)) in ["ordinary", "hosted", "embedded"]
        .into_iter()
        .zip(&captures)
    {
        eprintln!("{mode} catalog: {}", catalog.join(","));
    }

    for mode in ["ordinary", "hosted", "embedded"] {
        std::fs::write(workspace.path().join("hello.txt"), "hello from fixture\n").unwrap();
        let event_path = workspace
            .path()
            .join(format!("{mode}-children-events.jsonl"));
        let (url, server) = child_gateway();
        let mut args = argv(&url, &event_path);
        args.retain(|arg| arg != "--read-only");
        let limit = args.iter().position(|arg| arg == "--max-steps").unwrap();
        args[limit + 1] = "8".into();
        let output = if mode == "embedded" {
            embedded(workspace.path(), args)
        } else {
            cli(mode == "hosted", workspace.path(), home.path(), &args)
        };
        assert_eq!(output.trim(), "children complete");
        server.join().unwrap();
        assert_eq!(
            std::fs::read_to_string(workspace.path().join("hello.txt")).unwrap(),
            "hello edited fixture\n"
        );
        assert!(!workspace.path().join("child-denied.txt").exists());
    }

    #[cfg(unix)]
    hosted_tool_interruption(workspace.path());
    hosted_http_interruption(workspace.path());
}

fn hosted_http_interruption(workspace: &Path) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let (accepted, arrived) = mpsc::channel();
    let (release, released) = mpsc::channel();
    let server = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        let stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(2))
                }
                Err(e) => panic!("interrupt provider accept: {e}"),
            }
        };
        let (stream, _) = request(stream);
        accepted.send(()).unwrap();
        released.recv_timeout(Duration::from_secs(12)).unwrap();
        drop(stream);
    });
    let events = workspace.join("interrupted-events.jsonl");
    let prepared = prepare_hosted(AgentOptions {
        roots: vec![workspace.to_owned()],
        argv: argv(&url, &events),
        ..AgentOptions::default()
    })
    .unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let runner_cancel = Arc::clone(&cancel);
    let (finished, done) = mpsc::channel();
    let runner = thread::spawn(move || {
        let _ = finished.send(prepared.run_with_cancel(runner_cancel));
    });
    arrived.recv_timeout(Duration::from_secs(10)).unwrap();
    cancel.store(true, Ordering::Release);
    let result = done
        .recv_timeout(Duration::from_secs(10))
        .expect("hosted HTTP interruption stalled")
        .unwrap();
    assert_eq!(
        result.session.result,
        Err("hosted session cancelled".into())
    );
    let _ = release.send(());
    runner.join().unwrap();
    server.join().unwrap();
    assert_eq!(
        result.unconfirmed_http, 0,
        "HTTP cancellation was not confirmed"
    );
    assert!(
        result.shutdown_errors.is_empty(),
        "shutdown errors: {:?}",
        result.shutdown_errors
    );
}

#[cfg(unix)]
fn hosted_tool_interruption(workspace: &Path) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        let stream = loop {
            match listener.accept() {
                Ok((stream, _)) => break stream,
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(2))
                }
                Err(e) => panic!("tool interrupt provider accept: {e}"),
            }
        };
        let (stream, _) = request(stream);
        response(
            stream,
            json!({"role":"assistant","content":null,"tool_calls":[call("blocking-shell","shell",json!({"command":"printf ready > started.txt; exec /bin/sleep 30"}))]}),
        );
    });
    let events = workspace.join("tool-interrupted-events.jsonl");
    let mut args = argv(&url, &events);
    args.retain(|arg| arg != "--read-only");
    let prepared = prepare_hosted(AgentOptions {
        roots: vec![workspace.to_owned()],
        argv: args,
        ..AgentOptions::default()
    })
    .unwrap();
    let cancel = Arc::new(AtomicBool::new(false));
    let runner_cancel = Arc::clone(&cancel);
    let (finished, done) = mpsc::channel();
    let runner = thread::spawn(move || {
        let _ = finished.send(prepared.run_with_cancel(runner_cancel));
    });
    let deadline = Instant::now() + Duration::from_secs(10);
    while !workspace.join("started.txt").exists() {
        assert!(Instant::now() < deadline, "real shell tool never started");
        thread::sleep(Duration::from_millis(2));
    }
    cancel.store(true, Ordering::Release);
    let result = done
        .recv_timeout(Duration::from_secs(10))
        .expect("hosted tool interruption stalled")
        .unwrap();
    assert_eq!(
        result.session.result,
        Err("hosted session cancelled".into())
    );
    assert_eq!(result.unconfirmed_plugins, 0);
    assert!(result.tasks_confirmed);
    assert!(
        result.shutdown_errors.is_empty(),
        "shutdown errors: {:?}",
        result.shutdown_errors
    );
    runner.join().unwrap();
    server.join().unwrap();
}

fn response(mut stream: TcpStream, message: Value) {
    let has_calls = message["tool_calls"].is_array();
    let body = json!({"choices":[{"message":message,"finish_reason":if has_calls {"tool_calls"} else {"stop"}}],"usage":{"prompt_tokens":3,"completion_tokens":4}}).to_string();
    write!(stream,"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",body.len(),body).unwrap();
}

fn child_gateway() -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("http://{}/v1", listener.local_addr().unwrap());
    let worker = thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut root_turn = 0;
        let mut child_turns = [0_usize; 2];
        let mut parked: Vec<(usize, TcpStream)> = Vec::new();
        let mut root_after_children = false;
        while !root_after_children {
            let stream = match listener.accept() {
                Ok((stream, _)) => stream,
                Err(error)
                    if error.kind() == std::io::ErrorKind::WouldBlock
                        && Instant::now() < deadline =>
                {
                    thread::sleep(Duration::from_millis(2));
                    continue;
                }
                Err(error) => panic!("child provider accept: {error}"),
            };
            let (stream, body) = request(stream);
            let messages = body["messages"].as_array().unwrap();
            let child = ["child-one", "child-two"].iter().position(|prompt| {
                messages
                    .iter()
                    .any(|m| m["role"] == "user" && m["content"] == *prompt)
            });
            if let Some(index) = child {
                child_turns[index] += 1;
                match child_turns[index] {
                    1 => {
                        let names: Vec<_> = body["tools"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v["function"]["name"].as_str().unwrap())
                            .collect();
                        assert_eq!(names, ["read_file"], "child catalog: {names:?}");
                        parked.push((index, stream));
                        if parked.len() == 2 {
                            for (index, stream) in parked.drain(..) {
                                response(
                                    stream,
                                    json!({"role":"assistant","content":null,"tool_calls":[
                                        call(&format!("child-{index}-read"),"read_file",json!({"path":"hello.txt"})),
                                        call(&format!("child-{index}-denied"),"write_file",json!({"path":"child-denied.txt","content":"no"}))
                                    ]}),
                                );
                            }
                        }
                    }
                    2 => {
                        let results: Vec<_> =
                            messages.iter().filter(|m| m["role"] == "tool").collect();
                        assert_eq!(results.len(), 2);
                        assert_eq!(results[0]["tool_call_id"], format!("child-{index}-read"));
                        assert_eq!(results[0]["content"], "hello edited fixture\n");
                        assert_eq!(results[1]["tool_call_id"], format!("child-{index}-denied"));
                        let denied = results[1]["content"].as_str().unwrap();
                        assert!(
                            denied.contains("unknown") || denied.contains("not available"),
                            "{denied}"
                        );
                        response(
                            stream,
                            json!({"role":"assistant","content":format!("child-{index}-complete")}),
                        );
                    }
                    _ => panic!("unexpected child turn"),
                }
            } else {
                root_turn += 1;
                let message = match root_turn {
                    1 => {
                        json!({"role":"assistant","content":null,"tool_calls":[call("root-edit","edit_file",json!({"path":"hello.txt","old_text":"from","new_text":"edited"}))]})
                    }
                    2 => {
                        let result = messages
                            .iter()
                            .find(|m| m["tool_call_id"] == "root-edit")
                            .unwrap();
                        assert!(result["content"].as_str().unwrap().starts_with("edited "));
                        json!({"role":"assistant","content":null,"tool_calls":[
                            call("root-child-0","spawn_agent",json!({"task_instructions":"child-one","allowed_tools":["read_file"],"read_only":true,"notify_on_completion":true})),
                            call("root-child-1","spawn_agent",json!({"task_instructions":"child-two","allowed_tools":["read_file"],"read_only":true,"notify_on_completion":true}))
                        ]})
                    }
                    _ => {
                        for id in ["root-child-0", "root-child-1"] {
                            assert_eq!(
                                messages.iter().filter(|m| m["tool_call_id"] == id).count(),
                                1
                            );
                        }
                        let has_note = |text: &str| {
                            messages.iter().any(|message| {
                                message["role"] == "user"
                                    && message["content"]
                                        .as_str()
                                        .is_some_and(|content| content.contains(text))
                            })
                        };
                        root_after_children = child_turns == [2, 2]
                            && has_note("child-0-complete")
                            && has_note("child-1-complete");
                        if root_after_children {
                            for text in ["child-0-complete", "child-1-complete"] {
                                assert_eq!(
                                    messages
                                        .iter()
                                        .filter(|message| message["role"] == "user"
                                            && message["content"]
                                                .as_str()
                                                .is_some_and(|content| content.contains(text)))
                                        .count(),
                                    1
                                );
                            }
                        }
                        json!({"role":"assistant","content":"children complete"})
                    }
                };
                response(stream, message);
            }
        }
        assert_eq!(child_turns, [2, 2]);
        assert!(parked.is_empty());
    });
    (url, worker)
}
