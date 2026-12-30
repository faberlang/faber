//! Deterministic production-host control. Opt in to larger values with HOSTED_SESSIONS.
#![cfg(unix)]

use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use faber::{FaberZero, Valor};
use faber_compiler_host::history::{Content, HistoryBudget, HistorySession};
use faber_compiler_host::hosted::HostedSession;
use faber_compiler_host::hosted::completion::CompletionReply;
use faber_compiler_host::hosted::driver::{HostedDriver, SessionPoll};
use faber_compiler_host::hosted::reference::{ReferenceHost, Submit};
use faber_compiler_host::{CliDispatch, INBOX_DRAIN_ROUTE, INBOX_WAIT_ROUTE};
use faber_gen_agent::{agent, config::Config};
use radix_mcp::{Server, ServerConfig};
use std::sync::{Arc, Mutex, mpsc};
use std::time::{Duration, Instant};

struct Inbox;
impl HostDispatch for Inbox {
    fn start(
        &self,
        request: SermoRequest,
        sender: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        let reply = match request.route.as_str() {
            INBOX_DRAIN_ROUTE => r#"{"cancelled":false,"pending_notify":0,"messages":[]}"#,
            INBOX_WAIT_ROUTE => {
                r#"{"done":true,"cancelled":false,"pending_notify":0,"messages":[]}"#
            }
            route if faber_leaf::normalize_route(route) == "solum:appone" => {
                return faber::leaf::LeafDispatch.start(request, sender, cancellation);
            }
            route => panic!("unexpected route {route}"),
        };
        sender.item(Valor::Textus(reply.into())).unwrap();
        sender.done().unwrap();
        Ok(())
    }
}

#[test]
fn hosted_suspended_control() {
    let count: usize = std::env::var("HOSTED_SESSIONS").map_or(3, |s| s.parse().unwrap());
    let prefix: usize = std::env::var("HOSTED_PREFIX_BYTES").map_or(64, |s| s.parse().unwrap());
    assert!((1..=100_000).contains(&count));
    assert!((1..=16_384).contains(&prefix));
    let waves: usize = std::env::var("HOSTED_WAVES").map_or(1, |s| s.parse().unwrap());
    assert!((1..=100).contains(&waves));
    for wave in 0..waves {
        run_wave(count, prefix, wave);
    }
}

fn run_wave(count: usize, prefix: usize, wave: usize) {
    let started = Instant::now();
    let deadline = started + Duration::from_secs(45);
    let pending = Arc::new(Mutex::new(Vec::new()));
    let submitted = pending.clone();
    let submit: Arc<Submit> = Arc::new(move |call| {
        submitted.lock().unwrap().push(call);
        Ok(())
    });
    let catalog = CliDispatch::new(Server::new(ServerConfig::default())).tool_catalog(false);
    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: count * 4096 + prefix + 100_000,
        max_references: count * 10 + 1,
    });
    let mut shared = history.view();
    let raw = serde_json::json!({"role":"system", "content":"x".repeat(prefix)}).to_string();
    shared
        .append(Content::raw_message(raw.as_bytes().to_vec()).unwrap())
        .unwrap();
    let shared_bytes = history.stats().payload_bytes;
    assert_eq!(shared_bytes, raw.len());
    let (tx, rx) = mpsc::sync_channel(1);
    let mut driver = HostedDriver::new(count, move || {
        let _ = tx.try_send(());
    });
    let mut handles = Vec::with_capacity(count);
    for index in 0..count {
        let host = Arc::new(
            ReferenceHost::new(
                Arc::new(Inbox),
                shared.fork_prefix(1).unwrap(),
                catalog.clone(),
                submit.clone(),
            )
            .unwrap(),
        );
        let cfg = Config {
            hosted: true,
            reference_hosted: true,
            system_prompt: "system".into(),
            prompt: format!("question-{index}"),
            events_file: "/dev/null".into(),
            model: "fixture".into(),
            enable_tools: false,
            context_budget_chars: 0,
            max_steps: 3,
            ..Config::faber_zero()
        };
        handles.push(
            driver
                .admit(HostedSession::new(host, agent::run(cfg)))
                .unwrap(),
        );
    }
    assert_eq!(history.stats().payload_bytes, shared_bytes);
    assert_eq!(history.stats().references, 1);
    while pending.lock().unwrap().len() < count {
        assert!(
            Instant::now() < deadline,
            "barrier timeout: {} submitted",
            pending.lock().unwrap().len()
        );
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        if let Some((_, SessionPoll::Complete(_))) = driver.poll_next() {
            panic!("completed before barrier");
        }
    }
    assert_eq!(driver.len(), count);
    assert!(history.stats().payload_bytes >= shared_bytes);
    let barrier_ms = started.elapsed().as_millis();
    let mut cancelled = 0;
    for (i, handle) in handles.into_iter().enumerate() {
        if i % 7 == 0 {
            assert!(driver.cancel(handle));
            cancelled += 1;
        }
    }
    let mut accepted = 0;
    for call in pending.lock().unwrap().drain(..) {
        accepted += usize::from(call.finish(Ok(CompletionReply {
            raw_message: Some(r#"{"role":"assistant","content":"answer"}"#.into()),
            finish_reason: "stop".into(),
            ..Default::default()
        })));
    }
    assert_eq!(accepted, count - cancelled);
    let mut completed = 0;
    while !driver.is_empty() {
        assert!(
            Instant::now() < deadline,
            "completion timeout: {completed} completed"
        );
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        if let Some((_, SessionPoll::Complete(output))) = driver.poll_next() {
            assert_eq!(output.result, Ok(0));
            assert_eq!(output.stdout.trim(), "answer");
            completed += 1;
        }
    }
    assert_eq!(completed + cancelled, count);
    drop(shared);
    assert_eq!(history.stats().payload_bytes, 0);
    assert_eq!(history.stats().references, 0);
    eprintln!(
        "hosted_control wave={wave} sessions={count} prefix_bytes={prefix} shared_payload_bytes={shared_bytes} suspended={count} completed={completed} cancelled={cancelled} barrier_ms={barrier_ms} elapsed_ms={}",
        started.elapsed().as_millis()
    );
}

#[test]
fn loopback_http_control() {
    use faber_compiler_host::hosted::completion::{
        CompletionSession, GenerationSettings, Settlement,
    };
    use faber_compiler_host::hosted::http_completion::{
        HttpCompletionAdapter, HttpCompletionConfig,
    };
    use faber_leaf::{Arg, Reply};
    let count: usize = std::env::var("HOSTED_HTTP_CALLS").map_or(8, |s| s.parse().unwrap());
    let slots: usize = std::env::var("HOSTED_HTTP_SLOTS").map_or(1, |s| s.parse().unwrap());
    assert!((1..=4096).contains(&count) && (1..=256).contains(&slots));
    let leaf = |route: &str, args: &[Arg]| faber_leaf::serve(route, args).unwrap().unwrap();
    let Reply::Int(server) = leaf(
        "http:server_bind",
        &[Arg::Map(vec![
            ("host".into(), Arg::Str("127.0.0.1".into())),
            ("port".into(), Arg::Int(0)),
        ])],
    ) else {
        panic!("server")
    };
    let Reply::Int(port) = leaf("http:port", &[Arg::Int(server)]) else {
        panic!("port")
    };
    let mut adapter = HttpCompletionAdapter::open(HttpCompletionConfig {
        url: format!("http://127.0.0.1:{port}/v1/chat/completions"),
        headers: vec![],
        slots,
        max_queued: count,
        max_request_bytes: 65536,
        max_response_bytes: 4096,
        timeout_ms: 5000,
    })
    .unwrap();
    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: count * 1024,
        max_references: count,
    });
    let catalog = CliDispatch::new(Server::new(ServerConfig::default())).tool_catalog(false);
    let mut sessions = Vec::new();
    let mut tickets = Vec::new();
    let started = Instant::now();
    for index in 0..count {
        let mut session =
            CompletionSession::new(history.view(), catalog.clone(), 1, |_| {}).unwrap();
        let raw =
            serde_json::json!({"role":"user","content":format!("question-{index}")}).to_string();
        session
            .append(Content::raw_message(raw.into_bytes()).unwrap())
            .unwrap();
        tickets.push(Some(
            session
                .submit(GenerationSettings {
                    model: "fixture".into(),
                    max_tokens: None,
                    tools_enabled: false,
                })
                .unwrap(),
        ));
        assert!(adapter.enqueue(session.admit_next().unwrap()).is_ok());
        sessions.push(session);
    }
    let mut completed = 0;
    let mut served = 0;
    let mut peak_inflight = 0;
    let mut peak_bytes = 0;
    let mut completion_ms = Vec::with_capacity(count);
    let deadline = started + Duration::from_secs(45);
    while completed < count {
        assert!(
            Instant::now() < deadline,
            "HTTP control timed out: served={served} completed={completed}"
        );
        adapter.pump(1).unwrap();
        peak_inflight = peak_inflight.max(adapter.in_flight());
        peak_bytes = peak_bytes.max(adapter.in_flight_bytes());
        let Reply::List(events) = leaf(
            "http:server_next_events",
            &[Arg::Int(server), Arg::Int(0), Arg::Int(256)],
        ) else {
            panic!("events")
        };
        for event in events {
            let Reply::Map(fields) = event else {
                panic!("event")
            };
            let field = |name: &str| &fields.iter().find(|(key, _)| key == name).unwrap().1;
            if !matches!(field("kind"), Reply::Str(kind) if kind == "request") {
                continue;
            }
            let Reply::Str(id) = field("id") else {
                panic!("request id")
            };
            let Reply::Bytes(body) = field("body") else {
                panic!("request body")
            };
            let request: serde_json::Value = serde_json::from_slice(body).unwrap();
            assert_eq!(request["model"], "fixture");
            assert_eq!(request["messages"].as_array().unwrap().len(), 1);
            assert!(
                request["messages"][0]["content"]
                    .as_str()
                    .unwrap()
                    .starts_with("question-")
            );
            assert!(matches!(leaf("http:server_reply", &[Arg::Str(id.clone()), Arg::Int(200), Arg::Nil, Arg::Str(r#"{"choices":[{"message":{"role":"assistant","content":"done"},"finish_reason":"stop"}]}"#.into())]), Reply::Bool(true)));
            served += 1;
        }
        for ticket in &mut tickets {
            if let Some(result) = ticket.as_ref().and_then(|ticket| ticket.try_recv().ok()) {
                let Settlement::Completed(Ok(reply)) = result else {
                    panic!("HTTP completion failed")
                };
                assert_eq!(reply.content, "done");
                *ticket = None;
                completed += 1;
                completion_ms.push(started.elapsed().as_millis());
            }
        }
    }
    assert_eq!(served, count);
    assert_eq!(adapter.queued(), 0);
    assert_eq!(adapter.in_flight(), 0);
    drop(adapter);
    drop(sessions);
    assert_eq!(history.stats().references, 0);
    assert!(matches!(
        leaf("http:stop", &[Arg::Int(server)]),
        Reply::Unit
    ));
    assert!(
        faber_leaf::serve("http:port", &[Arg::Int(server)])
            .unwrap()
            .is_err()
    );
    completion_ms.sort_unstable();
    let p50 = completion_ms[count / 2];
    let p99 = completion_ms[(count - 1) * 99 / 100];
    eprintln!(
        "http_control calls={count} completed={completed} slots={slots} queue_cap={count} peak_inflight={peak_inflight} peak_inflight_bytes={peak_bytes} request_cap=65536 response_cap=4096 completion_from_start_p50_ms={p50} completion_from_start_p99_ms={p99} elapsed_ms={}",
        started.elapsed().as_millis()
    );
}
