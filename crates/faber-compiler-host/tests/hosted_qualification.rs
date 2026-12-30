//! Deterministic production-host control. Opt in to larger values with HOSTED_SESSIONS.
#![cfg(unix)]

use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use faber::{FaberZero, Valor};
use faber_compiler_host::history::{HistoryBudget, HistorySession};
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
            "solum:appone" => {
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
    let started = Instant::now();
    let deadline = started + Duration::from_secs(45);
    let pending = Arc::new(Mutex::new(Vec::new()));
    let submitted = pending.clone();
    let submit: Arc<Submit> = Arc::new(move |call| {
        submitted.lock().unwrap().push(call);
        Ok(())
    });
    let catalog = CliDispatch::new(Server::new(ServerConfig::default())).tool_catalog(false);
    let (tx, rx) = mpsc::sync_channel(1);
    let mut driver = HostedDriver::new(count, move || {
        let _ = tx.try_send(());
    });
    let mut handles = Vec::with_capacity(count);
    for _ in 0..count {
        let history = HistorySession::new(HistoryBudget {
            max_payload_bytes: 100_000,
            max_references: 100,
        });
        let host = Arc::new(
            ReferenceHost::new(
                Arc::new(Inbox),
                history.view(),
                catalog.clone(),
                submit.clone(),
            )
            .unwrap(),
        );
        let cfg = Config {
            hosted: true,
            reference_hosted: true,
            system_prompt: "x".repeat(prefix),
            prompt: "question".into(),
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
    eprintln!(
        "hosted_control sessions={count} prefix_bytes={prefix} suspended={count} completed={completed} cancelled={cancelled} barrier_ms={barrier_ms} elapsed_ms={}",
        started.elapsed().as_millis()
    );
}
