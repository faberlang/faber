use super::*;
use crate::CliDispatch;
use crate::history::{Content, HistoryBudget, HistorySession, Role};
use radix_mcp::{Server, ServerConfig};

fn settings() -> GenerationSettings {
    GenerationSettings {
        model: "fixture-model".into(),
        max_tokens: Some(64),
        tools_enabled: true,
    }
}
fn message(role: Role, body: &str) -> Content {
    Content::Message {
        role,
        origin: "fixture".into(),
        body: body.as_bytes().to_vec(),
    }
}

#[test]
fn completion_order_correlation_and_cancellation() {
    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: 4096,
        max_references: 20,
    });
    let mut view = history.view();
    view.append(message(Role::User, "question")).unwrap();
    view.append(Content::AssistantCall {
        origin: "model".into(),
        call_id: "c1".into(),
        name: "lookup".into(),
        arguments: br#"{"q":1}"#.to_vec(),
    })
    .unwrap();
    view.append(Content::AssistantCall {
        origin: "model".into(),
        call_id: "c2".into(),
        name: "read".into(),
        arguments: b"{}".to_vec(),
    })
    .unwrap();
    view.append(Content::ToolResult {
        origin: "tool".into(),
        call_id: "c2".into(),
        body: b"second".to_vec(),
    })
    .unwrap();
    view.append(Content::ToolResult {
        origin: "tool".into(),
        call_id: "c1".into(),
        body: b"first".to_vec(),
    })
    .unwrap();
    let expected: Vec<_> = view.iter().map(|(_, entry)| entry.clone()).collect();
    let host = CliDispatch::new(Server::new(ServerConfig::default()));
    let catalog = host.tool_catalog(false);
    let notifications = Arc::new(Mutex::new(Vec::new()));
    let notify_log = Arc::clone(&notifications);
    let mut session = CompletionSession::new(view, catalog.clone(), 2, move |id| {
        notify_log.lock().unwrap().push(id)
    })
    .unwrap();
    let first = session.submit(settings()).unwrap();
    let first_id = first.correlation();
    // Simulate dropping the originating view while the queued snapshot owns it.
    session.retain_prefix(0).unwrap();
    assert_eq!(history.stats().references, 5);
    session.append(message(Role::Assistant, "later")).unwrap();
    let cancelled = session.submit(settings()).unwrap();
    let cancelled_id = cancelled.correlation();
    assert!(session.submit(settings()).is_err());
    assert_ne!(first.correlation(), cancelled.correlation());
    let foreign_history = HistorySession::new(HistoryBudget {
        max_payload_bytes: 32,
        max_references: 1,
    });
    let foreign = CompletionSession::new(foreign_history.view(), catalog, 1, |_| {}).unwrap();
    let foreign_ticket = foreign.submit(settings()).unwrap();
    assert!(!session.cancel(&foreign_ticket));
    assert!(session.cancel(&cancelled));
    assert_eq!(cancelled.recv().unwrap(), Settlement::Cancelled);
    let admitted = session.admit_next().unwrap();
    assert_eq!(history.stats().references, 6);
    assert_eq!(admitted.correlation(), first.correlation());
    assert!(session.admit_next().is_none());
    admitted
        .with_request(|snapshot, _, generation| {
            assert_eq!(generation, &settings());
            assert_eq!(
                snapshot
                    .iter()
                    .map(|(_, entry)| entry.clone())
                    .collect::<Vec<_>>(),
                expected
            );
        })
        .unwrap();
    let reply = CompletionReply {
        content: "answer".into(),
        ..CompletionReply::default()
    };
    assert!(admitted.finish(Ok(reply.clone())));
    assert_eq!(history.stats().references, 1);
    assert!(!admitted.finish(Ok(reply.clone())));
    assert_eq!(first.recv().unwrap(), Settlement::Completed(Ok(reply)));
    assert!(admitted.with_request(|_, _, _| ()).is_none());
    let after_admit = session.submit(settings()).unwrap();
    let after_id = after_admit.correlation();
    let late = session.admit_next().unwrap();
    session.retain_prefix(0).unwrap();
    assert_eq!(history.stats().references, 1);
    let (entered, ready) = mpsc::channel();
    let (release, resume) = mpsc::channel();
    let provider = late.clone();
    let worker = std::thread::spawn(move || {
        provider.with_request(|snapshot, _, _| {
            entered.send(()).unwrap();
            resume
                .recv_timeout(std::time::Duration::from_secs(2))
                .unwrap();
            assert_eq!(snapshot.len(), 1);
        })
    });
    ready
        .recv_timeout(std::time::Duration::from_secs(2))
        .unwrap();
    assert!(session.cancel(&after_admit));
    assert_eq!(history.stats().references, 1);
    release.send(()).unwrap();
    worker.join().unwrap();
    assert_eq!(history.stats().references, 0);
    assert!(!late.finish(Ok(CompletionReply::default())));
    assert_eq!(after_admit.recv().unwrap(), Settlement::Cancelled);
    session.append(message(Role::User, "pending")).unwrap();
    let pending = session.submit(settings()).unwrap();
    let pending_id = pending.correlation();
    let settled_ids = [cancelled_id, first_id, after_id, pending_id];
    assert_eq!(history.stats().references, 1);
    drop(session);
    assert_eq!(pending.recv().unwrap(), Settlement::Cancelled);
    assert_eq!(history.stats().references, 0);
    assert_eq!(*notifications.lock().unwrap(), settled_ids);
    assert!(foreign.cancel(&foreign_ticket));
    assert_eq!(foreign_ticket.recv().unwrap(), Settlement::Cancelled);
}
