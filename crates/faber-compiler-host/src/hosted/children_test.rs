use super::*;
use crate::hosted::plugins::{HostedPluginPool, HostedPlugins};
use crate::subagent::{SubagentConfig, register_hosted_subagent_tool};
use crate::{INBOX_WAIT_ROUTE, TASKS_SUBMIT_ROUTE};
use faber::Valor;
use faber::frame::HostDispatch;
use radix_mcp::{Server, ServerConfig};
use serde_json::{Value, json};
use std::sync::mpsc;
use std::time::Duration;

async fn request(host: Arc<dyn HostDispatch>, route: &str, payload: Value) -> Value {
    let mut s = faber::frame::sermo_open_with_dispatch(route, host);
    faber::frame::sermo_set_opener(&mut s, Valor::Textus(payload.to_string()));
    serde_json::from_str(
        &faber::frame::try_sermo_materialize_textus_async(&mut s)
            .await
            .unwrap(),
    )
    .unwrap()
}
#[test]
fn one_owner_parks_parent_runs_registered_child_and_delivers_once() {
    let (wake, events) = mpsc::channel();
    let child_wake = wake.clone();
    let (queue, mut children) = HostedChildren::new(2, move || {
        let _ = child_wake.send(());
    });
    let poll_wake = wake.clone();
    let mut driver = HostedDriver::new(3, move || {
        let _ = poll_wake.send(());
    });
    let parent =
        CliDispatch::with_options(Server::new(ServerConfig::default()), true).with_hosted_inbox();
    register_hosted_subagent_tool(
        &parent,
        SubagentConfig::new(Arc::new(|_| {
            panic!("hosted child must not call blocking runner")
        })),
        queue,
    );
    let host: Arc<dyn HostDispatch> = Arc::new(HostedPlugins::new(
        parent.clone(),
        Arc::new(faber::leaf::LeafDispatch),
        HostedPluginPool::new(1, 8, 8, 4096),
    ));
    let seen = Arc::new(Mutex::new(Vec::<Value>::new()));
    let saved = seen.clone();
    let parent_future = async move {
        let submitted = request(host.clone(), TASKS_SUBMIT_ROUTE, json!({"calls":[{"id":"spawn-1","name":"spawn_agent","arguments":{"task_instructions":"child task","allowed_tools":["spawn_agent"],"read_only":false}}]})).await;
        saved.lock().unwrap().push(submitted);
        let inbox = request(host, INBOX_WAIT_ROUTE, json!({})).await;
        saved.lock().unwrap().push(inbox);
        Ok(0)
    };
    let parent_handle = driver
        .admit(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            parent_future,
        ))
        .unwrap();
    let mut parent_done = false;
    for _ in 0..40 {
        events
            .recv_timeout(Duration::from_secs(2))
            .expect("driver wake");
        children.admit_next(&mut driver, |start| {
            assert!(start.argv.contains(&"--read-only".to_owned()));
            assert!(
                start.dispatch.tools_list()["tools"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .all(|item| item["name"] == "spawn_agent")
            );
            Ok(HostedSession::new(
                Arc::new(faber::leaf::LeafDispatch),
                async {
                    faber::stdout::println(format_args!("child-result"));
                    Ok(0)
                },
            ))
        });
        if let Some((handle, SessionPoll::Complete(output))) = children.poll_next(&mut driver)
            && handle == parent_handle
        {
            assert_eq!(output.result, Ok(0));
            assert!(output.stdout.is_empty());
            parent_done = true;
            break;
        }
    }
    assert!(parent_done);
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    let receipt: Value =
        serde_json::from_str(seen[0]["results"][0]["output"].as_str().unwrap()).unwrap();
    assert_eq!(receipt["read_only"], true);
    let messages = seen[1]["messages"].as_array().unwrap();
    assert_eq!(messages.len(), 1);
    let note = messages[0].as_str().unwrap();
    assert!(note.contains(receipt["task_id"].as_str().unwrap()));
    assert!(note.contains("child-result"));
    assert_eq!(seen[1]["done"], false);
    assert!(parent.tasks().drain_hosted_inbox().messages.is_empty());
    assert_eq!(
        parent
            .tasks()
            .cancel_task(receipt["task_id"].as_str().unwrap())
            .unwrap()["status"],
        "completed"
    );
    drop(seen);
    cancellation_and_failure(&parent, &mut children, &mut driver);
    cancel_during_wait(&parent, &mut children, &mut driver);
    nested_depth_and_ownership(&parent, &mut children, &mut driver);
    closing_inbox_delivers_before_done();
    cancellation_wakes_owner_and_preserves_unconfirmed();
    backend_held_open_after_cancel_confirms_once();
    zero_outstanding_work_confirms_without_releasing_on_cancel();
    two_independent_children_confirm_independently();
    shutdown_tracks_pending_and_zero_outstanding_children();
    unresolved_backend_blocks_normal_completion_and_ordinary_completion_returns_capacity_once();
    unresolved_child_task_blocks_confirmation_until_settled();
}

fn cancellation_wakes_owner_and_preserves_unconfirmed() {
    let (tx, rx) = mpsc::channel();
    let (queue, mut children) = HostedChildren::new(1, move || {
        let _ = tx.send(());
    });
    let mut driver = HostedDriver::new(2, || {});
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    let mut config = SubagentConfig::new(Arc::new(|_| 0));
    config.api_key = Some("fixture-credential".into());
    register_hosted_subagent_tool(&parent, config, queue);
    let receipt: Value = serde_json::from_str(&parent.call_tool(
        "spawn_agent",
        &json!({"task_instructions":"park on provider"}),
    ))
    .unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let id = receipt["task_id"].as_str().unwrap();
    children.admit_next(&mut driver, |start| {
        assert!(
            !start
                .argv
                .iter()
                .any(|arg| arg.contains("fixture-credential") || arg == "--api-key")
        );
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    });
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Pending))
    ));
    parent.tasks().cancel_task(id).unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(children.cancel_next(&mut driver));
    assert_eq!(driver.len(), 0);
    assert!(children.drain_confirmed().is_empty());
    let status = parent.tasks().status_json(Some(id)).unwrap();
    assert_eq!(status["status"], "failed");
    assert!(status["output"].as_str().unwrap().contains("unconfirmed"));
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"too many"}))
            .contains("capacity")
    );
    let task: AgentHandle = id.parse().unwrap();
    assert!(children.confirm_teardown(task));
    assert!(!children.confirm_teardown(task));
    assert!(
        serde_json::from_str::<Value>(&parent.call_tool(
            "spawn_agent",
            &json!({"task_instructions":"after teardown"})
        ))
        .is_ok()
    );
}

fn cancel_during_wait(
    parent: &CliDispatch,
    children: &mut HostedChildren,
    driver: &mut HostedDriver,
) {
    use std::sync::atomic::{AtomicBool, Ordering};
    let receipt: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"park"})),
    )
    .unwrap();
    let id = receipt["task_id"].as_str().unwrap();
    let ready = Arc::new(AtomicBool::new(false));
    let waker = Arc::new(Mutex::new(None::<std::task::Waker>));
    let flag = ready.clone();
    let saved = waker.clone();
    children.admit_next(driver, |_| {
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::poll_fn(move |cx| {
                if flag.load(Ordering::Acquire) {
                    std::task::Poll::Ready(Ok(0))
                } else {
                    *saved.lock().unwrap() = Some(cx.waker().clone());
                    std::task::Poll::Pending
                }
            }),
        ))
    });
    assert!(matches!(
        children.poll_next(driver),
        Some((_, SessionPoll::Pending))
    ));
    assert_eq!(
        parent.tasks().cancel_task(id).unwrap()["status"],
        "cancelling"
    );
    ready.store(true, Ordering::Release);
    waker.lock().unwrap().take().unwrap().wake();
    assert!(matches!(
        children.poll_next(driver),
        Some((_, SessionPoll::Complete(_)))
    ));
    assert_eq!(
        parent.tasks().status_json(Some(id)).unwrap()["status"],
        "completed"
    );
    assert_eq!(parent.tasks().drain_hosted_inbox().messages.len(), 1);
}

fn nested_depth_and_ownership(
    parent: &CliDispatch,
    children: &mut HostedChildren,
    driver: &mut HostedDriver,
) {
    let receipt: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"first child"})),
    )
    .unwrap();
    let parent_task = receipt["task_id"].as_str().unwrap();
    let nested_receipt = Arc::new(Mutex::new(Value::Null));
    let saved = nested_receipt.clone();
    assert!(children.admit_next(driver, move |start| {
        let nested: Value = serde_json::from_str(
            &start
                .dispatch
                .call_tool("spawn_agent", &json!({"task_instructions":"nested"})),
        )
        .unwrap();
        *saved.lock().unwrap() = nested;
        let host: Arc<dyn HostDispatch> = Arc::new(HostedPlugins::new(
            start.dispatch,
            Arc::new(faber::leaf::LeafDispatch),
            HostedPluginPool::new(1, 4, 4, 2048),
        ));
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            async move {
                let event = request(host, INBOX_WAIT_ROUTE, json!({})).await;
                assert_eq!(event["messages"].as_array().unwrap().len(), 1);
                Ok(0)
            },
        ))
    }));
    assert!(children.admit_next(driver, |start| {
        assert!(!start.dispatch.registry().contains("spawn_agent"));
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            async { Ok(0) },
        ))
    }));
    assert!(matches!(
        children.poll_next(driver),
        Some((_, SessionPoll::Pending))
    ));
    assert!(matches!(
        children.poll_next(driver),
        Some((_, SessionPoll::Complete(_)))
    ));
    assert!(matches!(
        children.poll_next(driver),
        Some((_, SessionPoll::Complete(_)))
    ));
    let nested = nested_receipt.lock().unwrap();
    assert_ne!(nested["owner_id"], receipt["owner_id"]);
    assert!(
        parent
            .tasks()
            .status_json(nested["task_id"].as_str())
            .is_err()
    );
    assert_eq!(
        parent.tasks().status_json(Some(parent_task)).unwrap()["status"],
        "completed"
    );
    assert_eq!(parent.tasks().drain_hosted_inbox().messages.len(), 1);
}

fn cancellation_and_failure(
    parent: &CliDispatch,
    children: &mut HostedChildren,
    driver: &mut HostedDriver,
) {
    let spawn = || {
        serde_json::from_str::<Value>(
            &parent.call_tool("spawn_agent", &json!({"task_instructions":"work"})),
        )
        .unwrap()
    };
    let first = spawn();
    let second = spawn();
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"overload"}))
            .contains("capacity")
    );
    let first_id = first["task_id"].as_str().unwrap();
    let second_id = second["task_id"].as_str().unwrap();
    parent.tasks().cancel_task(first_id).unwrap();
    assert!(children.admit_next(driver, |_| panic!("cancelled child must never start")));
    assert_eq!(
        parent.tasks().status_json(Some(first_id)).unwrap()["status"],
        "cancelled"
    );
    assert!(children.admit_next(driver, |_| Ok(HostedSession::new(
        Arc::new(faber::leaf::LeafDispatch),
        async { Err("child failed".into()) }
    ))));
    assert!(matches!(
        children.poll_next(driver),
        Some((_, SessionPoll::Complete(_)))
    ));
    assert_eq!(
        parent.tasks().status_json(Some(second_id)).unwrap()["status"],
        "failed"
    );
    let messages = parent.tasks().drain_hosted_inbox().messages;
    assert_eq!(messages.len(), 2);
    assert!(messages.iter().any(|note| note.contains(first_id)));
    assert!(
        messages
            .iter()
            .any(|note| note.contains(second_id) && note.contains("child failed"))
    );
    let failed_factory = spawn();
    let failed_id = failed_factory["task_id"].as_str().unwrap();
    assert!(children.admit_next(driver, |_| Err("factory failed".into())));
    assert_eq!(
        parent.tasks().status_json(Some(failed_id)).unwrap()["status"],
        "failed"
    );
    assert_eq!(parent.tasks().drain_hosted_inbox().messages.len(), 1);
}

fn closing_inbox_delivers_before_done() {
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    parent
        .tasks()
        .spawn_detached("fixture", true, |_| {
            TaskOutcome::Completed("terminal".into())
        })
        .unwrap();
    assert!(parent.tasks().wait_for_idle(Duration::from_secs(2)));
    assert!(parent.tasks().shutdown(Duration::ZERO));
    let host: Arc<dyn HostDispatch> = Arc::new(parent);
    let first = crate::block_on(request(host.clone(), INBOX_WAIT_ROUTE, json!({})));
    assert_eq!(first["done"], false);
    assert!(first["messages"][0].as_str().unwrap().contains("terminal"));
    let second = crate::block_on(request(host, INBOX_WAIT_ROUTE, json!({})));
    assert_eq!(second["done"], true);
    assert_eq!(second["messages"].as_array().unwrap().len(), 0);
}

fn new_completion_correlation() -> crate::hosted::completion::Correlation {
    use crate::history::{HistoryBudget, HistorySession};
    use crate::hosted::completion::{CompletionSession, GenerationSettings};
    let history = HistorySession::new(HistoryBudget {
        max_payload_bytes: 1024,
        max_references: 8,
    });
    let catalog = CliDispatch::new(Server::new(ServerConfig::default())).tool_catalog(false);
    let session =
        CompletionSession::new(history.view(), catalog, 1, |_| {}).expect("completion session");
    let _ticket = session
        .submit(GenerationSettings {
            model: "fixture".into(),
            max_tokens: None,
            tools_enabled: false,
        })
        .expect("submit");
    session.admit_next().expect("admit").correlation()
}

fn backend_held_open_after_cancel_confirms_once() {
    let (tx, rx) = mpsc::channel();
    let (queue, mut children) = HostedChildren::new(1, move || {
        let _ = tx.send(());
    });
    let mut driver = HostedDriver::new(2, || {});
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    register_hosted_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)), queue);
    let receipt: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"hold backend"})),
    )
    .unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let id = receipt["task_id"].as_str().unwrap();
    let task: AgentHandle = id.parse().unwrap();
    let completion = BackendHandle::Completion(new_completion_correlation());
    let plugin = BackendHandle::Plugin(1);
    let captured = Arc::new(Mutex::new(None::<ChildTeardown>));
    let saved = captured.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert_eq!(start.teardown.task_id(), task);
        assert!(start.teardown.track(completion));
        assert!(!start.teardown.track(completion));
        assert!(start.teardown.track(plugin));
        *saved.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    let teardown = captured.lock().unwrap().take().unwrap();
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Pending))
    ));
    parent.tasks().cancel_task(id).unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(children.cancel_next(&mut driver));
    assert!(children.drain_confirmed().is_empty());
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"blocked"}))
            .contains("capacity")
    );
    // Completing only one of two backends leaves the child unconfirmed.
    assert!(teardown.complete(completion));
    assert!(!teardown.complete(completion));
    assert!(rx.try_recv().is_err());
    assert!(children.drain_confirmed().is_empty());
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"still blocked"}))
            .contains("capacity")
    );
    // Completing the final backend wakes the owner and queues exactly one confirmation.
    assert!(teardown.complete(plugin));
    assert!(!teardown.complete(plugin));
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(children.drain_confirmed(), vec![task]);
    assert!(children.drain_confirmed().is_empty());
    // Draining alone does not release capacity; owner must confirm_teardown.
    assert!(
        parent
            .call_tool(
                "spawn_agent",
                &json!({"task_instructions":"awaiting confirm"})
            )
            .contains("capacity")
    );
    assert!(children.confirm_teardown(task));
    assert!(!children.confirm_teardown(task));
    assert!(!teardown.track(BackendHandle::Plugin(2)));
    assert!(!teardown.complete(plugin));
    assert!(
        serde_json::from_str::<Value>(&parent.call_tool(
            "spawn_agent",
            &json!({"task_instructions":"after teardown"})
        ))
        .is_ok()
    );
}

fn zero_outstanding_work_confirms_without_releasing_on_cancel() {
    let (tx, rx) = mpsc::channel();
    let (queue, mut children) = HostedChildren::new(1, move || {
        let _ = tx.send(());
    });
    let mut driver = HostedDriver::new(2, || {});
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    register_hosted_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)), queue);
    let receipt: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"idle child"})),
    )
    .unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let id = receipt["task_id"].as_str().unwrap();
    let task: AgentHandle = id.parse().unwrap();
    let captured = Arc::new(Mutex::new(None::<ChildTeardown>));
    let saved = captured.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.attach());
        *saved.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    let teardown = captured.lock().unwrap().take().unwrap();
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Pending))
    ));
    parent.tasks().cancel_task(id).unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(children.cancel_next(&mut driver));
    // Cancellation alone wakes confirmation without releasing the capacity slot.
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"still held"}))
            .contains("capacity")
    );
    assert_eq!(children.drain_confirmed(), vec![task]);
    assert!(children.drain_confirmed().is_empty());
    assert!(!teardown.attach());
    assert!(children.confirm_teardown(task));
    assert!(!children.confirm_teardown(task));
    assert!(
        serde_json::from_str::<Value>(
            &parent.call_tool("spawn_agent", &json!({"task_instructions":"reused slot"}))
        )
        .is_ok()
    );
}

fn two_independent_children_confirm_independently() {
    let (tx, rx) = mpsc::channel();
    let (queue, mut children) = HostedChildren::new(2, move || {
        let _ = tx.send(());
    });
    let mut driver = HostedDriver::new(3, || {});
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    register_hosted_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)), queue);
    let spawn = || {
        let receipt: Value = serde_json::from_str(
            &parent.call_tool("spawn_agent", &json!({"task_instructions":"child"})),
        )
        .unwrap();
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let id = receipt["task_id"].as_str().unwrap().to_owned();
        let task: AgentHandle = id.parse().unwrap();
        (id, task)
    };
    let (id_a, task_a) = spawn();
    let (id_b, task_b) = spawn();
    let corr_a = BackendHandle::Completion(new_completion_correlation());
    let shared_plugin_id = BackendHandle::Plugin(1);
    let teardown_a = Arc::new(Mutex::new(None::<ChildTeardown>));
    let teardown_b = Arc::new(Mutex::new(None::<ChildTeardown>));
    let sa = teardown_a.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.track(corr_a));
        assert!(start.teardown.track(shared_plugin_id));
        *sa.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    let sb = teardown_b.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.track(shared_plugin_id));
        *sb.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    let ta = teardown_a.lock().unwrap().take().unwrap();
    let tb = teardown_b.lock().unwrap().take().unwrap();
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Pending))
    ));
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Pending))
    ));
    parent.tasks().cancel_task(&id_a).unwrap();
    parent.tasks().cancel_task(&id_b).unwrap();
    assert!(children.cancel_next(&mut driver));
    assert!(children.cancel_next(&mut driver));
    assert!(children.drain_confirmed().is_empty());
    // Finish B's plugin handle (same Plugin(1) value as A) and one of A's handles.
    assert!(tb.complete(shared_plugin_id));
    assert!(ta.complete(corr_a));
    // Only B is confirmed; A still holds its own Plugin(1).
    assert_eq!(children.drain_confirmed(), vec![task_b]);
    assert!(children.drain_confirmed().is_empty());
    assert!(children.confirm_teardown(task_b));
    assert!(!tb.complete(shared_plugin_id));
    // One slot opens for a third child while A remains unconfirmed.
    assert!(
        serde_json::from_str::<Value>(
            &parent.call_tool("spawn_agent", &json!({"task_instructions":"child c"}))
        )
        .is_ok()
    );
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"full"}))
            .contains("capacity")
    );
    assert!(ta.complete(shared_plugin_id));
    assert_eq!(children.drain_confirmed(), vec![task_a]);
    assert!(children.confirm_teardown(task_a));
    assert!(!children.confirm_teardown(task_a));
}

fn shutdown_tracks_pending_and_zero_outstanding_children() {
    let (tx, rx) = mpsc::channel();
    let (queue, mut children) = HostedChildren::new(3, move || {
        let _ = tx.send(());
    });
    let mut driver = HostedDriver::new(4, || {});
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    register_hosted_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)), queue);
    let spawn = || {
        let receipt: Value = serde_json::from_str(
            &parent.call_tool("spawn_agent", &json!({"task_instructions":"shutdown"})),
        )
        .unwrap();
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let id = receipt["task_id"].as_str().unwrap().to_owned();
        let task: AgentHandle = id.parse().unwrap();
        (id, task)
    };
    let (_id_held, task_held) = spawn();
    let (_id_idle, task_idle) = spawn();
    let (id_queued, task_queued) = spawn();
    let held_backend = BackendHandle::Plugin(42);
    let held_teardown = Arc::new(Mutex::new(None::<ChildTeardown>));
    let sh = held_teardown.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.track(held_backend));
        *sh.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    assert!(children.admit_next(&mut driver, |start| {
        assert!(start.teardown.attach());
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    let unconfirmed = children.close(&mut driver);
    assert_eq!(unconfirmed.len(), 2);
    assert!(unconfirmed.contains(&task_held));
    assert!(unconfirmed.contains(&task_idle));
    assert!(!unconfirmed.contains(&task_queued));
    assert_eq!(
        parent.tasks().status_json(Some(&id_queued)).unwrap()["status"],
        "cancelled"
    );
    assert_eq!(children.drain_confirmed(), vec![task_idle]);
    assert!(children.drain_confirmed().is_empty());
    let held = held_teardown.lock().unwrap().take().unwrap();
    assert!(held.complete(held_backend));
    assert_eq!(children.drain_confirmed(), vec![task_held]);
    assert!(children.drain_confirmed().is_empty());
    assert!(children.confirm_teardown(task_idle));
    assert!(children.confirm_teardown(task_held));
    assert!(!children.confirm_teardown(task_held));
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"closed"}))
            .contains("closed")
    );
}

fn unresolved_backend_blocks_normal_completion_and_ordinary_completion_returns_capacity_once() {
    let (tx, rx) = mpsc::channel();
    let (queue, mut children) = HostedChildren::new(1, move || {
        let _ = tx.send(());
    });
    let mut driver = HostedDriver::new(2, || {});
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    register_hosted_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)), queue);
    let spawn = || {
        let receipt: Value = serde_json::from_str(
            &parent.call_tool("spawn_agent", &json!({"task_instructions":"complete"})),
        )
        .unwrap();
        rx.recv_timeout(Duration::from_secs(2)).unwrap();
        let id = receipt["task_id"].as_str().unwrap().to_owned();
        let task: AgentHandle = id.parse().unwrap();
        (id, task)
    };
    // Ordinary completion after its backend finished cleanly returns capacity once.
    let (id_ok, task_ok) = spawn();
    let ok_backend = BackendHandle::Plugin(7);
    let ok_teardown = Arc::new(Mutex::new(None::<ChildTeardown>));
    let so = ok_teardown.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.track(ok_backend));
        assert!(start.teardown.complete(ok_backend));
        *so.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            async { Ok(0) },
        ))
    }));
    let ok_td = ok_teardown.lock().unwrap().take().unwrap();
    assert!(children.drain_confirmed().is_empty());
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Complete(_)))
    ));
    assert_eq!(
        parent.tasks().status_json(Some(&id_ok)).unwrap()["status"],
        "completed"
    );
    assert!(children.drain_confirmed().is_empty());
    assert!(!children.confirm_teardown(task_ok));
    assert!(!ok_td.complete(ok_backend));
    // Future completing while a backend is still unresolved stays unconfirmed.
    let (id_held, task_held) = spawn();
    let held_backend = BackendHandle::Plugin(8);
    let held_teardown = Arc::new(Mutex::new(None::<ChildTeardown>));
    let sh = held_teardown.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.track(held_backend));
        *sh.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            async { Ok(0) },
        ))
    }));
    let held_td = held_teardown.lock().unwrap().take().unwrap();
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Complete(_)))
    ));
    let status = parent.tasks().status_json(Some(&id_held)).unwrap();
    assert_eq!(status["status"], "failed");
    assert!(status["output"].as_str().unwrap().contains("unconfirmed"));
    assert!(children.drain_confirmed().is_empty());
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"blocked"}))
            .contains("capacity")
    );
    assert!(held_td.complete(held_backend));
    assert_eq!(children.drain_confirmed(), vec![task_held]);
    assert!(children.confirm_teardown(task_held));
    // Unconfirmed backend failure taints the child even after other backends finish.
    let (id_tainted, task_tainted) = spawn();
    let bad_backend = BackendHandle::Plugin(9);
    let other_backend = BackendHandle::Plugin(10);
    let tainted_teardown = Arc::new(Mutex::new(None::<ChildTeardown>));
    let st = tainted_teardown.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.track(bad_backend));
        assert!(start.teardown.track(other_backend));
        *st.lock().unwrap() = Some(start.teardown);
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    let tainted_td = tainted_teardown.lock().unwrap().take().unwrap();
    assert!(matches!(
        children.poll_next(&mut driver),
        Some((_, SessionPoll::Pending))
    ));
    parent.tasks().cancel_task(&id_tainted).unwrap();
    assert!(children.cancel_next(&mut driver));
    assert!(tainted_td.fail_unconfirmed(bad_backend));
    assert!(!tainted_td.fail_unconfirmed(bad_backend));
    assert!(tainted_td.complete(other_backend));
    assert!(children.drain_confirmed().is_empty());
    assert!(children.confirm_teardown(task_tainted));
}

fn unresolved_child_task_blocks_confirmation_until_settled() {
    let (tx, rx) = mpsc::channel();
    let (queue, mut children) = HostedChildren::new(1, move || {
        let _ = tx.send(());
    });
    let mut driver = HostedDriver::new(2, || {});
    let parent = CliDispatch::new(Server::new(ServerConfig::default())).with_hosted_inbox();
    register_hosted_subagent_tool(&parent, SubagentConfig::new(Arc::new(|_| 0)), queue);
    let receipt: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"child task"})),
    )
    .unwrap();
    rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let id = receipt["task_id"].as_str().unwrap();
    let task: AgentHandle = id.parse().unwrap();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let release_rx = Arc::new(Mutex::new(release_rx));
    let (started_tx, started_rx) = mpsc::channel::<()>();
    let child_tasks_handle = Arc::new(Mutex::new(None::<TaskSupervisor>));
    let saved_tasks = child_tasks_handle.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.attach());
        let child_task_id = start
            .dispatch
            .tasks()
            .spawn_detached("background", false, move |_| {
                let _ = started_tx.send(());
                let _ = release_rx
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2));
                TaskOutcome::Completed("done".into())
            })
            .unwrap();
        assert!(start.teardown.track(BackendHandle::Task(child_task_id)));
        *saved_tasks.lock().unwrap() = Some(start.dispatch.tasks().clone());
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    let child_tasks = child_tasks_handle.lock().unwrap().take().unwrap();
    parent.tasks().cancel_task(id).unwrap();
    assert!(children.cancel_next(&mut driver));
    assert!(children.drain_confirmed().is_empty());
    // Release the detached child task; until the Task backend handle completes,
    // teardown remains unconfirmed.
    release_tx.send(()).unwrap();
    assert!(child_tasks.wait_for_idle(Duration::from_secs(2)));
    assert!(children.drain_confirmed().is_empty());
    assert!(
        parent
            .call_tool("spawn_agent", &json!({"task_instructions":"still held"}))
            .contains("capacity")
    );
    // Test task-only settlement with a second child whose backend is tracked via attach() only.
    assert!(children.confirm_teardown(task));
    let receipt2: Value = serde_json::from_str(
        &parent.call_tool("spawn_agent", &json!({"task_instructions":"task only"})),
    )
    .unwrap();
    let id2 = receipt2["task_id"].as_str().unwrap();
    let task2: AgentHandle = id2.parse().unwrap();
    let (release_tx2, release_rx2) = mpsc::channel::<()>();
    let release_rx2 = Arc::new(Mutex::new(release_rx2));
    let (started_tx2, started_rx2) = mpsc::channel::<()>();
    let child_tasks_handle2 = Arc::new(Mutex::new(None::<TaskSupervisor>));
    let saved_tasks2 = child_tasks_handle2.clone();
    assert!(children.admit_next(&mut driver, move |start| {
        assert!(start.teardown.attach());
        start
            .dispatch
            .tasks()
            .spawn_detached("background", false, move |_| {
                let _ = started_tx2.send(());
                let _ = release_rx2
                    .lock()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(2));
                TaskOutcome::Completed("done".into())
            })
            .unwrap();
        *saved_tasks2.lock().unwrap() = Some(start.dispatch.tasks().clone());
        Ok(HostedSession::new(
            Arc::new(faber::leaf::LeafDispatch),
            std::future::pending(),
        ))
    }));
    started_rx2.recv_timeout(Duration::from_secs(2)).unwrap();
    let child_tasks2 = child_tasks_handle2.lock().unwrap().take().unwrap();
    parent.tasks().cancel_task(id2).unwrap();
    assert!(children.cancel_next(&mut driver));
    assert!(children.drain_confirmed().is_empty());
    release_tx2.send(()).unwrap();
    assert!(child_tasks2.wait_for_idle(Duration::from_secs(2)));
    assert_eq!(children.drain_confirmed(), vec![task2]);
    assert!(children.drain_confirmed().is_empty());
    assert!(children.confirm_teardown(task2));
}
