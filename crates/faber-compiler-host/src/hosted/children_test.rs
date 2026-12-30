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
