use super::{TaskControl, TaskSupervisor};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::Duration;

#[test]
fn notify_task_wakes_inbox_wait_while_poll_task_stays_quiet() {
    let tasks = TaskSupervisor::new();
    let poll_id = tasks.spawn_detached("quiet_tool", false, |_| {
        thread::sleep(Duration::from_millis(10));
        Ok("quiet-result".to_owned())
    });
    // No active notify tasks: wait_inbox returns done immediately.
    let immediate = tasks.wait_inbox(None);
    assert!(immediate.done);
    assert!(immediate.messages.is_empty());

    let notify_id = tasks.spawn_detached("loud_tool", true, |_| {
        thread::sleep(Duration::from_millis(30));
        Ok("loud-result".to_owned())
    });
    let woken = tasks.wait_inbox(None);
    assert!(!woken.done);
    assert_eq!(woken.messages.len(), 1);
    assert!(woken.messages[0].contains(&notify_id));
    assert!(woken.messages[0].contains("loud-result"));

    // Poll task never entered the inbox, but its result is available via status_json.
    thread::sleep(Duration::from_millis(20));
    let poll_status = tasks.status_json(Some(&poll_id)).expect("poll status");
    assert_eq!(poll_status["status"], "completed");
    assert_eq!(poll_status["output"], "quiet-result");
}

#[test]
fn pause_resume_with_steering_and_cancel_work_on_control_handle() {
    let tasks = TaskSupervisor::new();
    let reached_second = Arc::new(AtomicBool::new(false));
    let reached_clone = Arc::clone(&reached_second);

    let id = tasks.spawn_detached("subagent", true, move |control: TaskControl| {
        thread::sleep(Duration::from_millis(25));
        let poll = control.checkpoint();
        if poll.cancelled {
            return Ok("cancelled".to_owned());
        }
        reached_clone.store(true, Ordering::SeqCst);
        Ok(format!("steered:{}", poll.messages.join("|")))
    });

    tasks.pause_task(&id).expect("pause");
    thread::sleep(Duration::from_millis(40));
    assert!(
        !reached_second.load(Ordering::SeqCst),
        "paused task must stay parked"
    );

    tasks
        .resume_task(&id, Some("focus on ISA".to_owned()))
        .expect("resume");
    let woken = tasks.wait_inbox(None);
    assert_eq!(woken.messages.len(), 1);
    assert!(woken.messages[0].contains("steered:focus on ISA"));
}

#[test]
fn cancelled_notify_task_delivers_cancelled_notification_once() {
    let tasks = TaskSupervisor::new();
    let id = tasks.spawn_detached("long_job", true, |control: TaskControl| {
        while !control.is_cancelled() {
            thread::sleep(Duration::from_millis(5));
        }
        Ok("exited".to_owned())
    });

    let cancelled = tasks.cancel_task(&id).expect("cancel");
    assert_eq!(cancelled["status"], "cancelled");

    let woken = tasks.wait_inbox(None);
    assert!(!woken.done);
    assert_eq!(woken.messages.len(), 1);
    assert!(woken.messages[0].contains(&id));
    assert!(woken.messages[0].contains("cancelled"));

    // Allow the background thread to reach finish_task and ensure no duplicate notification arrives.
    thread::sleep(Duration::from_millis(25));
    let drained = tasks.drain_inbox();
    assert!(drained.messages.is_empty());
    assert!(drained.done);
}
