use super::{TaskControl, TaskOutcome, TaskSupervisor};
use crate::{AgentHandle, HandleKind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::channel;
use std::thread;
use std::time::Duration;

#[test]
fn notify_task_wakes_inbox_wait_while_poll_task_stays_quiet() {
    let tasks = TaskSupervisor::new();
    let poll_id = tasks
        .spawn_detached("quiet_tool", false, |_| {
            thread::sleep(Duration::from_millis(10));
            Ok("quiet-result".to_owned())
        })
        .unwrap()
        .to_string();
    // No active notify tasks: wait_inbox returns done immediately.
    let immediate = tasks.wait_inbox(None);
    assert!(immediate.done);
    assert!(immediate.messages.is_empty());

    let notify_id = tasks
        .spawn_detached("loud_tool", true, |_| {
            thread::sleep(Duration::from_millis(30));
            Ok("loud-result".to_owned())
        })
        .unwrap()
        .to_string();
    let woken = tasks.wait_inbox(None);
    assert!(!woken.done);
    assert_eq!(woken.messages.len(), 1);
    assert!(woken.messages[0].contains(&notify_id));
    assert!(woken.messages[0].contains("loud-result"));

    // Poll task never entered the inbox, but its result is available via status_json.
    assert!(tasks.wait_for_idle(Duration::from_secs(2)));
    let poll_status = tasks.status_json(Some(&poll_id)).expect("poll status");
    assert_eq!(poll_status["status"], "completed");
    assert_eq!(poll_status["output"], "quiet-result");
}

#[test]
fn pause_resume_with_steering_and_cancel_work_on_control_handle() {
    let tasks = TaskSupervisor::new();
    let reached_second = Arc::new(AtomicBool::new(false));
    let reached_clone = Arc::clone(&reached_second);

    let id = tasks
        .spawn_detached("subagent", true, move |control: TaskControl| {
            thread::sleep(Duration::from_millis(25));
            let poll = control.checkpoint();
            if poll.cancelled {
                return Ok("cancelled".to_owned());
            }
            reached_clone.store(true, Ordering::SeqCst);
            Ok(format!("steered:{}", poll.messages.join("|")))
        })
        .unwrap()
        .to_string();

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
    let (requested, signal) = channel();
    let (ack, confirmed) = channel();
    let hooks = tasks.clone();
    let handle = tasks
        .spawn_detached_with_id("long_job", true, move |id, control| {
            control.on_cancel(move || {
                // Hooks can poll without deadlocking on the supervisor.
                requested
                    .send(hooks.status_json(Some(&id.to_string())).unwrap())
                    .unwrap();
            });
            confirmed.recv_timeout(Duration::from_secs(2)).unwrap();
            TaskOutcome::Cancelled
        })
        .unwrap();
    let id = handle.to_string();
    tasks.push_event(handle, "started").unwrap();
    let progress = tasks.drain_inbox();
    assert_eq!(progress.messages.len(), 1);
    assert!(progress.messages[0].contains("running e"));
    tasks.pause_task(&id).unwrap();
    let pending = tasks.cancel_task(&id).expect("cancel");
    assert_eq!(pending["status"], "cancelling");
    assert!(pending.get("output").is_none());
    assert_eq!(
        signal.recv_timeout(Duration::from_secs(2)).unwrap()["status"],
        "cancelling"
    );
    assert_eq!(tasks.cancel_task(&id).unwrap()["status"], "cancelling");
    assert!(tasks.pause_task(&id).is_err());
    assert!(tasks.resume_task(&id, None).is_err());
    tasks.push_event(handle, "late").unwrap();
    let batch = tasks.drain_inbox();
    assert_eq!(batch.pending_notify, 1);
    assert!(batch.messages.is_empty());
    assert!(!tasks.wait_for_idle(Duration::ZERO));
    ack.send(()).unwrap();

    let woken = tasks.wait_inbox(None);
    assert!(!woken.done);
    assert_eq!(woken.messages.len(), 1);
    assert!(woken.messages[0].contains(&id));
    assert!(woken.messages[0].contains("cancelled"));

    assert_eq!(tasks.status_json(Some(&id)).unwrap()["status"], "cancelled");
    assert_eq!(tasks.cancel_task(&id).unwrap()["status"], "cancelled");
    tasks.push_event(handle, "late").unwrap();
    let drained = tasks.drain_inbox();
    assert!(drained.messages.is_empty());
    assert!(drained.done);
}

#[test]
fn shutdown_keeps_quiet_jobs_pending_until_their_real_outcome() {
    for (outcome, status, output) in [
        (TaskOutcome::Completed("done".into()), "completed", "done"),
        (
            TaskOutcome::Failed("stop refused".into()),
            "failed",
            "error: stop refused",
        ),
        (TaskOutcome::Cancelled, "cancelled", "task cancelled"),
    ] {
        let tasks = TaskSupervisor::new();
        let (release, reached) = channel();
        let id = tasks
            .spawn_detached("job", false, move |control| {
                reached.recv_timeout(Duration::from_secs(2)).unwrap();
                assert!(control.checkpoint().cancelled);
                outcome
            })
            .unwrap()
            .to_string();
        assert!(!tasks.shutdown(Duration::ZERO));
        assert!(!tasks.shutdown(Duration::ZERO));
        assert!(
            tasks
                .spawn_detached("late", false, |_| Ok("late".into()))
                .is_err()
        );
        assert_eq!(
            tasks.status_json(Some(&id)).unwrap()["status"],
            "cancelling"
        );
        assert!(!tasks.wait_for_idle(Duration::ZERO));
        release.send(()).unwrap();
        assert!(tasks.wait_for_idle(Duration::from_secs(2)));
        let result = tasks.cancel_task(&id).unwrap();
        assert_eq!(result["status"], status);
        assert_eq!(result["output"], output);
        assert!(tasks.drain_inbox().messages.is_empty());
    }
}

#[test]
fn unconfirmed_cleanup_is_a_failed_task_and_failed_shutdown() {
    let tasks = TaskSupervisor::new();
    let id = tasks
        .spawn_detached("backend", true, |_| {
            TaskOutcome::ShutdownUnconfirmed("backend did not acknowledge stop".into())
        })
        .unwrap();
    assert!(!tasks.shutdown(Duration::from_secs(2)));
    assert!(tasks.wait_for_idle(Duration::ZERO));
    assert_eq!(
        tasks.status_json(Some(&id.to_string())).unwrap()["status"],
        "failed"
    );
    let batch = tasks.drain_inbox();
    assert_eq!(batch.messages.len(), 1);
    assert!(batch.messages[0].contains("backend did not acknowledge stop"));
    assert!(tasks.drain_inbox().done);
}

#[test]
fn handles_are_global_but_lookup_and_control_are_session_local() {
    let first = TaskSupervisor::new();
    let other = TaskSupervisor::new();
    let owner = first.agent_id().unwrap();
    assert_eq!(owner, first.clone().agent_id().unwrap());
    assert!(owner.is_kind(HandleKind::Agent));
    let job = first
        .spawn_detached("job", false, |_| Ok("done".into()))
        .unwrap();
    let second = other
        .spawn_detached("job", false, |_| Ok("done".into()))
        .unwrap();
    let artifact = AgentHandle::allocate(HandleKind::Artifact).unwrap();
    let worker = AgentHandle::allocate(HandleKind::Worker).unwrap();
    let ids = [
        owner,
        other.agent_id().unwrap(),
        job,
        second,
        artifact,
        worker,
    ];
    assert!(ids.windows(2).all(|pair| pair[0].index() < pair[1].index()));
    assert!(job.is_kind(HandleKind::Task));
    let id = job.to_string();
    assert_eq!(
        first.status_json(Some(&id)).unwrap()["owner_id"],
        owner.to_string()
    );
    for invalid in [&id, "t1", &owner.to_string(), &worker.to_string()] {
        assert!(other.status_json(Some(invalid)).is_err());
        assert!(other.cancel_task(invalid).is_err());
        assert!(other.resume_task(invalid, None).is_err());
        assert!(other.pause_task(invalid).is_err());
    }
    assert!(other.push_event(job, "foreign").is_err());
}
