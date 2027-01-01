use super::*;
use crate::readiness::{SourceId, WaitSet, WakeBatch};

#[test]
fn retired_attachment_cannot_consume_or_subscribe_to_replacement() {
    let events = Arc::new((Mutex::new(EventQueue::new()), Condvar::new()));
    let old = PoolWait {
        events: Arc::clone(&events),
        generation: 0,
    };
    let set = WaitSet::new();
    let (_, notifier) = set.register_with_notifier(SourceId(77)).unwrap();
    let RegisterStatus::Armed(lease) =
        old.subscribe(SubscriptionMode::Persistent, WakeTarget::WaitSet(notifier))
    else {
        panic!("expected armed subscription")
    };
    let mut batch = WakeBatch::new();
    {
        let mut queue = events.0.lock().unwrap();
        queue.push(Reply::Int(7), 0);
        queue.clear();
        queue.close_and_reset_readiness(&mut batch);
        queue.push(Reply::Int(9), 0);
        assert_eq!(queue.rearm(lease), RearmStatus::Rejected);
        assert_eq!(queue.readiness_stats().active, 0);
    }
    batch.flush();
    let fresh = PoolWait {
        events: Arc::clone(&events),
        generation: 1,
    };
    assert!(old.drain(10).unwrap().is_empty());
    assert_eq!(old.rearm(lease), RearmStatus::Closed);
    assert!(!old.cancel(lease));
    let (_, notifier) = set.register_with_notifier(SourceId(78)).unwrap();
    assert_eq!(
        old.subscribe(SubscriptionMode::OneShot, WakeTarget::WaitSet(notifier)),
        RegisterStatus::Closed
    );
    assert_eq!(fresh.drain(10).unwrap(), vec![Reply::Int(9)]);
}

#[test]
fn blocked_waiters_finish_empty_across_reset_and_leave_new_events() {
    use std::time::Duration;
    let (cmd_sender, _receiver) = wake_channel::<PoolCmd>().unwrap();
    let events = Arc::new((Mutex::new(EventQueue::new()), Condvar::new()));
    let client = Arc::new(PoolClient {
        cmd_sender,
        events: Arc::clone(&events),
    });
    let (attached_tx, attached_rx) = mpsc::channel();
    let (done_tx, done_rx) = mpsc::channel();
    let mut handles = Vec::new();
    for timeout in [-1, 5000] {
        let client = Arc::clone(&client);
        let attached_tx = attached_tx.clone();
        let done_tx = done_tx.clone();
        handles.push(std::thread::spawn(move || {
            let result = client.next_events_attached(timeout, 16, || attached_tx.send(()).unwrap());
            done_tx.send(result).unwrap();
        }));
    }
    let attached = (0..2).all(|_| attached_rx.recv_timeout(Duration::from_secs(2)).is_ok());
    let mut wakes = WakeBatch::new();
    {
        let mut queue = events.0.lock().unwrap();
        queue.close_and_reset_readiness(&mut wakes);
        queue.push(Reply::Int(42), 0);
        events.1.notify_all();
    }
    wakes.flush();
    assert!(attached, "waiters failed to attach");
    for _ in 0..2 {
        assert!(
            done_rx
                .recv_timeout(Duration::from_secs(2))
                .expect("waiter stalled")
                .is_empty()
        );
    }
    for handle in handles {
        handle.join().unwrap();
    }
    client.cmd_sender.close_write_fd();
    assert_eq!(events.0.lock().unwrap().pop_batch(16), vec![Reply::Int(42)]);
}
