use super::node::WorkerEventGuard;
use super::types::NodeEventQueue;
use std::sync::{Arc, Barrier, Condvar, Mutex, mpsc};
use std::time::Duration;

#[test]
fn unexpected_worker_exit_wakes_all_attached_waiters_with_failure() {
    let queue = Arc::new((Mutex::new(NodeEventQueue::default()), Condvar::new()));
    let ready = Arc::new(Barrier::new(3));
    let (tx, rx) = mpsc::channel();
    for _ in 0..2 {
        let queue = Arc::clone(&queue);
        let ready = Arc::clone(&ready);
        let tx = tx.clone();
        std::thread::spawn(move || {
            ready.wait();
            let (lock, cv) = &*queue;
            let mut guard = lock.lock().unwrap();
            while guard.terminal.is_none() {
                guard = cv.wait(guard).unwrap();
            }
            tx.send(guard.terminal.as_ref().and_then(Clone::clone))
                .unwrap();
        });
    }
    ready.wait();
    drop(WorkerEventGuard::new(Arc::clone(&queue)));
    for _ in 0..2 {
        assert_eq!(
            rx.recv_timeout(Duration::from_secs(2)).unwrap().as_deref(),
            Some("mesh worker exited unexpectedly")
        );
    }
}
