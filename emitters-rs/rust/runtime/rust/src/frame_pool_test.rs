//! Static-handler executor behavior under nested blocking work.

use crate::frame::HandlerPool;
use std::sync::mpsc;
use std::time::Duration;

#[test]
fn nested_blocking_work_gets_a_thread_when_every_worker_is_busy() {
    let pool = HandlerPool::default();
    let nested_pool = pool.clone();
    let (outer_done_sender, outer_done_receiver) = mpsc::channel();

    pool.submit_for_test(move || {
        let (nested_done_sender, nested_done_receiver) = mpsc::channel();
        nested_pool.submit_for_test(move || {
            nested_done_sender
                .send(())
                .expect("nested completion receiver");
        });
        nested_done_receiver
            .recv_timeout(Duration::from_secs(5))
            .expect("nested handler completes while outer worker is blocked");
        outer_done_sender
            .send(())
            .expect("outer completion receiver");
    });

    outer_done_receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("outer handler completes");
    assert_eq!(pool.thread_starts_for_test(), 2);
}

#[test]
fn idle_workers_retire_after_the_timeout() {
    let pool = HandlerPool::default();
    let (finished_sender, finished_receiver) = mpsc::channel();
    pool.submit_for_test(move || {
        finished_sender
            .send(())
            .expect("handler completion receiver");
    });
    finished_receiver
        .recv_timeout(Duration::from_secs(5))
        .expect("handler completes before retiring");

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while pool.thread_exits_for_test() == 0 {
        assert!(
            std::time::Instant::now() < deadline,
            "idle worker did not retire"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(pool.thread_starts_for_test(), 1);
    assert_eq!(pool.idle_workers_for_test(), 0);
}
