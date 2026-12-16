//! Worker-pool scheduling controls for small launches and multiworker ordering.

use crate::{WorkerPool, WorkerPriority};
use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::sync::{
    Arc, Barrier, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::thread::{self, ThreadId};
use std::time::Duration;

fn pool(workers: usize) -> WorkerPool {
    WorkerPool::new(
        NonZeroUsize::new(workers).expect("nonzero workers"),
        WorkerPriority::Normal,
    )
}

#[test]
fn empty_and_single_chunk_launches_run_inline_and_capture_faults() {
    for workers in [1, 4] {
        let pool = pool(workers);
        let caller = thread::current().id();
        assert_eq!(pool.run_chunks(0, move |_| caller), Vec::new());
        let out = pool.run_chunks(1, move |index| {
            assert_eq!(index, 0);
            assert_eq!(thread::current().id(), caller);
            42
        });
        assert_eq!(out, vec![Ok(42)], "{workers} workers");

        let fault = pool.run_chunks(1, |_| -> usize { panic!("single chunk fault") });
        assert!(
            fault[0]
                .as_ref()
                .is_err_and(|message| message.contains("single chunk fault")),
            "{workers} workers: {fault:?}"
        );
        assert_eq!(pool.run_chunks(1, |index| index), vec![Ok(0)]);
    }
}

#[test]
fn multiworker_launch_uses_workers_and_returns_results_in_chunk_order() {
    let workers = 4;
    let pool = pool(workers);
    let rendezvous = Arc::new(Barrier::new(workers));
    let worker_ids = Arc::new(Mutex::new(HashSet::<ThreadId>::new()));
    let out = pool.run_chunks(workers as u64, {
        let rendezvous = Arc::clone(&rendezvous);
        let worker_ids = Arc::clone(&worker_ids);
        move |index| {
            worker_ids
                .lock()
                .expect("worker ids")
                .insert(thread::current().id());
            rendezvous.wait();
            if index == 0 {
                thread::sleep(Duration::from_millis(5));
            }
            index * 3
        }
    });
    assert_eq!(out, vec![Ok(0), Ok(3), Ok(6), Ok(9)]);
    assert_eq!(
        worker_ids.lock().expect("worker ids").len(),
        workers,
        "every worker participates"
    );
}

struct DropFlag(Arc<AtomicBool>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

#[test]
fn single_chunk_completion_waits_for_captured_work_drop() {
    let pool = pool(1);
    let dropped = Arc::new(AtomicBool::new(false));
    let flag = DropFlag(Arc::clone(&dropped));
    let out = pool.run_chunks(1, move |index| {
        thread::sleep(Duration::from_micros(200));
        assert!(!flag.0.load(Ordering::Relaxed));
        index
    });
    assert_eq!(out, vec![Ok(0)]);
    assert!(dropped.load(Ordering::Relaxed));
    assert_eq!(pool.run_chunks(1, |index| index), vec![Ok(0)]);
}

#[test]
fn multi_chunk_panics_keep_their_index_and_the_pool_remains_usable() {
    for workers in [1, 4] {
        let pool = pool(workers);
        let out = pool.run_chunks(64, |index| {
            if index % 16 == 0 {
                thread::sleep(Duration::from_micros(50));
            }
            assert_ne!(index, 23, "multi chunk fault");
            index * 2
        });
        for (index, outcome) in out.into_iter().enumerate() {
            let index = index as u64;
            if index == 23 {
                assert!(
                    outcome
                        .as_ref()
                        .is_err_and(|message| message.contains("multi chunk fault")),
                    "{workers} workers: {outcome:?}"
                );
            } else {
                assert_eq!(outcome, Ok(index * 2), "{workers} workers");
            }
        }
        let out = pool.run_chunks(8, |index| index);
        assert_eq!(out, (0..8).map(Ok).collect::<Vec<_>>());
    }
}

#[test]
fn concurrent_run_chunks_calls_keep_their_own_ordered_results() {
    let pool = Arc::new(pool(4));
    let start = Arc::new(Barrier::new(3));
    let mut callers = Vec::new();
    for base in [1_000u64, 2_000] {
        let pool = Arc::clone(&pool);
        let start = Arc::clone(&start);
        callers.push(thread::spawn(move || {
            start.wait();
            for round in 0..20u64 {
                let out = pool.run_chunks(32, move |index| index + base + round);
                for (index, outcome) in out.into_iter().enumerate() {
                    assert_eq!(outcome, Ok(index as u64 + base + round));
                }
            }
        }));
    }
    start.wait();
    for caller in callers {
        caller.join().expect("concurrent caller succeeds");
    }
}

struct PanicOnDrop;

impl Drop for PanicOnDrop {
    fn drop(&mut self) {
        panic!("worker capture drop fault");
    }
}

#[test]
fn completed_multi_chunk_results_survive_worker_loss_during_cleanup() {
    let pool = pool(1);
    let capture = PanicOnDrop;
    let out = pool.run_chunks(4, move |index| {
        let _keep_capture_live = &capture;
        index
    });
    assert_eq!(out, (0..4).map(Ok).collect::<Vec<_>>());

    let out = pool.run_chunks(2, |index| index);
    assert_eq!(out.len(), 2);
    assert!(out.into_iter().all(|outcome| outcome.is_err()));
    // An inline launch remains usable even when every worker has been lost.
    let caller = thread::current().id();
    assert_eq!(
        pool.run_chunks(1, move |_| thread::current().id() == caller),
        vec![Ok(true)]
    );
}

#[test]
fn a_worker_exiting_after_a_capture_drop_panic_is_not_selected_again() {
    struct DropFault {
        callers: Arc<Mutex<HashSet<ThreadId>>>,
        dropped_on_caller: Arc<AtomicBool>,
    }
    impl Drop for DropFault {
        fn drop(&mut self) {
            if self
                .callers
                .lock()
                .expect("caller ids")
                .contains(&thread::current().id())
            {
                self.dropped_on_caller.store(true, Ordering::SeqCst);
            }
            panic!("worker capture drop fault");
        }
    }

    let workers = 8;
    let pool = pool(workers);
    let callers = Arc::new(Mutex::new(HashSet::from([thread::current().id()])));
    let dropped_on_caller = Arc::new(AtomicBool::new(false));
    // Each round's last share release panics on a worker and loses it, and
    // the next round follows the collection immediately: it must not select
    // the worker that is still unwinding, or that worker's unclaimed share
    // would be dropped on this thread.
    let mut rounds = Vec::new();
    for round in 0..workers as u64 {
        let capture = DropFault {
            callers: Arc::clone(&callers),
            dropped_on_caller: Arc::clone(&dropped_on_caller),
        };
        rounds.push(pool.run_chunks(workers as u64, move |index| {
            let _capture = &capture;
            index + round
        }));
    }
    for (round, out) in rounds.into_iter().enumerate() {
        assert_eq!(
            out,
            (0..workers as u64)
                .map(|index| Ok(index + round as u64))
                .collect::<Vec<_>>(),
            "round {round}"
        );
    }
    // Every worker exited through a capture drop fault, so the pool reports
    // lost chunks instead of dropping a capture on this thread, and an
    // inline launch still runs on the caller.
    let lost = pool.run_chunks(2, |index| index);
    assert!(lost.iter().all(|outcome| outcome.is_err()), "{lost:?}");
    let caller = thread::current().id();
    assert_eq!(
        pool.run_chunks(1, move |_| thread::current().id() == caller),
        vec![Ok(true)]
    );
    assert!(!dropped_on_caller.load(Ordering::SeqCst));
}

#[test]
fn repeated_dispatches_drop_captures_on_workers_and_preserve_results() {
    struct CheckDrop {
        caller: ThreadId,
        dropped_on_caller: Arc<AtomicBool>,
    }
    impl Drop for CheckDrop {
        fn drop(&mut self) {
            if thread::current().id() == self.caller {
                self.dropped_on_caller.store(true, Ordering::SeqCst);
            }
        }
    }
    let pool = pool(4);
    let dropped_on_caller = Arc::new(AtomicBool::new(false));
    for round in 0..1000 {
        let capture = CheckDrop {
            caller: thread::current().id(),
            dropped_on_caller: Arc::clone(&dropped_on_caller),
        };
        let out = pool.run_chunks(4, move |index| {
            let _capture = &capture;
            index + round
        });
        assert_eq!(
            out,
            (0..4).map(|index| Ok(index + round)).collect::<Vec<_>>()
        );
    }
    assert!(!dropped_on_caller.load(Ordering::SeqCst));
}
