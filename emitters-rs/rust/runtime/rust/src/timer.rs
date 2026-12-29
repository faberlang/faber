//! Shared monotonic sleep deadlines for the default host dispatcher.
use crate::{Cancellation, DispatchError, ResponseSender};
use faber_leaf::Arg;
use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const LIMIT: usize = 4096;
const CANCEL_POLL: Duration = Duration::from_millis(5);
const ROUTE: &str = "tempus:dormiet";

struct Entry {
    responses: ResponseSender,
    cancellation: Cancellation,
}

#[derive(Default)]
struct State {
    entries: BTreeMap<(Instant, u64), Entry>,
    next: u64,
    shutdown: bool,
}

struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

struct Timer {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    limit: usize,
}

impl Timer {
    fn new(limit: usize) -> Self {
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        let worker_shared = Arc::clone(&shared);
        let worker = thread::spawn(move || run(&worker_shared));
        Self {
            shared,
            worker: Some(worker),
            limit,
        }
    }

    fn insert(&self, deadline: Instant, entry: Entry) -> Result<(), DispatchError> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.entries.len() >= self.limit {
            return Err(DispatchError::new(
                "timer_capacity",
                "timer capacity exhausted",
            ));
        }
        let id = state.next;
        state.next = state.next.wrapping_add(1);
        state.entries.insert((deadline, id), entry);
        self.shared.changed.notify_one();
        Ok(())
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.shutdown = true;
            self.shared.changed.notify_one();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn run(shared: &Shared) {
    let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        let now = Instant::now();
        let ready: Vec<_> = state
            .entries
            .iter()
            .filter_map(|(key, entry)| {
                (state.shutdown || key.0 <= now || entry.cancellation.is_cancelled())
                    .then_some(*key)
            })
            .collect();
        if !ready.is_empty() {
            let shutdown = state.shutdown;
            let entries: Vec<_> = ready
                .into_iter()
                .filter_map(|key| state.entries.remove(&key))
                .collect();
            drop(state);
            for entry in entries {
                if shutdown || entry.cancellation.is_cancelled() {
                    let _ = entry.responses.cancel();
                } else {
                    let _ = entry.responses.done();
                }
            }
            state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            continue;
        }
        if state.shutdown {
            return;
        }
        state = if let Some((deadline, _)) = state.entries.keys().next() {
            let wait = deadline.saturating_duration_since(now).min(CANCEL_POLL);
            shared
                .changed
                .wait_timeout(state, wait)
                .unwrap_or_else(|e| e.into_inner())
                .0
        } else {
            shared
                .changed
                .wait(state)
                .unwrap_or_else(|e| e.into_inner())
        };
    }
}

static TIMER: OnceLock<Timer> = OnceLock::new();

pub(crate) fn start(
    args: &[Arg],
    responses: ResponseSender,
    cancellation: Cancellation,
) -> Result<(), DispatchError> {
    if cancellation.is_cancelled() {
        let _ = responses.cancel();
        return Ok(());
    }
    let ms = match args.first() {
        Some(Arg::Int(ms)) if *ms >= 0 => *ms as u64,
        _ => {
            let _ = responses.error_with_facts("InvalidArgument", ROUTE);
            return Ok(());
        }
    };
    if ms == 0 {
        let _ = responses.done();
        return Ok(());
    }
    let Some(deadline) = Instant::now().checked_add(Duration::from_millis(ms)) else {
        let _ = responses.error_with_facts("InvalidArgument", ROUTE);
        return Ok(());
    };
    TIMER.get_or_init(|| Timer::new(LIMIT)).insert(
        deadline,
        Entry {
            responses,
            cancellation,
        },
    )
}

#[cfg(test)]
#[path = "timer_test.rs"]
mod timer_test;
