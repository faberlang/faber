use super::super::manifest::load_single_manifest;
use super::{
    CapturedStreams, ControlRequest, ControlResponse, DEFAULT_MAX_FRAME_BYTES, DispatchPolicy,
    EventHub, EventSender, FrameError, HubWait, IsolatedCommandBackend, IsolatedCommandJob,
    JobIdentity, JobSpec, PROTOCOL_VERSION, ProcessWorkerBackend, ProcessWorkerConfig,
    ResidentSupervisor, StreamPolicy, SupervisorConfig, SupervisorError, TerminalResult,
    TerminalStatus, TimeoutPhase, WorkerBackend, WorkerConcurrencyMode, WorkerEvent,
    WorkerEventKind, WorkerFailure, WorkerIsolationConfig, WorkerOutcome, encode_frame, read_frame,
};
use std::collections::{BTreeMap, VecDeque};
use std::io::Cursor;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

fn ok_outcome(tag: &str) -> WorkerOutcome {
    WorkerOutcome {
        exit_code: 0,
        streams: CapturedStreams {
            stdout: tag.as_bytes().to_vec(),
            stderr: Vec::new(),
            stdout_truncated: false,
            stderr_truncated: false,
            stdout_discarded_bytes: 0,
            stderr_discarded_bytes: 0,
        },
    }
}

fn identity_for<P>(job: &JobSpec<P>, worker_generation: u64) -> JobIdentity {
    JobIdentity {
        report_index: job.report_index,
        case_id: job.case_id.clone(),
        target: job.target.clone(),
        attempt: job.attempt,
        worker_generation,
    }
}

fn make_job<P>(report_index: usize, payload: P, timeout: Duration) -> JobSpec<P> {
    JobSpec {
        report_index,
        case_id: format!("case-{report_index:04}"),
        target: "clif-jit".to_owned(),
        attempt: 1,
        fingerprint: Some(format!("fp-{report_index:04}")),
        timeout,
        workspace_dir: None,
        payload,
    }
}

#[derive(Clone)]
enum ScriptedAction {
    /// Complete immediately with `released = true`.
    Complete { delay: Duration, stdout: String },
    /// Complete with `released = false`, then send `Released` after `release_delay`.
    CompleteThenRelease {
        delay: Duration,
        release_delay: Duration,
        stdout: String,
    },
    /// Complete with `released = false` and never send `Released`.
    CompleteWithoutRelease { delay: Duration, stdout: String },
    /// Send `Released` without ever sending `Completed`.
    ReleaseWithoutComplete { delay: Duration },
    /// Worker process crashes/traps while running this job.
    Trap {
        delay: Duration,
        exit_code: Option<i32>,
        signal: Option<i32>,
    },
    /// Worker stalls past the timeout; records `(sender, generation, identity)` so the test can
    /// inject a late reply after replacement.
    HangAndRecordLate {
        late_store: Arc<Mutex<Vec<(usize, u64, JobIdentity, EventSender)>>>,
    },
    /// Worker emits a corrupt protocol frame event.
    MalformedFrame { delay: Duration, detail: String },
    /// Worker emits a `Completed` frame carrying a mismatched `case_id` / `attempt`.
    MismatchedIdentity { delay: Duration },
}

struct MockWorkerState {
    spawn_events: Vec<(usize, u64)>,
    terminated: Vec<(usize, u64)>,
    shutdowns: Vec<(usize, u64)>,
    dispatched: Vec<(usize, u64, usize)>,
    /// Tracks active job count per worker slot to prove <= 1 active program per process.
    active_per_worker: BTreeMap<(usize, u64), usize>,
    max_active_per_worker: usize,
}

impl MockWorkerState {
    fn new() -> Self {
        Self {
            spawn_events: Vec::new(),
            terminated: Vec::new(),
            shutdowns: Vec::new(),
            dispatched: Vec::new(),
            active_per_worker: BTreeMap::new(),
            max_active_per_worker: 0,
        }
    }
}

struct ScriptedBackend {
    senders: BTreeMap<(usize, u64), EventSender>,
    state: Arc<Mutex<MockWorkerState>>,
    threads: Vec<thread::JoinHandle<()>>,
}

impl ScriptedBackend {
    fn new() -> (Self, Arc<Mutex<MockWorkerState>>) {
        let state = Arc::new(Mutex::new(MockWorkerState::new()));
        (
            Self {
                senders: BTreeMap::new(),
                state: Arc::clone(&state),
                threads: Vec::new(),
            },
            state,
        )
    }

    fn join_all(&mut self) {
        for handle in self.threads.drain(..) {
            drop(handle.join());
        }
    }
}

impl WorkerBackend<ScriptedAction> for ScriptedBackend {
    fn spawn(
        &mut self,
        slot: usize,
        worker_generation: u64,
        events: EventSender,
    ) -> Result<(), String> {
        self.senders.insert((slot, worker_generation), events);
        let mut guard = self.state.lock().expect("lock mock state");
        guard.spawn_events.push((slot, worker_generation));
        guard.active_per_worker.insert((slot, worker_generation), 0);
        Ok(())
    }

    fn submit(
        &mut self,
        slot: usize,
        worker_generation: u64,
        job: &JobSpec<ScriptedAction>,
    ) -> Result<(), String> {
        let tx = self
            .senders
            .get(&(slot, worker_generation))
            .cloned()
            .ok_or_else(|| "missing mock sender".to_owned())?;
        {
            let mut guard = self.state.lock().expect("lock mock state");
            guard
                .dispatched
                .push((slot, worker_generation, job.report_index));
            let count = guard
                .active_per_worker
                .entry((slot, worker_generation))
                .or_insert(0);
            *count += 1;
            let active = *count;
            guard.max_active_per_worker = guard.max_active_per_worker.max(active);
        }
        let id = identity_for(job, worker_generation);
        let action = job.payload.clone();
        let state = Arc::clone(&self.state);
        let handle = thread::spawn(move || match action {
            ScriptedAction::Complete { delay, stdout } => {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                if let Ok(mut guard) = state.lock()
                    && let Some(count) = guard.active_per_worker.get_mut(&(slot, worker_generation))
                {
                    *count = count.saturating_sub(1);
                }
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Completed {
                        identity: id,
                        outcome: ok_outcome(&stdout),
                        released: true,
                    },
                });
            }
            ScriptedAction::CompleteThenRelease {
                delay,
                release_delay,
                stdout,
            } => {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Completed {
                        identity: id.clone(),
                        outcome: ok_outcome(&stdout),
                        released: false,
                    },
                });
                thread::sleep(release_delay);
                if let Ok(mut guard) = state.lock()
                    && let Some(count) = guard.active_per_worker.get_mut(&(slot, worker_generation))
                {
                    *count = count.saturating_sub(1);
                }
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Released { identity: id },
                });
            }
            ScriptedAction::CompleteWithoutRelease { delay, stdout } => {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Completed {
                        identity: id,
                        outcome: ok_outcome(&stdout),
                        released: false,
                    },
                });
            }
            ScriptedAction::ReleaseWithoutComplete { delay } => {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Released { identity: id },
                });
            }
            ScriptedAction::Trap {
                delay,
                exit_code,
                signal,
            } => {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Exited {
                        exit_code,
                        signal,
                        detail: "injected trap".to_owned(),
                    },
                });
            }
            ScriptedAction::HangAndRecordLate { late_store } => {
                late_store
                    .lock()
                    .expect("lock late store")
                    .push((slot, worker_generation, id, tx));
            }
            ScriptedAction::MalformedFrame { delay, detail } => {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Malformed { detail },
                });
            }
            ScriptedAction::MismatchedIdentity { delay } => {
                if !delay.is_zero() {
                    thread::sleep(delay);
                }
                let mut wrong = id;
                wrong.case_id.push_str("-wrong");
                wrong.attempt += 99;
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Completed {
                        identity: wrong,
                        outcome: ok_outcome("wrong-case"),
                        released: true,
                    },
                });
            }
        });
        self.threads.push(handle);
        Ok(())
    }

    fn terminate(&mut self, slot: usize, worker_generation: u64) {
        self.senders.remove(&(slot, worker_generation));
        let mut guard = self.state.lock().expect("lock mock state");
        guard.terminated.push((slot, worker_generation));
    }

    fn shutdown(&mut self, slot: usize, worker_generation: u64) {
        self.senders.remove(&(slot, worker_generation));
        let mut guard = self.state.lock().expect("lock mock state");
        guard.shutdowns.push((slot, worker_generation));
    }
}

#[test]
fn config_rejects_invalid_bounds_and_multithreaded_fork_safe_mode() {
    let mut fork_safe = SupervisorConfig::single_threaded_fork_safe();
    assert!(fork_safe.validate().is_ok());

    fork_safe.max_workers = 2;
    assert!(matches!(
        fork_safe.validate(),
        Err(SupervisorError::InvalidConfig(_))
    ));

    let mut cfg = SupervisorConfig::isolated(2);
    cfg.max_workers = 0;
    assert!(cfg.validate().is_err());

    let mut cfg = SupervisorConfig::isolated(2);
    cfg.max_pending = 0;
    assert!(cfg.validate().is_err());

    let mut cfg = SupervisorConfig::isolated(2);
    cfg.max_window = 0;
    assert!(cfg.validate().is_err());

    let mut cfg = SupervisorConfig::isolated(2);
    cfg.release_timeout = Duration::ZERO;
    assert!(cfg.validate().is_err());

    let mut cfg = SupervisorConfig::isolated(2);
    cfg.max_frame_bytes = 0;
    assert!(cfg.validate().is_err());

    let mut cfg = SupervisorConfig::isolated(2);
    cfg.max_events_per_slot = 0;
    assert!(cfg.validate().is_err());

    let mut cfg = SupervisorConfig::isolated(2);
    cfg.max_consecutive_spawn_failures = 0;
    assert!(cfg.validate().is_err());

    let cfg = SupervisorConfig::isolated(4);
    assert_eq!(cfg.concurrency, WorkerConcurrencyMode::MultiProcessIsolated);
    assert!(cfg.validate().is_ok());
}

#[test]
fn preserves_report_order_while_processing_out_of_order_completions() {
    let (backend, state) = ScriptedBackend::new();
    let cfg = SupervisorConfig {
        max_workers: 3,
        max_pending: 4,
        max_window: 8,
        ..SupervisorConfig::isolated(3)
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let jobs = vec![
        make_job(
            0,
            ScriptedAction::Complete {
                delay: Duration::from_millis(80),
                stdout: "zero".to_owned(),
            },
            Duration::from_secs(2),
        ),
        make_job(
            1,
            ScriptedAction::Complete {
                delay: Duration::from_millis(10),
                stdout: "one".to_owned(),
            },
            Duration::from_secs(2),
        ),
        make_job(
            2,
            ScriptedAction::Complete {
                delay: Duration::from_millis(5),
                stdout: "two".to_owned(),
            },
            Duration::from_secs(2),
        ),
        make_job(
            3,
            ScriptedAction::Complete {
                delay: Duration::from_millis(1),
                stdout: "three".to_owned(),
            },
            Duration::from_secs(2),
        ),
    ];

    let mut results = Vec::new();
    let stats = supervisor
        .run(jobs, &mut |result| results.push(result))
        .expect("run supervisor");

    assert_eq!(stats.emitted, 4);
    assert_eq!(stats.completed, 4);
    assert_eq!(stats.workers_replaced, 0);
    assert_eq!(stats.late_replies_ignored, 0);
    assert!(stats.peak_completed_buffered >= 1);
    let indices: Vec<usize> = results.iter().map(|item| item.report_index).collect();
    assert_eq!(indices, vec![0, 1, 2, 3]);
    let outputs: Vec<&str> = results
        .iter()
        .map(|item| match &item.status {
            TerminalStatus::Completed(out) => {
                std::str::from_utf8(&out.streams.stdout).expect("utf8")
            }
            TerminalStatus::Failed(err) => panic!("unexpected failure: {err:?}"),
        })
        .collect();
    assert_eq!(outputs, vec!["zero", "one", "two", "three"]);
    assert_eq!(state.lock().expect("lock").max_active_per_worker, 1);
}

#[test]
fn holds_next_case_until_previous_result_is_released() {
    let (backend, state) = ScriptedBackend::new();
    let cfg = SupervisorConfig {
        max_workers: 1,
        max_pending: 2,
        max_window: 2,
        release_timeout: Duration::from_secs(2),
        ..SupervisorConfig::single_threaded_fork_safe()
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let jobs = vec![
        make_job(
            0,
            ScriptedAction::CompleteThenRelease {
                delay: Duration::from_millis(5),
                release_delay: Duration::from_millis(45),
                stdout: "first".to_owned(),
            },
            Duration::from_secs(2),
        ),
        make_job(
            1,
            ScriptedAction::Complete {
                delay: Duration::from_millis(5),
                stdout: "second".to_owned(),
            },
            Duration::from_secs(2),
        ),
    ];

    let mut emitted_at = Vec::new();
    let start = Instant::now();
    let stats = supervisor
        .run(jobs, &mut |result| {
            emitted_at.push((
                result.report_index,
                start.elapsed(),
                result.worker_generation,
            ));
        })
        .expect("run supervisor");

    assert_eq!(stats.emitted, 2);
    assert_eq!(stats.completed, 2);
    assert_eq!(stats.releases_confirmed, 2);
    assert_eq!(stats.workers_replaced, 0);
    // Worker reused the exact same generation once released.
    assert_eq!(emitted_at[0].2, emitted_at[1].2);
    // Case 1 could only run after case 0's release arrived (~45ms after case 0 completed).
    assert!(emitted_at[1].1.saturating_sub(emitted_at[0].1) >= Duration::from_millis(30));
    assert_eq!(state.lock().expect("lock").max_active_per_worker, 1);
}

#[test]
fn release_timeout_replaces_worker_without_overwriting_completed_result() {
    let (backend, _state) = ScriptedBackend::new();
    let cfg = SupervisorConfig {
        max_workers: 1,
        max_pending: 2,
        max_window: 2,
        release_timeout: Duration::from_millis(40),
        ..SupervisorConfig::single_threaded_fork_safe()
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let jobs = vec![
        make_job(
            0,
            ScriptedAction::CompleteWithoutRelease {
                delay: Duration::from_millis(5),
                stdout: "kept".to_owned(),
            },
            Duration::from_secs(2),
        ),
        make_job(
            1,
            ScriptedAction::Complete {
                delay: Duration::from_millis(5),
                stdout: "next-worker".to_owned(),
            },
            Duration::from_secs(2),
        ),
    ];

    let mut results = Vec::new();
    let stats = supervisor
        .run(jobs, &mut |result| results.push(result))
        .expect("run supervisor");

    assert_eq!(stats.emitted, 2);
    assert_eq!(stats.completed, 2);
    assert_eq!(stats.release_timeouts, 1);
    assert_eq!(stats.workers_replaced, 1);
    assert_ne!(results[0].worker_generation, results[1].worker_generation);
    assert!(matches!(
        &results[0].status,
        TerminalStatus::Completed(out) if out.streams.stdout == b"kept"
    ));
    assert!(matches!(
        &results[1].status,
        TerminalStatus::Completed(out) if out.streams.stdout == b"next-worker"
    ));
}

#[test]
fn injects_trap_timeout_malformed_mismatch_and_late_reply_from_replaced_worker() {
    let late_store = Arc::new(Mutex::new(Vec::new()));
    let (backend, _state) = ScriptedBackend::new();
    let cfg = SupervisorConfig {
        max_workers: 1,
        max_pending: 4,
        max_window: 8,
        release_timeout: Duration::from_millis(200),
        ..SupervisorConfig::single_threaded_fork_safe()
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let mut results = Vec::new();

    let jobs = vec![
        make_job(
            0,
            ScriptedAction::Complete {
                delay: Duration::from_millis(2),
                stdout: "adj-before".to_owned(),
            },
            Duration::from_secs(2),
        ),
        make_job(
            1,
            ScriptedAction::Trap {
                delay: Duration::from_millis(2),
                exit_code: None,
                signal: Some(6),
            },
            Duration::from_secs(2),
        ),
        make_job(
            2,
            ScriptedAction::HangAndRecordLate {
                late_store: Arc::clone(&late_store),
            },
            Duration::from_millis(40),
        ),
        make_job(
            3,
            ScriptedAction::MalformedFrame {
                delay: Duration::from_millis(2),
                detail: "bad magic header".to_owned(),
            },
            Duration::from_secs(2),
        ),
        make_job(
            4,
            ScriptedAction::MismatchedIdentity {
                delay: Duration::from_millis(2),
            },
            Duration::from_secs(2),
        ),
        make_job(
            5,
            ScriptedAction::ReleaseWithoutComplete {
                delay: Duration::from_millis(2),
            },
            Duration::from_secs(2),
        ),
        make_job(
            6,
            ScriptedAction::Complete {
                delay: Duration::from_millis(2),
                stdout: "adj-after".to_owned(),
            },
            Duration::from_secs(2),
        ),
    ];

    // Verify late reply fencing *while* the replacement worker is actively running a later case.
    let hub = EventHub::new(
        supervisor.slots.len(),
        supervisor.config.max_events_per_slot,
    );
    let event_tx = hub.sender();
    let mut iter = jobs.into_iter();
    let mut input_exhausted = false;
    let mut expected_index = 0_usize;
    let mut policy = super::FifoDispatch;
    let mut injected_late = false;
    loop {
        supervisor.drain_events(&hub);
        supervisor.check_deadlines(Instant::now());
        supervisor.drain_ready(&mut |result| results.push(result));
        if !injected_late
            && let Some((slot, old_gen, old_id, _)) =
                late_store.lock().expect("lock").first().cloned()
            && supervisor.slots[slot].generation > old_gen
        {
            // Inject a late reply from the replaced worker generation targeting both the timed-out
            // case 2 AND a forged reply for the currently active case.
            let _sent = event_tx.send(WorkerEvent {
                slot,
                worker_generation: old_gen,
                kind: WorkerEventKind::Completed {
                    identity: old_id,
                    outcome: ok_outcome("stale-overwrite"),
                    released: true,
                },
            });
            let _sent = event_tx.send(WorkerEvent {
                slot,
                worker_generation: old_gen,
                kind: WorkerEventKind::Completed {
                    identity: JobIdentity {
                        report_index: 3,
                        case_id: "case-0003".to_owned(),
                        target: "clif-jit".to_owned(),
                        attempt: 1,
                        worker_generation: old_gen,
                    },
                    outcome: ok_outcome("stale-adjacent"),
                    released: true,
                },
            });
            injected_late = true;
        }
        loop {
            let pulled = supervisor
                .refill_pending(&mut iter, &mut input_exhausted, &mut expected_index)
                .expect("refill");
            let dispatched = supervisor
                .dispatch_ready_slots(&hub, &mut policy)
                .expect("dispatch");
            supervisor.record_peaks();
            if !pulled && !dispatched {
                break;
            }
        }
        supervisor.drain_ready(&mut |result| results.push(result));
        if input_exhausted
            && supervisor.pending.is_empty()
            && supervisor.completed.is_empty()
            && supervisor.active_count() == 0
            && supervisor.awaiting_release_count() == 0
        {
            break;
        }
        let wait = supervisor.next_wait_duration(Instant::now());
        match hub.wait_for(wait) {
            HubWait::Item(item) => supervisor.handle_hub_item(item),
            HubWait::StaleObserved => {
                supervisor.stats.late_replies_ignored += hub.take_stale_dropped();
            }
            HubWait::Timeout | HubWait::Disconnected => {}
        }
    }
    supervisor.stats.late_replies_ignored += hub.take_stale_dropped();
    supervisor.shutdown_all();
    supervisor.backend.join_all();

    assert!(injected_late, "expected late reply to be injected mid-run");
    assert_eq!(supervisor.stats.emitted, 7);
    assert_eq!(supervisor.stats.completed, 2);
    assert_eq!(supervisor.stats.traps, 1);
    assert_eq!(supervisor.stats.timeouts, 1);
    assert_eq!(supervisor.stats.malformed_responses, 3);
    assert!(supervisor.stats.late_replies_ignored >= 2);
    assert_eq!(supervisor.stats.workers_replaced, 5);

    let indices: Vec<usize> = results.iter().map(|item| item.report_index).collect();
    assert_eq!(indices, vec![0, 1, 2, 3, 4, 5, 6]);
    assert!(matches!(
        &results[0].status,
        TerminalStatus::Completed(out) if out.streams.stdout == b"adj-before"
    ));
    assert!(matches!(
        &results[1].status,
        TerminalStatus::Failed(WorkerFailure::Trap {
            signal: Some(6),
            ..
        })
    ));
    assert!(matches!(
        &results[2].status,
        TerminalStatus::Failed(WorkerFailure::Timeout {
            phase: TimeoutPhase::Execution,
            ..
        })
    ));
    assert!(matches!(
        &results[3].status,
        TerminalStatus::Failed(WorkerFailure::MalformedResponse { .. })
    ));
    assert!(matches!(
        &results[4].status,
        TerminalStatus::Failed(WorkerFailure::MalformedResponse { .. })
    ));
    assert!(matches!(
        &results[5].status,
        TerminalStatus::Failed(WorkerFailure::MalformedResponse { .. })
    ));
    assert!(matches!(
        &results[6].status,
        TerminalStatus::Completed(out) if out.streams.stdout == b"adj-after"
    ));
    // Every worker failure produced a strictly newer generation.
    assert!(results[6].worker_generation > results[0].worker_generation);
}

#[test]
fn bounded_window_memory_holds_live_payloads_within_window_across_large_stream() {
    struct TrackedPayload {
        action: ScriptedAction,
        _bytes: Vec<u8>,
        live: Arc<AtomicUsize>,
    }
    impl Drop for TrackedPayload {
        fn drop(&mut self) {
            self.live.fetch_sub(1, Ordering::AcqRel);
        }
    }

    struct TrackingBackend {
        inner: ScriptedBackend,
        live: Arc<AtomicUsize>,
        peak_live: Arc<AtomicUsize>,
    }

    impl WorkerBackend<TrackedPayload> for TrackingBackend {
        fn spawn(
            &mut self,
            slot: usize,
            worker_generation: u64,
            events: EventSender,
        ) -> Result<(), String> {
            self.inner.spawn(slot, worker_generation, events)
        }

        fn submit(
            &mut self,
            slot: usize,
            worker_generation: u64,
            job: &JobSpec<TrackedPayload>,
        ) -> Result<(), String> {
            let current = self.live.load(Ordering::Acquire);
            self.peak_live.fetch_max(current, Ordering::AcqRel);
            let inner_job = JobSpec {
                report_index: job.report_index,
                case_id: job.case_id.clone(),
                target: job.target.clone(),
                attempt: job.attempt,
                fingerprint: job.fingerprint.clone(),
                timeout: job.timeout,
                workspace_dir: None,
                payload: job.payload.action.clone(),
            };
            self.inner.submit(slot, worker_generation, &inner_job)
        }

        fn terminate(&mut self, slot: usize, worker_generation: u64) {
            self.inner.terminate(slot, worker_generation);
        }

        fn shutdown(&mut self, slot: usize, worker_generation: u64) {
            self.inner.shutdown(slot, worker_generation);
        }
    }

    const TOTAL_CASES: usize = 5_000;
    const MAX_WORKERS: usize = 4;
    const MAX_PENDING: usize = 4;
    const MAX_WINDOW: usize = 8;

    let live = Arc::new(AtomicUsize::new(0));
    let peak_live = Arc::new(AtomicUsize::new(0));
    let (inner, mock_state) = ScriptedBackend::new();
    let backend = TrackingBackend {
        inner,
        live: Arc::clone(&live),
        peak_live: Arc::clone(&peak_live),
    };
    let cfg = SupervisorConfig {
        max_workers: MAX_WORKERS,
        max_pending: MAX_PENDING,
        max_window: MAX_WINDOW,
        ..SupervisorConfig::isolated(MAX_WORKERS)
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");

    let live_for_iter = Arc::clone(&live);
    let peak_for_iter = Arc::clone(&peak_live);
    let jobs = (0..TOTAL_CASES).map(move |idx| {
        let now_live = live_for_iter.fetch_add(1, Ordering::AcqRel) + 1;
        peak_for_iter.fetch_max(now_live, Ordering::AcqRel);
        // Periodic slow head-of-line jobs force out-of-order completions while testing backpressure.
        let delay = if idx % 500 == 0 {
            Duration::from_millis(8)
        } else {
            Duration::ZERO
        };
        make_job(
            idx,
            TrackedPayload {
                action: ScriptedAction::Complete {
                    delay,
                    stdout: String::new(),
                },
                _bytes: vec![0_u8; 4 * 1024],
                live: Arc::clone(&live_for_iter),
            },
            Duration::from_secs(5),
        )
    });

    let mut next_expected = 0_usize;
    let stats = supervisor
        .run(jobs, &mut |result: TerminalResult| {
            assert_eq!(result.report_index, next_expected);
            assert!(matches!(result.status, TerminalStatus::Completed(_)));
            next_expected += 1;
        })
        .expect("run bounded window stream");

    supervisor.backend.inner.join_all();
    assert_eq!(next_expected, TOTAL_CASES);
    assert_eq!(stats.emitted, TOTAL_CASES);
    assert_eq!(stats.completed, TOTAL_CASES);
    assert_eq!(stats.workers_replaced, 0);
    assert!(stats.peak_pending <= MAX_PENDING);
    assert!(stats.peak_active <= MAX_WORKERS);
    assert!(stats.peak_completed_buffered <= MAX_WINDOW);
    assert!(stats.peak_in_window <= MAX_WINDOW);
    // At most MAX_WINDOW payloads were simultaneously alive (plus 1 transient item during
    // refill_pending before push_back check), proving memory stays O(max_window) across 5,000 jobs.
    assert!(
        peak_live.load(Ordering::Acquire) <= MAX_WINDOW,
        "peak live payloads {} exceeded max_window {MAX_WINDOW}",
        peak_live.load(Ordering::Acquire)
    );
    assert_eq!(live.load(Ordering::Acquire), 0);
    assert_eq!(mock_state.lock().expect("lock").max_active_per_worker, 1);
}

#[test]
fn frame_codec_round_trips_and_rejects_malformed_or_oversized_frames() {
    let req = ControlRequest::Run {
        protocol_version: PROTOCOL_VERSION,
        report_index: 7,
        case_id: "reference/arith/add".to_owned(),
        target: "clif-jit".to_owned(),
        attempt: 2,
        worker_generation: 5,
        timeout_ms: 1500,
        workspace_dir: None,
        stream_boundary: None,
        payload: vec![1, 2, 3, 4],
    };
    let bytes = encode_frame(&req, 4096).expect("encode request");
    let mut cursor = Cursor::new(bytes);
    let decoded: Option<ControlRequest> = read_frame(&mut cursor, 4096).expect("decode request");
    assert_eq!(decoded, Some(req));
    // Clean EOF at frame boundary yields Ok(None).
    let eof: Option<ControlRequest> = read_frame(&mut cursor, 4096).expect("clean eof");
    assert_eq!(eof, None);

    // Bad magic rejected.
    let mut bad_magic = Cursor::new(b"NOPE\x00\x00\x00\x00".to_vec());
    assert!(matches!(
        read_frame::<_, ControlResponse>(&mut bad_magic, 4096),
        Err(FrameError::InvalidMagic([b'N', b'O', b'P', b'E']))
    ));

    // Oversized length rejected before allocating.
    let mut huge = b"FWR1".to_vec();
    huge.extend_from_slice(&u32::MAX.to_le_bytes());
    let mut huge_cursor = Cursor::new(huge);
    assert!(matches!(
        read_frame::<_, ControlResponse>(&mut huge_cursor, 1024),
        Err(FrameError::FrameTooLarge { limit: 1024, .. })
    ));

    // Truncated header rejected.
    let mut short_hdr = Cursor::new(b"FWR".to_vec());
    assert!(matches!(
        read_frame::<_, ControlResponse>(&mut short_hdr, 1024),
        Err(FrameError::Truncated)
    ));

    // Truncated payload rejected.
    let mut short_body = b"FWR1".to_vec();
    short_body.extend_from_slice(&10_u32.to_le_bytes());
    short_body.extend_from_slice(b"{}");
    let mut short_body_cursor = Cursor::new(short_body);
    assert!(matches!(
        read_frame::<_, ControlResponse>(&mut short_body_cursor, 1024),
        Err(FrameError::Truncated)
    ));

    // Unknown field rejected by deny_unknown_fields.
    let bad_json = br#"{"type":"released","protocol_version":1,"report_index":0,"case_id":"a","target":"t","attempt":1,"worker_generation":1,"extra":true}"#;
    let mut frame = b"FWR1".to_vec();
    frame.extend_from_slice(&(bad_json.len() as u32).to_le_bytes());
    frame.extend_from_slice(bad_json);
    let mut bad_json_cursor = Cursor::new(frame);
    assert!(matches!(
        read_frame::<_, ControlResponse>(&mut bad_json_cursor, 4096),
        Err(FrameError::InvalidJson(_))
    ));
}

#[test]
fn dispatch_policy_seam_and_error_guards_work() {
    struct ReverseOrderDispatch;
    impl DispatchPolicy<ScriptedAction> for ReverseOrderDispatch {
        fn select_next(
            &mut self,
            pending: &VecDeque<JobSpec<ScriptedAction>>,
            _slot: usize,
        ) -> Option<usize> {
            pending.len().checked_sub(1)
        }
    }

    let (backend, state) = ScriptedBackend::new();
    let cfg = SupervisorConfig {
        max_workers: 1,
        max_pending: 4,
        max_window: 4,
        ..SupervisorConfig::single_threaded_fork_safe()
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let jobs = (0..4)
        .map(|i| {
            make_job(
                i,
                ScriptedAction::Complete {
                    delay: Duration::from_millis(2),
                    stdout: format!("r{i}"),
                },
                Duration::from_secs(2),
            )
        })
        .collect::<Vec<_>>();
    let mut policy = ReverseOrderDispatch;
    let mut emitted = Vec::new();
    let stats = supervisor
        .run_with_policy(jobs, &mut policy, &mut |result| {
            emitted.push(result.report_index)
        })
        .expect("run with custom policy");
    assert_eq!(stats.emitted, 4);
    assert_eq!(emitted, vec![0, 1, 2, 3]);
    let dispatched: Vec<usize> = state
        .lock()
        .expect("lock")
        .dispatched
        .iter()
        .map(|(_, _, idx)| *idx)
        .collect();
    assert_eq!(dispatched[0], 3);

    // Out-of-order report_index fails explicitly instead of stalling the window.
    let (backend2, _) = ScriptedBackend::new();
    let mut sup2 = ResidentSupervisor::new(SupervisorConfig::single_threaded_fork_safe(), backend2)
        .expect("create");
    let bad_jobs = vec![make_job(
        2,
        ScriptedAction::Complete {
            delay: Duration::ZERO,
            stdout: String::new(),
        },
        Duration::from_secs(1),
    )];
    assert!(matches!(
        sup2.run(bad_jobs, &mut |_| {}),
        Err(SupervisorError::InvalidReportIndex {
            expected: 0,
            got: 2
        })
    ));

    // Exhausted spawn retries return explicit error instead of looping forever.
    struct FailingSpawnBackend;
    impl WorkerBackend<()> for FailingSpawnBackend {
        fn spawn(
            &mut self,
            _slot: usize,
            _worker_generation: u64,
            _events: EventSender,
        ) -> Result<(), String> {
            Err("boom".to_owned())
        }
        fn submit(
            &mut self,
            _slot: usize,
            _worker_generation: u64,
            _job: &JobSpec<()>,
        ) -> Result<(), String> {
            Err("unused".to_owned())
        }
        fn terminate(&mut self, _slot: usize, _worker_generation: u64) {}
        fn shutdown(&mut self, _slot: usize, _worker_generation: u64) {}
    }

    let mut sup3 = ResidentSupervisor::new(
        SupervisorConfig {
            max_consecutive_spawn_failures: 2,
            ..SupervisorConfig::single_threaded_fork_safe()
        },
        FailingSpawnBackend,
    )
    .expect("create");
    assert!(matches!(
        sup3.run(vec![make_job(0, (), Duration::from_secs(1))], &mut |_| {}),
        Err(SupervisorError::SpawnExhausted { slot: 0, .. })
    ));
}

#[test]
fn job_spec_from_manifest_preserves_stable_identity_and_timeout() {
    let dir = tempfile::tempdir().expect("tempdir");
    let fixture = dir.path().join("sample.fab");
    std::fs::write(
        &fixture,
        "+++ toml\n[case.expect]\nexit = 0\n\n[case.targets.clif-jit]\ntimeout_secs = 9\n\n+++ faber\nscribe(\"ok\")\n\n+++ text stdout\nok\n",
    )
    .expect("write fixture");
    let manifest = load_single_manifest(&fixture, &["clif-jit"])
        .unwrap_or_else(|err| panic!("load manifest: {err}"));
    let case = &manifest.cases[0];
    let contract = case.target("clif-jit").expect("clif-jit contract");
    let job = JobSpec::from_manifest(case.index, case, contract, 3, Vec::<u8>::new());
    assert_eq!(job.report_index, 0);
    assert_eq!(job.case_id, case.id);
    assert_eq!(job.target, "clif-jit");
    assert_eq!(job.attempt, 3);
    assert_eq!(job.fingerprint, case.fingerprint);
    assert_eq!(job.timeout, Duration::from_secs(9));
}

#[cfg(unix)]
#[test]
fn process_worker_backend_isolates_real_trap_timeout_and_malformed_children() {
    fn run_shell_case(script: &str, timeout: Duration) -> (TerminalResult, super::SupervisorStats) {
        let backend = ProcessWorkerBackend::new(ProcessWorkerConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".to_owned(), script.to_owned()],
            max_frame_bytes: 1024 * 1024,
            streams: StreamPolicy::default(),
        });
        let cfg = SupervisorConfig {
            max_workers: 1,
            max_pending: 1,
            max_window: 2,
            ..SupervisorConfig::single_threaded_fork_safe()
        };
        let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
        let mut results = Vec::new();
        let stats = supervisor
            .run(
                vec![make_job(0, Vec::<u8>::new(), timeout)],
                &mut |result| {
                    results.push(result);
                },
            )
            .expect("run real process backend");
        assert_eq!(results.len(), 1);
        (results.remove(0), stats)
    }

    let (trap_res, trap_stats) = run_shell_case("kill -ABRT $$", Duration::from_secs(2));
    assert_eq!(trap_stats.traps, 1);
    assert_eq!(trap_stats.workers_replaced, 1);
    assert!(matches!(
        trap_res.status,
        TerminalStatus::Failed(WorkerFailure::Trap {
            signal: Some(6),
            ..
        })
    ));

    let started = Instant::now();
    let (timeout_res, timeout_stats) = run_shell_case("sleep 30", Duration::from_millis(80));
    assert!(started.elapsed() < Duration::from_secs(5));
    assert_eq!(timeout_stats.timeouts, 1);
    assert_eq!(timeout_stats.workers_replaced, 1);
    assert!(matches!(
        timeout_res.status,
        TerminalStatus::Failed(WorkerFailure::Timeout {
            phase: TimeoutPhase::Execution,
            ..
        })
    ));

    let (malformed_res, malformed_stats) =
        run_shell_case("printf 'NOPEBAD12345'", Duration::from_secs(2));
    assert_eq!(malformed_stats.malformed_responses, 1);
    assert_eq!(malformed_stats.workers_replaced, 1);
    assert!(matches!(
        malformed_res.status,
        TerminalStatus::Failed(WorkerFailure::MalformedResponse { .. })
    ));
}

#[cfg(unix)]
#[test]
fn process_worker_backend_times_out_when_worker_stops_reading_large_request() {
    struct MixedBackend {
        stalled: ProcessWorkerBackend,
        healthy_senders: BTreeMap<(usize, u64), EventSender>,
        healthy_threads: Vec<thread::JoinHandle<()>>,
    }

    impl WorkerBackend<Vec<u8>> for MixedBackend {
        fn spawn(
            &mut self,
            slot: usize,
            worker_generation: u64,
            events: EventSender,
        ) -> Result<(), String> {
            if slot == 0 {
                self.stalled.spawn(slot, worker_generation, events)
            } else {
                self.healthy_senders
                    .insert((slot, worker_generation), events);
                Ok(())
            }
        }

        fn submit(
            &mut self,
            slot: usize,
            worker_generation: u64,
            job: &JobSpec<Vec<u8>>,
        ) -> Result<(), String> {
            if slot == 0 {
                return self.stalled.submit(slot, worker_generation, job);
            }
            let tx = self
                .healthy_senders
                .get(&(slot, worker_generation))
                .cloned()
                .ok_or_else(|| "missing healthy sender".to_owned())?;
            let id = identity_for(job, worker_generation);
            self.healthy_threads.push(thread::spawn(move || {
                let _sent = tx.send(WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Completed {
                        identity: id,
                        outcome: ok_outcome("adjacent-ok"),
                        released: true,
                    },
                });
            }));
            Ok(())
        }

        fn terminate(&mut self, slot: usize, worker_generation: u64) {
            if slot == 0 {
                self.stalled.terminate(slot, worker_generation);
            } else {
                self.healthy_senders.remove(&(slot, worker_generation));
            }
        }

        fn shutdown(&mut self, slot: usize, worker_generation: u64) {
            if slot == 0 {
                self.stalled.shutdown(slot, worker_generation);
            } else {
                self.healthy_senders.remove(&(slot, worker_generation));
            }
        }
    }

    let backend = MixedBackend {
        stalled: ProcessWorkerBackend::new(ProcessWorkerConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".to_owned(), "sleep 30".to_owned()],
            max_frame_bytes: 4 * 1024 * 1024,
            streams: StreamPolicy::default(),
        }),
        healthy_senders: BTreeMap::new(),
        healthy_threads: Vec::new(),
    };
    let cfg = SupervisorConfig {
        max_workers: 2,
        max_pending: 2,
        max_window: 4,
        max_frame_bytes: 4 * 1024 * 1024,
        ..SupervisorConfig::isolated(2)
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    // 512 KiB payload (~2 MiB JSON frame) far exceeds OS pipe buffer capacity (~64 KiB) while
    // staying below `max_frame_bytes` (4 MiB), so the writer thread blocks inside `write_all`.
    let jobs = vec![
        make_job(0, vec![b'x'; 512 * 1024], Duration::from_millis(120)),
        make_job(1, b"small".to_vec(), Duration::from_secs(2)),
    ];
    let started = Instant::now();
    let mut results = Vec::new();
    let stats = supervisor
        .run(jobs, &mut |result| results.push(result))
        .expect("run stalled-stdin supervisor");
    for handle in supervisor.backend.healthy_threads.drain(..) {
        drop(handle.join());
    }
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "supervisor stalled waiting on non-reading worker: {:?}",
        started.elapsed()
    );
    assert_eq!(stats.emitted, 2);
    assert_eq!(
        stats.timeouts, 1,
        "expected timeout on stalled-stdin case, got {:?}",
        results[0].status
    );
    assert_eq!(stats.completed, 1);
    assert_eq!(stats.workers_replaced, 1);
    assert!(matches!(
        results[0].status,
        TerminalStatus::Failed(WorkerFailure::Timeout {
            phase: TimeoutPhase::Execution,
            ..
        })
    ));
    assert!(matches!(
        &results[1].status,
        TerminalStatus::Completed(out) if out.streams.stdout == b"adjacent-ok"
    ));
}

#[cfg(unix)]
#[test]
fn process_worker_backend_shutdown_does_not_hang_on_descendant_holding_pipes() {
    let dir = tempfile::tempdir().expect("tempdir");
    let pid_file = dir.path().join("descendant.pid");
    // Worker spawns a background child inheriting stdout & stderr, writes its PID, then exits 0.
    let script = format!(
        "sleep 30 </dev/null & echo $! > '{}' ; exit 0",
        pid_file.display()
    );
    let mut backend = ProcessWorkerBackend::new(ProcessWorkerConfig {
        program: PathBuf::from("/bin/sh"),
        args: vec!["-c".to_owned(), script],
        max_frame_bytes: 1024 * 1024,
        streams: StreamPolicy::default(),
    });
    let hub = EventHub::new(1, 4);
    backend.spawn(0, 1, hub.sender()).expect("spawn worker");
    // Wait until the descendant PID file is written and the worker has exited.
    let deadline = Instant::now() + Duration::from_secs(2);
    while !pid_file.exists() && Instant::now() < deadline {
        thread::sleep(Duration::from_millis(10));
    }
    thread::sleep(Duration::from_millis(40));

    let started = Instant::now();
    backend.shutdown(0, 1);
    let elapsed = started.elapsed();

    // Clean up the test's background `sleep 30` descendant before asserting.
    if let Ok(raw_pid) = std::fs::read_to_string(&pid_file)
        && let Ok(pid) = raw_pid.trim().parse::<u32>()
    {
        super::kill_process_group(pid);
    }

    assert!(
        elapsed < Duration::from_secs(5),
        "shutdown hung waiting on descendant holding stdout/stderr open: {elapsed:?}"
    );
}

#[test]
fn flooding_worker_is_bounded_and_does_not_starve_adjacent_timeout() {
    struct FloodBackend {
        senders: BTreeMap<(usize, u64), EventSender>,
        threads: Vec<thread::JoinHandle<()>>,
        flood_errors: Arc<AtomicUsize>,
    }

    impl WorkerBackend<u8> for FloodBackend {
        fn spawn(
            &mut self,
            slot: usize,
            worker_generation: u64,
            events: EventSender,
        ) -> Result<(), String> {
            self.senders.insert((slot, worker_generation), events);
            Ok(())
        }

        fn submit(
            &mut self,
            slot: usize,
            worker_generation: u64,
            job: &JobSpec<u8>,
        ) -> Result<(), String> {
            let tx = self
                .senders
                .get(&(slot, worker_generation))
                .cloned()
                .ok_or_else(|| "missing sender".to_owned())?;
            let id = identity_for(job, worker_generation);
            let mode = job.payload;
            let flood_errors = Arc::clone(&self.flood_errors);
            if mode == 1 {
                // Flood 10,000 valid `Completed` frames in a tight loop on slot 0.
                self.threads.push(thread::spawn(move || {
                    for _ in 0..10_000 {
                        if tx
                            .send(WorkerEvent {
                                slot,
                                worker_generation,
                                kind: WorkerEventKind::Completed {
                                    identity: id.clone(),
                                    outcome: ok_outcome("flood"),
                                    released: true,
                                },
                            })
                            .is_err()
                        {
                            flood_errors.fetch_add(1, Ordering::AcqRel);
                            return;
                        }
                    }
                }));
            } else if mode == 2 {
                // Complete normally (used for adjacent recovery case 2).
                self.threads.push(thread::spawn(move || {
                    let _sent = tx.send(WorkerEvent {
                        slot,
                        worker_generation,
                        kind: WorkerEventKind::Completed {
                            identity: id,
                            outcome: ok_outcome("recovered"),
                            released: true,
                        },
                    });
                }));
            }
            // mode == 0 hangs until timeout.
            Ok(())
        }

        fn terminate(&mut self, slot: usize, worker_generation: u64) {
            self.senders.remove(&(slot, worker_generation));
        }

        fn shutdown(&mut self, slot: usize, worker_generation: u64) {
            self.senders.remove(&(slot, worker_generation));
        }
    }

    const MAX_WORKERS: usize = 2;
    const MAX_EVENTS_PER_SLOT: usize = 4;
    let flood_errors = Arc::new(AtomicUsize::new(0));
    let backend = FloodBackend {
        senders: BTreeMap::new(),
        threads: Vec::new(),
        flood_errors: Arc::clone(&flood_errors),
    };
    let cfg = SupervisorConfig {
        max_workers: MAX_WORKERS,
        max_pending: 2,
        max_window: 4,
        max_events_per_slot: MAX_EVENTS_PER_SLOT,
        ..SupervisorConfig::isolated(MAX_WORKERS)
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let jobs = vec![
        make_job(0, 1_u8, Duration::from_secs(2)),
        make_job(1, 0_u8, Duration::from_millis(60)),
        make_job(2, 2_u8, Duration::from_secs(2)),
    ];
    let started = Instant::now();
    let mut results = Vec::new();
    let stats = supervisor
        .run(jobs, &mut |result| results.push(result))
        .expect("run flood supervisor");
    for handle in supervisor.backend.threads.drain(..) {
        drop(handle.join());
    }
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "flooding worker starved timeout processing: {:?}",
        started.elapsed()
    );
    assert!(
        stats.peak_event_queue <= MAX_WORKERS * MAX_EVENTS_PER_SLOT,
        "event queue exceeded bound: {}",
        stats.peak_event_queue
    );
    assert_eq!(stats.emitted, 3);
    assert_eq!(stats.timeouts, 1);
    assert!(stats.workers_replaced >= 2);
    let indices: Vec<usize> = results.iter().map(|item| item.report_index).collect();
    assert_eq!(indices, vec![0, 1, 2]);
    assert!(matches!(
        results[1].status,
        TerminalStatus::Failed(WorkerFailure::Timeout {
            phase: TimeoutPhase::Execution,
            ..
        })
    ));
    assert!(matches!(
        &results[2].status,
        TerminalStatus::Completed(out) if out.streams.stdout == b"recovered"
    ));
    assert!(
        flood_errors.load(Ordering::Acquire) >= 1 || stats.late_replies_ignored >= 1,
        "expected flood backpressure or stale-reply fencing to engage"
    );
}

#[test]
fn stale_generation_flood_does_not_occupy_replacement_queue_or_fail_job() {
    struct StaleFloodBackend {
        senders: BTreeMap<(usize, u64), EventSender>,
        old_sender: Option<(u64, JobIdentity, EventSender)>,
        threads: Vec<thread::JoinHandle<()>>,
    }

    impl WorkerBackend<u8> for StaleFloodBackend {
        fn spawn(
            &mut self,
            slot: usize,
            worker_generation: u64,
            events: EventSender,
        ) -> Result<(), String> {
            self.senders.insert((slot, worker_generation), events);
            Ok(())
        }

        fn submit(
            &mut self,
            slot: usize,
            worker_generation: u64,
            job: &JobSpec<u8>,
        ) -> Result<(), String> {
            let tx = self
                .senders
                .get(&(slot, worker_generation))
                .cloned()
                .ok_or_else(|| "missing sender".to_owned())?;
            let id = identity_for(job, worker_generation);
            if job.payload == 0 {
                // First job hangs past timeout; save its stale sender for flooding later.
                self.old_sender = Some((worker_generation, id, tx));
            } else if let Some((old_gen, old_id, old_tx)) = self.old_sender.take() {
                // Before the replacement worker sends its valid completion, flood 1,000 stale
                // replies from the replaced generation (far exceeding `max_events_per_slot = 2`).
                self.threads.push(thread::spawn(move || {
                    for _ in 0..1_000 {
                        let _sent = old_tx.send(WorkerEvent {
                            slot,
                            worker_generation: old_gen,
                            kind: WorkerEventKind::Completed {
                                identity: old_id.clone(),
                                outcome: ok_outcome("stale-flood"),
                                released: true,
                            },
                        });
                    }
                    let _sent = tx.send(WorkerEvent {
                        slot,
                        worker_generation,
                        kind: WorkerEventKind::Completed {
                            identity: id,
                            outcome: ok_outcome("replacement-ok"),
                            released: true,
                        },
                    });
                }));
            }
            Ok(())
        }

        fn terminate(&mut self, slot: usize, worker_generation: u64) {
            self.senders.remove(&(slot, worker_generation));
        }

        fn shutdown(&mut self, slot: usize, worker_generation: u64) {
            self.senders.remove(&(slot, worker_generation));
        }
    }

    // Also verify `set_slot_generation` clears pre-existing queued events from the old generation.
    let hub = EventHub::new(1, 1);
    let old_tx = hub.sender();
    hub.set_slot_generation(0, 1);
    let old_id = JobIdentity {
        report_index: 0,
        case_id: "c0".to_owned(),
        target: "clif-jit".to_owned(),
        attempt: 1,
        worker_generation: 1,
    };
    old_tx
        .send(WorkerEvent {
            slot: 0,
            worker_generation: 1,
            kind: WorkerEventKind::Completed {
                identity: old_id.clone(),
                outcome: ok_outcome("queued-old"),
                released: true,
            },
        })
        .expect("enqueue old generation event");
    hub.set_slot_generation(0, 2);
    assert_eq!(hub.take_stale_dropped(), 1);
    // Replacement generation's valid completion must fit without triggering flood.
    let new_id = JobIdentity {
        report_index: 1,
        case_id: "c1".to_owned(),
        target: "clif-jit".to_owned(),
        attempt: 1,
        worker_generation: 2,
    };
    assert!(
        old_tx
            .send(WorkerEvent {
                slot: 0,
                worker_generation: 1,
                kind: WorkerEventKind::Completed {
                    identity: old_id,
                    outcome: ok_outcome("stale-after-rotate"),
                    released: true,
                },
            })
            .is_ok()
    );
    assert!(
        old_tx
            .send(WorkerEvent {
                slot: 0,
                worker_generation: 2,
                kind: WorkerEventKind::Completed {
                    identity: new_id,
                    outcome: ok_outcome("fresh-ok"),
                    released: true,
                },
            })
            .is_ok()
    );
    assert_eq!(hub.take_stale_dropped(), 1);

    let backend = StaleFloodBackend {
        senders: BTreeMap::new(),
        old_sender: None,
        threads: Vec::new(),
    };
    let cfg = SupervisorConfig {
        max_workers: 1,
        max_pending: 2,
        max_window: 2,
        max_events_per_slot: 2,
        ..SupervisorConfig::single_threaded_fork_safe()
    };
    let mut supervisor = ResidentSupervisor::new(cfg, backend).expect("create supervisor");
    let jobs = vec![
        make_job(0, 0_u8, Duration::from_millis(40)),
        make_job(1, 1_u8, Duration::from_secs(2)),
    ];
    let mut results = Vec::new();
    let stats = supervisor
        .run(jobs, &mut |result| results.push(result))
        .expect("run stale flood supervisor");
    for handle in supervisor.backend.threads.drain(..) {
        drop(handle.join());
    }
    assert_eq!(stats.emitted, 2);
    assert_eq!(stats.timeouts, 1);
    assert_eq!(stats.completed, 1);
    assert_eq!(stats.malformed_responses, 0);
    assert_eq!(stats.workers_replaced, 1);
    assert!(stats.late_replies_ignored >= 1_000);
    assert!(stats.peak_event_queue <= 2);
    assert!(matches!(
        results[0].status,
        TerminalStatus::Failed(WorkerFailure::Timeout {
            phase: TimeoutPhase::Execution,
            ..
        })
    ));
    assert!(matches!(
        &results[1].status,
        TerminalStatus::Completed(out) if out.streams.stdout == b"replacement-ok"
    ));
}

#[cfg(unix)]
#[test]
fn process_worker_backend_with_isolation_assigns_and_cleans_private_workspace() {
    use std::os::unix::fs::PermissionsExt;

    let base = tempfile::tempdir().expect("base tempdir");
    let ws_root = base.path().join("workspaces");
    let limits = super::super::isolation::ResourceLimits {
        max_file_bytes: Some(4 * 1024 * 1024),
        max_rss_bytes: Some(256 * 1024 * 1024),
        ..super::super::isolation::ResourceLimits::default()
    };
    let mut seen = Vec::new();
    for (slot, (attempt, worker_gen)) in [(0_u64, 1_u64), (1_u64, 2_u64)].into_iter().enumerate() {
        let capture = base.path().join(format!("req-{attempt}.bin"));
        let mut backend = ProcessWorkerBackend::new(ProcessWorkerConfig {
            program: PathBuf::from("/bin/sh"),
            args: vec!["-c".to_owned(), format!("cat > '{}'", capture.display())],
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            streams: StreamPolicy::default(),
        })
        .with_isolation(WorkerIsolationConfig {
            workspace_root: ws_root.clone(),
            limits: limits.clone(),
        });
        let hub = EventHub::new(2, 4);
        hub.set_slot_generation(slot, worker_gen);
        let events = hub.sender();
        backend
            .spawn(slot, worker_gen, events)
            .expect("spawn isolated worker");
        let controls = backend.slot_controls(slot).expect("slot controls");
        assert!(controls.process_group_cleanup.is_applied());
        assert!(controls.output_file_limit.is_applied());

        let job = JobSpec {
            report_index: slot,
            case_id: "route-serve/mensura-prints-the-file-size".to_owned(),
            target: "go".to_owned(),
            attempt,
            fingerprint: None,
            timeout: Duration::from_secs(5),
            workspace_dir: None,
            payload: Vec::new(),
        };
        backend
            .submit(slot, worker_gen, &job)
            .expect("submit isolated job");
        let deadline = Instant::now() + Duration::from_secs(2);
        let req = loop {
            if let Ok(bytes) = std::fs::read(&capture)
                && let Ok(Some(req)) = read_frame::<_, ControlRequest>(
                    &mut Cursor::new(bytes),
                    DEFAULT_MAX_FRAME_BYTES,
                )
            {
                break req;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for captured frame"
            );
            thread::sleep(Duration::from_millis(10));
        };
        let ws_dir = match req {
            ControlRequest::Run { workspace_dir, .. } => workspace_dir.expect("workspace_dir"),
            other => panic!("expected Run request, got {other:?}"),
        };
        assert!(
            ws_dir.is_dir(),
            "workspace {ws_dir:?} must exist while active"
        );
        let mode = std::fs::metadata(&ws_dir)
            .expect("workspace metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o700, "workspace tmp dir must be private 0o700");
        seen.push(ws_dir.clone());

        if slot == 0 {
            backend.release_job(slot, worker_gen);
            assert!(!ws_dir.exists(), "release_job must remove workspace");
            backend.shutdown(slot, worker_gen);
        } else {
            backend.shutdown(slot, worker_gen);
            assert!(!ws_dir.exists(), "shutdown must remove workspace");
        }
    }
    assert_ne!(
        seen[0], seen[1],
        "each attempt must get a distinct workspace"
    );
}

#[cfg(unix)]
#[test]
fn isolated_command_backend_runs_concurrent_mensura_and_rss_control_through_supervisor() {
    let base = tempfile::tempdir().expect("base tempdir");
    let exe = std::env::current_exe().expect("current test binary");
    let helper_filter = "commands::corpus::isolation::isolation_test::helper_entrypoint";
    let targets = ["clif-jit", "isa", "go", "c"];
    let mut jobs = Vec::new();
    for (idx, target) in targets.iter().enumerate() {
        let len = 8 + idx * 7;
        jobs.push(JobSpec {
            report_index: idx,
            case_id: "route-serve/mensura-prints-the-file-size".to_owned(),
            target: (*target).to_owned(),
            attempt: 0,
            fingerprint: None,
            timeout: Duration::from_secs(5),
            workspace_dir: None,
            payload: IsolatedCommandJob {
                program: exe.clone(),
                args: vec![
                    "--exact".to_owned(),
                    helper_filter.to_owned(),
                    "--nocapture".to_owned(),
                ],
                env: vec![
                    (
                        "FABER_ISOLATION_TEST_HELPER".to_owned(),
                        "mensura_size".to_owned(),
                    ),
                    (
                        "TEST_BASENAME".to_owned(),
                        "route-serve-mensura.bin".to_owned(),
                    ),
                    ("TEST_PAYLOAD".to_owned(), "m".repeat(len)),
                    ("TEST_DELAY_MS".to_owned(), "40".to_owned()),
                ],
            },
        });
    }
    jobs.push(JobSpec {
        report_index: targets.len(),
        case_id: "control/rss-overrun".to_owned(),
        target: "clif-jit".to_owned(),
        attempt: 0,
        fingerprint: None,
        timeout: Duration::from_secs(5),
        workspace_dir: None,
        payload: IsolatedCommandJob {
            program: exe,
            args: vec![
                "--exact".to_owned(),
                helper_filter.to_owned(),
                "--nocapture".to_owned(),
            ],
            env: vec![
                (
                    "FABER_ISOLATION_TEST_HELPER".to_owned(),
                    "alloc_and_hold".to_owned(),
                ),
                ("TEST_ALLOC_MB".to_owned(), "48".to_owned()),
            ],
        },
    });

    let limits = super::super::isolation::ResourceLimits {
        wall_timeout: Duration::from_secs(5),
        max_rss_bytes: Some(20 * 1024 * 1024),
        rss_poll_interval: Duration::from_millis(20),
        ..super::super::isolation::ResourceLimits::default()
    };
    let backend = IsolatedCommandBackend::new(base.path().to_path_buf(), limits);
    let config = SupervisorConfig::isolated(4);
    let mut supervisor = ResidentSupervisor::new(config, backend).expect("create supervisor");
    let mut results = Vec::new();
    let _stats = supervisor
        .run(jobs, &mut |res| results.push(res))
        .expect("run supervised isolated jobs");
    let mut backend = supervisor.into_backend();
    let reports = backend.take_reports();

    assert_eq!(results.len(), targets.len() + 1);
    for (idx, target) in targets.iter().enumerate() {
        let want = (8 + idx * 7).to_string();
        assert_eq!(results[idx].target, *target);
        match &results[idx].status {
            TerminalStatus::Completed(outcome) => {
                assert_eq!(outcome.exit_code, 0);
                let out = String::from_utf8_lossy(&outcome.streams.stdout);
                let line = out
                    .lines()
                    .find_map(|l| l.strip_prefix("HELPER_OUT:"))
                    .expect("HELPER_OUT line");
                assert_eq!(line, want);
            }
            other => panic!("expected mensura job {idx} to complete, got {other:?}"),
        }
        let (controls, cleanup) = reports.get(&idx).expect("control/cleanup report");
        assert!(controls.temp_isolation.is_applied());
        assert!(controls.process_group_cleanup.is_applied());
        assert!(cleanup.workspace_removed);
        assert!(cleanup.group_empty);
    }

    match &results[targets.len()].status {
        TerminalStatus::Failed(WorkerFailure::Trap { detail, .. }) => {
            assert!(
                detail.contains("memory limit exceeded"),
                "expected memory limit detail, got {detail:?}"
            );
        }
        other => panic!("expected RSS overrun failure, got {other:?}"),
    }
    let (rss_controls, rss_cleanup) = reports.get(&targets.len()).expect("rss report");
    assert!(rss_controls.memory_watchdog.is_applied());
    assert!(rss_cleanup.workspace_removed);
    assert!(rss_cleanup.group_empty);
}
