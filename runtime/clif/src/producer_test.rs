//! The resumable producer core: rendezvous ordering of producer and consumer
//! effects, C-ABI-safe cancellation and thread reclamation of abandoned
//! producers, and a producer error carried to the consumer's next.

use super::*;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

/// Per-test shared state passed through `env` to producer bodies.
struct TestState {
    /// One line per observable effect, in order.
    log: Mutex<Vec<String>>,
    /// Number of bodies currently executing on producer threads.
    live_bodies: AtomicUsize,
    /// Number of bodies that have exited cleanly.
    exits: AtomicUsize,
    /// Number of `producer_yield` calls that returned [`YIELD_CANCELLED`].
    cancelled_yields: AtomicUsize,
    /// Total values produced across calls (for lock-free stress tests).
    produced: AtomicUsize,
}

impl TestState {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            log: Mutex::new(Vec::new()),
            live_bodies: AtomicUsize::new(0),
            exits: AtomicUsize::new(0),
            cancelled_yields: AtomicUsize::new(0),
            produced: AtomicUsize::new(0),
        })
    }

    fn note(&self, line: &str) {
        self.log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(line.to_owned());
    }

    fn take_log(&self) -> Vec<String> {
        std::mem::take(
            &mut *self
                .log
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        )
    }

    fn enter(&self) -> BodyGuard<'_> {
        self.live_bodies.fetch_add(1, Ordering::AcqRel);
        BodyGuard(self)
    }
}

struct BodyGuard<'a>(&'a TestState);

impl Drop for BodyGuard<'_> {
    fn drop(&mut self) {
        self.0.live_bodies.fetch_sub(1, Ordering::AcqRel);
        self.0.exits.fetch_add(1, Ordering::AcqRel);
    }
}

/// Pass `state` by pointer. Safe because every test joins its producer threads
/// (via terminal `next` or `finish`) before `state` drops.
fn env_of(state: &Arc<TestState>) -> *mut c_void {
    Arc::as_ptr(state).cast_mut().cast()
}

/// Start a producer against the test state.
fn start(body: ProducerFn, state: &Arc<TestState>) -> i64 {
    unsafe { __faber_clif_v1_producer_start(std::ptr::null(), Some(body), env_of(state)) }
}

/// Read one step of a producer. The out cell starts at a sentinel so a
/// missing write cannot pass as a delivered value.
fn next(handle: i64) -> (i8, i64) {
    let mut value = i64::MIN;
    let status = unsafe { __faber_clif_v1_producer_next(std::ptr::null(), handle, &raw mut value) };
    (status, value)
}

fn finish(handle: i64) {
    unsafe { __faber_clif_v1_producer_finish(std::ptr::null(), handle) };
}

/// Thread-count assertions need a process with no other producer tests.
fn isolated_producer_test(name: &str) -> bool {
    const CHILD_FLAG: &str = "FABER_PRODUCER_ISOLATED_CHILD";
    if std::env::var_os(CHILD_FLAG).is_some() {
        return true;
    }
    let test_name = format!("producer::producer_test::{name}");
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &test_name, "--nocapture"])
        .env(CHILD_FLAG, "1")
        .output()
        .expect("run isolated producer test");
    assert!(
        output.status.success() && String::from_utf8_lossy(&output.stdout).contains("1 passed"),
        "isolated test failed: {}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    false
}

fn table_entry() -> ProducerEntry {
    ProducerEntry {
        generation: 0,
        order: 0,
        owner: None,
        state: ProducerState::Dormant {
            body: empty_body,
            env: SendPtr(std::ptr::null_mut()),
        },
    }
}

#[test]
fn producer_reset_atomically_detaches_threaded_entries() {
    let table = std::sync::Arc::new(std::sync::Mutex::new(ProducerTable::new()));
    let handle = table.lock().unwrap().register(table_entry()).ok().unwrap();
    let (ready, proceed) = std::sync::mpsc::channel();
    let other = table.clone();
    let pull = std::thread::spawn(move || {
        proceed.recv().unwrap();
        other.lock().unwrap().resume(handle).is_none()
    });
    let (handles, entries) = table.lock().unwrap().reset_handles();
    ready.send(()).unwrap();
    assert!(handles.is_empty());
    assert_eq!(entries.len(), 1);
    // A pull racing after reset acquired the lock cannot reserve this entry.
    assert!(pull.join().unwrap());
    for entry in entries {
        close_entry(*entry);
    }
}

#[test]
fn producer_table_reuses_slots_without_reviving_stale_handles() {
    let mut table = ProducerTable::new();
    let first = table.register(table_entry()).ok().unwrap();
    let other = table.register(table_entry()).ok().unwrap();
    let (other_index, other_entry) = table.resume(other).unwrap();
    drop(table.cancel(first).unwrap());
    let replacement = table.register(table_entry()).ok().unwrap();
    assert_eq!(first as u32, replacement as u32);
    assert_ne!(first, replacement);
    assert!(table.resume(first).is_none());
    assert!(table.cancel(first).is_none());
    assert!(table.restore(other_index, other_entry).is_none());
    let mut current = replacement;
    for _ in 0..1000 {
        let entry = table.cancel(current).unwrap();
        let next = table.register(*entry).ok().unwrap();
        assert!(table.cancel(current).is_none());
        current = next;
    }
    assert!(table.cancel(current).is_some());
    assert!(table.cancel(other).is_some());
}

#[test]
fn producer_reset_rejects_taken_entry_and_old_release() {
    let mut table = ProducerTable::new();
    let old = table.register(table_entry()).ok().unwrap();
    let (index, entry) = table.resume(old).unwrap();
    assert!(table.reset().is_empty());
    let new = table.register(table_entry()).ok().unwrap();
    let (new_index, new_entry) = table.resume(new).unwrap();
    assert_eq!(index, new_index);
    table.release(index, entry.generation);
    assert!(table.restore(index, entry).is_some());
    assert!(table.restore(new_index, new_entry).is_none());
    assert!(table.cancel(old).is_none());
    assert!(table.cancel(new).is_some());
}

#[test]
fn producer_generation_exhaustion_retires_only_the_exhausted_slot() {
    let mut table = ProducerTable::new();
    let old = table.register(table_entry()).ok().unwrap();
    assert!(table.cancel(old).is_some());
    table.generations[0] = MAX_HANDLE_GENERATION - 1;
    let handle = table.register(table_entry()).ok().unwrap();
    assert_eq!(
        ProducerTable::decode(handle),
        Some((0, MAX_HANDLE_GENERATION))
    );
    assert!(table.cancel(handle).is_some());
    let replacement = table.register(table_entry()).ok().unwrap();
    assert_eq!(ProducerTable::decode(replacement), Some((1, 1)));
    assert!(table.cancel(old).is_none());
    assert!(table.cancel(handle).is_none());
    table.reset();
    let after_reset = table.register(table_entry()).ok().unwrap();
    assert_eq!(ProducerTable::decode(after_reset), Some((1, 2)));
    assert!(table.cancel(replacement).is_none());
    assert!(table.cancel(handle).is_none());
    assert!(table.cancel(after_reset).is_some());
}

unsafe extern "C" fn three_value_body(env: *mut c_void) -> i64 {
    let state = unsafe { &*(env.cast::<TestState>()) };
    let _guard = state.enter();
    for value in [11_i64, 22, 33] {
        state.note(&format!("produce {value}"));
        let status = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), value) };
        if status == YIELD_CANCELLED {
            state.cancelled_yields.fetch_add(1, Ordering::AcqRel);
            return 0;
        }
        state.note(if status == YIELD_RESUMED {
            "resumed"
        } else {
            "orphaned"
        });
    }
    state.note("complete");
    0
}

#[test]
fn producer_and_consumer_effects_interleave_like_lazy_evaluation() {
    let state = TestState::new();
    let handle = start(three_value_body, &state);
    assert!(handle > 0, "a start returns a live handle");

    state.note("ask");
    assert_eq!(next(handle), (NEXT_VALUE, 11));
    state.note("consume 11");
    state.note("ask");
    assert_eq!(next(handle), (NEXT_VALUE, 22));
    state.note("consume 22");
    state.note("ask");
    assert_eq!(next(handle), (NEXT_VALUE, 33));
    state.note("consume 33");
    state.note("ask");
    assert_eq!(next(handle), (NEXT_DONE, 0));
    state.note("done");

    // The producer runs only between an ask and the value it answers with,
    // and never runs ahead: exactly the order lazy evaluation would print.
    assert_eq!(
        state.take_log(),
        [
            "ask",
            "produce 11",
            "consume 11",
            "ask",
            "resumed",
            "produce 22",
            "consume 22",
            "ask",
            "resumed",
            "produce 33",
            "consume 33",
            "ask",
            "resumed",
            "complete",
            "done",
        ]
    );
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 1);
    assert_eq!(state.cancelled_yields.load(Ordering::Acquire), 0);
    // A finished handle reads exhausted forever.
    assert_eq!(next(handle), (NEXT_DONE, 0));
}

unsafe extern "C" fn counting_body(env: *mut c_void) -> i64 {
    let state = unsafe { &*(env.cast::<TestState>()) };
    let _guard = state.enter();
    let mut count = 0_i64;
    loop {
        count += 1;
        state.produced.fetch_add(1, Ordering::AcqRel);
        state.note(&format!("produce {count}"));
        let status = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), count) };
        if status == YIELD_CANCELLED {
            state.cancelled_yields.fetch_add(1, Ordering::AcqRel);
            return 0;
        }
        if status != YIELD_RESUMED {
            return 1;
        }
    }
}

unsafe extern "C" fn silent_counting_body(env: *mut c_void) -> i64 {
    let state = unsafe { &*(env.cast::<TestState>()) };
    let _guard = state.enter();
    let mut count = 0_i64;
    loop {
        count += 1;
        state.produced.fetch_add(1, Ordering::AcqRel);
        let status = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), count) };
        if status == YIELD_CANCELLED {
            state.cancelled_yields.fetch_add(1, Ordering::AcqRel);
            return 0;
        }
        if status != YIELD_RESUMED {
            return 1;
        }
    }
}

#[test]
fn finish_cancels_an_infinite_producer_and_joins_its_thread() {
    let state = TestState::new();
    let handle = start(counting_body, &state);
    assert!(handle > 0);
    assert_eq!(next(handle), (NEXT_VALUE, 1));
    assert_eq!(next(handle), (NEXT_VALUE, 2));
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 1);

    // An early break: cancel the producer parked at yield and join its thread.
    finish(handle);
    // A repeated finish on the freed handle is a no-op.
    finish(handle);

    // By the time finish returns, the producer thread has terminated and been
    // joined with zero further producer side effects.
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 1);
    assert_eq!(state.cancelled_yields.load(Ordering::Acquire), 1);
    assert_eq!(state.take_log(), ["produce 1", "produce 2"]);
    // The freed handle is stale and reads exhausted.
    assert_eq!(next(handle), (NEXT_DONE, 0));
}

#[test]
fn finish_before_first_next_skips_body_and_joins_thread() {
    let state = TestState::new();
    let handle = start(counting_body, &state);
    assert!(handle > 0);

    finish(handle);
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 0);
    assert_eq!(state.produced.load(Ordering::Acquire), 0);
    assert!(state.take_log().is_empty());
    assert_eq!(next(handle), (NEXT_DONE, 0));
}

#[test]
fn producer_sparse_pulls_allocate_only_demanded_workers() {
    if !isolated_producer_test("producer_sparse_pulls_allocate_only_demanded_workers") {
        return;
    }
    let state = TestState::new();
    let baseline = active_producer_threads();
    let handles: Vec<_> = (0..32)
        .map(|_| start(silent_counting_body, &state))
        .collect();
    assert_eq!(active_producer_threads(), baseline);
    assert_eq!(state.produced.load(Ordering::Acquire), 0);
    for &handle in &handles[..3] {
        assert_eq!(next(handle), (NEXT_VALUE, 1));
    }
    assert_eq!(active_producer_threads(), baseline + 3);
    for handle in handles {
        finish(handle);
    }
    assert_eq!(active_producer_threads(), baseline);
    assert_eq!(state.produced.load(Ordering::Acquire), 3);
    assert_eq!(state.exits.load(Ordering::Acquire), 3);
}

#[test]
fn producer_bounded_cohorts_and_repeated_cancellation() {
    if !isolated_producer_test("producer_bounded_cohorts_and_repeated_cancellation") {
        return;
    }
    const OPEN: usize = 32;
    let baseline = active_producer_threads();
    for started in [0, 4, OPEN] {
        let state = TestState::new();
        let handles: Vec<_> = (0..OPEN).map(|_| start(three_value_body, &state)).collect();
        assert!(handles.iter().all(|&handle| handle > 0));
        assert_eq!(active_producer_threads(), baseline);
        assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
        for &handle in &handles[..started] {
            for value in [11, 22, 33] {
                assert_eq!(next(handle), (NEXT_VALUE, value));
            }
        }
        assert_eq!(state.live_bodies.load(Ordering::Acquire), started);
        assert_eq!(active_producer_threads(), baseline + started);
        for (index, handle) in handles.into_iter().enumerate() {
            if started == OPEN {
                assert_eq!(next(handle), (NEXT_DONE, 0));
            } else {
                finish(handle);
            }
            assert_eq!(next(handle), (NEXT_DONE, 0), "stale handle {index}");
        }
        assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
        assert_eq!(state.exits.load(Ordering::Acquire), started);
        assert_eq!(
            state.cancelled_yields.load(Ordering::Acquire),
            if started == OPEN { 0 } else { started }
        );
        assert_eq!(active_producer_threads(), baseline);
    }

    let state = TestState::new();
    for _ in 0..8 {
        let handles: Vec<_> = (0..16)
            .map(|_| start(silent_counting_body, &state))
            .collect();
        for &handle in &handles[..4] {
            assert_eq!(next(handle), (NEXT_VALUE, 1));
        }
        assert_eq!(state.live_bodies.load(Ordering::Acquire), 4);
        for handle in handles {
            finish(handle);
            assert_eq!(next(handle), (NEXT_DONE, 0));
        }
        assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
        assert_eq!(active_producer_threads(), baseline);
    }
    assert_eq!(state.produced.load(Ordering::Acquire), 32);
    assert_eq!(state.exits.load(Ordering::Acquire), 32);
    assert_eq!(state.cancelled_yields.load(Ordering::Acquire), 32);
}

#[test]
fn producer_unread_reset_never_starts_worker() {
    if !isolated_producer_test("producer_unread_reset_never_starts_worker") {
        return;
    }
    let state = TestState::new();
    let baseline = active_producer_threads();
    let mut local = ProducerTable::new();
    let handle = local
        .register(ProducerEntry {
            generation: 0,
            order: 0,
            owner: None,
            state: ProducerState::Dormant {
                body: silent_counting_body,
                env: SendPtr(env_of(&state)),
            },
        })
        .ok()
        .unwrap();
    for entry in local.reset() {
        close_entry(*entry);
    }
    assert!(local.resume(handle).is_none());
    assert_eq!(active_producer_threads(), baseline);
    assert_eq!(state.produced.load(Ordering::Acquire), 0);
}

#[test]
fn producer_worker_start_failure_is_fatal() {
    const CHILD_FLAG: &str = "FABER_PRODUCER_FAILURE_CHILD";
    if std::env::var_os(CHILD_FLAG).is_some() {
        let state = TestState::new();
        let handle = start(silent_counting_body, &state);
        FAIL_WORKER_START.with(|fail| fail.set(true));
        let _ = next(handle);
        panic!("worker failure returned normally");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "producer::producer_test::producer_worker_start_failure_is_fatal",
            "--nocapture",
        ])
        .env(CHILD_FLAG, "1")
        .output()
        .expect("run failure probe");
    assert_eq!(
        output.status.code(),
        Some(radix_runtime_contract::trap::exit_status(
            super::super::TrapKind::OsSpawn
        ))
    );
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("could not start producer worker: injected worker start failure")
    );
}

unsafe extern "C" fn failing_after_yield_body(env: *mut c_void) -> i64 {
    let state = unsafe { &*(env.cast::<TestState>()) };
    let _guard = state.enter();
    state.note("produce 7");
    let status = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), 7) };
    if status != YIELD_RESUMED {
        return 0;
    }
    state.note("fail 9");
    9
}

unsafe extern "C" fn immediate_error_body(env: *mut c_void) -> i64 {
    let state = unsafe { &*(env.cast::<TestState>()) };
    let _guard = state.enter();
    state.note("die 5");
    5
}

#[test]
fn a_producer_error_is_carried_to_the_consumers_next() {
    let state = TestState::new();
    let handle = start(failing_after_yield_body, &state);
    assert_eq!(next(handle), (NEXT_VALUE, 7));
    assert_eq!(next(handle), (NEXT_ERROR, 9));
    assert_eq!(state.take_log(), ["produce 7", "fail 9"]);
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 1);
    // The errored producer is freed; its handle reads exhausted.
    assert_eq!(next(handle), (NEXT_DONE, 0));

    let state = TestState::new();
    let handle = start(immediate_error_body, &state);
    assert_eq!(next(handle), (NEXT_ERROR, 5));
    assert_eq!(state.take_log(), ["die 5"]);
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 1);
}

unsafe extern "C" fn empty_body(env: *mut c_void) -> i64 {
    let state = unsafe { &*(env.cast::<TestState>()) };
    let _guard = state.enter();
    state.note("complete");
    0
}

#[test]
fn a_producer_that_returns_without_yielding_reads_exhausted() {
    let state = TestState::new();
    let handle = start(empty_body, &state);
    assert_eq!(next(handle), (NEXT_DONE, 0));
    assert_eq!(state.take_log(), ["complete"]);
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 1);
    assert_eq!(next(handle), (NEXT_DONE, 0));
}

#[test]
fn yield_outside_a_producer_reports_no_context() {
    // Generated code that yields with no resumable producer on its thread
    // learns it fail-closed; the value is dropped, not delivered.
    assert_eq!(
        unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), 3) },
        YIELD_ORPHANED
    );
}

#[test]
fn a_null_body_starts_no_producer() {
    assert_eq!(
        unsafe { __faber_clif_v1_producer_start(std::ptr::null(), None, std::ptr::null_mut()) },
        0
    );
    // Handle 0 reads exhausted, like every unknown handle.
    assert_eq!(next(0), (NEXT_DONE, 0));
}

/// The outer body of a pipeline: it starts `counting_body` from inside its own
/// rendezvous and yields only the even values it pulls, forever. On
/// cancellation it finishes its nested producer before returning, mirroring
/// `leave_function_frame` in lowered generators.
unsafe extern "C" fn evens_body(env: *mut c_void) -> i64 {
    let state = unsafe { &*(env.cast::<TestState>()) };
    let _guard = state.enter();
    let inner =
        unsafe { __faber_clif_v1_producer_start(std::ptr::null(), Some(counting_body), env) };
    state.note(&format!("inner handle {inner}"));
    loop {
        let (status, value) = next(inner);
        if status != NEXT_VALUE {
            finish(inner);
            return 2;
        }
        if value % 2 == 0 {
            let status = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), value) };
            if status == YIELD_CANCELLED {
                state.cancelled_yields.fetch_add(1, Ordering::AcqRel);
                finish(inner);
                return 0;
            }
            if status != YIELD_RESUMED {
                finish(inner);
                return 1;
            }
        }
    }
}

#[test]
fn a_producer_started_inside_a_rendezvous_never_takes_the_outer_handle() {
    let state = TestState::new();
    let outer = start(evens_body, &state);
    assert!(outer > 0);
    // Each outer step runs the outer body, which drives its own inner producer;
    // the outer handle keeps naming the outer producer throughout.
    assert_eq!(next(outer), (NEXT_VALUE, 2));
    assert_eq!(next(outer), (NEXT_VALUE, 4));
    assert_eq!(next(outer), (NEXT_VALUE, 6));
    let inner = state
        .take_log()
        .into_iter()
        .find_map(|line| line.strip_prefix("inner handle ").map(str::to_owned))
        .and_then(|handle| handle.parse::<i64>().ok())
        .expect("the outer body logged its inner handle");
    assert!(inner > 0, "the nested start succeeded");
    assert_ne!(inner, outer, "an in-flight slot is never reissued");
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 2);
    finish(outer);
    // Cancelling the outer producer tears down and joins both outer and inner threads.
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 2);
    assert_eq!(state.cancelled_yields.load(Ordering::Acquire), 2);
    assert_eq!(next(outer), (NEXT_DONE, 0));
    assert_eq!(next(inner), (NEXT_DONE, 0));
}

#[test]
fn abandoning_over_one_thousand_producers_reclaims_threads() {
    const ITERATIONS: usize = 1_200;
    let state = TestState::new();
    let mut peak_active = 0usize;

    for step in 1..=ITERATIONS {
        let handle = start(silent_counting_body, &state);
        assert!(handle > 0);
        assert_eq!(next(handle), (NEXT_VALUE, 1));
        peak_active = peak_active.max(active_producer_threads());
        finish(handle);
        assert_eq!(
            state.live_bodies.load(Ordering::Acquire),
            0,
            "producer thread at step {step} must exit before finish returns"
        );
        assert_eq!(
            state.produced.load(Ordering::Acquire),
            step,
            "abandoned producer at step {step} must not run further side effects"
        );
    }

    // Also abandon unread producers (never resumed) to prove both paths reclaim threads.
    for _ in 0..200 {
        let handle = start(silent_counting_body, &state);
        assert!(handle > 0);
        peak_active = peak_active.max(active_producer_threads());
        finish(handle);
    }

    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), ITERATIONS);
    assert_eq!(state.cancelled_yields.load(Ordering::Acquire), ITERATIONS);
    assert_eq!(state.produced.load(Ordering::Acquire), ITERATIONS);
    assert!(
        peak_active < 64,
        "live producer threads must stay strictly bounded across {ITERATIONS}+ abandonments, saw peak {peak_active}"
    );
}

#[test]
fn table_reset_returns_and_joins_live_parked_producers() {
    let state = TestState::new();
    let mut local_table = ProducerTable::new();
    let mut handles = Vec::new();
    for _ in 0..4 {
        let (resume_to_body, resume_of_body) = sync_channel::<()>(0);
        let (deliver_of_body, deliver_to_consumer) = sync_channel::<Outcome>(0);
        let env = SendPtr(env_of(&state));
        ACTIVE_PRODUCER_THREADS.fetch_add(1, Ordering::AcqRel);
        let join = std::thread::Builder::new()
            .name("faber-producer-reset-test".to_owned())
            .spawn(move || {
                let _guard = ActiveThreadGuard;
                run_body(silent_counting_body, env, resume_of_body, deliver_of_body);
            })
            .expect("spawn producer thread");
        let handle = local_table
            .register(ProducerEntry {
                generation: 0,
                order: 0,
                owner: None,
                state: ProducerState::Running {
                    resume: resume_to_body,
                    outcome: deliver_to_consumer,
                    join,
                },
            })
            .ok()
            .expect("register entry");
        handles.push(handle);
    }

    // Resume two of the four so two are parked mid-yield and two are parked pre-first-yield.
    for &handle in &handles[..2] {
        let (index, entry) = local_table.resume(handle).expect("resume handle");
        let ProducerState::Running {
            resume, outcome, ..
        } = &entry.state
        else {
            panic!("expected a running producer")
        };
        resume.send(()).expect("signal resume");
        assert!(matches!(outcome.recv(), Ok(Outcome::Yield(1))));
        assert!(local_table.restore(index, entry).is_none());
    }
    assert_eq!(state.live_bodies.load(Ordering::Acquire), 2);
    assert_eq!(state.produced.load(Ordering::Acquire), 2);

    let entries = local_table.reset();
    assert_eq!(entries.len(), 4);
    for entry in entries {
        close_entry(*entry);
    }

    assert_eq!(state.live_bodies.load(Ordering::Acquire), 0);
    assert_eq!(state.exits.load(Ordering::Acquire), 2);
    assert_eq!(state.cancelled_yields.load(Ordering::Acquire), 2);
    assert_eq!(state.produced.load(Ordering::Acquire), 2);
    for handle in handles {
        assert!(local_table.resume(handle).is_none());
    }
}

#[test]
fn stackless_producer_lifecycle_and_nested_callbacks() {
    #[derive(Default)]
    struct Frame {
        calls: usize,
        cancels: usize,
        fail: bool,
        nested: bool,
    }
    unsafe extern "C" fn resume(env: *mut u8, out: *mut i64, cancel: i8) -> i8 {
        let frame = unsafe { &mut *env.cast::<Frame>() };
        if cancel != 0 {
            frame.cancels += 1;
            return 0;
        }
        frame.calls += 1;
        if frame.nested {
            let mut nested = Frame::default();
            let handle = unsafe {
                __faber_clif_v1_producer_start_stackless(
                    std::ptr::null(),
                    Some(resume),
                    (&raw mut nested).cast(),
                )
            };
            assert_eq!(next(handle), (1, 0));
            finish(handle);
            assert_eq!(nested.cancels, 1);
            frame.nested = false;
        }
        unsafe { *out = 0 };
        if frame.fail {
            return -1;
        }
        if frame.calls == 1 { 1 } else { 0 }
    }
    fn start(frame: &mut Frame) -> i64 {
        unsafe {
            __faber_clif_v1_producer_start_stackless(
                std::ptr::null(),
                Some(resume),
                std::ptr::from_mut(frame).cast(),
            )
        }
    }
    let mut frame = Frame::default();
    let handle = start(&mut frame);
    finish(handle);
    assert_eq!((frame.calls, frame.cancels), (0, 0));
    let handle = start(&mut frame);
    assert_eq!(next(handle), (1, 0));
    finish(handle);
    assert_eq!((frame.calls, frame.cancels), (1, 1));
    assert_eq!(next(handle), (0, 0));
    let mut nested = Frame {
        nested: true,
        ..Frame::default()
    };
    let handle = start(&mut nested);
    assert_eq!(next(handle), (1, 0));
    assert_eq!(next(handle), (0, 0));
    assert_eq!(nested.cancels, 0);
    let mut failed = Frame {
        fail: true,
        ..Frame::default()
    };
    let handle = start(&mut failed);
    assert_eq!(next(handle), (-1, 0));
    assert_eq!(next(handle), (0, 0));
    assert_eq!(failed.cancels, 0);
}

#[test]
fn producer_reset_cancels_parent_before_reused_child_slot() {
    if !isolated_producer_test("producer_reset_cancels_parent_before_reused_child_slot") {
        return;
    }
    #[derive(Default)]
    struct Frame {
        child: i64,
        child_cancels: usize,
        observed_child_cleanup: bool,
    }
    unsafe extern "C" fn child(env: *mut u8, _: *mut i64, cancel: i8) -> i8 {
        let frame = unsafe { &mut *env.cast::<Frame>() };
        if cancel != 0 {
            frame.child_cancels += 1;
            0
        } else {
            1
        }
    }
    unsafe extern "C" fn parent(env: *mut u8, _: *mut i64, cancel: i8) -> i8 {
        if cancel != 0 {
            let child_handle = unsafe { (*env.cast::<Frame>()).child };
            finish(child_handle);
            let frame = unsafe { &mut *env.cast::<Frame>() };
            frame.observed_child_cleanup = frame.child_cancels == 1;
            return 0;
        }
        let child_handle =
            unsafe { __faber_clif_v1_producer_start_stackless(std::ptr::null(), Some(child), env) };
        unsafe { (*env.cast::<Frame>()).child = child_handle };
        assert_eq!(next(child_handle).0, 1);
        1
    }
    let mut frame = Frame::default();
    let env = std::ptr::from_mut(&mut frame).cast();
    let dummy =
        unsafe { __faber_clif_v1_producer_start_stackless(std::ptr::null(), Some(child), env) };
    let outer =
        unsafe { __faber_clif_v1_producer_start_stackless(std::ptr::null(), Some(parent), env) };
    finish(dummy);
    assert_eq!(next(outer).0, 1);
    assert!(
        ProducerTable::decode(frame.child).unwrap().0 < ProducerTable::decode(outer).unwrap().0
    );
    reset_producers();
    assert!(frame.observed_child_cleanup);
    assert_eq!(frame.child_cancels, 1);
    assert_eq!(next(outer).0, 0);
    assert_eq!(next(frame.child).0, 0);
}

#[test]
fn producer_reset_preserves_owned_threaded_child_until_parent_cleanup() {
    if !isolated_producer_test("producer_reset_preserves_owned_threaded_child_until_parent_cleanup")
    {
        return;
    }
    struct Frame {
        state: std::sync::Arc<TestState>,
        child: i64,
        joined: bool,
    }
    unsafe extern "C" fn middle(env: *mut c_void) -> i64 {
        let state = unsafe { &*env.cast::<TestState>() };
        let _guard = state.enter();
        let child = unsafe {
            __faber_clif_v1_producer_start(std::ptr::null(), Some(silent_counting_body), env)
        };
        assert_eq!(next(child).0, 1);
        unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), 1) };
        finish(child);
        assert_eq!(state.live_bodies.load(Ordering::Acquire), 1);
        0
    }
    unsafe extern "C" fn parent(env: *mut u8, _: *mut i64, cancel: i8) -> i8 {
        let frame = unsafe { &mut *env.cast::<Frame>() };
        if cancel != 0 {
            finish(frame.child);
            frame.joined = frame.state.live_bodies.load(Ordering::Acquire) == 0;
            return 0;
        }
        frame.child = unsafe {
            __faber_clif_v1_producer_start(std::ptr::null(), Some(middle), env_of(&frame.state))
        };
        assert_eq!(next(frame.child).0, 1);
        1
    }
    let mut frame = Frame {
        state: TestState::new(),
        child: 0,
        joined: false,
    };
    let handle = unsafe {
        __faber_clif_v1_producer_start_stackless(
            std::ptr::null(),
            Some(parent),
            std::ptr::from_mut(&mut frame).cast(),
        )
    };
    assert_eq!(next(handle).0, 1);
    let child = frame.child;
    std::thread::spawn(move || {
        reset_producers();
        assert_eq!(next(child).0, 0);
        finish(child);
    })
    .join()
    .unwrap();
    assert_eq!(frame.state.live_bodies.load(Ordering::Acquire), 2);
    reset_producers();
    assert!(frame.joined);
    assert_eq!(frame.state.exits.load(Ordering::Acquire), 2);
    assert_eq!(next(child).0, 0);
}

#[test]
fn stackless_foreign_operations_preserve_frame_until_owner_cleanup() {
    if !isolated_producer_test("stackless_foreign_operations_preserve_frame_until_owner_cleanup") {
        return;
    }
    #[derive(Default)]
    struct Frame {
        calls: usize,
        cancels: usize,
    }
    unsafe extern "C" fn resume(env: *mut u8, out: *mut i64, cancel: i8) -> i8 {
        let frame = unsafe { &mut *env.cast::<Frame>() };
        if cancel != 0 {
            frame.cancels += 1;
            return 0;
        }
        frame.calls += 1;
        unsafe { *out = 42 };
        1
    }
    let mut frame = Frame::default();
    let handle = unsafe {
        __faber_clif_v1_producer_start_stackless(
            std::ptr::null(),
            Some(resume),
            (&raw mut frame).cast(),
        )
    };
    assert_eq!(next(handle), (1, 42));
    std::thread::spawn(move || {
        assert_eq!(next(handle), (0, 0));
        finish(handle);
        reset_producers();
        assert_eq!(next(handle), (0, 0));
    })
    .join()
    .unwrap();
    assert_eq!((frame.calls, frame.cancels), (1, 0));
    assert_eq!(next(handle), (1, 42));
    finish(handle);
    assert_eq!((frame.calls, frame.cancels), (2, 1));
}
