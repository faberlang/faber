//! The resumable producer core: rendezvous ordering of producer and consumer
//! effects, cancellation of an abandoned infinite producer, and a producer
//! error carried to the consumer's next.

use super::*;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// A shared effect log: one line per observable effect, in order.
type Log = Mutex<Vec<String>>;

fn new_log() -> Arc<Log> {
    Arc::new(Log::new(Vec::new()))
}

fn note(log: &Log, line: &str) {
    log.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(line.to_owned());
}

fn take_log(log: &Log) -> Vec<String> {
    std::mem::take(
        &mut *log
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

/// The env a test body receives: the log both sides append to.
///
/// `Arc::into_raw` hands out a pointer to the log itself, and the leaked
/// `Arc` clone is never reclaimed: a cancelled body's parked stack keeps its
/// reference for the rest of the process, so the log must outlive the test
/// that created it.
fn env_of(log: &Arc<Log>) -> *mut c_void {
    Arc::into_raw(Arc::clone(log)).cast_mut().cast()
}

/// Start a producer against the test log.
fn start(body: ProducerFn, log: &Arc<Log>) -> i64 {
    unsafe { __faber_clif_v1_producer_start(std::ptr::null(), Some(body), env_of(log)) }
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

unsafe extern "C" fn three_value_body(env: *mut c_void) -> i64 {
    let log = unsafe { &*(env.cast::<Log>()) };
    for value in [11_i64, 22, 33] {
        note(log, &format!("produce {value}"));
        let resumed = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), value) };
        note(
            log,
            if resumed == YIELD_RESUMED {
                "resumed"
            } else {
                "orphaned"
            },
        );
    }
    note(log, "complete");
    0
}

#[test]
fn producer_and_consumer_effects_interleave_like_lazy_evaluation() {
    let log = new_log();
    let handle = start(three_value_body, &log);
    assert!(handle > 0, "a start returns a live handle");

    note(&log, "ask");
    assert_eq!(next(handle), (NEXT_VALUE, 11));
    note(&log, "consume 11");
    note(&log, "ask");
    assert_eq!(next(handle), (NEXT_VALUE, 22));
    note(&log, "consume 22");
    note(&log, "ask");
    assert_eq!(next(handle), (NEXT_VALUE, 33));
    note(&log, "consume 33");
    note(&log, "ask");
    assert_eq!(next(handle), (NEXT_DONE, 0));
    note(&log, "done");

    // The producer runs only between an ask and the value it answers with,
    // and never runs ahead: exactly the order lazy evaluation would print.
    assert_eq!(
        take_log(&log),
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
    // A finished handle reads exhausted forever.
    assert_eq!(next(handle), (NEXT_DONE, 0));
}

unsafe extern "C" fn counting_body(env: *mut c_void) -> i64 {
    let log = unsafe { &*(env.cast::<Log>()) };
    let mut count = 0_i64;
    loop {
        count += 1;
        note(log, &format!("produce {count}"));
        let resumed = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), count) };
        if resumed != YIELD_RESUMED {
            return 1;
        }
    }
}

#[test]
fn finish_cancels_an_infinite_producer_and_frees_its_handle() {
    let log = new_log();
    let handle = start(counting_body, &log);
    assert!(handle > 0);
    assert_eq!(next(handle), (NEXT_VALUE, 1));
    assert_eq!(next(handle), (NEXT_VALUE, 2));

    // An early break: cancel the producer the consumer abandons.
    finish(handle);
    // A repeated finish on the freed handle is a no-op.
    finish(handle);

    std::thread::sleep(Duration::from_millis(100));
    // The abandoned body never runs another effect, however long it would
    // have counted.
    assert_eq!(take_log(&log), ["produce 1", "produce 2"]);
    // The freed handle is stale and reads exhausted.
    assert_eq!(next(handle), (NEXT_DONE, 0));
}

unsafe extern "C" fn failing_after_yield_body(env: *mut c_void) -> i64 {
    let log = unsafe { &*(env.cast::<Log>()) };
    note(log, "produce 7");
    let _ = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), 7) };
    note(log, "fail 9");
    9
}

unsafe extern "C" fn immediate_error_body(env: *mut c_void) -> i64 {
    let log = unsafe { &*(env.cast::<Log>()) };
    note(log, "die 5");
    5
}

#[test]
fn a_producer_error_is_carried_to_the_consumers_next() {
    let log = new_log();
    let handle = start(failing_after_yield_body, &log);
    assert_eq!(next(handle), (NEXT_VALUE, 7));
    assert_eq!(next(handle), (NEXT_ERROR, 9));
    assert_eq!(take_log(&log), ["produce 7", "fail 9"]);
    // The errored producer is freed; its handle reads exhausted.
    assert_eq!(next(handle), (NEXT_DONE, 0));

    let log = new_log();
    let handle = start(immediate_error_body, &log);
    assert_eq!(next(handle), (NEXT_ERROR, 5));
    assert_eq!(take_log(&log), ["die 5"]);
}

unsafe extern "C" fn empty_body(env: *mut c_void) -> i64 {
    let log = unsafe { &*(env.cast::<Log>()) };
    note(log, "complete");
    0
}

#[test]
fn a_producer_that_returns_without_yielding_reads_exhausted() {
    let log = new_log();
    let handle = start(empty_body, &log);
    assert_eq!(next(handle), (NEXT_DONE, 0));
    assert_eq!(take_log(&log), ["complete"]);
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
/// rendezvous and yields only the even values it pulls, forever.
unsafe extern "C" fn evens_body(env: *mut c_void) -> i64 {
    let log = unsafe { &*(env.cast::<Log>()) };
    let inner =
        unsafe { __faber_clif_v1_producer_start(std::ptr::null(), Some(counting_body), env) };
    note(log, &format!("inner handle {inner}"));
    loop {
        let (status, value) = next(inner);
        if status != NEXT_VALUE {
            return 2;
        }
        if value % 2 == 0 {
            let resumed = unsafe { __faber_clif_v1_producer_yield(std::ptr::null(), value) };
            if resumed != YIELD_RESUMED {
                return 1;
            }
        }
    }
}

#[test]
fn a_producer_started_inside_a_rendezvous_never_takes_the_outer_handle() {
    let log = new_log();
    let outer = start(evens_body, &log);
    assert!(outer > 0);
    // Each outer step runs the outer body, which drives its own inner producer;
    // the outer handle keeps naming the outer producer throughout.
    assert_eq!(next(outer), (NEXT_VALUE, 2));
    assert_eq!(next(outer), (NEXT_VALUE, 4));
    assert_eq!(next(outer), (NEXT_VALUE, 6));
    let inner = take_log(&log)
        .into_iter()
        .find_map(|line| line.strip_prefix("inner handle ").map(str::to_owned))
        .and_then(|handle| handle.parse::<i64>().ok())
        .expect("the outer body logged its inner handle");
    assert!(inner > 0, "the nested start succeeded");
    assert_ne!(inner, outer, "an in-flight slot is never reissued");
    finish(outer);
    assert_eq!(next(outer), (NEXT_DONE, 0));
}
