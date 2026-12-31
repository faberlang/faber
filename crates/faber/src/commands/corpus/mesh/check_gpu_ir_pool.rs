//! Concurrency-safe leader-follower runner over `faber-leaf::process_pool` for
//! [`super::GpuIrChecker`].
//!
//! `faber-leaf::process_pool` exposes one process-wide event queue, so concurrent check jobs
//! route events by job ID through a shared dispatcher and acknowledge every exited tombstone.

use super::target_worker_pool::{map_get, map_int, map_str};
use faber_leaf::{Arg, Reply};
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

const CANCEL_GRACE_MS: i64 = 150;
const MAX_OUTPUT_BYTES: usize = 64 * 1024;
const POOL_SLICE_MS: u64 = 25;
const POOL_BATCH: i64 = 64;

pub(super) enum PoolOutcome {
    Exited(i32, i32, Vec<u8>, Vec<u8>),
    TimedOut,
    Error(String),
}

#[derive(Default)]
struct JobBuf {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    code: i32,
    sig: i32,
    done: bool,
}

#[derive(Default)]
struct DispatchState {
    jobs: HashMap<String, JobBuf>,
    late_acks: HashSet<String>,
    draining: bool,
}

static JOB_SEQ: AtomicU64 = AtomicU64::new(1);
static DISPATCH: OnceLock<(Mutex<DispatchState>, Condvar)> = OnceLock::new();

pub(super) fn run_via_pool(argv: &[String], cwd: &Path, timeout_ms: u64) -> PoolOutcome {
    let id = format!("fch1-gpuir-{}", JOB_SEQ.fetch_add(1, Ordering::Relaxed));
    let (lock, cvar) =
        DISPATCH.get_or_init(|| (Mutex::new(DispatchState::default()), Condvar::new()));
    lock.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .jobs
        .insert(id.clone(), JobBuf::default());
    let deadline = Instant::now().checked_add(Duration::from_millis(timeout_ms));
    // Pad the pool's internal deadline slightly so our loop owns timeout classification without
    // racing the reactor's SIGTERM, while keeping a kernel-side safety net for stalled callers.
    let pool_timeout_i64 = i64::try_from(timeout_ms.saturating_add(250)).unwrap_or(i64::MAX);
    let spawn = faber_leaf::serve(
        "processus:pool_spawn",
        &[
            Arg::Str(id.clone()),
            Arg::Str("fch1-gpuir".to_owned()),
            Arg::Strs(argv.to_vec()),
            Arg::Str(cwd.to_string_lossy().into_owned()),
            Arg::Nil,
            Arg::Int(pool_timeout_i64),
        ],
    );
    if !matches!(spawn, Some(Ok(_))) {
        lock.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .jobs
            .remove(&id);
        return match spawn {
            Some(Err(e)) => PoolOutcome::Error(e.to_string()),
            _ => PoolOutcome::Error("missing processus:pool_spawn route".to_owned()),
        };
    }
    loop {
        let mut g = lock.lock().unwrap_or_else(PoisonError::into_inner);
        if g.jobs.get(&id).is_some_and(|j| j.done) {
            let b = g.jobs.remove(&id).unwrap_or_default();
            drop(g);
            drop(faber_leaf::serve("processus:pool_ack", &[Arg::Str(id)]));
            if (b.code != 0 || b.sig != 0) && deadline.is_some_and(|dl| Instant::now() >= dl) {
                return PoolOutcome::TimedOut;
            }
            return PoolOutcome::Exited(b.code, b.sig, b.stdout, b.stderr);
        }
        let rem = deadline.map(|dl| dl.saturating_duration_since(Instant::now()));
        if rem.is_some_and(|d| d.is_zero()) {
            g.jobs.remove(&id);
            g.late_acks.insert(id.clone());
            drop(g);
            drop(faber_leaf::serve(
                "processus:pool_cancel",
                &[Arg::Str(id), Arg::Int(CANCEL_GRACE_MS)],
            ));
            return PoolOutcome::TimedOut;
        }
        if !g.draining {
            g.draining = true;
            drop(g);
            let wait_ms = rem.map_or(POOL_SLICE_MS, |d| {
                u64::try_from(d.as_millis())
                    .unwrap_or(POOL_SLICE_MS)
                    .clamp(1, POOL_SLICE_MS)
            });
            drain_batch(lock, cvar, wait_ms);
            continue;
        }
        let wait = rem.map_or(Duration::from_millis(POOL_SLICE_MS), |d| {
            d.min(Duration::from_millis(POOL_SLICE_MS))
        });
        drop(
            cvar.wait_timeout(g, wait)
                .unwrap_or_else(PoisonError::into_inner),
        );
    }
}

fn drain_batch(lock: &Mutex<DispatchState>, cvar: &Condvar, wait_ms: u64) {
    let batch = faber_leaf::serve(
        "processus:pool_next_events",
        &[
            Arg::Int(i64::try_from(wait_ms).unwrap_or(25)),
            Arg::Int(POOL_BATCH),
        ],
    );
    let mut to_ack = Vec::new();
    let mut g = lock.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(Ok(Reply::List(events))) = batch {
        for ev in events {
            let Reply::Map(f) = ev else { continue };
            let Some(ev_id) = map_str(&f, "id") else {
                continue;
            };
            let stream = map_str(&f, "stream");
            if let Some(job) = g.jobs.get_mut(ev_id) {
                match stream {
                    Some("stdout") => append_bytes(&mut job.stdout, map_get(&f, "data")),
                    Some("stderr") => append_bytes(&mut job.stderr, map_get(&f, "data")),
                    Some("exit") => {
                        job.code = map_int(&f, "exit_code")
                            .and_then(|v| i32::try_from(v).ok())
                            .unwrap_or(-1);
                        job.sig = map_int(&f, "signal")
                            .and_then(|v| i32::try_from(v).ok())
                            .unwrap_or(0);
                        job.done = true;
                    }
                    _ => {}
                }
            } else if stream == Some("exit") && g.late_acks.remove(ev_id) {
                to_ack.push(ev_id.to_owned());
            }
        }
    }
    g.draining = false;
    cvar.notify_all();
    drop(g);
    for id in to_ack {
        drop(faber_leaf::serve("processus:pool_ack", &[Arg::Str(id)]));
    }
}

fn append_bytes(dst: &mut Vec<u8>, data: Option<&Reply>) {
    let Some(Reply::Bytes(chunk)) = data else {
        return;
    };
    let rem = MAX_OUTPUT_BYTES.saturating_sub(dst.len());
    dst.extend_from_slice(&chunk[..chunk.len().min(rem)]);
}

pub(super) fn format_failure_diag(code: i32, sig: i32, stderr: &[u8], stdout: &[u8]) -> String {
    let text = if stderr.is_empty() { stdout } else { stderr };
    let trimmed = String::from_utf8_lossy(text).trim().to_owned();
    if !trimmed.is_empty() {
        trimmed
    } else if sig != 0 {
        format!("verifier terminated by signal {sig}")
    } else {
        format!("verifier exited with status {code}")
    }
}
