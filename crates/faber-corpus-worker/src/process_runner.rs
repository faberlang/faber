//! Concurrent supervised subprocess runner built on `faber:process/pool_*`.
//!
//! One lazily initialized demultiplexer thread drains `faber:process/pool_next_events`
//! and routes `stdout`, `stderr`, and `exit` events by process ID so multiple worker
//! slots can execute target toolchains concurrently without blocking or pipe deadlocks.

#[cfg(test)]
#[path = "process_runner_test.rs"]
mod tests;

use faber_leaf::{Arg, Reply};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, mpsc};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_OUTPUT_CAP_BYTES: usize = 512 * 1024;
const EVENT_POLL_MS: i64 = 100;
const EVENT_BATCH_SIZE: i64 = 256;
const DEFAULT_GRACE_MS: i64 = 250;

/// Captured result of one supervised subprocess invocation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommandOutput {
    pub exit_code: Option<i32>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    pub timed_out: bool,
    pub timing_ms: u64,
}

enum ProcEvent {
    Stdout(Vec<u8>),
    Stderr(Vec<u8>),
    Exit { exit_code: i64, signal: i64 },
}

struct Demux {
    waiters: Arc<Mutex<HashMap<String, mpsc::Sender<ProcEvent>>>>,
    seq: AtomicU64,
}

fn demux() -> Result<&'static Demux, String> {
    static DEMUX: OnceLock<Result<Demux, String>> = OnceLock::new();
    match DEMUX.get_or_init(start_demux) {
        Ok(d) => Ok(d),
        Err(e) => Err(e.clone()),
    }
}

fn start_demux() -> Result<Demux, String> {
    let waiters: Arc<Mutex<HashMap<String, mpsc::Sender<ProcEvent>>>> =
        Arc::new(Mutex::new(HashMap::new()));
    let bg = Arc::clone(&waiters);
    thread::Builder::new()
        .name("fcw-proc-demux".to_owned())
        .spawn(move || demux_loop(&bg))
        .map_err(|e| format!("spawn process pool demux thread: {e}"))?;
    Ok(Demux {
        waiters,
        seq: AtomicU64::new(1),
    })
}

fn demux_loop(waiters: &Arc<Mutex<HashMap<String, mpsc::Sender<ProcEvent>>>>) {
    loop {
        let has_waiters = {
            let guard = waiters.lock().unwrap_or_else(PoisonError::into_inner);
            !guard.is_empty()
        };
        if !has_waiters {
            thread::sleep(Duration::from_millis(5));
            continue;
        }
        let Ok(Reply::List(batch)) = leaf(
            "faber:process/pool_next_events",
            &[Arg::Int(EVENT_POLL_MS), Arg::Int(EVENT_BATCH_SIZE)],
        ) else {
            thread::sleep(Duration::from_millis(10));
            continue;
        };
        for ev in batch {
            route_event(waiters, &ev);
        }
    }
}

fn route_event(waiters: &Arc<Mutex<HashMap<String, mpsc::Sender<ProcEvent>>>>, ev: &Reply) {
    let Reply::Map(rows) = ev else {
        return;
    };
    let Some(id) = field_str(rows, "id") else {
        return;
    };
    let stream = field_str(rows, "stream").unwrap_or("");
    let event = match stream {
        "stdout" => field_bytes(rows, "data").map(|b| ProcEvent::Stdout(b.to_vec())),
        "stderr" => field_bytes(rows, "data").map(|b| ProcEvent::Stderr(b.to_vec())),
        "exit" => Some(ProcEvent::Exit {
            exit_code: field_i64(rows, "exit_code").unwrap_or(-1),
            signal: field_i64(rows, "signal").unwrap_or(0),
        }),
        _ => None,
    };
    let Some(event) = event else {
        return;
    };
    let is_exit = matches!(event, ProcEvent::Exit { .. });
    let mut guard = waiters.lock().unwrap_or_else(PoisonError::into_inner);
    if is_exit {
        if let Some(tx) = guard.remove(id) {
            drop(tx.send(event));
        }
    } else if let Some(tx) = guard.get(id) {
        drop(tx.send(event));
    }
}

/// Run `argv` inside `faber:process/pool_*` with an optional working directory and timeout.
///
/// # Errors
/// Returns an error if `argv` is empty, the process pool cannot spawn the command, or the
/// demultiplexer thread fails to initialize.
pub fn run_command(
    argv: &[String],
    cwd: Option<&Path>,
    timeout: Duration,
) -> Result<CommandOutput, String> {
    if argv.is_empty() || argv[0].is_empty() {
        return Err("command argv must be non-empty".to_owned());
    }
    let dm = demux()?;
    let id = format!(
        "fcw-{}-{}",
        std::process::id(),
        dm.seq.fetch_add(1, Ordering::Relaxed)
    );
    let (tx, rx) = mpsc::channel();
    {
        let mut guard = dm.waiters.lock().unwrap_or_else(PoisonError::into_inner);
        guard.insert(id.clone(), tx);
    }

    // Keep a slightly longer pool-level deadline as a safety net so `collect_output`
    // deterministically classifies timeouts via `pool_cancel`.
    let timeout_ms = i64::try_from(timeout.as_millis())
        .unwrap_or(i64::MAX)
        .max(1)
        .saturating_add(500);
    let cwd_arg = cwd.map_or(Arg::Nil, |p| Arg::Str(p.display().to_string()));
    let spawn_args = [
        Arg::Str(id.clone()),
        Arg::Str(String::new()),
        Arg::Strs(argv.to_vec()),
        cwd_arg,
        Arg::Nil,
        Arg::Int(timeout_ms),
        Arg::Int(i64::try_from(DEFAULT_OUTPUT_CAP_BYTES).unwrap_or(524_288)),
        Arg::Int(30_000),
        Arg::Nil,
        Arg::Bool(true),
    ];
    let started = Instant::now();
    if let Err(err) = leaf("faber:process/pool_spawn", &spawn_args) {
        let mut guard = dm.waiters.lock().unwrap_or_else(PoisonError::into_inner);
        guard.remove(&id);
        return Err(err);
    }

    let output = collect_output(&id, &rx, started, timeout, dm);
    drop(leaf("faber:process/pool_ack", &[Arg::Str(id)]));
    Ok(output)
}

fn collect_output(
    id: &str,
    rx: &mpsc::Receiver<ProcEvent>,
    started: Instant,
    timeout: Duration,
    dm: &Demux,
) -> CommandOutput {
    let deadline = started + timeout;
    let mut stdout = Vec::new();
    let mut stderr = Vec::new();
    let mut exit_code = None;
    let mut timed_out = false;

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            timed_out = true;
            drop(leaf(
                "faber:process/pool_cancel",
                &[Arg::Str(id.to_owned()), Arg::Int(DEFAULT_GRACE_MS)],
            ));
            break;
        }
        match rx.recv_timeout(remaining) {
            Ok(ProcEvent::Stdout(chunk)) => append_capped(&mut stdout, &chunk),
            Ok(ProcEvent::Stderr(chunk)) => append_capped(&mut stderr, &chunk),
            Ok(ProcEvent::Exit {
                exit_code: code,
                signal,
            }) => {
                if signal != 0 && started.elapsed() >= timeout {
                    timed_out = true;
                }
                exit_code = i32::try_from(code).ok();
                break;
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                timed_out = true;
                drop(leaf(
                    "faber:process/pool_cancel",
                    &[Arg::Str(id.to_owned()), Arg::Int(DEFAULT_GRACE_MS)],
                ));
                break;
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    if timed_out {
        let mut guard = dm.waiters.lock().unwrap_or_else(PoisonError::into_inner);
        guard.remove(id);
    }

    CommandOutput {
        exit_code,
        stdout,
        stderr,
        timed_out,
        timing_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    }
}

fn append_capped(dst: &mut Vec<u8>, chunk: &[u8]) {
    let room = DEFAULT_OUTPUT_CAP_BYTES.saturating_sub(dst.len());
    if room == 0 {
        return;
    }
    let take = room.min(chunk.len());
    dst.extend_from_slice(&chunk[..take]);
}

fn leaf(route: &'static str, args: &[Arg]) -> Result<Reply, String> {
    faber_leaf::serve(route, args)
        .ok_or_else(|| format!("missing leaf route {route}"))?
        .map_err(|e| e.to_string())
}

fn field_str<'a>(rows: &'a [(String, Reply)], key: &str) -> Option<&'a str> {
    match rows.iter().find(|(k, _)| k == key).map(|(_, v)| v) {
        Some(Reply::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn field_bytes<'a>(rows: &'a [(String, Reply)], key: &str) -> Option<&'a [u8]> {
    match rows.iter().find(|(k, _)| k == key).map(|(_, v)| v) {
        Some(Reply::Bytes(b)) => Some(b.as_slice()),
        _ => None,
    }
}

fn field_i64(rows: &[(String, Reply)], key: &str) -> Option<i64> {
    match rows.iter().find(|(k, _)| k == key).map(|(_, v)| v) {
        Some(Reply::Int(n)) => Some(*n),
        _ => None,
    }
}
