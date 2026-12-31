//! `rustc` probing, diagnostic compaction, and `faber-leaf::process_pool` execution
//! (plus the threaded-stderr non-Unix fallback) backing [`super::check_rust`].

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::thread;
use std::time::{Duration, Instant};

const MAX_DIAG_BYTES: usize = 16 * 1024;

pub(super) enum RunOutcome {
    Exited { code: Option<i32>, stderr: Vec<u8> },
    TimedOut,
    Failed(String),
}

pub(super) fn probe_rustc(rustc_bin: &str) -> (Option<String>, Option<String>) {
    let run = |flag: &str| {
        Command::new(rustc_bin)
            .arg(flag)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned())
    };
    let Some(toolchain_id) = run("--version").and_then(|s| {
        s.lines()
            .find(|l| !l.trim().is_empty())
            .map(|l| l.trim().to_owned())
    }) else {
        return (None, None);
    };
    (Some(toolchain_id), run("-vV"))
}

pub(super) fn compact_diagnostics(stderr: &str) -> String {
    let trimmed = stderr.trim();
    if trimmed.is_empty() {
        return "rustc failed with no diagnostic output".to_owned();
    }
    if trimmed.len() <= MAX_DIAG_BYTES {
        return trimmed.to_owned();
    }
    let mut end = MAX_DIAG_BYTES;
    while end > 0 && !trimmed.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}… (truncated)", &trimmed[..end])
}

#[cfg(unix)]
mod pool_exec {
    use super::{Duration, Instant, Path, RunOutcome};
    use faber_leaf::{Arg, Reply};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock, PoisonError};

    const POOL_EVENT_TIMEOUT_MS: i64 = 25;
    const POOL_RING_BYTES: i64 = 256 * 1024;
    const POOL_TOMBSTONE_MS: i64 = 60_000;
    const CANCEL_GRACE_MS: i64 = 100;

    #[derive(Default)]
    struct JobSlot {
        stderr: Vec<u8>,
        exit_code: Option<i32>,
        signal: i64,
        exited: bool,
    }

    #[derive(Default)]
    struct HubState {
        pumping: bool,
        slots: HashMap<String, JobSlot>,
    }

    fn hub() -> &'static (Mutex<HubState>, Condvar) {
        static HUB: OnceLock<(Mutex<HubState>, Condvar)> = OnceLock::new();
        HUB.get_or_init(|| (Mutex::new(HubState::default()), Condvar::new()))
    }

    fn next_id() -> String {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        format!("fch1-rustc-{}-{n}", std::process::id())
    }

    pub(in crate::commands::corpus::mesh::check_rust) fn run_rustc(
        bin: &str,
        args: &[String],
        cwd: &Path,
        deadline: Option<Instant>,
        timeout_ms: u64,
    ) -> RunOutcome {
        let id = next_id();
        let mut argv = Vec::with_capacity(args.len() + 1);
        argv.push(bin.to_owned());
        argv.extend(args.iter().cloned());
        hub()
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .slots
            .insert(id.clone(), JobSlot::default());
        let pool_timeout = if timeout_ms > 0 {
            i64::try_from(timeout_ms).unwrap_or(i64::MAX)
        } else {
            -1
        };
        let spawned = faber_leaf::serve(
            "processus:pool_spawn",
            &[
                Arg::Str(id.clone()),
                Arg::Str("fch1-rustc".to_owned()),
                Arg::Strs(argv),
                Arg::Str(cwd.display().to_string()),
                Arg::Nil,
                Arg::Int(pool_timeout),
                Arg::Int(POOL_RING_BYTES),
                Arg::Int(POOL_TOMBSTONE_MS),
                Arg::Nil,
                Arg::Bool(true),
            ],
        );
        if let Err(msg) = match spawned {
            Some(Ok(_)) => Ok(()),
            Some(Err(e)) => Err(format!("pool_spawn failed: {e}")),
            None => Err("missing processus:pool_spawn route".to_owned()),
        } {
            remove_slot(&id);
            return RunOutcome::Failed(msg);
        }
        let res = wait_for_exit(&id, deadline);
        drop(faber_leaf::serve(
            "processus:pool_ack",
            &[Arg::Str(id.clone())],
        ));
        remove_slot(&id);
        res
    }

    fn wait_for_exit(id: &str, deadline: Option<Instant>) -> RunOutcome {
        let mut cancelled = false;
        let mut cancel_dl: Option<Instant> = None;
        loop {
            let (lock, cvar) = hub();
            let mut g = lock.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(slot) = g.slots.get(id)
                && slot.exited
            {
                let (stderr, code, sig) = (slot.stderr.clone(), slot.exit_code, slot.signal);
                let timed_out =
                    cancelled || (sig != 0 && deadline.is_some_and(|d| Instant::now() >= d));
                return if timed_out {
                    RunOutcome::TimedOut
                } else {
                    RunOutcome::Exited { code, stderr }
                };
            }
            let now = Instant::now();
            if !cancelled && deadline.is_some_and(|d| now >= d) {
                cancelled = true;
                cancel_dl = Some(now + Duration::from_secs(2));
                drop(g);
                drop(faber_leaf::serve(
                    "processus:pool_cancel",
                    &[Arg::Str(id.to_owned()), Arg::Int(CANCEL_GRACE_MS)],
                ));
                continue;
            }
            if cancelled && cancel_dl.is_some_and(|d| now >= d) {
                return RunOutcome::TimedOut;
            }
            if g.pumping {
                drop(
                    cvar.wait_timeout(g, Duration::from_millis(25))
                        .unwrap_or_else(PoisonError::into_inner),
                );
                continue;
            }
            g.pumping = true;
            drop(g);
            let events = faber_leaf::serve(
                "processus:pool_next_events",
                &[Arg::Int(POOL_EVENT_TIMEOUT_MS), Arg::Int(128)],
            );
            let mut g = lock.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(Ok(Reply::List(batch))) = events {
                ingest_events(&mut g, batch);
            }
            g.pumping = false;
            cvar.notify_all();
        }
    }

    fn ingest_events(state: &mut HubState, batch: Vec<Reply>) {
        for ev in batch {
            let Reply::Map(rows) = ev else { continue };
            let Some(ev_id) = row_str(&rows, "id") else {
                continue;
            };
            let Some(slot) = state.slots.get_mut(ev_id) else {
                continue;
            };
            match row_str(&rows, "stream") {
                Some("stderr") => {
                    if let Some(Reply::Bytes(b)) = row_get(&rows, "data") {
                        slot.stderr.extend_from_slice(b);
                    }
                }
                Some("exit") => {
                    slot.exit_code =
                        row_int(&rows, "exit_code").and_then(|c| i32::try_from(c).ok());
                    slot.signal = row_int(&rows, "signal").unwrap_or(0);
                    slot.exited = true;
                }
                _ => {}
            }
        }
    }

    fn remove_slot(id: &str) {
        hub()
            .0
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .slots
            .remove(id);
    }

    fn row_get<'a>(r: &'a [(String, Reply)], k: &str) -> Option<&'a Reply> {
        r.iter().find(|(n, _)| n == k).map(|(_, v)| v)
    }
    fn row_str<'a>(r: &'a [(String, Reply)], k: &str) -> Option<&'a str> {
        match row_get(r, k) {
            Some(Reply::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }
    fn row_int(r: &[(String, Reply)], k: &str) -> Option<i64> {
        match row_get(r, k) {
            Some(Reply::Int(v)) => Some(*v),
            _ => None,
        }
    }
}

#[cfg(unix)]
pub(super) use pool_exec::run_rustc;

#[cfg(not(unix))]
pub(super) fn run_rustc(
    bin: &str,
    args: &[String],
    cwd: &Path,
    deadline: Option<Instant>,
    _timeout_ms: u64,
) -> RunOutcome {
    run_rustc_fallback(bin, args, cwd, deadline)
}

/// Non-Unix runner that drains piped stderr on a helper thread while polling `try_wait`,
/// preventing pipe-buffer deadlocks when diagnostics exceed the OS pipe capacity.
#[cfg_attr(all(unix, not(test)), allow(dead_code))]
pub(super) fn run_rustc_fallback(
    bin: &str,
    args: &[String],
    cwd: &Path,
    deadline: Option<Instant>,
) -> RunOutcome {
    let mut child = match Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return RunOutcome::Failed(format!("failed to spawn `{bin}`: {e}")),
    };
    let reader = child.stderr.take().map(|mut pipe| {
        thread::spawn(move || {
            let mut buf = Vec::new();
            drop(pipe.read_to_end(&mut buf));
            buf
        })
    });
    let collect_stderr = |handle: Option<thread::JoinHandle<Vec<u8>>>| -> Vec<u8> {
        handle.and_then(|h| h.join().ok()).unwrap_or_default()
    };
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return RunOutcome::Exited {
                    code: status.code(),
                    stderr: collect_stderr(reader),
                };
            }
            Ok(None) if deadline.is_some_and(|d| Instant::now() >= d) => {
                drop(child.kill());
                drop(child.wait());
                drop(collect_stderr(reader));
                return RunOutcome::TimedOut;
            }
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                drop(child.kill());
                drop(child.wait());
                drop(collect_stderr(reader));
                return RunOutcome::Failed(format!("wait `{bin}` failed: {e}"));
            }
        }
    }
}
