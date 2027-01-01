//! Supervised `processus:pool_*` runner, race-free event demuxer, and artifact helpers
//! shared by [`super::SwiftChecker`] and [`super::MetalChecker`].

use super::super::protocol::{ArtifactFile, TargetJobRequest, TargetJobResponse};
use super::super::target_worker_pool::{
    elapsed_ms, error_response, leaf, map_get, map_int, map_str, ok_response, timeout_response,
};
use faber_leaf::{Arg, Reply};
use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

const PROBE_TIMEOUT_MS: u64 = 5_000;
const POOL_RING_BYTES: i64 = 512 * 1024;
const POOL_TOMBSTONE_MS: i64 = 30_000;
const POOL_POLL_MS: u64 = 25;
const POOL_CANCEL_GRACE_MS: i64 = 100;
pub(super) const MAX_DIAG_BYTES: usize = 64 * 1024;

static NEXT_PROC_ID: AtomicU64 = AtomicU64::new(1);
static POOL_DEMUX: OnceLock<(Mutex<DemuxState>, Condvar)> = OnceLock::new();

#[derive(Default)]
struct ProcCapture {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    lagged: bool,
    exit: Option<(i64, i64)>,
}

#[derive(Default)]
struct DemuxState {
    waiters: HashMap<String, ProcCapture>,
    draining: bool,
}

pub(super) struct PoolOutput {
    pub(super) exit_code: Option<i32>,
    pub(super) signal: Option<i32>,
    pub(super) stdout: Vec<u8>,
    pub(super) stderr: Vec<u8>,
    pub(super) timed_out: bool,
    pub(super) timing_ms: u64,
}

fn demux() -> &'static (Mutex<DemuxState>, Condvar) {
    POOL_DEMUX.get_or_init(|| (Mutex::new(DemuxState::default()), Condvar::new()))
}

fn route_pool_events(state: &mut DemuxState, events: Vec<Reply>) {
    for ev in events {
        let Reply::Map(row) = ev else { continue };
        let Some(cap) = map_str(&row, "id").and_then(|id| state.waiters.get_mut(id)) else {
            continue;
        };
        match map_str(&row, "stream") {
            Some("stdout") => {
                if let Some(Reply::Bytes(b)) = map_get(&row, "data") {
                    cap.stdout.extend_from_slice(b);
                }
            }
            Some("stderr") => {
                if let Some(Reply::Bytes(b)) = map_get(&row, "data") {
                    cap.stderr.extend_from_slice(b);
                }
            }
            Some("lagged") => cap.lagged = true,
            Some("exit") => {
                cap.exit = Some((
                    map_int(&row, "exit_code").unwrap_or(-1),
                    map_int(&row, "signal").unwrap_or(0),
                ));
            }
            _ => {}
        }
    }
}

fn replay_capture(proc_id: &str) -> Option<(Vec<u8>, Vec<u8>)> {
    let args = [Arg::Str(proc_id.to_owned()), Arg::Int(0)];
    let Reply::List(chunks) = leaf("processus:pool_replay", &args).ok()? else {
        return None;
    };
    let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
    for chunk in chunks {
        let Reply::Map(row) = chunk else { continue };
        let Some(Reply::Bytes(b)) = map_get(&row, "data") else {
            continue;
        };
        match map_str(&row, "stream") {
            Some("stdout") => stdout.extend_from_slice(b),
            Some("stderr") => stderr.extend_from_slice(b),
            _ => {}
        }
    }
    Some((stdout, stderr))
}

pub(super) fn run_pooled(
    argv: Vec<String>,
    cwd: Option<&Path>,
    timeout_ms: u64,
) -> Result<PoolOutput, String> {
    let proc_id = format!(
        "fch1-apple-{}-{}",
        std::process::id(),
        NEXT_PROC_ID.fetch_add(1, Ordering::Relaxed)
    );
    let started = Instant::now();
    let deadline = (timeout_ms > 0)
        .then(|| started.checked_add(Duration::from_millis(timeout_ms)))
        .flatten();
    let pool_to = if timeout_ms > 0 {
        i64::try_from(timeout_ms).unwrap_or(-1)
    } else {
        -1
    };
    let (lock, cvar) = demux();
    // Register before spawn so an instant exit event can never be lost.
    lock.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .waiters
        .insert(proc_id.clone(), ProcCapture::default());
    let cwd_arg = cwd.map_or(Arg::Nil, |p| Arg::Str(p.to_string_lossy().into_owned()));
    let spawn_args = [
        Arg::Str(proc_id.clone()),
        Arg::Str("fch1-apple".to_owned()),
        Arg::Strs(argv),
        cwd_arg,
        Arg::Nil,
        Arg::Int(pool_to),
        Arg::Int(POOL_RING_BYTES),
        Arg::Int(POOL_TOMBSTONE_MS),
        Arg::Nil,
        Arg::Bool(true),
    ];
    if let Err(err) = leaf("processus:pool_spawn", &spawn_args) {
        lock.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .waiters
            .remove(&proc_id);
        return Err(err);
    }
    let cap = loop {
        let wait_ms = {
            let mut st = lock.lock().unwrap_or_else(PoisonError::into_inner);
            if st.waiters.get(&proc_id).is_some_and(|c| c.exit.is_some()) {
                break st.waiters.remove(&proc_id);
            }
            let rem = deadline.map(|dl| dl.checked_duration_since(Instant::now()));
            if matches!(rem, Some(None)) {
                st.waiters.remove(&proc_id);
                drop(st);
                drop(leaf(
                    "processus:pool_cancel",
                    &[Arg::Str(proc_id), Arg::Int(POOL_CANCEL_GRACE_MS)],
                ));
                return Ok(PoolOutput {
                    exit_code: None,
                    signal: None,
                    stdout: Vec::new(),
                    stderr: Vec::new(),
                    timed_out: true,
                    timing_ms: elapsed_ms(started),
                });
            }
            let slice = rem
                .flatten()
                .map_or(Duration::from_millis(POOL_POLL_MS), |r| {
                    r.min(Duration::from_millis(POOL_POLL_MS))
                });
            if st.draining {
                drop(
                    cvar.wait_timeout(st, slice)
                        .unwrap_or_else(PoisonError::into_inner),
                );
                continue;
            }
            st.draining = true;
            i64::try_from(slice.as_millis()).unwrap_or(25).max(1)
        };
        let evs = match leaf(
            "processus:pool_next_events",
            &[Arg::Int(wait_ms), Arg::Int(64)],
        ) {
            Ok(Reply::List(items)) => items,
            _ => Vec::new(),
        };
        let mut st = lock.lock().unwrap_or_else(PoisonError::into_inner);
        route_pool_events(&mut st, evs);
        st.draining = false;
        cvar.notify_all();
    }
    .ok_or_else(|| "process capture lost".to_owned())?;
    let (stdout, stderr) = if cap.lagged {
        replay_capture(&proc_id).unwrap_or((cap.stdout, cap.stderr))
    } else {
        (cap.stdout, cap.stderr)
    };
    drop(leaf("processus:pool_ack", &[Arg::Str(proc_id)]));
    let (raw_code, raw_sig) = cap.exit.unwrap_or((-1, 0));
    let elapsed = elapsed_ms(started);
    let timed_out =
        timeout_ms > 0 && matches!(raw_sig, 9 | 15) && elapsed >= timeout_ms.saturating_sub(200);
    Ok(PoolOutput {
        exit_code: (raw_sig == 0).then(|| i32::try_from(raw_code).unwrap_or(-1)),
        signal: (raw_sig != 0).then(|| i32::try_from(raw_sig).unwrap_or(-1)),
        stdout,
        stderr,
        timed_out,
        timing_ms: elapsed,
    })
}

fn first_line(bytes: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(bytes);
    let line = text.lines().next()?.trim();
    (!line.is_empty()).then(|| line.to_owned())
}

pub(super) fn probe_toolchain(argv: &[&str]) -> Option<String> {
    let owned = argv.iter().map(|s| (*s).to_owned()).collect();
    let out = run_pooled(owned, None, PROBE_TIMEOUT_MS).ok()?;
    (!out.timed_out && out.exit_code == Some(0))
        .then(|| first_line(&out.stdout).or_else(|| first_line(&out.stderr)))
        .flatten()
}

pub(super) fn format_diagnostics(out: &PoolOutput) -> String {
    let raw = if !out.stderr.is_empty() {
        String::from_utf8_lossy(&out.stderr).into_owned()
    } else if !out.stdout.is_empty() {
        String::from_utf8_lossy(&out.stdout).into_owned()
    } else if let Some(sig) = out.signal {
        format!("process terminated by signal {sig}")
    } else {
        format!("process exited with code {}", out.exit_code.unwrap_or(-1))
    };
    if raw.len() <= MAX_DIAG_BYTES {
        return raw;
    }
    let mut end = MAX_DIAG_BYTES;
    while !raw.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}...(truncated)", &raw[..end])
}

pub(super) fn safe_rel_path(raw: &str) -> Result<PathBuf, String> {
    if raw.is_empty() || raw.contains('\0') || Path::new(raw).is_absolute() {
        return Err(format!(
            "invalid or absolute artifact path rejected: `{raw}`"
        ));
    }
    let mut out = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(part) => out.push(part),
            Component::CurDir => {}
            _ => return Err(format!("unsafe artifact path rejected: `{raw}`")),
        }
    }
    if out.as_os_str().is_empty() {
        return Err(format!("empty artifact path `{raw}`"));
    }
    Ok(out)
}

pub(super) fn write_request_files(
    files: &[ArtifactFile],
    ext: &str,
) -> Result<(tempfile::TempDir, Vec<PathBuf>), String> {
    let dir = tempfile::tempdir().map_err(|e| format!("create temp dir: {e}"))?;
    let mut matched = Vec::new();
    for file in files {
        let rel = safe_rel_path(&file.path)?;
        let full = dir.path().join(&rel);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", rel.display()))?;
        }
        fs::write(&full, file.content.as_bytes())
            .map_err(|e| format!("write {}: {e}", rel.display()))?;
        if full.extension().and_then(|s| s.to_str()) == Some(ext) {
            matched.push(full);
        }
    }
    Ok((dir, matched))
}

pub(super) fn run_check_cmd(
    req: &TargetJobRequest,
    ext: &str,
    mut argv: Vec<String>,
) -> TargetJobResponse {
    let started = Instant::now();
    let (temp, files) = match write_request_files(&req.files, ext) {
        Ok(v) => v,
        Err(e) => return error_response(&req.job_id, "check", e, elapsed_ms(started)),
    };
    if files.is_empty() {
        return error_response(
            &req.job_id,
            "check",
            format!("no .{ext} files in request"),
            elapsed_ms(started),
        );
    }
    argv.extend(files.iter().map(|p| p.to_string_lossy().into_owned()));
    let out = match run_pooled(argv, Some(temp.path()), req.timeout_ms) {
        Ok(v) => v,
        Err(e) => return error_response(&req.job_id, "check", e, elapsed_ms(started)),
    };
    if out.timed_out {
        return timeout_response(&req.job_id, req.timeout_ms, out.timing_ms);
    }
    if out.exit_code == Some(0) {
        return ok_response(&req.job_id, "check", out.timing_ms);
    }
    let mut resp = error_response(
        &req.job_id,
        "check",
        format_diagnostics(&out),
        out.timing_ms,
    );
    let mut stdout = out.stdout;
    let mut stderr = out.stderr;
    stdout.truncate(MAX_DIAG_BYTES);
    stderr.truncate(MAX_DIAG_BYTES);
    resp.exit_code = out.exit_code;
    resp.stdout = stdout;
    resp.stderr = stderr;
    resp
}
