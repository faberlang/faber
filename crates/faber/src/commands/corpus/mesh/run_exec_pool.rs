//! Concurrency-safe leader-follower runner over `faber-leaf::process_pool` and file-oracle
//! helpers for [`super::run_exec`].
//!
//! `faber-leaf::process_pool` exposes one process-wide event queue, so concurrent run-tier jobs
//! route events by job ID through a shared dispatcher, pipe bounded `stdin` followed by EOF,
//! enforce deadlines with process-group cancellation, and acknowledge every exited tombstone.

use super::check_rust::{RuntimeLibs, safe_join_relative};
use super::protocol::{ArtifactContent, ArtifactFile};
use std::fs;
use std::path::Path;
use std::time::Instant;

/// Maximum captured bytes per output stream (`stdout` / `stderr`), well under FCH1's 16 MiB cap.
pub(super) const MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_DIAG_BYTES: usize = 16 * 1024;
const STDIN_CHUNK_BYTES: usize = 64 * 1024;

/// Outcome of one supervised subprocess execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum ExecOutcome {
    Exited {
        code: Option<i32>,
        signal: i32,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    TimedOut {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
    },
    Error(String),
}

#[cfg(unix)]
mod pool_exec {
    use super::{ExecOutcome, Instant, MAX_OUTPUT_BYTES, Path, STDIN_CHUNK_BYTES};
    use crate::commands::corpus::mesh::target_worker_pool::{map_get, map_int, map_str};
    use faber_leaf::{Arg, Reply};
    use std::collections::{HashMap, HashSet};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Condvar, Mutex, OnceLock, PoisonError};
    use std::time::Duration;

    const CANCEL_GRACE_MS: i64 = 100;
    const CANCEL_REAP_TIMEOUT: Duration = Duration::from_millis(1_500);
    const POOL_RING_BYTES: i64 = 1024 * 1024;
    const POOL_TOMBSTONE_MS: i64 = 60_000;
    const POOL_SLICE_MS: u64 = 25;
    const POOL_BATCH: i64 = 128;

    #[derive(Default)]
    struct JobBuf {
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        code: Option<i32>,
        signal: i32,
        done: bool,
    }

    #[derive(Default)]
    struct DispatchState {
        jobs: HashMap<String, JobBuf>,
        late_acks: HashSet<String>,
        draining: bool,
    }

    fn hub() -> &'static (Mutex<DispatchState>, Condvar) {
        static HUB: OnceLock<(Mutex<DispatchState>, Condvar)> = OnceLock::new();
        HUB.get_or_init(|| (Mutex::new(DispatchState::default()), Condvar::new()))
    }

    fn next_id() -> String {
        static SEQ: AtomicU64 = AtomicU64::new(1);
        format!(
            "fch1-run-{}-{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        )
    }

    pub(in crate::commands::corpus::mesh) fn run_process(
        argv: &[String],
        cwd: &Path,
        stdin: Option<&[u8]>,
        timeout_ms: u64,
        deadline: Option<Instant>,
    ) -> ExecOutcome {
        let id = next_id();
        let (lock, _) = hub();
        lock.lock()
            .unwrap_or_else(PoisonError::into_inner)
            .jobs
            .insert(id.clone(), JobBuf::default());
        // Pad the pool timeout slightly so our loop owns timeout classification and reaping.
        let pool_timeout = if timeout_ms > 0 {
            i64::try_from(timeout_ms.saturating_add(500)).unwrap_or(i64::MAX)
        } else {
            -1
        };
        let spawned = faber_leaf::serve(
            "processus:pool_spawn",
            &[
                Arg::Str(id.clone()),
                Arg::Str("fch1-run".to_owned()),
                Arg::Strs(argv.to_vec()),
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
            Some(Err(err)) => Err(format!("pool_spawn failed: {err}")),
            None => Err("missing processus:pool_spawn route".to_owned()),
        } {
            lock.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .jobs
                .remove(&id);
            return ExecOutcome::Error(msg);
        }
        send_stdin_and_eof(&id, stdin);
        wait_for_exit(id, deadline)
    }

    fn send_stdin_and_eof(id: &str, stdin: Option<&[u8]>) {
        if let Some(bytes) = stdin {
            for chunk in bytes.chunks(STDIN_CHUNK_BYTES) {
                let res = faber_leaf::serve(
                    "processus:pool_send",
                    &[Arg::Str(id.to_owned()), Arg::Bytes(chunk.to_vec())],
                );
                if !matches!(res, Some(Ok(_))) {
                    break;
                }
            }
        }
        drop(faber_leaf::serve(
            "processus:pool_eof",
            &[Arg::Str(id.to_owned())],
        ));
    }

    fn wait_for_exit(id: String, deadline: Option<Instant>) -> ExecOutcome {
        let (lock, cvar) = hub();
        let (mut cancelled, mut reap_dl) = (false, None);
        loop {
            let mut g = lock.lock().unwrap_or_else(PoisonError::into_inner);
            if g.jobs.get(&id).is_some_and(|j| j.done) {
                let b = g.jobs.remove(&id).unwrap_or_default();
                drop(g);
                drop(faber_leaf::serve("processus:pool_ack", &[Arg::Str(id)]));
                let expired =
                    cancelled || (b.signal != 0 && deadline.is_some_and(|d| Instant::now() >= d));
                return if expired {
                    ExecOutcome::TimedOut {
                        stdout: b.stdout,
                        stderr: b.stderr,
                    }
                } else {
                    ExecOutcome::Exited {
                        code: b.code,
                        signal: b.signal,
                        stdout: b.stdout,
                        stderr: b.stderr,
                    }
                };
            }
            let now = Instant::now();
            if !cancelled && deadline.is_some_and(|d| now >= d) {
                (cancelled, reap_dl) = (true, Some(now + CANCEL_REAP_TIMEOUT));
                drop(g);
                drop(faber_leaf::serve(
                    "processus:pool_cancel",
                    &[Arg::Str(id.clone()), Arg::Int(CANCEL_GRACE_MS)],
                ));
                continue;
            }
            if cancelled && reap_dl.is_some_and(|d| now >= d) {
                let b = g.jobs.remove(&id).unwrap_or_default();
                g.late_acks.insert(id);
                return ExecOutcome::TimedOut {
                    stdout: b.stdout,
                    stderr: b.stderr,
                };
            }
            let rem = (if cancelled { reap_dl } else { deadline })
                .map(|d| d.saturating_duration_since(now));
            if !g.draining {
                g.draining = true;
                drop(g);
                let ms = rem.map_or(POOL_SLICE_MS, |d| {
                    u64::try_from(d.as_millis())
                        .unwrap_or(POOL_SLICE_MS)
                        .clamp(1, POOL_SLICE_MS)
                });
                drain_batch(lock, cvar, ms);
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
                let Reply::Map(rows) = ev else { continue };
                let Some(ev_id) = map_str(&rows, "id") else {
                    continue;
                };
                let stream = map_str(&rows, "stream");
                if let Some(job) = g.jobs.get_mut(ev_id) {
                    match stream {
                        Some("stdout") => append_bytes(&mut job.stdout, map_get(&rows, "data")),
                        Some("stderr") => append_bytes(&mut job.stderr, map_get(&rows, "data")),
                        Some("exit") => {
                            job.code =
                                map_int(&rows, "exit_code").and_then(|v| i32::try_from(v).ok());
                            job.signal = map_int(&rows, "signal")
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
        if let Some(Reply::Bytes(chunk)) = data {
            let rem = MAX_OUTPUT_BYTES.saturating_sub(dst.len());
            dst.extend_from_slice(&chunk[..chunk.len().min(rem)]);
        }
    }
}

#[cfg(unix)]
pub(super) use pool_exec::run_process;

pub(super) fn resolve_file_args(
    files_dir: &Path,
    args: &[String],
) -> Result<(Vec<String>, Vec<String>), String> {
    let (mut out, mut tracked) = (Vec::with_capacity(args.len()), Vec::new());
    for arg in args {
        if let Some(rel) = arg.strip_prefix("{file:").and_then(|s| s.strip_suffix('}')) {
            let full = safe_join_relative(files_dir, rel)?;
            if let Some(p) = full.parent() {
                fs::create_dir_all(p)
                    .map_err(|e| format!("create file oracle dir `{}`: {e}", p.display()))?;
            }
            let norm = rel.replace('\\', "/");
            if !tracked.contains(&norm) {
                tracked.push(norm);
            }
            out.push(full.display().to_string());
        } else {
            out.push(arg.clone());
        }
    }
    Ok((out, tracked))
}

pub(super) fn fmt_build_err(code: Option<i32>, sig: i32, stderr: &[u8], stdout: &[u8]) -> String {
    let text = String::from_utf8_lossy(if stderr.is_empty() { stdout } else { stderr });
    let t = text.trim();
    if t.is_empty() {
        return if sig != 0 {
            format!("build terminated by signal {sig}")
        } else {
            format!("build failed with exit code {code:?}")
        };
    }
    if t.len() <= MAX_DIAG_BYTES {
        return t.to_owned();
    }
    let mut end = MAX_DIAG_BYTES;
    while end > 0 && !t.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}… (truncated)", &t[..end])
}

pub(super) fn rust_cmd(
    bin: &str,
    out_bin: &Path,
    entry: &Path,
    faber_rs: bool,
    norma_rs: bool,
    rt: Option<&RuntimeLibs>,
) -> Result<Vec<String>, String> {
    let mut cmd: Vec<String> = [bin, "--edition", "2021", "--crate-type", "bin", "-o"]
        .into_iter()
        .map(str::to_owned)
        .collect();
    cmd.push(out_bin.display().to_string());
    if faber_rs || norma_rs {
        let libs = rt
            .filter(|l| l.is_valid(norma_rs))
            .ok_or_else(|| "prebuilt rust runtime `.rlib` artifacts unavailable".to_owned())?;
        cmd.extend([
            "-L".into(),
            format!("dependency={}", libs.deps_dir.display()),
            "--extern".into(),
            format!("faber={}", libs.faber_rlib.display()),
        ]);
        if norma_rs && let Some(n) = &libs.norma_rlib {
            cmd.extend([
                "--extern".into(),
                format!("faber_gen_norma={}", n.display()),
            ]);
        }
        cmd.extend(
            libs.linked_paths
                .iter()
                .flat_map(|p| ["-L".into(), p.clone()]),
        );
        cmd.extend(
            libs.linked_libs
                .iter()
                .flat_map(|l| ["-l".into(), l.clone()]),
        );
    }
    cmd.push(entry.display().to_string());
    Ok(cmd)
}

pub(super) fn collect_output_files(
    files_dir: &Path,
    expected: &[String],
    max_total_bytes: usize,
) -> Vec<ArtifactFile> {
    let (mut out, mut used) = (Vec::new(), 0usize);
    for rel in expected {
        let Ok(bytes) =
            safe_join_relative(files_dir, rel).and_then(|p| fs::read(p).map_err(|e| e.to_string()))
        else {
            continue;
        };
        if used.saturating_add(bytes.len()) > max_total_bytes {
            break;
        }
        used = used.saturating_add(bytes.len());
        out.push(ArtifactFile {
            path: rel.clone(),
            content: ArtifactContent::Bytes(bytes),
        });
    }
    out
}

pub(super) fn trim_response_budget(
    mut stdout: Vec<u8>,
    mut stderr: Vec<u8>,
    files: Vec<ArtifactFile>,
    max_total_bytes: usize,
) -> (Vec<u8>, Vec<u8>, Vec<ArtifactFile>) {
    let io_budget = max_total_bytes.saturating_sub(
        files
            .iter()
            .fold(0usize, |a, f| a.saturating_add(f.content.byte_len())),
    );
    if stdout.len().saturating_add(stderr.len()) > io_budget {
        stdout.truncate(io_budget / 2);
        stderr.truncate(io_budget.saturating_sub(stdout.len()));
    }
    (stdout, stderr, files)
}

#[cfg(not(unix))]
pub(super) fn run_process(
    argv: &[String],
    cwd: &Path,
    stdin: Option<&[u8]>,
    _timeout_ms: u64,
    deadline: Option<Instant>,
) -> ExecOutcome {
    use std::io::{Read, Write};
    use std::process::{Command, Stdio};
    use std::thread;
    use std::time::Duration;

    fn reader<R: Read + Send + 'static>(pipe: Option<R>) -> Option<thread::JoinHandle<Vec<u8>>> {
        pipe.map(|mut p| {
            thread::spawn(move || {
                let mut b = Vec::new();
                drop(p.take(MAX_OUTPUT_BYTES as u64).read_to_end(&mut b));
                b
            })
        })
    }
    let Some((prog, args)) = argv.split_first() else {
        return ExecOutcome::Error("empty command argv".into());
    };
    let mut child = match Command::new(prog)
        .args(args)
        .current_dir(cwd)
        .stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return ExecOutcome::Error(format!("spawn `{prog}` failed: {e}")),
    };
    let writer = match (stdin, child.stdin.take()) {
        (Some(d), Some(mut p)) => {
            let o = d.to_vec();
            Some(thread::spawn(move || drop(p.write_all(&o))))
        }
        _ => None,
    };
    let (oh, eh) = (reader(child.stdout.take()), reader(child.stderr.take()));
    let join =
        |h: Option<thread::JoinHandle<Vec<u8>>>| h.and_then(|t| t.join().ok()).unwrap_or_default();
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                if let Some(w) = writer {
                    drop(w.join());
                }
                return ExecOutcome::Exited {
                    code: st.code(),
                    signal: 0,
                    stdout: join(oh),
                    stderr: join(eh),
                };
            }
            Ok(None) if deadline.is_some_and(|d| Instant::now() >= d) => {
                drop(child.kill());
                drop(child.wait());
                if let Some(w) = writer {
                    drop(w.join());
                }
                return ExecOutcome::TimedOut {
                    stdout: join(oh),
                    stderr: join(eh),
                };
            }
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                drop(child.kill());
                drop(child.wait());
                if let Some(w) = writer {
                    drop(w.join());
                }
                return ExecOutcome::Error(format!("wait `{prog}` failed: {e}"));
            }
        }
    }
}
