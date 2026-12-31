//! Persistent stdin/stdout/stderr framed session runner and staging helpers for
//! [`super::check_extended::ExtendedLanguageChecker`].
//!
//! Persistent REPLs (`ghci`, `racket`) use dedicated child pipes rather than the process-global
//! `faber-leaf::process_pool` queue so concurrent [`super::check_gpu_ir::GpuIrChecker`] jobs and
//! extended-language checks never steal each other's events.

use super::protocol::{ArtifactFile, TargetJobRequest};
use std::io::{BufRead, BufReader, Write};
use std::path::{Component, Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_OUT: usize = 64 * 1024;
const STARTUP_TIMEOUT_MS: u64 = 15_000;

pub(super) enum SessionOutcome {
    Completed(Vec<u8>, Vec<u8>),
    TimedOut,
    Crashed(Option<i32>, Vec<u8>, Vec<u8>),
    Error(String),
}

pub(super) enum OneshotOutcome {
    Exited(i32, i32, Vec<u8>, Vec<u8>),
    TimedOut,
    Error(String),
}

pub(super) struct SessionSpec {
    pub(super) bin: PathBuf,
    pub(super) args: Vec<String>,
    pub(super) startup_script: Option<String>,
    pub(super) ready_sentinel: Option<String>,
}

enum StreamEvent {
    Out(Vec<u8>),
    Err(Vec<u8>),
    OutEof,
    ErrEof,
}

struct ActiveSession {
    child: Child,
    stdin: ChildStdin,
    events: Receiver<StreamEvent>,
    readers: [Option<JoinHandle<()>>; 2],
}

impl ActiveSession {
    fn spawn(spec: &SessionSpec) -> Result<Self, String> {
        let mut child = Command::new(&spec.bin)
            .args(&spec.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawn `{}`: {e}", spec.bin.display()))?;
        let (Some(stdin), Some(stdout), Some(stderr)) =
            (child.stdin.take(), child.stdout.take(), child.stderr.take())
        else {
            drop((child.kill(), child.wait()));
            return Err("missing child stdio pipe".to_owned());
        };
        let (tx, events) = mpsc::channel();
        let tx_e = tx.clone();
        let oh = thread::spawn(move || read_stream(stdout, false, &tx));
        let eh = thread::spawn(move || read_stream(stderr, true, &tx_e));
        let mut s = Self {
            child,
            stdin,
            events,
            readers: [Some(oh), Some(eh)],
        };
        if let (Some(script), Some(sentinel)) = (&spec.startup_script, &spec.ready_sentinel) {
            if let Err(e) = s.write_all(script.as_bytes()) {
                s.terminate();
                return Err(format!("session startup write failed: {e}"));
            }
            let dl = Instant::now().checked_add(Duration::from_millis(STARTUP_TIMEOUT_MS));
            match s.read_until(sentinel.as_bytes(), dl) {
                SessionOutcome::Completed(..) => {}
                SessionOutcome::TimedOut => {
                    s.terminate();
                    return Err("session startup timed out".to_owned());
                }
                SessionOutcome::Crashed(code, _, stderr) => {
                    s.terminate();
                    let msg = String::from_utf8_lossy(&stderr).trim().to_owned();
                    let why = if msg.is_empty() {
                        format!("exit={code:?}")
                    } else {
                        msg
                    };
                    return Err(format!("session exited during startup: {why}"));
                }
                SessionOutcome::Error(e) => {
                    s.terminate();
                    return Err(e);
                }
            }
        }
        Ok(s)
    }

    fn write_all(&mut self, bytes: &[u8]) -> Result<(), String> {
        self.stdin
            .write_all(bytes)
            .and_then(|()| self.stdin.flush())
            .map_err(|e| e.to_string())
    }

    fn read_until(&mut self, sentinel: &[u8], dl: Option<Instant>) -> SessionOutcome {
        let (mut stdout, mut stderr) = (Vec::new(), Vec::new());
        let (mut od, mut ed, mut oe, mut ee) = (false, false, false, false);
        // Drain each stream until it emits the sentinel or reaches EOF so a crash on one pipe
        // does not discard final diagnostics already queued on the other.
        while !(od || oe) || !(ed || ee) {
            let ev = match dl {
                Some(t) => {
                    let rem = t.saturating_duration_since(Instant::now());
                    if rem.is_zero() {
                        return SessionOutcome::TimedOut;
                    }
                    match self.events.recv_timeout(rem) {
                        Ok(e) => e,
                        Err(RecvTimeoutError::Timeout) => return SessionOutcome::TimedOut,
                        Err(RecvTimeoutError::Disconnected) => break,
                    }
                }
                None => match self.events.recv() {
                    Ok(e) => e,
                    Err(_) => break,
                },
            };
            match ev {
                StreamEvent::Out(l) if !od => od = collect_line(&mut stdout, &l, sentinel),
                StreamEvent::Err(l) if !ed => ed = collect_line(&mut stderr, &l, sentinel),
                StreamEvent::OutEof => oe = true,
                StreamEvent::ErrEof => ee = true,
                _ => {}
            }
        }
        if od && ed {
            return SessionOutcome::Completed(stdout, stderr);
        }
        let code = self
            .child
            .try_wait()
            .ok()
            .flatten()
            .and_then(|st| st.code());
        SessionOutcome::Crashed(code, stdout, stderr)
    }

    fn terminate(&mut self) -> Option<i32> {
        drop(self.child.kill());
        let code = self.child.wait().ok().and_then(|s| s.code());
        for slot in &mut self.readers {
            if let Some(h) = slot.take() {
                drop(h.join());
            }
        }
        code
    }
}

impl Drop for ActiveSession {
    fn drop(&mut self) {
        let _reaped = self.terminate();
    }
}

/// Serialized, auto-restarting slot holding one persistent REPL child process.
pub(super) struct SessionSlot {
    spec: SessionSpec,
    next_seq: AtomicU64,
    active: Mutex<Option<ActiveSession>>,
}

impl SessionSlot {
    #[must_use]
    pub(super) fn new(spec: SessionSpec) -> Self {
        Self {
            spec,
            next_seq: AtomicU64::new(1),
            active: Mutex::new(None),
        }
    }

    pub(super) fn next_token(&self, prefix: &str) -> String {
        format!(
            "{prefix}{}__",
            self.next_seq.fetch_add(1, Ordering::Relaxed)
        )
    }

    /// Execute one framed request, restarting once if an idle child died before accepting input.
    pub(super) fn run_request(
        &self,
        payload: &str,
        sentinel: &str,
        timeout_ms: u64,
    ) -> SessionOutcome {
        let mut guard = self.active.lock().unwrap_or_else(PoisonError::into_inner);
        let mut restarted = false;
        let dl = Instant::now().checked_add(Duration::from_millis(timeout_ms));
        loop {
            if guard.is_none() {
                match ActiveSession::spawn(&self.spec) {
                    Ok(s) => *guard = Some(s),
                    Err(e) => return SessionOutcome::Error(e),
                }
                restarted = true;
            }
            let Some(s) = guard.as_mut() else {
                return SessionOutcome::Error("session slot unexpectedly empty".to_owned());
            };
            if let Err(e) = s.write_all(payload.as_bytes()) {
                let code = s.terminate();
                *guard = None;
                if !restarted {
                    continue;
                }
                return SessionOutcome::Crashed(
                    code,
                    Vec::new(),
                    format!("session write failed: {e}").into_bytes(),
                );
            }
            let out = s.read_until(sentinel.as_bytes(), dl);
            if matches!(out, SessionOutcome::Completed(..)) {
                return out;
            }
            let waited = s.terminate();
            *guard = None;
            return match out {
                SessionOutcome::Crashed(code, o, e) => {
                    SessionOutcome::Crashed(waited.or(code), o, e)
                }
                other => other,
            };
        }
    }
}

fn collect_line(dst: &mut Vec<u8>, line: &[u8], sentinel: &[u8]) -> bool {
    if line == sentinel {
        return true;
    }
    append_bounded(dst, line);
    append_bounded(dst, b"\n");
    false
}

fn read_stream<R: std::io::Read>(reader: R, is_err: bool, tx: &mpsc::Sender<StreamEvent>) {
    let mut br = BufReader::new(reader);
    loop {
        let mut buf = Vec::new();
        match read_line_capped(&mut br, &mut buf) {
            Ok(0) | Err(_) => {
                let ev = if is_err {
                    StreamEvent::ErrEof
                } else {
                    StreamEvent::OutEof
                };
                drop(tx.send(ev));
                break;
            }
            Ok(_) => {
                while matches!(buf.last(), Some(b'\n' | b'\r')) {
                    buf.pop();
                }
                let ev = if is_err {
                    StreamEvent::Err(buf)
                } else {
                    StreamEvent::Out(buf)
                };
                if tx.send(ev).is_err() {
                    break;
                }
            }
        }
    }
}

fn read_line_capped<R: BufRead>(reader: &mut R, out: &mut Vec<u8>) -> std::io::Result<usize> {
    let mut total = 0usize;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            return Ok(total);
        }
        let (consumed, nl) = avail
            .iter()
            .position(|&b| b == b'\n')
            .map_or((avail.len(), false), |i| (i + 1, true));
        let keep = MAX_OUT.saturating_sub(out.len()).min(consumed);
        out.extend_from_slice(&avail[..keep]);
        reader.consume(consumed);
        total = total.saturating_add(consumed);
        if nl {
            return Ok(total);
        }
    }
}

fn append_bounded(dst: &mut Vec<u8>, src: &[u8]) {
    let rem = MAX_OUT.saturating_sub(dst.len());
    dst.extend_from_slice(&src[..src.len().min(rem)]);
}

/// Resolve an executable path honoring explicit test overrides before scanning `PATH`.
#[must_use]
pub(super) fn resolve_tool(over: Option<&Option<PathBuf>>, name: &str) -> Option<PathBuf> {
    match over {
        Some(Some(p)) => is_exec(p).then(|| p.clone()),
        Some(None) => None,
        None => std::env::var_os("PATH").and_then(|pv| {
            std::env::split_paths(&pv).find_map(|dir| {
                let c = dir.join(name);
                if is_exec(&c) {
                    return Some(c);
                }
                #[cfg(windows)]
                for ext in [".exe", ".cmd", ".bat"] {
                    let w = dir.join(format!("{name}{ext}"));
                    if is_exec(&w) {
                        return Some(w);
                    }
                }
                None
            })
        }),
    }
}

fn is_exec(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        meta.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

/// Stage all request files inside `dir`, rejecting absolute and traversing relative paths.
pub(super) fn stage_files(
    dir: &Path,
    req: &TargetJobRequest,
    exts: &[&str],
) -> Result<PathBuf, String> {
    let entry: &ArtifactFile = if !req.entry.is_empty()
        && let Some(f) = req.files.iter().find(|f| f.path == req.entry)
    {
        f
    } else {
        req.files
            .iter()
            .find(|f| exts.iter().any(|e| f.path.ends_with(e)))
            .or_else(|| (req.files.len() == 1).then(|| &req.files[0]))
            .ok_or_else(|| "no artifact file".to_owned())?
    };
    let mut entry_path = None;
    for file in &req.files {
        let dest = dir.join(validate_relative_path(&file.path)?);
        if let Some(p) = dest.parent() {
            std::fs::create_dir_all(p).map_err(|e| format!("create staging dir: {e}"))?;
        }
        std::fs::write(&dest, file.content.as_bytes())
            .map_err(|e| format!("write `{}`: {e}", file.path))?;
        if file.path == entry.path {
            entry_path = Some(dest);
        }
    }
    entry_path.ok_or_else(|| "entry file missing after staging".to_owned())
}

pub(super) fn validate_relative_path(raw: &str) -> Result<PathBuf, String> {
    if raw.is_empty() || Path::new(raw).is_absolute() {
        return Err(format!("invalid artifact path `{raw}`"));
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(raw).components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            Component::CurDir => {}
            _ => return Err(format!("unsafe artifact path `{raw}`")),
        }
    }
    if clean.as_os_str().is_empty() {
        return Err(format!("empty artifact path `{raw}`"));
    }
    Ok(clean)
}

#[cfg(unix)]
pub(super) fn run_oneshot(argv: &[String], cwd: &Path, timeout_ms: u64) -> OneshotOutcome {
    use super::check_gpu_ir_pool::{PoolOutcome, run_via_pool};
    match run_via_pool(argv, cwd, timeout_ms) {
        PoolOutcome::Exited(c, s, o, e) => OneshotOutcome::Exited(c, s, o, e),
        PoolOutcome::TimedOut => OneshotOutcome::TimedOut,
        PoolOutcome::Error(msg) => OneshotOutcome::Error(msg),
    }
}

#[cfg(not(unix))]
pub(super) fn run_oneshot(argv: &[String], cwd: &Path, timeout_ms: u64) -> OneshotOutcome {
    use std::io::Read;
    let Some((bin, args)) = argv.split_first() else {
        return OneshotOutcome::Error("empty argv".to_owned());
    };
    let mut child = match Command::new(bin)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return OneshotOutcome::Error(format!("spawn `{bin}`: {e}")),
    };
    let spawn_r = |opt: Option<_>| {
        opt.map(|mut p: Box<dyn std::io::Read + Send>| {
            thread::spawn(move || {
                let (mut b, mut c) = (Vec::new(), [0u8; 4096]);
                while let Ok(n) = p.read(&mut c) {
                    if n == 0 {
                        break;
                    }
                    append_bounded(&mut b, &c[..n]);
                }
                b
            })
        })
    };
    let out_r = spawn_r(child.stdout.take().map(|p| Box::new(p) as _));
    let err_r = spawn_r(child.stderr.take().map(|p| Box::new(p) as _));
    let join_r = |h: Option<JoinHandle<Vec<u8>>>| h.and_then(|t| t.join().ok()).unwrap_or_default();
    let dl = Instant::now().checked_add(Duration::from_millis(timeout_ms));
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                return OneshotOutcome::Exited(
                    st.code().unwrap_or(-1),
                    0,
                    join_r(out_r),
                    join_r(err_r),
                );
            }
            Ok(None) if dl.is_some_and(|t| Instant::now() >= t) => {
                drop((child.kill(), child.wait(), join_r(out_r), join_r(err_r)));
                return OneshotOutcome::TimedOut;
            }
            Ok(None) => thread::sleep(Duration::from_millis(10)),
            Err(e) => {
                drop((child.kill(), child.wait(), join_r(out_r), join_r(err_r)));
                return OneshotOutcome::Error(format!("wait `{bin}`: {e}"));
            }
        }
    }
}
