//! Shared invocation boundary for faber_run and faber_test.
use crate::TaskControl;
use crate::workspace_tools::{DEFAULT_SCRUB_ENV_VARS, primary_root};
use radix_mcp::WorkspaceRoots;
use std::io::{self, Read};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(120);
const MAX_STREAM_BYTES: usize = 2 * 1024 * 1024;
const DRAIN_GRACE: Duration = Duration::from_millis(200);

/// Aggregate process outcomes until all fan-out workers have returned.
#[derive(Clone, Default)]
pub(crate) struct ProcessTracking(Arc<Mutex<ProcessState>>);

#[derive(Default)]
struct ProcessState {
    active: usize,
    cancelled: bool,
    unconfirmed: Option<String>,
}

pub(crate) enum ProcessSummary {
    Ordinary,
    ConfirmedCancel,
    UnconfirmedCleanup(String),
}

impl ProcessTracking {
    fn start(&self) -> ProcessGuard {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).active += 1;
        ProcessGuard {
            tracking: self.clone(),
            finished: false,
        }
    }

    pub(crate) fn unconfirmed(&self, reason: String) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).unconfirmed = Some(reason);
    }

    pub(crate) fn summary(&self) -> ProcessSummary {
        let state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(reason) = &state.unconfirmed {
            ProcessSummary::UnconfirmedCleanup(reason.clone())
        } else if state.active != 0 {
            ProcessSummary::UnconfirmedCleanup("process invocation still active".into())
        } else if state.cancelled {
            ProcessSummary::ConfirmedCancel
        } else {
            ProcessSummary::Ordinary
        }
    }
}

struct ProcessGuard {
    tracking: ProcessTracking,
    finished: bool,
}
impl ProcessGuard {
    fn finish(mut self, result: &Result<Captured, ProcessError>) {
        let mut state = self.tracking.0.lock().unwrap_or_else(|e| e.into_inner());
        state.active -= 1;
        match result {
            Err(ProcessError::Cancelled) => state.cancelled = true,
            Err(ProcessError::Unconfirmed(reason)) => state.unconfirmed = Some(reason.clone()),
            Ok(_) | Err(ProcessError::Ordinary(_)) => {}
        }
        self.finished = true;
    }
}
impl Drop for ProcessGuard {
    fn drop(&mut self) {
        if !self.finished {
            let mut state = self.tracking.0.lock().unwrap_or_else(|e| e.into_inner());
            state.active -= 1;
            state.unconfirmed = Some("process invocation did not settle".into());
        }
    }
}

#[derive(Debug)]
pub(crate) enum ProcessError {
    Ordinary(String),
    Cancelled,
    Unconfirmed(String),
}
impl std::fmt::Display for ProcessError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Ordinary(error) => f.write_str(error),
            Self::Cancelled => f.write_str("process cancelled"),
            Self::Unconfirmed(reason) => write!(f, "process shutdown unconfirmed: {reason}"),
        }
    }
}
impl From<String> for ProcessError {
    fn from(error: String) -> Self {
        Self::Ordinary(error)
    }
}
impl From<&str> for ProcessError {
    fn from(error: &str) -> Self {
        Self::Ordinary(error.into())
    }
}

/// Configuration shared by plugins that invoke a trusted Faber CLI.
#[derive(Clone, Debug)]
pub struct CliToolConfig {
    /// Executable selected by the embedding host, never by tool arguments.
    pub faber_bin: PathBuf,
    pub roots: WorkspaceRoots,
    pub library_home: Option<PathBuf>,
    pub diagnostics_locale: Option<String>,
    /// Wall-clock limit per invocation.
    pub timeout: Duration,
    pub scrub_env_vars: Vec<String>,
}

impl CliToolConfig {
    #[must_use]
    pub fn new(faber_bin: PathBuf, roots: WorkspaceRoots) -> Self {
        Self {
            faber_bin,
            roots,
            library_home: None,
            diagnostics_locale: None,
            timeout: DEFAULT_TIMEOUT,
            scrub_env_vars: DEFAULT_SCRUB_ENV_VARS
                .iter()
                .map(|s| (*s).to_owned())
                .collect(),
        }
    }
    pub fn scrub_env_var(&mut self, name: impl Into<String>) {
        let name = name.into();
        if !name.is_empty() && !self.scrub_env_vars.contains(&name) {
            self.scrub_env_vars.push(name);
        }
    }

    pub(crate) fn command(&self, subcommand: &str) -> Result<Command, String> {
        let mut cmd = Command::new(&self.faber_bin);
        cmd.arg(subcommand)
            .current_dir(primary_root(&self.roots)?)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        for key in &self.scrub_env_vars {
            cmd.env_remove(key);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        Ok(cmd)
    }

    pub(crate) fn execute(
        &self,
        cmd: Command,
        control: Option<&TaskControl>,
        tracking: &ProcessTracking,
    ) -> Result<Captured, ProcessError> {
        execute(cmd, self.timeout, control, tracking)
    }
}

pub(crate) fn execute(
    cmd: Command,
    timeout: Duration,
    control: Option<&TaskControl>,
    tracking: &ProcessTracking,
) -> Result<Captured, ProcessError> {
    let guard = tracking.start();
    let result = execute_inner(cmd, timeout, control);
    guard.finish(&result);
    result
}

fn execute_inner(
    mut cmd: Command,
    timeout: Duration,
    control: Option<&TaskControl>,
) -> Result<Captured, ProcessError> {
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    if control.is_some_and(TaskControl::is_cancelled) {
        return Err(ProcessError::Cancelled);
    }
    let deadline = Instant::now()
        .checked_add(timeout)
        .ok_or("invalid process timeout")?;
    let mut child = cmd
        .spawn()
        .map_err(|err| format!("failed to launch process: {err}"))?;
    let (Some(stdout), Some(stderr)) = (child.stdout.take(), child.stderr.take()) else {
        let cleanup = terminate(&mut child);
        return Err(cleanup_error("missing process output pipe".into(), cleanup));
    };
    let mut stdout = drain(stdout);
    let mut stderr = drain(stderr);
    let mut status = None;
    let mut out = None;
    let mut err = None;
    loop {
        if status.is_none() {
            match child.try_wait() {
                Ok(value) => status = value,
                Err(error) => {
                    let cleanup = terminate(&mut child);
                    return Err(cleanup_error(
                        format!("failed waiting for process: {error}"),
                        cleanup,
                    ));
                }
            }
        }
        if out.is_none() {
            out = match try_collect(&mut stdout) {
                Ok(value) => value,
                Err(error) => {
                    let cleanup = terminate(&mut child);
                    return Err(cleanup_error(error, cleanup));
                }
            };
        }
        if err.is_none() {
            err = match try_collect(&mut stderr) {
                Ok(value) => value,
                Err(error) => {
                    let cleanup = terminate(&mut child);
                    return Err(cleanup_error(error, cleanup));
                }
            };
        }
        if let (Some(status), Some(stdout), Some(stderr)) = (status, out.as_ref(), err.as_ref()) {
            return Ok(Captured {
                status: Some(status),
                stdout: stdout.clone(),
                stderr: stderr.clone(),
            });
        }
        let cancelled = control.is_some_and(TaskControl::is_cancelled);
        if cancelled || Instant::now() >= deadline {
            let cleanup = terminate(&mut child);
            if let Err(error) = cleanup {
                return Err(ProcessError::Unconfirmed(error));
            }
            if cancelled {
                return Err(ProcessError::Cancelled);
            }
            return Ok(Captured {
                status: None,
                stdout: out.unwrap_or_else(|| stdout.snapshot()),
                stderr: err.unwrap_or_else(|| stderr.snapshot()),
            });
        }
        thread::sleep(
            Duration::from_millis(10).min(deadline.saturating_duration_since(Instant::now())),
        );
    }
}

fn cleanup_error(error: String, cleanup: Result<(), String>) -> ProcessError {
    match cleanup {
        Ok(()) => ProcessError::Ordinary(error),
        Err(reason) => ProcessError::Unconfirmed(format!("{error}; {reason}")),
    }
}

struct Drain {
    receiver: Receiver<io::Result<Stream>>,
    partial: Arc<Mutex<PartialStream>>,
}

#[derive(Default)]
struct PartialStream {
    bytes: Vec<u8>,
    truncated: bool,
}

impl Drain {
    fn snapshot(&self) -> Stream {
        let partial = self.partial.lock().unwrap_or_else(|e| e.into_inner());
        Stream {
            text: String::from_utf8_lossy(&partial.bytes).into_owned(),
            // A live reader may have additional bytes that were not yet observed.
            truncated: true,
        }
    }
}

fn try_collect(reader: &mut Drain) -> Result<Option<Stream>, String> {
    match reader.receiver.try_recv() {
        Ok(result) => result
            .map(Some)
            .map_err(|error| format!("unable to read process output: {error}")),
        Err(mpsc::TryRecvError::Empty) => Ok(None),
        Err(mpsc::TryRecvError::Disconnected) => Err("process output reader failed".into()),
    }
}

fn terminate(child: &mut Child) -> Result<(), String> {
    #[cfg(unix)]
    {
        let pid = i32::try_from(child.id()).map_err(|error| error.to_string())?;
        // A process group does not contain descendants that create another session
        // or group. Confirmation here covers only the original group.
        // SAFETY: the child was started in a dedicated process group.
        let result = unsafe { libc::kill(-pid, libc::SIGKILL) };
        if result != 0 {
            let error = io::Error::last_os_error();
            if error.raw_os_error() != Some(libc::ESRCH) {
                return Err(error.to_string());
            }
        }
        let until = Instant::now() + DRAIN_GRACE;
        loop {
            let child_exited = child
                .try_wait()
                .map_err(|error| error.to_string())?
                .is_some();
            // SAFETY: signal zero only checks whether the process group exists.
            if unsafe { libc::kill(-pid, 0) } != 0 {
                let error = io::Error::last_os_error();
                if error.raw_os_error() == Some(libc::ESRCH) {
                    return if child_exited {
                        Ok(())
                    } else {
                        Err("child still running outside process group".into())
                    };
                }
                return Err(error.to_string());
            }
            if Instant::now() >= until {
                return Err("process group still exists".into());
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
    #[cfg(not(unix))]
    {
        drop(child.kill());
        Err("process-tree teardown is unsupported on this platform".into())
    }
}

pub(crate) struct Captured {
    pub status: Option<ExitStatus>,
    pub stdout: Stream,
    pub stderr: Stream,
}
#[derive(Clone)]
pub(crate) struct Stream {
    pub text: String,
    pub truncated: bool,
}

fn drain(mut input: impl Read + Send + 'static) -> Drain {
    let (tx, rx) = mpsc::channel();
    let partial = Arc::new(Mutex::new(PartialStream::default()));
    let captured = Arc::clone(&partial);
    thread::spawn(move || {
        let result = (|| {
            let mut buf = [0_u8; 8192];
            loop {
                let count = match input.read(&mut buf) {
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    other => other?,
                };
                if count == 0 {
                    break;
                }
                let mut state = captured.lock().unwrap_or_else(|e| e.into_inner());
                let keep = count.min(MAX_STREAM_BYTES.saturating_sub(state.bytes.len()));
                state.bytes.extend_from_slice(&buf[..keep]);
                state.truncated |= keep < count;
            }
            let state = captured.lock().unwrap_or_else(|e| e.into_inner());
            Ok(Stream {
                text: String::from_utf8_lossy(&state.bytes).into_owned(),
                truncated: state.truncated,
            })
        })();
        drop(tx.send(result));
    });
    Drain {
        receiver: rx,
        partial,
    }
}
