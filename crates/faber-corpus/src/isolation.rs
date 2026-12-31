//! Per-job temporary storage isolation, process-group cleanup, and portable resource limits.
//!
//! Gives every `(case_id, target, attempt)` execution private `tmp/`, `out/`, and `work/`
//! directories bound to `TMPDIR`/`TMP`/`TEMP` so concurrent targets or attempts running fixtures
//! with fixed basenames (such as `route-serve/mensura-prints-the-file-size` or Go `solum:hauri`
//! reads) never collide.
//!
//! ## Platform Controls
//!
//! All controls stay portable across Unix (Linux and macOS) without relying on macOS-only
//! `proc_pidinfo`:
//!
//! - **Private temp storage:** atomic unique directory creation (`0o700` on Unix) under a
//!   caller-supplied base directory, cleaned up explicitly and on [`Drop`].
//! - **Process-group cleanup:** `CommandExt::process_group(0)` at spawn, `kill(-pid, SIGKILL)`
//!   plus `kill(pid, SIGKILL)` before reaping, and `kill(-pid, 0)` emptiness probing.
//! - **Kernel resource limits (`setrlimit`):** applied in `pre_exec` using async-signal-safe
//!   raw calls; failures report exact `(tag, errno)` over an `O_CLOEXEC` pipe so unavailable
//!   limits (for example `RLIMIT_AS` on macOS or limits above the hard ceiling) surface in
//!   [`ControlReport`] rather than failing silently.
//! - **Process-group RSS watchdog:** scans `/proc` on Linux and queries POSIX `ps -o rss= -g`
//!   on other Unix platforms; unavailable samplers report [`ControlStatus::Unavailable`].
//! - **Bounded concurrent stream draining:** drains stdout and stderr on separate threads with
//!   byte caps and bounded join grace so full pipes or `setsid` descendants cannot hang cleanup.
//!
//! Non-Unix hosts keep private temp isolation, wall-clock timeout, bounded stream draining, and
//! a `taskkill` fallback while reporting Unix-only controls as [`ControlStatus::Unavailable`].

#[cfg(test)]
#[path = "isolation_test.rs"]
mod isolation_test;

use super::stream_drain::{StreamPairDrain, format_overflow};
use super::supervisor::JobSpec;
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Default per-job `RLIMIT_FSIZE` cap (4 MiB).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_FILE_BYTES: u64 = 4 * 1024 * 1024;
/// Default per-job sampled process-group RSS limit (512 MiB).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_RSS_BYTES: u64 = 512 * 1024 * 1024;
/// Default wall-clock deadline for an isolated job (30 s).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_WALL_TIMEOUT: Duration = Duration::from_secs(30);
/// Default captured stdout cap per job (4 MiB).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_STDOUT_BYTES: usize = 4 * 1024 * 1024;
/// Default captured stderr cap per job (4 MiB).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_STDERR_BYTES: usize = 4 * 1024 * 1024;
/// Default interval between live process-group RSS samples.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_RSS_POLL_INTERVAL: Duration = Duration::from_millis(15);
/// Maximum wait for a signaled process group to report empty (`ESRCH`).
const GROUP_CLEANUP_GRACE: Duration = Duration::from_millis(250);
/// Maximum wait for pipe drain threads after child exit or termination.
const DRAIN_GRACE: Duration = Duration::from_millis(500);
/// Poll interval inside the main monitor loop.
const MONITOR_POLL_INTERVAL: Duration = Duration::from_millis(5);
/// Poll interval when waiting for process-group emptiness after `SIGKILL`.
const CLEANUP_POLL_INTERVAL: Duration = Duration::from_millis(5);
/// Retry ceiling when creating an exclusive attempt directory.
const MAX_DIR_CREATE_ATTEMPTS: u32 = 64;
/// Maximum sanitized length for case/target path segments.
const MAX_SEGMENT_LEN: usize = 48;

static WORKSPACE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Stable per-attempt identity owning one private workspace and execution slot.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct JobKey {
    pub(super) case_id: String,
    pub(super) target: String,
    pub(super) attempt: u64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl JobKey {
    pub(super) fn new(case_id: impl Into<String>, target: impl Into<String>, attempt: u64) -> Self {
        Self {
            case_id: case_id.into(),
            target: target.into(),
            attempt,
        }
    }

    pub(super) fn from_job_spec<P>(job: &JobSpec<P>) -> Self {
        Self {
            case_id: job.case_id.clone(),
            target: job.target.clone(),
            attempt: job.attempt,
        }
    }
}

/// Private temporary storage owned by one `(case_id, target, attempt)`.
#[derive(Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct JobWorkspace {
    attempt_dir: PathBuf,
    tmp_dir: PathBuf,
    out_dir: PathBuf,
    work_dir: PathBuf,
    cleaned: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
impl JobWorkspace {
    /// Allocate an exclusive directory tree under `base_dir` for `key`.
    ///
    /// Layout: `<base>/<sanitized-case>-<hash16>/<sanitized-target>-<hash8>/attempt-<n>-<pid>-<seq>`.
    /// Hash suffixes prevent collisions across punctuation or case-insensitive filesystems.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if `base_dir` is empty or directory creation fails.
    pub(super) fn create(base_dir: &Path, key: &JobKey) -> io::Result<Self> {
        if base_dir.as_os_str().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "workspace base directory must not be empty",
            ));
        }
        let case_seg = format!(
            "{}-{}",
            sanitize_segment(&key.case_id, MAX_SEGMENT_LEN),
            short_hash(&[&key.case_id], 16)
        );
        let target_seg = format!(
            "{}-{}",
            sanitize_segment(&key.target, MAX_SEGMENT_LEN),
            short_hash(&[&key.target], 8)
        );
        let parent = base_dir.join(case_seg).join(target_seg);
        create_private_dir_all(&parent)?;

        let pid = std::process::id();
        let attempt_dir = create_unique_attempt_dir(&parent, key.attempt, pid)?;
        let raw_tmp = attempt_dir.join("tmp");
        let out_dir = attempt_dir.join("out");
        let work_dir = attempt_dir.join("work");
        if let Err(error) = create_private_dir(&raw_tmp)
            .and_then(|()| create_private_dir(&out_dir))
            .and_then(|()| create_private_dir(&work_dir))
        {
            drop(fs::remove_dir_all(&attempt_dir));
            return Err(error);
        }
        // Canonicalize `tmp_dir` so `solum:temporarium` and `processus:sedes` agree on macOS
        // where `/var` is a symlink to `/private/var`.
        let tmp_dir = fs::canonicalize(&raw_tmp).unwrap_or(raw_tmp);
        Ok(Self {
            attempt_dir,
            tmp_dir,
            out_dir,
            work_dir,
            cleaned: false,
        })
    }

    pub(super) fn attempt_dir(&self) -> &Path {
        &self.attempt_dir
    }

    pub(super) fn tmp_dir(&self) -> &Path {
        &self.tmp_dir
    }

    pub(super) fn out_dir(&self) -> &Path {
        &self.out_dir
    }

    pub(super) fn work_dir(&self) -> &Path {
        &self.work_dir
    }

    /// Bind temporary directory environment variables so Rust, Go, C, and `solum:temporarium`
    /// all resolve to this attempt's private `tmp/` directory.
    pub(super) fn apply_env(&self, command: &mut Command) {
        command
            .env("TMPDIR", &self.tmp_dir)
            .env("TMP", &self.tmp_dir)
            .env("TEMP", &self.tmp_dir);
    }

    /// Apply private temp environment variables and optionally switch working directory.
    pub(super) fn configure_command(&self, command: &mut Command, preserve_cwd: bool) {
        self.apply_env(command);
        if !preserve_cwd {
            command.current_dir(&self.work_dir);
        }
    }

    /// Remove this attempt's private directory tree explicitly.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if removing an existing directory fails.
    pub(super) fn cleanup(&mut self) -> io::Result<()> {
        if self.cleaned {
            return Ok(());
        }
        self.cleaned = true;
        match fs::remove_dir_all(&self.attempt_dir) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(error),
        }
    }
}

impl Drop for JobWorkspace {
    fn drop(&mut self) {
        if !self.cleaned {
            self.cleaned = true;
            drop(fs::remove_dir_all(&self.attempt_dir));
        }
    }
}

/// Bind standard temp variables to an existing caller-supplied workspace directory path.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn bind_workspace_env(command: &mut Command, workspace_tmp: &Path) {
    let canonical = fs::canonicalize(workspace_tmp).unwrap_or_else(|_| workspace_tmp.to_path_buf());
    command
        .env("TMPDIR", &canonical)
        .env("TMP", &canonical)
        .env("TEMP", &canonical);
}

/// Per-job resource limits enforced across the child and its process-group descendants.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResourceLimits {
    pub(super) wall_timeout: Duration,
    pub(super) max_file_bytes: Option<u64>,
    pub(super) max_cpu_secs: Option<u64>,
    pub(super) max_open_files: Option<u64>,
    pub(super) max_address_space_bytes: Option<u64>,
    pub(super) max_data_bytes: Option<u64>,
    pub(super) max_rss_bytes: Option<u64>,
    pub(super) max_stdout_bytes: usize,
    pub(super) max_stderr_bytes: usize,
    pub(super) rss_poll_interval: Duration,
    pub(super) preserve_cwd: bool,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            wall_timeout: DEFAULT_WALL_TIMEOUT,
            max_file_bytes: Some(DEFAULT_MAX_FILE_BYTES),
            max_cpu_secs: None,
            max_open_files: None,
            max_address_space_bytes: None,
            max_data_bytes: None,
            max_rss_bytes: Some(DEFAULT_MAX_RSS_BYTES),
            max_stdout_bytes: DEFAULT_MAX_STDOUT_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
            rss_poll_interval: DEFAULT_RSS_POLL_INTERVAL,
            preserve_cwd: false,
        }
    }
}

/// Enforcement outcome for one isolation or resource control on the current platform.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum ControlStatus {
    Applied {
        detail: Option<String>,
    },
    Unavailable {
        reason: String,
    },
    #[default]
    NotRequested,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ControlStatus {
    pub(super) fn applied(detail: impl Into<String>) -> Self {
        Self::Applied {
            detail: Some(detail.into()),
        }
    }

    pub(super) fn unavailable(reason: impl Into<String>) -> Self {
        Self::Unavailable {
            reason: reason.into(),
        }
    }

    pub(super) fn is_applied(&self) -> bool {
        matches!(self, Self::Applied { .. })
    }

    pub(super) fn is_unavailable(&self) -> bool {
        matches!(self, Self::Unavailable { .. })
    }

    pub(super) fn unavailable_reason(&self) -> Option<&str> {
        match self {
            Self::Unavailable { reason } => Some(reason.as_str()),
            Self::Applied { .. } | Self::NotRequested => None,
        }
    }
}

/// Per-run record of which isolation controls were applied or unavailable on this host.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ControlReport {
    pub(super) temp_isolation: ControlStatus,
    pub(super) process_group_cleanup: ControlStatus,
    pub(super) wall_timeout: ControlStatus,
    pub(super) output_file_limit: ControlStatus,
    pub(super) cpu_time_limit: ControlStatus,
    pub(super) open_files_limit: ControlStatus,
    pub(super) address_space_limit: ControlStatus,
    pub(super) data_segment_limit: ControlStatus,
    pub(super) memory_watchdog: ControlStatus,
    pub(super) output_capture_limit: ControlStatus,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ControlReport {
    /// Return every requested control that could not be enforced on this platform.
    pub(super) fn unavailable_controls(&self) -> Vec<(&'static str, &str)> {
        let entries = [
            ("temp_isolation", &self.temp_isolation),
            ("process_group_cleanup", &self.process_group_cleanup),
            ("wall_timeout", &self.wall_timeout),
            ("output_file_limit", &self.output_file_limit),
            ("cpu_time_limit", &self.cpu_time_limit),
            ("open_files_limit", &self.open_files_limit),
            ("address_space_limit", &self.address_space_limit),
            ("data_segment_limit", &self.data_segment_limit),
            ("memory_watchdog", &self.memory_watchdog),
            ("output_capture_limit", &self.output_capture_limit),
        ];
        let mut unavailable = Vec::new();
        for (name, status) in entries {
            if let Some(reason) = status.unavailable_reason() {
                unavailable.push((name, reason));
            }
        }
        unavailable
    }
}

/// Verification summary emitted after process-group termination and workspace cleanup.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CleanupReport {
    pub(super) direct_reaped: bool,
    pub(super) group_signaled: bool,
    pub(super) group_empty: bool,
    pub(super) workspace_removed: bool,
    pub(super) cleanup_error: Option<String>,
}

/// Terminal execution outcome for one isolated job.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum RunOutcome {
    Exited {
        code: i32,
    },
    Signaled {
        signal: i32,
    },
    TimedOut {
        limit: Duration,
    },
    MemoryLimitExceeded {
        limit_bytes: u64,
        observed_bytes: u64,
    },
    Unknown,
}

/// Result returned by [`run_isolated`] with streams, control report, and cleanup verification.
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct IsolatedRun {
    pub(super) key: JobKey,
    pub(super) workspace_path: PathBuf,
    pub(super) outcome: RunOutcome,
    pub(super) stdout: Vec<u8>,
    pub(super) stderr: Vec<u8>,
    pub(super) stdout_truncated: bool,
    pub(super) stderr_truncated: bool,
    pub(super) stdout_discarded_bytes: u64,
    pub(super) stderr_discarded_bytes: u64,
    pub(super) max_stdout_bytes: usize,
    pub(super) max_stderr_bytes: usize,
    pub(super) elapsed: Duration,
    pub(super) peak_rss_bytes: Option<u64>,
    pub(super) controls: ControlReport,
    pub(super) cleanup: CleanupReport,
}

#[cfg_attr(not(test), allow(dead_code))]
impl IsolatedRun {
    /// Human-readable overflow diagnostics for any stream that exceeded its capture cap.
    pub(super) fn overflow_reports(&self) -> Vec<String> {
        let mut reports = Vec::new();
        if let Some(msg) = format_overflow(
            "stdout",
            self.stdout.len(),
            self.stdout_discarded_bytes,
            self.stdout_truncated,
            self.max_stdout_bytes,
        ) {
            reports.push(msg);
        }
        if let Some(msg) = format_overflow(
            "stderr",
            self.stderr.len(),
            self.stderr_discarded_bytes,
            self.stderr_truncated,
            self.max_stderr_bytes,
        ) {
            reports.push(msg);
        }
        reports
    }
}

/// Error returned when an isolated run cannot allocate its workspace or launch its child.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum IsolationError {
    Workspace(String),
    InvalidLimits(String),
    Spawn(String),
}

impl fmt::Display for IsolationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Workspace(msg) => write!(f, "workspace isolation failed: {msg}"),
            Self::InvalidLimits(msg) => write!(f, "invalid resource limits: {msg}"),
            Self::Spawn(msg) => write!(f, "isolated process spawn failed: {msg}"),
        }
    }
}

/// Execute `command` for a supervisor [`JobSpec`] using [`run_isolated`].
///
/// # Errors
///
/// Propagates any [`IsolationError`] from [`run_isolated`].
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn run_isolated_job_spec<P>(
    base_dir: &Path,
    job: &JobSpec<P>,
    limits: &ResourceLimits,
    command: &mut Command,
) -> Result<IsolatedRun, IsolationError> {
    let key = JobKey::from_job_spec(job);
    run_isolated(base_dir, &key, limits, command)
}

/// Run `command` inside a private per-`(case_id, target, attempt)` workspace with explicit
/// process-group cleanup, bounded concurrent stream capture, and portable resource controls.
///
/// The workspace is always removed before returning, including on timeout, memory-limit kill,
/// or spawn failure.
///
/// # Errors
///
/// Returns [`IsolationError`] when limits are invalid, workspace creation fails, or spawning the
/// child process fails.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn run_isolated(
    base_dir: &Path,
    key: &JobKey,
    limits: &ResourceLimits,
    command: &mut Command,
) -> Result<IsolatedRun, IsolationError> {
    if limits.wall_timeout.is_zero() {
        return Err(IsolationError::InvalidLimits(
            "wall_timeout must be greater than zero".to_owned(),
        ));
    }
    if limits.rss_poll_interval.is_zero() {
        return Err(IsolationError::InvalidLimits(
            "rss_poll_interval must be greater than zero".to_owned(),
        ));
    }
    let mut workspace = JobWorkspace::create(base_dir, key)
        .map_err(|error| IsolationError::Workspace(error.to_string()))?;
    let workspace_path = workspace.attempt_dir().to_path_buf();
    workspace.configure_command(command, limits.preserve_cwd);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut controls = ControlReport {
        temp_isolation: ControlStatus::applied(workspace.tmp_dir().display().to_string()),
        wall_timeout: ControlStatus::applied(format!("{}ms", limits.wall_timeout.as_millis())),
        output_capture_limit: ControlStatus::applied(format!(
            "stdout={}B, stderr={}B",
            limits.max_stdout_bytes, limits.max_stderr_bytes
        )),
        ..ControlReport::default()
    };

    let start = Instant::now();
    let (mut child, rlimit_failures) = spawn_with_controls(command, limits, &mut controls)?;
    apply_rlimit_report(limits, &rlimit_failures, &mut controls);

    let pid = child.id();
    let streams = StreamPairDrain::spawn(
        child.stdout.take(),
        child.stderr.take(),
        limits.max_stdout_bytes,
        limits.max_stderr_bytes,
    );

    let monitor = monitor_child(&mut child, pid, limits, start, &mut controls);
    let cleanup_group = cleanup_process_group(&mut child, pid, monitor.exit_status);
    let captured = streams.finish(Instant::now() + DRAIN_GRACE);

    let (workspace_removed, cleanup_error) = match workspace.cleanup() {
        Ok(()) => (!workspace_path.exists(), None),
        Err(error) => (false, Some(error.to_string())),
    };

    Ok(IsolatedRun {
        key: key.clone(),
        workspace_path,
        outcome: monitor.outcome,
        stdout: captured.stdout.bytes,
        stderr: captured.stderr.bytes,
        stdout_truncated: captured.stdout.truncated,
        stderr_truncated: captured.stderr.truncated,
        stdout_discarded_bytes: captured.stdout.discarded_bytes,
        stderr_discarded_bytes: captured.stderr.discarded_bytes,
        max_stdout_bytes: limits.max_stdout_bytes,
        max_stderr_bytes: limits.max_stderr_bytes,
        elapsed: start.elapsed(),
        peak_rss_bytes: monitor.peak_rss_bytes,
        controls,
        cleanup: CleanupReport {
            direct_reaped: cleanup_group.direct_reaped,
            group_signaled: cleanup_group.group_signaled,
            group_empty: cleanup_group.group_empty,
            workspace_removed,
            cleanup_error,
        },
    })
}

/// Execute a prepared image in a fork of a verified single-threaded worker.
/// The caller must verify that no other threads exist immediately before calling.
#[cfg(all(unix, feature = "mir-clif"))]
pub(super) fn run_isolated_fork(
    base_dir: &Path,
    key: &JobKey,
    limits: &ResourceLimits,
    child_fn: impl FnOnce() -> i32,
) -> Result<IsolatedRun, IsolationError> {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;
    use std::os::unix::io::AsRawFd;

    if limits.wall_timeout.is_zero() || limits.rss_poll_interval.is_zero() {
        return Err(IsolationError::InvalidLimits(
            "timeouts and RSS poll interval must be greater than zero".to_owned(),
        ));
    }
    let mut workspace = JobWorkspace::create(base_dir, key)
        .map_err(|e| IsolationError::Workspace(e.to_string()))?;
    let workspace_path = workspace.attempt_dir().to_path_buf();
    let tmp = CString::new(workspace.tmp_dir().as_os_str().as_bytes())
        .map_err(|e| IsolationError::Spawn(e.to_string()))?;
    let cwd = CString::new(workspace.work_dir().as_os_str().as_bytes())
        .map_err(|e| IsolationError::Spawn(e.to_string()))?;
    let (stdout_read, stdout_write) =
        open_cloexec_pipe().map_err(|e| IsolationError::Spawn(e.to_string()))?;
    let (stderr_read, stderr_write) =
        open_cloexec_pipe().map_err(|e| IsolationError::Spawn(e.to_string()))?;
    let (mut status_read, status_write) =
        open_cloexec_pipe().map_err(|e| IsolationError::Spawn(e.to_string()))?;
    let input = fs::File::open("/dev/null").map_err(|e| IsolationError::Spawn(e.to_string()))?;
    let specs = collect_rlimit_specs(limits);
    let start = Instant::now();
    // SAFETY: caller guarantees this worker is single-threaded; the child owns its copy
    // of the image and exits without returning to the worker loop.
    let pid = unsafe { libc::fork() };
    if pid < 0 {
        return Err(IsolationError::Spawn(
            io::Error::last_os_error().to_string(),
        ));
    }
    if pid == 0 {
        let status_fd = status_write.as_raw_fd();
        // SAFETY: child exclusively owns these descriptors and process state.
        unsafe {
            libc::close(status_read.as_raw_fd());
            libc::close(stdout_read.as_raw_fd());
            libc::close(stderr_read.as_raw_fd());
            super::fork_control::close_in_child();
            let mut failed = libc::setpgid(0, 0) != 0
                || libc::dup2(input.as_raw_fd(), libc::STDIN_FILENO) < 0
                || libc::dup2(stdout_write.as_raw_fd(), libc::STDOUT_FILENO) < 0
                || libc::dup2(stderr_write.as_raw_fd(), libc::STDERR_FILENO) < 0;
            if !limits.preserve_cwd && libc::chdir(cwd.as_ptr()) != 0 {
                failed = true;
            }
            for name in [c"TMPDIR", c"TMP", c"TEMP"] {
                if libc::setenv(name.as_ptr(), tmp.as_ptr(), 1) != 0 {
                    failed = true;
                }
            }
            if failed {
                let _written = libc::write(status_fd, [0_u8, 0, 0, 0, 0].as_ptr().cast(), 5);
                libc::_exit(127);
            }
            for spec in &specs {
                if libc::setrlimit(spec.resource, &spec.limit) != 0 {
                    let errno = io::Error::last_os_error()
                        .raw_os_error()
                        .unwrap_or(-1)
                        .to_le_bytes();
                    let record = [spec.tag, errno[0], errno[1], errno[2], errno[3]];
                    let _written = libc::write(status_fd, record.as_ptr().cast(), record.len());
                }
            }
            libc::close(status_fd);
            libc::close(stdout_write.as_raw_fd());
            libc::close(stderr_write.as_raw_fd());
            libc::close(input.as_raw_fd());
            let code =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(child_fn)).unwrap_or(101);
            use std::io::Write;
            let _flushed_out = io::stdout().flush();
            let _flushed_err = io::stderr().flush();
            libc::fflush(std::ptr::null_mut());
            libc::_exit(code);
        }
    }
    drop(status_write);
    drop(stdout_write);
    drop(stderr_write);
    drop(input);
    let mut raw = Vec::new();
    let pid = pid as u32;
    if let Err(e) = status_read.read_to_end(&mut raw) {
        kill_process_group(pid);
        unsafe { libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), 0) };
        return Err(IsolationError::Spawn(e.to_string()));
    }
    if raw.chunks_exact(5).any(|r| r[0] == 0) {
        kill_process_group(pid);
        unsafe { libc::waitpid(pid as libc::pid_t, std::ptr::null_mut(), 0) };
        return Err(IsolationError::Spawn("fork child setup failed".to_owned()));
    }
    let mut controls = ControlReport {
        temp_isolation: ControlStatus::applied(workspace.tmp_dir().display().to_string()),
        wall_timeout: ControlStatus::applied(format!("{}ms", limits.wall_timeout.as_millis())),
        output_capture_limit: ControlStatus::applied(format!(
            "stdout={}B, stderr={}B",
            limits.max_stdout_bytes, limits.max_stderr_bytes
        )),
        process_group_cleanup: ControlStatus::applied("unix process_group(0) + killpg"),
        ..ControlReport::default()
    };
    apply_rlimit_report(limits, &decode_rlimit_failures(&raw), &mut controls);
    let streams = StreamPairDrain::spawn(
        Some(stdout_read),
        Some(stderr_read),
        limits.max_stdout_bytes,
        limits.max_stderr_bytes,
    );
    let monitor = monitor_process(|| poll_pid(pid), pid, limits, start, &mut controls);
    let group_signaled = kill_process_group(pid);
    let direct_reaped = if monitor.exit_status.is_some() {
        true
    } else {
        let mut status = 0;
        loop {
            let rc = unsafe { libc::waitpid(pid as libc::pid_t, &mut status, 0) };
            if rc >= 0 {
                break true;
            }
            if io::Error::last_os_error().kind() != io::ErrorKind::Interrupted {
                break false;
            }
        }
    };
    let group_empty = wait_group_empty(pid, GROUP_CLEANUP_GRACE);
    let captured = streams.finish(Instant::now() + DRAIN_GRACE);
    let (workspace_removed, cleanup_error) = match workspace.cleanup() {
        Ok(()) => (!workspace_path.exists(), None),
        Err(e) => (false, Some(e.to_string())),
    };
    Ok(IsolatedRun {
        key: key.clone(),
        workspace_path,
        outcome: monitor.outcome,
        stdout: captured.stdout.bytes,
        stderr: captured.stderr.bytes,
        stdout_truncated: captured.stdout.truncated,
        stderr_truncated: captured.stderr.truncated,
        stdout_discarded_bytes: captured.stdout.discarded_bytes,
        stderr_discarded_bytes: captured.stderr.discarded_bytes,
        max_stdout_bytes: limits.max_stdout_bytes,
        max_stderr_bytes: limits.max_stderr_bytes,
        elapsed: start.elapsed(),
        peak_rss_bytes: monitor.peak_rss_bytes,
        controls,
        cleanup: CleanupReport {
            direct_reaped,
            group_signaled,
            group_empty,
            workspace_removed,
            cleanup_error,
        },
    })
}

struct MonitorResult {
    outcome: RunOutcome,
    exit_status: Option<ExitStatus>,
    peak_rss_bytes: Option<u64>,
}

struct GroupCleanupResult {
    direct_reaped: bool,
    group_signaled: bool,
    group_empty: bool,
}

fn monitor_child(
    child: &mut Child,
    pid: u32,
    limits: &ResourceLimits,
    start: Instant,
    controls: &mut ControlReport,
) -> MonitorResult {
    monitor_process(|| poll_child(child), pid, limits, start, controls)
}

fn monitor_process(
    mut poll: impl FnMut() -> io::Result<Option<(ExitStatus, Option<u64>)>>,
    pid: u32,
    limits: &ResourceLimits,
    start: Instant,
    controls: &mut ControlReport,
) -> MonitorResult {
    let deadline = start + limits.wall_timeout;
    let mut next_rss_sample = start;
    let mut peak_rss: Option<u64> = None;

    if let Some(limit_bytes) = limits.max_rss_bytes {
        controls.memory_watchdog = initial_rss_control_status(limit_bytes);
    }

    loop {
        match poll() {
            Ok(Some((status, exit_rss))) => {
                if let Some(bytes) = exit_rss {
                    peak_rss = Some(peak_rss.map_or(bytes, |prev| prev.max(bytes)));
                }
                return MonitorResult {
                    outcome: status_to_outcome(status),
                    exit_status: Some(status),
                    peak_rss_bytes: peak_rss,
                };
            }
            Ok(None) => {}
            Err(_) => {
                return MonitorResult {
                    outcome: RunOutcome::Unknown,
                    exit_status: None,
                    peak_rss_bytes: peak_rss,
                };
            }
        }

        let now = Instant::now();
        if now >= deadline {
            return MonitorResult {
                outcome: RunOutcome::TimedOut {
                    limit: limits.wall_timeout,
                },
                exit_status: None,
                peak_rss_bytes: peak_rss,
            };
        }

        if let Some(limit_bytes) = limits.max_rss_bytes
            && now >= next_rss_sample
            && controls.memory_watchdog.is_applied()
        {
            next_rss_sample = now + limits.rss_poll_interval;
            match sample_process_group_rss_bytes(pid) {
                RssSample::Bytes(observed) => {
                    peak_rss = Some(peak_rss.map_or(observed, |prev| prev.max(observed)));
                    if observed > limit_bytes {
                        return MonitorResult {
                            outcome: RunOutcome::MemoryLimitExceeded {
                                limit_bytes,
                                observed_bytes: observed,
                            },
                            exit_status: None,
                            peak_rss_bytes: peak_rss,
                        };
                    }
                }
                RssSample::Unavailable(reason) => {
                    controls.memory_watchdog = ControlStatus::unavailable(reason);
                }
            }
        }

        let sleep_for = deadline
            .saturating_duration_since(Instant::now())
            .min(MONITOR_POLL_INTERVAL);
        if !sleep_for.is_zero() {
            thread::sleep(sleep_for);
        }
    }
}

fn cleanup_process_group(
    child: &mut Child,
    pid: u32,
    already_reaped: Option<ExitStatus>,
) -> GroupCleanupResult {
    // Signal the group before reaping so the kernel cannot recycle `pid` or `pgid` mid-cleanup.
    let group_signaled = kill_process_group(pid);
    let direct_reaped = if already_reaped.is_some() {
        true
    } else {
        reap_child_bounded(child)
    };
    let group_empty = wait_group_empty(pid, GROUP_CLEANUP_GRACE);
    GroupCleanupResult {
        direct_reaped,
        group_signaled,
        group_empty,
    }
}

fn reap_child_bounded(child: &mut Child) -> bool {
    let deadline = Instant::now() + GROUP_CLEANUP_GRACE;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return true,
            Ok(None) if Instant::now() < deadline => thread::sleep(CLEANUP_POLL_INTERVAL),
            Ok(None) => {
                drop(child.kill());
                return child.wait().is_ok();
            }
            Err(_) => return false,
        }
    }
}

#[cfg(unix)]
fn poll_child(child: &mut Child) -> io::Result<Option<(ExitStatus, Option<u64>)>> {
    poll_pid(child.id())
}

#[cfg(unix)]
fn poll_pid(id: u32) -> io::Result<Option<(ExitStatus, Option<u64>)>> {
    use std::os::unix::process::ExitStatusExt;
    let pid = libc::pid_t::try_from(id).map_err(|_| io::Error::other("invalid child pid"))?;
    let mut raw_status: libc::c_int = 0;
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::zeroed();
    // SAFETY: `pid` is owned by `child` and has not yet been reaped; `raw_status` and `usage`
    // are valid writable stack locations for the duration of `wait4`.
    let rc = unsafe { libc::wait4(pid, &mut raw_status, libc::WNOHANG, usage.as_mut_ptr()) };
    if rc == 0 {
        return Ok(None);
    }
    if rc < 0 {
        let error = io::Error::last_os_error();
        if error.kind() == io::ErrorKind::Interrupted {
            return Ok(None);
        }
        return Err(error);
    }
    // SAFETY: `wait4` returned `pid` > 0 and populated `usage`.
    let ru = unsafe { usage.assume_init() };
    let rss_bytes = normalize_ru_maxrss(ru.ru_maxrss);
    Ok(Some((ExitStatus::from_raw(raw_status), rss_bytes)))
}

#[cfg(not(unix))]
fn poll_child(child: &mut Child) -> io::Result<Option<(ExitStatus, Option<u64>)>> {
    child.try_wait().map(|opt| opt.map(|st| (st, None)))
}

#[cfg(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "tvos",
    target_os = "watchos"
))]
fn normalize_ru_maxrss(raw: libc::c_long) -> Option<u64> {
    u64::try_from(raw).ok()
}

#[cfg(all(
    unix,
    not(any(
        target_os = "macos",
        target_os = "ios",
        target_os = "tvos",
        target_os = "watchos"
    ))
))]
fn normalize_ru_maxrss(raw: libc::c_long) -> Option<u64> {
    u64::try_from(raw).ok().map(|kb| kb.saturating_mul(1024))
}

#[cfg(unix)]
fn status_to_outcome(status: ExitStatus) -> RunOutcome {
    use std::os::unix::process::ExitStatusExt;
    if let Some(code) = status.code() {
        RunOutcome::Exited { code }
    } else if let Some(signal) = status.signal() {
        RunOutcome::Signaled { signal }
    } else {
        RunOutcome::Unknown
    }
}

#[cfg(not(unix))]
fn status_to_outcome(status: ExitStatus) -> RunOutcome {
    status
        .code()
        .map_or(RunOutcome::Unknown, |code| RunOutcome::Exited { code })
}

/// Kill the worker's process group (and direct PID) without spawning a helper binary on Unix.
///
/// Returns `true` when the group kill signal was issued (including when the group had already
/// exited).
#[cfg(unix)]
pub(super) fn kill_process_group(leader: u32) -> bool {
    let Ok(pid) = libc::pid_t::try_from(leader) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    // SAFETY: `pid` is a positive child PID returned by `Child::id`, leading its own process
    // group via `CommandExt::process_group(0)`. Signaling `-pid` and `pid` touches no Rust memory.
    let group_rc = unsafe { libc::kill(-pid, libc::SIGKILL) };
    let group_ok = group_rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
    // SAFETY: same valid positive PID.
    let direct_rc = unsafe { libc::kill(pid, libc::SIGKILL) };
    let _direct_ok =
        direct_rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH);
    group_ok
}

#[cfg(not(unix))]
pub(super) fn kill_process_group(leader: u32) -> bool {
    Command::new("taskkill")
        .args(["/F", "/T", "/PID"])
        .arg(leader.to_string())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok()
}

#[cfg(unix)]
fn wait_group_empty(leader: u32, grace: Duration) -> bool {
    let Ok(pid) = libc::pid_t::try_from(leader) else {
        return false;
    };
    if pid <= 0 {
        return false;
    }
    let deadline = Instant::now() + grace;
    loop {
        // SAFETY: signal 0 performs only existence/permission probing without signaling.
        let rc = unsafe { libc::kill(-pid, 0) };
        if rc != 0 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(CLEANUP_POLL_INTERVAL);
    }
}

#[cfg(not(unix))]
fn wait_group_empty(_leader: u32, _grace: Duration) -> bool {
    true
}

/// Probe whether a specific PID is still alive (returns `false` once gone or invalid).
#[cfg(all(test, unix))]
pub(super) fn pid_alive(pid: u32) -> bool {
    let Ok(raw) = libc::pid_t::try_from(pid) else {
        return false;
    };
    if raw <= 0 {
        return false;
    }
    // SAFETY: signal 0 probes existence without delivering a signal.
    let rc = unsafe { libc::kill(raw, 0) };
    rc == 0 || io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

const TAG_FSIZE: u8 = 1;
const TAG_CPU: u8 = 2;
const TAG_NOFILE: u8 = 3;
const TAG_AS: u8 = 4;
const TAG_DATA: u8 = 5;

#[cfg(all(
    unix,
    any(
        all(target_os = "linux", any(target_env = "gnu", target_env = "uclibc")),
        target_os = "hurd",
        target_os = "l4re",
    )
))]
type RlimitResource = libc::__rlimit_resource_t;

#[cfg(all(
    unix,
    not(any(
        all(target_os = "linux", any(target_env = "gnu", target_env = "uclibc")),
        target_os = "hurd",
        target_os = "l4re",
    ))
))]
type RlimitResource = libc::c_int;

#[cfg(unix)]
struct RlimitSpec {
    tag: u8,
    resource: RlimitResource,
    limit: libc::rlimit,
}

#[cfg(unix)]
fn collect_rlimit_specs(limits: &ResourceLimits) -> Vec<RlimitSpec> {
    let mut specs = Vec::new();
    let mut push = |tag: u8, resource: RlimitResource, value: Option<u64>| {
        if let Some(val) = value {
            // SAFETY: `libc::rlim_t` is `u64` on Darwin and Linux x86_64/aarch64; saturate on 32-bit.
            let raw = libc::rlim_t::try_from(val).unwrap_or(libc::rlim_t::MAX);
            specs.push(RlimitSpec {
                tag,
                resource,
                limit: libc::rlimit {
                    rlim_cur: raw,
                    rlim_max: raw,
                },
            });
        }
    };
    push(TAG_FSIZE, libc::RLIMIT_FSIZE, limits.max_file_bytes);
    push(TAG_CPU, libc::RLIMIT_CPU, limits.max_cpu_secs);
    push(TAG_NOFILE, libc::RLIMIT_NOFILE, limits.max_open_files);
    push(TAG_AS, libc::RLIMIT_AS, limits.max_address_space_bytes);
    push(TAG_DATA, libc::RLIMIT_DATA, limits.max_data_bytes);
    specs
}

#[cfg(unix)]
fn open_cloexec_pipe() -> io::Result<(fs::File, fs::File)> {
    use std::os::unix::io::FromRawFd;
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` is a valid 2-element stack array.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    for fd in fds {
        // SAFETY: `fd` was just returned by `pipe`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } != 0 {
            let error = io::Error::last_os_error();
            // SAFETY: close both newly opened pipe descriptors before returning error.
            unsafe {
                let _closed0 = libc::close(fds[0]);
                let _closed1 = libc::close(fds[1]);
            }
            return Err(error);
        }
    }
    // SAFETY: ownership of both valid descriptors transfers exclusively to `File`.
    let read_end = unsafe { fs::File::from_raw_fd(fds[0]) };
    let write_end = unsafe { fs::File::from_raw_fd(fds[1]) };
    Ok((read_end, write_end))
}

#[cfg(unix)]
pub(super) fn spawn_with_controls(
    command: &mut Command,
    limits: &ResourceLimits,
    controls: &mut ControlReport,
) -> Result<(Child, Vec<(u8, i32)>), IsolationError> {
    spawn_with_controls_mode(command, limits, controls, false)
}

#[cfg(unix)]
pub(super) fn spawn_with_controls_mode(
    command: &mut Command,
    limits: &ResourceLimits,
    controls: &mut ControlReport,
    session: bool,
) -> Result<(Child, Vec<(u8, i32)>), IsolationError> {
    use std::os::unix::io::AsRawFd;
    use std::os::unix::process::CommandExt;

    let specs = collect_rlimit_specs(limits);
    if !session {
        command.process_group(0);
    }
    controls.process_group_cleanup = ControlStatus::applied("unix process_group(0) + killpg");

    let (mut read_end, write_end) =
        open_cloexec_pipe().map_err(|error| IsolationError::Spawn(error.to_string()))?;
    let write_fd = write_end.as_raw_fd();
    let read_fd = read_end.as_raw_fd();

    // SAFETY: the `pre_exec` closure performs only async-signal-safe calls (`close`, `setrlimit`,
    // thread-local errno lookup, and fixed-size `write` to the `O_CLOEXEC` pipe). No allocations,
    // locks, or formatting occur between `fork` and `exec`.
    unsafe {
        command.pre_exec(move || {
            let _closed = libc::close(read_fd);
            if session && libc::setsid() < 0 {
                return Err(io::Error::last_os_error());
            }
            for spec in &specs {
                if libc::setrlimit(spec.resource, &spec.limit) != 0 {
                    let errno = io::Error::last_os_error().raw_os_error().unwrap_or(-1);
                    let err_bytes = errno.to_le_bytes();
                    let record = [
                        spec.tag,
                        err_bytes[0],
                        err_bytes[1],
                        err_bytes[2],
                        err_bytes[3],
                    ];
                    let _written = libc::write(write_fd, record.as_ptr().cast(), record.len());
                }
            }
            Ok(())
        });
    }

    let child = command
        .spawn()
        .map_err(|error| IsolationError::Spawn(error.to_string()))?;
    // Closing `write_end` in the parent guarantees `read_to_end` hits EOF as soon as the child execs.
    drop(write_end);
    let mut raw = Vec::new();
    drop(read_end.read_to_end(&mut raw));
    let failures = decode_rlimit_failures(&raw);
    Ok((child, failures))
}

#[cfg(not(unix))]
pub(super) fn spawn_with_controls(
    command: &mut Command,
    _limits: &ResourceLimits,
    controls: &mut ControlReport,
) -> Result<(Child, Vec<(u8, i32)>), IsolationError> {
    controls.process_group_cleanup =
        ControlStatus::unavailable("Unix process groups unavailable; using taskkill fallback");
    let child = command
        .spawn()
        .map_err(|error| IsolationError::Spawn(error.to_string()))?;
    Ok((child, Vec::new()))
}

fn decode_rlimit_failures(raw: &[u8]) -> Vec<(u8, i32)> {
    let mut failures = Vec::new();
    for chunk in raw.chunks_exact(5) {
        let tag = chunk[0];
        let errno = i32::from_le_bytes([chunk[1], chunk[2], chunk[3], chunk[4]]);
        failures.push((tag, errno));
    }
    failures
}

pub(super) fn apply_rlimit_report(
    limits: &ResourceLimits,
    failures: &[(u8, i32)],
    controls: &mut ControlReport,
) {
    let resolve = |tag: u8, requested: Option<u64>, label: &str| -> ControlStatus {
        let Some(value) = requested else {
            return ControlStatus::NotRequested;
        };
        #[cfg(not(unix))]
        {
            let _unused = (tag, value, failures);
            return ControlStatus::unavailable(format!("{label} requires Unix setrlimit"));
        }
        #[cfg(unix)]
        {
            if let Some((_, errno)) = failures.iter().find(|(t, _)| *t == tag) {
                let reason = format!(
                    "{label} setrlimit({value}) failed: {}",
                    io::Error::from_raw_os_error(*errno)
                );
                ControlStatus::unavailable(reason)
            } else {
                ControlStatus::applied(format!("{label}={value}"))
            }
        }
    };
    controls.output_file_limit = resolve(TAG_FSIZE, limits.max_file_bytes, "RLIMIT_FSIZE");
    controls.cpu_time_limit = resolve(TAG_CPU, limits.max_cpu_secs, "RLIMIT_CPU");
    controls.open_files_limit = resolve(TAG_NOFILE, limits.max_open_files, "RLIMIT_NOFILE");
    controls.address_space_limit = resolve(TAG_AS, limits.max_address_space_bytes, "RLIMIT_AS");
    controls.data_segment_limit = resolve(TAG_DATA, limits.max_data_bytes, "RLIMIT_DATA");
}

enum RssSample {
    Bytes(u64),
    Unavailable(String),
}

#[cfg(target_os = "linux")]
fn initial_rss_control_status(limit_bytes: u64) -> ControlStatus {
    if Path::new("/proc").is_dir() {
        ControlStatus::applied(format!("procfs group RSS <= {limit_bytes}B"))
    } else {
        ControlStatus::unavailable("/proc is not available for process-group RSS sampling")
    }
}

#[cfg(all(unix, not(target_os = "linux")))]
fn initial_rss_control_status(limit_bytes: u64) -> ControlStatus {
    ControlStatus::applied(format!("posix ps group RSS <= {limit_bytes}B"))
}

#[cfg(not(unix))]
fn initial_rss_control_status(_limit_bytes: u64) -> ControlStatus {
    ControlStatus::unavailable("process-group RSS sampling requires Unix")
}

#[cfg(target_os = "linux")]
fn sample_process_group_rss_bytes(pgid: u32) -> RssSample {
    let entries = match fs::read_dir("/proc") {
        Ok(entries) => entries,
        Err(error) => return RssSample::Unavailable(format!("cannot read /proc: {error}")),
    };
    let mut total_kib: u64 = 0;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(text) = name.to_str() else {
            continue;
        };
        if !text.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let dir = entry.path();
        if let Ok(stat) = fs::read_to_string(dir.join("stat"))
            && parse_linux_stat_pgrp(&stat) == Some(pgid)
            && let Ok(status) = fs::read_to_string(dir.join("status"))
            && let Some(kib) = parse_linux_status_vm_rss_kib(&status)
        {
            total_kib = total_kib.saturating_add(kib);
        }
    }
    RssSample::Bytes(total_kib.saturating_mul(1024))
}

#[cfg(any(test, target_os = "linux"))]
fn parse_linux_stat_pgrp(stat: &str) -> Option<u32> {
    // Format: `<pid> (<comm>) <state> <ppid> <pgrp> ...`; `<comm>` may contain spaces or `)`.
    let after_comm = stat.rsplit_once(')')?.1;
    after_comm.split_whitespace().nth(2)?.parse::<u32>().ok()
}

#[cfg(any(test, target_os = "linux"))]
fn parse_linux_status_vm_rss_kib(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    None
}

#[cfg(all(unix, not(target_os = "linux")))]
fn sample_process_group_rss_bytes(pgid: u32) -> RssSample {
    let output = match Command::new("ps")
        .args(["-o", "rss=", "-g"])
        .arg(pgid.to_string())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
    {
        Ok(output) => output,
        Err(error) => {
            return RssSample::Unavailable(format!("cannot run ps for RSS sample: {error}"));
        }
    };
    let text = String::from_utf8_lossy(&output.stdout);
    if !output.status.success() && text.trim().is_empty() {
        return RssSample::Bytes(0);
    }
    RssSample::Bytes(parse_ps_rss_kib(&text).saturating_mul(1024))
}

#[cfg(any(test, all(unix, not(target_os = "linux"))))]
fn parse_ps_rss_kib(text: &str) -> u64 {
    let mut total: u64 = 0;
    for line in text.lines() {
        if let Ok(kib) = line.trim().parse::<u64>() {
            total = total.saturating_add(kib);
        }
    }
    total
}

#[cfg(not(unix))]
fn sample_process_group_rss_bytes(_pgid: u32) -> RssSample {
    RssSample::Unavailable("process-group RSS sampling requires Unix".to_owned())
}

fn sanitize_segment(raw: &str, max_len: usize) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if out.len() >= max_len {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
            prev_dash = ch == '-';
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "item".to_owned()
    } else {
        trimmed.to_owned()
    }
}

fn short_hash(parts: &[&str], hex_len: usize) -> String {
    let mut bytes = Vec::new();
    for part in parts {
        bytes.extend_from_slice(part.as_bytes());
        bytes.push(0);
    }
    let digest = handroll::sha256_hex(&bytes);
    digest.chars().take(hex_len).collect()
}

fn create_private_dir(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn create_private_dir_all(path: &Path) -> io::Result<()> {
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(path)
}

fn create_unique_attempt_dir(parent: &Path, attempt: u64, pid: u32) -> io::Result<PathBuf> {
    for _ in 0..MAX_DIR_CREATE_ATTEMPTS {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |elapsed| elapsed.as_nanos());
        let seq = WORKSPACE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let candidate = parent.join(format!("attempt-{attempt}-{pid}-{nanos}-{seq}"));
        match create_private_dir(&candidate) {
            Ok(()) => return Ok(candidate),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(
        io::ErrorKind::AlreadyExists,
        "exhausted attempts to create unique job workspace directory",
    ))
}
