//! Concurrent bounded stdout/stderr draining and per-case independent channels for corpus workers.
//!
//! Replaces post-return draining with background reader threads that consume both output pipes
//! continuously while programs execute, keeping kernel pipes clear even when output exceeds pipe
//! buffer capacity while capping captured memory per stream.
//!
//! ## Modes
//!
//! - [`StreamPairDrain`]: concurrent bounded capture for one-shot `stdout` and `stderr` pipes
//!   terminated by kernel EOF (used by `isolation::run_isolated` and by [`ResidentChannels`]).
//! - [`ResidentChannels`] (`#[cfg(unix)]`): spawns a long-lived resident worker with a dedicated
//!   bidirectional `control` Unix socket (`FABER_CONTROL_FD`). Each case receives a **brand-new**
//!   `(stdout, stderr)` pipe pair passed over `control` via `SCM_RIGHTS`.
//!
//! ## Overflow & Quiescence Guarantees
//!
//! - Bytes beyond each stream's byte cap are drained and discarded immediately rather than held in
//!   memory; exact `discarded_bytes` and `truncated` flags surface explicit overflow diagnostics.
//! - Because every resident case uses its own OS pipe pair, a delayed writer or inherited
//!   descriptor from case `N` **cannot physically write into case `N+1`'s pipes**, even if it
//!   writes after case `N+1` has already begun.
//! - Case `N` is considered clean for worker reuse only when both `stdout` and `stderr` reach
//!   true kernel EOF before the drain deadline. If any writer keeps a previous case's pipe open
//!   past grace, the channel reports unquiesced closure so the supervisor kills and replaces the
//!   worker before reusing it.
//! - Background reads retry on `ErrorKind::Interrupted` (`EINTR`), and joins are bounded by a
//!   caller deadline so descendants holding inherited pipes open cannot hang cleanup.

#[cfg(test)]
#[path = "stream_drain_backend_test.rs"]
mod stream_drain_backend_test;
#[cfg(test)]
#[path = "stream_drain_test.rs"]
mod stream_drain_test;

use std::io::{self, ErrorKind, Read};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

/// Read chunk size used by concurrent pipe drain threads.
pub(super) const DRAIN_CHUNK_BYTES: usize = 16_384;
/// Environment variable naming the dedicated control socket FD in spawned resident workers.
#[cfg(unix)]
pub(super) const CONTROL_FD_ENV: &str = "FABER_CONTROL_FD";
/// 2-byte synchronization tag accompanying per-case `SCM_RIGHTS` pipe descriptor transfers.
#[cfg(unix)]
pub(super) const FD_TRANSFER_TAG: [u8; 2] = *b"FD";

/// Snapshot of one bounded stream capture, including explicit overflow accounting.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct StreamCapture {
    pub(super) bytes: Vec<u8>,
    pub(super) limit_bytes: usize,
    pub(super) discarded_bytes: u64,
    pub(super) truncated: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
impl StreamCapture {
    /// Bytes retained in memory (always `<= limit_bytes`).
    pub(super) fn captured_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Total bytes observed on this stream (captured plus discarded), saturating on overflow.
    pub(super) fn total_bytes(&self) -> u64 {
        (self.bytes.len() as u64).saturating_add(self.discarded_bytes)
    }

    /// Returns an explicit human-readable overflow message when bytes were discarded past `limit`.
    pub(super) fn describe_overflow(&self, stream_name: &str) -> Option<String> {
        format_overflow(
            stream_name,
            self.bytes.len(),
            self.discarded_bytes,
            self.truncated,
            self.limit_bytes,
        )
    }
}

/// Format an explicit overflow diagnostic for a single stream when truncated or discarded.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn format_overflow(
    stream_name: &str,
    captured_bytes: usize,
    discarded_bytes: u64,
    truncated: bool,
    limit_bytes: usize,
) -> Option<String> {
    if !truncated && discarded_bytes == 0 {
        return None;
    }
    let total = (captured_bytes as u64).saturating_add(discarded_bytes);
    Some(format!(
        "{stream_name} overflow: captured {captured_bytes} of {total} bytes ({discarded_bytes} discarded, limit {limit_bytes})"
    ))
}

/// Paired stdout/stderr snapshots returned by [`StreamPairDrain`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct StreamPairCapture {
    pub(super) stdout: StreamCapture,
    pub(super) stderr: StreamCapture,
    /// True when the stdout reader reached clean kernel EOF before the join deadline.
    pub(super) stdout_drained: bool,
    /// True when the stderr reader reached clean kernel EOF before the join deadline.
    pub(super) stderr_drained: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
impl StreamPairCapture {
    /// True only when both streams reached true kernel EOF (all prior writers closed/quiescent).
    pub(super) fn is_clean_eof(&self) -> bool {
        self.stdout_drained && self.stderr_drained
    }

    /// Human-readable overflow diagnostics for any stream that exceeded its capture cap.
    pub(super) fn overflow_reports(&self) -> Vec<String> {
        let mut reports = Vec::new();
        if let Some(msg) = self.stdout.describe_overflow("stdout") {
            reports.push(msg);
        }
        if let Some(msg) = self.stderr.describe_overflow("stderr") {
            reports.push(msg);
        }
        reports
    }
}

/// Bounded in-memory stream buffer that counts discarded bytes instead of growing unboundedly.
#[derive(Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct BoundedStreamBuffer {
    bytes: Vec<u8>,
    discarded_bytes: u64,
    truncated: bool,
    limit_bytes: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl BoundedStreamBuffer {
    pub(super) fn new(limit_bytes: usize) -> Self {
        Self {
            bytes: Vec::new(),
            discarded_bytes: 0,
            truncated: false,
            limit_bytes,
        }
    }

    /// Append bytes up to `limit_bytes`, accounting for every excess byte discarded.
    pub(super) fn append(&mut self, chunk: &[u8]) {
        if chunk.is_empty() {
            return;
        }
        let room = self.limit_bytes.saturating_sub(self.bytes.len());
        if room > 0 {
            let take = chunk.len().min(room);
            self.bytes.extend_from_slice(&chunk[..take]);
            let dropped = chunk.len() - take;
            if dropped > 0 {
                self.discarded_bytes = self.discarded_bytes.saturating_add(dropped as u64);
                self.truncated = true;
            }
        } else {
            self.discarded_bytes = self.discarded_bytes.saturating_add(chunk.len() as u64);
            self.truncated = true;
        }
    }

    /// Extract the captured bytes and counters, resetting this buffer cleanly for the next case.
    pub(super) fn finish(&mut self) -> StreamCapture {
        let capture = StreamCapture {
            bytes: std::mem::take(&mut self.bytes),
            limit_bytes: self.limit_bytes,
            discarded_bytes: self.discarded_bytes,
            truncated: self.truncated,
        };
        self.discarded_bytes = 0;
        self.truncated = false;
        capture
    }

    /// Clear any retained bytes and overflow counters without allocating.
    pub(super) fn reset(&mut self) {
        self.bytes.clear();
        self.discarded_bytes = 0;
        self.truncated = false;
    }
}

/// RAII notifier signaling a bounded thread join when a background reader exits.
pub(super) struct ThreadDone(pub(super) SyncSender<()>);

impl Drop for ThreadDone {
    fn drop(&mut self) {
        let _sent = self.0.try_send(());
    }
}

/// Join a background thread until `deadline`, detaching cleanly if it stays blocked past grace.
///
/// Returns `true` when the thread exited and was joined before `deadline`.
pub(super) fn join_bounded(
    handle: Option<JoinHandle<()>>,
    done: Option<Receiver<()>>,
    deadline: Instant,
) -> bool {
    let Some(handle) = handle else {
        return true;
    };
    if let Some(done) = done {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if done.recv_timeout(remaining).is_ok() {
            drop(handle.join());
            return true;
        }
    }
    // Detach when a descendant still holds a pipe open past grace so cleanup cannot hang.
    drop(handle);
    false
}

/// Concurrent bounded drainer for independent `stdout` and `stderr` pipes terminated by EOF.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct StreamPairDrain {
    stdout_buf: Arc<Mutex<BoundedStreamBuffer>>,
    stderr_buf: Arc<Mutex<BoundedStreamBuffer>>,
    stdout_thread: Option<JoinHandle<()>>,
    stdout_done: Option<Receiver<()>>,
    stderr_thread: Option<JoinHandle<()>>,
    stderr_done: Option<Receiver<()>>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl StreamPairDrain {
    /// Start draining `stdout` and `stderr` immediately on independent background threads.
    pub(super) fn spawn(
        stdout: Option<impl Read + Send + 'static>,
        stderr: Option<impl Read + Send + 'static>,
        max_stdout_bytes: usize,
        max_stderr_bytes: usize,
    ) -> Self {
        let stdout_buf = Arc::new(Mutex::new(BoundedStreamBuffer::new(max_stdout_bytes)));
        let stderr_buf = Arc::new(Mutex::new(BoundedStreamBuffer::new(max_stderr_bytes)));
        let (stdout_thread, stdout_done) = spawn_eof_drain(stdout, Arc::clone(&stdout_buf));
        let (stderr_thread, stderr_done) = spawn_eof_drain(stderr, Arc::clone(&stderr_buf));
        Self {
            stdout_buf,
            stderr_buf,
            stdout_thread,
            stdout_done,
            stderr_thread,
            stderr_done,
        }
    }

    /// Wait up to `deadline` for both reader threads to hit EOF and exit, then return snapshots.
    pub(super) fn finish(self, deadline: Instant) -> StreamPairCapture {
        let stdout_drained = join_bounded(self.stdout_thread, self.stdout_done, deadline);
        let stderr_drained = join_bounded(self.stderr_thread, self.stderr_done, deadline);
        let stdout = self
            .stdout_buf
            .lock()
            .map_or_else(|_| StreamCapture::default(), |mut guard| guard.finish());
        let stderr = self
            .stderr_buf
            .lock()
            .map_or_else(|_| StreamCapture::default(), |mut guard| guard.finish());
        StreamPairCapture {
            stdout,
            stderr,
            stdout_drained,
            stderr_drained,
        }
    }
}

fn spawn_eof_drain(
    pipe: Option<impl Read + Send + 'static>,
    buffer: Arc<Mutex<BoundedStreamBuffer>>,
) -> (Option<JoinHandle<()>>, Option<Receiver<()>>) {
    let Some(mut pipe) = pipe else {
        return (None, None);
    };
    let (done_tx, done_rx) = mpsc::sync_channel(1);
    let handle = thread::spawn(move || {
        let _done = ThreadDone(done_tx);
        let mut chunk = [0_u8; DRAIN_CHUNK_BYTES];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) => break,
                Ok(count) => {
                    if let Ok(mut guard) = buffer.lock() {
                        guard.append(&chunk[..count]);
                    }
                }
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    });
    (Some(handle), Some(done_rx))
}

/// Pair of per-case write pipe descriptors handed to a resident worker via `SCM_RIGHTS`.
#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CasePipeWriters {
    stdout: std::os::unix::io::OwnedFd,
    stderr: std::os::unix::io::OwnedFd,
}

/// Per-case concurrent bounded capture bound to fresh OS pipes sent to a resident worker.
#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResidentCasePipes {
    pub(super) writers: CasePipeWriters,
    pub(super) drain: StreamPairDrain,
}

#[cfg(unix)]
impl ResidentCasePipes {
    /// Allocate two fresh `FD_CLOEXEC` pipes and start draining both read ends immediately.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if creating either pipe fails.
    pub(super) fn create(max_stdout_bytes: usize, max_stderr_bytes: usize) -> io::Result<Self> {
        let (out_read, out_write) = open_cloexec_pipe()?;
        let (err_read, err_write) = open_cloexec_pipe()?;
        let drain = StreamPairDrain::spawn(
            Some(std::fs::File::from(out_read)),
            Some(std::fs::File::from(err_read)),
            max_stdout_bytes,
            max_stderr_bytes,
        );
        Ok(Self {
            writers: CasePipeWriters {
                stdout: out_write,
                stderr: err_write,
            },
            drain,
        })
    }
}

/// Error returned when a resident worker's per-case pipe lifecycle cannot accept a new case.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum CasePipeError {
    /// Prior case has not been drained to EOF yet.
    Active,
    /// Prior case did not reach EOF cleanly (lingering writer/descendant); worker must be replaced.
    Unquiesced,
    /// Underlying pipe or socket operation failed.
    Io(String),
}

impl std::fmt::Display for CasePipeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Active => write!(f, "previous resident case pipes are still active"),
            Self::Unquiesced => write!(
                f,
                "resident worker has unquiesced writers from a previous case"
            ),
            Self::Io(msg) => write!(f, "resident case pipe error: {msg}"),
        }
    }
}

/// Tracks the single active per-case drain on a resident worker and enforces writer quiescence.
#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResidentCaseTracker {
    state: Mutex<TrackerState>,
}

#[cfg(unix)]
struct TrackerState {
    active: Option<StreamPairDrain>,
    tainted: bool,
}

#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
impl ResidentCaseTracker {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(TrackerState {
                active: None,
                tainted: false,
            }),
        }
    }

    /// Allocate a brand-new `(stdout, stderr)` pipe pair for the next case.
    ///
    /// Refuses reuse if a prior case is still active or failed to drain to kernel EOF.
    ///
    /// # Errors
    ///
    /// Returns [`CasePipeError`] if the worker is busy, tainted, or pipe creation fails.
    pub(super) fn begin_case(
        &self,
        max_stdout_bytes: usize,
        max_stderr_bytes: usize,
    ) -> Result<CasePipeWriters, CasePipeError> {
        let mut guard = self.state.lock().map_err(|_| CasePipeError::Unquiesced)?;
        if guard.tainted {
            return Err(CasePipeError::Unquiesced);
        }
        if guard.active.is_some() {
            return Err(CasePipeError::Active);
        }
        let pipes = ResidentCasePipes::create(max_stdout_bytes, max_stderr_bytes)
            .map_err(|error| CasePipeError::Io(error.to_string()))?;
        guard.active = Some(pipes.drain);
        Ok(pipes.writers)
    }

    /// Mark the worker unquiesced so no further case can be dispatched to it.
    pub(super) fn taint(&self) {
        if let Ok(mut guard) = self.state.lock() {
            guard.tainted = true;
        }
    }

    /// Drain the active case's pipes to kernel EOF up to `deadline`.
    ///
    /// If either stream fails to reach EOF before `deadline`, marks the tracker `tainted` so the
    /// supervisor kills and replaces the worker before starting another case.
    pub(super) fn finish_case(&self, deadline: Instant) -> Option<StreamPairCapture> {
        let drain = {
            let mut guard = self.state.lock().ok()?;
            guard.active.take()?
        };
        let captured = drain.finish(deadline);
        if !captured.is_clean_eof() {
            self.taint();
        }
        Some(captured)
    }

    /// True if any prior case failed to reach clean EOF or the tracker was tainted.
    pub(super) fn is_tainted(&self) -> bool {
        self.state.lock().map_or(true, |guard| guard.tainted)
    }

    /// Bound-join any still-active reader threads during shutdown.
    pub(super) fn join_bounded(&self, deadline: Instant) -> bool {
        let drain = self.state.lock().ok().and_then(|mut g| g.active.take());
        match drain {
            Some(drain) => drain.finish(deadline).is_clean_eof(),
            None => true,
        }
    }
}

/// Spawn a resident Unix child with an independent bidirectional `control` Unix socket.
///
/// The child receives the control socket descriptor via [`CONTROL_FD_ENV`] and receives a fresh
/// `(stdout, stderr)` pipe pair for every case via [`send_case_pipes`], keeping `control`,
/// `stdout`, and `stderr` fully independent and isolating delayed writers to their own pipe.
#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResidentChannels {
    pub(super) child: std::process::Child,
    pub(super) control: std::os::unix::net::UnixStream,
    pub(super) tracker: ResidentCaseTracker,
}

#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
impl ResidentChannels {
    /// Spawn `command` with an independent `control` socket and per-case pipe tracking.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if creating the control socket pair or spawning the child fails.
    pub(super) fn spawn(command: &mut std::process::Command) -> io::Result<Self> {
        Self::spawn_inner(command, None)
    }

    /// Spawn `command` with an independent `control` socket plus portable `setrlimit` controls.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if creating the control socket pair or spawning the child fails.
    pub(super) fn spawn_with_isolation(
        command: &mut std::process::Command,
        limits: &super::isolation::ResourceLimits,
        controls: &mut super::isolation::ControlReport,
    ) -> io::Result<Self> {
        Self::spawn_inner(command, Some((limits, controls)))
    }

    fn spawn_inner(
        command: &mut std::process::Command,
        isolation: Option<(
            &super::isolation::ResourceLimits,
            &mut super::isolation::ControlReport,
        )>,
    ) -> io::Result<Self> {
        use std::os::unix::io::AsRawFd;
        use std::os::unix::net::UnixStream;
        use std::os::unix::process::CommandExt;
        use std::process::Stdio;

        let (parent_control, child_control) = UnixStream::pair()?;
        let child_fd = child_control.as_raw_fd();
        if child_fd < 3 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "control socket descriptor unexpectedly collided with stdio",
            ));
        }

        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .env(CONTROL_FD_ENV, child_fd.to_string())
            .process_group(0);

        // SAFETY: `pre_exec` clears `FD_CLOEXEC` only on the dedicated `child_fd` via
        // async-signal-safe `fcntl` calls so no other child spawned in parallel inherits it.
        unsafe {
            command.pre_exec(move || {
                let flags = libc::fcntl(child_fd, libc::F_GETFD);
                if flags < 0 {
                    return Err(io::Error::last_os_error());
                }
                if libc::fcntl(child_fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC) != 0 {
                    return Err(io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let child = if let Some((limits, controls)) = isolation {
            let (child, failures) =
                super::isolation::spawn_with_controls(command, limits, controls)
                    .map_err(|error| io::Error::other(error.to_string()))?;
            super::isolation::apply_rlimit_report(limits, &failures, controls);
            child
        } else {
            command.spawn()?
        };
        // Drop the child endpoint immediately so crashes close the control socket cleanly.
        drop(child_control);

        Ok(Self {
            child,
            control: parent_control,
            tracker: ResidentCaseTracker::new(),
        })
    }
}

#[cfg(unix)]
fn open_cloexec_pipe() -> io::Result<(std::os::unix::io::OwnedFd, std::os::unix::io::OwnedFd)> {
    use std::os::unix::io::{FromRawFd, OwnedFd};
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` is a valid 2-element stack array.
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    for fd in fds {
        // SAFETY: `fd` was just created by `pipe`.
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } != 0 {
            let error = io::Error::last_os_error();
            // SAFETY: close both newly created descriptors before returning error.
            unsafe {
                let _c0 = libc::close(fds[0]);
                let _c1 = libc::close(fds[1]);
            }
            return Err(error);
        }
    }
    // SAFETY: ownership transfers exclusively to `OwnedFd`.
    Ok(unsafe { (OwnedFd::from_raw_fd(fds[0]), OwnedFd::from_raw_fd(fds[1])) })
}

#[cfg(unix)]
#[repr(C)]
union CmsgBuffer {
    _align: libc::cmsghdr,
    bytes: [u8; 64],
}

/// Transfer a case's `(stdout, stderr)` write pipe descriptors over a Unix control socket.
///
/// The `writers` value is consumed and dropped immediately after `sendmsg` returns so the parent
/// never retains a write end to the case's pipes.
///
/// # Errors
///
/// Returns an I/O error if `sendmsg` fails.
#[cfg(unix)]
pub(super) fn send_case_pipes(
    control_fd: std::os::unix::io::RawFd,
    writers: CasePipeWriters,
) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;

    let fds: [libc::c_int; 2] = [writers.stdout.as_raw_fd(), writers.stderr.as_raw_fd()];
    let mut tag = FD_TRANSFER_TAG;
    let mut iov = libc::iovec {
        iov_base: tag.as_mut_ptr().cast(),
        iov_len: tag.len(),
    };
    let data_bytes = std::mem::size_of_val(&fds);
    // SAFETY: `CMSG_SPACE` for 2 `c_int` descriptors (8 bytes) fits comfortably in 64 bytes
    // on both macOS and Linux.
    let space = unsafe { libc::CMSG_SPACE(data_bytes as _) as usize };
    assert!(space <= 64, "cmsghdr buffer too small for 2 RawFds");
    let mut cmsg_buf = CmsgBuffer { bytes: [0_u8; 64] };
    // SAFETY: zero-initialized `msghdr` populated with valid stack pointers for `sendmsg`.
    let mut msg: libc::msghdr = unsafe { std::mem::zeroed() };
    msg.msg_iov = &mut iov;
    msg.msg_iovlen = 1;
    msg.msg_control = unsafe { cmsg_buf.bytes.as_mut_ptr().cast() };
    msg.msg_controllen = space as _;

    // SAFETY: `msg_control` is aligned to `cmsghdr` and sized to `CMSG_SPACE(data_bytes)`.
    unsafe {
        let cmsg = libc::CMSG_FIRSTHDR(&msg);
        (*cmsg).cmsg_level = libc::SOL_SOCKET;
        (*cmsg).cmsg_type = libc::SCM_RIGHTS;
        (*cmsg).cmsg_len = libc::CMSG_LEN(data_bytes as _) as _;
        let data_ptr = libc::CMSG_DATA(cmsg);
        std::ptr::copy_nonoverlapping(fds.as_ptr().cast::<u8>(), data_ptr, data_bytes);
    }

    loop {
        // SAFETY: `control_fd` is a valid connected UnixStream owned by the caller.
        let rc = unsafe { libc::sendmsg(control_fd, &msg, 0) };
        if rc >= 0 {
            return Ok(());
        }
        let error = io::Error::last_os_error();
        if error.kind() != ErrorKind::Interrupted {
            return Err(error);
        }
    }
    // `writers` drops here, closing both parent write ends regardless of outcome.
}
