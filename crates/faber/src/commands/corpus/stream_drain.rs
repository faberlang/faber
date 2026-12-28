//! Concurrent bounded stdout/stderr draining and independent channel framing for corpus workers.
//!
//! Replaces post-return draining with background reader threads that consume both output pipes
//! continuously while programs execute, keeping kernel pipes clear even when output exceeds pipe
//! buffer capacity while capping captured memory per stream.
//!
//! ## Modes
//!
//! - [`StreamPairDrain`]: concurrent bounded capture for one-shot child pipes terminated by EOF
//!   (used by `isolation::run_isolated`).
//! - [`ResidentStreamPair`]: persistent concurrent bounded capture for long-lived resident workers
//!   keeping `stdout` and `stderr` open across multiple cases. Each case ends with a unique
//!   40-byte [`StreamBoundary`] emitted by the worker on both output pipes after flushing user
//!   output and before signaling completion on the independent control channel.
//! - [`ResidentChannels`]: Unix helper spawning a child with independent raw `stdout` (fd 1),
//!   raw `stderr` (fd 2), and a dedicated bidirectional `control` socket passed via
//!   `FABER_CONTROL_FD`.
//!
//! ## Overflow & Isolation Guarantees
//!
//! - Bytes beyond each stream's byte cap are drained and discarded immediately rather than held in
//!   memory; exact `discarded_bytes` and `truncated` flags surface explicit overflow diagnostics.
//! - If a resident case exits early, times out, or produces unexpected bytes after its boundary,
//!   the channel records closure or sets `tainted = true` so the caller replaces the worker instead
//!   of reusing it, preventing any data from reaching the next case.
//! - All background reads retry on `ErrorKind::Interrupted` (`EINTR`), and joins are bounded by a
//!   caller deadline so descendants holding inherited pipes open cannot hang cleanup.

#[cfg(test)]
#[path = "stream_drain_backend_test.rs"]
mod stream_drain_backend_test;
#[cfg(test)]
#[path = "stream_drain_test.rs"]
mod stream_drain_test;

use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::io::{self, ErrorKind, Read};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

/// Read chunk size used by concurrent pipe drain threads.
pub(super) const DRAIN_CHUNK_BYTES: usize = 16_384;
/// Fixed 8-byte prefix identifying a per-case resident stream boundary marker.
pub(super) const BOUNDARY_MAGIC: [u8; 8] = *b"\x1eFBREND\x00";
/// Total serialized byte length of a [`StreamBoundary`] marker.
pub(super) const BOUNDARY_LEN: usize = 40;
/// Environment variable naming the dedicated control socket FD in spawned resident workers.
#[cfg(unix)]
pub(super) const CONTROL_FD_ENV: &str = "FABER_CONTROL_FD";

static BOUNDARY_SEQ: AtomicU64 = AtomicU64::new(1);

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
    /// True when the stdout reader reached clean EOF before the join deadline.
    pub(super) stdout_drained: bool,
    /// True when the stderr reader reached clean EOF before the join deadline.
    pub(super) stderr_drained: bool,
}

#[cfg_attr(not(test), allow(dead_code))]
impl StreamPairCapture {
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

/// Concurrent bounded drainer for independent one-shot `stdout` and `stderr` pipes.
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

    /// Wait up to `deadline` for both reader threads to finish draining, then return snapshots.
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

/// Unique 40-byte per-case marker delimiting resident worker output on raw `stdout`/`stderr` pipes.
///
/// Format: `BOUNDARY_MAGIC` (8) + `report_index` LE u64 (8) + `attempt` LE u64 (8) +
/// random `nonce` (16).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct StreamBoundary {
    bytes: [u8; BOUNDARY_LEN],
}

#[cfg_attr(not(test), allow(dead_code))]
impl StreamBoundary {
    /// Generate a fresh boundary marker carrying a 128-bit unpredictable nonce.
    pub(super) fn new(report_index: usize, attempt: u64) -> Self {
        let nonce = generate_nonce();
        let mut bytes = [0_u8; BOUNDARY_LEN];
        bytes[..8].copy_from_slice(&BOUNDARY_MAGIC);
        bytes[8..16].copy_from_slice(&(report_index as u64).to_le_bytes());
        bytes[16..24].copy_from_slice(&attempt.to_le_bytes());
        bytes[24..40].copy_from_slice(&nonce);
        Self { bytes }
    }

    /// Reconstruct a boundary marker from its exact 40-byte wire representation.
    #[cfg(test)]
    pub(super) fn from_bytes(bytes: [u8; BOUNDARY_LEN]) -> Self {
        Self { bytes }
    }

    /// Raw 40-byte marker written by the worker after flushing a case's output stream.
    pub(super) fn as_bytes(&self) -> &[u8; BOUNDARY_LEN] {
        &self.bytes
    }
}

fn generate_nonce() -> [u8; 16] {
    #[cfg(unix)]
    {
        if let Ok(mut file) = std::fs::File::open("/dev/urandom") {
            let mut nonce = [0_u8; 16];
            if file.read_exact(&mut nonce).is_ok() {
                return nonce;
            }
        }
    }
    let seq = BOUNDARY_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_nanos());
    let mut h1 = RandomState::new().build_hasher();
    h1.write_u64(seq);
    h1.write_u32(std::process::id());
    h1.write_u128(nanos);
    let mut h2 = RandomState::new().build_hasher();
    h2.write_u128(nanos);
    h2.write_u64(seq.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    let mut nonce = [0_u8; 16];
    nonce[..8].copy_from_slice(&h1.finish().to_le_bytes());
    nonce[8..16].copy_from_slice(&h2.finish().to_le_bytes());
    nonce
}

/// Error returned when a resident stream channel cannot accept a new case.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum StreamChannelError {
    /// A previous case has not yet been finished on this channel.
    Busy,
    /// Unexpected bytes arrived after a case boundary or a case timed out; worker must be replaced.
    Tainted,
    /// Underlying pipe reached EOF or failed with a read error; worker must be replaced.
    Closed(Option<String>),
    /// Internal mutex poisoning.
    LockPoisoned,
}

impl std::fmt::Display for StreamChannelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy => write!(f, "resident stream channel already has an active case"),
            Self::Tainted => write!(
                f,
                "resident stream channel tainted by stray output or timeout"
            ),
            Self::Closed(None) => write!(f, "resident stream channel closed"),
            Self::Closed(Some(err)) => write!(f, "resident stream channel error: {err}"),
            Self::LockPoisoned => write!(f, "resident stream lock poisoned"),
        }
    }
}

/// Outcome of draining one resident case on a single stream channel.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum CaseDrainResult {
    /// Boundary marker was observed and all case bytes before it were drained.
    /// When `tainted` is true, extra bytes arrived after the boundary and the worker must be
    /// replaced before running another case.
    Completed {
        capture: StreamCapture,
        tainted: bool,
    },
    /// Pipe closed or errored before the boundary arrived (early exit or crash).
    Closed {
        capture: StreamCapture,
        error: Option<String>,
    },
    /// Deadline elapsed before the boundary arrived; worker must be killed and replaced.
    TimedOut { capture: StreamCapture },
}

#[cfg_attr(not(test), allow(dead_code))]
impl CaseDrainResult {
    /// Captured bytes (full on completion, partial on early exit or timeout).
    pub(super) fn capture(&self) -> &StreamCapture {
        match self {
            Self::Completed { capture, .. }
            | Self::Closed { capture, .. }
            | Self::TimedOut { capture } => capture,
        }
    }

    /// True only when the stream reached its boundary cleanly with no post-boundary pollution.
    pub(super) fn is_clean_for_reuse(&self) -> bool {
        matches!(self, Self::Completed { tainted: false, .. })
    }
}

enum ResidentMode {
    Idle,
    Active {
        boundary: [u8; BOUNDARY_LEN],
        tail: Vec<u8>,
        buffer: BoundedStreamBuffer,
    },
}

struct ResidentStreamState {
    mode: ResidentMode,
    completed: Option<StreamCapture>,
    closed_capture: Option<StreamCapture>,
    eof: bool,
    read_error: Option<String>,
    tainted: bool,
}

/// Continuously drained persistent stream channel for one resident worker pipe (`stdout` or
/// `stderr`).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct BoundedResidentStream {
    inner: Arc<(Mutex<ResidentStreamState>, Condvar)>,
    reader: Mutex<(Option<JoinHandle<()>>, Option<Receiver<()>>)>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl BoundedResidentStream {
    /// Spawn a background reader thread immediately so the pipe is drained continuously.
    pub(super) fn spawn(pipe: impl Read + Send + 'static) -> Self {
        let state = ResidentStreamState {
            mode: ResidentMode::Idle,
            completed: None,
            closed_capture: None,
            eof: false,
            read_error: None,
            tainted: false,
        };
        let inner = Arc::new((Mutex::new(state), Condvar::new()));
        let reader_inner = Arc::clone(&inner);
        let (done_tx, done_rx) = mpsc::sync_channel(1);
        let reader_thread = thread::spawn(move || {
            let _done = ThreadDone(done_tx);
            run_resident_reader(pipe, reader_inner);
        });
        Self {
            inner,
            reader: Mutex::new((Some(reader_thread), Some(done_rx))),
        }
    }

    /// Register the expected boundary and byte cap for the next case before submitting work.
    ///
    /// # Errors
    ///
    /// Returns [`StreamChannelError`] when the channel is still busy, tainted, or closed.
    pub(super) fn begin_case(
        &self,
        boundary: StreamBoundary,
        limit_bytes: usize,
    ) -> Result<(), StreamChannelError> {
        let (lock, _cvar) = &*self.inner;
        let mut guard = lock.lock().map_err(|_| StreamChannelError::LockPoisoned)?;
        if guard.tainted {
            return Err(StreamChannelError::Tainted);
        }
        if guard.eof || guard.read_error.is_some() {
            return Err(StreamChannelError::Closed(guard.read_error.clone()));
        }
        if !matches!(guard.mode, ResidentMode::Idle) {
            return Err(StreamChannelError::Busy);
        }
        guard.completed = None;
        guard.closed_capture = None;
        guard.mode = ResidentMode::Active {
            boundary: boundary.bytes,
            tail: Vec::new(),
            buffer: BoundedStreamBuffer::new(limit_bytes),
        };
        Ok(())
    }

    fn abort_case(&self) {
        if let Ok(mut guard) = self.inner.0.lock() {
            guard.mode = ResidentMode::Idle;
            guard.completed = None;
        }
    }

    /// Wait up to `deadline` for the active case's boundary marker (or EOF/error) to be drained.
    pub(super) fn finish_case(&self, deadline: Instant) -> CaseDrainResult {
        let (lock, cvar) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return CaseDrainResult::Closed {
                capture: StreamCapture::default(),
                error: Some("resident stream lock poisoned".to_owned()),
            };
        };
        loop {
            if let Some(capture) = guard.completed.take() {
                return CaseDrainResult::Completed {
                    capture,
                    tainted: guard.tainted,
                };
            }
            if guard.eof || guard.read_error.is_some() {
                let capture = guard
                    .closed_capture
                    .take()
                    .unwrap_or_else(|| take_active_with_tail(&mut guard.mode));
                let error = guard.read_error.clone();
                return CaseDrainResult::Closed { capture, error };
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                guard.tainted = true;
                let capture = take_active_with_tail(&mut guard.mode);
                return CaseDrainResult::TimedOut { capture };
            }
            let Ok((next_guard, wait_result)) = cvar.wait_timeout(guard, remaining) else {
                return CaseDrainResult::Closed {
                    capture: StreamCapture::default(),
                    error: Some("resident stream lock poisoned".to_owned()),
                };
            };
            guard = next_guard;
            if wait_result.timed_out() {
                if let Some(capture) = guard.completed.take() {
                    return CaseDrainResult::Completed {
                        capture,
                        tainted: guard.tainted,
                    };
                }
                if guard.eof || guard.read_error.is_some() {
                    let capture = guard
                        .closed_capture
                        .take()
                        .unwrap_or_else(|| take_active_with_tail(&mut guard.mode));
                    let error = guard.read_error.clone();
                    return CaseDrainResult::Closed { capture, error };
                }
                guard.tainted = true;
                let capture = take_active_with_tail(&mut guard.mode);
                return CaseDrainResult::TimedOut { capture };
            }
        }
    }

    /// True if stray bytes, a timeout, or an unrecovered error prevent reusing this channel.
    pub(super) fn is_tainted(&self) -> bool {
        self.inner.0.lock().map_or(true, |guard| guard.tainted)
    }

    /// Join the background reader thread until `deadline`, detaching if still blocked past grace.
    pub(super) fn join_bounded(&self, deadline: Instant) -> bool {
        let (handle, done) = match self.reader.lock() {
            Ok(mut guard) => (guard.0.take(), guard.1.take()),
            Err(_) => return false,
        };
        join_bounded(handle, done, deadline)
    }
}

fn take_active_with_tail(mode: &mut ResidentMode) -> StreamCapture {
    match std::mem::replace(mode, ResidentMode::Idle) {
        ResidentMode::Active {
            tail, mut buffer, ..
        } => {
            buffer.append(&tail);
            buffer.finish()
        }
        ResidentMode::Idle => StreamCapture::default(),
    }
}

fn run_resident_reader(
    mut pipe: impl Read + Send + 'static,
    inner: Arc<(Mutex<ResidentStreamState>, Condvar)>,
) {
    let mut chunk = [0_u8; DRAIN_CHUNK_BYTES];
    let (lock, cvar) = &*inner;
    loop {
        match pipe.read(&mut chunk) {
            Ok(0) => {
                if let Ok(mut guard) = lock.lock() {
                    if let ResidentMode::Active {
                        tail, mut buffer, ..
                    } = std::mem::replace(&mut guard.mode, ResidentMode::Idle)
                    {
                        buffer.append(&tail);
                        guard.closed_capture.get_or_insert_with(|| buffer.finish());
                    }
                    guard.eof = true;
                    cvar.notify_all();
                }
                return;
            }
            Ok(count) => {
                let data = &chunk[..count];
                if let Ok(mut guard) = lock.lock() {
                    process_resident_chunk(&mut guard, data, cvar);
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => {
                if let Ok(mut guard) = lock.lock() {
                    if let ResidentMode::Active {
                        tail, mut buffer, ..
                    } = std::mem::replace(&mut guard.mode, ResidentMode::Idle)
                    {
                        buffer.append(&tail);
                        guard.closed_capture.get_or_insert_with(|| buffer.finish());
                    }
                    guard.read_error = Some(error.to_string());
                    guard.tainted = true;
                    cvar.notify_all();
                }
                return;
            }
        }
    }
}

fn process_resident_chunk(guard: &mut ResidentStreamState, data: &[u8], cvar: &Condvar) {
    match &mut guard.mode {
        ResidentMode::Idle => {
            if !data.is_empty() {
                // Drain and discard stray post-boundary bytes and taint the channel so the caller
                // replaces the worker before running the next case.
                guard.tainted = true;
                cvar.notify_all();
            }
        }
        ResidentMode::Active {
            boundary,
            tail,
            buffer,
        } => {
            let mut combined = Vec::with_capacity(tail.len() + data.len());
            combined.extend_from_slice(tail);
            combined.extend_from_slice(data);
            if let Some(pos) = find_subsequence(&combined, boundary) {
                buffer.append(&combined[..pos]);
                let after = pos + boundary.len();
                if after < combined.len() {
                    guard.tainted = true;
                }
                let finished = buffer.finish();
                guard.mode = ResidentMode::Idle;
                guard.completed = Some(finished);
                cvar.notify_all();
            } else {
                let keep = longest_boundary_prefix_suffix(&combined, boundary);
                let flush_len = combined.len() - keep;
                buffer.append(&combined[..flush_len]);
                tail.clear();
                tail.extend_from_slice(&combined[flush_len..]);
            }
        }
    }
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    let first = needle[0];
    let last_start = haystack.len() - needle.len();
    let mut i = 0;
    while i <= last_start {
        if haystack[i] == first && &haystack[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn longest_boundary_prefix_suffix(data: &[u8], needle: &[u8]) -> usize {
    let max_len = data.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_len).rev() {
        if data[data.len() - len..] == needle[..len] {
            return len;
        }
    }
    0
}

/// Independent `stdout` and `stderr` persistent resident drain pair.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResidentStreamPair {
    stdout: BoundedResidentStream,
    stderr: BoundedResidentStream,
}

/// Paired per-case completion results for a resident worker's `stdout` and `stderr` channels.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResidentCaseStreams {
    pub(super) stdout: CaseDrainResult,
    pub(super) stderr: CaseDrainResult,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ResidentCaseStreams {
    /// True only when both streams reached their case boundaries cleanly without stray output.
    pub(super) fn is_clean_for_reuse(&self) -> bool {
        self.stdout.is_clean_for_reuse() && self.stderr.is_clean_for_reuse()
    }

    /// Explicit human-readable overflow messages for any stream that exceeded its capture cap.
    pub(super) fn overflow_reports(&self) -> Vec<String> {
        let mut reports = Vec::new();
        if let Some(msg) = self.stdout.capture().describe_overflow("stdout") {
            reports.push(msg);
        }
        if let Some(msg) = self.stderr.capture().describe_overflow("stderr") {
            reports.push(msg);
        }
        reports
    }
}

#[cfg_attr(not(test), allow(dead_code))]
impl ResidentStreamPair {
    /// Start draining independent `stdout` and `stderr` pipes immediately.
    pub(super) fn spawn(
        stdout: impl Read + Send + 'static,
        stderr: impl Read + Send + 'static,
    ) -> Self {
        Self {
            stdout: BoundedResidentStream::spawn(stdout),
            stderr: BoundedResidentStream::spawn(stderr),
        }
    }

    /// Begin a new case on both streams with independent caps and matching boundaries.
    ///
    /// Must be called before dispatching the case over the independent control channel so both
    /// background readers are ready before the worker writes any output for the new case.
    ///
    /// # Errors
    ///
    /// Returns [`StreamChannelError`] if either channel cannot accept a new case.
    pub(super) fn begin_case(
        &self,
        boundary: StreamBoundary,
        max_stdout_bytes: usize,
        max_stderr_bytes: usize,
    ) -> Result<(), StreamChannelError> {
        self.stdout.begin_case(boundary, max_stdout_bytes)?;
        if let Err(error) = self.stderr.begin_case(boundary, max_stderr_bytes) {
            self.stdout.abort_case();
            return Err(error);
        }
        Ok(())
    }

    /// Wait up to a shared `deadline` for both streams to drain through the case boundary.
    pub(super) fn finish_case(&self, deadline: Instant) -> ResidentCaseStreams {
        let stdout = self.stdout.finish_case(deadline);
        let stderr = self.stderr.finish_case(deadline);
        ResidentCaseStreams { stdout, stderr }
    }

    /// True if either stream channel is tainted and the worker must be replaced.
    pub(super) fn is_tainted(&self) -> bool {
        self.stdout.is_tainted() || self.stderr.is_tainted()
    }

    /// Join both background reader threads until a shared `deadline`.
    pub(super) fn join_bounded(&self, deadline: Instant) -> (bool, bool) {
        let out_joined = self.stdout.join_bounded(deadline);
        let err_joined = self.stderr.join_bounded(deadline);
        (out_joined, err_joined)
    }
}

/// Spawn a resident Unix child with independent `control`, raw `stdout`, and raw `stderr` pipes.
///
/// The child receives a dedicated bidirectional Unix socket descriptor named by [`CONTROL_FD_ENV`]
/// so arbitrary program output on fd 1 (`stdout`) and fd 2 (`stderr`) never shares or corrupts
/// the control channel.
#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResidentChannels {
    pub(super) child: std::process::Child,
    pub(super) control: std::os::unix::net::UnixStream,
    pub(super) streams: ResidentStreamPair,
}

#[cfg(unix)]
#[cfg_attr(not(test), allow(dead_code))]
impl ResidentChannels {
    /// Spawn `command` with independent `control` socket and concurrently drained `stdout`/`stderr`.
    ///
    /// # Errors
    ///
    /// Returns an I/O error if creating the control socket pair or spawning the child fails.
    pub(super) fn spawn(command: &mut std::process::Command) -> io::Result<Self> {
        Self::spawn_inner(command, None)
    }

    /// Spawn `command` with independent channels plus portable `setrlimit` isolation controls.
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
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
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

        let mut child = if let Some((limits, controls)) = isolation {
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

        let Some(stdout) = child.stdout.take() else {
            super::isolation::kill_process_group(child.id());
            drop(child.wait());
            return Err(io::Error::other("resident child missing stdout pipe"));
        };
        let Some(stderr) = child.stderr.take() else {
            super::isolation::kill_process_group(child.id());
            drop(child.wait());
            return Err(io::Error::other("resident child missing stderr pipe"));
        };
        let streams = ResidentStreamPair::spawn(stdout, stderr);
        Ok(Self {
            child,
            control: parent_control,
            streams,
        })
    }
}
