//! Cross-platform bounded-pool supervisor for resident corpus execution workers.
//!
//! Enforces one active program per worker process, bounded pending work, and a bounded
//! out-of-order completion window so memory stays `O(max_window)` regardless of suite size.
//! A worker slot receives a new job only after releasing its previous result (either atomically
//! with `released = true` or via a follow-up `Released` message). Every event carries a
//! monotonic `worker_generation` alongside `(report_index, case_id, target, attempt)`, so late
//! replies from replaced workers are fenced off and counted without overwriting terminal results.
//!
//! Completions are processed as they arrive (freeing healthy workers and replacing failed ones
//! immediately) while terminal results are delivered to the caller in strict `0, 1, 2, ...`
//! `report_index` order.
//!
//! ## Platform & Fork Safety
//!
//! The core supervisor loop and IPC framing rely only on `std` and work identically on Linux and
//! macOS (with a `taskkill` fallback on non-Unix hosts). Unix-only process-group creation and
//! signaling are isolated behind `#[cfg(unix)]`; macOS-only fast paths (such as in-memory Mach-O
//! loading, `proc_pidinfo`, or Objective-C autorelease pools) stay out of this core and must be
//! gated behind `#[cfg(target_os = "macos")]` if introduced later.
//!
//! Because comptime evaluation forks, resident compilation workers that may evaluate comptime
//! must use [`WorkerConcurrencyMode::SingleThreadedForkSafe`] (enforcing `max_workers == 1`) or
//! stay isolated from multithreaded worker pools.
//!
//! ## Extension Seams
//!
//! - Streaming concurrent bounded stdout/stderr draining plugs into [`StreamPolicy`] and
//!   [`CapturedStreams`] behind the resident worker backend.
//! - Per-`(case, target, attempt)` temp isolation and resource limits plug into
//!   [`JobSpec::workspace_dir`] and [`WorkerBackend`] lifecycle hooks (`submit` / `terminate`).
//! - Multi-target orchestration integrates via [`JobSpec::from_manifest`] using stable
//!   `manifest::ManifestCase` identities without modifying the existing `faber corpus` command.
//! - Cost-history scheduling plugs into [`DispatchPolicy`] via
//!   [`ResidentSupervisor::run_with_policy`].

#[cfg(test)]
#[path = "supervisor_test.rs"]
mod supervisor_test;

use super::isolation::{self, ControlReport, JobKey, JobWorkspace, ResourceLimits, RunOutcome};
use super::manifest::{ManifestCase, TargetContract};
use super::stream_drain::{
    BoundedStreamBuffer, DRAIN_CHUNK_BYTES, ThreadDone, format_overflow, join_bounded,
};
#[cfg(unix)]
use super::stream_drain::{CasePipeWriters, ResidentCaseTracker, send_case_pipes};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, SyncSender, TrySendError};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

#[path = "supervisor_session.rs"]
mod session_cleanup;

pub(super) fn isolated_sessions_available() -> bool {
    session_cleanup::available()
}

/// Fixed 4-byte frame magic identifying resident worker control frames.
pub(super) const FRAME_MAGIC: [u8; 4] = *b"FWR1";
/// Wire protocol version exchanged in every control request and response.
pub(super) const PROTOCOL_VERSION: u32 = 1;
/// Default cap for a single control frame payload (16 MiB).
pub(super) const DEFAULT_MAX_FRAME_BYTES: usize = 16 * 1024 * 1024;
/// Default cap for captured stdout bytes per job (4 MiB).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_STDOUT_BYTES: usize = 4 * 1024 * 1024;
/// Default cap for captured stderr bytes per job (4 MiB).
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_STDERR_BYTES: usize = 4 * 1024 * 1024;
/// Default grace window for a worker to release a completed job before replacement.
pub(super) const DEFAULT_RELEASE_TIMEOUT: Duration = Duration::from_secs(5);
/// Default cap on queued asynchronous events per worker slot.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) const DEFAULT_MAX_EVENTS_PER_SLOT: usize = 4;
/// Default consecutive spawn failures tolerated on a slot before failing the pool.
pub(super) const DEFAULT_MAX_CONSECUTIVE_SPAWN_FAILURES: usize = 3;
/// Maximum poll sleep inside the supervisor event loop.
const MAX_POLL_WAIT: Duration = Duration::from_millis(50);
/// Bounded wait when reaping a worker whose control pipe already hit EOF.
const EOF_REAP_GRACE: Duration = Duration::from_millis(250);
/// Bounded wait when draining per-case resident pipes to kernel EOF after control completion.
const STREAM_DRAIN_GRACE: Duration = Duration::from_millis(500);
/// Poll interval inside bounded child reaping.
const REAP_POLL_INTERVAL: Duration = Duration::from_millis(5);

/// Controls whether the supervised pool may run multiple concurrent worker processes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum WorkerConcurrencyMode {
    /// Worker may fork internally (e.g., comptime evaluation); enforces `max_workers == 1`.
    SingleThreadedForkSafe,
    /// Workers execute isolated programs without forking shared multithreaded runtime state.
    MultiProcessIsolated,
}

/// Byte caps for captured worker output streams (extension seam for concurrent streaming drain).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct StreamPolicy {
    pub(super) max_stdout_bytes: usize,
    pub(super) max_stderr_bytes: usize,
}

impl Default for StreamPolicy {
    fn default() -> Self {
        Self {
            max_stdout_bytes: DEFAULT_MAX_STDOUT_BYTES,
            max_stderr_bytes: DEFAULT_MAX_STDERR_BYTES,
        }
    }
}

/// Bounded pool, window, and protocol limits for [`ResidentSupervisor`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct SupervisorConfig {
    pub(super) max_workers: usize,
    pub(super) max_pending: usize,
    pub(super) max_window: usize,
    pub(super) concurrency: WorkerConcurrencyMode,
    pub(super) release_timeout: Duration,
    pub(super) max_frame_bytes: usize,
    pub(super) max_events_per_slot: usize,
    pub(super) streams: StreamPolicy,
    pub(super) max_consecutive_spawn_failures: usize,
}

#[cfg_attr(not(test), allow(dead_code))]
impl SupervisorConfig {
    /// Default configuration for isolated multi-process execution workers.
    pub(super) fn isolated(max_workers: usize) -> Self {
        let workers = max_workers.max(1);
        Self {
            max_workers: workers,
            max_pending: workers.saturating_mul(2),
            max_window: workers.saturating_mul(4),
            concurrency: WorkerConcurrencyMode::MultiProcessIsolated,
            release_timeout: DEFAULT_RELEASE_TIMEOUT,
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            max_events_per_slot: DEFAULT_MAX_EVENTS_PER_SLOT,
            streams: StreamPolicy::default(),
            max_consecutive_spawn_failures: DEFAULT_MAX_CONSECUTIVE_SPAWN_FAILURES,
        }
    }

    /// Default single-worker configuration safe for workers that fork (e.g., comptime evaluation).
    pub(super) fn single_threaded_fork_safe() -> Self {
        Self {
            max_workers: 1,
            max_pending: 2,
            max_window: 4,
            concurrency: WorkerConcurrencyMode::SingleThreadedForkSafe,
            release_timeout: DEFAULT_RELEASE_TIMEOUT,
            max_frame_bytes: DEFAULT_MAX_FRAME_BYTES,
            max_events_per_slot: DEFAULT_MAX_EVENTS_PER_SLOT,
            streams: StreamPolicy::default(),
            max_consecutive_spawn_failures: DEFAULT_MAX_CONSECUTIVE_SPAWN_FAILURES,
        }
    }

    /// Validate pool bounds and fork-safety invariants.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError::InvalidConfig`] when any bound is zero or when
    /// [`WorkerConcurrencyMode::SingleThreadedForkSafe`] is paired with `max_workers > 1`.
    pub(super) fn validate(&self) -> Result<(), SupervisorError> {
        if self.max_workers == 0 {
            return Err(SupervisorError::InvalidConfig(
                "max_workers must be at least 1".to_owned(),
            ));
        }
        if matches!(
            self.concurrency,
            WorkerConcurrencyMode::SingleThreadedForkSafe
        ) && self.max_workers > 1
        {
            return Err(SupervisorError::InvalidConfig(
                "SingleThreadedForkSafe mode requires max_workers == 1".to_owned(),
            ));
        }
        if self.max_pending == 0 {
            return Err(SupervisorError::InvalidConfig(
                "max_pending must be at least 1".to_owned(),
            ));
        }
        if self.max_window == 0 {
            return Err(SupervisorError::InvalidConfig(
                "max_window must be at least 1".to_owned(),
            ));
        }
        if self.release_timeout.is_zero() {
            return Err(SupervisorError::InvalidConfig(
                "release_timeout must be greater than zero".to_owned(),
            ));
        }
        if self.max_frame_bytes == 0 {
            return Err(SupervisorError::InvalidConfig(
                "max_frame_bytes must be greater than zero".to_owned(),
            ));
        }
        if self.max_events_per_slot == 0 {
            return Err(SupervisorError::InvalidConfig(
                "max_events_per_slot must be at least 1".to_owned(),
            ));
        }
        if self.max_consecutive_spawn_failures == 0 {
            return Err(SupervisorError::InvalidConfig(
                "max_consecutive_spawn_failures must be at least 1".to_owned(),
            ));
        }
        Ok(())
    }
}

/// Unique identity binding one job attempt to one worker generation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct JobIdentity {
    pub(super) report_index: usize,
    pub(super) case_id: String,
    pub(super) target: String,
    pub(super) attempt: u64,
    pub(super) worker_generation: u64,
}

/// One queued execution job submitted to [`ResidentSupervisor`].
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct JobSpec<P> {
    pub(super) report_index: usize,
    pub(super) case_id: String,
    pub(super) target: String,
    pub(super) attempt: u64,
    pub(super) fingerprint: Option<String>,
    pub(super) timeout: Duration,
    /// Optional per-job workspace path seam for isolated temp files and resource controls.
    pub(super) workspace_dir: Option<PathBuf>,
    pub(super) payload: P,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<P> JobSpec<P> {
    /// Construct a job envelope from a production manifest entry and resolved target contract.
    pub(super) fn from_manifest(
        report_index: usize,
        case: &ManifestCase,
        contract: &TargetContract,
        attempt: u64,
        payload: P,
    ) -> Self {
        Self {
            report_index,
            case_id: case.id.clone(),
            target: contract.target.clone(),
            attempt,
            fingerprint: case.fingerprint.clone(),
            timeout: contract.run_timeout,
            workspace_dir: None,
            payload,
        }
    }
}

/// Captured stdout/stderr streams for one completed job.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct CapturedStreams {
    pub(super) stdout: Vec<u8>,
    pub(super) stderr: Vec<u8>,
    pub(super) stdout_truncated: bool,
    pub(super) stderr_truncated: bool,
    pub(super) stdout_discarded_bytes: u64,
    pub(super) stderr_discarded_bytes: u64,
}

#[cfg_attr(not(test), allow(dead_code))]
impl CapturedStreams {
    /// Human-readable overflow diagnostics for any stream that exceeded its capture limit.
    pub(super) fn overflow_reports(&self, policy: StreamPolicy) -> Vec<String> {
        let mut reports = Vec::new();
        if let Some(msg) = format_overflow(
            "stdout",
            self.stdout.len(),
            self.stdout_discarded_bytes,
            self.stdout_truncated,
            policy.max_stdout_bytes,
        ) {
            reports.push(msg);
        }
        if let Some(msg) = format_overflow(
            "stderr",
            self.stderr.len(),
            self.stderr_discarded_bytes,
            self.stderr_truncated,
            policy.max_stderr_bytes,
        ) {
            reports.push(msg);
        }
        reports
    }
}

/// Successful protocol-level completion returned by a worker for one job.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct WorkerOutcome {
    pub(super) exit_code: i32,
    pub(super) streams: CapturedStreams,
}

/// Phase in which a worker deadline elapsed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum TimeoutPhase {
    Execution,
    Release,
}

/// Failure classification recorded when a worker cannot produce a valid completion.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum WorkerFailure {
    /// Worker process exited abnormally, trapped via signal, or closed its control pipe early.
    Trap {
        exit_code: Option<i32>,
        signal: Option<i32>,
        detail: String,
    },
    /// Active job exceeded its execution deadline.
    Timeout {
        phase: TimeoutPhase,
        limit: Duration,
        elapsed: Duration,
    },
    /// Worker returned a corrupt, oversized, unknown-field, or mismatched-identity frame.
    MalformedResponse { detail: String },
    /// Supervisor could not submit a job because launching a worker failed.
    SpawnFailed { detail: String },
}

/// Exactly-once terminal status assigned to one job.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum TerminalStatus {
    Completed(WorkerOutcome),
    Failed(WorkerFailure),
}

/// Ordered terminal result delivered to the caller once per `report_index`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct TerminalResult {
    pub(super) report_index: usize,
    pub(super) case_id: String,
    pub(super) target: String,
    pub(super) attempt: u64,
    pub(super) worker_generation: u64,
    pub(super) fingerprint: Option<String>,
    pub(super) elapsed: Duration,
    pub(super) status: TerminalStatus,
}

/// Counters captured across a supervisor run for verification and scheduling diagnostics.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct SupervisorStats {
    pub(super) emitted: usize,
    pub(super) completed: usize,
    pub(super) traps: usize,
    pub(super) timeouts: usize,
    pub(super) release_timeouts: usize,
    pub(super) malformed_responses: usize,
    pub(super) late_replies_ignored: usize,
    pub(super) releases_confirmed: usize,
    pub(super) workers_spawned: u64,
    pub(super) workers_replaced: u64,
    pub(super) worker_losses: u64,
    pub(super) peak_pending: usize,
    pub(super) peak_active: usize,
    pub(super) peak_completed_buffered: usize,
    pub(super) peak_in_window: usize,
    pub(super) peak_event_queue: usize,
}

/// Supervisor-level configuration, input-ordering, or fatal backend errors.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum SupervisorError {
    InvalidConfig(String),
    InvalidReportIndex { expected: usize, got: usize },
    SpawnExhausted { slot: usize, detail: String },
    EventChannelDisconnected,
}

impl fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(msg) => write!(f, "invalid supervisor config: {msg}"),
            Self::InvalidReportIndex { expected, got } => {
                write!(f, "expected report_index {expected}, got {got}")
            }
            Self::SpawnExhausted { slot, detail } => {
                write!(f, "worker slot {slot} exhausted spawn retries: {detail}")
            }
            Self::EventChannelDisconnected => {
                write!(f, "worker event channel disconnected unexpectedly")
            }
        }
    }
}

/// Wire request written from the supervisor to a resident worker process.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum ControlRequest {
    Run {
        protocol_version: u32,
        report_index: usize,
        case_id: String,
        target: String,
        attempt: u64,
        worker_generation: u64,
        timeout_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        workspace_dir: Option<PathBuf>,
        payload: Vec<u8>,
    },
    Shutdown {
        protocol_version: u32,
    },
}

/// Wire response read from a resident worker process.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum ControlResponse {
    Completed {
        protocol_version: u32,
        report_index: usize,
        case_id: String,
        target: String,
        attempt: u64,
        worker_generation: u64,
        exit_code: i32,
        stdout: Vec<u8>,
        stderr: Vec<u8>,
        stdout_truncated: bool,
        stderr_truncated: bool,
        released: bool,
    },
    Released {
        protocol_version: u32,
        report_index: usize,
        case_id: String,
        target: String,
        attempt: u64,
        worker_generation: u64,
    },
}

/// Errors emitted when framing or parsing worker control messages.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum FrameError {
    InvalidMagic([u8; 4]),
    FrameTooLarge { len: usize, limit: usize },
    Truncated,
    InvalidJson(String),
    Io(String),
    UnsupportedProtocolVersion { expected: u32, got: u32 },
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic(magic) => write!(f, "invalid frame magic: {magic:?}"),
            Self::FrameTooLarge { len, limit } => {
                write!(f, "frame length {len} exceeds limit {limit}")
            }
            Self::Truncated => write!(f, "truncated control frame"),
            Self::InvalidJson(msg) => write!(f, "invalid control JSON: {msg}"),
            Self::Io(msg) => write!(f, "control I/O error: {msg}"),
            Self::UnsupportedProtocolVersion { expected, got } => {
                write!(
                    f,
                    "unsupported protocol version {got} (expected {expected})"
                )
            }
        }
    }
}

/// Encode one serializable control message with the `FWR1` header and length cap.
///
/// # Errors
///
/// Returns [`FrameError::FrameTooLarge`] or [`FrameError::InvalidJson`] if encoding fails or
/// exceeds `max_frame_bytes`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn encode_frame<T: Serialize>(
    message: &T,
    max_frame_bytes: usize,
) -> Result<Vec<u8>, FrameError> {
    let payload =
        serde_json::to_vec(message).map_err(|error| FrameError::InvalidJson(error.to_string()))?;
    if payload.len() > max_frame_bytes {
        return Err(FrameError::FrameTooLarge {
            len: payload.len(),
            limit: max_frame_bytes,
        });
    }
    let len_u32 = u32::try_from(payload.len()).map_err(|_| FrameError::FrameTooLarge {
        len: payload.len(),
        limit: max_frame_bytes,
    })?;
    let mut frame = Vec::with_capacity(8 + payload.len());
    frame.extend_from_slice(&FRAME_MAGIC);
    frame.extend_from_slice(&len_u32.to_le_bytes());
    frame.extend_from_slice(&payload);
    Ok(frame)
}

/// Read one framed control message from `reader`, returning `Ok(None)` on clean EOF at a boundary.
///
/// # Errors
///
/// Returns [`FrameError`] for bad magic bytes, oversized frames (checked before allocation),
/// truncated reads, invalid JSON, or I/O errors.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn read_frame<R: Read, T: for<'de> Deserialize<'de>>(
    reader: &mut R,
    max_frame_bytes: usize,
) -> Result<Option<T>, FrameError> {
    let mut header = [0_u8; 8];
    let mut filled = 0_usize;
    while filled < header.len() {
        match reader.read(&mut header[filled..]) {
            Ok(0) if filled == 0 => return Ok(None),
            Ok(0) => return Err(FrameError::Truncated),
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(FrameError::Io(error.to_string())),
        }
    }
    let magic: [u8; 4] = [header[0], header[1], header[2], header[3]];
    if magic != FRAME_MAGIC {
        return Err(FrameError::InvalidMagic(magic));
    }
    let len = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as usize;
    if len > max_frame_bytes {
        return Err(FrameError::FrameTooLarge {
            len,
            limit: max_frame_bytes,
        });
    }
    let mut payload = vec![0_u8; len];
    match reader.read_exact(&mut payload) {
        Ok(()) => {}
        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            return Err(FrameError::Truncated);
        }
        Err(error) => return Err(FrameError::Io(error.to_string())),
    }
    serde_json::from_slice(&payload)
        .map(Some)
        .map_err(|error| FrameError::InvalidJson(error.to_string()))
}

/// Asynchronous event emitted by a worker slot into the supervisor event loop.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct WorkerEvent {
    pub(super) slot: usize,
    pub(super) worker_generation: u64,
    pub(super) kind: WorkerEventKind,
}

/// Event payload reported for one worker generation.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum WorkerEventKind {
    Completed {
        identity: JobIdentity,
        outcome: WorkerOutcome,
        /// True only when the worker has already released all per-job state and buffers.
        released: bool,
    },
    Released {
        identity: JobIdentity,
    },
    Malformed {
        detail: String,
    },
    Exited {
        exit_code: Option<i32>,
        signal: Option<i32>,
        detail: String,
    },
}

/// Error returned when sending a worker event into the bounded per-slot [`EventHub`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) enum EventSendError {
    /// The slot reached its per-slot queue cap and was flagged as flooded.
    Flooded,
    /// The supervisor has shut down and closed the event hub.
    Disconnected,
}

enum HubItem {
    Event(WorkerEvent),
    Flooded { slot: usize, worker_generation: u64 },
}

enum HubWait {
    Item(HubItem),
    StaleObserved,
    Timeout,
    Disconnected,
}

struct EventHubInner {
    current_generations: Vec<u64>,
    queues: Vec<VecDeque<WorkerEvent>>,
    flooded: Vec<Option<u64>>,
    max_per_slot: usize,
    total_queued: usize,
    peak_queued: usize,
    stale_dropped: usize,
    next_poll_slot: usize,
    closed: bool,
}

impl EventHubInner {
    fn pop_next(&mut self) -> Option<HubItem> {
        let len = self.queues.len();
        for offset in 0..len {
            let slot = (self.next_poll_slot + offset) % len;
            if let Some(worker_generation) = self.flooded[slot].take() {
                self.next_poll_slot = (slot + 1) % len;
                return Some(HubItem::Flooded {
                    slot,
                    worker_generation,
                });
            }
        }
        for offset in 0..len {
            let slot = (self.next_poll_slot + offset) % len;
            if let Some(event) = self.queues[slot].pop_front() {
                self.total_queued = self.total_queued.saturating_sub(1);
                self.next_poll_slot = (slot + 1) % len;
                return Some(HubItem::Event(event));
            }
        }
        None
    }
}

/// Bounded per-slot, round-robin event queue preventing worker floods from exhausting memory or
/// starving deadline processing on healthy slots.
struct EventHub {
    inner: Arc<(Mutex<EventHubInner>, Condvar)>,
}

impl EventHub {
    fn new(slots: usize, max_per_slot: usize) -> Self {
        let inner = EventHubInner {
            current_generations: vec![0; slots],
            queues: (0..slots).map(|_| VecDeque::new()).collect(),
            flooded: vec![None; slots],
            max_per_slot,
            total_queued: 0,
            peak_queued: 0,
            stale_dropped: 0,
            next_poll_slot: 0,
            closed: false,
        };
        Self {
            inner: Arc::new((Mutex::new(inner), Condvar::new())),
        }
    }

    fn sender(&self) -> EventSender {
        EventSender {
            inner: Arc::clone(&self.inner),
        }
    }

    fn set_slot_generation(&self, slot: usize, generation: u64) {
        if let Ok(mut guard) = self.inner.0.lock()
            && slot < guard.current_generations.len()
        {
            let cleared = guard.queues[slot].len();
            guard.queues[slot].clear();
            guard.total_queued = guard.total_queued.saturating_sub(cleared);
            guard.stale_dropped += cleared;
            guard.current_generations[slot] = generation;
            guard.flooded[slot] = None;
        }
    }

    fn try_pop(&self) -> Option<HubItem> {
        let mut guard = self.inner.0.lock().ok()?;
        guard.pop_next()
    }

    fn take_stale_dropped(&self) -> usize {
        self.inner
            .0
            .lock()
            .map_or(0, |mut guard| std::mem::take(&mut guard.stale_dropped))
    }

    fn peak_queued(&self) -> usize {
        self.inner.0.lock().map_or(0, |guard| guard.peak_queued)
    }

    fn wait_for(&self, timeout: Duration) -> HubWait {
        let (lock, cvar) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return HubWait::Disconnected;
        };
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(item) = guard.pop_next() {
                return HubWait::Item(item);
            }
            if guard.stale_dropped > 0 {
                return HubWait::StaleObserved;
            }
            if guard.closed {
                return HubWait::Disconnected;
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return HubWait::Timeout;
            }
            let Ok((next_guard, wait_result)) = cvar.wait_timeout(guard, remaining) else {
                return HubWait::Disconnected;
            };
            guard = next_guard;
            if wait_result.timed_out() {
                if let Some(item) = guard.pop_next() {
                    return HubWait::Item(item);
                }
                if guard.stale_dropped > 0 {
                    return HubWait::StaleObserved;
                }
                return HubWait::Timeout;
            }
        }
    }
}

impl Drop for EventHub {
    fn drop(&mut self) {
        let (lock, cvar) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.closed = true;
            cvar.notify_all();
        }
    }
}

/// Cloneable non-blocking handle for delivering worker events into the bounded [`EventHub`].
#[derive(Clone)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct EventSender {
    inner: Arc<(Mutex<EventHubInner>, Condvar)>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl EventSender {
    /// Enqueue `event` without blocking.
    ///
    /// Stale replies from replaced generations are dropped immediately without occupying the
    /// replacement worker's queue. Overflow from the active generation flags that slot as flooded
    /// and returns [`EventSendError::Flooded`] so the reader stops immediately.
    ///
    /// # Errors
    ///
    /// Returns [`EventSendError::Flooded`] when the active generation overflows its slot bound,
    /// or [`EventSendError::Disconnected`] after the supervisor has closed the hub.
    pub(super) fn send(&self, event: WorkerEvent) -> Result<(), EventSendError> {
        let (lock, cvar) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return Err(EventSendError::Disconnected);
        };
        if guard.closed {
            return Err(EventSendError::Disconnected);
        }
        let Some(current_gen) = guard.current_generations.get(event.slot).copied() else {
            guard.stale_dropped += 1;
            if guard.stale_dropped == 1 {
                cvar.notify_one();
            }
            return Ok(());
        };
        if event.worker_generation < current_gen {
            guard.stale_dropped += 1;
            if guard.stale_dropped == 1 {
                cvar.notify_one();
            }
            return Ok(());
        }
        if guard.queues[event.slot].len() >= guard.max_per_slot {
            guard.flooded[event.slot].get_or_insert(event.worker_generation);
            cvar.notify_one();
            return Err(EventSendError::Flooded);
        }
        guard.queues[event.slot].push_back(event);
        guard.total_queued += 1;
        guard.peak_queued = guard.peak_queued.max(guard.total_queued);
        cvar.notify_one();
        Ok(())
    }
}

/// Abstraction over resident worker lifecycle so tests can inject faults deterministically.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) trait WorkerBackend<P> {
    /// Launch a fresh worker for `slot` with unique `worker_generation`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if the worker process or handle cannot be created.
    fn spawn(
        &mut self,
        slot: usize,
        worker_generation: u64,
        events: EventSender,
    ) -> Result<(), String>;

    /// Hand exactly one job to the currently idle worker occupying `slot`.
    ///
    /// # Errors
    ///
    /// Returns a human-readable error if submitting the job fails; the supervisor marks the job
    /// failed and replaces the worker.
    fn submit(
        &mut self,
        slot: usize,
        worker_generation: u64,
        job: &JobSpec<P>,
    ) -> Result<(), String>;

    /// Forcefully terminate and reap the worker occupying `slot` (process group on Unix).
    fn terminate(&mut self, slot: usize, worker_generation: u64);

    /// Gracefully shut down an idle worker at the end of a run.
    fn shutdown(&mut self, slot: usize, worker_generation: u64);

    /// Release per-job resources (such as private temporary storage) once a job releases its slot.
    fn release_job(&mut self, _slot: usize, _worker_generation: u64) {}

    /// Return `true` when this worker slot must be replaced before accepting another job
    /// (for example after stray post-boundary output tainted its resident stream channels).
    fn needs_replacement(&self, _slot: usize, _worker_generation: u64) -> bool {
        false
    }

    /// Inspect exit status after a control-channel EOF when the reader thread did not reap.
    fn reap_exit_status(
        &mut self,
        _slot: usize,
        _worker_generation: u64,
    ) -> (Option<i32>, Option<i32>) {
        (None, None)
    }
}

/// Selects the next job index from the bounded pending queue for an idle worker slot.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) trait DispatchPolicy<P> {
    fn select_next(&mut self, pending: &VecDeque<JobSpec<P>>, slot: usize) -> Option<usize>;
}

/// Default FIFO dispatch policy used when no custom scheduler is supplied.
#[derive(Clone, Copy, Debug, Default)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct FifoDispatch;

impl<P> DispatchPolicy<P> for FifoDispatch {
    fn select_next(&mut self, pending: &VecDeque<JobSpec<P>>, _slot: usize) -> Option<usize> {
        (!pending.is_empty()).then_some(0)
    }
}

struct ActiveJob {
    report_index: usize,
    case_id: String,
    target: String,
    attempt: u64,
    worker_generation: u64,
    fingerprint: Option<String>,
    started_at: Instant,
    timeout: Duration,
    deadline: Instant,
}

impl ActiveJob {
    fn identity(&self) -> JobIdentity {
        JobIdentity {
            report_index: self.report_index,
            case_id: self.case_id.clone(),
            target: self.target.clone(),
            attempt: self.attempt,
            worker_generation: self.worker_generation,
        }
    }

    fn matches_identity(&self, id: &JobIdentity) -> bool {
        self.report_index == id.report_index
            && self.case_id == id.case_id
            && self.target == id.target
            && self.attempt == id.attempt
            && self.worker_generation == id.worker_generation
    }

    fn into_terminal(self, elapsed: Duration, status: TerminalStatus) -> TerminalResult {
        TerminalResult {
            report_index: self.report_index,
            case_id: self.case_id,
            target: self.target,
            attempt: self.attempt,
            worker_generation: self.worker_generation,
            fingerprint: self.fingerprint,
            elapsed,
            status,
        }
    }
}

struct PendingRelease {
    identity: JobIdentity,
    deadline: Instant,
}

enum SlotState {
    Dead,
    Idle,
    Active(ActiveJob),
    AwaitingRelease(PendingRelease),
}

struct WorkerSlot {
    generation: u64,
    consecutive_spawn_failures: usize,
    state: SlotState,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            generation: 0,
            consecutive_spawn_failures: 0,
            state: SlotState::Dead,
        }
    }
}

/// Bounded-pool resident worker supervisor with generation fencing and ordered emission.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ResidentSupervisor<P, B: WorkerBackend<P>> {
    config: SupervisorConfig,
    backend: B,
    slots: Vec<WorkerSlot>,
    next_generation: u64,
    pending: VecDeque<JobSpec<P>>,
    completed: BTreeMap<usize, TerminalResult>,
    next_emit_index: usize,
    stats: SupervisorStats,
    _marker: std::marker::PhantomData<P>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl<P, B: WorkerBackend<P>> ResidentSupervisor<P, B> {
    /// Create a validated supervisor wrapping `backend`.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError::InvalidConfig`] when `config` violates pool or fork invariants.
    pub(super) fn new(config: SupervisorConfig, backend: B) -> Result<Self, SupervisorError> {
        config.validate()?;
        let slots = (0..config.max_workers).map(|_| WorkerSlot::new()).collect();
        Ok(Self {
            config,
            backend,
            slots,
            next_generation: 1,
            pending: VecDeque::new(),
            completed: BTreeMap::new(),
            next_emit_index: 0,
            stats: SupervisorStats::default(),
            _marker: std::marker::PhantomData,
        })
    }

    /// Consume the supervisor and return the underlying worker backend for report inspection.
    pub(super) fn into_backend(self) -> B {
        self.backend
    }

    pub(super) fn stats(&self) -> &SupervisorStats {
        &self.stats
    }

    /// Execute `jobs` using the default FIFO dispatch policy, streaming ordered results.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] on invalid `report_index` order, exhausted spawn retries with
    /// no healthy workers left, or unexpected event-channel disconnection.
    pub(super) fn run<I, F>(
        &mut self,
        jobs: I,
        on_result: &mut F,
    ) -> Result<SupervisorStats, SupervisorError>
    where
        I: IntoIterator<Item = JobSpec<P>>,
        F: FnMut(TerminalResult),
    {
        let mut policy = FifoDispatch;
        self.run_with_policy(jobs, &mut policy, on_result)
    }

    /// Execute `jobs` using a custom [`DispatchPolicy`], streaming ordered results.
    ///
    /// # Errors
    ///
    /// Returns [`SupervisorError`] on invalid `report_index` order, exhausted spawn retries with
    /// no healthy workers left, or unexpected event-channel disconnection.
    pub(super) fn run_with_policy<I, D, F>(
        &mut self,
        jobs: I,
        policy: &mut D,
        on_result: &mut F,
    ) -> Result<SupervisorStats, SupervisorError>
    where
        I: IntoIterator<Item = JobSpec<P>>,
        D: DispatchPolicy<P>,
        F: FnMut(TerminalResult),
    {
        let hub = EventHub::new(self.slots.len(), self.config.max_events_per_slot);
        let mut iter = jobs.into_iter();
        let mut input_exhausted = false;
        let mut expected_report_index = 0_usize;

        let run_result = self.drive_loop(
            &mut iter,
            &mut input_exhausted,
            &mut expected_report_index,
            &hub,
            policy,
            on_result,
        );
        self.stats.late_replies_ignored += hub.take_stale_dropped();
        self.stats.peak_event_queue = self.stats.peak_event_queue.max(hub.peak_queued());
        self.shutdown_all();
        run_result.map(|()| self.stats.clone())
    }

    #[allow(clippy::too_many_arguments)]
    fn drive_loop<I, D, F>(
        &mut self,
        iter: &mut I,
        input_exhausted: &mut bool,
        expected_report_index: &mut usize,
        hub: &EventHub,
        policy: &mut D,
        on_result: &mut F,
    ) -> Result<(), SupervisorError>
    where
        I: Iterator<Item = JobSpec<P>>,
        D: DispatchPolicy<P>,
        F: FnMut(TerminalResult),
    {
        loop {
            self.drain_events(hub);
            self.check_deadlines(Instant::now());
            self.drain_ready(on_result);

            loop {
                let pulled = self.refill_pending(iter, input_exhausted, expected_report_index)?;
                let dispatched = self.dispatch_ready_slots(hub, policy)?;
                self.record_peaks();
                if !pulled && !dispatched {
                    break;
                }
            }
            self.drain_ready(on_result);
            self.stats.peak_event_queue = self.stats.peak_event_queue.max(hub.peak_queued());

            if *input_exhausted
                && self.pending.is_empty()
                && self.completed.is_empty()
                && self.active_count() == 0
                && self.awaiting_release_count() == 0
            {
                return Ok(());
            }

            let wait = self.next_wait_duration(Instant::now());
            match hub.wait_for(wait) {
                HubWait::Item(item) => self.handle_hub_item(item),
                HubWait::StaleObserved => {
                    self.stats.late_replies_ignored += hub.take_stale_dropped();
                }
                HubWait::Timeout => {}
                HubWait::Disconnected => {
                    return Err(SupervisorError::EventChannelDisconnected);
                }
            }
        }
    }

    fn active_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| matches!(slot.state, SlotState::Active(_)))
            .count()
    }

    fn awaiting_release_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| matches!(slot.state, SlotState::AwaitingRelease(_)))
            .count()
    }

    fn live_worker_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| !matches!(slot.state, SlotState::Dead))
            .count()
    }

    fn in_window_count(&self) -> usize {
        self.pending.len() + self.active_count() + self.completed.len()
    }

    fn record_peaks(&mut self) {
        self.stats.peak_pending = self.stats.peak_pending.max(self.pending.len());
        self.stats.peak_active = self.stats.peak_active.max(self.active_count());
        self.stats.peak_completed_buffered =
            self.stats.peak_completed_buffered.max(self.completed.len());
        self.stats.peak_in_window = self.stats.peak_in_window.max(self.in_window_count());
    }

    fn refill_pending<I: Iterator<Item = JobSpec<P>>>(
        &mut self,
        iter: &mut I,
        input_exhausted: &mut bool,
        expected_report_index: &mut usize,
    ) -> Result<bool, SupervisorError> {
        let mut pulled_any = false;
        while !*input_exhausted
            && self.pending.len() < self.config.max_pending
            && self.in_window_count() < self.config.max_window
        {
            match iter.next() {
                Some(job) => {
                    if job.report_index != *expected_report_index {
                        return Err(SupervisorError::InvalidReportIndex {
                            expected: *expected_report_index,
                            got: job.report_index,
                        });
                    }
                    *expected_report_index += 1;
                    self.pending.push_back(job);
                    pulled_any = true;
                }
                None => {
                    *input_exhausted = true;
                }
            }
        }
        Ok(pulled_any)
    }

    fn dispatch_ready_slots<D: DispatchPolicy<P>>(
        &mut self,
        hub: &EventHub,
        policy: &mut D,
    ) -> Result<bool, SupervisorError> {
        let mut dispatched_any = false;
        for slot_idx in 0..self.slots.len() {
            if self.pending.is_empty() {
                break;
            }
            if matches!(self.slots[slot_idx].state, SlotState::Dead) {
                self.spawn_slot(slot_idx, hub)?;
            }
            if !matches!(self.slots[slot_idx].state, SlotState::Idle) {
                continue;
            }
            let Some(pending_pos) = policy.select_next(&self.pending, slot_idx) else {
                continue;
            };
            let Some(job) = self.pending.remove(pending_pos) else {
                continue;
            };
            let generation = self.slots[slot_idx].generation;
            let started_at = Instant::now();
            let submit_result = self.backend.submit(slot_idx, generation, &job);
            match submit_result {
                Ok(()) => {
                    let deadline = started_at + job.timeout;
                    self.slots[slot_idx].state = SlotState::Active(ActiveJob {
                        report_index: job.report_index,
                        case_id: job.case_id,
                        target: job.target,
                        attempt: job.attempt,
                        worker_generation: generation,
                        fingerprint: job.fingerprint,
                        started_at,
                        timeout: job.timeout,
                        deadline,
                    });
                    dispatched_any = true;
                }
                Err(detail) => {
                    let result = TerminalResult {
                        report_index: job.report_index,
                        case_id: job.case_id,
                        target: job.target,
                        attempt: job.attempt,
                        worker_generation: generation,
                        fingerprint: job.fingerprint,
                        elapsed: started_at.elapsed(),
                        status: TerminalStatus::Failed(WorkerFailure::SpawnFailed { detail }),
                    };
                    self.record_terminal(result);
                    self.terminate_slot(slot_idx);
                    dispatched_any = true;
                }
            }
        }
        Ok(dispatched_any)
    }

    fn spawn_slot(&mut self, slot_idx: usize, hub: &EventHub) -> Result<(), SupervisorError> {
        let generation = self.next_generation;
        self.next_generation += 1;
        hub.set_slot_generation(slot_idx, generation);
        match self.backend.spawn(slot_idx, generation, hub.sender()) {
            Ok(()) => {
                let slot = &mut self.slots[slot_idx];
                slot.generation = generation;
                slot.consecutive_spawn_failures = 0;
                slot.state = SlotState::Idle;
                self.stats.workers_spawned += 1;
                Ok(())
            }
            Err(detail) => {
                let slot = &mut self.slots[slot_idx];
                slot.consecutive_spawn_failures += 1;
                let failures = slot.consecutive_spawn_failures;
                slot.state = SlotState::Dead;
                if failures >= self.config.max_consecutive_spawn_failures
                    && self.live_worker_count() == 0
                {
                    return Err(SupervisorError::SpawnExhausted {
                        slot: slot_idx,
                        detail,
                    });
                }
                Ok(())
            }
        }
    }

    fn terminate_slot(&mut self, slot_idx: usize) {
        let generation = self.slots[slot_idx].generation;
        self.backend.terminate(slot_idx, generation);
        self.slots[slot_idx].state = SlotState::Dead;
        self.stats.workers_replaced += 1;
    }

    fn shutdown_all(&mut self) {
        for slot_idx in 0..self.slots.len() {
            if !matches!(self.slots[slot_idx].state, SlotState::Dead) {
                let generation = self.slots[slot_idx].generation;
                self.backend.shutdown(slot_idx, generation);
                self.slots[slot_idx].state = SlotState::Dead;
            }
        }
    }

    fn drain_events(&mut self, hub: &EventHub) {
        self.stats.late_replies_ignored += hub.take_stale_dropped();
        let max_batch = self
            .slots
            .len()
            .saturating_mul(self.config.max_events_per_slot)
            .max(1);
        for _ in 0..max_batch {
            let Some(item) = hub.try_pop() else {
                break;
            };
            self.handle_hub_item(item);
        }
        self.stats.late_replies_ignored += hub.take_stale_dropped();
        self.stats.peak_event_queue = self.stats.peak_event_queue.max(hub.peak_queued());
    }

    fn handle_hub_item(&mut self, item: HubItem) {
        match item {
            HubItem::Event(event) => self.handle_event(event),
            HubItem::Flooded {
                slot,
                worker_generation,
            } => self.handle_event(WorkerEvent {
                slot,
                worker_generation,
                kind: WorkerEventKind::Malformed {
                    detail: "worker flooded control event queue".to_owned(),
                },
            }),
        }
    }

    fn handle_event(&mut self, event: WorkerEvent) {
        let Some(slot) = self.slots.get(event.slot) else {
            self.stats.late_replies_ignored += 1;
            return;
        };
        if event.worker_generation != slot.generation {
            self.stats.late_replies_ignored += 1;
            return;
        }
        match event.kind {
            WorkerEventKind::Completed {
                identity,
                outcome,
                released,
            } => self.handle_completed(event.slot, identity, outcome, released),
            WorkerEventKind::Released { identity } => self.handle_released(event.slot, identity),
            WorkerEventKind::Malformed { detail } => self.handle_malformed(event.slot, detail),
            WorkerEventKind::Exited {
                exit_code,
                signal,
                detail,
            } => self.handle_exited(event.slot, exit_code, signal, detail),
        }
    }

    fn handle_completed(
        &mut self,
        slot_idx: usize,
        identity: JobIdentity,
        outcome: WorkerOutcome,
        released: bool,
    ) {
        let state = std::mem::replace(&mut self.slots[slot_idx].state, SlotState::Dead);
        match state {
            SlotState::Active(active) => {
                if !active.matches_identity(&identity) {
                    if self.is_already_terminal(identity.report_index) {
                        self.stats.late_replies_ignored += 1;
                    }
                    self.stats.malformed_responses += 1;
                    self.stats.worker_losses += 1;
                    let detail = format!(
                        "mismatched completion identity: expected ({}, {}, {}, attempt {}, gen {}), got ({}, {}, {}, attempt {}, gen {})",
                        active.report_index,
                        active.case_id,
                        active.target,
                        active.attempt,
                        active.worker_generation,
                        identity.report_index,
                        identity.case_id,
                        identity.target,
                        identity.attempt,
                        identity.worker_generation,
                    );
                    let elapsed = active.started_at.elapsed();
                    self.record_terminal(active.into_terminal(
                        elapsed,
                        TerminalStatus::Failed(WorkerFailure::MalformedResponse { detail }),
                    ));
                    self.terminate_slot(slot_idx);
                    return;
                }
                let release_id = active.identity();
                let elapsed = active.started_at.elapsed();
                self.stats.completed += 1;
                self.record_terminal(
                    active.into_terminal(elapsed, TerminalStatus::Completed(outcome)),
                );
                if released {
                    self.backend
                        .release_job(slot_idx, identity.worker_generation);
                    self.stats.releases_confirmed += 1;
                    if self
                        .backend
                        .needs_replacement(slot_idx, identity.worker_generation)
                    {
                        self.terminate_slot(slot_idx);
                    } else {
                        self.slots[slot_idx].state = SlotState::Idle;
                    }
                } else {
                    self.slots[slot_idx].state = SlotState::AwaitingRelease(PendingRelease {
                        identity: release_id,
                        deadline: Instant::now() + self.config.release_timeout,
                    });
                }
            }
            SlotState::Idle | SlotState::AwaitingRelease(_) => {
                if self.is_already_terminal(identity.report_index) {
                    self.stats.late_replies_ignored += 1;
                } else {
                    self.stats.malformed_responses += 1;
                }
                self.stats.worker_losses += 1;
                self.slots[slot_idx].state = state;
                self.terminate_slot(slot_idx);
            }
            SlotState::Dead => {
                self.stats.late_replies_ignored += 1;
            }
        }
    }

    fn handle_released(&mut self, slot_idx: usize, identity: JobIdentity) {
        let state = std::mem::replace(&mut self.slots[slot_idx].state, SlotState::Dead);
        match state {
            SlotState::AwaitingRelease(pending) => {
                if pending.identity == identity {
                    self.backend
                        .release_job(slot_idx, identity.worker_generation);
                    self.stats.releases_confirmed += 1;
                    if self
                        .backend
                        .needs_replacement(slot_idx, identity.worker_generation)
                    {
                        self.terminate_slot(slot_idx);
                    } else {
                        self.slots[slot_idx].state = SlotState::Idle;
                    }
                } else {
                    self.stats.malformed_responses += 1;
                    self.stats.worker_losses += 1;
                    self.slots[slot_idx].state = SlotState::AwaitingRelease(pending);
                    self.terminate_slot(slot_idx);
                }
            }
            SlotState::Active(active) => {
                self.stats.malformed_responses += 1;
                self.stats.worker_losses += 1;
                let elapsed = active.started_at.elapsed();
                self.record_terminal(active.into_terminal(
                    elapsed,
                    TerminalStatus::Failed(WorkerFailure::MalformedResponse {
                        detail: "worker sent release without completion".to_owned(),
                    }),
                ));
                self.terminate_slot(slot_idx);
            }
            SlotState::Idle | SlotState::Dead => {
                self.stats.late_replies_ignored += 1;
                self.slots[slot_idx].state = state;
            }
        }
    }

    fn handle_malformed(&mut self, slot_idx: usize, detail: String) {
        self.stats.malformed_responses += 1;
        self.stats.worker_losses += 1;
        let state = std::mem::replace(&mut self.slots[slot_idx].state, SlotState::Dead);
        if let SlotState::Active(active) = state {
            let elapsed = active.started_at.elapsed();
            self.record_terminal(active.into_terminal(
                elapsed,
                TerminalStatus::Failed(WorkerFailure::MalformedResponse { detail }),
            ));
        }
        self.terminate_slot(slot_idx);
    }

    fn handle_exited(
        &mut self,
        slot_idx: usize,
        exit_code: Option<i32>,
        signal: Option<i32>,
        detail: String,
    ) {
        self.stats.worker_losses += 1;
        let state = std::mem::replace(&mut self.slots[slot_idx].state, SlotState::Dead);
        let generation = self.slots[slot_idx].generation;
        let (exit_code, signal) = if exit_code.is_none() && signal.is_none() {
            self.backend.reap_exit_status(slot_idx, generation)
        } else {
            (exit_code, signal)
        };
        if let SlotState::Active(active) = state {
            self.stats.traps += 1;
            let elapsed = active.started_at.elapsed();
            self.record_terminal(active.into_terminal(
                elapsed,
                TerminalStatus::Failed(WorkerFailure::Trap {
                    exit_code,
                    signal,
                    detail,
                }),
            ));
        }
        self.terminate_slot(slot_idx);
    }

    fn check_deadlines(&mut self, now: Instant) {
        for slot_idx in 0..self.slots.len() {
            let expired = match &self.slots[slot_idx].state {
                SlotState::Active(active) if now >= active.deadline => {
                    Some(TimeoutPhase::Execution)
                }
                SlotState::AwaitingRelease(pending) if now >= pending.deadline => {
                    Some(TimeoutPhase::Release)
                }
                _ => None,
            };
            let Some(phase) = expired else {
                continue;
            };
            self.stats.worker_losses += 1;
            let state = std::mem::replace(&mut self.slots[slot_idx].state, SlotState::Dead);
            match (phase, state) {
                (TimeoutPhase::Execution, SlotState::Active(active)) => {
                    self.stats.timeouts += 1;
                    let limit = active.timeout;
                    let elapsed = now.saturating_duration_since(active.started_at);
                    self.record_terminal(active.into_terminal(
                        elapsed,
                        TerminalStatus::Failed(WorkerFailure::Timeout {
                            phase: TimeoutPhase::Execution,
                            limit,
                            elapsed,
                        }),
                    ));
                }
                (TimeoutPhase::Release, SlotState::AwaitingRelease(_)) => {
                    self.stats.release_timeouts += 1;
                }
                _ => {}
            }
            self.terminate_slot(slot_idx);
        }
    }

    fn next_wait_duration(&self, now: Instant) -> Duration {
        let mut wait = MAX_POLL_WAIT;
        for slot in &self.slots {
            let deadline = match &slot.state {
                SlotState::Active(active) => Some(active.deadline),
                SlotState::AwaitingRelease(pending) => Some(pending.deadline),
                SlotState::Idle | SlotState::Dead => None,
            };
            if let Some(deadline) = deadline {
                wait = wait.min(deadline.saturating_duration_since(now));
            }
        }
        wait
    }

    fn is_already_terminal(&self, report_index: usize) -> bool {
        report_index < self.next_emit_index || self.completed.contains_key(&report_index)
    }

    fn record_terminal(&mut self, result: TerminalResult) {
        if self.is_already_terminal(result.report_index) {
            self.stats.late_replies_ignored += 1;
            return;
        }
        self.completed.insert(result.report_index, result);
        self.record_peaks();
    }

    fn drain_ready<F: FnMut(TerminalResult)>(&mut self, on_result: &mut F) {
        while let Some(result) = self.completed.remove(&self.next_emit_index) {
            self.next_emit_index += 1;
            self.stats.emitted += 1;
            on_result(result);
        }
    }
}

/// Configuration for spawning resident OS worker processes over `FWR1`-framed stdio pipes.
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ProcessWorkerConfig {
    pub(super) program: PathBuf,
    pub(super) args: Vec<String>,
    pub(super) max_frame_bytes: usize,
    pub(super) streams: StreamPolicy,
}

enum WriterCommand {
    Frame {
        frame: Vec<u8>,
        #[cfg(unix)]
        case_pipes: Option<CasePipeWriters>,
    },
    Shutdown,
}

/// Optional per-job workspace isolation and resource limits for [`ProcessWorkerBackend`].
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct WorkerIsolationConfig {
    pub(super) workspace_root: PathBuf,
    pub(super) limits: ResourceLimits,
}

struct ProcessWorkerHandle {
    generation: u64,
    pid: u32,
    session_cleaned: bool,
    child: Child,
    controls: Option<ControlReport>,
    active_workspace: Option<JobWorkspace>,
    writer_tx: Option<SyncSender<WriterCommand>>,
    stderr_buf: Arc<Mutex<BoundedStreamBuffer>>,
    #[cfg(unix)]
    case_tracker: Option<Arc<ResidentCaseTracker>>,
    shutting_down: Arc<AtomicBool>,
    writer_thread: Option<JoinHandle<()>>,
    writer_done: Option<Receiver<()>>,
    reader_thread: Option<JoinHandle<()>>,
    reader_done: Option<Receiver<()>>,
    stderr_thread: Option<JoinHandle<()>>,
    stderr_done: Option<Receiver<()>>,
}

/// Real child-process [`WorkerBackend`] using `FWR1`-framed stdin/stdout control IPC.
///
/// Each worker runs in its own Unix process group so timeout/trap replacement kills descendants.
/// When configured via [`ProcessWorkerBackend::with_isolation`], spawning applies portable
/// `setrlimit` controls and records a [`ControlReport`], and each submitted job receives a private
/// per-`(case_id, target, attempt)` [`JobWorkspace`] cleaned up on release/termination/shutdown.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct ProcessWorkerBackend {
    config: ProcessWorkerConfig,
    isolation: Option<WorkerIsolationConfig>,
    independent_channels: bool,
    isolated_session: bool,
    handles: BTreeMap<usize, ProcessWorkerHandle>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl ProcessWorkerBackend {
    pub(super) fn new(config: ProcessWorkerConfig) -> Self {
        Self {
            config,
            isolation: None,
            independent_channels: false,
            isolated_session: false,
            handles: BTreeMap::new(),
        }
    }

    /// Enable independent control, raw `stdout`, and raw `stderr` channels with concurrent
    /// bounded draining and per-case boundary synchronization.
    pub(super) fn with_independent_channels(mut self) -> Self {
        self.independent_channels = true;
        self
    }

    /// Enable per-job private temporary storage and portable resource controls on this backend.
    pub(super) fn with_isolation(mut self, isolation: WorkerIsolationConfig) -> Self {
        self.isolation = Some(isolation);
        self
    }

    /// Isolate whole-case workers from the parent session so nested target groups can be reaped.
    pub(super) fn with_isolated_session(mut self) -> Self {
        self.isolated_session = true;
        self
    }

    /// Inspect the recorded platform control report for a live worker slot.
    pub(super) fn slot_controls(&self, slot: usize) -> Option<&ControlReport> {
        self.handles.get(&slot)?.controls.as_ref()
    }

    fn build_command(&self) -> Command {
        let mut command = faber_package::cli_command_for(&self.config.program);
        command
            .args(&self.config.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        #[cfg(unix)]
        if !self.isolated_session {
            std::os::unix::process::CommandExt::process_group(&mut command, 0);
        }
        command
    }
}

impl Drop for ProcessWorkerBackend {
    fn drop(&mut self) {
        let active: Vec<(usize, u64)> = self
            .handles
            .iter()
            .map(|(&slot, handle)| (slot, handle.generation))
            .collect();
        for (slot, generation) in active {
            self.terminate(slot, generation);
        }
    }
}

impl WorkerBackend<Vec<u8>> for ProcessWorkerBackend {
    fn spawn(
        &mut self,
        slot: usize,
        worker_generation: u64,
        events: EventSender,
    ) -> Result<(), String> {
        if self.isolated_session
            && (!session_cleanup::available()
                || self.independent_channels
                || self.isolation.is_none())
        {
            return Err(
                "isolated worker session requires process enumeration and stdio isolation"
                    .to_owned(),
            );
        }
        struct SpawnedControl {
            pid: u32,
            child: Child,
            controls: Option<ControlReport>,
            control_writer: Box<dyn Write + Send>,
            control_reader: Box<dyn Read + Send>,
            stderr: Option<std::process::ChildStderr>,
            #[cfg(unix)]
            case_tracker: Option<Arc<ResidentCaseTracker>>,
            #[cfg(unix)]
            control_fd: Option<std::os::unix::io::RawFd>,
        }
        let SpawnedControl {
            pid,
            child,
            controls,
            mut control_writer,
            mut control_reader,
            stderr,
            #[cfg(unix)]
            case_tracker,
            #[cfg(unix)]
            control_fd,
        } = if self.independent_channels {
            #[cfg(unix)]
            {
                use std::os::unix::io::AsRawFd;
                let mut command = faber_package::cli_command_for(&self.config.program);
                command.args(&self.config.args);
                let (channels, controls) = if let Some(iso) = &self.isolation {
                    let mut report = ControlReport::default();
                    let channels = super::stream_drain::ResidentChannels::spawn_with_isolation(
                        &mut command,
                        &iso.limits,
                        &mut report,
                    )
                    .map_err(|error| error.to_string())?;
                    (channels, Some(report))
                } else {
                    let channels = super::stream_drain::ResidentChannels::spawn(&mut command)
                        .map_err(|error| error.to_string())?;
                    (channels, None)
                };
                let control_read = channels
                    .control
                    .try_clone()
                    .map_err(|error| format!("clone control socket failed: {error}"))?;
                let raw_fd = channels.control.as_raw_fd();
                let pid = channels.child.id();
                SpawnedControl {
                    pid,
                    child: channels.child,
                    controls,
                    control_writer: Box::new(channels.control),
                    control_reader: Box::new(control_read),
                    stderr: None,
                    case_tracker: Some(Arc::new(channels.tracker)),
                    control_fd: Some(raw_fd),
                }
            }
            #[cfg(not(unix))]
            {
                return Err("independent resident channels require Unix".to_owned());
            }
        } else {
            let (mut child, controls) = if let Some(iso) = &self.isolation {
                let mut command = self.build_command();
                let mut report = ControlReport::default();
                #[cfg(unix)]
                let spawned = isolation::spawn_with_controls_mode(
                    &mut command,
                    &iso.limits,
                    &mut report,
                    self.isolated_session,
                );
                #[cfg(not(unix))]
                let spawned =
                    isolation::spawn_with_controls(&mut command, &iso.limits, &mut report);
                let (child, failures) = spawned.map_err(|error| error.to_string())?;
                isolation::apply_rlimit_report(&iso.limits, &failures, &mut report);
                (child, Some(report))
            } else {
                let child = self
                    .build_command()
                    .spawn()
                    .map_err(|error| error.to_string())?;
                (child, None)
            };
            let pid = child.id();
            let Some(stdin) = child.stdin.take() else {
                kill_process_group(pid);
                drop(child.wait());
                return Err("worker child missing stdin control pipe".to_owned());
            };
            let Some(stdout) = child.stdout.take() else {
                kill_process_group(pid);
                drop(child.wait());
                return Err("worker child missing stdout control pipe".to_owned());
            };
            let stderr = child.stderr.take();
            SpawnedControl {
                pid,
                child,
                controls,
                control_writer: Box::new(stdin),
                control_reader: Box::new(stdout),
                stderr,
                #[cfg(unix)]
                case_tracker: None,
                #[cfg(unix)]
                control_fd: None,
            }
        };
        let stderr_buf = Arc::new(Mutex::new(BoundedStreamBuffer::new(
            self.config.streams.max_stderr_bytes,
        )));
        let shutting_down = Arc::new(AtomicBool::new(false));

        let (writer_tx, writer_rx) = mpsc::sync_channel::<WriterCommand>(1);
        let (writer_done_tx, writer_done_rx) = mpsc::sync_channel(1);
        let writer_stop = Arc::clone(&shutting_down);
        let writer_events = events.clone();
        let max_frame_bytes = self.config.max_frame_bytes;
        let writer_thread = thread::spawn(move || {
            let _done = ThreadDone(writer_done_tx);
            while let Ok(command) = writer_rx.recv() {
                match command {
                    WriterCommand::Frame {
                        frame,
                        #[cfg(unix)]
                        case_pipes,
                    } => {
                        #[cfg(unix)]
                        if let Some(pipes) = case_pipes {
                            let Some(fd) = control_fd else {
                                if !writer_stop.load(Ordering::Acquire) {
                                    let _sent = writer_events.send(WorkerEvent {
                                        slot,
                                        worker_generation,
                                        kind: WorkerEventKind::Exited {
                                            exit_code: None,
                                            signal: None,
                                            detail: "worker pipe transfer missing control fd"
                                                .to_owned(),
                                        },
                                    });
                                }
                                return;
                            };
                            if let Err(error) = send_case_pipes(fd, pipes) {
                                if !writer_stop.load(Ordering::Acquire) {
                                    let _sent = writer_events.send(WorkerEvent {
                                        slot,
                                        worker_generation,
                                        kind: WorkerEventKind::Exited {
                                            exit_code: None,
                                            signal: None,
                                            detail: format!("worker pipe transfer failed: {error}"),
                                        },
                                    });
                                }
                                return;
                            }
                        }
                        if let Err(error) = control_writer
                            .write_all(&frame)
                            .and_then(|()| control_writer.flush())
                        {
                            if !writer_stop.load(Ordering::Acquire) {
                                let _sent = writer_events.send(WorkerEvent {
                                    slot,
                                    worker_generation,
                                    kind: WorkerEventKind::Exited {
                                        exit_code: None,
                                        signal: None,
                                        detail: format!("worker control write failed: {error}"),
                                    },
                                });
                            }
                            return;
                        }
                    }
                    WriterCommand::Shutdown => {
                        if let Ok(shutdown) = encode_frame(
                            &ControlRequest::Shutdown {
                                protocol_version: PROTOCOL_VERSION,
                            },
                            max_frame_bytes,
                        ) {
                            drop(
                                control_writer
                                    .write_all(&shutdown)
                                    .and_then(|()| control_writer.flush()),
                            );
                        }
                        return;
                    }
                }
            }
        });

        let (stderr_thread, stderr_done) = match stderr {
            Some(mut pipe) => {
                let (done_tx, done_rx) = mpsc::sync_channel(1);
                let buffer = Arc::clone(&stderr_buf);
                let handle = thread::spawn(move || {
                    let _done = ThreadDone(done_tx);
                    let mut chunk = [0_u8; DRAIN_CHUNK_BYTES];
                    loop {
                        match pipe.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(n) => {
                                if let Ok(mut guard) = buffer.lock() {
                                    guard.append(&chunk[..n]);
                                }
                            }
                            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                            Err(_) => break,
                        }
                    }
                });
                (Some(handle), Some(done_rx))
            }
            None => (None, None),
        };

        let (reader_done_tx, reader_done_rx) = mpsc::sync_channel(1);
        let max_stdout_bytes = self.config.streams.max_stdout_bytes;
        let stop_flag = Arc::clone(&shutting_down);
        let err_ref = Arc::clone(&stderr_buf);
        #[cfg(unix)]
        let tracker_ref = case_tracker.clone();
        let reader_thread = thread::spawn(move || {
            let _done = ThreadDone(reader_done_tx);
            loop {
                match read_frame::<_, ControlResponse>(&mut control_reader, max_frame_bytes) {
                    Ok(Some(response)) => {
                        let event = response_to_event(
                            slot,
                            worker_generation,
                            response,
                            max_stdout_bytes,
                            &err_ref,
                            #[cfg(unix)]
                            tracker_ref.as_deref(),
                        );
                        if events.send(event).is_err() {
                            return;
                        }
                    }
                    Ok(None) => {
                        if !stop_flag.load(Ordering::Acquire) {
                            let _sent = events.send(WorkerEvent {
                                slot,
                                worker_generation,
                                kind: WorkerEventKind::Exited {
                                    exit_code: None,
                                    signal: None,
                                    detail: "worker closed control pipe".to_owned(),
                                },
                            });
                        }
                        return;
                    }
                    Err(error) => {
                        if !stop_flag.load(Ordering::Acquire) {
                            let _sent = events.send(WorkerEvent {
                                slot,
                                worker_generation,
                                kind: WorkerEventKind::Malformed {
                                    detail: error.to_string(),
                                },
                            });
                        }
                        return;
                    }
                }
            }
        });

        self.handles.insert(
            slot,
            ProcessWorkerHandle {
                generation: worker_generation,
                pid,
                session_cleaned: false,
                child,
                controls,
                active_workspace: None,
                writer_tx: Some(writer_tx),
                stderr_buf,
                #[cfg(unix)]
                case_tracker,
                shutting_down,
                writer_thread: Some(writer_thread),
                writer_done: Some(writer_done_rx),
                reader_thread: Some(reader_thread),
                reader_done: Some(reader_done_rx),
                stderr_thread,
                stderr_done,
            },
        );
        Ok(())
    }

    fn submit(
        &mut self,
        slot: usize,
        worker_generation: u64,
        job: &JobSpec<Vec<u8>>,
    ) -> Result<(), String> {
        let Some(handle) = self.handles.get_mut(&slot) else {
            return Err(format!("missing worker handle for slot {slot}"));
        };
        if handle.generation != worker_generation {
            return Err(format!(
                "worker generation mismatch for slot {slot}: expected {worker_generation}, found {}",
                handle.generation
            ));
        }
        if let Ok(mut guard) = handle.stderr_buf.lock() {
            guard.reset();
        }
        let Some(writer_tx) = handle.writer_tx.as_ref() else {
            return Err("worker stdin writer already closed".to_owned());
        };
        if let Some(mut stale) = handle.active_workspace.take() {
            drop(stale.cleanup());
        }
        let workspace_dir = if let Some(iso) = &self.isolation {
            let key = JobKey::from_job_spec(job);
            let workspace = JobWorkspace::create(&iso.workspace_root, &key)
                .map_err(|error| format!("workspace creation failed: {error}"))?;
            let path = workspace.tmp_dir().to_path_buf();
            handle.active_workspace = Some(workspace);
            Some(path)
        } else {
            job.workspace_dir.clone()
        };
        #[cfg(unix)]
        let case_pipes = if let Some(tracker) = &handle.case_tracker {
            Some(
                tracker
                    .begin_case(
                        self.config.streams.max_stdout_bytes,
                        self.config.streams.max_stderr_bytes,
                    )
                    .map_err(|error| error.to_string())?,
            )
        } else {
            None
        };
        let timeout_ms = u64::try_from(job.timeout.as_millis()).unwrap_or(u64::MAX);
        let request = ControlRequest::Run {
            protocol_version: PROTOCOL_VERSION,
            report_index: job.report_index,
            case_id: job.case_id.clone(),
            target: job.target.clone(),
            attempt: job.attempt,
            worker_generation,
            timeout_ms,
            workspace_dir,
            payload: job.payload.clone(),
        };
        let frame = encode_frame(&request, self.config.max_frame_bytes)
            .map_err(|error| error.to_string())?;
        // Hand the encoded frame to the dedicated writer thread without blocking so a worker that
        // stops reading a request larger than the pipe capacity cannot stall deadline enforcement.
        let cmd = WriterCommand::Frame {
            frame,
            #[cfg(unix)]
            case_pipes,
        };
        match writer_tx.try_send(cmd) {
            Ok(()) => Ok(()),
            Err(TrySendError::Full(_)) => {
                #[cfg(unix)]
                if let Some(tracker) = &handle.case_tracker {
                    tracker.taint();
                }
                Err("worker stdin writer busy".to_owned())
            }
            Err(TrySendError::Disconnected(_)) => {
                #[cfg(unix)]
                if let Some(tracker) = &handle.case_tracker {
                    tracker.taint();
                }
                Err("worker stdin writer disconnected".to_owned())
            }
        }
    }

    fn reap_exit_status(
        &mut self,
        slot: usize,
        worker_generation: u64,
    ) -> (Option<i32>, Option<i32>) {
        let Some(handle) = self.handles.get_mut(&slot) else {
            return (None, None);
        };
        if handle.generation != worker_generation {
            return (None, None);
        }
        if self.isolated_session && !handle.session_cleaned {
            session_cleanup::terminate(handle.pid);
            handle.session_cleaned = true;
        }
        let deadline = Instant::now() + EOF_REAP_GRACE;
        loop {
            match handle.child.try_wait() {
                Ok(Some(status)) => return split_exit_status(status),
                Ok(None) if Instant::now() < deadline => thread::sleep(REAP_POLL_INTERVAL),
                Ok(None) | Err(_) => return (None, None),
            }
        }
    }

    fn release_job(&mut self, slot: usize, worker_generation: u64) {
        let Some(handle) = self.handles.get_mut(&slot) else {
            return;
        };
        if handle.generation != worker_generation {
            return;
        }
        if let Some(mut workspace) = handle.active_workspace.take() {
            drop(workspace.cleanup());
        }
    }

    fn needs_replacement(&self, slot: usize, worker_generation: u64) -> bool {
        #[cfg(unix)]
        {
            self.handles.get(&slot).is_some_and(|handle| {
                handle.generation == worker_generation
                    && handle
                        .case_tracker
                        .as_ref()
                        .is_some_and(|tracker| tracker.is_tainted())
            })
        }
        #[cfg(not(unix))]
        {
            let _unused = (slot, worker_generation);
            false
        }
    }

    fn terminate(&mut self, slot: usize, worker_generation: u64) {
        let matches = self
            .handles
            .get(&slot)
            .is_some_and(|handle| handle.generation == worker_generation);
        if !matches {
            return;
        }
        let Some(mut handle) = self.handles.remove(&slot) else {
            return;
        };
        handle.shutting_down.store(true, Ordering::Release);
        drop(handle.writer_tx.take());
        if self.isolated_session && !handle.session_cleaned {
            session_cleanup::terminate(handle.pid);
            handle.session_cleaned = true;
        }
        if !self.isolated_session {
            kill_process_group(handle.pid);
        }
        drop(handle.child.kill());
        drop(handle.child.wait());
        if let Some(mut workspace) = handle.active_workspace.take() {
            drop(workspace.cleanup());
        }
        // Detach worker threads so a descendant holding a pipe open cannot block replacement;
        // late frames carry the retired generation and are ignored.
        drop(handle.writer_thread.take());
        drop(handle.reader_thread.take());
        drop(handle.stderr_thread.take());
    }

    fn shutdown(&mut self, slot: usize, worker_generation: u64) {
        let matches = self
            .handles
            .get(&slot)
            .is_some_and(|handle| handle.generation == worker_generation);
        if !matches {
            return;
        }
        let Some(mut handle) = self.handles.remove(&slot) else {
            return;
        };
        handle.shutting_down.store(true, Ordering::Release);
        if let Some(writer_tx) = handle.writer_tx.take() {
            drop(writer_tx.try_send(WriterCommand::Shutdown));
        }
        let deadline = Instant::now() + EOF_REAP_GRACE;
        if self.isolated_session && !handle.session_cleaned {
            // Keep the child unreaped until the session is cleaned: otherwise its PID could
            // be reused while we are identifying remaining descendants.
            let safe_to_clean = loop {
                match session_cleanup::exited_unreaped(handle.pid) {
                    Ok(true) => break true,
                    Ok(false) if Instant::now() < deadline => thread::sleep(REAP_POLL_INTERVAL),
                    Ok(false) => break true,
                    Err(error)
                        if error.kind() == io::ErrorKind::Interrupted
                            && Instant::now() < deadline => {}
                    Err(error) => {
                        eprintln!(
                            "unified worker session {}: cannot observe shutdown: {error}",
                            handle.pid
                        );
                        break false;
                    }
                }
            };
            if safe_to_clean {
                session_cleanup::terminate(handle.pid);
                handle.session_cleaned = true;
                drop(handle.child.wait());
            }
        } else {
            let reaped = loop {
                match handle.child.try_wait() {
                    Ok(Some(_)) => break true,
                    Ok(None) if Instant::now() < deadline => thread::sleep(REAP_POLL_INTERVAL),
                    Ok(None) | Err(_) => break false,
                }
            };
            if !reaped && !self.isolated_session {
                kill_process_group(handle.pid);
                drop(handle.child.kill());
                drop(handle.child.wait());
            }
        }
        if let Some(mut workspace) = handle.active_workspace.take() {
            drop(workspace.cleanup());
        }
        // Bound joins so a descendant retaining stdout or stderr cannot hang shutdown forever.
        let join_deadline = Instant::now() + EOF_REAP_GRACE;
        #[cfg(unix)]
        if let Some(tracker) = handle.case_tracker.take() {
            let _joined = tracker.join_bounded(join_deadline);
        }
        join_bounded(
            handle.writer_thread.take(),
            handle.writer_done.take(),
            join_deadline,
        );
        join_bounded(
            handle.reader_thread.take(),
            handle.reader_done.take(),
            join_deadline,
        );
        join_bounded(
            handle.stderr_thread.take(),
            handle.stderr_done.take(),
            join_deadline,
        );
    }
}

fn response_to_event(
    slot: usize,
    worker_generation: u64,
    response: ControlResponse,
    max_stdout_bytes: usize,
    stderr_buf: &Arc<Mutex<BoundedStreamBuffer>>,
    #[cfg(unix)] case_tracker: Option<&ResidentCaseTracker>,
) -> WorkerEvent {
    let kind = match response {
        ControlResponse::Completed {
            protocol_version,
            report_index,
            case_id,
            target,
            attempt,
            worker_generation: msg_gen,
            exit_code,
            mut stdout,
            mut stderr,
            mut stdout_truncated,
            mut stderr_truncated,
            released,
        } => {
            if protocol_version != PROTOCOL_VERSION {
                WorkerEventKind::Malformed {
                    detail: FrameError::UnsupportedProtocolVersion {
                        expected: PROTOCOL_VERSION,
                        got: protocol_version,
                    }
                    .to_string(),
                }
            } else {
                #[cfg(unix)]
                let case_capture = case_tracker
                    .map(|tracker| tracker.finish_case(Instant::now() + STREAM_DRAIN_GRACE));
                #[cfg(not(unix))]
                let case_capture: Option<
                    Option<super::stream_drain::StreamPairCapture>,
                > = None;
                match case_capture {
                    Some(Some(drained)) if drained.is_clean_eof() => WorkerEventKind::Completed {
                        identity: JobIdentity {
                            report_index,
                            case_id,
                            target,
                            attempt,
                            worker_generation: msg_gen,
                        },
                        outcome: WorkerOutcome {
                            exit_code,
                            streams: CapturedStreams {
                                stdout: drained.stdout.bytes,
                                stderr: drained.stderr.bytes,
                                stdout_truncated: drained.stdout.truncated,
                                stderr_truncated: drained.stderr.truncated,
                                stdout_discarded_bytes: drained.stdout.discarded_bytes,
                                stderr_discarded_bytes: drained.stderr.discarded_bytes,
                            },
                        },
                        released,
                    },
                    Some(Some(drained)) => WorkerEventKind::Exited {
                        exit_code: Some(exit_code),
                        signal: None,
                        detail: format!(
                            "resident case pipes unquiesced (stdout_eof={}, stderr_eof={})",
                            drained.stdout_drained, drained.stderr_drained
                        ),
                    },
                    Some(None) => WorkerEventKind::Exited {
                        exit_code: Some(exit_code),
                        signal: None,
                        detail: "missing active per-case stream drain for resident completion"
                            .to_owned(),
                    },
                    None => {
                        let mut stdout_discarded_bytes = 0_u64;
                        if stdout.len() > max_stdout_bytes {
                            stdout_discarded_bytes = (stdout.len() - max_stdout_bytes) as u64;
                            stdout.truncate(max_stdout_bytes);
                            stdout_truncated = true;
                        }
                        let mut stderr_discarded_bytes = 0_u64;
                        if let Ok(mut guard) = stderr_buf.lock() {
                            let captured = guard.finish();
                            if stderr.is_empty()
                                && (!captured.bytes.is_empty() || captured.truncated)
                            {
                                stderr = captured.bytes;
                                stderr_truncated |= captured.truncated;
                                stderr_discarded_bytes = captured.discarded_bytes;
                            }
                        }
                        WorkerEventKind::Completed {
                            identity: JobIdentity {
                                report_index,
                                case_id,
                                target,
                                attempt,
                                worker_generation: msg_gen,
                            },
                            outcome: WorkerOutcome {
                                exit_code,
                                streams: CapturedStreams {
                                    stdout,
                                    stderr,
                                    stdout_truncated,
                                    stderr_truncated,
                                    stdout_discarded_bytes,
                                    stderr_discarded_bytes,
                                },
                            },
                            released,
                        }
                    }
                }
            }
        }
        ControlResponse::Released {
            protocol_version,
            report_index,
            case_id,
            target,
            attempt,
            worker_generation: msg_gen,
        } => {
            if protocol_version != PROTOCOL_VERSION {
                WorkerEventKind::Malformed {
                    detail: FrameError::UnsupportedProtocolVersion {
                        expected: PROTOCOL_VERSION,
                        got: protocol_version,
                    }
                    .to_string(),
                }
            } else {
                WorkerEventKind::Released {
                    identity: JobIdentity {
                        report_index,
                        case_id,
                        target,
                        attempt,
                        worker_generation: msg_gen,
                    },
                }
            }
        }
    };
    WorkerEvent {
        slot,
        worker_generation,
        kind,
    }
}

#[cfg(unix)]
fn split_exit_status(status: ExitStatus) -> (Option<i32>, Option<i32>) {
    use std::os::unix::process::ExitStatusExt;
    (status.code(), status.signal())
}

#[cfg(not(unix))]
fn split_exit_status(status: ExitStatus) -> (Option<i32>, Option<i32>) {
    (status.code(), None)
}

/// Payload describing a single isolated command executed under [`ResidentSupervisor`].
#[derive(Clone, Debug)]
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct IsolatedCommandJob {
    pub(super) program: PathBuf,
    pub(super) args: Vec<String>,
    pub(super) env: Vec<(String, String)>,
}

/// [`WorkerBackend`] executing each job via [`isolation::run_isolated_job_spec`] so supervised
/// one-shot corpus jobs receive private temp storage, process-group cleanup, and resource limits.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) struct IsolatedCommandBackend {
    workspace_root: PathBuf,
    limits: ResourceLimits,
    events: Option<EventSender>,
    reports: Arc<Mutex<BTreeMap<usize, (ControlReport, isolation::CleanupReport)>>>,
    threads: Vec<JoinHandle<()>>,
}

#[cfg_attr(not(test), allow(dead_code))]
impl IsolatedCommandBackend {
    pub(super) fn new(workspace_root: PathBuf, limits: ResourceLimits) -> Self {
        Self {
            workspace_root,
            limits,
            events: None,
            reports: Arc::new(Mutex::new(BTreeMap::new())),
            threads: Vec::new(),
        }
    }

    /// Take recorded `(ControlReport, CleanupReport)` entries keyed by `report_index`.
    pub(super) fn take_reports(
        &mut self,
    ) -> BTreeMap<usize, (ControlReport, isolation::CleanupReport)> {
        match self.reports.lock() {
            Ok(mut guard) => std::mem::take(&mut *guard),
            Err(_) => BTreeMap::new(),
        }
    }
}

impl WorkerBackend<IsolatedCommandJob> for IsolatedCommandBackend {
    fn spawn(
        &mut self,
        _slot: usize,
        _worker_generation: u64,
        events: EventSender,
    ) -> Result<(), String> {
        self.events = Some(events);
        Ok(())
    }

    fn submit(
        &mut self,
        slot: usize,
        worker_generation: u64,
        job: &JobSpec<IsolatedCommandJob>,
    ) -> Result<(), String> {
        let Some(events) = self.events.clone() else {
            return Err("isolated backend not initialized".to_owned());
        };
        let workspace_root = self.workspace_root.clone();
        let mut limits = self.limits.clone();
        limits.wall_timeout = job.timeout;
        let report_index = job.report_index;
        let case_id = job.case_id.clone();
        let target = job.target.clone();
        let attempt = job.attempt;
        let spec_clone = JobSpec {
            report_index,
            case_id: case_id.clone(),
            target: target.clone(),
            attempt,
            fingerprint: job.fingerprint.clone(),
            timeout: job.timeout,
            workspace_dir: job.workspace_dir.clone(),
            payload: (),
        };
        let mut command = Command::new(&job.payload.program);
        command.args(&job.payload.args);
        for (k, v) in &job.payload.env {
            command.env(k, v);
        }
        let reports = Arc::clone(&self.reports);
        let handle = thread::spawn(move || {
            let event = match isolation::run_isolated_job_spec(
                &workspace_root,
                &spec_clone,
                &limits,
                &mut command,
            ) {
                Ok(run) => {
                    if let Ok(mut guard) = reports.lock() {
                        guard.insert(report_index, (run.controls, run.cleanup));
                    }
                    let kind = match run.outcome {
                        RunOutcome::Exited { code } => WorkerEventKind::Completed {
                            identity: JobIdentity {
                                report_index,
                                case_id,
                                target,
                                attempt,
                                worker_generation,
                            },
                            outcome: WorkerOutcome {
                                exit_code: code,
                                streams: CapturedStreams {
                                    stdout: run.stdout,
                                    stderr: run.stderr,
                                    stdout_truncated: run.stdout_truncated,
                                    stderr_truncated: run.stderr_truncated,
                                    stdout_discarded_bytes: run.stdout_discarded_bytes,
                                    stderr_discarded_bytes: run.stderr_discarded_bytes,
                                },
                            },
                            released: true,
                        },
                        RunOutcome::Signaled { signal } => WorkerEventKind::Exited {
                            exit_code: None,
                            signal: Some(signal),
                            detail: format!("terminated by signal {signal}"),
                        },
                        RunOutcome::TimedOut { limit } => WorkerEventKind::Exited {
                            exit_code: None,
                            signal: None,
                            detail: format!("timeout after {}ms", limit.as_millis()),
                        },
                        RunOutcome::MemoryLimitExceeded {
                            limit_bytes,
                            observed_bytes,
                        } => WorkerEventKind::Exited {
                            exit_code: None,
                            signal: None,
                            detail: format!(
                                "memory limit exceeded: {observed_bytes}B > {limit_bytes}B"
                            ),
                        },
                        RunOutcome::Unknown => WorkerEventKind::Exited {
                            exit_code: None,
                            signal: None,
                            detail: "isolated command exited with unknown status".to_owned(),
                        },
                    };
                    WorkerEvent {
                        slot,
                        worker_generation,
                        kind,
                    }
                }
                Err(error) => WorkerEvent {
                    slot,
                    worker_generation,
                    kind: WorkerEventKind::Exited {
                        exit_code: None,
                        signal: None,
                        detail: error.to_string(),
                    },
                },
            };
            let _sent = events.send(event);
        });
        self.threads.retain(|t| !t.is_finished());
        self.threads.push(handle);
        Ok(())
    }

    fn terminate(&mut self, _slot: usize, _worker_generation: u64) {}

    fn shutdown(&mut self, _slot: usize, _worker_generation: u64) {
        for handle in self.threads.drain(..) {
            drop(handle.join());
        }
    }
}

/// Kill the worker's process group (and direct PID) via the shared corpus isolation helper.
fn kill_process_group(leader: u32) {
    let _signaled = super::isolation::kill_process_group(leader);
}
