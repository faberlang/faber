//! Non-blocking Unix child-process supervision engine driven by `faber-channel-wire`.
//!
//! Each child runs in its own process group (`setpgid(0, 0)`) with non-blocking
//! stdout/stderr/stdin pipes, a bounded replay ring buffer, optional append-only
//! log file, crash tombstones, escalating `-pgid` tree teardown, and bounded
//! event-queue shedding (`lagged` accounting).
//!
//! Child exit notification uses `EVFILT_PROC(NOTE_EXIT)` + `EVFILT_SIGNAL(SIGCHLD)`
//! on macOS/BSD and `pidfd_open` + `epoll` on Linux, calling `waitpid(pid, WNOHANG)`
//! strictly on pool-owned PIDs so unrelated `std::process::Child` handles in the
//! same host process are never reaped prematurely.

#[cfg(test)]
#[path = "engine_test.rs"]
mod engine_test;

#[cfg(test)]
#[path = "readiness_test.rs"]
mod readiness_test;

use crate::deadline_heap::DeadlineHeap;
use crate::reactor_wake::{CommandReceiver, DrainOutcome};
#[cfg(test)]
use crate::readiness::HubStats;
use crate::readiness::{
    ReadinessHub, RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeBatch,
    WakeTarget,
};
use crate::value::Reply;
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::sys::{ignore_sigpipe, set_nonblocking};

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{self, Read, Write};
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::process::CommandExt;
use std::process::{ChildStderr, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const TOKEN_WAKE: u64 = 0;
const TOKEN_SIGCHLD: u64 = 1;
const KIND_SHIFT: u32 = 56;
const KIND_STDOUT: u64 = 1;
const KIND_STDERR: u64 = 2;
const KIND_STDIN: u64 = 3;
const KIND_PROC_EXIT: u64 = 4;

const EVENT_QUEUE_HIGH_WATER: usize = 1024 * 1024;
const STDERR_TAIL_CAP: usize = 1024;
const DEFAULT_TIMEOUT_GRACE_MS: u64 = 150;
const PENDING_REAP_POLL_MS: u64 = 5;
const MAX_REAP_RETRY_MS: u64 = 25;
const SLOT_MASK: u64 = (1u64 << KIND_SHIFT) - 1;

const fn reap_retry_delay(attempts: u8) -> Duration {
    let shift = if attempts > 3 { 3 } else { attempts };
    let ms = PENDING_REAP_POLL_MS.saturating_mul(1u64 << shift);
    let capped = if ms > MAX_REAP_RETRY_MS {
        MAX_REAP_RETRY_MS
    } else {
        ms
    };
    Duration::from_millis(capped)
}

fn duration_to_wait_ms(rem: Duration) -> u64 {
    if rem.is_zero() {
        return 0;
    }
    let ms = rem.as_millis();
    let rounded = if rem.subsec_nanos() % 1_000_000 != 0 {
        ms.saturating_add(1)
    } else {
        ms
    };
    u64::try_from(rounded).unwrap_or(u64::MAX)
}

/// Unique monotonic key identifying one spawned child instance.
///
/// Pairing `slot` with `generation` ensures timers scheduled for a retired or
/// replaced child cannot affect a later occupant of the same ID or slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ProcTimerKey {
    slot: u64,
    generation: u64,
}

/// Distinct monotonic timer categories managed by [`PoolEngine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ProcTimerKind {
    /// Initial run timeout that initiates graceful cancellation.
    Timeout,
    /// Post-cancel grace deadline that escalates to `-pgid` `SIGKILL`.
    Escalation,
    /// Post-exit retention deadline that removes an unacknowledged tombstone.
    Tombstone,
    /// Bounded fallback retry for `waitpid(pid, WNOHANG)` when OS exit
    /// notifications cannot reap immediately.
    ReapRetry,
}

#[cfg(test)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct TimerMetrics {
    deadline_visits: u64,
    dispatched: u64,
    stale_ignored: u64,
    timeout_fires: u64,
    escalation_fires: u64,
    tombstone_fires: u64,
    reap_retry_fires: u64,
}

const fn make_token(kind: u64, id: u64) -> u64 {
    (kind << KIND_SHIFT) | (id & ((1u64 << KIND_SHIFT) - 1))
}

const fn split_token(token: u64) -> (u64, u64) {
    (token >> KIND_SHIFT, token & ((1u64 << KIND_SHIFT) - 1))
}

fn now_epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| i64::try_from(d.as_millis()).unwrap_or(i64::MAX))
}

/// Parameters for spawning one supervised child inside the pool.
pub(super) struct SpawnSpec {
    pub id: String,
    pub spec_hash: String,
    pub argv: Vec<String>,
    pub cwd: Option<String>,
    pub env: Vec<(String, String)>,
    pub timeout_ms: i64,
    pub ring_bytes: usize,
    pub tombstone_ms: u64,
    pub log_path: Option<String>,
    pub replace_exited: bool,
}

/// Commands sent from calling threads into the supervisor reactor thread.
pub(super) enum PoolCmd {
    Spawn {
        spec: SpawnSpec,
        tx: mpsc::Sender<Result<Reply, String>>,
    },
    List {
        tx: mpsc::Sender<Reply>,
    },
    Replay {
        id: String,
        after_seq: u32,
        tx: mpsc::Sender<Result<Reply, String>>,
    },
    SendStdin {
        id: String,
        data: Vec<u8>,
        tx: mpsc::Sender<Result<(), String>>,
    },
    SendEof {
        id: String,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Signal {
        id: String,
        signal: i32,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Cancel {
        id: String,
        grace_ms: u64,
        tx: mpsc::Sender<Result<Reply, String>>,
    },
    Ack {
        id: String,
        tx: mpsc::Sender<Result<i64, String>>,
    },
    Shutdown {
        kill_children: bool,
        tx: mpsc::Sender<()>,
    },
}

/// Bounded event queue shared between the reactor thread and callers calling `next_events`.
pub(super) struct EventQueue {
    items: VecDeque<(Reply, usize)>,
    queued_bytes: usize,
    readiness: ReadinessHub<()>,
}

impl EventQueue {
    pub(super) fn new() -> Self {
        Self {
            items: VecDeque::new(),
            queued_bytes: 0,
            readiness: ReadinessHub::new(),
        }
    }

    pub(super) fn can_accept_stream(&self) -> bool {
        self.queued_bytes < EVENT_QUEUE_HIGH_WATER
    }

    pub(super) fn push(&mut self, item: Reply, approx_bytes: usize) {
        self.queued_bytes = self.queued_bytes.saturating_add(approx_bytes);
        self.items.push_back((item, approx_bytes));
    }

    pub(super) fn pop_batch(&mut self, max_batch: usize) -> Vec<Reply> {
        let take = max_batch.max(1).min(self.items.len());
        let mut out = Vec::with_capacity(take);
        for _ in 0..take {
            if let Some((item, sz)) = self.items.pop_front() {
                self.queued_bytes = self.queued_bytes.saturating_sub(sz);
                out.push(item);
            }
        }
        if self.items.is_empty() && self.items.capacity() > 4096 {
            self.items.shrink_to(1024);
        }
        out
    }

    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.items.clear();
        self.queued_bytes = 0;
    }

    /// Subscribe to queue readiness while holding the `EventQueue` mutex.
    pub(super) fn subscribe(
        &mut self,
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> RegisterStatus {
        let is_ready_now = !self.items.is_empty();
        self.readiness
            .register_and_recheck((), mode, target, is_ready_now)
    }

    /// Re-arm a persistent subscription while holding the `EventQueue` mutex.
    pub(super) fn rearm(&mut self, lease: SubscriptionLease) -> RearmStatus {
        let is_ready_now = !self.items.is_empty();
        self.readiness.rearm(lease, is_ready_now)
    }

    /// Cancel a live readiness subscription while holding the `EventQueue` mutex.
    pub(super) fn cancel(&mut self, lease: SubscriptionLease) -> bool {
        self.readiness.cancel(lease)
    }

    /// Collect wake tickets for armed subscribers; flush strictly after unlocking.
    pub(super) fn collect_ready(&mut self, batch: &mut WakeBatch) -> usize {
        self.readiness.collect_key(&(), batch)
    }

    /// Close the current readiness hub epoch and rotate to a fresh hub so the
    /// persistent singleton pool stays usable across shutdown/reset boundaries
    /// while stale leases from the prior epoch are rejected by `hub_id`.
    /// Flush `batch` strictly after unlocking.
    pub(super) fn close_and_reset_readiness(&mut self, batch: &mut WakeBatch) -> usize {
        let mut old_hub = std::mem::replace(&mut self.readiness, ReadinessHub::new());
        old_hub.close(batch)
    }

    #[cfg(test)]
    pub(super) const fn readiness_stats(&self) -> HubStats {
        self.readiness.stats()
    }
}

struct RingChunk {
    seq: u32,
    stream: &'static str,
    data: Vec<u8>,
}

enum ProcState {
    Running,
    Cancelling {
        kill_at: Option<Instant>,
    },
    Exited {
        exit_code: i64,
        signal: i64,
        exited_ms: i64,
    },
}

struct ManagedProc {
    id: String,
    spec_hash: String,
    generation: u64,
    pid: i32,
    pgid: i32,
    stdin: Option<ChildStdin>,
    stdin_queue: VecDeque<u8>,
    stdin_eof: bool,
    stdin_write_armed: bool,
    stdout: Option<ChildStdout>,
    stderr: Option<ChildStderr>,
    state: ProcState,
    was_cancelled: bool,
    reap_retry_armed: bool,
    reap_retry_attempts: u8,
    tombstone_ms: u64,
    started_ms: i64,
    seq_lo: u32,
    seq_hi: u32,
    ring: VecDeque<RingChunk>,
    ring_bytes: usize,
    ring_limit: usize,
    dropped_bytes: u64,
    stderr_tail: VecDeque<u8>,
    log_file: Option<File>,
    lagged_bytes: u64,
    lagged_chunks: u64,
}

impl ManagedProc {
    const fn timer_key(&self, slot: u64) -> ProcTimerKey {
        ProcTimerKey {
            slot,
            generation: self.generation,
        }
    }

    const fn is_exited(&self) -> bool {
        matches!(self.state, ProcState::Exited { .. })
    }

    fn summary_reply(&self) -> Reply {
        let (state_str, exit_code, signal, exited_ms) = match &self.state {
            ProcState::Running => ("running", -1, 0, 0),
            ProcState::Cancelling { .. } => ("cancelling", -1, 0, 0),
            ProcState::Exited {
                exit_code,
                signal,
                exited_ms,
                ..
            } => ("exited", *exit_code, *signal, *exited_ms),
        };
        let tail_bytes: Vec<u8> = self.stderr_tail.iter().copied().collect();
        let stderr_tail = String::from_utf8_lossy(&tail_bytes).into_owned();
        Reply::Map(vec![
            ("id".to_owned(), Reply::Str(self.id.clone())),
            ("spec_hash".to_owned(), Reply::Str(self.spec_hash.clone())),
            ("pid".to_owned(), Reply::Int(i64::from(self.pid))),
            ("pgid".to_owned(), Reply::Int(i64::from(self.pgid))),
            ("state".to_owned(), Reply::Str(state_str.to_owned())),
            ("exit_code".to_owned(), Reply::Int(exit_code)),
            ("signal".to_owned(), Reply::Int(signal)),
            ("started_ms".to_owned(), Reply::Int(self.started_ms)),
            ("exited_ms".to_owned(), Reply::Int(exited_ms)),
            ("seq_lo".to_owned(), Reply::Int(i64::from(self.seq_lo))),
            ("seq_hi".to_owned(), Reply::Int(i64::from(self.seq_hi))),
            (
                "dropped_bytes".to_owned(),
                Reply::Int(i64::try_from(self.dropped_bytes).unwrap_or(i64::MAX)),
            ),
            ("stderr_tail".to_owned(), Reply::Str(stderr_tail)),
        ])
    }

    fn record_chunk(&mut self, stream: &'static str, data: Vec<u8>) -> u32 {
        self.seq_hi = self.seq_hi.wrapping_add(1);
        let seq = self.seq_hi;
        if let Some(ref mut log) = self.log_file {
            drop(log.write_all(&data));
        }
        if stream == "stderr" {
            for &b in &data {
                self.stderr_tail.push_back(b);
            }
            while self.stderr_tail.len() > STDERR_TAIL_CAP {
                self.stderr_tail.pop_front();
            }
        }
        self.ring_bytes = self.ring_bytes.saturating_add(data.len());
        self.ring.push_back(RingChunk { seq, stream, data });
        while self.ring_bytes > self.ring_limit && self.ring.len() > 1 {
            if let Some(old) = self.ring.pop_front() {
                self.ring_bytes = self.ring_bytes.saturating_sub(old.data.len());
                self.dropped_bytes = self
                    .dropped_bytes
                    .saturating_add(u64::try_from(old.data.len()).unwrap_or(0));
            }
        }
        self.seq_lo = self.ring.front().map_or(self.seq_hi, |c| c.seq);
        seq
    }
}

struct PoolEngine {
    reactor: Reactor,
    events: Arc<(Mutex<EventQueue>, Condvar)>,
    wake_batch: WakeBatch,
    procs: HashMap<u64, ManagedProc>,
    id_to_slot: HashMap<String, u64>,
    pending_reap: HashSet<u64>,
    deadlines: DeadlineHeap<ProcTimerKey, ProcTimerKind>,
    next_slot: u64,
    next_generation: u64,
    #[cfg(test)]
    timer_metrics: TimerMetrics,
}

impl PoolEngine {
    fn new(wake_rx: RawFd, events: Arc<(Mutex<EventQueue>, Condvar)>) -> io::Result<Self> {
        let mut reactor = Reactor::new()?;
        reactor.add_read(wake_rx, TOKEN_WAKE)?;
        // Best-effort SIGCHLD subscription complements EVFILT_PROC on macOS/BSD.
        drop(reactor.add_sigchld(TOKEN_SIGCHLD));
        Ok(Self {
            reactor,
            events,
            wake_batch: WakeBatch::new(),
            procs: HashMap::new(),
            id_to_slot: HashMap::new(),
            pending_reap: HashSet::new(),
            deadlines: DeadlineHeap::new(),
            next_slot: 1,
            next_generation: 1,
            #[cfg(test)]
            timer_metrics: TimerMetrics::default(),
        })
    }

    const fn alloc_slot(&mut self) -> u64 {
        let slot = self.next_slot;
        let next = self.next_slot.wrapping_add(1) & SLOT_MASK;
        self.next_slot = if next == 0 { 1 } else { next };
        slot
    }

    const fn alloc_generation(&mut self) -> u64 {
        let generation = self.next_generation;
        self.next_generation = self.next_generation.wrapping_add(1);
        if self.next_generation == 0 {
            self.next_generation = 1;
        }
        generation
    }

    fn cancel_all_timers(&mut self, key: ProcTimerKey) {
        self.deadlines.cancel(key, ProcTimerKind::Timeout);
        self.deadlines.cancel(key, ProcTimerKind::Escalation);
        self.deadlines.cancel(key, ProcTimerKind::Tombstone);
        self.deadlines.cancel(key, ProcTimerKind::ReapRetry);
    }

    fn retire_slot(&mut self, slot: u64) -> Option<ManagedProc> {
        self.pending_reap.remove(&slot);
        let mut proc = self.procs.remove(&slot)?;
        if self.id_to_slot.get(&proc.id).copied() == Some(slot) {
            self.id_to_slot.remove(&proc.id);
        }
        self.cancel_all_timers(proc.timer_key(slot));
        proc.reap_retry_armed = false;
        if let Some(f) = proc.stdin.take()
            && proc.stdin_write_armed
        {
            drop(
                self.reactor
                    .set_write(f.as_raw_fd(), make_token(KIND_STDIN, slot), false),
            );
            proc.stdin_write_armed = false;
        }
        if let Some(f) = proc.stdout.take() {
            self.reactor.del_read(f.as_raw_fd());
        }
        if let Some(f) = proc.stderr.take() {
            self.reactor.del_read(f.as_raw_fd());
        }
        if !proc.is_exited() && proc.pid > 0 {
            self.reactor.del_proc_exit(proc.pid);
        }
        Some(proc)
    }

    fn next_wait_timeout_ms(&mut self, now: Instant) -> Option<u64> {
        self.deadlines
            .next_deadline()
            .map(|deadline| duration_to_wait_ms(deadline.saturating_duration_since(now)))
    }

    fn push_control_events(&mut self, lagged: Option<Reply>, exit: Reply) {
        let (lock, cvar) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(lag) = lagged {
            guard.push(lag, 128);
        }
        guard.push(exit, 128);
        guard.collect_ready(&mut self.wake_batch);
        cvar.notify_all();
        drop(guard);
        self.wake_batch.flush();
    }

    fn emit_stream_chunk(&mut self, slot: u64, stream_name: &'static str, data: Vec<u8>) {
        let data_len = u64::try_from(data.len()).unwrap_or(0);
        let data_bytes = data.len();
        let Some(proc) = self.procs.get_mut(&slot) else {
            return;
        };
        let seq = proc.record_chunk(stream_name, data.clone());
        let id = proc.id.clone();

        let (lock, cvar) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.can_accept_stream() {
            proc.lagged_bytes = proc.lagged_bytes.saturating_add(data_len);
            proc.lagged_chunks = proc.lagged_chunks.saturating_add(1);
            return;
        }
        if proc.lagged_bytes > 0 {
            let lag = Reply::Map(vec![
                ("id".to_owned(), Reply::Str(id.clone())),
                ("stream".to_owned(), Reply::Str("lagged".to_owned())),
                ("seq".to_owned(), Reply::Int(i64::from(seq))),
                (
                    "dropped_bytes".to_owned(),
                    Reply::Int(i64::try_from(proc.lagged_bytes).unwrap_or(i64::MAX)),
                ),
                (
                    "dropped_chunks".to_owned(),
                    Reply::Int(i64::try_from(proc.lagged_chunks).unwrap_or(i64::MAX)),
                ),
            ]);
            guard.push(lag, 128);
            proc.lagged_bytes = 0;
            proc.lagged_chunks = 0;
        }
        let item = Reply::Map(vec![
            ("id".to_owned(), Reply::Str(id)),
            ("stream".to_owned(), Reply::Str(stream_name.to_owned())),
            ("seq".to_owned(), Reply::Int(i64::from(seq))),
            ("data".to_owned(), Reply::Bytes(data)),
        ]);
        guard.push(item, data_bytes.saturating_add(128));
        guard.collect_ready(&mut self.wake_batch);
        cvar.notify_all();
        drop(guard);
        self.wake_batch.flush();
    }

    fn spawn_proc(&mut self, spec: SpawnSpec) -> Result<Reply, String> {
        if spec.id.is_empty() {
            return Err("empty process id".to_owned());
        }
        let Some(program) = spec.argv.first().filter(|p| !p.is_empty()) else {
            return Err("empty argv".to_owned());
        };
        if let Some(&existing_slot) = self.id_to_slot.get(&spec.id) {
            if let Some(existing) = self.procs.get(&existing_slot) {
                if !existing.is_exited() {
                    return Err(format!("already_running: {}", spec.id));
                }
                if !spec.replace_exited {
                    return Err(format!("tombstone_unacked: {}", spec.id));
                }
            }
            drop(self.retire_slot(existing_slot));
        }

        let log_file = match &spec.log_path {
            Some(path) if !path.is_empty() => Some(
                OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(path)
                    .map_err(|err| format!("open log_path {path}: {err}"))?,
            ),
            _ => None,
        };

        let mut cmd = Command::new(program);
        cmd.args(&spec.argv[1..]);
        cmd.stdin(Stdio::piped());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());
        if let Some(ref cwd) = spec.cwd
            && !cwd.is_empty()
        {
            cmd.current_dir(cwd);
        }
        for (k, v) in &spec.env {
            cmd.env(k, v);
        }
        cmd.process_group(0);
        #[cfg(target_os = "linux")]
        // SAFETY: `pre_exec` only calls async-signal-safe `sigemptyset`/`sigaddset`/`sigprocmask`.
        unsafe {
            cmd.pre_exec(|| {
                let mut set: libc::sigset_t = std::mem::zeroed();
                libc::sigemptyset(&raw mut set);
                libc::sigaddset(&raw mut set, libc::SIGCHLD);
                libc::sigprocmask(libc::SIG_UNBLOCK, &raw const set, std::ptr::null_mut());
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .map_err(|err| format!("spawn {program}: {err}"))?;
        let pid = i32::try_from(child.id()).map_err(|_| "pid out of i32 range".to_owned())?;
        let pgid = pid;
        let slot = self.alloc_slot();
        let generation = self.alloc_generation();

        let stdin = child.stdin.take();
        let stdout = child.stdout.take();
        let stderr = child.stderr.take();
        // Drop wrapper without waiting; `waitpid(pid, WNOHANG)` owns reaping for `slot`.
        drop(child);

        if let Some(ref f) = stdin {
            drop(set_nonblocking(f.as_raw_fd()));
        }
        if let Some(ref f) = stdout {
            drop(set_nonblocking(f.as_raw_fd()));
            drop(
                self.reactor
                    .add_read(f.as_raw_fd(), make_token(KIND_STDOUT, slot)),
            );
        }
        if let Some(ref f) = stderr {
            drop(set_nonblocking(f.as_raw_fd()));
            drop(
                self.reactor
                    .add_read(f.as_raw_fd(), make_token(KIND_STDERR, slot)),
            );
        }

        let now = Instant::now();
        let timeout_at = u64::try_from(spec.timeout_ms)
            .ok()
            .map(|ms| now + Duration::from_millis(ms));

        let proc = ManagedProc {
            id: spec.id.clone(),
            spec_hash: spec.spec_hash,
            generation,
            pid,
            pgid,
            stdin,
            stdin_queue: VecDeque::new(),
            stdin_eof: false,
            stdin_write_armed: false,
            stdout,
            stderr,
            state: ProcState::Running,
            was_cancelled: false,
            reap_retry_armed: false,
            reap_retry_attempts: 0,
            tombstone_ms: spec.tombstone_ms,
            started_ms: now_epoch_ms(),
            seq_lo: 0,
            seq_hi: 0,
            ring: VecDeque::new(),
            ring_bytes: 0,
            ring_limit: spec.ring_bytes.max(1024),
            dropped_bytes: 0,
            stderr_tail: VecDeque::new(),
            log_file,
            lagged_bytes: 0,
            lagged_chunks: 0,
        };
        let key = proc.timer_key(slot);
        let reply = proc.summary_reply();
        self.id_to_slot.insert(spec.id, slot);
        self.procs.insert(slot, proc);
        if let Some(deadline) = timeout_at {
            self.deadlines
                .schedule(key, ProcTimerKind::Timeout, deadline);
        }

        if self
            .reactor
            .add_proc_exit(pid, make_token(KIND_PROC_EXIT, slot))
            .is_err()
        {
            // Either the child exited before registration completed or OS exit
            // notifications are unavailable: try reaping immediately, and fall
            // back to bounded per-PID retry only if it is still running.
            self.reap_slot(slot, now);
        }
        Ok(reply)
    }

    fn begin_cancel(&mut self, slot: u64, grace_ms: u64, now: Instant) -> Result<Reply, String> {
        let Some(proc) = self.procs.get_mut(&slot) else {
            return Err("unknown process".to_owned());
        };
        match proc.state {
            ProcState::Exited { .. } => Ok(proc.summary_reply()),
            ProcState::Cancelling { kill_at: None } => {
                proc.was_cancelled = true;
                let summary = proc.summary_reply();
                self.mark_pending_reap(slot, now);
                Ok(summary)
            }
            ProcState::Running | ProcState::Cancelling { kill_at: Some(_) } => {
                let key = proc.timer_key(slot);
                let pgid = proc.pgid;
                let pid = proc.pid;
                proc.was_cancelled = true;
                self.deadlines.cancel(key, ProcTimerKind::Timeout);
                if grace_ms == 0 {
                    send_pgid_signal(pgid, pid, libc::SIGKILL);
                    self.deadlines.cancel(key, ProcTimerKind::Escalation);
                    proc.state = ProcState::Cancelling { kill_at: None };
                    let summary = proc.summary_reply();
                    self.mark_pending_reap(slot, now);
                    Ok(summary)
                } else {
                    send_pgid_signal(pgid, pid, libc::SIGTERM);
                    let kill_at = now + Duration::from_millis(grace_ms);
                    proc.state = ProcState::Cancelling {
                        kill_at: Some(kill_at),
                    };
                    self.deadlines
                        .schedule(key, ProcTimerKind::Escalation, kill_at);
                    Ok(proc.summary_reply())
                }
            }
        }
    }

    fn drain_pipe(&mut self, slot: u64, is_stderr: bool, drain_all: bool) {
        let mut chunks: Vec<Vec<u8>> = Vec::new();
        let mut hit_eof = false;
        {
            let Some(proc) = self.procs.get_mut(&slot) else {
                return;
            };
            let mut total_read = 0usize;
            let cap = if drain_all { usize::MAX } else { 64 * 1024 };
            let mut buf = [0u8; 16 * 1024];
            while total_read < cap {
                let res = if is_stderr {
                    match proc.stderr.as_mut() {
                        Some(reader) => reader.read(&mut buf),
                        None => break,
                    }
                } else {
                    match proc.stdout.as_mut() {
                        Some(reader) => reader.read(&mut buf),
                        None => break,
                    }
                };
                match res {
                    Ok(0) => {
                        hit_eof = true;
                        break;
                    }
                    Ok(n) => {
                        total_read = total_read.saturating_add(n);
                        chunks.push(buf[..n].to_vec());
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                    Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                    Err(_) => {
                        hit_eof = true;
                        break;
                    }
                }
            }
            if hit_eof {
                if is_stderr {
                    if let Some(f) = proc.stderr.take() {
                        self.reactor.del_read(f.as_raw_fd());
                    }
                } else if let Some(f) = proc.stdout.take() {
                    self.reactor.del_read(f.as_raw_fd());
                }
            }
        }
        let stream_name = if is_stderr { "stderr" } else { "stdout" };
        for data in chunks {
            self.emit_stream_chunk(slot, stream_name, data);
        }
    }

    fn flush_stdin(&mut self, slot: u64) {
        let Some(proc) = self.procs.get_mut(&slot) else {
            return;
        };
        let Some(mut stdin) = proc.stdin.take() else {
            return;
        };
        let fd = stdin.as_raw_fd();
        let mut closed = false;
        while !proc.stdin_queue.is_empty() {
            let (slice, _) = proc.stdin_queue.as_slices();
            match stdin.write(slice) {
                Ok(0) => {
                    closed = true;
                    break;
                }
                Ok(n) => {
                    proc.stdin_queue.drain(..n);
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    closed = true;
                    break;
                }
            }
        }
        if closed || (proc.stdin_eof && proc.stdin_queue.is_empty()) {
            if proc.stdin_write_armed {
                drop(
                    self.reactor
                        .set_write(fd, make_token(KIND_STDIN, slot), false),
                );
                proc.stdin_write_armed = false;
            }
            drop(stdin);
        } else {
            let need_write = !proc.stdin_queue.is_empty();
            if need_write != proc.stdin_write_armed {
                drop(
                    self.reactor
                        .set_write(fd, make_token(KIND_STDIN, slot), need_write),
                );
                proc.stdin_write_armed = need_write;
            }
            proc.stdin = Some(stdin);
        }
    }

    fn mark_pending_reap(&mut self, slot: u64, now: Instant) {
        let Some(proc) = self.procs.get_mut(&slot) else {
            return;
        };
        if proc.is_exited() {
            return;
        }
        self.pending_reap.insert(slot);
        if !proc.reap_retry_armed {
            let key = proc.timer_key(slot);
            let delay = reap_retry_delay(proc.reap_retry_attempts);
            self.deadlines
                .schedule(key, ProcTimerKind::ReapRetry, now + delay);
            proc.reap_retry_armed = true;
        }
    }

    fn try_reap_without_retry(&mut self, slot: u64, now: Instant) -> bool {
        let Some(pid) = self
            .procs
            .get(&slot)
            .and_then(|p| if p.is_exited() { None } else { Some(p.pid) })
        else {
            self.pending_reap.remove(&slot);
            return true;
        };
        if pid <= 0 {
            return false;
        }
        let mut raw_status: libc::c_int = 0;
        // SAFETY: `waitpid` targets the exact pool-owned `pid` with `WNOHANG`.
        let rc = unsafe { libc::waitpid(pid, &raw mut raw_status, libc::WNOHANG) };
        if rc == pid {
            self.pending_reap.remove(&slot);
            self.reactor.del_proc_exit(pid);
            let (exit_code, signal) = if libc::WIFEXITED(raw_status) {
                (i64::from(libc::WEXITSTATUS(raw_status)), 0)
            } else if libc::WIFSIGNALED(raw_status) {
                (-1, i64::from(libc::WTERMSIG(raw_status)))
            } else {
                (-1, 0)
            };
            self.finish_reaped_slot(slot, exit_code, signal, now);
            true
        } else if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::ECHILD) {
                self.pending_reap.remove(&slot);
                self.reactor.del_proc_exit(pid);
                self.finish_reaped_slot(slot, -1, 0, now);
                return true;
            }
            false
        } else {
            false
        }
    }

    fn reap_slot(&mut self, slot: u64, now: Instant) -> bool {
        if self.try_reap_without_retry(slot, now) {
            return true;
        }
        // If `rc == 0`, XNU may have delivered `NOTE_EXIT` before `SZOMB`, or
        // `add_proc_exit` could not attach; keep only this slot pending with a
        // bounded fallback timer.
        self.mark_pending_reap(slot, now);
        false
    }

    fn reap_pending(&mut self, now: Instant) {
        self.reactor.drain_sigchld();
        if self.pending_reap.is_empty() {
            return;
        }
        let candidates: Vec<u64> = self.pending_reap.iter().copied().collect();
        for slot in candidates {
            self.reap_slot(slot, now);
        }
    }

    fn finish_reaped_slot(&mut self, slot: u64, exit_code: i64, signal: i64, now: Instant) {
        if self.procs.get(&slot).is_none_or(ManagedProc::is_exited) {
            return;
        }
        self.drain_pipe(slot, false, true);
        self.drain_pipe(slot, true, true);

        let (id, pid, seq, lagged_bytes, lagged_chunks) = {
            let Some(proc) = self.procs.get_mut(&slot) else {
                return;
            };
            let key = proc.timer_key(slot);
            if proc.was_cancelled {
                send_pgid_signal(proc.pgid, proc.pid, libc::SIGKILL);
            }
            if let Some(f) = proc.stdin.take()
                && proc.stdin_write_armed
            {
                drop(
                    self.reactor
                        .set_write(f.as_raw_fd(), make_token(KIND_STDIN, slot), false),
                );
                proc.stdin_write_armed = false;
            }
            if let Some(f) = proc.stdout.take() {
                self.reactor.del_read(f.as_raw_fd());
            }
            if let Some(f) = proc.stderr.take() {
                self.reactor.del_read(f.as_raw_fd());
            }
            let exited_ms = now_epoch_ms();
            let tombstone_at = now + Duration::from_millis(proc.tombstone_ms);
            proc.state = ProcState::Exited {
                exit_code,
                signal,
                exited_ms,
            };
            proc.reap_retry_armed = false;
            self.pending_reap.remove(&slot);
            self.deadlines.cancel(key, ProcTimerKind::Timeout);
            self.deadlines.cancel(key, ProcTimerKind::Escalation);
            self.deadlines.cancel(key, ProcTimerKind::ReapRetry);
            self.deadlines
                .schedule(key, ProcTimerKind::Tombstone, tombstone_at);
            proc.seq_hi = proc.seq_hi.wrapping_add(1);
            let lb = proc.lagged_bytes;
            let lc = proc.lagged_chunks;
            proc.lagged_bytes = 0;
            proc.lagged_chunks = 0;
            (proc.id.clone(), proc.pid, proc.seq_hi, lb, lc)
        };

        let lagged = (lagged_bytes > 0).then(|| {
            Reply::Map(vec![
                ("id".to_owned(), Reply::Str(id.clone())),
                ("stream".to_owned(), Reply::Str("lagged".to_owned())),
                ("seq".to_owned(), Reply::Int(i64::from(seq))),
                (
                    "dropped_bytes".to_owned(),
                    Reply::Int(i64::try_from(lagged_bytes).unwrap_or(i64::MAX)),
                ),
                (
                    "dropped_chunks".to_owned(),
                    Reply::Int(i64::try_from(lagged_chunks).unwrap_or(i64::MAX)),
                ),
            ])
        });
        let exit = Reply::Map(vec![
            ("id".to_owned(), Reply::Str(id)),
            ("stream".to_owned(), Reply::Str("exit".to_owned())),
            ("seq".to_owned(), Reply::Int(i64::from(seq))),
            ("exit_code".to_owned(), Reply::Int(exit_code)),
            ("signal".to_owned(), Reply::Int(signal)),
            ("pid".to_owned(), Reply::Int(i64::from(pid))),
        ]);
        self.push_control_events(lagged, exit);
    }

    fn process_timers(&mut self, now: Instant) -> usize {
        let expired = self.deadlines.pop_expired(now);
        let visited = expired.len();
        #[cfg(test)]
        {
            self.timer_metrics.deadline_visits = self
                .timer_metrics
                .deadline_visits
                .saturating_add(u64::try_from(visited).unwrap_or(u64::MAX));
        }
        for (key, kind) in expired {
            self.handle_timer(key, kind, now);
        }
        visited
    }

    fn handle_timer(&mut self, key: ProcTimerKey, kind: ProcTimerKind, now: Instant) {
        let matches_generation = self
            .procs
            .get(&key.slot)
            .is_some_and(|proc| proc.generation == key.generation);
        if !matches_generation {
            #[cfg(test)]
            {
                self.timer_metrics.stale_ignored =
                    self.timer_metrics.stale_ignored.saturating_add(1);
            }
            return;
        }
        #[cfg(test)]
        {
            self.timer_metrics.dispatched = self.timer_metrics.dispatched.saturating_add(1);
        }
        match kind {
            ProcTimerKind::Timeout => {
                let is_running = self
                    .procs
                    .get(&key.slot)
                    .is_some_and(|proc| matches!(proc.state, ProcState::Running));
                if !is_running {
                    #[cfg(test)]
                    {
                        self.timer_metrics.stale_ignored =
                            self.timer_metrics.stale_ignored.saturating_add(1);
                    }
                    return;
                }
                #[cfg(test)]
                {
                    self.timer_metrics.timeout_fires =
                        self.timer_metrics.timeout_fires.saturating_add(1);
                }
                // Check whether the child already exited at its deadline before signalling.
                if self.try_reap_without_retry(key.slot, now) {
                    return;
                }
                drop(self.begin_cancel(key.slot, DEFAULT_TIMEOUT_GRACE_MS, now));
            }
            ProcTimerKind::Escalation => {
                let target = self.procs.get(&key.slot).and_then(|proc| match proc.state {
                    ProcState::Cancelling { kill_at: Some(at) } if now >= at => {
                        Some((proc.pgid, proc.pid))
                    }
                    _ => None,
                });
                let Some((pgid, pid)) = target else {
                    #[cfg(test)]
                    {
                        self.timer_metrics.stale_ignored =
                            self.timer_metrics.stale_ignored.saturating_add(1);
                    }
                    return;
                };
                #[cfg(test)]
                {
                    self.timer_metrics.escalation_fires =
                        self.timer_metrics.escalation_fires.saturating_add(1);
                }
                if self.try_reap_without_retry(key.slot, now) {
                    return;
                }
                if let Some(proc) = self.procs.get_mut(&key.slot) {
                    proc.state = ProcState::Cancelling { kill_at: None };
                }
                send_pgid_signal(pgid, pid, libc::SIGKILL);
                self.mark_pending_reap(key.slot, now);
            }
            ProcTimerKind::Tombstone => {
                let is_exited = self
                    .procs
                    .get(&key.slot)
                    .is_some_and(ManagedProc::is_exited);
                if !is_exited {
                    #[cfg(test)]
                    {
                        self.timer_metrics.stale_ignored =
                            self.timer_metrics.stale_ignored.saturating_add(1);
                    }
                    return;
                }
                #[cfg(test)]
                {
                    self.timer_metrics.tombstone_fires =
                        self.timer_metrics.tombstone_fires.saturating_add(1);
                }
                drop(self.retire_slot(key.slot));
            }
            ProcTimerKind::ReapRetry => {
                let should_retry = self.procs.get_mut(&key.slot).is_some_and(|proc| {
                    proc.reap_retry_armed = false;
                    !proc.is_exited() && self.pending_reap.contains(&key.slot)
                });
                if !should_retry {
                    #[cfg(test)]
                    {
                        self.timer_metrics.stale_ignored =
                            self.timer_metrics.stale_ignored.saturating_add(1);
                    }
                    return;
                }
                #[cfg(test)]
                {
                    self.timer_metrics.reap_retry_fires =
                        self.timer_metrics.reap_retry_fires.saturating_add(1);
                }
                if self.try_reap_without_retry(key.slot, now) {
                    return;
                }
                if let Some(proc) = self.procs.get_mut(&key.slot) {
                    proc.reap_retry_attempts = proc.reap_retry_attempts.saturating_add(1);
                    let delay = reap_retry_delay(proc.reap_retry_attempts);
                    self.deadlines
                        .schedule(key, ProcTimerKind::ReapRetry, now + delay);
                    proc.reap_retry_armed = true;
                }
            }
        }
    }

    fn shutdown_all(&mut self, kill_children: bool) {
        let procs = std::mem::take(&mut self.procs);
        for (slot, mut proc) in procs {
            if let Some(f) = proc.stdin.take()
                && proc.stdin_write_armed
            {
                drop(
                    self.reactor
                        .set_write(f.as_raw_fd(), make_token(KIND_STDIN, slot), false),
                );
                proc.stdin_write_armed = false;
            }
            if let Some(f) = proc.stdout.take() {
                self.reactor.del_read(f.as_raw_fd());
            }
            if let Some(f) = proc.stderr.take() {
                self.reactor.del_read(f.as_raw_fd());
            }
            if proc.pid > 0 {
                self.reactor.del_proc_exit(proc.pid);
            }
            if kill_children && !proc.is_exited() && proc.pid > 0 {
                send_pgid_signal(proc.pgid, proc.pid, libc::SIGKILL);
                let mut status: libc::c_int = 0;
                // SAFETY: reap our own freshly killed pool child synchronously during reset.
                unsafe {
                    libc::waitpid(proc.pid, &raw mut status, 0);
                }
            }
        }
        self.id_to_slot.clear();
        self.pending_reap.clear();
        self.deadlines = DeadlineHeap::new();
        let (lock, cvar) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.clear();
        guard.close_and_reset_readiness(&mut self.wake_batch);
        cvar.notify_all();
        drop(guard);
        self.wake_batch.flush();
    }

    fn handle_cmd(&mut self, cmd: PoolCmd) {
        match cmd {
            PoolCmd::Spawn { spec, tx } => {
                drop(tx.send(self.spawn_proc(spec)));
            }
            PoolCmd::List { tx } => {
                let mut rows: Vec<(String, Reply)> = self
                    .procs
                    .values()
                    .map(|p| (p.id.clone(), p.summary_reply()))
                    .collect();
                rows.sort_by(|a, b| a.0.cmp(&b.0));
                drop(tx.send(Reply::List(rows.into_iter().map(|(_, r)| r).collect())));
            }
            PoolCmd::Replay { id, after_seq, tx } => {
                let res = self
                    .id_to_slot
                    .get(&id)
                    .and_then(|s| self.procs.get(s))
                    .map_or_else(
                        || Err(format!("unknown process: {id}")),
                        |proc| {
                            let chunks = proc
                                .ring
                                .iter()
                                .filter(|c| c.seq > after_seq)
                                .map(|c| {
                                    Reply::Map(vec![
                                        ("id".to_owned(), Reply::Str(proc.id.clone())),
                                        ("stream".to_owned(), Reply::Str(c.stream.to_owned())),
                                        ("seq".to_owned(), Reply::Int(i64::from(c.seq))),
                                        ("data".to_owned(), Reply::Bytes(c.data.clone())),
                                    ])
                                })
                                .collect();
                            Ok(Reply::List(chunks))
                        },
                    );
                drop(tx.send(res));
            }
            PoolCmd::SendStdin { id, data, tx } => {
                let Some(&slot) = self.id_to_slot.get(&id) else {
                    drop(tx.send(Err(format!("unknown process: {id}"))));
                    return;
                };
                if let Some(proc) = self.procs.get_mut(&slot) {
                    proc.stdin_queue.extend(data);
                }
                self.flush_stdin(slot);
                drop(tx.send(Ok(())));
            }
            PoolCmd::SendEof { id, tx } => {
                let Some(&slot) = self.id_to_slot.get(&id) else {
                    drop(tx.send(Err(format!("unknown process: {id}"))));
                    return;
                };
                if let Some(proc) = self.procs.get_mut(&slot) {
                    proc.stdin_eof = true;
                }
                self.flush_stdin(slot);
                drop(tx.send(Ok(())));
            }
            PoolCmd::Signal { id, signal, tx } => {
                let res = self
                    .id_to_slot
                    .get(&id)
                    .and_then(|s| self.procs.get(s))
                    .map_or_else(
                        || Err(format!("unknown process: {id}")),
                        |proc| {
                            send_pgid_signal(proc.pgid, proc.pid, signal);
                            Ok(())
                        },
                    );
                drop(tx.send(res));
            }
            PoolCmd::Cancel { id, grace_ms, tx } => {
                let Some(&slot) = self.id_to_slot.get(&id) else {
                    drop(tx.send(Err(format!("unknown process: {id}"))));
                    return;
                };
                drop(tx.send(self.begin_cancel(slot, grace_ms, Instant::now())));
            }
            PoolCmd::Ack { id, tx } => {
                let res = self.id_to_slot.get(&id).copied().map_or_else(
                    || Err(format!("unknown process: {id}")),
                    |slot| {
                        let exit_code = match self.procs.get(&slot).map(|p| &p.state) {
                            Some(ProcState::Exited { exit_code, .. }) => *exit_code,
                            Some(_) => return Err(format!("still_running: {id}")),
                            None => return Err(format!("unknown process: {id}")),
                        };
                        drop(self.retire_slot(slot));
                        Ok(exit_code)
                    },
                );
                drop(tx.send(res));
            }
            PoolCmd::Shutdown { kill_children, tx } => {
                self.shutdown_all(kill_children);
                tx.send(()).ok();
            }
        }
    }

    fn run(mut self, cmd_rx: &mut CommandReceiver<PoolCmd>) {
        ignore_sigpipe();
        let mut os_events: Vec<Event> = Vec::with_capacity(256);
        let mut saw_wake = false;
        let mut wake_registered = true;
        loop {
            let outcome = cmd_rx.drain_commands(saw_wake, |cmd| {
                self.handle_cmd(cmd);
            });
            saw_wake = false;
            if outcome == DrainOutcome::WakePipeClosed && wake_registered {
                if let Some(fd) = cmd_rx.read_fd() {
                    self.reactor.del_read(fd);
                }
                wake_registered = false;
            }
            if outcome == DrainOutcome::Closed {
                break;
            }
            self.process_timers(Instant::now());
            if cmd_rx.is_pending() {
                continue;
            }
            let deadline_timeout = self.next_wait_timeout_ms(Instant::now());
            let timeout_ms = if wake_registered {
                deadline_timeout
            } else {
                // Wake fd is deregistered after EOF to avoid hot-spinning; poll
                // at a bounded interval so future commands and close still progress.
                Some(deadline_timeout.map_or(50, |ms| ms.min(50)))
            };

            if self.reactor.wait(&mut os_events, timeout_ms).is_err() {
                continue;
            }
            let mut saw_sigchld = false;
            for ev in &os_events {
                if ev.token == TOKEN_WAKE {
                    saw_wake = true;
                    continue;
                }
                if ev.token == TOKEN_SIGCHLD {
                    saw_sigchld = true;
                    continue;
                }
                let (kind, slot) = split_token(ev.token);
                match kind {
                    KIND_STDOUT => self.drain_pipe(slot, false, false),
                    KIND_STDERR => self.drain_pipe(slot, true, false),
                    KIND_STDIN => self.flush_stdin(slot),
                    KIND_PROC_EXIT => {
                        self.pending_reap.insert(slot);
                        saw_sigchld = true;
                    }
                    _ => {}
                }
            }
            if saw_sigchld {
                self.reap_pending(Instant::now());
            }
        }
        if wake_registered && let Some(fd) = cmd_rx.read_fd() {
            self.reactor.del_read(fd);
        }
        cmd_rx.close_read_fd();
    }
}

fn send_pgid_signal(pgid: i32, pid: i32, signal: i32) {
    // SAFETY: `kill` sends a POSIX signal to the child's process group (falling back to `pid`).
    unsafe {
        if pgid > 0 && libc::kill(-pgid, signal) < 0 {
            libc::kill(pid, signal);
        } else if pgid <= 0 && pid > 0 {
            libc::kill(pid, signal);
        }
    }
}

/// Entry point spawned on the background process-pool reactor thread.
pub(super) fn run_pool_thread(
    cmd_rx: &mut CommandReceiver<PoolCmd>,
    events: Arc<(Mutex<EventQueue>, Condvar)>,
) {
    let Some(wake_rx) = cmd_rx.read_fd() else {
        cmd_rx.close_read_fd();
        return;
    };
    if let Ok(engine) = PoolEngine::new(wake_rx, events) {
        engine.run(cmd_rx);
    } else {
        cmd_rx.close_read_fd();
    }
}
