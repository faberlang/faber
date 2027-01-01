//! Non-blocking OpenSSH child-process supervisor for `faber:mesh`.
//!
//! Spawns `/usr/bin/ssh` off the Mesh reactor thread using a validated
//! [`SshDialProfile`], bridges child `stdin` and `stdout` over a single
//! `O_NONBLOCK` + `FD_CLOEXEC` [`UnixStream`] pair, drains `stderr` in bounded
//! O(1) memory, and terminates/reaps every owned child without ever calling
//! `waitpid(-1)` or leaking file descriptors.

use super::profile::SshDialProfile;
#[cfg(test)]
use super::profile::SshLaunchPlan;
use crate::deadline_heap::{DeadlineHeap, duration_to_wait_ms};
use crate::reactor_wake::{WakeDrain, WakeWrite, drain_wake_fd, signal_wake_fd};
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::sys::{close_fd, ignore_sigpipe, make_wake_pipe, set_nonblocking};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::io::{self, Read};
use std::os::unix::io::{AsRawFd, OwnedFd, RawFd};
use std::os::unix::net::UnixStream;
use std::os::unix::process::ExitStatusExt;
#[cfg(test)]
use std::process::Command;
use std::process::{Child, ChildStderr, Stdio};
#[cfg(test)]
use std::sync::atomic::AtomicI32;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// Bounded capacity of the supervisor's incoming command channel.
pub const CMD_CHANNEL_CAPACITY: usize = 128;

/// Bounded capacity of the supervisor's outgoing lifecycle event channel.
pub const EVENT_CHANNEL_CAPACITY: usize = 512;

/// Maximum bytes of `stderr` prefix retained per attempt for failure classification.
pub const MAX_STDERR_CAPTURE: usize = 4096;

const MAX_STDERR_READ_PER_TURN: usize = 64 * 1024;
const MAX_STDERR_FINAL_DRAIN: usize = 1024 * 1024;
const MAX_PRE_CANCELLED: usize = 1024;
const DEFAULT_CANCEL_GRACE: Duration = Duration::from_millis(200);
const REAP_RETRY_BASE_MS: u64 = 5;
const REAP_RETRY_MAX_MS: u64 = 25;
const MAX_EINTR_RETRIES: u32 = 16;

const TOKEN_WAKE: u64 = 0;
const KIND_SHIFT: u32 = 28;
const SLOT_MASK: u64 = (1u64 << KIND_SHIFT) - 1;
const KIND_STDERR: u64 = 1;
const KIND_PROC_EXIT: u64 = 2;

/// Callback invoked outside internal locks after an [`SshSupervisorEvent`] is queued.
pub type SshWakeCallback = Arc<dyn Fn() + Send + Sync>;

/// Redacted failure category emitted for supervised OpenSSH child attempts.
///
/// Both [`fmt::Display`] and [`fmt::Debug`] emit static category labels and
/// never expose raw `stderr` bytes, key material, logins, hosts, or paths.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SshClientFailure {
    /// Failed to spawn the `/usr/bin/ssh` child process.
    SpawnFailed,
    /// OpenSSH rejected the remote host key against pinned `known_hosts`.
    HostKeyRejected,
    /// OpenSSH authentication was rejected by the remote peer.
    AuthFailed,
    /// OpenSSH timed out before completing connection setup.
    ConnectTimeout,
    /// Remote peer refused the TCP connection.
    ConnectionRefused,
    /// Attempt was cancelled or the supervisor shut down.
    Cancelled,
    /// Mesh event receiver was dropped before delivery completed.
    ReceiverClosed,
    /// Child process exited without a more specific classified failure.
    ProcessExited,
    /// Child process terminated due to an external OS signal.
    ProcessSignaled,
    /// Local OS socket, pipe, or wait operation failed.
    IoError,
}

impl SshClientFailure {
    const fn as_str(self) -> &'static str {
        match self {
            Self::SpawnFailed => "ssh process spawn failed",
            Self::HostKeyRejected => "ssh host key verification failed",
            Self::AuthFailed => "ssh authentication failed",
            Self::ConnectTimeout => "ssh connection timed out",
            Self::ConnectionRefused => "ssh connection refused",
            Self::Cancelled => "ssh attempt cancelled",
            Self::ReceiverClosed => "ssh supervisor receiver closed",
            Self::ProcessExited => "ssh process exited",
            Self::ProcessSignaled => "ssh process terminated by signal",
            Self::IoError => "ssh transport I/O error",
        }
    }
}

impl fmt::Display for SshClientFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl std::error::Error for SshClientFailure {}

/// Non-blocking submission error returned by [`LazySshSupervisor`] and [`SshSupervisor`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SshSupervisorError {
    /// Bounded command queue is full; caller may retry later without blocking.
    QueueFull,
    /// Supervisor is closed or its background thread has exited.
    Closed,
    /// Supervisor failed to initialize its reactor, wake pipe, or thread.
    InitFailed,
}

impl fmt::Display for SshSupervisorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let message = match self {
            Self::QueueFull => "ssh supervisor command queue is full",
            Self::Closed => "ssh supervisor is closed",
            Self::InitFailed => "ssh supervisor initialization failed",
        };
        f.write_str(message)
    }
}

impl std::error::Error for SshSupervisorError {}

/// Non-blocking lifecycle notifications produced by [`SshSupervisor`] for the Mesh reactor.
///
/// Both [`fmt::Debug`] and [`fmt::Display`] redact stream descriptors and never
/// expose raw `stderr`, keys, logins, hosts, or file paths.
pub enum SshSupervisorEvent {
    /// Child spawned successfully; `stream` is nonblocking and `FD_CLOEXEC`.
    Started {
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        stream: UnixStream,
    },
    /// Attempt failed before emitting [`Self::Started`].
    Failed {
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        reason: SshClientFailure,
    },
    /// Previously started child process exited or was cancelled and has been reaped.
    Exited {
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        code: Option<i32>,
        signal: Option<i32>,
        reason: SshClientFailure,
    },
}

impl fmt::Debug for SshSupervisorEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Started {
                peer_id,
                generation,
                attempt_id,
                stream: _,
            } => f
                .debug_struct("Started")
                .field("peer_id", peer_id)
                .field("generation", generation)
                .field("attempt_id", attempt_id)
                .field("stream", &"<unix_stream>")
                .finish(),
            Self::Failed {
                peer_id,
                generation,
                attempt_id,
                reason,
            } => f
                .debug_struct("Failed")
                .field("peer_id", peer_id)
                .field("generation", generation)
                .field("attempt_id", attempt_id)
                .field("reason", reason)
                .finish(),
            Self::Exited {
                peer_id,
                generation,
                attempt_id,
                code,
                signal,
                reason,
            } => f
                .debug_struct("Exited")
                .field("peer_id", peer_id)
                .field("generation", generation)
                .field("attempt_id", attempt_id)
                .field("code", code)
                .field("signal", signal)
                .field("reason", reason)
                .finish(),
        }
    }
}

impl fmt::Display for SshSupervisorEvent {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Started {
                peer_id,
                generation,
                attempt_id,
                stream: _,
            } => write!(
                f,
                "ssh started peer={peer_id} generation={generation} attempt={attempt_id}"
            ),
            Self::Failed {
                peer_id,
                generation,
                attempt_id,
                reason,
            } => write!(
                f,
                "ssh failed peer={peer_id} generation={generation} attempt={attempt_id}: {reason}"
            ),
            Self::Exited {
                peer_id,
                generation,
                attempt_id,
                code,
                signal,
                reason,
            } => write!(
                f,
                "ssh exited peer={peer_id} generation={generation} attempt={attempt_id} code={code:?} signal={signal:?}: {reason}"
            ),
        }
    }
}

/// Test-only launcher seam so unit tests can substitute fake child commands
/// without weakening production's fixed `/usr/bin/ssh` execution path.
#[cfg(test)]
pub(crate) trait ChildLauncher: Send + Sync {
    fn build_command(&self, plan: &SshLaunchPlan) -> Command;
}

#[cfg(test)]
impl<F> ChildLauncher for F
where
    F: Fn(&SshLaunchPlan) -> Command + Send + Sync,
{
    fn build_command(&self, plan: &SshLaunchPlan) -> Command {
        self(plan)
    }
}

#[cfg(test)]
#[derive(Clone)]
pub(crate) struct TestSupervisorConfig {
    pub(crate) launcher: Option<Arc<dyn ChildLauncher>>,
    pub(crate) cancel_grace: Duration,
}

#[cfg(test)]
impl Default for TestSupervisorConfig {
    fn default() -> Self {
        Self {
            launcher: None,
            cancel_grace: DEFAULT_CANCEL_GRACE,
        }
    }
}

enum SupervisorCmd {
    Launch {
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        profile: SshDialProfile,
    },
    CancelAttempt {
        attempt_id: u64,
    },
    CancelPeer {
        peer_id: u16,
    },
}

struct RunningSupervisor {
    supervisor: SshSupervisor,
    events_rx: Option<mpsc::Receiver<SshSupervisorEvent>>,
}

/// Lazy SSH child-process supervisor that incurs zero thread or FD cost until
/// the first explicit [`Self::launch`] request.
pub struct LazySshSupervisor {
    inner: Option<RunningSupervisor>,
    wake: Option<SshWakeCallback>,
    #[cfg(test)]
    test_config: TestSupervisorConfig,
}

impl LazySshSupervisor {
    /// Construct an idle lazy supervisor with an optional event wake callback.
    ///
    /// Does not spawn any background thread, wake pipe, or OS reactor until
    /// [`Self::launch`] is called.
    pub fn new(wake: Option<SshWakeCallback>) -> Self {
        Self {
            inner: None,
            wake,
            #[cfg(test)]
            test_config: TestSupervisorConfig::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_config(
        wake: Option<SshWakeCallback>,
        test_config: TestSupervisorConfig,
    ) -> Self {
        Self {
            inner: None,
            wake,
            test_config,
        }
    }

    /// Whether the underlying supervisor thread has been started and not yet shut down.
    pub const fn is_running(&self) -> bool {
        self.inner.is_some()
    }

    /// Lazily start the supervisor thread (if needed) and enqueue an SSH launch
    /// attempt without blocking.
    ///
    /// # Errors
    ///
    /// Returns [`SshSupervisorError::InitFailed`] if spawning the supervisor
    /// fails, [`SshSupervisorError::QueueFull`] if the bounded command queue is
    /// full, or [`SshSupervisorError::Closed`] if the supervisor exited.
    pub fn launch(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        profile: SshDialProfile,
    ) -> Result<(), SshSupervisorError> {
        if self.inner.is_none() {
            #[cfg(not(test))]
            let spawned = SshSupervisor::spawn(self.wake.clone());
            #[cfg(test)]
            let spawned =
                SshSupervisor::spawn_with_test_config(self.wake.clone(), self.test_config.clone());

            let (supervisor, rx) = spawned.map_err(|_| SshSupervisorError::InitFailed)?;
            self.inner = Some(RunningSupervisor {
                supervisor,
                events_rx: Some(rx),
            });
        }
        let Some(ref running) = self.inner else {
            return Err(SshSupervisorError::InitFailed);
        };
        running
            .supervisor
            .launch(peer_id, generation, attempt_id, profile)
    }

    /// Request cancellation of a single attempt without blocking.
    ///
    /// No-op when the lazy supervisor has not been started.
    ///
    /// # Errors
    ///
    /// Returns [`SshSupervisorError::QueueFull`] or [`SshSupervisorError::Closed`]
    /// if the running supervisor cannot accept the command.
    pub fn cancel(&self, attempt_id: u64) -> Result<(), SshSupervisorError> {
        let Some(ref running) = self.inner else {
            return Ok(());
        };
        running.supervisor.cancel(attempt_id)
    }

    /// Request cancellation of all active attempts belonging to `peer_id` without
    /// blocking.
    ///
    /// No-op when the lazy supervisor has not been started.
    ///
    /// # Errors
    ///
    /// Returns [`SshSupervisorError::QueueFull`] or [`SshSupervisorError::Closed`]
    /// if the running supervisor cannot accept the command.
    pub fn cancel_peer(&self, peer_id: u16) -> Result<(), SshSupervisorError> {
        let Some(ref running) = self.inner else {
            return Ok(());
        };
        running.supervisor.cancel_peer(peer_id)
    }

    /// Attempt a non-blocking receive from the internal event receiver.
    ///
    /// Returns [`mpsc::TryRecvError::Empty`] while the lazy supervisor has not
    /// started, and [`mpsc::TryRecvError::Disconnected`] if the receiver was
    /// taken via [`Self::take_receiver`] or the supervisor has shut down.
    ///
    /// # Errors
    ///
    /// Propagates [`mpsc::TryRecvError`] when no event is currently queued or
    /// the receiver is unavailable.
    pub fn try_recv(&self) -> Result<SshSupervisorEvent, mpsc::TryRecvError> {
        let Some(ref running) = self.inner else {
            return Err(mpsc::TryRecvError::Empty);
        };
        let Some(ref rx) = running.events_rx else {
            return Err(mpsc::TryRecvError::Disconnected);
        };
        rx.try_recv()
    }

    /// Detach the underlying event receiver, e.g., to transfer ownership or
    /// drop it independently.
    pub fn take_receiver(&mut self) -> Option<mpsc::Receiver<SshSupervisorEvent>> {
        self.inner
            .as_mut()
            .and_then(|running| running.events_rx.take())
    }

    #[cfg(test)]
    pub(crate) fn active_attempt_count(&self) -> usize {
        self.inner
            .as_ref()
            .map_or(0, |running| running.supervisor.active_attempt_count())
    }

    /// Terminate and reap all supervised children, join the background thread,
    /// and reset back to the idle state. Idempotent.
    pub fn shutdown(&mut self) {
        if let Some(mut running) = self.inner.take() {
            running.supervisor.shutdown();
            drop(running.events_rx.take());
        }
    }
}

impl Default for LazySshSupervisor {
    fn default() -> Self {
        Self::new(None)
    }
}

impl Drop for LazySshSupervisor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Active background supervisor managing OpenSSH child processes off the Mesh reactor.
pub struct SshSupervisor {
    cmd_tx: Option<mpsc::SyncSender<SupervisorCmd>>,
    wake_pending: Arc<AtomicBool>,
    shutdown_requested: Arc<AtomicBool>,
    wake_write_fd: Option<RawFd>,
    thread: Option<JoinHandle<()>>,
    #[cfg(test)]
    active_attempts: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    last_spawned_pid: Arc<AtomicI32>,
}

impl SshSupervisor {
    /// Spawn a dedicated supervisor thread and return its handle plus bounded
    /// lifecycle event receiver.
    ///
    /// # Errors
    ///
    /// Returns any OS error encountered while creating the wake pipe or spawning
    /// the supervisor thread.
    pub fn spawn(
        wake: Option<SshWakeCallback>,
    ) -> io::Result<(Self, mpsc::Receiver<SshSupervisorEvent>)> {
        Self::spawn_inner(
            wake,
            None,
            DEFAULT_CANCEL_GRACE,
            #[cfg(test)]
            None,
        )
    }

    #[cfg(test)]
    pub(crate) fn spawn_with_test_config(
        wake: Option<SshWakeCallback>,
        config: TestSupervisorConfig,
    ) -> io::Result<(Self, mpsc::Receiver<SshSupervisorEvent>)> {
        Self::spawn_inner(wake, None, config.cancel_grace, config.launcher)
    }

    fn spawn_inner(
        wake: Option<SshWakeCallback>,
        _reserved: Option<()>,
        cancel_grace: Duration,
        #[cfg(test)] test_launcher: Option<Arc<dyn ChildLauncher>>,
    ) -> io::Result<(Self, mpsc::Receiver<SshSupervisorEvent>)> {
        let (wake_read_fd, wake_write_fd) = make_wake_pipe()?;
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<SupervisorCmd>(CMD_CHANNEL_CAPACITY);
        let (event_tx, event_rx) = mpsc::sync_channel::<SshSupervisorEvent>(EVENT_CHANNEL_CAPACITY);
        let wake_pending = Arc::new(AtomicBool::new(false));
        let shutdown_requested = Arc::new(AtomicBool::new(false));

        #[cfg(test)]
        let active_attempts = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        #[cfg(test)]
        let last_spawned_pid = Arc::new(AtomicI32::new(0));

        let (ready_tx, ready_rx) = mpsc::sync_channel::<io::Result<()>>(1);
        let worker_wake_pending = Arc::clone(&wake_pending);
        let worker_shutdown = Arc::clone(&shutdown_requested);
        #[cfg(test)]
        let worker_active_attempts = Arc::clone(&active_attempts);
        #[cfg(test)]
        let worker_last_pid = Arc::clone(&last_spawned_pid);

        let spawn_result = thread::Builder::new()
            .name("mesh-ssh-supervisor".to_owned())
            .spawn(move || {
                let reactor = match Reactor::new() {
                    Ok(mut r) => {
                        if let Err(err) = r.add_read(wake_read_fd, TOKEN_WAKE) {
                            close_fd(wake_read_fd);
                            drop(ready_tx.send(Err(err)));
                            return;
                        }
                        r
                    }
                    Err(err) => {
                        close_fd(wake_read_fd);
                        drop(ready_tx.send(Err(err)));
                        return;
                    }
                };
                drop(ready_tx.send(Ok(())));
                let engine = SupervisorEngine {
                    reactor,
                    wake_read_fd,
                    wake_pipe_closed: false,
                    cmd_rx,
                    event_tx,
                    on_event_wake: wake,
                    wake_pending: worker_wake_pending,
                    shutdown_requested: worker_shutdown,
                    next_slot: 1,
                    attempts: HashMap::new(),
                    slot_to_attempt: HashMap::new(),
                    pre_cancelled: PreCancelledSet::new(MAX_PRE_CANCELLED),
                    deadlines: DeadlineHeap::new(),
                    cancel_grace,
                    #[cfg(test)]
                    test_launcher,
                    #[cfg(test)]
                    active_attempts: worker_active_attempts,
                    #[cfg(test)]
                    last_spawned_pid: worker_last_pid,
                };
                engine.run();
            });

        let thread = match spawn_result {
            Ok(handle) => handle,
            Err(err) => {
                close_fd(wake_read_fd);
                close_fd(wake_write_fd);
                return Err(err);
            }
        };

        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                close_fd(wake_write_fd);
                drop(thread.join());
                return Err(err);
            }
            Err(_) => {
                close_fd(wake_write_fd);
                drop(thread.join());
                return Err(io::Error::other("ssh supervisor failed during startup"));
            }
        }

        Ok((
            Self {
                cmd_tx: Some(cmd_tx),
                wake_pending,
                shutdown_requested,
                wake_write_fd: Some(wake_write_fd),
                thread: Some(thread),
                #[cfg(test)]
                active_attempts,
                #[cfg(test)]
                last_spawned_pid,
            },
            event_rx,
        ))
    }

    /// Enqueue a non-blocking launch request for `(peer_id, generation, attempt_id)`.
    ///
    /// # Errors
    ///
    /// Returns [`SshSupervisorError::QueueFull`] when the bounded command
    /// channel is saturated or [`SshSupervisorError::Closed`] after shutdown.
    pub fn launch(
        &self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        profile: SshDialProfile,
    ) -> Result<(), SshSupervisorError> {
        self.send_cmd(SupervisorCmd::Launch {
            peer_id,
            generation,
            attempt_id,
            profile,
        })
    }

    /// Enqueue a non-blocking cancellation request for `attempt_id`.
    ///
    /// # Errors
    ///
    /// Returns [`SshSupervisorError::QueueFull`] when the bounded command
    /// channel is saturated or [`SshSupervisorError::Closed`] after shutdown.
    pub fn cancel(&self, attempt_id: u64) -> Result<(), SshSupervisorError> {
        self.send_cmd(SupervisorCmd::CancelAttempt { attempt_id })
    }

    /// Enqueue a non-blocking cancellation request for all active attempts
    /// associated with `peer_id`.
    ///
    /// # Errors
    ///
    /// Returns [`SshSupervisorError::QueueFull`] when the bounded command
    /// channel is saturated or [`SshSupervisorError::Closed`] after shutdown.
    pub fn cancel_peer(&self, peer_id: u16) -> Result<(), SshSupervisorError> {
        self.send_cmd(SupervisorCmd::CancelPeer { peer_id })
    }

    fn send_cmd(&self, cmd: SupervisorCmd) -> Result<(), SshSupervisorError> {
        if self.shutdown_requested.load(Ordering::Acquire) {
            return Err(SshSupervisorError::Closed);
        }
        let Some(ref tx) = self.cmd_tx else {
            return Err(SshSupervisorError::Closed);
        };
        match tx.try_send(cmd) {
            Ok(()) => {
                if !self.wake_pending.swap(true, Ordering::SeqCst)
                    && let Some(fd) = self.wake_write_fd
                    && signal_wake_fd(fd) == WakeWrite::Deferred
                {
                    self.wake_pending.store(false, Ordering::SeqCst);
                }
                Ok(())
            }
            Err(mpsc::TrySendError::Full(_)) => Err(SshSupervisorError::QueueFull),
            Err(mpsc::TrySendError::Disconnected(_)) => Err(SshSupervisorError::Closed),
        }
    }

    #[cfg(test)]
    pub(crate) fn active_attempt_count(&self) -> usize {
        self.active_attempts.load(Ordering::Acquire)
    }

    #[cfg(test)]
    pub(crate) fn last_spawned_pid(&self) -> Option<i32> {
        let pid = self.last_spawned_pid.load(Ordering::Acquire);
        if pid > 0 { Some(pid) } else { None }
    }

    /// Signal shutdown, terminate and reap all owned children, join the
    /// supervisor thread, and close the wake pipe. Idempotent.
    pub fn shutdown(&mut self) {
        self.shutdown_requested.store(true, Ordering::SeqCst);
        drop(self.cmd_tx.take());
        if let Some(fd) = self.wake_write_fd {
            self.wake_pending.store(true, Ordering::SeqCst);
            signal_wake_fd(fd);
        }
        if let Some(handle) = self.thread.take() {
            drop(handle.join());
        }
        if let Some(fd) = self.wake_write_fd.take() {
            close_fd(fd);
        }
    }
}

impl Drop for SshSupervisor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum AttemptTimerKind {
    CancelGrace,
    ReapRetry,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CancelStage {
    Active,
    TermSent,
    KillSent,
}

struct AttemptEntry {
    peer_id: u16,
    generation: u64,
    attempt_id: u64,
    slot: u64,
    child: Child,
    pid: Option<i32>,
    stderr: Option<ChildStderr>,
    stderr_capture: Vec<u8>,
    cancel_stage: CancelStage,
    reap_retry_armed: bool,
    reap_retry_attempts: u8,
}

struct PreCancelledSet {
    ids: HashSet<u64>,
    order: VecDeque<u64>,
    cap: usize,
}

impl PreCancelledSet {
    fn new(cap: usize) -> Self {
        Self {
            ids: HashSet::new(),
            order: VecDeque::new(),
            cap: cap.max(1),
        }
    }

    fn insert(&mut self, id: u64) {
        if self.ids.contains(&id) {
            return;
        }
        while self.order.len() >= self.cap {
            if let Some(old) = self.order.pop_front() {
                self.ids.remove(&old);
            }
        }
        self.ids.insert(id);
        self.order.push_back(id);
    }

    fn take(&mut self, id: u64) -> bool {
        self.ids.remove(&id)
    }
}

struct SupervisorEngine {
    reactor: Reactor,
    wake_read_fd: RawFd,
    wake_pipe_closed: bool,
    cmd_rx: mpsc::Receiver<SupervisorCmd>,
    event_tx: mpsc::SyncSender<SshSupervisorEvent>,
    on_event_wake: Option<SshWakeCallback>,
    wake_pending: Arc<AtomicBool>,
    shutdown_requested: Arc<AtomicBool>,
    next_slot: u64,
    attempts: HashMap<u64, AttemptEntry>,
    slot_to_attempt: HashMap<u64, u64>,
    pre_cancelled: PreCancelledSet,
    deadlines: DeadlineHeap<u64, AttemptTimerKind>,
    cancel_grace: Duration,
    #[cfg(test)]
    test_launcher: Option<Arc<dyn ChildLauncher>>,
    #[cfg(test)]
    active_attempts: Arc<std::sync::atomic::AtomicUsize>,
    #[cfg(test)]
    last_spawned_pid: Arc<AtomicI32>,
}

impl SupervisorEngine {
    fn run(mut self) {
        ignore_sigpipe();
        let mut os_events: Vec<Event> = Vec::with_capacity(128);
        let mut cmd_batch: Vec<SupervisorCmd> = Vec::with_capacity(16);
        let mut saw_wake = false;

        loop {
            let disconnected = self.drain_commands(saw_wake, &mut cmd_batch);
            saw_wake = false;

            self.process_command_batch(&mut cmd_batch);

            if self.shutdown_requested.load(Ordering::Acquire) || disconnected {
                break;
            }

            self.process_deadlines(Instant::now());

            if self.shutdown_requested.load(Ordering::Acquire)
                || self.wake_pending.load(Ordering::Acquire)
            {
                continue;
            }

            let timeout_ms = self.next_wait_timeout_ms(Instant::now());
            let bounded_timeout = if self.wake_pipe_closed {
                Some(timeout_ms.map_or(50, |ms| ms.min(50)))
            } else {
                timeout_ms
            };

            if self.reactor.wait(&mut os_events, bounded_timeout).is_err() {
                continue;
            }

            let now = Instant::now();
            let mut proc_exit_attempts: Vec<u64> = Vec::new();
            for ev in &os_events {
                if ev.token == TOKEN_WAKE {
                    saw_wake = true;
                    continue;
                }
                let (kind, slot) = split_token(ev.token);
                let Some(&attempt_id) = self.slot_to_attempt.get(&slot) else {
                    continue;
                };
                match kind {
                    KIND_STDERR => self.drain_stderr_turn(attempt_id),
                    KIND_PROC_EXIT => proc_exit_attempts.push(attempt_id),
                    _ => {}
                }
            }

            for attempt_id in proc_exit_attempts {
                self.reap_or_arm_retry(attempt_id, now);
            }
        }

        self.shutdown_all_attempts();
        if !self.wake_pipe_closed {
            self.reactor.del_read(self.wake_read_fd);
            self.wake_pipe_closed = true;
        }
        close_fd(self.wake_read_fd);
    }

    fn drain_commands(&mut self, saw_wake: bool, out: &mut Vec<SupervisorCmd>) -> bool {
        out.clear();
        if !self.wake_pipe_closed
            && (saw_wake || self.wake_pending.load(Ordering::Acquire))
            && drain_wake_fd(self.wake_read_fd) == WakeDrain::Closed
        {
            self.reactor.del_read(self.wake_read_fd);
            self.wake_pipe_closed = true;
        }

        let mut disconnected = false;
        loop {
            match self.cmd_rx.try_recv() {
                Ok(cmd) => out.push(cmd),
                Err(mpsc::TryRecvError::Empty) => break,
                Err(mpsc::TryRecvError::Disconnected) => {
                    disconnected = true;
                    break;
                }
            }
        }

        self.wake_pending.store(false, Ordering::SeqCst);

        if !disconnected {
            loop {
                match self.cmd_rx.try_recv() {
                    Ok(cmd) => out.push(cmd),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
        }

        disconnected
    }

    fn process_command_batch(&mut self, batch: &mut Vec<SupervisorCmd>) {
        let now = Instant::now();
        let commands = std::mem::take(batch);
        for idx in 0..commands.len() {
            if self.shutdown_requested.load(Ordering::Acquire) {
                break;
            }
            match &commands[idx] {
                SupervisorCmd::Launch {
                    peer_id,
                    generation,
                    attempt_id,
                    profile,
                } => {
                    let cancelled_later = commands[idx + 1..].iter().any(|later| match later {
                        SupervisorCmd::CancelAttempt {
                            attempt_id: cancel_id,
                        } => *cancel_id == *attempt_id,
                        SupervisorCmd::CancelPeer {
                            peer_id: cancel_peer,
                        } => *cancel_peer == *peer_id,
                        SupervisorCmd::Launch { .. } => false,
                    });
                    if self.pre_cancelled.take(*attempt_id) || cancelled_later {
                        self.emit_event(SshSupervisorEvent::Failed {
                            peer_id: *peer_id,
                            generation: *generation,
                            attempt_id: *attempt_id,
                            reason: SshClientFailure::Cancelled,
                        });
                        continue;
                    }
                    self.spawn_attempt(*peer_id, *generation, *attempt_id, profile, now);
                }
                SupervisorCmd::CancelAttempt { attempt_id } => {
                    if self.attempts.contains_key(attempt_id) {
                        self.begin_cancel(*attempt_id, now);
                    } else {
                        self.pre_cancelled.insert(*attempt_id);
                    }
                }
                SupervisorCmd::CancelPeer { peer_id } => {
                    let matching: Vec<u64> = self
                        .attempts
                        .iter()
                        .filter_map(|(&id, entry)| (entry.peer_id == *peer_id).then_some(id))
                        .collect();
                    for id in matching {
                        self.begin_cancel(id, now);
                    }
                }
            }
        }
    }

    fn alloc_slot(&mut self) -> u64 {
        loop {
            let slot = self.next_slot & SLOT_MASK;
            self.next_slot = self.next_slot.wrapping_add(1).max(1);
            if slot != 0 && !self.slot_to_attempt.contains_key(&slot) {
                return slot;
            }
        }
    }

    fn spawn_attempt(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        profile: &SshDialProfile,
        now: Instant,
    ) {
        if self.attempts.contains_key(&attempt_id) {
            self.emit_event(SshSupervisorEvent::Failed {
                peer_id,
                generation,
                attempt_id,
                reason: SshClientFailure::IoError,
            });
            return;
        }

        let Ok((mesh_stream, child_stream)) = UnixStream::pair() else {
            self.emit_event(SshSupervisorEvent::Failed {
                peer_id,
                generation,
                attempt_id,
                reason: SshClientFailure::IoError,
            });
            return;
        };

        if set_nonblocking(mesh_stream.as_raw_fd()).is_err()
            || ensure_cloexec(mesh_stream.as_raw_fd()).is_err()
        {
            drop(mesh_stream);
            drop(child_stream);
            self.emit_event(SshSupervisorEvent::Failed {
                peer_id,
                generation,
                attempt_id,
                reason: SshClientFailure::IoError,
            });
            return;
        }

        let Ok(child_out) = child_stream.try_clone() else {
            drop(mesh_stream);
            drop(child_stream);
            self.emit_event(SshSupervisorEvent::Failed {
                peer_id,
                generation,
                attempt_id,
                reason: SshClientFailure::IoError,
            });
            return;
        };

        if ensure_cloexec(child_stream.as_raw_fd()).is_err()
            || ensure_cloexec(child_out.as_raw_fd()).is_err()
        {
            drop(mesh_stream);
            drop(child_stream);
            drop(child_out);
            self.emit_event(SshSupervisorEvent::Failed {
                peer_id,
                generation,
                attempt_id,
                reason: SshClientFailure::IoError,
            });
            return;
        }

        let plan = profile.build_launch_plan();
        #[cfg(test)]
        let mut cmd = if let Some(ref launcher) = self.test_launcher {
            launcher.build_command(&plan)
        } else {
            plan.to_command()
        };
        #[cfg(not(test))]
        let mut cmd = plan.to_command();
        cmd.stdin(Stdio::from(OwnedFd::from(child_stream)));
        cmd.stdout(Stdio::from(OwnedFd::from(child_out)));
        cmd.stderr(Stdio::piped());

        let spawn_res = cmd.spawn();
        // Drop `cmd` immediately so parent duplicates of `child_stream` close at once.
        drop(cmd);

        let Ok(mut child) = spawn_res else {
            drop(mesh_stream);
            self.emit_event(SshSupervisorEvent::Failed {
                peer_id,
                generation,
                attempt_id,
                reason: SshClientFailure::SpawnFailed,
            });
            return;
        };

        let pid = i32::try_from(child.id()).ok().filter(|&p| p > 0);
        #[cfg(test)]
        if let Some(p) = pid {
            self.last_spawned_pid.store(p, Ordering::Release);
        }

        let slot = self.alloc_slot();
        let mut stderr = child.stderr.take();
        if let Some(ref f) = stderr
            && (set_nonblocking(f.as_raw_fd()).is_err()
                || self
                    .reactor
                    .add_read(f.as_raw_fd(), make_token(KIND_STDERR, slot))
                    .is_err())
        {
            drop(stderr.take());
        }

        let proc_watch_ok = pid.is_some_and(|p| {
            self.reactor
                .add_proc_exit(p, make_token(KIND_PROC_EXIT, slot))
                .is_ok()
        });

        let delivered = self.emit_event(SshSupervisorEvent::Started {
            peer_id,
            generation,
            attempt_id,
            stream: mesh_stream,
        });

        if !delivered {
            if let Some(f) = stderr.take() {
                self.reactor.del_read(f.as_raw_fd());
                drop(f);
            }
            if let Some(p) = pid {
                self.reactor.del_proc_exit(p);
                send_signal(p, libc::SIGKILL);
            }
            drop(child.wait());
            return;
        }

        self.slot_to_attempt.insert(slot, attempt_id);
        self.attempts.insert(
            attempt_id,
            AttemptEntry {
                peer_id,
                generation,
                attempt_id,
                slot,
                child,
                pid,
                stderr,
                stderr_capture: Vec::new(),
                cancel_stage: CancelStage::Active,
                reap_retry_armed: false,
                reap_retry_attempts: 0,
            },
        );
        #[cfg(test)]
        self.sync_active_count();

        if !proc_watch_ok {
            self.reap_or_arm_retry(attempt_id, now);
        }
    }

    fn begin_cancel(&mut self, attempt_id: u64, now: Instant) {
        let Some(entry) = self.attempts.get_mut(&attempt_id) else {
            return;
        };
        if entry.cancel_stage != CancelStage::Active {
            return;
        }

        // Check if the child already exited before signalling.
        if self.try_reap_attempt_as_cancelled(attempt_id) {
            return;
        }

        let Some(entry) = self.attempts.get_mut(&attempt_id) else {
            return;
        };
        let pid = entry.pid;
        let slot = entry.slot;

        if self.cancel_grace.is_zero() {
            entry.cancel_stage = CancelStage::KillSent;
            if let Some(p) = pid {
                send_signal(p, libc::SIGKILL);
            }
            self.arm_reap_retry(attempt_id, now);
        } else {
            entry.cancel_stage = CancelStage::TermSent;
            if let Some(p) = pid {
                send_signal(p, libc::SIGTERM);
            }
            self.deadlines
                .schedule(slot, AttemptTimerKind::CancelGrace, now + self.cancel_grace);
        }
    }

    fn try_reap_attempt_as_cancelled(&mut self, attempt_id: u64) -> bool {
        if let Some(entry) = self.attempts.get_mut(&attempt_id) {
            entry.cancel_stage = CancelStage::TermSent;
        }
        self.try_reap_attempt(attempt_id)
    }

    fn reap_or_arm_retry(&mut self, attempt_id: u64, now: Instant) {
        if !self.try_reap_attempt(attempt_id) {
            self.arm_reap_retry(attempt_id, now);
        }
    }

    fn arm_reap_retry(&mut self, attempt_id: u64, now: Instant) {
        let Some(entry) = self.attempts.get_mut(&attempt_id) else {
            return;
        };
        if entry.reap_retry_armed {
            return;
        }
        let delay = reap_retry_delay(entry.reap_retry_attempts);
        entry.reap_retry_armed = true;
        self.deadlines
            .schedule(entry.slot, AttemptTimerKind::ReapRetry, now + delay);
    }

    fn try_reap_attempt(&mut self, attempt_id: u64) -> bool {
        let wait_res = {
            let Some(entry) = self.attempts.get_mut(&attempt_id) else {
                return true;
            };
            entry.child.try_wait()
        };

        let status = match wait_res {
            Ok(Some(status)) => Ok(status),
            Ok(None) => return false,
            Err(_) => Err(()),
        };

        self.drain_stderr_final(attempt_id);

        let Some(mut entry) = self.attempts.remove(&attempt_id) else {
            return true;
        };
        self.slot_to_attempt.remove(&entry.slot);
        self.deadlines
            .cancel(entry.slot, AttemptTimerKind::CancelGrace);
        self.deadlines
            .cancel(entry.slot, AttemptTimerKind::ReapRetry);
        if let Some(f) = entry.stderr.take() {
            self.reactor.del_read(f.as_raw_fd());
            drop(f);
        }
        if let Some(p) = entry.pid {
            self.reactor.del_proc_exit(p);
        }
        #[cfg(test)]
        self.sync_active_count();

        let (code, signal, reason) = match status {
            Ok(exit_status) => {
                let code = exit_status.code();
                let signal = exit_status.signal();
                let reason = classify_exit_failure(
                    entry.cancel_stage != CancelStage::Active,
                    exit_status.success(),
                    signal,
                    &entry.stderr_capture,
                );
                (code, signal, reason)
            }
            Err(()) => (None, None, SshClientFailure::IoError),
        };

        self.emit_event(SshSupervisorEvent::Exited {
            peer_id: entry.peer_id,
            generation: entry.generation,
            attempt_id: entry.attempt_id,
            code,
            signal,
            reason,
        });
        true
    }

    fn drain_stderr_turn(&mut self, attempt_id: u64) {
        self.drain_stderr_bounded(attempt_id, MAX_STDERR_READ_PER_TURN);
    }

    fn drain_stderr_final(&mut self, attempt_id: u64) {
        self.drain_stderr_bounded(attempt_id, MAX_STDERR_FINAL_DRAIN);
    }

    fn drain_stderr_bounded(&mut self, attempt_id: u64, byte_limit: usize) {
        let Some(entry) = self.attempts.get_mut(&attempt_id) else {
            return;
        };
        let mut buf = [0u8; 4096];
        let mut total_read = 0usize;
        let mut eintr_retries = 0u32;
        let mut close_stderr = false;

        while total_read < byte_limit {
            let Some(ref mut stderr) = entry.stderr else {
                break;
            };
            match stderr.read(&mut buf) {
                Ok(0) => {
                    close_stderr = true;
                    break;
                }
                Ok(n) => {
                    total_read = total_read.saturating_add(n);
                    eintr_retries = 0;
                    if entry.stderr_capture.len() < MAX_STDERR_CAPTURE {
                        let remaining = MAX_STDERR_CAPTURE - entry.stderr_capture.len();
                        let take = n.min(remaining);
                        entry.stderr_capture.extend_from_slice(&buf[..take]);
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                    eintr_retries = eintr_retries.saturating_add(1);
                    if eintr_retries >= MAX_EINTR_RETRIES {
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(_) => {
                    close_stderr = true;
                    break;
                }
            }
        }

        if close_stderr && let Some(f) = entry.stderr.take() {
            self.reactor.del_read(f.as_raw_fd());
            drop(f);
        }
    }

    fn process_deadlines(&mut self, now: Instant) {
        for (slot, kind) in self.deadlines.pop_expired(now) {
            let Some(&attempt_id) = self.slot_to_attempt.get(&slot) else {
                continue;
            };
            match kind {
                AttemptTimerKind::CancelGrace => {
                    if self.try_reap_attempt(attempt_id) {
                        continue;
                    }
                    let Some(entry) = self.attempts.get_mut(&attempt_id) else {
                        continue;
                    };
                    if entry.cancel_stage != CancelStage::TermSent {
                        continue;
                    }
                    entry.cancel_stage = CancelStage::KillSent;
                    if let Some(p) = entry.pid {
                        send_signal(p, libc::SIGKILL);
                    }
                    self.arm_reap_retry(attempt_id, now);
                }
                AttemptTimerKind::ReapRetry => {
                    let should_retry = self.attempts.get_mut(&attempt_id).is_some_and(|entry| {
                        entry.reap_retry_armed = false;
                        true
                    });
                    if !should_retry {
                        continue;
                    }
                    if self.try_reap_attempt(attempt_id) {
                        continue;
                    }
                    if let Some(entry) = self.attempts.get_mut(&attempt_id) {
                        entry.reap_retry_attempts = entry.reap_retry_attempts.saturating_add(1);
                    }
                    self.arm_reap_retry(attempt_id, now);
                }
            }
        }
    }

    fn next_wait_timeout_ms(&mut self, now: Instant) -> Option<u64> {
        self.deadlines
            .next_deadline()
            .map(|deadline| duration_to_wait_ms(deadline.saturating_duration_since(now)))
    }

    fn emit_event(&self, event: SshSupervisorEvent) -> bool {
        match self.event_tx.try_send(event) {
            Ok(()) => {
                if let Some(ref wake) = self.on_event_wake {
                    wake();
                }
                true
            }
            Err(mpsc::TrySendError::Disconnected(ev) | mpsc::TrySendError::Full(ev)) => {
                drop(ev);
                false
            }
        }
    }

    fn shutdown_all_attempts(&mut self) {
        let now = Instant::now();
        let active_ids: Vec<u64> = self.attempts.keys().copied().collect();
        for id in active_ids {
            self.drain_stderr_final(id);
            if let Some(entry) = self.attempts.get_mut(&id)
                && let Some(f) = entry.stderr.take()
            {
                self.reactor.del_read(f.as_raw_fd());
                drop(f);
            }
            if let Some(entry) = self.attempts.get_mut(&id) {
                match entry.child.try_wait() {
                    Ok(Some(_)) | Err(_) => {
                        if let Some(p) = entry.pid {
                            self.reactor.del_proc_exit(p);
                        }
                        self.slot_to_attempt.remove(&entry.slot);
                        self.attempts.remove(&id);
                    }
                    Ok(None) => {
                        if entry.cancel_stage == CancelStage::Active {
                            if self.cancel_grace.is_zero() {
                                entry.cancel_stage = CancelStage::KillSent;
                                if let Some(p) = entry.pid {
                                    send_signal(p, libc::SIGKILL);
                                }
                            } else {
                                entry.cancel_stage = CancelStage::TermSent;
                                if let Some(p) = entry.pid {
                                    send_signal(p, libc::SIGTERM);
                                }
                            }
                        }
                    }
                }
            }
        }

        if !self.attempts.is_empty() && !self.cancel_grace.is_zero() {
            let kill_deadline = now + self.cancel_grace;
            let mut os_events = Vec::with_capacity(64);
            while !self.attempts.is_empty() {
                let remaining = kill_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                let wait_ms = duration_to_wait_ms(remaining).min(10);
                drop(self.reactor.wait(&mut os_events, Some(wait_ms)));
                let ids: Vec<u64> = self.attempts.keys().copied().collect();
                for id in ids {
                    if let Some(entry) = self.attempts.get_mut(&id)
                        && matches!(entry.child.try_wait(), Ok(Some(_)) | Err(_))
                    {
                        if let Some(p) = entry.pid {
                            self.reactor.del_proc_exit(p);
                        }
                        self.slot_to_attempt.remove(&entry.slot);
                        self.attempts.remove(&id);
                    }
                }
            }
        }

        let remaining = std::mem::take(&mut self.attempts);
        for (_, mut entry) in remaining {
            if let Some(f) = entry.stderr.take() {
                self.reactor.del_read(f.as_raw_fd());
                drop(f);
            }
            if let Some(p) = entry.pid {
                self.reactor.del_proc_exit(p);
                if matches!(entry.child.try_wait(), Ok(None)) {
                    send_signal(p, libc::SIGKILL);
                    drop(entry.child.wait());
                }
            } else {
                drop(entry.child.wait());
            }
        }
        self.slot_to_attempt.clear();
        self.deadlines = DeadlineHeap::new();
        #[cfg(test)]
        self.sync_active_count();
    }

    #[cfg(test)]
    fn sync_active_count(&self) {
        self.active_attempts
            .store(self.attempts.len(), Ordering::Release);
    }
}

const fn make_token(kind: u64, slot: u64) -> u64 {
    (kind << KIND_SHIFT) | (slot & SLOT_MASK)
}

const fn split_token(token: u64) -> (u64, u64) {
    (token >> KIND_SHIFT, token & SLOT_MASK)
}

const fn reap_retry_delay(attempts: u8) -> Duration {
    let shift = if attempts > 3 { 3 } else { attempts };
    let ms = REAP_RETRY_BASE_MS.saturating_mul(1u64 << shift);
    let capped = if ms > REAP_RETRY_MAX_MS {
        REAP_RETRY_MAX_MS
    } else {
        ms
    };
    Duration::from_millis(capped)
}

fn ensure_cloexec(fd: RawFd) -> io::Result<()> {
    // SAFETY: `fcntl` queries and updates `FD_CLOEXEC` on an open descriptor.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFD);
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        if (flags & libc::FD_CLOEXEC) == 0
            && libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) < 0
        {
            return Err(io::Error::last_os_error());
        }
        let verified = libc::fcntl(fd, libc::F_GETFD);
        if verified < 0 || (verified & libc::FD_CLOEXEC) == 0 {
            return Err(io::Error::other("FD_CLOEXEC verification failed"));
        }
    }
    Ok(())
}

fn send_signal(pid: i32, sig: i32) {
    if pid <= 0 {
        return;
    }
    // SAFETY: `pid` is an un-reaped child process owned by this supervisor.
    unsafe {
        libc::kill(pid, sig);
    }
}

fn classify_stderr(captured: &[u8]) -> Option<SshClientFailure> {
    if captured.is_empty() {
        return None;
    }
    let text = String::from_utf8_lossy(captured).to_ascii_lowercase();
    if text.contains("host key verification failed")
        || text.contains("offending")
        || text.contains("known_hosts")
        || text.contains("remote host identification has changed")
    {
        return Some(SshClientFailure::HostKeyRejected);
    }
    if text.contains("permission denied")
        || text.contains("authentication failed")
        || text.contains("too many authentication failures")
    {
        return Some(SshClientFailure::AuthFailed);
    }
    if text.contains("operation timed out") || text.contains("connection timed out") {
        return Some(SshClientFailure::ConnectTimeout);
    }
    if text.contains("connection refused") {
        return Some(SshClientFailure::ConnectionRefused);
    }
    None
}

fn classify_exit_failure(
    was_cancelled: bool,
    success: bool,
    signal: Option<i32>,
    stderr_capture: &[u8],
) -> SshClientFailure {
    if was_cancelled {
        return SshClientFailure::Cancelled;
    }
    if success {
        return SshClientFailure::ProcessExited;
    }
    if let Some(classified) = classify_stderr(stderr_capture) {
        return classified;
    }
    if signal.is_some() {
        return SshClientFailure::ProcessSignaled;
    }
    SshClientFailure::ProcessExited
}

#[cfg(test)]
#[path = "client_test.rs"]
mod client_tests;
