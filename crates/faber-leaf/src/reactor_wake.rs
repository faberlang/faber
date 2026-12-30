//! Shared Unix command-queue, wake-pipe notification, drain, pending-bit reset,
//! recheck, and shutdown coordination over existing `kqueue`/`epoll` reactors.
//!
//! Callers keep their own [`faber_channel_wire::reactor::Reactor`] registrations
//! and domain wake tokens; this module owns the enqueue/wake/drain/recheck
//! protocol so senders and waiters cannot lose wakeups, drop accepted commands
//! across shutdown, or hot-spin on `EINTR`, full pipes, or closed pipe endpoints.

#[cfg(test)]
#[path = "reactor_wake_test.rs"]
mod reactor_wake_test;

use std::io;

/// Maximum consecutive `EINTR` retries for a single wake-pipe read or write.
const MAX_EINTR_RETRIES: u32 = 64;

/// Maximum `read(2)` iterations per wake-pipe drain call (64 × 4 KiB = 256 KiB).
#[cfg(unix)]
const MAX_DRAIN_READS: usize = 64;

/// Stack buffer size for draining pending wake bytes from a pipe read end.
#[cfg(unix)]
const DRAIN_BUF_BYTES: usize = 4096;

/// Outcome of a single wake-pipe notification attempt.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WakeWrite {
    /// A wake byte was written to the pipe.
    Signaled,
    /// Skipped the pipe write because `wake_pending` was already set.
    Coalesced,
    /// The pipe buffer is already full (`EAGAIN`/`EWOULDBLOCK`), so it is already readable.
    AlreadyFull,
    /// The pipe write end is closed, the read end disconnected (`EPIPE`/`EBADF`),
    /// or the syscall returned an unrecoverable error.
    Closed,
    /// Consecutive `EINTR` responses hit the retry cap without writing a byte;
    /// callers clear `wake_pending` so later senders are not permanently suppressed.
    Deferred,
}

/// Outcome of draining pending bytes from the wake pipe read end.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WakeDrain {
    /// Drained the reported byte count without hitting EOF or fatal errors.
    /// The pipe either returned `EAGAIN`/`EWOULDBLOCK` or hit the per-call read cap
    /// (in which case the level-triggered reactor wakes again on the next poll).
    Drained(usize),
    /// Pipe write end reached EOF (`Ok(0)`) or returned an unrecoverable error (`EBADF`, etc.).
    Closed,
}

/// Result of attempting to enqueue a command onto a reactor queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SendStatus {
    /// Command was accepted into the channel; carries the wake notification outcome.
    Accepted(WakeWrite),
    /// Shutdown has already begun or the receiver disconnected; command was rejected.
    Closed,
}

impl SendStatus {
    /// Whether the command was accepted into the queue.
    pub(crate) const fn is_accepted(self) -> bool {
        matches!(self, Self::Accepted(_))
    }
}

/// Outcome of one drain/reset/recheck pass on the reactor thread.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DrainOutcome {
    /// Queue was observed empty after clearing `wake_pending`; safe to park while idle.
    Idle,
    /// Command channel disconnected after draining all previously accepted commands.
    Closed,
    /// The wake pipe reached EOF or failed fatally while the command channel is still open.
    /// Callers should deregister the wake fd from the reactor to avoid hot-spinning on EOF.
    WakePipeClosed,
}

/// Write one wake byte using `write_one`, retrying `EINTR` up to a bounded cap and
/// mapping `WouldBlock`/`EAGAIN` and `EPIPE`/`EBADF` without hot retry loops.
pub(crate) fn write_wake_with<F>(mut write_one: F) -> WakeWrite
where
    F: FnMut() -> io::Result<usize>,
{
    let mut eintr_retries = 0u32;
    loop {
        match write_one() {
            Ok(0) => return WakeWrite::Closed,
            Ok(_) => return WakeWrite::Signaled,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                if eintr_retries >= MAX_EINTR_RETRIES {
                    return WakeWrite::Deferred;
                }
                eintr_retries += 1;
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                return WakeWrite::AlreadyFull;
            }
            Err(err) if err.kind() == io::ErrorKind::BrokenPipe => {
                return WakeWrite::Closed;
            }
            #[cfg(unix)]
            Err(err) if matches!(err.raw_os_error(), Some(libc::EAGAIN)) => {
                return WakeWrite::AlreadyFull;
            }
            #[cfg(unix)]
            Err(err) if matches!(err.raw_os_error(), Some(libc::EPIPE | libc::EBADF)) => {
                return WakeWrite::Closed;
            }
            Err(_) => return WakeWrite::Closed,
        }
    }
}

/// Drain pending bytes using `read_chunk`, retrying `EINTR` up to a bounded cap and
/// bounding total iterations per call so a saturated pipe cannot starve sockets or timers.
pub(crate) fn drain_wake_with<F>(mut read_chunk: F, max_reads: usize) -> WakeDrain
where
    F: FnMut() -> io::Result<usize>,
{
    let mut total = 0usize;
    let mut reads = 0usize;
    let mut eintr_retries = 0u32;
    while reads < max_reads {
        match read_chunk() {
            Ok(0) => return WakeDrain::Closed,
            Ok(n) => {
                total = total.saturating_add(n);
                reads += 1;
                eintr_retries = 0;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {
                if eintr_retries >= MAX_EINTR_RETRIES {
                    return WakeDrain::Drained(total);
                }
                eintr_retries += 1;
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                return WakeDrain::Drained(total);
            }
            #[cfg(unix)]
            Err(err) if matches!(err.raw_os_error(), Some(libc::EAGAIN)) => {
                return WakeDrain::Drained(total);
            }
            Err(_) => return WakeDrain::Closed,
        }
    }
    WakeDrain::Drained(total)
}

#[cfg(unix)]
mod unix_wake {
    use super::{
        DRAIN_BUF_BYTES, DrainOutcome, MAX_DRAIN_READS, SendStatus, WakeDrain, WakeWrite,
        drain_wake_with, write_wake_with,
    };
    use faber_channel_wire::sys::{close_fd, make_wake_pipe};
    use std::io;
    use std::os::unix::io::RawFd;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver, Sender, TryRecvError};
    use std::sync::{Arc, Mutex, MutexGuard};

    fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
        match mutex.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Write a single wake byte to a non-blocking Unix wake pipe.
    pub(crate) fn signal_wake_fd(write_fd: RawFd) -> WakeWrite {
        let byte = [1u8; 1];
        write_wake_with(|| {
            // SAFETY: `byte` is valid for a 1-byte write on `write_fd`.
            let n = unsafe { libc::write(write_fd, byte.as_ptr().cast(), 1) };
            if n < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(usize::try_from(n).unwrap_or(0))
            }
        })
    }

    /// Drain pending wake bytes from a non-blocking Unix wake pipe read end.
    pub(crate) fn drain_wake_fd(read_fd: RawFd) -> WakeDrain {
        let mut buf = [0u8; DRAIN_BUF_BYTES];
        drain_wake_with(
            || {
                // SAFETY: `buf` is valid writable storage of `buf.len()` bytes.
                let n = unsafe { libc::read(read_fd, buf.as_mut_ptr().cast(), buf.len()) };
                if n < 0 {
                    Err(io::Error::last_os_error())
                } else {
                    Ok(usize::try_from(n).unwrap_or(0))
                }
            },
            MAX_DRAIN_READS,
        )
    }

    /// Shared atomic pending and shutdown flags connecting senders and the waiter.
    #[derive(Debug, Default)]
    struct WakeSignal {
        wake_pending: AtomicBool,
        closed: AtomicBool,
    }

    /// Cloneable handle that coalesces and writes wake-pipe notifications.
    #[derive(Clone, Debug)]
    pub(crate) struct WakeNotifier {
        write_fd: Arc<Mutex<Option<RawFd>>>,
        signal: Arc<WakeSignal>,
    }

    impl WakeNotifier {
        fn write_raw(&self) -> WakeWrite {
            let guard = lock_unpoisoned(&self.write_fd);
            let Some(fd) = *guard else {
                return WakeWrite::Closed;
            };
            signal_wake_fd(fd)
        }

        /// Signal the wake pipe if `wake_pending` was not already set.
        ///
        /// If `EINTR` exhausted the bounded retry cap, clears `wake_pending` so
        /// subsequent senders are not suppressed by a stale pending flag.
        pub(crate) fn notify(&self) -> WakeWrite {
            if self.signal.wake_pending.swap(true, Ordering::SeqCst) {
                return WakeWrite::Coalesced;
            }
            let res = self.write_raw();
            if res == WakeWrite::Deferred {
                self.signal.wake_pending.store(false, Ordering::SeqCst);
            }
            res
        }

        /// Unconditionally mark `wake_pending` and write a wake byte (used for shutdown).
        pub(crate) fn force_notify(&self) -> WakeWrite {
            self.signal.wake_pending.store(true, Ordering::SeqCst);
            let res = self.write_raw();
            if res == WakeWrite::Deferred {
                self.signal.wake_pending.store(false, Ordering::SeqCst);
            }
            res
        }

        /// Close and clear the wake-pipe write descriptor (idempotent).
        ///
        /// Callers that share the raw fd with auxiliary threads (e.g., DNS workers)
        /// must join those threads before calling `close_write_fd`.
        pub(crate) fn close_write_fd(&self) {
            let fd = lock_unpoisoned(&self.write_fd).take();
            if let Some(raw) = fd {
                close_fd(raw);
            }
        }

        /// Whether shutdown has been initiated on the sender side.
        #[cfg(test)]
        pub(crate) fn is_closed(&self) -> bool {
            self.signal.closed.load(Ordering::Acquire)
        }

        #[cfg(test)]
        pub(crate) fn force_pending_for_test(&self, pending: bool) {
            self.signal.wake_pending.store(pending, Ordering::SeqCst);
        }

        #[cfg(test)]
        pub(crate) fn notify_with_writer<F>(&self, write_one: F) -> WakeWrite
        where
            F: FnMut() -> io::Result<usize>,
        {
            if self.signal.wake_pending.swap(true, Ordering::SeqCst) {
                return WakeWrite::Coalesced;
            }
            let res = write_wake_with(write_one);
            if res == WakeWrite::Deferred {
                self.signal.wake_pending.store(false, Ordering::SeqCst);
            }
            res
        }
    }

    /// Thread-safe command sender synchronized with graceful shutdown and wake coalescing.
    pub(crate) struct CommandSender<T> {
        tx: Mutex<Option<Sender<T>>>,
        wake: WakeNotifier,
    }

    impl<T> CommandSender<T> {
        /// Enqueue `cmd` unless shutdown has already begun, then ring the wake pipe.
        ///
        /// Holds the sender lock across the `closed` check and channel push so every
        /// command that returns [`SendStatus::Accepted`] is strictly ordered ahead of
        /// any subsequent [`Self::begin_shutdown`] marker and channel disconnect.
        pub(crate) fn send(&self, cmd: T) -> SendStatus {
            let sent = self.send_deferred_wake(cmd);
            if !sent {
                return SendStatus::Closed;
            }
            SendStatus::Accepted(self.wake.notify())
        }

        /// Enqueue `cmd` without ringing the wake pipe, for callers that batch multiple
        /// sends and invoke [`WakeNotifier::notify`] once afterward.
        pub(crate) fn send_deferred_wake(&self, cmd: T) -> bool {
            let guard = lock_unpoisoned(&self.tx);
            if self.signal_closed() {
                return false;
            }
            guard.as_ref().is_some_and(|tx| tx.send(cmd).is_ok())
        }

        /// Mark the queue closed, optionally enqueue a final shutdown command ahead of
        /// channel disconnect, drop the sender, and unconditionally wake the reactor.
        ///
        /// Idempotent: subsequent calls after shutdown has begun return [`WakeWrite::Closed`].
        pub(crate) fn begin_shutdown(&self, shutdown_cmd: Option<T>) -> WakeWrite {
            let queued = {
                let mut guard = lock_unpoisoned(&self.tx);
                self.wake.signal.closed.store(true, Ordering::SeqCst);
                let Some(tx) = guard.take() else {
                    return WakeWrite::Closed;
                };
                if let Some(cmd) = shutdown_cmd {
                    tx.send(cmd).is_ok()
                } else {
                    true
                }
            };
            if queued {
                self.wake.force_notify()
            } else {
                WakeWrite::Closed
            }
        }

        /// Borrow the underlying wake notifier (e.g., to flush a batched send burst).
        pub(crate) const fn wake(&self) -> &WakeNotifier {
            &self.wake
        }

        /// Whether shutdown has been initiated.
        #[cfg(test)]
        pub(crate) fn is_closed(&self) -> bool {
            self.signal_closed()
        }

        /// Close and clear the wake-pipe write descriptor (idempotent).
        pub(crate) fn close_write_fd(&self) {
            self.wake.close_write_fd();
        }

        fn signal_closed(&self) -> bool {
            self.wake.signal.closed.load(Ordering::Acquire)
        }
    }

    /// Reactor-thread receiver owning the wake-pipe read end and command channel receiver.
    pub(crate) struct CommandReceiver<T> {
        rx: Receiver<T>,
        wake_read_fd: Option<RawFd>,
        wake_pipe_closed: bool,
        signal: Arc<WakeSignal>,
    }

    impl<T> CommandReceiver<T> {
        /// Borrow the wake-pipe read descriptor for reactor registration/deregistration.
        pub(crate) const fn read_fd(&self) -> Option<RawFd> {
            self.wake_read_fd
        }

        /// Whether a wake notification is currently pending since the last reset.
        pub(crate) fn is_pending(&self) -> bool {
            self.signal.wake_pending.load(Ordering::Acquire)
        }

        /// Drain the wake pipe (if signaled) and all queued commands, clear `wake_pending`,
        /// and recheck the queue before reporting [`DrainOutcome::Idle`].
        ///
        /// Ordering guarantee:
        /// 1. Drain the wake pipe *before* clearing `wake_pending`, so a byte written by a
        ///    concurrent sender after `wake_pending` is cleared is never swallowed.
        /// 2. Drain the command queue until `Empty`.
        /// 3. Clear `wake_pending` with `SeqCst`.
        /// 4. Recheck and drain the command queue again to catch commands enqueued between
        ///    step 2 and step 3 whose senders coalesced onto the old pending bit.
        pub(crate) fn drain_commands<F>(&mut self, saw_wake_event: bool, on_cmd: F) -> DrainOutcome
        where
            F: FnMut(T),
        {
            self.drain_commands_inner(saw_wake_event, on_cmd, || {}, || {})
        }

        /// Test entry point exposing deterministic interleaving hooks immediately before
        /// and immediately after clearing `wake_pending`.
        #[cfg(test)]
        pub(crate) fn drain_commands_with_hooks<F, B, A>(
            &mut self,
            saw_wake_event: bool,
            on_cmd: F,
            before_reset: B,
            after_reset: A,
        ) -> DrainOutcome
        where
            F: FnMut(T),
            B: FnOnce(),
            A: FnOnce(),
        {
            self.drain_commands_inner(saw_wake_event, on_cmd, before_reset, after_reset)
        }

        fn drain_commands_inner<F, B, A>(
            &mut self,
            saw_wake_event: bool,
            mut on_cmd: F,
            before_reset: B,
            after_reset: A,
        ) -> DrainOutcome
        where
            F: FnMut(T),
            B: FnOnce(),
            A: FnOnce(),
        {
            let should_drain_pipe = !self.wake_pipe_closed
                && (saw_wake_event || self.signal.wake_pending.load(Ordering::Acquire));
            if should_drain_pipe
                && let Some(fd) = self.wake_read_fd
                && drain_wake_fd(fd) == WakeDrain::Closed
            {
                self.wake_pipe_closed = true;
            }

            let mut disconnected = false;
            loop {
                match self.rx.try_recv() {
                    Ok(cmd) => on_cmd(cmd),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if disconnected {
                self.signal.wake_pending.store(false, Ordering::SeqCst);
                return DrainOutcome::Closed;
            }

            before_reset();
            self.signal.wake_pending.store(false, Ordering::SeqCst);
            after_reset();

            loop {
                match self.rx.try_recv() {
                    Ok(cmd) => on_cmd(cmd),
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                }
            }
            if disconnected {
                return DrainOutcome::Closed;
            }
            if self.wake_pipe_closed {
                DrainOutcome::WakePipeClosed
            } else {
                DrainOutcome::Idle
            }
        }

        /// Close the wake-pipe read descriptor (idempotent).
        ///
        /// Callers must deregister [`Self::read_fd`] from their reactor before closing.
        pub(crate) fn close_read_fd(&mut self) {
            if let Some(fd) = self.wake_read_fd.take() {
                close_fd(fd);
            }
            self.wake_pipe_closed = true;
        }
    }

    impl<T> Drop for CommandReceiver<T> {
        fn drop(&mut self) {
            self.close_read_fd();
        }
    }

    /// Wrap an existing non-blocking wake pipe `(read_fd, write_fd)` in a coordinated
    /// command sender/receiver pair.
    pub(crate) fn wake_channel_from_pipe<T>(
        wake_read_fd: RawFd,
        wake_write_fd: RawFd,
    ) -> (CommandSender<T>, CommandReceiver<T>) {
        let (tx, rx) = mpsc::channel::<T>();
        let signal = Arc::new(WakeSignal::default());
        let wake = WakeNotifier {
            write_fd: Arc::new(Mutex::new(Some(wake_write_fd))),
            signal: Arc::clone(&signal),
        };
        let sender = CommandSender {
            tx: Mutex::new(Some(tx)),
            wake,
        };
        let receiver = CommandReceiver {
            rx,
            wake_read_fd: Some(wake_read_fd),
            wake_pipe_closed: false,
            signal,
        };
        (sender, receiver)
    }

    /// Create a fresh non-blocking wake pipe and coordinated command sender/receiver pair.
    ///
    /// # Errors
    ///
    /// Returns any OS error reported when creating or configuring the wake pipe.
    #[allow(dead_code)]
    pub(crate) fn wake_channel<T>() -> io::Result<(CommandSender<T>, CommandReceiver<T>)> {
        let (read_fd, write_fd) = make_wake_pipe()?;
        Ok(wake_channel_from_pipe(read_fd, write_fd))
    }
}

#[cfg(unix)]
pub(crate) use unix_wake::{
    CommandReceiver, CommandSender, drain_wake_fd, signal_wake_fd, wake_channel,
    wake_channel_from_pipe,
};
