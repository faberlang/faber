//! Half-close (`caelum:claude_scribe`) and full-duplex bidirectional stream relay routes
//! (`caelum:relay`, `caelum:relay_start`, `caelum:relay_wait`).
//!
//! Shares the process-global handle table and id counter owned by [`super`]. `claude_scribe`
//! sends write-side EOF without closing, removing, or invalidating the handle: plain TCP and Unix
//! streams call `Shutdown::Write`, while TLS streams queue and flush `close_notify` without
//! tearing down the read side. Repeat half-close calls on an open stream are idempotent no-ops.
//!
//! On Unix hosts, the relay engine drives both endpoints in one non-blocking `libc::poll` loop
//! so TCP, Unix, and TLS streams can be relayed in any combination with bounded 64 KiB buffering
//! and proper half-close propagation in each direction. `relay_start` moves ownership of both
//! stream handles onto a leaf-owned background thread (closing both on completion) so callers can
//! continue accepting and serving concurrent connections.

#[cfg(test)]
#[path = "tcp_relay_test.rs"]
mod tests;

use super::{Handle, close_handle, expect_int, next_id, put_handle, take_stream};
use crate::error::{LeafError, LeafErrorKind};
use crate::value::{Arg, Reply};
use std::collections::{HashMap, HashSet};
use std::io::{self, Read, Write};
use std::net::{Shutdown, TcpStream};
use std::sync::Mutex;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const RELAY_BUF_CAP: usize = 65_536;
const RELAY_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

/// Open stream ids whose write side has already been half-closed via `claude_scribe` or relay.
static HALF_CLOSED: Mutex<Option<HashSet<i64>>> = Mutex::new(None);
/// Active or completed background relay workers awaiting `relay_wait`.
static RELAYS: Mutex<Option<HashMap<i64, JoinHandle<Result<(u64, u64), LeafError>>>>> =
    Mutex::new(None);

fn with_half_closed<T>(f: impl FnOnce(&mut HashSet<i64>) -> T) -> T {
    let mut guard = match HALF_CLOSED.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(HashSet::new))
}

fn with_relays<T>(
    f: impl FnOnce(&mut HashMap<i64, JoinHandle<Result<(u64, u64), LeafError>>>) -> T,
) -> T {
    let mut guard = match RELAYS.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(HashMap::new))
}

pub(super) fn is_write_closed(id: i64) -> bool {
    with_half_closed(|set| set.contains(&id))
}

fn mark_write_closed(id: i64) {
    with_half_closed(|set| {
        set.insert(id);
    });
}

/// Remove per-id half-close or relay bookkeeping when `caelum:claude` closes a handle.
pub(super) fn clear_id(id: i64) {
    with_half_closed(|set| {
        set.remove(&id);
    });
    drop(with_relays(|map| map.remove(&id)));
}

/// Clear all half-close and background-relay bookkeeping during `reset_handles`.
pub(super) fn reset_state() {
    with_half_closed(HashSet::clear);
    with_relays(HashMap::clear);
}

/// Flush any buffered TLS records without blocking on reads or shutting down the TCP socket.
fn flush_tls_output<S: rustls::SideData>(
    conn: &mut rustls::ConnectionCommon<S>,
    sock: &mut TcpStream,
) -> io::Result<()> {
    while conn.wants_write() {
        match conn.write_tls(sock) {
            Ok(0) => return Err(io::Error::from(io::ErrorKind::WriteZero)),
            Ok(_) => {}
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    loop {
        match sock.flush() {
            Ok(()) => return Ok(()),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
}

/// Complete any pending TLS handshake and flush queued records before sending `close_notify`.
fn shutdown_tls_write<C, S>(stream: &mut rustls::StreamOwned<C, TcpStream>) -> io::Result<()>
where
    C: std::ops::DerefMut + std::ops::Deref<Target = rustls::ConnectionCommon<S>>,
    S: rustls::SideData,
{
    loop {
        match stream.flush() {
            Ok(()) => break,
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    if stream.conn.is_handshaking() {
        return Err(io::Error::from(io::ErrorKind::UnexpectedEof));
    }
    stream.conn.send_close_notify();
    flush_tls_output(&mut stream.conn, &mut stream.sock)
}

/// Send write-side EOF on a blocking stream handle without closing the read side.
fn shutdown_write_handle(handle: &mut Handle) -> io::Result<()> {
    match handle {
        #[cfg(unix)]
        Handle::UnixStream(stream) => stream.shutdown(Shutdown::Write),
        Handle::Stream(stream) => stream.shutdown(Shutdown::Write),
        Handle::TlsClient(stream) => shutdown_tls_write(stream),
        Handle::TlsServer(stream) => shutdown_tls_write(stream),
        #[cfg(unix)]
        Handle::UnixListener(_) => Ok(()),
        Handle::Listener(_) | Handle::TlsListener { .. } | Handle::Udp(_) => Ok(()),
    }
}

/// Format relay byte counts as the `{a_to_b, b_to_a}` reply map.
fn relay_stats_reply(a_to_b: u64, b_to_a: u64) -> Reply {
    Reply::Map(vec![
        (
            "a_to_b".to_owned(),
            Reply::Int(i64::try_from(a_to_b).unwrap_or(i64::MAX)),
        ),
        (
            "b_to_a".to_owned(),
            Reply::Int(i64::try_from(b_to_a).unwrap_or(i64::MAX)),
        ),
    ])
}

/// Idempotently half-close the write side of a connected TCP, Unix, or TLS stream.
pub(super) fn shutdown_write(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:claude_scribe";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let mut handle = take_stream(id, ROUTE)?;
    if is_write_closed(id) {
        put_handle(id, handle);
        return Ok(Reply::Unit);
    }
    let result = shutdown_write_handle(&mut handle);
    if result.is_ok() {
        mark_write_closed(id);
    }
    put_handle(id, handle);
    result
        .map(|()| Reply::Unit)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))
}

/// Take two distinct connected stream handles, restoring the first if taking the second fails.
fn take_stream_pair(
    route: &'static str,
    id_a: i64,
    id_b: i64,
) -> Result<(Handle, Handle), LeafError> {
    if id_a == id_b {
        return Err(LeafError::invalid_argument(
            route,
            "cannot relay a stream to itself",
        ));
    }
    let handle_a = take_stream(id_a, route)?;
    match take_stream(id_b, route) {
        Ok(handle_b) => Ok((handle_a, handle_b)),
        Err(err) => {
            put_handle(id_a, handle_a);
            Err(err)
        }
    }
}

/// Pump bytes bidirectionally between two open streams until both directions reach EOF.
///
/// Both handles are restored to the handle table on completion or error so callers retain
/// ownership and may inspect or close them afterward.
pub(super) fn relay(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:relay";
    let id_a = expect_int(ROUTE, args, 0, "a")?;
    let id_b = expect_int(ROUTE, args, 1, "b")?;
    let (mut handle_a, mut handle_b) = take_stream_pair(ROUTE, id_a, id_b)?;
    let (result, a_write_closed, b_write_closed) = run_relay(&mut handle_a, &mut handle_b, ROUTE);
    if a_write_closed {
        mark_write_closed(id_a);
    }
    if b_write_closed {
        mark_write_closed(id_b);
    }
    put_handle(id_a, handle_a);
    put_handle(id_b, handle_b);
    result.map(|(a_to_b, b_to_a)| relay_stats_reply(a_to_b, b_to_a))
}

/// Spawn a background full-duplex relay owning both streams until completion.
///
/// Both stream handles are removed from the handle table and closed automatically when the relay
/// terminates. Returns a relay handle id to await with `caelum:relay_wait`.
pub(super) fn relay_start(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:relay_start";
    let id_a = expect_int(ROUTE, args, 0, "a")?;
    let id_b = expect_int(ROUTE, args, 1, "b")?;
    let (mut handle_a, mut handle_b) = take_stream_pair(ROUTE, id_a, id_b)?;
    with_half_closed(|set| {
        set.remove(&id_a);
        set.remove(&id_b);
    });
    let relay_id = next_id();
    let thread = std::thread::Builder::new()
        .name(format!("faber-relay-{relay_id}"))
        .spawn(move || {
            let (result, _, _) = run_relay(&mut handle_a, &mut handle_b, ROUTE);
            close_handle(handle_a);
            close_handle(handle_b);
            result
        })
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    with_relays(|map| {
        map.insert(relay_id, thread);
    });
    Ok(Reply::Int(relay_id))
}

/// Block until a background relay finishes and return its `{a_to_b, b_to_a}` byte counts.
pub(super) fn relay_wait(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:relay_wait";
    let relay_id = expect_int(ROUTE, args, 0, "id")?;
    let Some(thread) = with_relays(|map| map.remove(&relay_id)) else {
        return Err(LeafError::closed(ROUTE, "relay closed"));
    };
    let result = thread.join().map_err(|_| {
        LeafError::with_kind_and_path(LeafErrorKind::Io, ROUTE, "", "relay thread panicked")
    })?;
    result.map(|(a_to_b, b_to_a)| relay_stats_reply(a_to_b, b_to_a))
}

/// Return `(result, a_write_shutdown, b_write_shutdown)`.
#[cfg(unix)]
fn run_relay(
    handle_a: &mut Handle,
    handle_b: &mut Handle,
    route: &'static str,
) -> (Result<(u64, u64), LeafError>, bool, bool) {
    let mut a = RelaySide::new(handle_a);
    let mut b = RelaySide::new(handle_b);
    let result = run_relay_unix(&mut a, &mut b, route);
    let a_shutdown = a.write_shutdown;
    let b_shutdown = b.write_shutdown;
    drop(a.set_nonblocking(false));
    drop(b.set_nonblocking(false));
    (result, a_shutdown, b_shutdown)
}

#[cfg(unix)]
struct RelaySide<'a> {
    handle: &'a mut Handle,
    read_eof: bool,
    tls_sock_eof: bool,
    write_shutdown: bool,
    write_blocked: bool,
}

#[cfg(unix)]
impl<'a> RelaySide<'a> {
    fn new(handle: &'a mut Handle) -> Self {
        Self {
            handle,
            read_eof: false,
            tls_sock_eof: false,
            write_shutdown: false,
            write_blocked: false,
        }
    }

    fn raw_fd(&self) -> std::os::unix::io::RawFd {
        use std::os::unix::io::AsRawFd;
        match &*self.handle {
            Handle::Stream(stream) => stream.as_raw_fd(),
            Handle::UnixStream(stream) => stream.as_raw_fd(),
            Handle::TlsClient(stream) => stream.sock.as_raw_fd(),
            Handle::TlsServer(stream) => stream.sock.as_raw_fd(),
            Handle::UnixListener(_)
            | Handle::Listener(_)
            | Handle::TlsListener { .. }
            | Handle::Udp(_) => -1,
        }
    }

    fn set_nonblocking(&self, nonblocking: bool) -> io::Result<()> {
        match &*self.handle {
            Handle::Stream(stream) => stream.set_nonblocking(nonblocking),
            Handle::UnixStream(stream) => stream.set_nonblocking(nonblocking),
            Handle::TlsClient(stream) => stream.sock.set_nonblocking(nonblocking),
            Handle::TlsServer(stream) => stream.sock.set_nonblocking(nonblocking),
            Handle::UnixListener(_)
            | Handle::Listener(_)
            | Handle::TlsListener { .. }
            | Handle::Udp(_) => Ok(()),
        }
    }

    fn is_handshaking(&self) -> bool {
        match &*self.handle {
            Handle::TlsClient(stream) => stream.conn.is_handshaking(),
            Handle::TlsServer(stream) => stream.conn.is_handshaking(),
            _ => false,
        }
    }

    fn wants_write(&self) -> bool {
        match &*self.handle {
            Handle::TlsClient(stream) => stream.conn.wants_write(),
            Handle::TlsServer(stream) => stream.conn.wants_write(),
            _ => false,
        }
    }

    fn poll_events(&self, want_app_read: bool, want_app_write: bool) -> i16 {
        let mut events = 0_i16;
        match &*self.handle {
            Handle::TlsClient(stream) => {
                if !self.tls_sock_eof
                    && stream.conn.wants_read()
                    && (want_app_read || stream.conn.is_handshaking())
                {
                    events |= libc::POLLIN;
                }
                if stream.conn.wants_write() {
                    events |= libc::POLLOUT;
                }
            }
            Handle::TlsServer(stream) => {
                if !self.tls_sock_eof
                    && stream.conn.wants_read()
                    && (want_app_read || stream.conn.is_handshaking())
                {
                    events |= libc::POLLIN;
                }
                if stream.conn.wants_write() {
                    events |= libc::POLLOUT;
                }
            }
            Handle::Stream(_) | Handle::UnixStream(_) => {
                if want_app_read {
                    events |= libc::POLLIN;
                }
                if want_app_write {
                    events |= libc::POLLOUT;
                }
            }
            Handle::UnixListener(_)
            | Handle::Listener(_)
            | Handle::TlsListener { .. }
            | Handle::Udp(_) => {}
        }
        events
    }

    fn pump_tls(&mut self, allow_read_tls: bool, progress: &mut bool) -> io::Result<()> {
        match self.handle {
            Handle::TlsClient(stream) => pump_tls_io(
                &mut stream.conn,
                &mut stream.sock,
                &mut self.tls_sock_eof,
                &mut self.write_blocked,
                allow_read_tls,
                progress,
            ),
            Handle::TlsServer(stream) => pump_tls_io(
                &mut stream.conn,
                &mut stream.sock,
                &mut self.tls_sock_eof,
                &mut self.write_blocked,
                allow_read_tls,
                progress,
            ),
            _ => Ok(()),
        }
    }

    fn drain_into(&mut self, buf: &mut Vec<u8>, progress: &mut bool) -> io::Result<()> {
        if self.read_eof || buf.len() >= RELAY_BUF_CAP {
            return Ok(());
        }
        let mut scratch = [0_u8; 16_384];
        while buf.len() < RELAY_BUF_CAP {
            let max = (RELAY_BUF_CAP - buf.len()).min(scratch.len());
            let read = match self.handle {
                Handle::Stream(stream) => stream.read(&mut scratch[..max]),
                Handle::UnixStream(stream) => stream.read(&mut scratch[..max]),
                Handle::TlsClient(stream) => stream.conn.reader().read(&mut scratch[..max]),
                Handle::TlsServer(stream) => stream.conn.reader().read(&mut scratch[..max]),
                _ => Ok(0),
            };
            match read {
                Ok(0) => {
                    self.read_eof = true;
                    *progress = true;
                    break;
                }
                Ok(n) => {
                    buf.extend_from_slice(&scratch[..n]);
                    *progress = true;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
        Ok(())
    }

    fn flush_from(
        &mut self,
        buf: &mut Vec<u8>,
        total: &mut u64,
        progress: &mut bool,
    ) -> io::Result<()> {
        if buf.is_empty() || self.write_blocked || self.is_handshaking() {
            return Ok(());
        }
        let mut written = 0_usize;
        let result = loop {
            if written >= buf.len() {
                break Ok(());
            }
            let write = match self.handle {
                Handle::Stream(stream) => stream.write(&buf[written..]),
                Handle::UnixStream(stream) => stream.write(&buf[written..]),
                Handle::TlsClient(stream) => stream.conn.writer().write(&buf[written..]),
                Handle::TlsServer(stream) => stream.conn.writer().write(&buf[written..]),
                _ => Ok(buf.len() - written),
            };
            match write {
                Ok(0) => break Ok(()),
                Ok(n) => {
                    written += n;
                    *total = total.saturating_add(n as u64);
                    *progress = true;
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break Ok(()),
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => break Err(err),
            }
        };
        if written == buf.len() {
            buf.clear();
        } else if written > 0 {
            buf.drain(..written);
        }
        result
    }

    fn half_close_write(&mut self, progress: &mut bool) -> io::Result<()> {
        if self.write_shutdown {
            return Ok(());
        }
        let result = match self.handle {
            Handle::Stream(stream) => stream.shutdown(Shutdown::Write),
            Handle::UnixStream(stream) => stream.shutdown(Shutdown::Write),
            Handle::TlsClient(stream) => {
                stream.conn.send_close_notify();
                Ok(())
            }
            Handle::TlsServer(stream) => {
                stream.conn.send_close_notify();
                Ok(())
            }
            _ => Ok(()),
        };
        match result {
            Ok(()) => {
                self.write_shutdown = true;
                *progress = true;
                Ok(())
            }
            Err(err) if err.kind() == io::ErrorKind::NotConnected => {
                // WHY: peer already disconnected before EOF propagation; treat write side as closed.
                self.write_shutdown = true;
                *progress = true;
                Ok(())
            }
            Err(err) => Err(err),
        }
    }
}

#[cfg(unix)]
fn pump_tls_io<S: rustls::SideData>(
    conn: &mut rustls::ConnectionCommon<S>,
    sock: &mut TcpStream,
    tls_sock_eof: &mut bool,
    write_blocked: &mut bool,
    allow_read_tls: bool,
    progress: &mut bool,
) -> io::Result<()> {
    if allow_read_tls && conn.wants_read() && !*tls_sock_eof {
        loop {
            match conn.read_tls(sock) {
                Ok(0) => {
                    *tls_sock_eof = true;
                    *progress = true;
                    break;
                }
                Ok(_) => {
                    *progress = true;
                    let state = conn
                        .process_new_packets()
                        .map_err(|err| io::Error::new(io::ErrorKind::InvalidData, err))?;
                    if state.peer_has_closed() {
                        *tls_sock_eof = true;
                        break;
                    }
                    if !conn.wants_read() {
                        break;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(err) => return Err(err),
            }
        }
    }
    while conn.wants_write() {
        match conn.write_tls(sock) {
            Ok(0) => {
                *write_blocked = true;
                break;
            }
            Ok(_) => {
                *write_blocked = false;
                *progress = true;
            }
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                *write_blocked = true;
                break;
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(err) => return Err(err),
        }
    }
    if !conn.wants_write() {
        *write_blocked = false;
    }
    Ok(())
}

#[cfg(unix)]
fn run_relay_unix(
    a: &mut RelaySide<'_>,
    b: &mut RelaySide<'_>,
    route: &'static str,
) -> Result<(u64, u64), LeafError> {
    a.set_nonblocking(true)
        .map_err(|err| LeafError::from_io(route, "", &err))?;
    b.set_nonblocking(true)
        .map_err(|err| LeafError::from_io(route, "", &err))?;

    let mut a_to_b = Vec::<u8>::new();
    let mut b_to_a = Vec::<u8>::new();
    let mut a_to_b_total = 0_u64;
    let mut b_to_a_total = 0_u64;
    let mut last_progress = Instant::now();

    loop {
        let mut progress = false;

        let a_allow_tls_read = (!a.read_eof && a_to_b.len() < RELAY_BUF_CAP) || a.is_handshaking();
        let b_allow_tls_read = (!b.read_eof && b_to_a.len() < RELAY_BUF_CAP) || b.is_handshaking();
        a.pump_tls(a_allow_tls_read, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        b.pump_tls(b_allow_tls_read, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;

        a.drain_into(&mut a_to_b, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        b.drain_into(&mut b_to_a, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;

        b.flush_from(&mut a_to_b, &mut a_to_b_total, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        a.flush_from(&mut b_to_a, &mut b_to_a_total, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;

        if a.read_eof && a_to_b.is_empty() && !b.write_shutdown {
            b.half_close_write(&mut progress)
                .map_err(|err| LeafError::from_io(route, "", &err))?;
        }
        if b.read_eof && b_to_a.is_empty() && !a.write_shutdown {
            a.half_close_write(&mut progress)
                .map_err(|err| LeafError::from_io(route, "", &err))?;
        }

        // Flush any newly queued plaintext or TLS close_notify alerts immediately.
        a.pump_tls(false, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        b.pump_tls(false, &mut progress)
            .map_err(|err| LeafError::from_io(route, "", &err))?;

        let a_done = a.read_eof && a_to_b.is_empty() && b.write_shutdown && !b.wants_write();
        let b_done = b.read_eof && b_to_a.is_empty() && a.write_shutdown && !a.wants_write();
        if a_done && b_done {
            return Ok((a_to_b_total, b_to_a_total));
        }

        if progress {
            last_progress = Instant::now();
            continue;
        }

        let elapsed = last_progress.elapsed();
        if elapsed >= RELAY_IDLE_TIMEOUT {
            return Err(LeafError::with_kind_and_path(
                LeafErrorKind::TimedOut,
                route,
                "",
                "relay idle timeout",
            ));
        }
        let timeout_ms = i32::try_from(RELAY_IDLE_TIMEOUT.saturating_sub(elapsed).as_millis())
            .unwrap_or(i32::MAX)
            .max(1);

        let a_events = a.poll_events(
            !a.read_eof && a_to_b.len() < RELAY_BUF_CAP,
            !b_to_a.is_empty(),
        );
        let b_events = b.poll_events(
            !b.read_eof && b_to_a.len() < RELAY_BUF_CAP,
            !a_to_b.is_empty(),
        );
        let mut fds = [
            libc::pollfd {
                fd: if a_events == 0 { -1 } else { a.raw_fd() },
                events: a_events,
                revents: 0,
            },
            libc::pollfd {
                fd: if b_events == 0 { -1 } else { b.raw_fd() },
                events: b_events,
                revents: 0,
            },
        ];
        if fds[0].fd == -1 && fds[1].fd == -1 {
            return Ok((a_to_b_total, b_to_a_total));
        }

        // SAFETY: `fds` is a valid initialized 2-element stack array matching `nfds = 2`.
        let ready = unsafe { libc::poll(fds.as_mut_ptr(), 2, timeout_ms) };
        if ready < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(LeafError::from_io(route, "", &err));
        }
        if (fds[0].revents | fds[1].revents) & libc::POLLNVAL != 0 {
            return Err(LeafError::with_kind_and_path(
                LeafErrorKind::Io,
                route,
                "",
                "invalid relay socket descriptor",
            ));
        }
    }
}

#[cfg(not(unix))]
fn run_relay(
    handle_a: &mut Handle,
    handle_b: &mut Handle,
    route: &'static str,
) -> (Result<(u64, u64), LeafError>, bool, bool) {
    run_relay_blocking(handle_a, handle_b, route)
}

/// Blocking two-thread TCP relay used on non-Unix hosts and exercised directly by Unix tests.
#[cfg(any(not(unix), test))]
fn run_relay_blocking(
    handle_a: &mut Handle,
    handle_b: &mut Handle,
    route: &'static str,
) -> (Result<(u64, u64), LeafError>, bool, bool) {
    use std::sync::atomic::{AtomicBool, Ordering};

    struct WakeGuard<'a> {
        a: &'a TcpStream,
        b: &'a TcpStream,
        failed: &'a AtomicBool,
        armed: bool,
    }

    impl<'a> WakeGuard<'a> {
        fn new(a: &'a TcpStream, b: &'a TcpStream, failed: &'a AtomicBool) -> Self {
            Self {
                a,
                b,
                failed,
                armed: true,
            }
        }

        fn disarm(&mut self) {
            self.armed = false;
        }

        fn wake(&mut self) {
            if self.armed {
                self.armed = false;
                self.failed.store(true, Ordering::Release);
                // Wake both blocking pumps if either side hits a fatal error or panics.
                drop(self.a.shutdown(Shutdown::Both));
                drop(self.b.shutdown(Shutdown::Both));
            }
        }
    }

    impl Drop for WakeGuard<'_> {
        fn drop(&mut self) {
            self.wake();
        }
    }

    fn record_first_error(slot: &Mutex<Option<io::Error>>, failed: &AtomicBool, err: io::Error) {
        let mut guard = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if guard.is_none() {
            *guard = Some(err);
        }
        failed.store(true, Ordering::Release);
    }

    let (Handle::Stream(stream_a), Handle::Stream(stream_b)) = (handle_a, handle_b) else {
        return (
            Err(LeafError::unavailable(
                route,
                "TLS relay requires a Unix host",
            )),
            false,
            false,
        );
    };
    let (Ok(mut a_read), Ok(mut a_write)) = (stream_a.try_clone(), stream_a.try_clone()) else {
        return (
            Err(LeafError::with_kind_and_path(
                LeafErrorKind::Io,
                route,
                "",
                "failed to clone stream",
            )),
            false,
            false,
        );
    };
    let (Ok(mut b_read), Ok(mut b_write)) = (stream_b.try_clone(), stream_b.try_clone()) else {
        return (
            Err(LeafError::with_kind_and_path(
                LeafErrorKind::Io,
                route,
                "",
                "failed to clone stream",
            )),
            false,
            false,
        );
    };
    let wake_a: &TcpStream = stream_a;
    let wake_b: &TcpStream = stream_b;
    let first_error = Mutex::new(None);
    let failed = AtomicBool::new(false);
    let pump = |src: &mut TcpStream, dst: &mut TcpStream| -> Option<u64> {
        let mut guard = WakeGuard::new(wake_a, wake_b, &failed);
        let result = (|| -> io::Result<u64> {
            let count = io::copy(src, dst)?;
            if failed.load(Ordering::Acquire) {
                return Ok(count);
            }
            dst.flush()?;
            match dst.shutdown(Shutdown::Write) {
                Ok(()) => Ok(count),
                Err(err) if err.kind() == io::ErrorKind::NotConnected => Ok(count),
                Err(err) => Err(err),
            }
        })();
        match result {
            Ok(count) => {
                guard.disarm();
                Some(count)
            }
            Err(err) => {
                record_first_error(&first_error, &failed, err);
                guard.wake();
                None
            }
        }
    };
    let (ab, ba) = std::thread::scope(|scope| {
        let t_ab = scope.spawn(move || pump(&mut a_read, &mut b_write));
        let ba = pump(&mut b_read, &mut a_write);
        let ab = t_ab.join();
        (ab, ba)
    });
    if let Some(err) = first_error
        .into_inner()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
    {
        return (Err(LeafError::from_io(route, "", &err)), false, false);
    }
    match (ab, ba) {
        (Ok(Some(a_to_b)), Some(b_to_a)) => (Ok((a_to_b, b_to_a)), true, true),
        (Err(_), _) => (
            Err(LeafError::from_io(
                route,
                "",
                &io::Error::other("relay thread panicked"),
            )),
            false,
            false,
        ),
        (_, _) => (
            Err(LeafError::from_io(
                route,
                "",
                &io::Error::other("relay pump failed"),
            )),
            false,
            false,
        ),
    }
}
