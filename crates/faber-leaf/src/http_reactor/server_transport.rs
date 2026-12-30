//! Per-connection transport carrier, FSM state types, and timer/stat helpers.

#[cfg(unix)]
use super::parser::{HttpBodyDecoder, HttpHeadParser};
#[cfg(unix)]
use super::server_types::{HandleCleanup, ServerConfig, ServerEvent, ServerStats, dec_stat};
#[cfg(unix)]
use super::slab::{ByteQueue, DeadlineHeap, SlabKey, TimerKind};
#[cfg(unix)]
use super::sys::AsyncTlsStream;
#[cfg(unix)]
use super::ws_codec::WsDecoder;
#[cfg(unix)]
use crate::ready_queue::ReadyToken;
#[cfg(unix)]
use faber_channel_wire::reactor::Reactor;
#[cfg(unix)]
use faber_channel_wire::sys::close_fd;
#[cfg(unix)]
use std::io;
#[cfg(unix)]
use std::os::unix::io::RawFd;
#[cfg(unix)]
use std::sync::Arc;
#[cfg(unix)]
use std::sync::atomic::{AtomicI64, Ordering};
#[cfg(unix)]
use std::time::Instant;

/// Non-blocking socket carrier owning either a plaintext fd or a sans-I/O `rustls` stream.
#[cfg(unix)]
pub(crate) enum ConnTransport {
    Plain(RawFd),
    Tls(Box<AsyncTlsStream>),
}

#[cfg(unix)]
impl ConnTransport {
    pub(crate) fn fd(&self) -> RawFd {
        match self {
            Self::Plain(fd) => *fd,
            Self::Tls(tls) => tls.as_raw_fd(),
        }
    }

    pub(crate) fn is_handshaking(&self) -> bool {
        match self {
            Self::Plain(_) => false,
            Self::Tls(tls) => tls.is_handshaking(),
        }
    }

    pub(crate) fn wants_write(&self) -> bool {
        match self {
            Self::Plain(_) => false,
            Self::Tls(tls) => tls.wants_write(),
        }
    }

    pub(crate) fn close(mut self) {
        if let Self::Tls(tls) = &mut self {
            tls.send_close_notify();
        }
        close_fd(self.fd());
    }

    pub(crate) fn into_detached(self) -> Option<(RawFd, Option<rustls::ServerConnection>)> {
        match self {
            Self::Plain(fd) => Some((fd, None)),
            Self::Tls(tls) => tls
                .into_server_connection()
                .map(|(fd, server)| (fd, Some(server))),
        }
    }

    pub(crate) fn read_into(
        &mut self,
        out: &mut Vec<u8>,
        scratch: &mut [u8],
        max_bytes: usize,
    ) -> io::Result<(usize, bool, bool)> {
        if max_bytes == 0 {
            return Ok((0, false, self.wants_write()));
        }
        match self {
            Self::Plain(fd) => {
                let mut total = 0usize;
                let mut eof = false;
                while total < max_bytes {
                    let want = (max_bytes - total).min(scratch.len());
                    // SAFETY: `scratch[..want]` is valid writable memory.
                    let n = unsafe { libc::read(*fd, scratch.as_mut_ptr().cast(), want) };
                    if n < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        if err.kind() == io::ErrorKind::WouldBlock {
                            break;
                        }
                        return Err(err);
                    }
                    if n == 0 {
                        eof = true;
                        break;
                    }
                    let count = usize::try_from(n).unwrap_or(0);
                    out.extend_from_slice(&scratch[..count]);
                    total += count;
                    if count < want {
                        break;
                    }
                }
                Ok((total, eof, false))
            }
            Self::Tls(tls) => {
                let step = tls.drive_read(out, max_bytes)?;
                Ok((step.bytes, step.eof, step.want_write))
            }
        }
    }

    pub(crate) fn write_from(
        &mut self,
        queue: &mut ByteQueue,
        max_bytes: usize,
    ) -> io::Result<(usize, bool)> {
        match self {
            Self::Plain(fd) => {
                let mut total = 0usize;
                while !queue.is_empty() && total < max_bytes {
                    let src = queue.readable();
                    let want = src.len().min(max_bytes - total);
                    // SAFETY: `src[..want]` is valid readable memory.
                    let n = unsafe { libc::write(*fd, src.as_ptr().cast(), want) };
                    if n < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        if err.kind() == io::ErrorKind::WouldBlock {
                            break;
                        }
                        return Err(err);
                    }
                    if n == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::WriteZero,
                            "socket closed during write",
                        ));
                    }
                    let count = usize::try_from(n).unwrap_or(0);
                    queue.consume(count);
                    total += count;
                }
                Ok((total, false))
            }
            Self::Tls(tls) => {
                let step = tls.drive_write(queue)?;
                Ok((step.bytes, step.want_write))
            }
        }
    }
}

/// Request metadata retained while awaiting a server reply, stream open, or WS upgrade.
#[cfg(unix)]
pub(crate) struct RequestMeta {
    pub id: String,
    pub headers: Vec<(String, String)>,
    pub http10: bool,
    pub head_request: bool,
    pub keep_alive: bool,
}

/// Per-connection protocol FSM state.
#[cfg(unix)]
pub(crate) enum ConnState {
    TlsHandshake,
    IdleKeepAlive,
    ReadingHead,
    ReadingBody {
        meta: RequestMeta,
        method: String,
        path: String,
        decoder: HttpBodyDecoder,
        streaming: bool,
        body_buf: Vec<u8>,
        credit: usize,
    },
    InFlight {
        meta: RequestMeta,
    },
    StreamingResponse {
        writer_id: i64,
        chunked: bool,
        suppress_body: bool,
        keep_alive: bool,
    },
    WebSocket {
        ws_id: i64,
        decoder: WsDecoder,
        close_sent: bool,
    },
    DrainingClose {
        reason: &'static str,
    },
}

/// Compact per-connection reactor interest and backpressure flags.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct ConnFlags(u8);

#[cfg(unix)]
impl ConnFlags {
    const WRITE_ARMED: u8 = 1 << 0;
    const WRITE_TIMER_ARMED: u8 = 1 << 1;
    const READ_PAUSED: u8 = 1 << 2;
    const BACKPRESSURED: u8 = 1 << 3;

    pub(crate) const fn write_armed(self) -> bool {
        (self.0 & Self::WRITE_ARMED) != 0
    }
    pub(crate) const fn set_write_armed(&mut self, v: bool) {
        self.set(Self::WRITE_ARMED, v);
    }
    pub(crate) const fn write_timer_armed(self) -> bool {
        (self.0 & Self::WRITE_TIMER_ARMED) != 0
    }
    pub(crate) const fn set_write_timer_armed(&mut self, v: bool) {
        self.set(Self::WRITE_TIMER_ARMED, v);
    }
    pub(crate) const fn read_paused(self) -> bool {
        (self.0 & Self::READ_PAUSED) != 0
    }
    pub(crate) const fn set_read_paused(&mut self, v: bool) {
        self.set(Self::READ_PAUSED, v);
    }
    pub(crate) const fn backpressured(self) -> bool {
        (self.0 & Self::BACKPRESSURED) != 0
    }
    pub(crate) const fn set_backpressured(&mut self, v: bool) {
        self.set(Self::BACKPRESSURED, v);
    }
    const fn set(&mut self, bit: u8, v: bool) {
        if v {
            self.0 |= bit;
        } else {
            self.0 &= !bit;
        }
    }
}

/// Single connection owned exclusively by one shard thread.
#[cfg(unix)]
pub(crate) struct Conn {
    pub id: i64,
    pub key: SlabKey,
    pub ready_token: Option<ReadyToken>,
    pub transport: ConnTransport,
    pub state: ConnState,
    pub parser: HttpHeadParser,
    pub read_buf: Vec<u8>,
    pub write_buf: ByteQueue,
    pub flags: ConnFlags,
}

/// Result of one non-blocking drive step on a connection.
#[cfg(unix)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum StepOutcome {
    Continue,
    YieldFair,
    Close(&'static str, bool),
}

/// Shared references needed by connection stepping helpers inside a shard.
#[cfg(unix)]
pub(crate) struct ShardEnv<'a> {
    pub listener_id: i64,
    pub shard_idx: usize,
    pub config: &'a ServerConfig,
    pub stats: &'a Arc<ServerStats>,
    pub cleanup: &'a Arc<HandleCleanup>,
    pub next_request: &'a Arc<AtomicI64>,
    pub reactor: &'a mut Reactor,
    pub timers: &'a mut DeadlineHeap,
    pub events: &'a mut Vec<ServerEvent>,
    pub scratch: &'a mut [u8],
}

#[cfg(unix)]
pub(crate) fn alloc_req_id(next_request: &AtomicI64) -> String {
    format!("sreq-{}", next_request.fetch_add(1, Ordering::Relaxed))
}

#[cfg(unix)]
pub(crate) fn active_ids(state: &ConnState) -> (String, i64, i64) {
    match state {
        ConnState::ReadingBody { meta, .. } | ConnState::InFlight { meta } => {
            (meta.id.clone(), 0, 0)
        }
        ConnState::StreamingResponse { writer_id, .. } => (String::new(), *writer_id, 0),
        ConnState::WebSocket { ws_id, .. } => (String::new(), 0, *ws_id),
        ConnState::TlsHandshake
        | ConnState::IdleKeepAlive
        | ConnState::ReadingHead
        | ConnState::DrainingClose { .. } => (String::new(), 0, 0),
    }
}

#[cfg(unix)]
pub(crate) fn decrement_state_stat(state: &ConnState, counters: &ServerStats) {
    match state {
        ConnState::IdleKeepAlive => dec_stat(&counters.idle_conns),
        ConnState::InFlight { .. }
        | ConnState::ReadingBody {
            streaming: true, ..
        } => dec_stat(&counters.in_flight_reqs),
        ConnState::StreamingResponse { .. } => dec_stat(&counters.streaming_resps),
        ConnState::WebSocket { .. } => dec_stat(&counters.ws_conns),
        ConnState::TlsHandshake
        | ConnState::ReadingHead
        | ConnState::ReadingBody {
            streaming: false, ..
        }
        | ConnState::DrainingClose { .. } => {}
    }
}

#[cfg(unix)]
pub(crate) fn cancel_conn_timers(token: u64, timers: &mut DeadlineHeap) {
    for kind in [
        TimerKind::Handshake,
        TimerKind::ReadHeader,
        TimerKind::ReadBody,
        TimerKind::Write,
        TimerKind::Idle,
        TimerKind::Close,
    ] {
        timers.cancel(token, kind);
    }
}

#[cfg(unix)]
pub(crate) fn sync_write_interest(conn: &mut Conn, env: &mut ShardEnv<'_>) {
    let want = !conn.write_buf.is_empty() || conn.transport.wants_write();
    let token = conn.key.pack_token();
    if want != conn.flags.write_armed() {
        drop(env.reactor.set_write(conn.transport.fd(), token, want));
        conn.flags.set_write_armed(want);
    }
    if want && !conn.flags.write_timer_armed() {
        env.timers.schedule(
            token,
            TimerKind::Write,
            Instant::now() + env.config.write_stall_timeout,
        );
        conn.flags.set_write_timer_armed(true);
    } else if !want && conn.flags.write_timer_armed() {
        env.timers.cancel(token, TimerKind::Write);
        conn.flags.set_write_timer_armed(false);
    }
}
