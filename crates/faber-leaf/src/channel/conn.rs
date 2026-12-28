//! Non-blocking priority-queued Unix socket wrapper and socket lifecycle helpers
//! shared by client and server endpoints in `faber:channel`.

use faber_channel_wire::protocol::{
    DECODER_SHRINK_THRESHOLD, FrameDecoder, RawFrame, encode_raw_frame,
};
use faber_channel_wire::reactor::Reactor;
use faber_channel_wire::sys::{DEFAULT_UDS_BUF_BYTES, set_nonblocking, tune_socket_buffers};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::os::unix::fs::FileTypeExt;
use std::os::unix::io::{AsRawFd, FromRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::path::Path;

/// High-water outbound byte threshold for sheddable stream chunks (1 MiB).
pub(super) const STREAM_HIGH_WATER: usize = 1024 * 1024;
/// Hard outbound ceiling beyond which a wedged peer connection is dropped (16 MiB).
pub(super) const MAX_OUTBOUND_HARD: usize = 16 * 1024 * 1024;
/// Outbound buffer capacity ceiling retained after draining (64 KiB).
pub(super) const OUTBOUND_SHRINK_TARGET: usize = DECODER_SHRINK_THRESHOLD;
/// Initial per-stream receive credit window granted to a sender (1 MiB).
pub(super) const INITIAL_STREAM_WINDOW: u32 = 1024 * 1024;
/// Consumed-byte threshold triggering a `WindowUpdate` credit grant (256 KiB).
pub(super) const WINDOW_UPDATE_THRESHOLD: u32 = 256 * 1024;

/// Outcome of initiating a non-blocking Unix domain socket `connect(2)`.
pub(super) enum NonBlockingConnect {
    /// Connection completed synchronously.
    Connected(UnixStream),
    /// Kernel accepted `connect(2)` asynchronously (`EINPROGRESS`); await reactor writability.
    InProgress(UnixStream),
    /// Listener accept queue is saturated (`EAGAIN`); retry later without blocking the reactor.
    BacklogFull,
}

/// Non-blocking `UnixStream` with incremental `FCH1` decoding and strict priority framing:
/// control frames queued behind backpressured stream data always overtake unsent data frames.
pub(super) struct WireConn {
    pub token: u64,
    pub stream: UnixStream,
    pub decoder: FrameDecoder,
    active_write: Vec<u8>,
    active_head: usize,
    ctrl_queue: VecDeque<Vec<u8>>,
    ctrl_bytes: usize,
    data_queue: VecDeque<(u32, Vec<u8>)>,
    data_bytes: usize,
    write_armed: bool,
    pub closing: bool,
}

impl WireConn {
    pub(super) fn new(token: u64, stream: UnixStream) -> Self {
        Self {
            token,
            stream,
            decoder: FrameDecoder::default(),
            active_write: Vec::new(),
            active_head: 0,
            ctrl_queue: VecDeque::new(),
            ctrl_bytes: 0,
            data_queue: VecDeque::new(),
            data_bytes: 0,
            write_armed: false,
            closing: false,
        }
    }

    pub(super) fn pending_bytes(&self) -> usize {
        self.active_write
            .len()
            .saturating_sub(self.active_head)
            .saturating_add(self.ctrl_bytes)
            .saturating_add(self.data_bytes)
    }

    pub(super) fn can_accept_stream_chunk(&self) -> bool {
        !self.closing && self.pending_bytes() < STREAM_HIGH_WATER
    }

    /// Enqueue a high-priority control/RPC/terminal frame ahead of any unsent stream frames.
    pub(super) fn queue_control_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        if self.closing || self.pending_bytes() > MAX_OUTBOUND_HARD {
            self.closing = true;
            return false;
        }
        let mut encoded = Vec::with_capacity(64 + frame.route.len() + frame.payload.len());
        if encode_raw_frame(frame, &mut encoded).is_err() {
            self.closing = true;
            return false;
        }
        self.ctrl_bytes = self.ctrl_bytes.saturating_add(encoded.len());
        self.ctrl_queue.push_back(encoded);
        self.flush_nonblocking(reactor)
    }

    /// Enqueue a stream-ordered control/terminal frame (such as `Done` or a `lagged` notice)
    /// that must preserve FIFO order behind any already-queued stream `Item` frames on the
    /// same `conv_id`, while still jumping ahead of unrelated streams when none are queued.
    pub(super) fn queue_ordered_control_frame(
        &mut self,
        conv_id: u32,
        frame: &RawFrame,
        reactor: &mut Reactor,
    ) -> bool {
        if self.closing || self.pending_bytes() > MAX_OUTBOUND_HARD {
            self.closing = true;
            return false;
        }
        let mut encoded = Vec::with_capacity(64 + frame.route.len() + frame.payload.len());
        if encode_raw_frame(frame, &mut encoded).is_err() {
            self.closing = true;
            return false;
        }
        if self.data_queue.iter().any(|(cid, _)| *cid == conv_id) {
            self.data_bytes = self.data_bytes.saturating_add(encoded.len());
            self.data_queue.push_back((conv_id, encoded));
        } else {
            self.ctrl_bytes = self.ctrl_bytes.saturating_add(encoded.len());
            self.ctrl_queue.push_back(encoded);
        }
        self.flush_nonblocking(reactor)
    }

    /// Enqueue a sheddable stream item frame; returns `false` without dropping the connection
    /// when the outbound buffer is above [`STREAM_HIGH_WATER`].
    pub(super) fn queue_stream_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        if !self.can_accept_stream_chunk() {
            return false;
        }
        let mut encoded = Vec::with_capacity(64 + frame.route.len() + frame.payload.len());
        if encode_raw_frame(frame, &mut encoded).is_err() {
            self.closing = true;
            return false;
        }
        self.data_bytes = self.data_bytes.saturating_add(encoded.len());
        self.data_queue.push_back((frame.conv_id, encoded));
        self.flush_nonblocking(reactor)
    }

    fn promote_next_frame(&mut self) -> bool {
        if self.active_head < self.active_write.len() {
            return true;
        }
        self.active_write.clear();
        self.active_head = 0;
        if let Some(next) = self.ctrl_queue.pop_front() {
            self.ctrl_bytes = self.ctrl_bytes.saturating_sub(next.len());
            self.active_write = next;
            return true;
        }
        if let Some((_, next)) = self.data_queue.pop_front() {
            self.data_bytes = self.data_bytes.saturating_sub(next.len());
            self.active_write = next;
            return true;
        }
        false
    }

    /// Drain as many queued outbound bytes as the kernel accepts without blocking.
    /// Control frames always drain ahead of unsent data frames once the current in-flight
    /// frame completes.
    pub(super) fn flush_nonblocking(&mut self, reactor: &mut Reactor) -> bool {
        while self.promote_next_frame() {
            match self.stream.write(&self.active_write[self.active_head..]) {
                Ok(0) => {
                    self.closing = true;
                    return false;
                }
                Ok(n) => self.active_head += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    self.closing = true;
                    return false;
                }
            }
        }
        if self.pending_bytes() == 0 {
            self.active_write.clear();
            self.active_head = 0;
            if self.active_write.capacity() > STREAM_HIGH_WATER / 2 {
                self.active_write.shrink_to(OUTBOUND_SHRINK_TARGET);
            }
            if self.ctrl_queue.capacity() > 256 {
                self.ctrl_queue.shrink_to(64);
            }
            if self.data_queue.capacity() > 256 {
                self.data_queue.shrink_to(64);
            }
            if self.write_armed {
                drop(reactor.set_write(self.stream.as_raw_fd(), self.token, false));
                self.write_armed = false;
            }
        } else if !self.write_armed {
            drop(reactor.set_write(self.stream.as_raw_fd(), self.token, true));
            self.write_armed = true;
        }
        true
    }
}

/// Check whether `path` currently exists and is a Unix domain socket (without following symlinks).
pub(super) fn is_unix_socket(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_socket())
}

/// Build a `libc::sockaddr_un` for `path`, returning `(addr, len)`.
fn build_sockaddr_un(path: &str) -> io::Result<(libc::sockaddr_un, libc::socklen_t)> {
    let bytes = path.as_bytes();
    if bytes.is_empty() || bytes.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid unix socket path",
        ));
    }
    // SAFETY: `sockaddr_un` is a plain C struct where all-zero bytes are valid.
    let mut addr: libc::sockaddr_un = unsafe { std::mem::zeroed() };
    if bytes.len() >= addr.sun_path.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "unix socket path exceeds sun_path limit",
        ));
    }
    #[allow(clippy::cast_possible_truncation)]
    {
        addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    }
    for (dst, &src) in addr.sun_path.iter_mut().zip(bytes.iter()) {
        #[allow(clippy::cast_possible_wrap)]
        {
            *dst = src as libc::c_char;
        }
    }
    let path_offset = std::mem::offset_of!(libc::sockaddr_un, sun_path);
    let total_len = path_offset + bytes.len() + 1;
    #[cfg(any(
        target_os = "macos",
        target_os = "freebsd",
        target_os = "openbsd",
        target_os = "netbsd",
        target_os = "ios"
    ))]
    {
        addr.sun_len = u8::try_from(total_len)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "sockaddr_un len overflow"))?;
    }
    let socklen = libc::socklen_t::try_from(total_len)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "sockaddr_un len overflow"))?;
    Ok((addr, socklen))
}

/// Initiate a non-blocking `AF_UNIX` stream `connect(2)` without stalling the reactor thread.
pub(super) fn start_nonblocking_connect(path: &str) -> io::Result<NonBlockingConnect> {
    let (addr, socklen) = build_sockaddr_un(path)?;
    // SAFETY: creating a new Unix stream socket has no preconditions.
    let fd = unsafe { libc::socket(libc::AF_UNIX, libc::SOCK_STREAM, 0) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `fd` is a newly created valid socket descriptor owned exclusively here.
    let stream = unsafe { UnixStream::from_raw_fd(fd) };
    set_nonblocking(stream.as_raw_fd())?;
    tune_socket_buffers(stream.as_raw_fd(), DEFAULT_UDS_BUF_BYTES);

    // SAFETY: `addr` is a properly initialized `sockaddr_un` of length `socklen`.
    let rc = unsafe {
        libc::connect(
            stream.as_raw_fd(),
            std::ptr::from_ref(&addr).cast::<libc::sockaddr>(),
            socklen,
        )
    };
    if rc == 0 {
        return Ok(NonBlockingConnect::Connected(stream));
    }
    let err = io::Error::last_os_error();
    match err.raw_os_error() {
        Some(libc::EINPROGRESS) => Ok(NonBlockingConnect::InProgress(stream)),
        Some(libc::EAGAIN) => Ok(NonBlockingConnect::BacklogFull),
        _ => Err(err),
    }
}

/// Query and clear `SO_ERROR` on a socket finishing a non-blocking `connect(2)`.
pub(super) fn take_socket_error(fd: RawFd) -> io::Result<()> {
    let mut so_err: libc::c_int = 0;
    let mut len = libc::socklen_t::try_from(std::mem::size_of::<libc::c_int>())
        .map_err(|_| io::Error::other("socklen overflow"))?;
    // SAFETY: `so_err` and `len` are valid writable stack locals for `getsockopt`.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_ERROR,
            std::ptr::from_mut(&mut so_err).cast(),
            &raw mut len,
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    if so_err == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(so_err))
    }
}

/// Ensure `path` is safe to bind as a Unix domain socket listener.
///
/// Refuses existing non-socket paths (`AlreadyExists`) and live listeners (`AddrInUse`);
/// unlinks `path` only when it is verified to be a stale socket (`ConnectionRefused`).
pub(super) fn prepare_bind_path(path: &Path) -> io::Result<()> {
    let meta = match std::fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(err) => return Err(err),
    };
    if !meta.file_type().is_socket() {
        return Err(io::Error::new(
            io::ErrorKind::AlreadyExists,
            format!("refusing to remove non-socket path: {}", path.display()),
        ));
    }
    let path_str = path.to_string_lossy();
    match start_nonblocking_connect(&path_str) {
        Err(err) if err.kind() == io::ErrorKind::ConnectionRefused => std::fs::remove_file(path),
        Ok(_) => Err(io::Error::new(
            io::ErrorKind::AddrInUse,
            format!("socket path is already served: {}", path.display()),
        )),
        Err(err) => Err(err),
    }
}
