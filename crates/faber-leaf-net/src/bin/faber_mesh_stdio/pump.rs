//! Single-threaded nonblocking bounded bidirectional byte-transparent stdio pump.

use faber_channel_wire::sys::set_nonblocking;
use std::io;
use std::os::unix::io::RawFd;
use std::time::{Duration, Instant};

/// Default per-direction fixed buffer size (64 KiB).
pub const DEFAULT_BUFFER_BYTES: usize = 64 * 1024;
/// Default bounded shutdown timeout after one direction finishes.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Configuration for [`pump_fds`].
#[derive(Debug, Clone, Copy)]
pub struct PumpConfig {
    /// Fixed capacity (in bytes) allocated once for each transfer direction.
    pub buffer_bytes: usize,
    /// Maximum time to wait for the remaining direction after one direction completes or breaks.
    pub shutdown_timeout: Duration,
}

impl Default for PumpConfig {
    fn default() -> Self {
        Self {
            buffer_bytes: DEFAULT_BUFFER_BYTES,
            shutdown_timeout: DEFAULT_SHUTDOWN_TIMEOUT,
        }
    }
}

/// Terminal outcome of [`pump_fds`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PumpOutcome {
    /// Both directions finished or disconnected cleanly.
    Completed,
    /// One direction finished and the remaining open direction stalled past `shutdown_timeout`.
    ShutdownTimedOut,
}

struct RingBuf {
    buf: Vec<u8>,
    head: usize,
    len: usize,
}

impl RingBuf {
    fn new(capacity: usize) -> Self {
        Self {
            buf: vec![0u8; capacity.max(1)],
            head: 0,
            len: 0,
        }
    }

    const fn is_empty(&self) -> bool {
        self.len == 0
    }

    const fn is_full(&self) -> bool {
        self.len == self.buf.len()
    }

    fn clear(&mut self) {
        self.head = 0;
        self.len = 0;
    }

    fn readable_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        let contiguous = self.len.min(self.buf.len() - self.head);
        &self.buf[self.head..self.head + contiguous]
    }

    fn writable_slice(&mut self) -> &mut [u8] {
        let cap = self.buf.len();
        if self.len == cap {
            return &mut [];
        }
        let tail = (self.head + self.len) % cap;
        if tail >= self.head {
            &mut self.buf[tail..cap]
        } else {
            &mut self.buf[tail..self.head]
        }
    }

    const fn advance_read(&mut self, n: usize) {
        self.head = (self.head + n) % self.buf.len();
        self.len -= n;
    }

    const fn advance_write(&mut self, n: usize) {
        self.len += n;
    }
}

enum ReadOutcome {
    Ok,
    EofOrClosed,
}

enum WriteOutcome {
    Ok,
    Broken,
}

fn is_terminal_io_error(err: &io::Error) -> bool {
    matches!(
        err.kind(),
        io::ErrorKind::BrokenPipe
            | io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::NotConnected
    ) || matches!(err.raw_os_error(), Some(libc::EBADF | libc::EIO))
}

fn read_into_ring(fd: RawFd, ring: &mut RingBuf) -> io::Result<ReadOutcome> {
    while !ring.is_full() {
        let dst = ring.writable_slice();
        if dst.is_empty() {
            break;
        }
        // SAFETY: `dst` points to valid mutable buffer memory of `dst.len()` bytes.
        let n = unsafe { libc::read(fd, dst.as_mut_ptr().cast(), dst.len()) };
        if n > 0 {
            let Ok(read_len) = usize::try_from(n) else {
                return Err(io::Error::other("invalid read byte count"));
            };
            ring.advance_write(read_len);
        } else if n == 0 {
            return Ok(ReadOutcome::EofOrClosed);
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if err.kind() == io::ErrorKind::WouldBlock {
                break;
            }
            if is_terminal_io_error(&err) {
                return Ok(ReadOutcome::EofOrClosed);
            }
            return Err(err);
        }
    }
    Ok(ReadOutcome::Ok)
}

fn write_from_ring(fd: RawFd, ring: &mut RingBuf) -> io::Result<WriteOutcome> {
    while !ring.is_empty() {
        let src = ring.readable_slice();
        if src.is_empty() {
            break;
        }
        // SAFETY: `src` points to valid initialized buffer memory of `src.len()` bytes.
        let n = unsafe { libc::write(fd, src.as_ptr().cast(), src.len()) };
        if n > 0 {
            let Ok(written) = usize::try_from(n) else {
                return Err(io::Error::other("invalid write byte count"));
            };
            ring.advance_read(written);
        } else if n == 0 {
            break;
        } else {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            if err.kind() == io::ErrorKind::WouldBlock {
                break;
            }
            if is_terminal_io_error(&err) {
                return Ok(WriteOutcome::Broken);
            }
            return Err(err);
        }
    }
    Ok(WriteOutcome::Ok)
}

fn shutdown_write(sock_fd: RawFd) {
    // SAFETY: `shutdown(SHUT_WR)` operates on a caller-owned valid socket descriptor.
    unsafe {
        libc::shutdown(sock_fd, libc::SHUT_WR);
    }
}

/// Pump bytes bidirectionally between `(stdin_fd, stdout_fd)` and `sock_fd` using `libc::poll`.
///
/// Sets all three descriptors to nonblocking mode (`O_NONBLOCK`), uses fixed-capacity bounded
/// buffers, handles `EINTR`, `EAGAIN`/`EWOULDBLOCK`, partial reads/writes, half-close (`SHUT_WR`),
/// and enforces a bounded shutdown deadline once either direction finishes.
///
/// # Errors
///
/// Returns an `io::Error` if configuring nonblocking mode fails or `libc::poll` / `read` / `write`
/// reports an unrecoverable non-EOF/non-disconnect OS error.
pub fn pump_fds(
    stdin_fd: RawFd,
    stdout_fd: RawFd,
    sock_fd: RawFd,
    config: PumpConfig,
) -> io::Result<PumpOutcome> {
    set_nonblocking(stdin_fd)?;
    set_nonblocking(stdout_fd)?;
    set_nonblocking(sock_fd)?;

    let mut stdin_to_sock = RingBuf::new(config.buffer_bytes);
    let mut sock_to_stdout = RingBuf::new(config.buffer_bytes);

    let mut stdin_eof = false;
    let mut sock_wr_closed = false;
    let mut sock_rd_eof = false;
    let mut stdout_wr_closed = false;
    let mut shutdown_deadline: Option<Instant> = None;

    loop {
        if stdin_eof && stdin_to_sock.is_empty() && !sock_wr_closed {
            shutdown_write(sock_fd);
            sock_wr_closed = true;
        }
        if sock_rd_eof && sock_to_stdout.is_empty() && !stdout_wr_closed {
            stdout_wr_closed = true;
        }

        if sock_wr_closed && stdout_wr_closed {
            return Ok(PumpOutcome::Completed);
        }
        if (sock_wr_closed || stdout_wr_closed) && shutdown_deadline.is_none() {
            shutdown_deadline = Some(Instant::now() + config.shutdown_timeout);
        }

        let timeout_ms = match shutdown_deadline {
            None => -1,
            Some(deadline) => {
                let now = Instant::now();
                if now >= deadline {
                    return Ok(PumpOutcome::ShutdownTimedOut);
                }
                let rem = deadline.saturating_duration_since(now);
                i32::try_from(rem.as_millis().max(1)).map_or(i32::MAX, |ms| ms)
            }
        };

        let mut pollfds = [libc::pollfd {
            fd: -1,
            events: 0,
            revents: 0,
        }; 3];
        let mut count = 0usize;
        let mut idx_stdin = None;
        let mut idx_stdout = None;
        let mut idx_sock = None;

        if !stdin_eof && !stdin_to_sock.is_full() {
            idx_stdin = Some(count);
            pollfds[count] = libc::pollfd {
                fd: stdin_fd,
                events: libc::POLLIN,
                revents: 0,
            };
            count += 1;
        }
        if !stdout_wr_closed && !sock_to_stdout.is_empty() {
            idx_stdout = Some(count);
            pollfds[count] = libc::pollfd {
                fd: stdout_fd,
                events: libc::POLLOUT,
                revents: 0,
            };
            count += 1;
        }

        let mut sock_events = 0;
        if !sock_rd_eof && !sock_to_stdout.is_full() {
            sock_events |= libc::POLLIN;
        }
        if !sock_wr_closed && !stdin_to_sock.is_empty() {
            sock_events |= libc::POLLOUT;
        }
        if sock_events != 0 {
            idx_sock = Some(count);
            pollfds[count] = libc::pollfd {
                fd: sock_fd,
                events: sock_events,
                revents: 0,
            };
            count += 1;
        }

        let Ok(nfds) = libc::nfds_t::try_from(count) else {
            return Ok(PumpOutcome::Completed);
        };
        if count == 0 {
            return Ok(PumpOutcome::Completed);
        }

        // SAFETY: `pollfds` has `count` initialized entries matching `nfds`.
        let rc = unsafe { libc::poll(pollfds.as_mut_ptr(), nfds, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                continue;
            }
            return Err(err);
        }
        if rc == 0 {
            continue;
        }

        if let Some(i) = idx_stdout {
            let revents = pollfds[i].revents;
            if revents & libc::POLLNVAL != 0 {
                stdout_wr_closed = true;
                sock_to_stdout.clear();
                sock_rd_eof = true;
            } else if revents & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP) != 0
                && matches!(
                    write_from_ring(stdout_fd, &mut sock_to_stdout)?,
                    WriteOutcome::Broken
                )
            {
                stdout_wr_closed = true;
                sock_to_stdout.clear();
                sock_rd_eof = true;
            }
        }

        if let Some(i) = idx_sock {
            let revents = pollfds[i].revents;
            if revents & libc::POLLNVAL != 0 {
                sock_rd_eof = true;
                sock_wr_closed = true;
                stdin_to_sock.clear();
                stdin_eof = true;
            } else {
                if (sock_events & libc::POLLOUT) != 0
                    && (revents & (libc::POLLOUT | libc::POLLERR | libc::POLLHUP)) != 0
                    && matches!(
                        write_from_ring(sock_fd, &mut stdin_to_sock)?,
                        WriteOutcome::Broken
                    )
                {
                    sock_wr_closed = true;
                    stdin_to_sock.clear();
                    stdin_eof = true;
                }
                if (sock_events & libc::POLLIN) != 0
                    && (revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR)) != 0
                    && matches!(
                        read_into_ring(sock_fd, &mut sock_to_stdout)?,
                        ReadOutcome::EofOrClosed
                    )
                {
                    sock_rd_eof = true;
                }
            }
        }

        if let Some(i) = idx_stdin {
            let revents = pollfds[i].revents;
            if revents & libc::POLLNVAL != 0 {
                stdin_eof = true;
            } else if revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR) != 0
                && matches!(
                    read_into_ring(stdin_fd, &mut stdin_to_sock)?,
                    ReadOutcome::EofOrClosed
                )
            {
                stdin_eof = true;
            }
        }
    }
}
