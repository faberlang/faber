//! Cross-Unix non-blocking OS reactor over `kqueue` (macOS/BSD) and `epoll` (Linux).
//!
//! Provides level-triggered read/write readiness plus event-driven `SIGCHLD`
//! notification (`EVFILT_SIGNAL(SIGCHLD)` on macOS/BSD, `signalfd(SIGCHLD)` on Linux)
//! with zero third-party runtime dependencies beyond `libc`.

#[cfg(test)]
#[path = "reactor_test.rs"]
mod tests;

pub const EVENT_READABLE: u8 = 1 << 0;
pub const EVENT_WRITABLE: u8 = 1 << 1;
pub const EVENT_HUP: u8 = 1 << 2;
pub const EVENT_PROC_EXIT: u8 = 1 << 3;

/// One readiness or signal notification returned by [`Reactor::wait`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Event {
    pub token: u64,
    flags: u8,
}

impl Event {
    /// Construct a readiness event from explicit `EVENT_*` flag bits.
    pub const fn from_flags(token: u64, flags: u8) -> Self {
        Self { token, flags }
    }

    /// Construct a read-readiness event.
    pub const fn readable(token: u64, hup: bool) -> Self {
        Self {
            token,
            flags: if hup {
                EVENT_READABLE | EVENT_HUP
            } else {
                EVENT_READABLE
            },
        }
    }

    /// Construct a write-readiness event.
    pub const fn writable(token: u64, hup: bool) -> Self {
        Self {
            token,
            flags: if hup {
                EVENT_WRITABLE | EVENT_HUP
            } else {
                EVENT_WRITABLE
            },
        }
    }

    /// Construct a child-exit (`SIGCHLD`) notification event.
    pub const fn proc_exit(token: u64) -> Self {
        Self {
            token,
            flags: EVENT_PROC_EXIT,
        }
    }

    /// Whether the descriptor is readable.
    pub const fn is_readable(self) -> bool {
        (self.flags & EVENT_READABLE) != 0
    }

    /// Whether the descriptor is writable.
    pub const fn is_writable(self) -> bool {
        (self.flags & EVENT_WRITABLE) != 0
    }

    /// Whether the peer closed or reported an error/EOF condition.
    pub const fn is_hup(self) -> bool {
        (self.flags & EVENT_HUP) != 0
    }

    /// Whether this notification signals child-process termination (`SIGCHLD`).
    pub const fn is_proc_exit(self) -> bool {
        (self.flags & EVENT_PROC_EXIT) != 0
    }
}

#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
))]
mod imp {
    use super::Event;
    use std::io;
    use std::os::unix::io::RawFd;

    /// Maximum `tv_sec` passed to `kevent` so huge timeouts never trigger `EINVAL`.
    const MAX_KQUEUE_TIMEOUT_SECS: u64 = 86_400 * 365;

    /// Non-blocking `kqueue` reactor.
    pub struct Reactor {
        kq: RawFd,
        buf: Vec<libc::kevent>,
    }

    impl Reactor {
        /// Create a new close-on-exec `kqueue` reactor.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `kqueue` or `fcntl`.
        pub fn new() -> io::Result<Self> {
            // SAFETY: `kqueue` takes no arguments and returns a new fd or -1.
            let kq = unsafe { libc::kqueue() };
            if kq < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: `kq` is a live owned file descriptor.
            unsafe {
                let flags = libc::fcntl(kq, libc::F_GETFD);
                if flags >= 0 {
                    libc::fcntl(kq, libc::F_SETFD, flags | libc::FD_CLOEXEC);
                }
            }
            // SAFETY: `libc::kevent` is a C POD struct valid when zero-initialized.
            let zeroed: libc::kevent = unsafe { std::mem::zeroed() };
            Ok(Self {
                kq,
                buf: vec![zeroed; 512],
            })
        }

        fn apply(&self, ev: libc::kevent) -> io::Result<()> {
            // SAFETY: `self.kq` is owned and `ev` is a single valid kevent entry.
            let rc = unsafe {
                libc::kevent(
                    self.kq,
                    &raw const ev,
                    1,
                    std::ptr::null_mut(),
                    0,
                    std::ptr::null(),
                )
            };
            if rc < 0 {
                Err(io::Error::last_os_error())
            } else {
                Ok(())
            }
        }

        /// Register level-triggered read readiness for `fd` under `token`.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `kevent`.
        pub fn add_read(&mut self, fd: RawFd, token: u64) -> io::Result<()> {
            let ident = libc::uintptr_t::try_from(fd)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "negative fd"))?;
            let udata = usize::try_from(token)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "token overflow"))?;
            let ev = libc::kevent {
                ident,
                filter: libc::EVFILT_READ,
                flags: libc::EV_ADD | libc::EV_ENABLE,
                fflags: 0,
                data: 0,
                udata: std::ptr::with_exposed_provenance_mut(udata),
            };
            self.apply(ev)
        }

        /// Remove read-readiness registration for `fd` (best-effort).
        pub fn del_read(&mut self, fd: RawFd) {
            let Ok(ident) = libc::uintptr_t::try_from(fd) else {
                return;
            };
            let ev = libc::kevent {
                ident,
                filter: libc::EVFILT_READ,
                flags: libc::EV_DELETE,
                fflags: 0,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            drop(self.apply(ev));
        }

        /// Enable or disable write-readiness notifications for `fd` under `token`.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `kevent` (except `ENOENT` when disabling).
        pub fn set_write(&mut self, fd: RawFd, token: u64, enabled: bool) -> io::Result<()> {
            let ident = libc::uintptr_t::try_from(fd)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "negative fd"))?;
            let udata = usize::try_from(token)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "token overflow"))?;
            let ev = libc::kevent {
                ident,
                filter: libc::EVFILT_WRITE,
                flags: if enabled {
                    libc::EV_ADD | libc::EV_ENABLE
                } else {
                    libc::EV_DELETE
                },
                fflags: 0,
                data: 0,
                udata: std::ptr::with_exposed_provenance_mut(udata),
            };
            match self.apply(ev) {
                Ok(()) => Ok(()),
                Err(err) if !enabled && err.raw_os_error() == Some(libc::ENOENT) => Ok(()),
                Err(err) => Err(err),
            }
        }

        /// Subscribe to exit notification for a specific child PID via `EVFILT_PROC` (`NOTE_EXIT`).
        ///
        /// Callers should pair this with [`Self::add_sigchld`] and retry `waitpid(pid, WNOHANG)`
        /// when XNU delivers `NOTE_EXIT` slightly before the process enters `SZOMB`.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `kevent` (including `ESRCH` if `pid` already exited).
        pub fn add_proc_exit(&mut self, pid: i32, token: u64) -> io::Result<()> {
            let ident = libc::uintptr_t::try_from(pid)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid pid"))?;
            let udata = usize::try_from(token)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "token overflow"))?;
            let ev = libc::kevent {
                ident,
                filter: libc::EVFILT_PROC,
                flags: libc::EV_ADD | libc::EV_ENABLE | libc::EV_ONESHOT,
                fflags: libc::NOTE_EXIT,
                data: 0,
                udata: std::ptr::with_exposed_provenance_mut(udata),
            };
            self.apply(ev)
        }

        /// Remove a pending `EVFILT_PROC` registration for `pid` (best-effort).
        pub fn del_proc_exit(&mut self, pid: i32) {
            let Ok(ident) = libc::uintptr_t::try_from(pid) else {
                return;
            };
            let ev = libc::kevent {
                ident,
                filter: libc::EVFILT_PROC,
                flags: libc::EV_DELETE,
                fflags: 0,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            drop(self.apply(ev));
        }

        /// Subscribe once to `SIGCHLD` via `EVFILT_SIGNAL`.
        ///
        /// Preserves default `SIG_DFL` disposition so zombies remain reapable by
        /// `waitpid(-1, WNOHANG)` and spawned children inherit an unmodified mask.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `kevent`.
        pub fn add_sigchld(&mut self, token: u64) -> io::Result<()> {
            let ident = libc::uintptr_t::try_from(libc::SIGCHLD)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "invalid SIGCHLD"))?;
            let udata = usize::try_from(token)
                .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "token overflow"))?;
            let ev = libc::kevent {
                ident,
                filter: libc::EVFILT_SIGNAL,
                flags: libc::EV_ADD | libc::EV_ENABLE,
                fflags: 0,
                data: 0,
                udata: std::ptr::with_exposed_provenance_mut(udata),
            };
            self.apply(ev)
        }

        /// Drain platform `SIGCHLD` state (no-op on `kqueue`, required on Linux `signalfd`).
        pub fn drain_sigchld(&mut self) {}

        /// Block until events arrive or `timeout_ms` elapses, filling `out`.
        ///
        /// # Errors
        ///
        /// Returns any non-`EINTR` OS error reported by `kevent`.
        pub fn wait(&mut self, out: &mut Vec<Event>, timeout_ms: Option<u64>) -> io::Result<()> {
            out.clear();
            let ts = timeout_ms.map(|ms| {
                let secs = ms / 1000;
                let (sec, rem_nsec) = if secs >= MAX_KQUEUE_TIMEOUT_SECS {
                    (MAX_KQUEUE_TIMEOUT_SECS, 0)
                } else {
                    (secs, (ms % 1000) * 1_000_000)
                };
                libc::timespec {
                    tv_sec: libc::time_t::try_from(sec).unwrap_or(libc::time_t::MAX),
                    tv_nsec: libc::c_long::try_from(rem_nsec).unwrap_or(0),
                }
            });
            let ts_ptr = ts.as_ref().map_or(std::ptr::null(), std::ptr::from_ref);
            let cap = libc::c_int::try_from(self.buf.len()).unwrap_or(libc::c_int::MAX);
            // SAFETY: `self.buf` has capacity `cap` and `ts_ptr` is null or valid `timespec`.
            let n = unsafe {
                libc::kevent(
                    self.kq,
                    std::ptr::null(),
                    0,
                    self.buf.as_mut_ptr(),
                    cap,
                    ts_ptr,
                )
            };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    return Ok(());
                }
                return Err(err);
            }
            let count = usize::try_from(n).unwrap_or(0);
            for ev in &self.buf[..count] {
                let token = ev.udata.expose_provenance() as u64;
                let hup = (ev.flags & (libc::EV_EOF | libc::EV_ERROR)) != 0;
                match ev.filter {
                    libc::EVFILT_READ => out.push(Event::readable(token, hup)),
                    libc::EVFILT_WRITE => out.push(Event::writable(token, hup)),
                    libc::EVFILT_SIGNAL | libc::EVFILT_PROC => out.push(Event::proc_exit(token)),
                    _ => {}
                }
            }
            Ok(())
        }
    }

    impl Drop for Reactor {
        fn drop(&mut self) {
            crate::sys::close_fd(self.kq);
        }
    }
}

#[cfg(target_os = "linux")]
mod imp {
    use super::Event;
    use std::collections::HashMap;
    use std::io;
    use std::os::unix::io::RawFd;

    /// Non-blocking `epoll` reactor with `signalfd(SIGCHLD)` support.
    pub struct Reactor {
        ep: RawFd,
        buf: Vec<libc::epoll_event>,
        fd_masks: HashMap<RawFd, (u64, u32)>,
        sigchld_fd: Option<(RawFd, u64)>,
        pidfds: HashMap<i32, (RawFd, u64)>,
        pidfd_tokens: HashMap<u64, i32>,
    }

    impl Reactor {
        /// Create a new close-on-exec `epoll` reactor.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `epoll_create1`.
        pub fn new() -> io::Result<Self> {
            // SAFETY: `epoll_create1` returns a fresh owned fd or -1.
            let ep = unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) };
            if ep < 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                ep,
                buf: vec![libc::epoll_event { events: 0, u64: 0 }; 512],
                fd_masks: HashMap::new(),
                sigchld_fd: None,
                pidfds: HashMap::new(),
                pidfd_tokens: HashMap::new(),
            })
        }

        fn update_fd(&mut self, fd: RawFd, token: u64, mask: u32) -> io::Result<()> {
            let existed = self.fd_masks.contains_key(&fd);
            if mask == 0 {
                if existed {
                    self.fd_masks.remove(&fd);
                    // SAFETY: deleting an existing fd from `self.ep`.
                    unsafe {
                        libc::epoll_ctl(self.ep, libc::EPOLL_CTL_DEL, fd, std::ptr::null_mut());
                    }
                }
                return Ok(());
            }
            let mut ev = libc::epoll_event {
                events: mask,
                u64: token,
            };
            let op = if existed {
                libc::EPOLL_CTL_MOD
            } else {
                libc::EPOLL_CTL_ADD
            };
            // SAFETY: `ev` is valid for the `epoll_ctl` call.
            let rc = unsafe { libc::epoll_ctl(self.ep, op, fd, &raw mut ev) };
            if rc < 0 {
                let err = io::Error::last_os_error();
                let retry_op = match (op, err.raw_os_error()) {
                    (libc::EPOLL_CTL_MOD, Some(libc::ENOENT)) => Some(libc::EPOLL_CTL_ADD),
                    (libc::EPOLL_CTL_ADD, Some(libc::EEXIST)) => Some(libc::EPOLL_CTL_MOD),
                    _ => None,
                };
                if let Some(next_op) = retry_op {
                    // SAFETY: `ev` is valid for the retry `epoll_ctl` call.
                    let retry_rc = unsafe { libc::epoll_ctl(self.ep, next_op, fd, &raw mut ev) };
                    if retry_rc < 0 {
                        return Err(io::Error::last_os_error());
                    }
                } else {
                    return Err(err);
                }
            }
            self.fd_masks.insert(fd, (token, mask));
            Ok(())
        }

        /// Register level-triggered read readiness for `fd` under `token`.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `epoll_ctl`.
        pub fn add_read(&mut self, fd: RawFd, token: u64) -> io::Result<()> {
            let cur = self.fd_masks.get(&fd).map_or(0, |v| v.1);
            let epollin = u32::try_from(libc::EPOLLIN).unwrap_or(0);
            self.update_fd(fd, token, cur | epollin)
        }

        /// Remove read-readiness registration for `fd` (best-effort).
        pub fn del_read(&mut self, fd: RawFd) {
            let epollin = u32::try_from(libc::EPOLLIN).unwrap_or(0);
            if let Some((tok, cur)) = self.fd_masks.get(&fd).copied() {
                drop(self.update_fd(fd, tok, cur & !epollin));
            }
        }

        /// Enable or disable write-readiness notifications for `fd` under `token`.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `epoll_ctl`.
        pub fn set_write(&mut self, fd: RawFd, token: u64, enabled: bool) -> io::Result<()> {
            let cur = self.fd_masks.get(&fd).map_or(0, |v| v.1);
            let epollout = u32::try_from(libc::EPOLLOUT).unwrap_or(0);
            let next = if enabled {
                cur | epollout
            } else {
                cur & !epollout
            };
            self.update_fd(fd, token, next)
        }

        /// Subscribe to exit notification for a specific child PID via `pidfd_open(2)`.
        ///
        /// # Errors
        ///
        /// Returns any OS error reported by `pidfd_open` or `epoll_ctl`.
        pub fn add_proc_exit(&mut self, pid: i32, token: u64) -> io::Result<()> {
            if self.pidfds.contains_key(&pid) {
                self.del_proc_exit(pid);
            }
            // SAFETY: `SYS_pidfd_open` takes `(pid_t, unsigned int flags)` and returns an owned fd.
            let raw = unsafe {
                libc::syscall(
                    libc::SYS_pidfd_open,
                    libc::pid_t::from(pid),
                    0 as libc::c_uint,
                )
            };
            if raw < 0 {
                return Err(io::Error::last_os_error());
            }
            let pfd =
                RawFd::try_from(raw).map_err(|_| io::Error::other("pidfd out of RawFd range"))?;
            crate::sys::set_nonblocking(pfd)?;
            if let Err(err) = self.add_read(pfd, token) {
                crate::sys::close_fd(pfd);
                return Err(err);
            }
            self.pidfds.insert(pid, (pfd, token));
            self.pidfd_tokens.insert(token, pid);
            Ok(())
        }

        /// Remove and close the `pidfd` associated with `pid` (best-effort).
        pub fn del_proc_exit(&mut self, pid: i32) {
            if let Some((pfd, tok)) = self.pidfds.remove(&pid) {
                self.pidfd_tokens.remove(&tok);
                self.del_read(pfd);
                crate::sys::close_fd(pfd);
            }
        }

        /// Monitor `SIGCHLD` via `signalfd` (callers spawning children must unblock `SIGCHLD`
        /// in `pre_exec`).
        ///
        /// # Errors
        ///
        /// Returns any OS error from `signalfd` or `epoll_ctl`.
        pub fn add_sigchld(&mut self, token: u64) -> io::Result<()> {
            // SAFETY: initializes a valid `sigset_t`, blocks `SIGCHLD`, and opens a `signalfd`.
            let sfd = unsafe {
                let mut set: libc::sigset_t = std::mem::zeroed();
                libc::sigemptyset(&raw mut set);
                libc::sigaddset(&raw mut set, libc::SIGCHLD);
                libc::sigprocmask(libc::SIG_BLOCK, &raw const set, std::ptr::null_mut());
                libc::signalfd(-1, &raw const set, libc::SFD_NONBLOCK | libc::SFD_CLOEXEC)
            };
            if sfd < 0 {
                return Err(io::Error::last_os_error());
            }
            self.sigchld_fd = Some((sfd, token));
            self.add_read(sfd, token)
        }

        /// Drain all queued `signalfd_siginfo` structs so level-triggered `epoll` quiets down.
        pub fn drain_sigchld(&mut self) {
            let Some((sfd, _)) = self.sigchld_fd else {
                return;
            };
            // SAFETY: `signalfd_siginfo` is a C POD struct.
            let mut info: libc::signalfd_siginfo = unsafe { std::mem::zeroed() };
            let sz = std::mem::size_of::<libc::signalfd_siginfo>();
            loop {
                // SAFETY: reading exact `signalfd_siginfo` size from owned nonblocking `sfd`.
                let n = unsafe { libc::read(sfd, std::ptr::from_mut(&mut info).cast(), sz) };
                if n <= 0 {
                    break;
                }
            }
        }

        /// Block until events arrive or `timeout_ms` elapses, filling `out`.
        ///
        /// # Errors
        ///
        /// Returns any non-`EINTR` OS error reported by `epoll_wait`.
        pub fn wait(&mut self, out: &mut Vec<Event>, timeout_ms: Option<u64>) -> io::Result<()> {
            out.clear();
            let timeout = timeout_ms.map_or(-1, |ms| {
                libc::c_int::try_from(ms).unwrap_or(libc::c_int::MAX)
            });
            let cap = libc::c_int::try_from(self.buf.len()).unwrap_or(libc::c_int::MAX);
            // SAFETY: `self.buf` has capacity `cap` for `epoll_wait`.
            let n = unsafe { libc::epoll_wait(self.ep, self.buf.as_mut_ptr(), cap, timeout) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    return Ok(());
                }
                return Err(err);
            }
            let epollin = u32::try_from(libc::EPOLLIN).unwrap_or(0);
            let epollout = u32::try_from(libc::EPOLLOUT).unwrap_or(0);
            let epollhup = u32::try_from(libc::EPOLLHUP).unwrap_or(0);
            let epollerr = u32::try_from(libc::EPOLLERR).unwrap_or(0);
            let count = usize::try_from(n).unwrap_or(0);
            for ev in &self.buf[..count] {
                let token = ev.u64;
                if self.sigchld_fd.is_some_and(|(_, st)| st == token)
                    || self.pidfd_tokens.contains_key(&token)
                {
                    out.push(Event::proc_exit(token));
                } else {
                    let mask = ev.events;
                    let mut flags = 0u8;
                    if (mask & (epollin | epollhup)) != 0 {
                        flags |= super::EVENT_READABLE;
                    }
                    if (mask & epollout) != 0 {
                        flags |= super::EVENT_WRITABLE;
                    }
                    if (mask & (epollhup | epollerr)) != 0 {
                        flags |= super::EVENT_HUP;
                    }
                    out.push(Event::from_flags(token, flags));
                }
            }
            Ok(())
        }
    }

    impl Drop for Reactor {
        fn drop(&mut self) {
            for (_, (pfd, _)) in self.pidfds.drain() {
                crate::sys::close_fd(pfd);
            }
            if let Some((sfd, _)) = self.sigchld_fd.take() {
                crate::sys::close_fd(sfd);
            }
            crate::sys::close_fd(self.ep);
        }
    }
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "linux"
)))]
mod imp {
    use super::Event;
    use std::io;

    /// Unsupported-platform reactor stub so non-Unix targets compile cleanly.
    pub struct Reactor;

    impl Reactor {
        /// Always fails with [`io::ErrorKind::Unsupported`] on non-Unix hosts.
        ///
        /// # Errors
        ///
        /// Always returns [`io::ErrorKind::Unsupported`].
        pub fn new() -> io::Result<Self> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "channel reactor requires a Unix host",
            ))
        }

        /// Non-Unix stub.
        ///
        /// # Errors
        ///
        /// Always returns [`io::ErrorKind::Unsupported`].
        pub fn add_read(&mut self, _fd: i32, _token: u64) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "channel reactor requires a Unix host",
            ))
        }

        /// Non-Unix stub.
        pub fn del_read(&mut self, _fd: i32) {}

        /// Non-Unix stub.
        ///
        /// # Errors
        ///
        /// Always returns [`io::ErrorKind::Unsupported`].
        pub fn set_write(&mut self, _fd: i32, _token: u64, _enabled: bool) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "channel reactor requires a Unix host",
            ))
        }

        /// Non-Unix stub.
        ///
        /// # Errors
        ///
        /// Always returns [`io::ErrorKind::Unsupported`].
        pub fn add_proc_exit(&mut self, _pid: i32, _token: u64) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "channel reactor requires a Unix host",
            ))
        }

        /// Non-Unix stub.
        pub fn del_proc_exit(&mut self, _pid: i32) {}

        /// Non-Unix stub.
        ///
        /// # Errors
        ///
        /// Always returns [`io::ErrorKind::Unsupported`].
        pub fn add_sigchld(&mut self, _token: u64) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "channel reactor requires a Unix host",
            ))
        }

        /// Non-Unix stub.
        pub fn drain_sigchld(&mut self) {}

        /// Non-Unix stub.
        ///
        /// # Errors
        ///
        /// Always returns [`io::ErrorKind::Unsupported`].
        pub fn wait(&mut self, _out: &mut Vec<Event>, _timeout_ms: Option<u64>) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "channel reactor requires a Unix host",
            ))
        }
    }
}

pub use imp::Reactor;
