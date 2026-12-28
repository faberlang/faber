//! Cross-platform OS helpers for non-blocking sockets, wake pipes, peer
//! credentials, descriptor limits, and resident-memory observation.

use std::io;

/// Default send/receive socket buffer size (256 KiB), raising above macOS's 8 KiB UDS default.
pub const DEFAULT_UDS_BUF_BYTES: i32 = 256 * 1024;

#[cfg(unix)]
use std::os::unix::io::RawFd;

/// Configure a Unix file descriptor as `O_NONBLOCK` and `FD_CLOEXEC`.
///
/// # Errors
///
/// Returns any OS error reported by `fcntl`.
#[cfg(unix)]
pub fn set_nonblocking(fd: RawFd) -> io::Result<()> {
    // SAFETY: `fcntl` operates on a caller-owned valid file descriptor.
    unsafe {
        let flags = libc::fcntl(fd, libc::F_GETFL);
        if flags < 0 {
            return Err(io::Error::last_os_error());
        }
        if libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) < 0 {
            return Err(io::Error::last_os_error());
        }
        let fd_flags = libc::fcntl(fd, libc::F_GETFD);
        if fd_flags >= 0 && libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC) < 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

/// Non-Unix stub returning `Unsupported`.
///
/// # Errors
///
/// Always returns [`io::ErrorKind::Unsupported`].
#[cfg(not(unix))]
pub fn set_nonblocking(_fd: i32) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "Unix file descriptors are unavailable on this host",
    ))
}

/// Best-effort raise of `SO_SNDBUF` and `SO_RCVBUF` on a Unix socket descriptor.
#[cfg(unix)]
pub fn tune_socket_buffers(fd: RawFd, bytes: i32) {
    let buf_size: libc::c_int = bytes;
    let Ok(opt_len) = libc::socklen_t::try_from(std::mem::size_of::<libc::c_int>()) else {
        return;
    };
    // SAFETY: `buf_size` lives for the duration of both `setsockopt` calls with exact `opt_len`.
    unsafe {
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_SNDBUF,
            std::ptr::from_ref(&buf_size).cast(),
            opt_len,
        );
        libc::setsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_RCVBUF,
            std::ptr::from_ref(&buf_size).cast(),
            opt_len,
        );
    }
}

/// Non-Unix no-op socket buffer tuning stub.
#[cfg(not(unix))]
pub fn tune_socket_buffers(_fd: i32, _bytes: i32) {}

/// Ignore `SIGPIPE` process-wide so peer disconnects surface as `EPIPE` errors.
#[cfg(unix)]
pub fn ignore_sigpipe() {
    // SAFETY: setting `SIGPIPE` to `SIG_IGN` is async-signal-safe and process-wide.
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
}

/// Non-Unix no-op `SIGPIPE` stub.
#[cfg(not(unix))]
pub fn ignore_sigpipe() {}

/// Create a non-blocking, close-on-exec wake pipe `(read_fd, write_fd)`.
///
/// # Errors
///
/// Returns any OS error from `pipe` or `fcntl`.
#[cfg(unix)]
pub fn make_wake_pipe() -> io::Result<(RawFd, RawFd)> {
    let mut fds = [0 as libc::c_int; 2];
    // SAFETY: `fds` is a valid two-element writable array for `pipe(2)`.
    let rc = unsafe { libc::pipe(fds.as_mut_ptr()) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    if let Err(err) = set_nonblocking(fds[0]).and_then(|()| set_nonblocking(fds[1])) {
        close_fd(fds[0]);
        close_fd(fds[1]);
        return Err(err);
    }
    Ok((fds[0], fds[1]))
}

/// Write a single wake byte to a non-blocking wake pipe (best-effort; ignores `EAGAIN`).
#[cfg(unix)]
pub fn trigger_wake(write_fd: RawFd) {
    let byte = [1u8; 1];
    // SAFETY: `byte` is valid for a 1-byte write on `write_fd`.
    unsafe {
        libc::write(write_fd, byte.as_ptr().cast(), 1);
    }
}

/// Drain all pending wake bytes from a non-blocking wake pipe.
#[cfg(unix)]
pub fn drain_wake(read_fd: RawFd) {
    let mut buf = [0u8; 64];
    loop {
        // SAFETY: `buf` is valid writable storage of `buf.len()` bytes.
        let n = unsafe { libc::read(read_fd, buf.as_mut_ptr().cast(), buf.len()) };
        if n <= 0 {
            break;
        }
    }
}

/// Close a raw Unix file descriptor.
#[cfg(unix)]
pub fn close_fd(fd: RawFd) {
    // SAFETY: caller transfers ownership of `fd` to close once.
    unsafe {
        libc::close(fd);
    }
}

/// Return the effective UID of the current process (`0` on non-Unix hosts).
#[cfg(unix)]
pub fn current_uid() -> u32 {
    // SAFETY: `geteuid` has no preconditions and never fails.
    unsafe { libc::geteuid() }
}

/// Non-Unix stub returning `0`.
#[cfg(not(unix))]
pub const fn current_uid() -> u32 {
    0
}

/// Read the peer's effective UID from a connected Unix domain socket.
///
/// Uses `getpeereid` on macOS/BSD and `SO_PEERCRED` on Linux.
///
/// # Errors
///
/// Returns an OS error when credentials cannot be queried for `fd`.
#[cfg(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd"
))]
pub fn peer_uid(fd: RawFd) -> io::Result<u32> {
    let mut uid: libc::uid_t = 0;
    let mut gid: libc::gid_t = 0;
    // SAFETY: both output pointers are valid stack locals.
    let rc = unsafe { libc::getpeereid(fd, &raw mut uid, &raw mut gid) };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(uid)
}

/// Read the peer's effective UID from a connected Unix domain socket (`SO_PEERCRED`).
///
/// # Errors
///
/// Returns an OS error when credentials cannot be queried for `fd`.
#[cfg(target_os = "linux")]
pub fn peer_uid(fd: RawFd) -> io::Result<u32> {
    let mut cred = libc::ucred {
        pid: 0,
        uid: 0,
        gid: 0,
    };
    let mut len = libc::socklen_t::try_from(std::mem::size_of::<libc::ucred>())
        .map_err(|_| io::Error::other("ucred size overflow"))?;
    // SAFETY: `cred` has exact size `len` for `SO_PEERCRED`.
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            std::ptr::from_mut(&mut cred).cast(),
            &raw mut len,
        )
    };
    if rc < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(cred.uid)
}

/// Fallback peer UID stub on platforms without Unix socket peer credentials.
///
/// # Errors
///
/// Always returns [`io::ErrorKind::Unsupported`].
#[cfg(not(any(
    target_os = "macos",
    target_os = "freebsd",
    target_os = "openbsd",
    target_os = "netbsd",
    target_os = "linux"
)))]
pub fn peer_uid(_fd: i32) -> io::Result<u32> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "peer credentials are unavailable on this host",
    ))
}

/// Raise the process's soft `RLIMIT_NOFILE` up to `target` (clamped to `rlim_max`),
/// returning the resulting soft limit.
///
/// # Errors
///
/// Returns any OS error reported by `getrlimit` or `setrlimit`.
#[cfg(unix)]
pub fn raise_nofile_soft_limit(target: u64) -> io::Result<u64> {
    let mut limit = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: `limit` is a valid writable `rlimit` struct.
    if unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &raw mut limit) } < 0 {
        return Err(io::Error::last_os_error());
    }
    #[allow(clippy::useless_conversion)]
    let cur = u64::from(limit.rlim_cur);
    #[allow(clippy::useless_conversion)]
    let max = u64::from(limit.rlim_max);
    if cur >= target {
        return Ok(cur);
    }
    #[cfg(target_os = "macos")]
    let desired = {
        // macOS `setrlimit(RLIMIT_NOFILE)` rejects `RLIM_INFINITY` and caps soft limits
        // near `OPEN_MAX` (10_240) when `rlim_max == RLIM_INFINITY` unless lowered.
        let cap = if limit.rlim_max == libc::RLIM_INFINITY {
            10_240
        } else {
            max
        };
        target.min(cap).max(cur)
    };
    #[cfg(not(target_os = "macos"))]
    let desired = target.min(max).max(cur);

    if desired <= cur {
        return Ok(cur);
    }
    #[allow(clippy::cast_possible_truncation)]
    let next = libc::rlimit {
        rlim_cur: desired as libc::rlim_t,
        rlim_max: limit.rlim_max,
    };
    // SAFETY: `next` is a valid `rlimit` struct.
    if unsafe { libc::setrlimit(libc::RLIMIT_NOFILE, &raw const next) } < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(desired)
}

/// Non-Unix stub returning `Unsupported`.
///
/// # Errors
///
/// Always returns [`io::ErrorKind::Unsupported`].
#[cfg(not(unix))]
pub fn raise_nofile_soft_limit(_target: u64) -> io::Result<u64> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "RLIMIT_NOFILE is unavailable on this host",
    ))
}

/// Return current process resident set size in bytes (`0` if unavailable).
#[cfg(target_os = "macos")]
pub fn current_rss_bytes() -> i64 {
    #[repr(C)]
    #[derive(Default)]
    struct MachTaskBasicInfo {
        virtual_size: u64,
        resident_size: u64,
        resident_size_max: u64,
        user_time: [u32; 2],
        system_time: [u32; 2],
        policy: i32,
        suspend_count: i32,
    }
    unsafe extern "C" {
        fn mach_task_self() -> u32;
        fn task_info(
            target_task: u32,
            flavor: u32,
            task_info_out: *mut MachTaskBasicInfo,
            task_info_out_cnt: *mut u32,
        ) -> i32;
    }
    const MACH_TASK_BASIC_INFO: u32 = 20;
    let mut info = MachTaskBasicInfo::default();
    let Ok(mut count) = u32::try_from(std::mem::size_of::<MachTaskBasicInfo>() / 4) else {
        return 0;
    };
    // SAFETY: `info` matches `MACH_TASK_BASIC_INFO` layout and `count` holds its `natural_t` count.
    let kr = unsafe {
        task_info(
            mach_task_self(),
            MACH_TASK_BASIC_INFO,
            &raw mut info,
            &raw mut count,
        )
    };
    if kr == 0 {
        i64::try_from(info.resident_size).unwrap_or(i64::MAX)
    } else {
        0
    }
}

/// Return current process resident set size in bytes via `/proc/self/statm`.
#[cfg(target_os = "linux")]
pub fn current_rss_bytes() -> i64 {
    let Ok(text) = std::fs::read_to_string("/proc/self/statm") else {
        return 0;
    };
    let Some(pages) = text
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<i64>().ok())
    else {
        return 0;
    };
    // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096);
    pages.saturating_mul(page_size)
}

/// Fallback RSS query returning `0` on platforms without Mach or procfs RSS counters.
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub const fn current_rss_bytes() -> i64 {
    0
}
