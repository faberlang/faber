//! Cross-Unix non-blocking TCP listener/connect helpers preserving kernel TCP
//! buffer autotuning, plus re-exports for TLS 1.3 stream helpers.

#[cfg(test)]
#[path = "sys_test.rs"]
mod tests;
#[path = "sys_tls.rs"]
mod tls;

#[cfg(unix)]
pub(crate) use tls::AsyncTlsStream;
pub(crate) use tls::{IoStep, build_http_client_tls, build_http_server_tls};

#[cfg(any(test, not(unix)))]
use std::io;
#[cfg(not(unix))]
use std::net::SocketAddr;

/// Default `listen(2)` backlog for HTTP reactor listeners.
pub(crate) const DEFAULT_LISTEN_BACKLOG: i32 = 4096;

/// Ignore `SIGPIPE` process-wide so peer disconnects surface as `EPIPE` errors.
pub(crate) fn ignore_sigpipe() {
    faber_channel_wire::sys::ignore_sigpipe();
}

#[cfg(unix)]
mod unix_impl {
    use super::DEFAULT_LISTEN_BACKLOG;
    use faber_channel_wire::sys::{close_fd, set_nonblocking};
    use std::io;
    use std::net::{
        IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV4, SocketAddrV6, ToSocketAddrs,
    };
    use std::os::unix::io::RawFd;

    /// Whether `err` indicates process/system file-descriptor exhaustion (`EMFILE` / `ENFILE`).
    pub(crate) fn is_fd_limit_error(err: &io::Error) -> bool {
        matches!(err.raw_os_error(), Some(libc::EMFILE | libc::ENFILE))
    }

    /// Whether `err` represents a transient `accept(2)` condition that should be retried later.
    pub(crate) fn is_transient_accept_error(err: &io::Error) -> bool {
        err.kind() == io::ErrorKind::WouldBlock
            || matches!(
                err.raw_os_error(),
                Some(libc::EAGAIN | libc::ECONNABORTED | libc::EINTR)
            )
    }

    /// Bind and listen on a non-blocking TCP socket (IPv4 or IPv6, optional `SO_REUSEPORT`).
    ///
    /// Supports bracketed IPv6 literals (`[::1]`) and ephemeral port `0`.
    pub(crate) fn bind_tcp_listener(
        host: &str,
        port: u16,
        backlog: i32,
        reuse_port: bool,
    ) -> io::Result<(RawFd, SocketAddr)> {
        let addr = resolve_bind_addr(host, port)?;
        let domain = match addr {
            SocketAddr::V4(_) => libc::AF_INET,
            SocketAddr::V6(_) => libc::AF_INET6,
        };
        // SAFETY: creating a new TCP socket has no preconditions.
        let fd = unsafe { libc::socket(domain, libc::SOCK_STREAM, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let res = (|| {
            set_nonblocking(fd)?;
            set_int_sockopt(fd, libc::SOL_SOCKET, libc::SO_REUSEADDR, 1)?;
            if reuse_port {
                set_int_sockopt(fd, libc::SOL_SOCKET, libc::SO_REUSEPORT, 1)?;
            }
            bind_sockaddr(fd, addr)?;
            let qlen = if backlog > 0 {
                backlog
            } else {
                DEFAULT_LISTEN_BACKLOG
            };
            // SAFETY: `fd` is a valid bound stream socket.
            if unsafe { libc::listen(fd, qlen) } < 0 {
                return Err(io::Error::last_os_error());
            }
            getsockname_addr(fd)
        })();
        match res {
            Ok(local) => Ok((fd, local)),
            Err(err) => {
                close_fd(fd);
                Err(err)
            }
        }
    }

    /// Accept one pending non-blocking TCP connection, applying `O_NONBLOCK`, `FD_CLOEXEC`,
    /// `TCP_NODELAY`, and macOS/BSD `SO_NOSIGPIPE` while preserving kernel buffer autotuning.
    pub(crate) fn accept_nonblocking(
        listener_fd: RawFd,
    ) -> io::Result<Option<(RawFd, SocketAddr)>> {
        // SAFETY: `sockaddr_storage` is valid when zeroed.
        let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
        let mut len = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_storage>())
            .map_err(|_| io::Error::other("socklen overflow"))?;
        loop {
            // SAFETY: `storage` and `len` are valid writable stack locals.
            let fd = unsafe {
                libc::accept(
                    listener_fd,
                    std::ptr::from_mut(&mut storage).cast::<libc::sockaddr>(),
                    &raw mut len,
                )
            };
            if fd < 0 {
                let err = io::Error::last_os_error();
                if matches!(err.raw_os_error(), Some(libc::EINTR | libc::ECONNABORTED)) {
                    continue;
                }
                if err.kind() == io::ErrorKind::WouldBlock
                    || err.raw_os_error() == Some(libc::EAGAIN)
                {
                    return Ok(None);
                }
                return Err(err);
            }
            if let Err(err) = configure_accepted_socket(fd) {
                close_fd(fd);
                if matches!(
                    err.raw_os_error(),
                    Some(
                        libc::EINVAL
                            | libc::ECONNRESET
                            | libc::ECONNABORTED
                            | libc::ENOTCONN
                            | libc::EPIPE
                    )
                ) {
                    continue;
                }
                return Err(err);
            }
            let peer = storage_to_socket_addr(&storage)?;
            return Ok(Some((fd, peer)));
        }
    }

    /// Initiate a non-blocking TCP `connect(2)`, returning `(fd, completed_immediately)`.
    pub(crate) fn connect_tcp_nonblocking(addr: SocketAddr) -> io::Result<(RawFd, bool)> {
        let domain = match addr {
            SocketAddr::V4(_) => libc::AF_INET,
            SocketAddr::V6(_) => libc::AF_INET6,
        };
        // SAFETY: creating a new TCP socket has no preconditions.
        let fd = unsafe { libc::socket(domain, libc::SOCK_STREAM, 0) };
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        if let Err(err) = configure_accepted_socket(fd) {
            close_fd(fd);
            return Err(err);
        }
        let rc = connect_sockaddr(fd, addr);
        if rc == 0 {
            return Ok((fd, true));
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EINPROGRESS) {
            Ok((fd, false))
        } else {
            close_fd(fd);
            Err(err)
        }
    }

    /// Verify completion of a non-blocking `connect(2)` via `SO_ERROR` and ensure `TCP_NODELAY`.
    pub(crate) fn check_connect_complete(fd: RawFd) -> io::Result<()> {
        let mut so_err: libc::c_int = 0;
        let mut len = libc::socklen_t::try_from(std::mem::size_of::<libc::c_int>())
            .map_err(|_| io::Error::other("socklen overflow"))?;
        // SAFETY: `so_err` and `len` are valid writable stack locals.
        if unsafe {
            libc::getsockopt(
                fd,
                libc::SOL_SOCKET,
                libc::SO_ERROR,
                std::ptr::from_mut(&mut so_err).cast(),
                &raw mut len,
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        if so_err != 0 {
            return Err(io::Error::from_raw_os_error(so_err));
        }
        set_int_sockopt(fd, libc::IPPROTO_TCP, libc::TCP_NODELAY, 1)
    }

    fn configure_accepted_socket(fd: RawFd) -> io::Result<()> {
        set_nonblocking(fd)?;
        set_int_sockopt(fd, libc::IPPROTO_TCP, libc::TCP_NODELAY, 1)?;
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "ios"
        ))]
        set_int_sockopt(fd, libc::SOL_SOCKET, libc::SO_NOSIGPIPE, 1)?;
        Ok(())
    }

    fn set_int_sockopt(
        fd: RawFd,
        level: libc::c_int,
        opt: libc::c_int,
        val: libc::c_int,
    ) -> io::Result<()> {
        let opt_len = libc::socklen_t::try_from(std::mem::size_of::<libc::c_int>())
            .map_err(|_| io::Error::other("socklen overflow"))?;
        // SAFETY: `val` lives across `setsockopt` with exact `opt_len`.
        let rc =
            unsafe { libc::setsockopt(fd, level, opt, std::ptr::from_ref(&val).cast(), opt_len) };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn resolve_bind_addr(host: &str, port: u16) -> io::Result<SocketAddr> {
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        if let Ok(ip) = bare.parse::<IpAddr>() {
            return Ok(SocketAddr::new(ip, port));
        }
        (bare, port).to_socket_addrs()?.next().ok_or_else(|| {
            io::Error::new(io::ErrorKind::AddrNotAvailable, "could not resolve host")
        })
    }

    fn bind_sockaddr(fd: RawFd, addr: SocketAddr) -> io::Result<()> {
        let rc = match addr {
            SocketAddr::V4(v4) => {
                let raw = make_sockaddr_in(v4)?;
                let len = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_in>())
                    .map_err(|_| io::Error::other("socklen overflow"))?;
                // SAFETY: `raw` is a properly initialized `sockaddr_in` of size `len`.
                unsafe { libc::bind(fd, std::ptr::from_ref(&raw).cast::<libc::sockaddr>(), len) }
            }
            SocketAddr::V6(v6) => {
                let raw = make_sockaddr_in6(v6)?;
                let len = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_in6>())
                    .map_err(|_| io::Error::other("socklen overflow"))?;
                // SAFETY: `raw` is a properly initialized `sockaddr_in6` of size `len`.
                unsafe { libc::bind(fd, std::ptr::from_ref(&raw).cast::<libc::sockaddr>(), len) }
            }
        };
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(())
        }
    }

    fn connect_sockaddr(fd: RawFd, addr: SocketAddr) -> libc::c_int {
        match addr {
            SocketAddr::V4(v4) => {
                let Ok(raw) = make_sockaddr_in(v4) else {
                    return -1;
                };
                let Ok(len) = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_in>())
                else {
                    return -1;
                };
                // SAFETY: `raw` is a properly initialized `sockaddr_in` of size `len`.
                unsafe { libc::connect(fd, std::ptr::from_ref(&raw).cast::<libc::sockaddr>(), len) }
            }
            SocketAddr::V6(v6) => {
                let Ok(raw) = make_sockaddr_in6(v6) else {
                    return -1;
                };
                let Ok(len) = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_in6>())
                else {
                    return -1;
                };
                // SAFETY: `raw` is a properly initialized `sockaddr_in6` of size `len`.
                unsafe { libc::connect(fd, std::ptr::from_ref(&raw).cast::<libc::sockaddr>(), len) }
            }
        }
    }

    fn make_sockaddr_in(v4: SocketAddrV4) -> io::Result<libc::sockaddr_in> {
        // SAFETY: `sockaddr_in` is POD and valid when zeroed.
        let mut raw: libc::sockaddr_in = unsafe { std::mem::zeroed() };
        raw.sin_family = libc::sa_family_t::try_from(libc::AF_INET)
            .map_err(|_| io::Error::other("AF_INET overflow"))?;
        raw.sin_port = v4.port().to_be();
        raw.sin_addr = libc::in_addr {
            s_addr: u32::from_ne_bytes(v4.ip().octets()),
        };
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "ios"
        ))]
        {
            raw.sin_len = u8::try_from(std::mem::size_of::<libc::sockaddr_in>())
                .map_err(|_| io::Error::other("sockaddr_in sin_len overflow"))?;
        }
        Ok(raw)
    }

    fn make_sockaddr_in6(v6: SocketAddrV6) -> io::Result<libc::sockaddr_in6> {
        // SAFETY: `sockaddr_in6` is POD and valid when zeroed.
        let mut raw: libc::sockaddr_in6 = unsafe { std::mem::zeroed() };
        raw.sin6_family = libc::sa_family_t::try_from(libc::AF_INET6)
            .map_err(|_| io::Error::other("AF_INET6 overflow"))?;
        raw.sin6_port = v6.port().to_be();
        raw.sin6_flowinfo = v6.flowinfo();
        raw.sin6_addr = libc::in6_addr {
            s6_addr: v6.ip().octets(),
        };
        raw.sin6_scope_id = v6.scope_id();
        #[cfg(any(
            target_os = "macos",
            target_os = "freebsd",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "ios"
        ))]
        {
            raw.sin6_len = u8::try_from(std::mem::size_of::<libc::sockaddr_in6>())
                .map_err(|_| io::Error::other("sockaddr_in6 sin6_len overflow"))?;
        }
        Ok(raw)
    }

    fn getsockname_addr(fd: RawFd) -> io::Result<SocketAddr> {
        // SAFETY: `sockaddr_storage` is valid when zeroed.
        let mut storage: libc::sockaddr_storage = unsafe { std::mem::zeroed() };
        let mut len = libc::socklen_t::try_from(std::mem::size_of::<libc::sockaddr_storage>())
            .map_err(|_| io::Error::other("socklen overflow"))?;
        // SAFETY: `storage` and `len` are valid writable stack locals.
        if unsafe {
            libc::getsockname(
                fd,
                std::ptr::from_mut(&mut storage).cast::<libc::sockaddr>(),
                &raw mut len,
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        storage_to_socket_addr(&storage)
    }

    fn storage_to_socket_addr(storage: &libc::sockaddr_storage) -> io::Result<SocketAddr> {
        match libc::c_int::from(storage.ss_family) {
            libc::AF_INET => {
                let mut raw = std::mem::MaybeUninit::<libc::sockaddr_in>::uninit();
                // SAFETY: `ss_family == AF_INET` guarantees `storage` holds a `sockaddr_in`.
                let raw = unsafe {
                    std::ptr::copy_nonoverlapping(
                        std::ptr::from_ref(storage).cast::<u8>(),
                        raw.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of::<libc::sockaddr_in>(),
                    );
                    raw.assume_init()
                };
                let ip = Ipv4Addr::from(raw.sin_addr.s_addr.to_ne_bytes());
                let port = u16::from_be(raw.sin_port);
                Ok(SocketAddr::V4(SocketAddrV4::new(ip, port)))
            }
            libc::AF_INET6 => {
                let mut raw = std::mem::MaybeUninit::<libc::sockaddr_in6>::uninit();
                // SAFETY: `ss_family == AF_INET6` guarantees `storage` holds a `sockaddr_in6`.
                let raw = unsafe {
                    std::ptr::copy_nonoverlapping(
                        std::ptr::from_ref(storage).cast::<u8>(),
                        raw.as_mut_ptr().cast::<u8>(),
                        std::mem::size_of::<libc::sockaddr_in6>(),
                    );
                    raw.assume_init()
                };
                let ip = Ipv6Addr::from(raw.sin6_addr.s6_addr);
                let port = u16::from_be(raw.sin6_port);
                Ok(SocketAddr::V6(SocketAddrV6::new(
                    ip,
                    port,
                    raw.sin6_flowinfo,
                    raw.sin6_scope_id,
                )))
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unsupported socket address family",
            )),
        }
    }
}

#[cfg(unix)]
pub(crate) use unix_impl::{
    accept_nonblocking, bind_tcp_listener, check_connect_complete, connect_tcp_nonblocking,
    is_fd_limit_error, is_transient_accept_error,
};

#[cfg(not(unix))]
pub(crate) fn is_fd_limit_error(_err: &io::Error) -> bool {
    false
}

#[cfg(not(unix))]
pub(crate) fn is_transient_accept_error(_err: &io::Error) -> bool {
    false
}

#[cfg(not(unix))]
pub(crate) fn bind_tcp_listener(
    _host: &str,
    _port: u16,
    _backlog: i32,
    _reuse_port: bool,
) -> io::Result<(i32, SocketAddr)> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "non-blocking reactor sockets require Unix",
    ))
}

#[cfg(not(unix))]
pub(crate) fn accept_nonblocking(_listener_fd: i32) -> io::Result<Option<(i32, SocketAddr)>> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "non-blocking reactor sockets require Unix",
    ))
}

#[cfg(not(unix))]
pub(crate) fn connect_tcp_nonblocking(_addr: SocketAddr) -> io::Result<(i32, bool)> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "non-blocking reactor sockets require Unix",
    ))
}

#[cfg(not(unix))]
pub(crate) fn check_connect_complete(_fd: i32) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "non-blocking reactor sockets require Unix",
    ))
}
