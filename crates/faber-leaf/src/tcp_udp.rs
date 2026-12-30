//! Blocking UDP datagram socket operations for `caelum:udp_*`.
//!
//! Shares the process-global handle table and id counter owned by [`super`] so UDP handles work
//! uniformly with `caelum:claude`, `caelum:portus`, `caelum:locus`, `caelum:remotus`, and
//! `tcp::reset_handles`. Operations clone the OS socket under the table lock and drop the lock
//! before resolving addresses or performing blocking I/O, permitting concurrent full-duplex use
//! without stalling unrelated sockets.
//!
//! Sockets default to 60-second read and write timeouts (adjustable or clearable via
//! `caelum:udp_set_timeout`). Because sockets stay blocking, host `WouldBlock` errors from
//! `SO_RCVTIMEO`/`SO_SNDTIMEO` expiry are normalized onto [`LeafErrorKind::TimedOut`].

#[cfg(test)]
#[path = "tcp_udp_test.rs"]
mod tests;

use super::{Handle, expect_int, expect_str, insert_handle, with_handles};
use crate::error::{LeafError, LeafErrorKind};
use crate::value::{Arg, Reply};
use std::io;
use std::net::UdpSocket;
use std::time::Duration;

const DEFAULT_TIMEOUT: Duration = Duration::from_secs(60);
const DEFAULT_MAX_DATAGRAM: usize = 65_535;
const MAX_RECV_BUFFER: usize = 1_048_576;

/// Strip optional IPv6 square brackets so `(&str, u16)` resolution accepts `[::1]` and `::1`.
fn clean_host(host: &str) -> &str {
    host.strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host)
}

/// Format an address label for error paths without introducing ambiguity for IPv6 literals.
fn endpoint_label(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// Normalize blocking-socket timeout errors (`WouldBlock` on Unix, `TimedOut` elsewhere).
fn io_timeout_err(route: &'static str, path: impl Into<String>, err: &io::Error) -> LeafError {
    if matches!(
        err.kind(),
        io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock
    ) {
        return LeafError::with_kind_and_path(
            LeafErrorKind::TimedOut,
            route,
            path,
            err.to_string(),
        );
    }
    LeafError::from_io(route, path, err)
}

/// Require a non-empty host string and strip optional IPv6 brackets.
fn expect_host<'a>(
    route: &'static str,
    args: &'a [Arg],
    index: usize,
) -> Result<&'a str, LeafError> {
    let raw = expect_str(route, args, index, "host")?;
    let host = clean_host(raw);
    if host.is_empty() {
        return Err(LeafError::invalid_argument(route, "host must not be empty"));
    }
    Ok(host)
}

/// Require a destination port in `1..=65535`.
fn expect_dst_port(route: &'static str, args: &[Arg], index: usize) -> Result<u16, LeafError> {
    let port = expect_int(route, args, index, "port")?;
    if !(1..=65_535).contains(&port) {
        return Err(LeafError::invalid_argument(route, "port out of range"));
    }
    u16::try_from(port).map_err(|_| LeafError::invalid_argument(route, "port out of range"))
}

/// Require binary payload bytes, accepting empty generic list carriers as a 0-byte datagram.
fn expect_bytes<'a>(
    route: &'static str,
    args: &'a [Arg],
    index: usize,
    name: &str,
) -> Result<&'a [u8], LeafError> {
    match args.get(index) {
        Some(Arg::Bytes(value)) => Ok(value.as_slice()),
        // EDGE: empty byte lists (`||`) can lose element typing in generic leaf carriers.
        Some(Arg::List(items)) if items.is_empty() => Ok(&[]),
        Some(Arg::Strs(items)) if items.is_empty() => Ok(&[]),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            format!("{name} must be list<b8>"),
        )),
        None => Err(LeafError::invalid_argument(
            route,
            format!("missing {name}"),
        )),
    }
}

/// Parse an optional positive receive buffer size, defaulting to 65535 and capping at 1 MiB.
fn parse_max_bytes(route: &'static str, args: &[Arg], index: usize) -> Result<usize, LeafError> {
    match args.get(index) {
        None | Some(Arg::Nil) => Ok(DEFAULT_MAX_DATAGRAM),
        Some(Arg::Int(value)) if *value > 0 => {
            let requested = usize::try_from(*value).unwrap_or(MAX_RECV_BUFFER);
            Ok(requested.min(MAX_RECV_BUFFER))
        }
        Some(Arg::Int(_)) => Err(LeafError::invalid_argument(
            route,
            "max_bytes must be positive",
        )),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            "max_bytes must be numerus",
        )),
    }
}

/// Clone the underlying OS socket outside the handle-table lock.
fn clone_udp(id: i64, route: &'static str) -> Result<UdpSocket, LeafError> {
    with_handles(|map| match map.get(&id) {
        Some(Handle::Udp(socket)) => socket
            .try_clone()
            .map_err(|err| LeafError::from_io(route, "", &err)),
        Some(_) => Err(LeafError::invalid_argument(route, "id is not a UDP socket")),
        None => Err(LeafError::closed(route, "socket closed")),
    })
}

/// Bind a blocking UDP socket on `(host, port)`; port 0 requests an ephemeral OS port.
pub(super) fn bind(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_bind";
    let host = expect_host(ROUTE, args, 0)?;
    let port = expect_int(ROUTE, args, 1, "port")?;
    let bind_port =
        u16::try_from(port).map_err(|_| LeafError::invalid_argument(ROUTE, "port out of range"))?;
    let addr = endpoint_label(host, bind_port);
    let socket =
        UdpSocket::bind((host, bind_port)).map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    socket
        .set_nonblocking(false)
        .map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    socket
        .set_read_timeout(Some(DEFAULT_TIMEOUT))
        .map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    socket
        .set_write_timeout(Some(DEFAULT_TIMEOUT))
        .map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    Ok(Reply::Int(insert_handle(Handle::Udp(socket))))
}

/// Send one datagram to `(host, port)` from a bound UDP socket, returning bytes written.
pub(super) fn send_to(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_send_to";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let host = expect_host(ROUTE, args, 1)?;
    let port = expect_dst_port(ROUTE, args, 2)?;
    let data = expect_bytes(ROUTE, args, 3, "data")?;
    let addr = endpoint_label(host, port);
    let socket = clone_udp(id, ROUTE)?;
    let sent = socket
        .send_to(data, (host, port))
        .map_err(|err| io_timeout_err(ROUTE, &addr, &err))?;
    Ok(Reply::Int(i64::try_from(sent).unwrap_or(i64::MAX)))
}

/// Receive one datagram and sender endpoint `{data, host, port}`.
pub(super) fn recv_from(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_recv_from";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let max_bytes = parse_max_bytes(ROUTE, args, 1)?;
    let socket = clone_udp(id, ROUTE)?;
    let mut buf = vec![0_u8; max_bytes];
    let (n, peer) = socket
        .recv_from(&mut buf)
        .map_err(|err| io_timeout_err(ROUTE, "", &err))?;
    buf.truncate(n);
    Ok(Reply::Map(vec![
        ("data".to_owned(), Reply::Bytes(buf)),
        ("host".to_owned(), Reply::Str(peer.ip().to_string())),
        ("port".to_owned(), Reply::Int(i64::from(peer.port()))),
    ]))
}

/// Associate a default remote peer `(host, port)` with a UDP socket for `send`/`recv`.
pub(super) fn connect(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_connect";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let host = expect_host(ROUTE, args, 1)?;
    let port = expect_dst_port(ROUTE, args, 2)?;
    let addr = endpoint_label(host, port);
    let socket = clone_udp(id, ROUTE)?;
    socket
        .connect((host, port))
        .map_err(|err| LeafError::from_io(ROUTE, &addr, &err))?;
    Ok(Reply::Unit)
}

/// Send one datagram to the connected default peer, returning bytes written.
pub(super) fn send(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_send";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let data = expect_bytes(ROUTE, args, 1, "data")?;
    let socket = clone_udp(id, ROUTE)?;
    let sent = socket
        .send(data)
        .map_err(|err| io_timeout_err(ROUTE, "", &err))?;
    Ok(Reply::Int(i64::try_from(sent).unwrap_or(i64::MAX)))
}

/// Receive one datagram from the connected default peer.
pub(super) fn recv(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_recv";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let max_bytes = parse_max_bytes(ROUTE, args, 1)?;
    let socket = clone_udp(id, ROUTE)?;
    let mut buf = vec![0_u8; max_bytes];
    let n = socket
        .recv(&mut buf)
        .map_err(|err| io_timeout_err(ROUTE, "", &err))?;
    buf.truncate(n);
    Ok(Reply::Bytes(buf))
}

/// Configure read and write timeouts in milliseconds; `0` or `nil` clears timeouts.
pub(super) fn set_timeout(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_set_timeout";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let duration = match args.get(1) {
        Some(Arg::Nil | Arg::Int(0)) => None,
        Some(Arg::Int(ms)) if *ms > 0 => {
            let millis = u64::try_from(*ms)
                .map_err(|_| LeafError::invalid_argument(ROUTE, "timeout_ms out of range"))?;
            Some(Duration::from_millis(millis))
        }
        Some(Arg::Int(_)) => {
            return Err(LeafError::invalid_argument(
                ROUTE,
                "timeout_ms must be non-negative",
            ));
        }
        Some(_) => {
            return Err(LeafError::invalid_argument(
                ROUTE,
                "timeout_ms must be numerus",
            ));
        }
        None => return Err(LeafError::invalid_argument(ROUTE, "missing timeout_ms")),
    };
    let socket = clone_udp(id, ROUTE)?;
    socket
        .set_read_timeout(duration)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    socket
        .set_write_timeout(duration)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    Ok(Reply::Unit)
}

/// Enable or disable `SO_BROADCAST` on a UDP socket.
pub(super) fn set_broadcast(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:udp_set_broadcast";
    let id = expect_int(ROUTE, args, 0, "id")?;
    let enabled = match args.get(1) {
        Some(Arg::Bool(value)) => *value,
        Some(_) => {
            return Err(LeafError::invalid_argument(
                ROUTE,
                "enabled must be bivalens",
            ));
        }
        None => return Err(LeafError::invalid_argument(ROUTE, "missing enabled")),
    };
    let socket = clone_udp(id, ROUTE)?;
    socket
        .set_broadcast(enabled)
        .map_err(|err| LeafError::from_io(ROUTE, "", &err))?;
    Ok(Reply::Unit)
}
