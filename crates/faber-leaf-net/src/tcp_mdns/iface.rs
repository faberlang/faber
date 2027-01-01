//! Narrow `getifaddrs` listener-reachability check for `caelum:mdns_check_listener`.
//!
//! Validates that a network mesh listener address (`tcp://`, `tls://`, `ws://`, `wss://`) with
//! a literal IP and non-zero port is reachable on a selected active, non-loopback network
//! interface without loading DNS-SD or triggering any mDNS provider work.

#[cfg(test)]
#[path = "iface_test.rs"]
mod tests;

use super::validate_interface_index;
use crate::error::LeafError;
use crate::value::{Arg, Reply};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};

/// Route validating that a mesh listener address is reachable on a selected interface index.
pub const CHECK_LISTENER_ROUTE: &str = "caelum:mdns_check_listener";

/// Snapshot of one host interface address entry collected from `getifaddrs` or injected in tests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InterfaceAddress {
    /// Positive OS interface index (`if_nametoindex`).
    pub interface_index: u32,
    /// Whether `IFF_UP` is set on the interface.
    pub is_up: bool,
    /// Whether `IFF_LOOPBACK` is set on the interface.
    pub is_loopback: bool,
    /// Assigned IPv4 or IPv6 address on that interface.
    pub ip: IpAddr,
}

fn is_loopback_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => {
            if v6.is_loopback() {
                return true;
            }
            let seg = v6.segments();
            seg[0..5] == [0, 0, 0, 0, 0] && seg[5] == 0xffff && (seg[6] >> 8) == 127
        }
    }
}

fn parse_port(route: &'static str, raw: &str) -> Result<u16, LeafError> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return Err(LeafError::invalid_argument(
            route,
            "listener port must be in 1..=65535",
        ));
    }
    let port = raw
        .parse::<u16>()
        .map_err(|_| LeafError::invalid_argument(route, "listener port out of range"))?;
    if port == 0 {
        return Err(LeafError::invalid_argument(
            route,
            "listener port must be in 1..=65535",
        ));
    }
    Ok(port)
}

/// Strictly parse a network mesh listener address (`tcp://`, `tls://`, `ws://`, `wss://`)
/// requiring a literal IP (IPv4 or bracketed IPv6), a non-zero port, and a non-loopback IP.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`](crate::LeafErrorKind::InvalidArgument) on empty,
/// non-network (`unix://`, bare path, unknown scheme), DNS hostname, loopback, or invalid port
/// inputs.
pub fn parse_listener_addr(route: &'static str, addr: &str) -> Result<(IpAddr, u16), LeafError> {
    if addr.is_empty() || addr.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(LeafError::invalid_argument(
            route,
            "listener address must be non-empty without whitespace or control characters",
        ));
    }

    let authority = if let Some(rest) = addr
        .strip_prefix("tcp://")
        .or_else(|| addr.strip_prefix("tls://"))
    {
        if rest.contains(['/', '?', '#', '@']) {
            return Err(LeafError::invalid_argument(
                route,
                "invalid tcp:// or tls:// listener authority",
            ));
        }
        rest
    } else if let Some(rest) = addr
        .strip_prefix("ws://")
        .or_else(|| addr.strip_prefix("wss://"))
    {
        if rest.contains('#') {
            return Err(LeafError::invalid_argument(
                route,
                "ws:// or wss:// listener address must not contain fragment",
            ));
        }
        let authority = match rest.find(['/', '?']) {
            Some(idx) => &rest[..idx],
            None => rest,
        };
        if authority.contains('@') {
            return Err(LeafError::invalid_argument(
                route,
                "invalid ws:// or wss:// listener authority",
            ));
        }
        authority
    } else {
        return Err(LeafError::invalid_argument(
            route,
            "listener address must use tcp://, tls://, ws://, or wss://",
        ));
    };

    if authority.is_empty() {
        return Err(LeafError::invalid_argument(
            route,
            "missing listener host and port",
        ));
    }

    let (ip, port) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some((host, port_str)) = after_open.split_once("]:") else {
            return Err(LeafError::invalid_argument(
                route,
                "expected [ipv6]:port listener address",
            ));
        };
        let v6 = host.parse::<Ipv6Addr>().map_err(|_| {
            LeafError::invalid_argument(route, "listener host must be a literal IPv6 address")
        })?;
        let port = parse_port(route, port_str)?;
        (IpAddr::V6(v6), port)
    } else {
        let Some((host, port_str)) = authority.rsplit_once(':') else {
            return Err(LeafError::invalid_argument(
                route,
                "listener address must include literal host:port",
            ));
        };
        if host.contains(':') {
            return Err(LeafError::invalid_argument(
                route,
                "IPv6 listener host must be bracketed",
            ));
        }
        let v4 = host.parse::<Ipv4Addr>().map_err(|_| {
            LeafError::invalid_argument(route, "listener host must be a literal IP address")
        })?;
        let port = parse_port(route, port_str)?;
        (IpAddr::V4(v4), port)
    };

    if is_loopback_ip(ip) {
        return Err(LeafError::invalid_argument(
            route,
            "loopback listener address cannot be exported to mDNS",
        ));
    }

    Ok((ip, port))
}

/// Validate `(addr, interface_index)` against an explicit slice of [`InterfaceAddress`] records.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`](crate::LeafErrorKind::InvalidArgument) when `addr`
/// is invalid, `interface_index` is invalid, or the selected interface has no matching active
/// non-loopback address of the required family.
pub fn check_listener_against_addrs(
    route: &'static str,
    addr: &str,
    interface_index: i64,
    addrs: &[InterfaceAddress],
) -> Result<u16, LeafError> {
    let (listener_ip, port) = parse_listener_addr(route, addr)?;
    let requested_iface = validate_interface_index(route, interface_index)?;

    let mut eligible = addrs.iter().filter(|entry| {
        entry.interface_index == requested_iface
            && entry.is_up
            && !entry.is_loopback
            && !is_loopback_ip(entry.ip)
    });

    let matched = if listener_ip.is_unspecified() {
        match listener_ip {
            IpAddr::V4(_) => eligible.any(|entry| matches!(entry.ip, IpAddr::V4(_))),
            IpAddr::V6(_) => eligible.any(|entry| matches!(entry.ip, IpAddr::V6(_))),
        }
    } else {
        eligible.any(|entry| entry.ip == listener_ip)
    };

    if matched {
        Ok(port)
    } else {
        Err(LeafError::invalid_argument(
            route,
            "listener address is not reachable on selected interface",
        ))
    }
}

#[cfg(unix)]
struct IfAddrsGuard(*mut libc::ifaddrs);

#[cfg(unix)]
impl Drop for IfAddrsGuard {
    fn drop(&mut self) {
        if !self.0.is_null() {
            // SAFETY: `self.0` was populated by a successful `libc::getifaddrs` call and is
            // freed exactly once when the guard drops.
            unsafe {
                libc::freeifaddrs(self.0);
            }
        }
    }
}

#[cfg(unix)]
fn flag_is_set(flags: libc::c_uint, flag: libc::c_int) -> bool {
    u32::try_from(flag).is_ok_and(|bit| (flags & bit) != 0)
}

#[cfg(unix)]
fn collect_system_interface_addrs(route: &'static str) -> Result<Vec<InterfaceAddress>, LeafError> {
    let mut head: *mut libc::ifaddrs = std::ptr::null_mut();
    // SAFETY: `head` is a valid out-pointer for `getifaddrs`.
    if unsafe { libc::getifaddrs(&raw mut head) } != 0 {
        let err = std::io::Error::last_os_error();
        return Err(LeafError::from_io(route, "", &err));
    }
    let _guard = IfAddrsGuard(head);

    let mut out = Vec::new();
    let mut cur = head;
    while !cur.is_null() {
        // SAFETY: `cur` is a non-null node in the `getifaddrs` linked list kept alive by `_guard`.
        let ifa = unsafe { &*cur };
        cur = ifa.ifa_next;

        if ifa.ifa_name.is_null() || ifa.ifa_addr.is_null() {
            continue;
        }
        // SAFETY: `ifa.ifa_name` is a NUL-terminated C string supplied by `getifaddrs`.
        let interface_index = unsafe { libc::if_nametoindex(ifa.ifa_name) };
        if interface_index == 0 {
            continue;
        }

        // SAFETY: `ifa.ifa_addr` is non-null and points to a `sockaddr` header.
        let family = i32::from(unsafe { (*ifa.ifa_addr).sa_family });
        let ip = if family == libc::AF_INET {
            // SAFETY: `sa_family == AF_INET` guarantees `ifa.ifa_addr` is a `sockaddr_in`.
            let sin = unsafe { &*ifa.ifa_addr.cast::<libc::sockaddr_in>() };
            IpAddr::V4(Ipv4Addr::from(sin.sin_addr.s_addr.to_ne_bytes()))
        } else if family == libc::AF_INET6 {
            // SAFETY: `sa_family == AF_INET6` guarantees `ifa.ifa_addr` is a `sockaddr_in6`.
            let sin6 = unsafe { &*ifa.ifa_addr.cast::<libc::sockaddr_in6>() };
            IpAddr::V6(Ipv6Addr::from(sin6.sin6_addr.s6_addr))
        } else {
            continue;
        };

        out.push(InterfaceAddress {
            interface_index,
            is_up: flag_is_set(ifa.ifa_flags, libc::IFF_UP),
            is_loopback: flag_is_set(ifa.ifa_flags, libc::IFF_LOOPBACK),
            ip,
        });
    }
    Ok(out)
}

#[cfg(not(unix))]
fn collect_system_interface_addrs(route: &'static str) -> Result<Vec<InterfaceAddress>, LeafError> {
    Err(LeafError::unavailable(
        route,
        "interface enumeration unavailable on this platform",
    ))
}

/// Serve `caelum:mdns_check_listener(addr, interface_index)` without loading DNS-SD.
///
/// # Errors
///
/// Returns [`LeafError`] when arguments are invalid, the listener is loopback/Unix/unresolved,
/// the selected interface lacks a matching active non-loopback address, or interface enumeration
/// is unavailable.
pub fn check_listener_route(args: &[Arg]) -> Result<Reply, LeafError> {
    let addr = super::super::expect_str(CHECK_LISTENER_ROUTE, args, 0, "addr")?;
    let interface_raw = super::super::expect_int(CHECK_LISTENER_ROUTE, args, 1, "interface_index")?;
    let _parsed = parse_listener_addr(CHECK_LISTENER_ROUTE, addr)?;
    let _iface = validate_interface_index(CHECK_LISTENER_ROUTE, interface_raw)?;
    let addrs = collect_system_interface_addrs(CHECK_LISTENER_ROUTE)?;
    let port = check_listener_against_addrs(CHECK_LISTENER_ROUTE, addr, interface_raw, &addrs)?;
    Ok(Reply::Int(i64::from(port)))
}
