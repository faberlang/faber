//! Link-local `.local` hostname resolution via `DNSServiceQueryRecord` for `caelum:mdns_host`.

#[cfg(test)]
#[path = "host_test.rs"]
mod tests;

use super::{
    DEFAULT_QUEUE_CAPACITY, DnsSdProvider, DnsServiceErrorType, DnsServiceFlags, DnsServiceRef,
    K_DNS_SERVICE_CLASS_IN, K_DNS_SERVICE_ERR_NO_ERROR, K_DNS_SERVICE_ERR_NO_SUCH_NAME,
    K_DNS_SERVICE_ERR_NO_SUCH_RECORD, K_DNS_SERVICE_FLAGS_ADD, K_DNS_SERVICE_FLAGS_MORE_COMING,
    K_DNS_SERVICE_TYPE_A, K_DNS_SERVICE_TYPE_AAAA, MAX_TIMEOUT_MS, OwnedServiceRef,
    load_system_provider, map_dns_sd_error, run_ffi_callback, validate_interface_index,
    validate_timeout_ms,
};
use crate::error::{LeafError, LeafErrorKind};
use crate::value::{Arg, Reply};
use std::collections::BTreeMap;
use std::ffi::CString;
use std::net::{Ipv4Addr, Ipv6Addr};
use std::os::raw::{c_int, c_short, c_void};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Route served by this module.
pub const ROUTE: &str = "caelum:mdns_host";

/// Maximum byte length of a single DNS label per RFC 1035.
const MAX_DNS_LABEL_LEN: usize = 63;

/// Validated mDNS address record returned by [`resolve_host_with_provider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HostAddressRecord {
    /// Canonical lowercase `<label>.local.` hostname.
    pub host: String,
    /// Concrete interface index supplied for the lookup.
    pub interface_index: u32,
    /// Address family string (`"ipv4"` or `"ipv6"`).
    pub family: &'static str,
    /// Canonical textual IP address (without `%scope_id` suffix).
    pub address: String,
    /// Raw network-order IP bytes (4 bytes for IPv4, 16 bytes for IPv6).
    pub bytes: Vec<u8>,
    /// Resource record TTL in seconds.
    pub ttl: u32,
    /// Interface scope id for link-local `fe80::/10` IPv6 addresses, or `0`.
    pub scope_id: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct HostQueryEvent {
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    rrtype: u16,
    rrclass: u16,
    rdata: Vec<u8>,
    ttl: u32,
}

/// Validate and canonicalize a single-label `.local` hostname to lowercase `<label>.local.`.
///
/// Rejects short aliases without `.local`, multi-label domains, empty/bare `.local`, leading or
/// trailing hyphens, labels exceeding 63 bytes, whitespace, underscores, NUL bytes, and non-ASCII
/// bytes.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] when `raw` is not a valid single-label `.local`
/// hostname.
pub fn validate_local_hostname(route: &'static str, raw: &str) -> Result<String, LeafError> {
    if !raw.is_ascii() {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS hostname must be ASCII",
        ));
    }
    let without_trailing_dot = raw.strip_suffix('.').unwrap_or(raw);
    let Some((label, tld)) = without_trailing_dot.rsplit_once('.') else {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS hostname must end with .local",
        ));
    };
    if !tld.eq_ignore_ascii_case("local") {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS hostname must end with .local",
        ));
    }
    if label.is_empty() || label.len() > MAX_DNS_LABEL_LEN {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS host label must be 1..=63 ASCII bytes",
        ));
    }
    let bytes = label.as_bytes();
    let valid_chars = bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'-');
    let valid_edges = bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes.last().is_some_and(u8::is_ascii_alphanumeric);
    if !valid_chars || !valid_edges {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS host label must contain only ASCII alphanumeric characters and internal hyphens",
        ));
    }
    Ok(format!("{}.local.", label.to_ascii_lowercase()))
}

unsafe extern "C" fn query_record_callback(
    _sd_ref: DnsServiceRef,
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    _fullname: *const std::os::raw::c_char,
    rrtype: u16,
    rrclass: u16,
    rdlen: u16,
    rdata: *const c_void,
    ttl: u32,
    context: *mut c_void,
) {
    // SAFETY: `context` points to a live `CallbackBox<HostQueryEvent>` for the duration of
    // `process_result`, and `rdata` is valid for `rdlen` bytes when `error_code == 0`, non-null,
    // and `rdlen > 0`.
    unsafe {
        run_ffi_callback::<HostQueryEvent, _>(context, |queue| {
            let copied_rdata =
                if error_code == K_DNS_SERVICE_ERR_NO_ERROR && !rdata.is_null() && rdlen > 0 {
                    std::slice::from_raw_parts(rdata.cast::<u8>(), usize::from(rdlen)).to_vec()
                } else {
                    Vec::new()
                };
            queue.push(HostQueryEvent {
                flags,
                interface_index,
                error_code,
                rrtype,
                rrclass,
                rdata: copied_rdata,
                ttl,
            });
        });
    }
}

/// Resolve a `.local` hostname on a single concrete interface via dual `A` + `AAAA`
/// `DNSServiceQueryRecord` queries under one shared deadline using an injected [`DnsSdProvider`].
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] for invalid hostnames, non-positive interface
/// indices, or timeouts exceeding [`MAX_TIMEOUT_MS`]; [`LeafErrorKind::NotFound`] when both
/// families settle with no active addresses; [`LeafErrorKind::TimedOut`] when the shared deadline
/// expires with no active addresses; or a mapped [`LeafError`] on provider/daemon failures.
pub fn resolve_host_with_provider(
    provider: Arc<dyn DnsSdProvider>,
    host: &str,
    interface_index: i64,
    timeout: Duration,
) -> Result<Vec<HostAddressRecord>, LeafError> {
    resolve_host_with_provider_and_drop_hooks(provider, host, interface_index, timeout, None, None)
}

fn resolve_host_with_provider_and_drop_hooks(
    provider: Arc<dyn DnsSdProvider>,
    host: &str,
    interface_index: i64,
    timeout: Duration,
    drop_hook_a: Option<Box<dyn FnOnce() + Send>>,
    drop_hook_aaaa: Option<Box<dyn FnOnce() + Send>>,
) -> Result<Vec<HostAddressRecord>, LeafError> {
    let canonical_host = validate_local_hostname(ROUTE, host)?;
    let requested_iface = validate_interface_index(ROUTE, interface_index)?;
    let max_timeout = Duration::from_millis(u64::try_from(MAX_TIMEOUT_MS).unwrap_or(u64::MAX));
    if timeout > max_timeout {
        return Err(LeafError::invalid_argument(
            ROUTE,
            "timeout_ms exceeds maximum bound",
        ));
    }

    let c_host = CString::new(canonical_host.as_str())
        .map_err(|_| LeafError::invalid_argument(ROUTE, "mDNS hostname contains NUL byte"))?;

    let mut owned_a = OwnedServiceRef::open_with_drop_hook::<HostQueryEvent, _>(
        ROUTE,
        Arc::clone(&provider),
        DEFAULT_QUEUE_CAPACITY,
        drop_hook_a,
        |ctx| {
            provider.query_record(
                ROUTE,
                requested_iface,
                &c_host,
                K_DNS_SERVICE_TYPE_A,
                K_DNS_SERVICE_CLASS_IN,
                query_record_callback,
                ctx,
            )
        },
    )?;

    let mut owned_aaaa = OwnedServiceRef::open_with_drop_hook::<HostQueryEvent, _>(
        ROUTE,
        Arc::clone(&provider),
        DEFAULT_QUEUE_CAPACITY,
        drop_hook_aaaa,
        |ctx| {
            provider.query_record(
                ROUTE,
                requested_iface,
                &c_host,
                K_DNS_SERVICE_TYPE_AAAA,
                K_DNS_SERVICE_CLASS_IN,
                query_record_callback,
                ctx,
            )
        },
    )?;

    poll_dual_queries(
        ROUTE,
        &canonical_host,
        requested_iface,
        timeout,
        &mut owned_a,
        &mut owned_aaaa,
    )
}

#[cfg(unix)]
fn poll_dual_queries(
    route: &'static str,
    canonical_host: &str,
    requested_iface: u32,
    timeout: Duration,
    owned_a: &mut OwnedServiceRef,
    owned_aaaa: &mut OwnedServiceRef,
) -> Result<Vec<HostAddressRecord>, LeafError> {
    let fd_a = owned_a.sock_fd(route)?;
    let fd_aaaa = owned_aaaa.sock_fd(route)?;

    let start = Instant::now();
    let deadline = start.checked_add(timeout).unwrap_or(start);
    let mut active: BTreeMap<(u32, &'static str, Vec<u8>), u32> = BTreeMap::new();
    let mut settled_a = false;
    let mut settled_aaaa = false;
    let mut polled_once = false;

    loop {
        if settled_a && settled_aaaa {
            return finish_settled(route, canonical_host, &active);
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if polled_once && remaining.is_zero() {
            return finish_on_timeout(route, canonical_host, &active);
        }

        let poll_ms: c_int = if remaining.is_zero() {
            0
        } else {
            let millis = remaining.as_nanos().saturating_add(999_999) / 1_000_000;
            i32::try_from(millis.max(1)).unwrap_or(i32::MAX)
        };
        polled_once = true;

        let mut fds = [
            libc::pollfd {
                fd: 0,
                events: 0,
                revents: 0,
            },
            libc::pollfd {
                fd: 0,
                events: 0,
                revents: 0,
            },
        ];
        let mut count = 0usize;
        let idx_a = if settled_a {
            None
        } else {
            let idx = count;
            fds[idx] = libc::pollfd {
                fd: fd_a,
                events: libc::POLLIN,
                revents: 0,
            };
            count += 1;
            Some(idx)
        };
        let idx_aaaa = if settled_aaaa {
            None
        } else {
            let idx = count;
            fds[idx] = libc::pollfd {
                fd: fd_aaaa,
                events: libc::POLLIN,
                revents: 0,
            };
            count += 1;
            Some(idx)
        };

        let nfds = libc::nfds_t::try_from(count).unwrap_or(2);
        // SAFETY: `fds[..count]` holds initialized `pollfd` entries for this synchronous poll call.
        let rc = unsafe { libc::poll(fds.as_mut_ptr(), nfds, poll_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(LeafError::from_io(route, canonical_host, &err));
        }
        if rc == 0 {
            continue;
        }

        if let Some(idx) = idx_a {
            drive_family(
                route,
                requested_iface,
                K_DNS_SERVICE_TYPE_A,
                "ipv4",
                owned_a,
                fds[idx].revents,
                &mut settled_a,
                &mut active,
            )?;
        }
        if let Some(idx) = idx_aaaa {
            drive_family(
                route,
                requested_iface,
                K_DNS_SERVICE_TYPE_AAAA,
                "ipv6",
                owned_aaaa,
                fds[idx].revents,
                &mut settled_aaaa,
                &mut active,
            )?;
        }
    }
}

#[cfg(not(unix))]
fn poll_dual_queries(
    route: &'static str,
    _canonical_host: &str,
    _requested_iface: u32,
    _timeout: Duration,
    _owned_a: &mut OwnedServiceRef,
    _owned_aaaa: &mut OwnedServiceRef,
) -> Result<Vec<HostAddressRecord>, LeafError> {
    Err(LeafError::unavailable(
        route,
        "mDNS host lookup unavailable on this platform",
    ))
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn drive_family(
    route: &'static str,
    requested_iface: u32,
    expected_rrtype: u16,
    family: &'static str,
    owned: &mut OwnedServiceRef,
    revents: c_short,
    settled: &mut bool,
    active: &mut BTreeMap<(u32, &'static str, Vec<u8>), u32>,
) -> Result<(), LeafError> {
    if revents == 0 {
        return Ok(());
    }
    if revents & libc::POLLNVAL != 0 {
        return Err(LeafError::unavailable(route, "mDNS service disconnected"));
    }
    if revents & libc::POLLIN != 0 {
        owned.process_result(route)?;
        while let Some(ready) = owned.pop_ready::<HostQueryEvent>(route) {
            let event = ready?;
            apply_query_event(
                route,
                requested_iface,
                expected_rrtype,
                family,
                event,
                settled,
                active,
            )?;
        }
        if *settled {
            return Ok(());
        }
    }
    if revents & (libc::POLLERR | libc::POLLHUP) != 0 {
        return Err(LeafError::unavailable(route, "mDNS service disconnected"));
    }
    Ok(())
}

fn apply_query_event(
    route: &'static str,
    requested_iface: u32,
    expected_rrtype: u16,
    family: &'static str,
    event: HostQueryEvent,
    settled: &mut bool,
    active: &mut BTreeMap<(u32, &'static str, Vec<u8>), u32>,
) -> Result<(), LeafError> {
    if event.error_code == K_DNS_SERVICE_ERR_NO_SUCH_RECORD
        || event.error_code == K_DNS_SERVICE_ERR_NO_SUCH_NAME
    {
        *settled = true;
        return Ok(());
    }
    if event.error_code != K_DNS_SERVICE_ERR_NO_ERROR {
        return Err(map_dns_sd_error(route, event.error_code));
    }
    let expected_len = if expected_rrtype == K_DNS_SERVICE_TYPE_A {
        4
    } else {
        16
    };
    if event.rrclass != K_DNS_SERVICE_CLASS_IN
        || event.interface_index != requested_iface
        || event.rrtype != expected_rrtype
    {
        return Ok(());
    }
    if event.rdata.len() != expected_len {
        // Bonjour reports negative cache answers as zero-length non-ADD callbacks.
        if event.rdata.is_empty()
            && (event.flags & K_DNS_SERVICE_FLAGS_ADD) == 0
            && (event.flags & K_DNS_SERVICE_FLAGS_MORE_COMING) == 0
        {
            *settled = true;
        }
        return Ok(());
    }
    let key = (event.interface_index, family, event.rdata);
    if event.flags & K_DNS_SERVICE_FLAGS_ADD != 0 {
        active.insert(key, event.ttl);
    } else {
        active.remove(&key);
    }
    if event.flags & K_DNS_SERVICE_FLAGS_MORE_COMING == 0 {
        *settled = true;
    }
    Ok(())
}

fn finish_settled(
    route: &'static str,
    canonical_host: &str,
    active: &BTreeMap<(u32, &'static str, Vec<u8>), u32>,
) -> Result<Vec<HostAddressRecord>, LeafError> {
    if active.is_empty() {
        return Err(LeafError::with_kind_and_path(
            LeafErrorKind::NotFound,
            route,
            canonical_host,
            format!("mDNS host not found: {canonical_host}"),
        ));
    }
    Ok(build_records(canonical_host, active))
}

fn finish_on_timeout(
    route: &'static str,
    canonical_host: &str,
    active: &BTreeMap<(u32, &'static str, Vec<u8>), u32>,
) -> Result<Vec<HostAddressRecord>, LeafError> {
    if active.is_empty() {
        return Err(LeafError::with_kind_and_path(
            LeafErrorKind::TimedOut,
            route,
            canonical_host,
            "mDNS host lookup timed out",
        ));
    }
    Ok(build_records(canonical_host, active))
}

fn build_records(
    canonical_host: &str,
    active: &BTreeMap<(u32, &'static str, Vec<u8>), u32>,
) -> Vec<HostAddressRecord> {
    let mut records = Vec::with_capacity(active.len());
    for ((interface_index, family, bytes), ttl) in active {
        let (address, scope_id) = if let Ok(octets) = <[u8; 4]>::try_from(bytes.as_slice()) {
            (Ipv4Addr::from(octets).to_string(), 0)
        } else if let Ok(octets) = <[u8; 16]>::try_from(bytes.as_slice()) {
            let ip = Ipv6Addr::from(octets);
            let scope = if (ip.segments()[0] & 0xffc0) == 0xfe80 {
                *interface_index
            } else {
                0
            };
            (ip.to_string(), scope)
        } else {
            continue;
        };
        records.push(HostAddressRecord {
            host: canonical_host.to_owned(),
            interface_index: *interface_index,
            family,
            address,
            bytes: bytes.clone(),
            ttl: *ttl,
            scope_id,
        });
    }
    records
}

/// Serve `caelum:mdns_host(host, interface_index, timeout_ms?)`.
///
/// Validates all arguments before touching the system DNS-SD provider so invalid hostnames,
/// non-positive interface indices, and invalid timeouts fail fast with zero library loading.
///
/// # Errors
///
/// Returns [`LeafError`] on argument validation failure, provider unavailability, lookup
/// failure, or timeout.
pub fn resolve_host_route(args: &[Arg]) -> Result<Reply, LeafError> {
    let host_raw = super::super::expect_str(ROUTE, args, 0, "host")?;
    let _canonical = validate_local_hostname(ROUTE, host_raw)?;
    let interface_raw = super::super::expect_int(ROUTE, args, 1, "interface_index")?;
    let _iface = validate_interface_index(ROUTE, interface_raw)?;
    let timeout_raw = match args.get(2) {
        None | Some(Arg::Nil) => 1000,
        Some(Arg::Int(ms)) => *ms,
        Some(_) => {
            return Err(LeafError::invalid_argument(
                ROUTE,
                "timeout_ms must be numerus",
            ));
        }
    };
    let timeout = validate_timeout_ms(ROUTE, timeout_raw)?;
    let provider = load_system_provider(ROUTE)?;
    let records = resolve_host_with_provider(provider, host_raw, interface_raw, timeout)?;
    Ok(records_to_reply(records))
}

fn records_to_reply(records: Vec<HostAddressRecord>) -> Reply {
    let rows = records
        .into_iter()
        .map(|rec| {
            Reply::Map(vec![
                ("host".to_owned(), Reply::Str(rec.host)),
                (
                    "interface_index".to_owned(),
                    Reply::Int(i64::from(rec.interface_index)),
                ),
                ("family".to_owned(), Reply::Str(rec.family.to_owned())),
                ("address".to_owned(), Reply::Str(rec.address)),
                ("bytes".to_owned(), Reply::Bytes(rec.bytes)),
                ("ttl".to_owned(), Reply::Int(i64::from(rec.ttl))),
                ("scope_id".to_owned(), Reply::Int(i64::from(rec.scope_id))),
            ])
        })
        .collect();
    Reply::List(rows)
}
