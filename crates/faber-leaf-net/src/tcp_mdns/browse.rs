//! Passive link-local DNS-SD service browsing and resolution (`DNSServiceBrowse`,
//! `DNSServiceResolve`) for `caelum:mdns_browse`, `caelum:mdns_next`, and `caelum:mdns_resolve`.

#[cfg(test)]
#[path = "browse_test.rs"]
mod tests;

use super::{
    DEFAULT_QUEUE_CAPACITY, DnsSdProvider, DnsServiceErrorType, DnsServiceFlags, DnsServiceRef,
    K_DNS_SERVICE_ERR_NO_ERROR, K_DNS_SERVICE_FLAGS_ADD, MAX_TIMEOUT_MS, OwnedServiceRef,
    close_handle, handle_token, load_system_provider, lock_unpoisoned, map_dns_sd_error,
    open_operation_with_drop_hook, run_ffi_callback, validate_interface_index, validate_timeout_ms,
    wait_next,
};
use crate::error::{LeafError, LeafErrorKind};
use crate::value::{Arg, Reply};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Route opening a link-local DNS-SD service browser handle.
pub const BROWSE_ROUTE: &str = "caelum:mdns_browse";
/// Route waiting for the next coalesced browse event on a browser handle.
pub const NEXT_ROUTE: &str = "caelum:mdns_next";
/// Route resolving a concrete service instance on `.local.`.
pub const RESOLVE_ROUTE: &str = "caelum:mdns_resolve";

/// Fixed link-local domain used for all DNS-SD browse and resolve operations.
pub const FIXED_DOMAIN: &str = "local.";

/// Maximum UTF-8 byte length of an RFC 6763 instance name label.
pub const MAX_INSTANCE_NAME_BYTES: usize = 63;

/// Maximum total wire byte length of an mDNS TXT record payload.
pub const MAX_TXT_RECORD_LEN: usize = 1300;

/// Maximum byte length of a single length-prefixed TXT record entry.
pub const MAX_TXT_ENTRY_LEN: usize = 255;

/// Coalesced service discovery event emitted by [`next_with_timeout`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrowseEvent {
    /// Event kind (`"added"` or `"removed"`).
    pub kind: &'static str,
    /// Concrete interface index on which the instance was observed.
    pub interface_index: u32,
    /// Exact unescaped service instance label.
    pub instance: String,
    /// Canonical lowercase service type (`_<service>._tcp` or `_<service>._udp`).
    pub service_type: String,
    /// Canonical link-local domain (`"local."`).
    pub domain: String,
}

/// Parsed RFC 6763 TXT record entry preserving raw bytes and binary values verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxtEntryRecord {
    /// Key prefix before the first `=`, or the full entry when `=` is absent.
    pub key: String,
    /// Raw binary value bytes after the first `=`, or `None` when `=` is absent.
    pub value: Option<Vec<u8>>,
    /// Whether `=` was present in the entry.
    pub has_value: bool,
    /// Exact raw bytes of this TXT entry (excluding its 1-byte length prefix).
    pub raw: Vec<u8>,
}

/// Resolved DNS-SD service record returned by [`resolve_service_with_provider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedServiceRecord {
    /// Exact unescaped service instance label supplied to resolution.
    pub instance: String,
    /// Canonical lowercase service type (`_<service>._tcp` or `_<service>._udp`).
    pub service_type: String,
    /// Canonical link-local domain (`"local."`).
    pub domain: String,
    /// Concrete interface index on which the service resolved.
    pub interface_index: u32,
    /// Validated canonical `<label>.local.` target hostname.
    pub host: String,
    /// Host-byte-order TCP/UDP service port.
    pub port: u16,
    /// Parsed TXT record entries.
    pub txt: Vec<TxtEntryRecord>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawBrowseEvent {
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    service_name: String,
    regtype: String,
    reply_domain: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawResolveEvent {
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    fullname: String,
    hosttarget: String,
    port: u16,
    txt_bytes: Vec<u8>,
}

struct BrowseFilterState {
    interface_index: u32,
    service_type: String,
    known: HashSet<(u32, String, String, String)>,
}

static BROWSE_STATES: Mutex<Option<HashMap<i64, Arc<Mutex<BrowseFilterState>>>>> = Mutex::new(None);

fn insert_browse_state(id: i64, state: Arc<Mutex<BrowseFilterState>>) {
    let mut guard = lock_unpoisoned(&BROWSE_STATES);
    let map = guard.get_or_insert_with(HashMap::new);
    map.insert(id, state);
}

fn get_browse_state(id: i64) -> Option<Arc<Mutex<BrowseFilterState>>> {
    let guard = lock_unpoisoned(&BROWSE_STATES);
    guard.as_ref().and_then(|map| map.get(&id).cloned())
}

fn remove_browse_state(id: i64) {
    let mut guard = lock_unpoisoned(&BROWSE_STATES);
    if let Some(map) = guard.as_mut() {
        map.remove(&id);
    }
}

/// Validate and normalize an RFC 6763 service type (`_<service>._tcp` or `_<service>._udp`).
///
/// Accepts an optional single trailing `.`, normalizes ASCII letters to lowercase without trailing
/// dot, and rejects host-wide meta-queries (`_services._dns-sd._udp`), subtypes, extra labels,
/// missing leading `_`, invalid transports, non-ASCII, whitespace, consecutive hyphens, and NUL.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] when `raw` is not a valid concrete service type.
pub fn validate_service_type(route: &'static str, raw: &str) -> Result<String, LeafError> {
    if !raw.is_ascii() {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS service type must be ASCII",
        ));
    }
    let stripped = raw.strip_suffix('.').unwrap_or(raw);
    let Some((svc_label, proto_label)) = stripped.split_once('.') else {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS service type must have _<service>._tcp or _<service>._udp form",
        ));
    };
    let normalized_proto = if proto_label.eq_ignore_ascii_case("_tcp") {
        "_tcp"
    } else if proto_label.eq_ignore_ascii_case("_udp") {
        "_udp"
    } else {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS service type transport must be ._tcp or ._udp",
        ));
    };
    let Some(service) = svc_label.strip_prefix('_') else {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS service label must start with _",
        ));
    };
    if service.is_empty() || service.len() > 15 {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS service label must be 1..=15 ASCII bytes",
        ));
    }
    let bytes = service.as_bytes();
    let valid_edges = bytes.first().is_some_and(u8::is_ascii_alphanumeric)
        && bytes.last().is_some_and(u8::is_ascii_alphanumeric);
    let valid_chars = bytes
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'-');
    let has_letter = bytes.iter().any(u8::is_ascii_alphabetic);
    let has_double_hyphen = service.contains("--");
    if !valid_edges || !valid_chars || !has_letter || has_double_hyphen {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS service label must be alphanumeric with single internal hyphens and at least one letter",
        ));
    }
    Ok(format!(
        "_{}.{normalized_proto}",
        service.to_ascii_lowercase()
    ))
}

/// Validate an RFC 6763 Net-Unicode service instance label (`1..=63` UTF-8 bytes, no ASCII control
/// characters), preserving exact casing, spaces, dots, and punctuation.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] when `raw` is empty, exceeds 63 UTF-8 bytes, or
/// contains any ASCII control character (`< 0x20` or `0x7f`).
pub fn validate_instance_name(route: &'static str, raw: &str) -> Result<String, LeafError> {
    if raw.is_empty() || raw.len() > MAX_INSTANCE_NAME_BYTES {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS instance name must be 1..=63 UTF-8 bytes",
        ));
    }
    if raw.bytes().any(|b| b < 0x20 || b == 0x7f) {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS instance name must not contain control characters",
        ));
    }
    Ok(raw.to_owned())
}

/// Strictly parse RFC 6763 length-prefixed TXT wire bytes (`[len: u8][bytes; len]`), bounded at
/// [`MAX_TXT_RECORD_LEN`] total bytes and [`MAX_TXT_ENTRY_LEN`] per entry.
///
/// Empty input (`&[]`) and the RFC 6763 single-zero empty TXT record (`&[0]`) produce an empty
/// vector. Binary values (including non-UTF-8 and NUL bytes) are preserved verbatim.
///
/// # Errors
///
/// Returns [`LeafError`] when `raw` exceeds [`MAX_TXT_RECORD_LEN`] or contains a truncated entry.
pub fn parse_txt_record(route: &'static str, raw: &[u8]) -> Result<Vec<TxtEntryRecord>, LeafError> {
    if raw.len() > MAX_TXT_RECORD_LEN {
        return Err(LeafError::with_kind_and_path(
            LeafErrorKind::Io,
            route,
            "",
            "mDNS TXT record exceeds maximum wire length",
        ));
    }
    if raw.is_empty() || raw == [0] {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    let mut offset = 0usize;
    while offset < raw.len() {
        let entry_len = usize::from(raw[offset]);
        offset += 1;
        if entry_len > MAX_TXT_ENTRY_LEN || offset + entry_len > raw.len() {
            return Err(LeafError::with_kind_and_path(
                LeafErrorKind::Io,
                route,
                "",
                "truncated mDNS TXT entry",
            ));
        }
        let entry_bytes = &raw[offset..offset + entry_len];
        offset += entry_len;
        if entry_bytes.is_empty() {
            continue;
        }
        let (key_bytes, value, has_value) = match entry_bytes.iter().position(|b| *b == b'=') {
            Some(eq_pos) => (
                &entry_bytes[..eq_pos],
                Some(entry_bytes[eq_pos + 1..].to_vec()),
                true,
            ),
            None => (entry_bytes, None, false),
        };
        entries.push(TxtEntryRecord {
            key: String::from_utf8_lossy(key_bytes).into_owned(),
            value,
            has_value,
            raw: entry_bytes.to_vec(),
        });
    }
    Ok(entries)
}

unsafe fn copy_cstr_lossy(ptr: *const c_char) -> String {
    if ptr.is_null() {
        String::new()
    } else {
        // SAFETY: Caller guarantees `ptr` points to a valid NUL-terminated C string during this
        // synchronous callback invocation.
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned()
    }
}

unsafe extern "C" fn browse_callback(
    _sd_ref: DnsServiceRef,
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    service_name: *const c_char,
    regtype: *const c_char,
    reply_domain: *const c_char,
    context: *mut c_void,
) {
    // SAFETY: `context` points to a live `CallbackBox<RawBrowseEvent>` for the duration of
    // `process_result`, and C string pointers are valid when `error_code == 0`.
    unsafe {
        run_ffi_callback::<RawBrowseEvent, _>(context, |queue| {
            let (service_name, regtype, reply_domain) = if error_code == K_DNS_SERVICE_ERR_NO_ERROR
            {
                (
                    copy_cstr_lossy(service_name),
                    copy_cstr_lossy(regtype),
                    copy_cstr_lossy(reply_domain),
                )
            } else {
                (String::new(), String::new(), String::new())
            };
            queue.push(RawBrowseEvent {
                flags,
                interface_index,
                error_code,
                service_name,
                regtype,
                reply_domain,
            });
        });
    }
}

unsafe extern "C" fn resolve_callback(
    _sd_ref: DnsServiceRef,
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    fullname: *const c_char,
    hosttarget: *const c_char,
    port: u16,
    txt_len: u16,
    txt_record: *const u8,
    context: *mut c_void,
) {
    // SAFETY: `context` points to a live `CallbackBox<RawResolveEvent>` for the duration of
    // `process_result`, and string/TXT pointers are valid for `txt_len` bytes when
    // `error_code == 0`.
    unsafe {
        run_ffi_callback::<RawResolveEvent, _>(context, |queue| {
            if error_code != K_DNS_SERVICE_ERR_NO_ERROR {
                queue.push(RawResolveEvent {
                    flags,
                    interface_index,
                    error_code,
                    fullname: String::new(),
                    hosttarget: String::new(),
                    port: 0,
                    txt_bytes: Vec::new(),
                });
                return;
            }
            let fullname = copy_cstr_lossy(fullname);
            let hosttarget = copy_cstr_lossy(hosttarget);
            let txt_bytes = if !txt_record.is_null() && txt_len > 0 {
                std::slice::from_raw_parts(txt_record, usize::from(txt_len)).to_vec()
            } else {
                Vec::new()
            };
            queue.push(RawResolveEvent {
                flags,
                interface_index,
                error_code,
                fullname,
                hosttarget,
                port,
                txt_bytes,
            });
        });
    }
}

/// Open a link-local DNS-SD browser handle on `(service_type, interface_index)` using `provider`.
///
/// Validates all inputs before calling `provider.browse`.
///
/// # Errors
///
/// Returns [`LeafError`] on argument validation failure or provider browse failure.
pub fn browse_with_provider(
    provider: Arc<dyn DnsSdProvider>,
    service_type: &str,
    interface_index: i64,
) -> Result<i64, LeafError> {
    browse_with_provider_and_drop_hook(provider, service_type, interface_index, None)
}

fn browse_with_provider_and_drop_hook(
    provider: Arc<dyn DnsSdProvider>,
    service_type: &str,
    interface_index: i64,
    extra_drop_hook: Option<Box<dyn FnOnce() + Send>>,
) -> Result<i64, LeafError> {
    let normalized_type = validate_service_type(BROWSE_ROUTE, service_type)?;
    let requested_iface = validate_interface_index(BROWSE_ROUTE, interface_index)?;
    let c_regtype = CString::new(normalized_type.as_str())
        .map_err(|_| LeafError::invalid_argument(BROWSE_ROUTE, "service_type contains NUL byte"))?;

    let id_cell = Arc::new(AtomicI64::new(0));
    let id_cell_for_drop = Arc::clone(&id_cell);
    let drop_hook: Box<dyn FnOnce() + Send> = Box::new(move || {
        let id = id_cell_for_drop.load(Ordering::Acquire);
        if id > 0 {
            remove_browse_state(id);
        }
        if let Some(extra) = extra_drop_hook {
            extra();
        }
    });

    let id = open_operation_with_drop_hook::<RawBrowseEvent, _>(
        BROWSE_ROUTE,
        Arc::clone(&provider),
        DEFAULT_QUEUE_CAPACITY,
        Some(drop_hook),
        |ctx| {
            provider.browse(
                BROWSE_ROUTE,
                requested_iface,
                &c_regtype,
                c"local.",
                browse_callback,
                ctx,
            )
        },
    )?;

    let filter = Arc::new(Mutex::new(BrowseFilterState {
        interface_index: requested_iface,
        service_type: normalized_type,
        known: HashSet::new(),
    }));
    insert_browse_state(id, filter);
    id_cell.store(id, Ordering::Release);
    if !handle_token(id).is_some_and(|token| token.is_alive()) {
        remove_browse_state(id);
        return Err(LeafError::closed(BROWSE_ROUTE, "mDNS handle closed"));
    }
    Ok(id)
}

fn is_local_domain(domain: &str) -> bool {
    let stripped = domain.strip_suffix('.').unwrap_or(domain);
    stripped.eq_ignore_ascii_case("local")
}

/// Wait up to `timeout` for the next coalesced [`BrowseEvent`] on browser handle `id`.
///
/// Ignores foreign-interface and non-`local.` events, coalesces duplicate additions and unknown
/// removals per `(interface_index, instance_lower, service_type, domain)`, and closes the handle
/// on callback errors.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] when `timeout` exceeds [`MAX_TIMEOUT_MS`] or `id`
/// belongs to another mDNS operation kind; [`LeafErrorKind::Closed`] if closed or reset;
/// [`LeafErrorKind::TimedOut`] on deadline expiration; [`LeafErrorKind::Unavailable`] on daemon
/// disconnect; or a mapped DNS-SD error.
pub fn next_with_timeout(id: i64, timeout: Duration) -> Result<BrowseEvent, LeafError> {
    let max_timeout = Duration::from_millis(u64::try_from(MAX_TIMEOUT_MS).unwrap_or(u64::MAX));
    if timeout > max_timeout {
        return Err(LeafError::invalid_argument(
            NEXT_ROUTE,
            "timeout_ms exceeds maximum bound",
        ));
    }
    let Some(state) = get_browse_state(id) else {
        return match wait_next::<RawBrowseEvent>(NEXT_ROUTE, id, timeout) {
            Err(err) => Err(err),
            Ok(_) => Err(LeafError::closed(NEXT_ROUTE, "mDNS handle closed")),
        };
    };

    let start = Instant::now();
    let deadline = start.checked_add(timeout).unwrap_or(start);
    let mut zero_rem_spins = 0usize;

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            zero_rem_spins += 1;
            if zero_rem_spins > DEFAULT_QUEUE_CAPACITY + 1 {
                return Err(LeafError::with_kind_and_path(
                    LeafErrorKind::TimedOut,
                    NEXT_ROUTE,
                    "",
                    "mDNS browse wait timed out",
                ));
            }
        }
        let raw_event = wait_next::<RawBrowseEvent>(NEXT_ROUTE, id, remaining)?;
        if raw_event.error_code != K_DNS_SERVICE_ERR_NO_ERROR {
            close_handle(id);
            return Err(map_dns_sd_error(NEXT_ROUTE, raw_event.error_code));
        }
        if !is_local_domain(&raw_event.reply_domain) {
            continue;
        }
        if raw_event.service_name.is_empty()
            || validate_instance_name(NEXT_ROUTE, &raw_event.service_name).is_err()
        {
            continue;
        }

        let maybe_event = {
            let mut guard = lock_unpoisoned(&state);
            if raw_event.interface_index != guard.interface_index {
                None
            } else if !raw_event.regtype.is_empty()
                && validate_service_type(NEXT_ROUTE, &raw_event.regtype)
                    .is_ok_and(|norm| norm != guard.service_type)
            {
                None
            } else {
                let is_add = (raw_event.flags & K_DNS_SERVICE_FLAGS_ADD) != 0;
                let service_type = guard.service_type.clone();
                let iface = guard.interface_index;
                let key = (
                    iface,
                    raw_event.service_name.to_ascii_lowercase(),
                    service_type.clone(),
                    FIXED_DOMAIN.to_owned(),
                );
                if is_add {
                    if guard.known.insert(key) {
                        Some(BrowseEvent {
                            kind: "added",
                            interface_index: iface,
                            instance: raw_event.service_name,
                            service_type,
                            domain: FIXED_DOMAIN.to_owned(),
                        })
                    } else {
                        None
                    }
                } else if guard.known.remove(&key) {
                    Some(BrowseEvent {
                        kind: "removed",
                        interface_index: iface,
                        instance: raw_event.service_name,
                        service_type,
                        domain: FIXED_DOMAIN.to_owned(),
                    })
                } else {
                    None
                }
            }
        };

        if let Some(event) = maybe_event {
            return Ok(event);
        }
    }
}

/// Resolve a link-local DNS-SD service instance on `(instance, service_type, interface_index)`
/// using `provider` under one bounded monotonic deadline.
///
/// Validates all arguments before calling `provider.resolve`, preserves the exact unescaped
/// `instance` label, converts network-order `port` via `u16::from_be`, validates `hosttarget` is
/// a single-label `.local.` host, and parses TXT bytes strictly.
///
/// # Errors
///
/// Returns [`LeafError`] on argument validation failure, invalid/non-`.local` target host,
/// malformed/oversized TXT bytes, provider error, disconnect, or timeout.
pub fn resolve_service_with_provider(
    provider: Arc<dyn DnsSdProvider>,
    instance: &str,
    service_type: &str,
    interface_index: i64,
    timeout: Duration,
) -> Result<ResolvedServiceRecord, LeafError> {
    resolve_service_with_provider_and_drop_hook(
        provider,
        instance,
        service_type,
        interface_index,
        timeout,
        None,
    )
}

fn resolve_service_with_provider_and_drop_hook(
    provider: Arc<dyn DnsSdProvider>,
    instance: &str,
    service_type: &str,
    interface_index: i64,
    timeout: Duration,
    drop_hook: Option<Box<dyn FnOnce() + Send>>,
) -> Result<ResolvedServiceRecord, LeafError> {
    let validated_instance = validate_instance_name(RESOLVE_ROUTE, instance)?;
    let normalized_service_type = validate_service_type(RESOLVE_ROUTE, service_type)?;
    let requested_iface = validate_interface_index(RESOLVE_ROUTE, interface_index)?;
    let max_timeout = Duration::from_millis(u64::try_from(MAX_TIMEOUT_MS).unwrap_or(u64::MAX));
    if timeout > max_timeout {
        return Err(LeafError::invalid_argument(
            RESOLVE_ROUTE,
            "timeout_ms exceeds maximum bound",
        ));
    }

    let c_instance = CString::new(validated_instance.as_str())
        .map_err(|_| LeafError::invalid_argument(RESOLVE_ROUTE, "instance contains NUL byte"))?;
    let c_regtype = CString::new(normalized_service_type.as_str()).map_err(|_| {
        LeafError::invalid_argument(RESOLVE_ROUTE, "service_type contains NUL byte")
    })?;

    let mut owned = OwnedServiceRef::open_with_drop_hook::<RawResolveEvent, _>(
        RESOLVE_ROUTE,
        Arc::clone(&provider),
        DEFAULT_QUEUE_CAPACITY,
        drop_hook,
        |ctx| {
            provider.resolve(
                RESOLVE_ROUTE,
                requested_iface,
                &c_instance,
                &c_regtype,
                c"local.",
                resolve_callback,
                ctx,
            )
        },
    )?;

    poll_resolve(
        RESOLVE_ROUTE,
        &validated_instance,
        &normalized_service_type,
        requested_iface,
        timeout,
        &mut owned,
    )
}

#[cfg(unix)]
fn poll_resolve(
    route: &'static str,
    validated_instance: &str,
    normalized_service_type: &str,
    requested_iface: u32,
    timeout: Duration,
    owned: &mut OwnedServiceRef,
) -> Result<ResolvedServiceRecord, LeafError> {
    let sock_fd = owned.sock_fd(route)?;
    let start = Instant::now();
    let deadline = start.checked_add(timeout).unwrap_or(start);
    let mut polled_once = false;

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if polled_once && remaining.is_zero() {
            return Err(LeafError::with_kind_and_path(
                LeafErrorKind::TimedOut,
                route,
                validated_instance,
                "mDNS service resolve timed out",
            ));
        }
        let poll_ms: c_int = if remaining.is_zero() {
            0
        } else {
            let millis = remaining.as_nanos().saturating_add(999_999) / 1_000_000;
            i32::try_from(millis.max(1)).unwrap_or(i32::MAX)
        };
        polled_once = true;

        let mut pfd = [libc::pollfd {
            fd: sock_fd,
            events: libc::POLLIN,
            revents: 0,
        }];
        // SAFETY: `pfd` holds 1 initialized `pollfd` entry for this synchronous `poll` call.
        let rc = unsafe { libc::poll(pfd.as_mut_ptr(), 1, poll_ms) };
        if rc < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(LeafError::from_io(route, validated_instance, &err));
        }
        if rc == 0 {
            continue;
        }
        let revents = pfd[0].revents;
        if revents & libc::POLLNVAL != 0 {
            return Err(LeafError::unavailable(route, "mDNS service disconnected"));
        }
        if revents & libc::POLLIN != 0 {
            owned.process_result(route)?;
            while let Some(ready) = owned.pop_ready::<RawResolveEvent>(route) {
                let event = ready?;
                if event.error_code != K_DNS_SERVICE_ERR_NO_ERROR {
                    return Err(map_dns_sd_error(route, event.error_code));
                }
                if event.interface_index != requested_iface {
                    continue;
                }
                let _unused_flags = event.flags;
                let _unused_fullname = &event.fullname;
                let canonical_host =
                    super::host::validate_local_hostname(route, &event.hosttarget)?;
                let txt = parse_txt_record(route, &event.txt_bytes)?;
                return Ok(ResolvedServiceRecord {
                    instance: validated_instance.to_owned(),
                    service_type: normalized_service_type.to_owned(),
                    domain: FIXED_DOMAIN.to_owned(),
                    interface_index: requested_iface,
                    host: canonical_host,
                    port: u16::from_be(event.port),
                    txt,
                });
            }
        }
        if revents & (libc::POLLERR | libc::POLLHUP) != 0 {
            return Err(LeafError::unavailable(route, "mDNS service disconnected"));
        }
    }
}

#[cfg(not(unix))]
fn poll_resolve(
    route: &'static str,
    _validated_instance: &str,
    _normalized_service_type: &str,
    _requested_iface: u32,
    _timeout: Duration,
    _owned: &mut OwnedServiceRef,
) -> Result<ResolvedServiceRecord, LeafError> {
    Err(LeafError::unavailable(
        route,
        "mDNS service resolve unavailable on this platform",
    ))
}

fn optional_timeout_ms(route: &'static str, args: &[Arg], index: usize) -> Result<i64, LeafError> {
    match args.get(index) {
        None | Some(Arg::Nil) => Ok(1000),
        Some(Arg::Int(ms)) => Ok(*ms),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            "timeout_ms must be numerus",
        )),
    }
}

/// Serve `caelum:mdns_browse(service_type, interface_index)`.
///
/// Validates all arguments before touching the system DNS-SD provider.
///
/// # Errors
///
/// Returns [`LeafError`] on validation failure, provider unavailability, or browse setup error.
pub fn browse_route(args: &[Arg]) -> Result<Reply, LeafError> {
    let service_raw = super::super::expect_str(BROWSE_ROUTE, args, 0, "service_type")?;
    let _canonical = validate_service_type(BROWSE_ROUTE, service_raw)?;
    let interface_raw = super::super::expect_int(BROWSE_ROUTE, args, 1, "interface_index")?;
    let _iface = validate_interface_index(BROWSE_ROUTE, interface_raw)?;
    let provider = load_system_provider(BROWSE_ROUTE)?;
    let id = browse_with_provider(provider, service_raw, interface_raw)?;
    Ok(Reply::Int(id))
}

/// Serve `caelum:mdns_next(handle_id, timeout_ms?)`.
///
/// # Errors
///
/// Returns [`LeafError`] on invalid arguments, closed handle, timeout, disconnect, or daemon error.
pub fn next_route(args: &[Arg]) -> Result<Reply, LeafError> {
    let id = super::super::expect_int(NEXT_ROUTE, args, 0, "id")?;
    let timeout_raw = optional_timeout_ms(NEXT_ROUTE, args, 1)?;
    let timeout = validate_timeout_ms(NEXT_ROUTE, timeout_raw)?;
    let event = next_with_timeout(id, timeout)?;
    Ok(browse_event_to_reply(event))
}

/// Serve `caelum:mdns_resolve(instance, service_type, interface_index, timeout_ms?)`.
///
/// Validates all arguments before touching the system DNS-SD provider.
///
/// # Errors
///
/// Returns [`LeafError`] on validation failure, provider unavailability, invalid/non-`.local`
/// target, malformed TXT bytes, daemon error, or timeout.
pub fn resolve_service_route(args: &[Arg]) -> Result<Reply, LeafError> {
    let instance_raw = super::super::expect_str(RESOLVE_ROUTE, args, 0, "instance")?;
    let _valid_instance = validate_instance_name(RESOLVE_ROUTE, instance_raw)?;
    let service_raw = super::super::expect_str(RESOLVE_ROUTE, args, 1, "service_type")?;
    let _valid_service = validate_service_type(RESOLVE_ROUTE, service_raw)?;
    let interface_raw = super::super::expect_int(RESOLVE_ROUTE, args, 2, "interface_index")?;
    let _valid_iface = validate_interface_index(RESOLVE_ROUTE, interface_raw)?;
    let timeout_raw = optional_timeout_ms(RESOLVE_ROUTE, args, 3)?;
    let timeout = validate_timeout_ms(RESOLVE_ROUTE, timeout_raw)?;
    let provider = load_system_provider(RESOLVE_ROUTE)?;
    let record =
        resolve_service_with_provider(provider, instance_raw, service_raw, interface_raw, timeout)?;
    Ok(resolved_service_to_reply(record))
}

pub(crate) fn browse_event_to_reply(event: BrowseEvent) -> Reply {
    Reply::Map(vec![
        ("kind".to_owned(), Reply::Str(event.kind.to_owned())),
        (
            "interface_index".to_owned(),
            Reply::Int(i64::from(event.interface_index)),
        ),
        ("instance".to_owned(), Reply::Str(event.instance)),
        ("service_type".to_owned(), Reply::Str(event.service_type)),
        ("domain".to_owned(), Reply::Str(event.domain)),
    ])
}

pub(crate) fn resolved_service_to_reply(record: ResolvedServiceRecord) -> Reply {
    let txt_replies = record
        .txt
        .into_iter()
        .map(|entry| {
            Reply::Map(vec![
                ("key".to_owned(), Reply::Str(entry.key)),
                (
                    "value".to_owned(),
                    Reply::Bytes(entry.value.unwrap_or_default()),
                ),
                ("has_value".to_owned(), Reply::Bool(entry.has_value)),
                ("raw".to_owned(), Reply::Bytes(entry.raw)),
            ])
        })
        .collect();
    Reply::Map(vec![
        ("instance".to_owned(), Reply::Str(record.instance)),
        ("service_type".to_owned(), Reply::Str(record.service_type)),
        ("domain".to_owned(), Reply::Str(record.domain)),
        (
            "interface_index".to_owned(),
            Reply::Int(i64::from(record.interface_index)),
        ),
        ("host".to_owned(), Reply::Str(record.host)),
        ("port".to_owned(), Reply::Int(i64::from(record.port))),
        ("txt".to_owned(), Reply::List(txt_replies)),
    ])
}
