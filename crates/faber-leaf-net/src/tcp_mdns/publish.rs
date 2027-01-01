//! Explicit link-local DNS-SD service publication and withdrawal (`DNSServiceRegister` with
//! `kDNSServiceFlagsNoAutoRename`) for `caelum:mdns_publish` and shared `caelum:mdns_close`.

#[cfg(test)]
#[path = "publish_test.rs"]
mod tests;

use super::browse::{
    FIXED_DOMAIN, MAX_TXT_ENTRY_LEN, MAX_TXT_RECORD_LEN, validate_instance_name,
    validate_service_type,
};
use super::{
    DEFAULT_QUEUE_CAPACITY, DnsSdProvider, DnsServiceErrorType, DnsServiceFlags, DnsServiceRef,
    K_DNS_SERVICE_ERR_NO_ERROR, K_DNS_SERVICE_FLAGS_NO_AUTO_RENAME, MAX_TIMEOUT_MS, close_handle,
    load_system_provider, map_dns_sd_error, open_operation_with_drop_hook, run_ffi_callback,
    validate_interface_index, validate_timeout_ms, wait_next,
};
use crate::error::{LeafError, LeafErrorKind};
use crate::value::{Arg, Reply};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::sync::Arc;
use std::time::Duration;

/// Route registering a concrete service instance on `.local.`.
pub const PUBLISH_ROUTE: &str = "caelum:mdns_publish";

/// Default registration confirmation timeout when omitted or `Nil`.
pub const DEFAULT_PUBLISH_TIMEOUT_MS: i64 = 5000;

/// Caller-supplied RFC 6763 TXT record entry for service publication.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxtInput {
    /// Non-empty printable US-ASCII key without `'='`.
    pub key: String,
    /// Raw binary value bytes when `has_value` is true, or `None` for a valueless flag key.
    pub value: Option<Vec<u8>>,
}

/// Active link-local service publication returned by [`publish_with_provider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PublishedService {
    /// Shared mDNS handle id kept open until `caelum:mdns_close` or `tcp::reset_handles`.
    pub id: i64,
    /// Confirmed unescaped service instance label.
    pub instance: String,
    /// Canonical lowercase service type (`_<service>._tcp` or `_<service>._udp`).
    pub service_type: String,
    /// Canonical link-local domain (`"local."`).
    pub domain: String,
    /// Concrete interface index on which the service was published.
    pub interface_index: u32,
    /// Host-byte-order TCP/UDP service port.
    pub port: u16,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RawRegisterEvent {
    error_code: DnsServiceErrorType,
    name: String,
    domain: String,
}

fn is_local_domain(domain: &str) -> bool {
    let stripped = domain.strip_suffix('.').unwrap_or(domain);
    stripped.eq_ignore_ascii_case("local")
}

fn validate_port(route: &'static str, port: i64) -> Result<u16, LeafError> {
    if !(1..=65_535).contains(&port) {
        return Err(LeafError::invalid_argument(
            route,
            "port must be in 1..=65535",
        ));
    }
    u16::try_from(port).map_err(|_| LeafError::invalid_argument(route, "port out of range"))
}

fn validate_txt_key(route: &'static str, key: &str) -> Result<(), LeafError> {
    if key.is_empty() {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS TXT key must not be empty",
        ));
    }
    if !key.bytes().all(|b| (0x20..=0x7E).contains(&b) && b != b'=') {
        return Err(LeafError::invalid_argument(
            route,
            "mDNS TXT key must be printable US-ASCII without '='",
        ));
    }
    Ok(())
}

/// Validate and encode RFC 6763 length-prefixed TXT entries into wire bytes.
///
/// Validates every key (non-empty printable US-ASCII `0x20..=0x7E` without `'='`) and every entry
/// length (`<= 255` bytes), coalesces duplicate keys case-insensitively while preserving first-seen
/// key order and replacing the earlier entry with the latest normalized entry, and enforces the
/// aggregate wire limit (`<= 1300` bytes). Empty input encodes to an empty vector.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] on invalid keys or length violations.
pub fn encode_txt_entries(route: &'static str, entries: &[TxtInput]) -> Result<Vec<u8>, LeafError> {
    if entries.is_empty() {
        return Ok(Vec::new());
    }
    let mut seen: HashMap<String, usize> = HashMap::with_capacity(entries.len());
    let mut coalesced: Vec<TxtInput> = Vec::with_capacity(entries.len());

    for entry in entries {
        validate_txt_key(route, &entry.key)?;
        let entry_len = entry.key.len().saturating_add(
            entry
                .value
                .as_ref()
                .map_or(0, |v| v.len().saturating_add(1)),
        );
        if entry_len > MAX_TXT_ENTRY_LEN {
            return Err(LeafError::invalid_argument(
                route,
                "mDNS TXT entry exceeds 255 bytes",
            ));
        }
        let lower = entry.key.to_ascii_lowercase();
        let normalized_entry = TxtInput {
            key: entry.key.clone(),
            value: entry.value.clone(),
        };
        if let Some(&idx) = seen.get(&lower) {
            coalesced[idx] = normalized_entry;
        } else {
            seen.insert(lower, coalesced.len());
            coalesced.push(normalized_entry);
        }
    }

    let mut wire = Vec::new();
    for entry in &coalesced {
        let entry_len = entry.key.len() + entry.value.as_ref().map_or(0, |v| 1 + v.len());
        let len_byte = u8::try_from(entry_len)
            .map_err(|_| LeafError::invalid_argument(route, "mDNS TXT entry exceeds 255 bytes"))?;
        if wire.len().saturating_add(1).saturating_add(entry_len) > MAX_TXT_RECORD_LEN {
            return Err(LeafError::invalid_argument(
                route,
                "mDNS TXT record exceeds 1300 bytes",
            ));
        }
        wire.push(len_byte);
        wire.extend_from_slice(entry.key.as_bytes());
        if let Some(val) = &entry.value {
            wire.push(b'=');
            wire.extend_from_slice(val);
        }
    }
    Ok(wire)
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

unsafe extern "C" fn register_callback(
    _sd_ref: DnsServiceRef,
    _flags: DnsServiceFlags,
    error_code: DnsServiceErrorType,
    name: *const c_char,
    _regtype: *const c_char,
    domain: *const c_char,
    context: *mut c_void,
) {
    // SAFETY: `context` points to a live `CallbackBox<RawRegisterEvent>` for the duration of
    // `process_result`, and C string pointers are valid when `error_code == 0`.
    unsafe {
        run_ffi_callback::<RawRegisterEvent, _>(context, |queue| {
            let (name, domain) = if error_code == K_DNS_SERVICE_ERR_NO_ERROR {
                (copy_cstr_lossy(name), copy_cstr_lossy(domain))
            } else {
                (String::new(), String::new())
            };
            queue.push(RawRegisterEvent {
                error_code,
                name,
                domain,
            });
        });
    }
}

/// Publish a link-local DNS-SD service on `(instance, service_type, interface_index, port)`
/// using `provider` with `kDNSServiceFlagsNoAutoRename`.
///
/// Validates all inputs before calling `provider.register`. Keeps the registration handle open in
/// the shared mDNS registry on success until `caelum:mdns_close` or `tcp::reset_handles`;
/// guarantees single deallocation on any collision, error, disconnect, or timeout.
///
/// # Errors
///
/// Returns [`LeafError`] on argument validation failure, name collision (`AlreadyExists`),
/// provider unavailability/error, disconnect, or timeout.
pub fn publish_with_provider(
    provider: Arc<dyn DnsSdProvider>,
    instance: &str,
    service_type: &str,
    interface_index: i64,
    port: u16,
    txt: &[TxtInput],
    timeout: Duration,
) -> Result<PublishedService, LeafError> {
    publish_with_provider_and_drop_hook(
        provider,
        instance,
        service_type,
        interface_index,
        port,
        txt,
        timeout,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn publish_with_provider_and_drop_hook(
    provider: Arc<dyn DnsSdProvider>,
    instance: &str,
    service_type: &str,
    interface_index: i64,
    port: u16,
    txt: &[TxtInput],
    timeout: Duration,
    drop_hook: Option<Box<dyn FnOnce() + Send>>,
) -> Result<PublishedService, LeafError> {
    let validated_instance = validate_instance_name(PUBLISH_ROUTE, instance)?;
    let normalized_service_type = validate_service_type(PUBLISH_ROUTE, service_type)?;
    let requested_iface = validate_interface_index(PUBLISH_ROUTE, interface_index)?;
    let port = validate_port(PUBLISH_ROUTE, i64::from(port))?;
    let max_timeout = Duration::from_millis(u64::try_from(MAX_TIMEOUT_MS).unwrap_or(u64::MAX));
    if timeout > max_timeout {
        return Err(LeafError::invalid_argument(
            PUBLISH_ROUTE,
            "timeout_ms exceeds maximum bound",
        ));
    }
    let txt_wire = encode_txt_entries(PUBLISH_ROUTE, txt)?;
    publish_validated(
        provider,
        validated_instance,
        normalized_service_type,
        requested_iface,
        port,
        &txt_wire,
        timeout,
        drop_hook,
    )
}

#[allow(clippy::too_many_arguments)]
fn publish_validated(
    provider: Arc<dyn DnsSdProvider>,
    validated_instance: String,
    normalized_service_type: String,
    requested_iface: u32,
    port: u16,
    txt_wire: &[u8],
    timeout: Duration,
    drop_hook: Option<Box<dyn FnOnce() + Send>>,
) -> Result<PublishedService, LeafError> {
    let c_instance = CString::new(validated_instance.as_str())
        .map_err(|_| LeafError::invalid_argument(PUBLISH_ROUTE, "instance contains NUL byte"))?;
    let c_regtype = CString::new(normalized_service_type.as_str()).map_err(|_| {
        LeafError::invalid_argument(PUBLISH_ROUTE, "service_type contains NUL byte")
    })?;
    let port_be = port.to_be();

    let id = open_operation_with_drop_hook::<RawRegisterEvent, _>(
        PUBLISH_ROUTE,
        Arc::clone(&provider),
        DEFAULT_QUEUE_CAPACITY,
        drop_hook,
        |ctx| {
            provider.register(
                PUBLISH_ROUTE,
                K_DNS_SERVICE_FLAGS_NO_AUTO_RENAME,
                requested_iface,
                &c_instance,
                &c_regtype,
                c"local.",
                port_be,
                txt_wire,
                register_callback,
                ctx,
            )
        },
    )?;

    let event = match wait_next::<RawRegisterEvent>(PUBLISH_ROUTE, id, timeout) {
        Ok(ev) => ev,
        Err(err) => {
            close_handle(id);
            return Err(err);
        }
    };

    if event.error_code != K_DNS_SERVICE_ERR_NO_ERROR {
        close_handle(id);
        return Err(map_dns_sd_error(PUBLISH_ROUTE, event.error_code));
    }
    if !is_local_domain(&event.domain) {
        close_handle(id);
        return Err(LeafError::with_kind_and_path(
            LeafErrorKind::Io,
            PUBLISH_ROUTE,
            event.domain,
            "mDNS registration returned non-local domain",
        ));
    }
    if event.name != validated_instance {
        close_handle(id);
        return Err(LeafError::with_kind_and_path(
            LeafErrorKind::AlreadyExists,
            PUBLISH_ROUTE,
            event.name,
            "mDNS service name collision",
        ));
    }

    Ok(PublishedService {
        id,
        instance: event.name,
        service_type: normalized_service_type,
        domain: FIXED_DOMAIN.to_owned(),
        interface_index: requested_iface,
        port,
    })
}

fn parse_txt_args(route: &'static str, arg: Option<&Arg>) -> Result<Vec<TxtInput>, LeafError> {
    match arg {
        None | Some(Arg::Nil) => Ok(Vec::new()),
        Some(Arg::Strs(items)) if items.is_empty() => Ok(Vec::new()),
        Some(Arg::List(items)) => items
            .iter()
            .map(|item| parse_txt_arg(route, item))
            .collect(),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            "txt must be list<TxtEntry>",
        )),
    }
}

fn parse_txt_arg(route: &'static str, item: &Arg) -> Result<TxtInput, LeafError> {
    let Arg::Map(fields) = item else {
        return Err(LeafError::invalid_argument(
            route,
            "txt entry must be a map",
        ));
    };
    let mut key: Option<String> = None;
    let mut value_arg: Option<&Arg> = None;
    let mut has_value: Option<bool> = None;
    for (field_name, field_val) in fields {
        match field_name.as_str() {
            "key" => match field_val {
                Arg::Str(s) => key = Some(s.clone()),
                _ => {
                    return Err(LeafError::invalid_argument(
                        route,
                        "txt entry key must be textus",
                    ));
                }
            },
            "value" => value_arg = Some(field_val),
            "has_value" => match field_val {
                Arg::Bool(b) => has_value = Some(*b),
                _ => {
                    return Err(LeafError::invalid_argument(
                        route,
                        "txt entry has_value must be bool",
                    ));
                }
            },
            _ => {}
        }
    }
    let key = key.ok_or_else(|| LeafError::invalid_argument(route, "txt entry missing key"))?;
    let parsed_bytes = match value_arg {
        None | Some(Arg::Nil) => None,
        Some(Arg::Bytes(bytes)) => Some(bytes.clone()),
        Some(Arg::Strs(items)) if items.is_empty() => Some(Vec::new()),
        Some(Arg::List(items)) => {
            let mut bytes = Vec::with_capacity(items.len());
            for elem in items {
                let Arg::Int(v) = elem else {
                    return Err(LeafError::invalid_argument(
                        route,
                        "txt entry value must be list<b8>",
                    ));
                };
                let b = u8::try_from(*v).map_err(|_| {
                    LeafError::invalid_argument(route, "txt entry value byte out of range")
                })?;
                bytes.push(b);
            }
            Some(bytes)
        }
        Some(_) => {
            return Err(LeafError::invalid_argument(
                route,
                "txt entry value must be list<b8>",
            ));
        }
    };
    let has_val = has_value.unwrap_or(parsed_bytes.is_some());
    let value = if has_val {
        Some(parsed_bytes.unwrap_or_default())
    } else {
        None
    };
    Ok(TxtInput { key, value })
}

fn optional_publish_timeout_ms(
    route: &'static str,
    args: &[Arg],
    index: usize,
) -> Result<i64, LeafError> {
    match args.get(index) {
        None | Some(Arg::Nil) => Ok(DEFAULT_PUBLISH_TIMEOUT_MS),
        Some(Arg::Int(ms)) => Ok(*ms),
        Some(_) => Err(LeafError::invalid_argument(
            route,
            "timeout_ms must be numerus",
        )),
    }
}

/// Serve `caelum:mdns_publish(instance, service_type, interface_index, port, txt?, timeout_ms?)`.
///
/// Validates all arguments and encodes TXT entries before touching the system DNS-SD provider.
///
/// # Errors
///
/// Returns [`LeafError`] on argument validation failure, provider unavailability, name
/// collision (`AlreadyExists`), daemon error, or registration timeout.
pub fn publish_route(args: &[Arg]) -> Result<Reply, LeafError> {
    let instance_raw = super::super::expect_str(PUBLISH_ROUTE, args, 0, "instance")?;
    let validated_instance = validate_instance_name(PUBLISH_ROUTE, instance_raw)?;
    let service_raw = super::super::expect_str(PUBLISH_ROUTE, args, 1, "service_type")?;
    let normalized_service_type = validate_service_type(PUBLISH_ROUTE, service_raw)?;
    let interface_raw = super::super::expect_int(PUBLISH_ROUTE, args, 2, "interface_index")?;
    let requested_iface = validate_interface_index(PUBLISH_ROUTE, interface_raw)?;
    let port_raw = super::super::expect_int(PUBLISH_ROUTE, args, 3, "port")?;
    let port = validate_port(PUBLISH_ROUTE, port_raw)?;
    let txt_inputs = parse_txt_args(PUBLISH_ROUTE, args.get(4))?;
    let txt_wire = encode_txt_entries(PUBLISH_ROUTE, &txt_inputs)?;
    let timeout_raw = optional_publish_timeout_ms(PUBLISH_ROUTE, args, 5)?;
    let timeout = validate_timeout_ms(PUBLISH_ROUTE, timeout_raw)?;

    let provider = load_system_provider(PUBLISH_ROUTE)?;
    let published = publish_validated(
        provider,
        validated_instance,
        normalized_service_type,
        requested_iface,
        port,
        &txt_wire,
        timeout,
        None,
    )?;
    Ok(published_service_to_reply(published))
}

pub(crate) fn published_service_to_reply(service: PublishedService) -> Reply {
    Reply::Map(vec![
        ("id".to_owned(), Reply::Int(service.id)),
        ("instance".to_owned(), Reply::Str(service.instance)),
        ("service_type".to_owned(), Reply::Str(service.service_type)),
        ("domain".to_owned(), Reply::Str(service.domain)),
        (
            "interface_index".to_owned(),
            Reply::Int(i64::from(service.interface_index)),
        ),
        ("port".to_owned(), Reply::Int(i64::from(service.port))),
    ])
}
