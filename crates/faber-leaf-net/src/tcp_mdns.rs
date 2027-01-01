//! Optional system DNS-SD handle, callback queue, and lifetime boundary for `caelum:mdns_*`.
//!
//! Owns process-global handle state independently of [`super::HANDLES`], lazily binding to the
//! host DNS-SD library only on explicit demand so ordinary TCP/UDP usage and
//! [`super::reset_handles`] perform zero library loading, socket creation, or provider work when
//! mDNS has not been used.
//!
//! Child modules (`host`, `browse`, `publish`) will layer operation-specific `dns_sd.h` bindings on
//! top of [`DnsSdProvider`], [`CallbackBox`], [`ObservationQueue`], [`run_ffi_callback`],
//! [`open_operation`], [`wait_next`], and [`close_handle`].

#[cfg(test)]
#[path = "tcp_mdns_test.rs"]
mod tests;

#[path = "tcp_mdns/browse.rs"]
pub mod browse;
#[path = "tcp_mdns/host.rs"]
pub mod host;
#[path = "tcp_mdns/iface.rs"]
pub mod iface;
#[path = "tcp_mdns/publish.rs"]
pub mod publish;

use crate::error::{LeafError, LeafErrorKind};
use crate::value::{Arg, Reply};
use std::any::{Any, TypeId};
use std::collections::{HashMap, VecDeque};
use std::ffi::CStr;
use std::os::raw::{c_int, c_void};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

/// Opaque `DNSServiceRef` pointer from `dns_sd.h`.
pub type DnsServiceRef = *mut c_void;
/// `DNSServiceErrorType` status code from `dns_sd.h`.
pub type DnsServiceErrorType = i32;
/// `DNSServiceFlags` bitmask from `dns_sd.h`.
pub type DnsServiceFlags = u32;
/// `DNSServiceQueryRecordReply` callback signature from `dns_sd.h`.
pub type DnsServiceQueryRecordReply = unsafe extern "C" fn(
    sd_ref: DnsServiceRef,
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    fullname: *const std::os::raw::c_char,
    rrtype: u16,
    rrclass: u16,
    rdlen: u16,
    rdata: *const c_void,
    ttl: u32,
    context: *mut c_void,
);

/// `DNSServiceBrowseReply` callback signature from `dns_sd.h`.
pub type DnsServiceBrowseReply = unsafe extern "C" fn(
    sd_ref: DnsServiceRef,
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    service_name: *const std::os::raw::c_char,
    regtype: *const std::os::raw::c_char,
    reply_domain: *const std::os::raw::c_char,
    context: *mut c_void,
);

/// `DNSServiceResolveReply` callback signature from `dns_sd.h`.
pub type DnsServiceResolveReply = unsafe extern "C" fn(
    sd_ref: DnsServiceRef,
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    fullname: *const std::os::raw::c_char,
    hosttarget: *const std::os::raw::c_char,
    port: u16,
    txt_len: u16,
    txt_record: *const u8,
    context: *mut c_void,
);

/// `DNSServiceRegisterReply` callback signature from `dns_sd.h`.
pub type DnsServiceRegisterReply = unsafe extern "C" fn(
    sd_ref: DnsServiceRef,
    flags: DnsServiceFlags,
    error_code: DnsServiceErrorType,
    name: *const std::os::raw::c_char,
    regtype: *const std::os::raw::c_char,
    domain: *const std::os::raw::c_char,
    context: *mut c_void,
);

/// `kDNSServiceFlagsMoreComing`
pub const K_DNS_SERVICE_FLAGS_MORE_COMING: DnsServiceFlags = 0x1;
/// `kDNSServiceFlagsAdd`
pub const K_DNS_SERVICE_FLAGS_ADD: DnsServiceFlags = 0x2;
/// `kDNSServiceFlagsNoAutoRename`
pub const K_DNS_SERVICE_FLAGS_NO_AUTO_RENAME: DnsServiceFlags = 0x8;
/// `kDNSServiceType_A`
pub const K_DNS_SERVICE_TYPE_A: u16 = 1;
/// `kDNSServiceType_AAAA`
pub const K_DNS_SERVICE_TYPE_AAAA: u16 = 28;
/// `kDNSServiceClass_IN`
pub const K_DNS_SERVICE_CLASS_IN: u16 = 1;

/// Platform socket descriptor returned by `DNSServiceRefSockFD`.
#[cfg(unix)]
pub type ServiceFd = std::os::unix::io::RawFd;
/// Platform socket descriptor stub on non-Unix hosts.
#[cfg(not(unix))]
pub type ServiceFd = i32;

/// `kDNSServiceErr_NoError`
pub const K_DNS_SERVICE_ERR_NO_ERROR: DnsServiceErrorType = 0;
/// `kDNSServiceErr_Unknown`
pub const K_DNS_SERVICE_ERR_UNKNOWN: DnsServiceErrorType = -65_537;
/// `kDNSServiceErr_NoSuchName`
pub const K_DNS_SERVICE_ERR_NO_SUCH_NAME: DnsServiceErrorType = -65_538;
/// `kDNSServiceErr_NoMemory`
pub const K_DNS_SERVICE_ERR_NO_MEMORY: DnsServiceErrorType = -65_539;
/// `kDNSServiceErr_BadParam`
pub const K_DNS_SERVICE_ERR_BAD_PARAM: DnsServiceErrorType = -65_540;
/// `kDNSServiceErr_BadReference`
pub const K_DNS_SERVICE_ERR_BAD_REFERENCE: DnsServiceErrorType = -65_541;
/// `kDNSServiceErr_BadState`
pub const K_DNS_SERVICE_ERR_BAD_STATE: DnsServiceErrorType = -65_542;
/// `kDNSServiceErr_BadFlags`
pub const K_DNS_SERVICE_ERR_BAD_FLAGS: DnsServiceErrorType = -65_543;
/// `kDNSServiceErr_Unsupported`
pub const K_DNS_SERVICE_ERR_UNSUPPORTED: DnsServiceErrorType = -65_544;
/// `kDNSServiceErr_NotInitialized`
pub const K_DNS_SERVICE_ERR_NOT_INITIALIZED: DnsServiceErrorType = -65_545;
/// `kDNSServiceErr_AlreadyRegistered`
pub const K_DNS_SERVICE_ERR_ALREADY_REGISTERED: DnsServiceErrorType = -65_547;
/// `kDNSServiceErr_NameConflict`
pub const K_DNS_SERVICE_ERR_NAME_CONFLICT: DnsServiceErrorType = -65_548;
/// `kDNSServiceErr_Invalid`
pub const K_DNS_SERVICE_ERR_INVALID: DnsServiceErrorType = -65_549;
/// `kDNSServiceErr_BadInterfaceIndex`
pub const K_DNS_SERVICE_ERR_BAD_INTERFACE_INDEX: DnsServiceErrorType = -65_552;
/// `kDNSServiceErr_NoSuchRecord`
pub const K_DNS_SERVICE_ERR_NO_SUCH_RECORD: DnsServiceErrorType = -65_554;
/// `kDNSServiceErr_ServiceNotRunning`
pub const K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING: DnsServiceErrorType = -65_563;
/// `kDNSServiceErr_Timeout`
pub const K_DNS_SERVICE_ERR_TIMEOUT: DnsServiceErrorType = -65_568;

/// Default bounded capacity for per-operation callback observation queues.
pub const DEFAULT_QUEUE_CAPACITY: usize = 256;

/// Maximum bounded wait timeout accepted by [`validate_timeout_ms`] (24 hours).
pub const MAX_TIMEOUT_MS: i64 = 86_400_000;

/// Monotonic handle id counter independent of [`super::NEXT_ID`] and never reset.
static NEXT_ID: AtomicI64 = AtomicI64::new(1);

/// Number of on-demand [`SystemDnsSdProvider::load`] calls across the process.
static SYSTEM_LOAD_COUNT: AtomicUsize = AtomicUsize::new(0);

/// Lazily initialized registry of live mDNS handles. Remains `None` until the first mDNS
/// operation opens so ordinary TCP/UDP traffic and resets allocate and load nothing.
static REGISTRY: Mutex<Option<HashMap<i64, RegistryEntry>>> = Mutex::new(None);

fn lock_unpoisoned<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

fn with_registry_if_init<R>(f: impl FnOnce(&mut HashMap<i64, RegistryEntry>) -> R) -> Option<R> {
    let mut guard = lock_unpoisoned(&REGISTRY);
    guard.as_mut().map(f)
}

fn insert_registry_entry(id: i64, entry: RegistryEntry) {
    let mut guard = lock_unpoisoned(&REGISTRY);
    let map = guard.get_or_insert_with(HashMap::new);
    map.insert(id, entry);
}

fn remove_registry_entry(id: i64) -> Option<RegistryEntry> {
    with_registry_if_init(|map| map.remove(&id)).flatten()
}

/// Map a `dns_sd.h` error code onto a structured [`LeafError`].
pub fn map_dns_sd_error(route: &'static str, code: DnsServiceErrorType) -> LeafError {
    let kind = match code {
        K_DNS_SERVICE_ERR_NAME_CONFLICT | K_DNS_SERVICE_ERR_ALREADY_REGISTERED => {
            LeafErrorKind::AlreadyExists
        }
        K_DNS_SERVICE_ERR_BAD_PARAM
        | K_DNS_SERVICE_ERR_BAD_FLAGS
        | K_DNS_SERVICE_ERR_INVALID
        | K_DNS_SERVICE_ERR_BAD_INTERFACE_INDEX => LeafErrorKind::InvalidArgument,
        K_DNS_SERVICE_ERR_NO_SUCH_NAME | K_DNS_SERVICE_ERR_NO_SUCH_RECORD => {
            LeafErrorKind::NotFound
        }
        K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING
        | K_DNS_SERVICE_ERR_UNSUPPORTED
        | K_DNS_SERVICE_ERR_NOT_INITIALIZED => LeafErrorKind::Unavailable,
        K_DNS_SERVICE_ERR_TIMEOUT => LeafErrorKind::TimedOut,
        _ => LeafErrorKind::Io,
    };
    LeafError::with_kind_and_path(kind, route, "", format!("dns-sd error {code}"))
}

/// Single-owner wrapper around a non-null `DNSServiceRef`.
///
/// Never shared concurrently across threads and consumed by value on deallocation.
#[derive(Debug)]
pub struct RawServiceRef(DnsServiceRef);

impl RawServiceRef {
    /// Wrap a non-null `DNSServiceRef`, returning `None` if `raw` is null.
    pub fn new(raw: DnsServiceRef) -> Option<Self> {
        if raw.is_null() { None } else { Some(Self(raw)) }
    }

    /// Borrow the underlying raw `DNSServiceRef` pointer for single-owner FFI calls.
    pub fn as_ptr(&self) -> DnsServiceRef {
        self.0
    }
}

// SAFETY: `RawServiceRef` has a single owner, is neither `Clone` nor `Sync`, and only crosses
// threads when ownership moves across `SlotState` and `wait_next`.
unsafe impl Send for RawServiceRef {}

/// Injectable provider boundary over the `dns_sd.h` lifecycle primitives.
pub trait DnsSdProvider: Send + Sync {
    /// Open a `DNSServiceQueryRecord` query on `interface_index` for `(fullname, rrtype, rrclass)`.
    ///
    /// # Errors
    ///
    /// Returns [`LeafError`] when the daemon rejects the query or returns a null handle.
    #[allow(clippy::too_many_arguments)]
    fn query_record(
        &self,
        route: &'static str,
        interface_index: u32,
        fullname: &CStr,
        rrtype: u16,
        rrclass: u16,
        callback: DnsServiceQueryRecordReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError>;

    /// Open a `DNSServiceBrowse` operation on `interface_index` for `(regtype, domain)`.
    ///
    /// # Errors
    ///
    /// Returns [`LeafError`] when the daemon rejects the browse or returns a null handle.
    #[allow(clippy::too_many_arguments)]
    fn browse(
        &self,
        route: &'static str,
        interface_index: u32,
        regtype: &CStr,
        domain: &CStr,
        callback: DnsServiceBrowseReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError>;

    /// Open a `DNSServiceResolve` operation on `interface_index` for `(name, regtype, domain)`.
    ///
    /// # Errors
    ///
    /// Returns [`LeafError`] when the daemon rejects the resolve or returns a null handle.
    #[allow(clippy::too_many_arguments)]
    fn resolve(
        &self,
        route: &'static str,
        interface_index: u32,
        name: &CStr,
        regtype: &CStr,
        domain: &CStr,
        callback: DnsServiceResolveReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError>;

    /// Open a `DNSServiceRegister` operation on `interface_index` for `(name, regtype, domain, port_be, txt_record)`.
    ///
    /// # Errors
    ///
    /// Returns [`LeafError`] when the daemon rejects the registration, `txt_record` exceeds
    /// `u16::MAX` bytes, or the daemon returns a null handle.
    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        route: &'static str,
        flags: DnsServiceFlags,
        interface_index: u32,
        name: &CStr,
        regtype: &CStr,
        domain: &CStr,
        port_be: u16,
        txt_record: &[u8],
        callback: DnsServiceRegisterReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError>;

    /// Return the underlying socket descriptor for `sd_ref` without taking ownership.
    ///
    /// # Errors
    ///
    /// Returns [`LeafError`] when the descriptor cannot be queried or the handle is invalid.
    fn sock_fd(&self, route: &'static str, sd_ref: &RawServiceRef) -> Result<ServiceFd, LeafError>;

    /// Process one ready response from the daemon, invoking callbacks synchronously on this thread.
    ///
    /// # Errors
    ///
    /// Returns [`LeafError`] when the daemon reports an error or disconnects.
    fn process_result(&self, route: &'static str, sd_ref: &RawServiceRef) -> Result<(), LeafError>;

    /// Synchronously deallocate `sd_ref`, guaranteeing no further callbacks fire afterward.
    fn deallocate(&self, sd_ref: RawServiceRef);
}

/// Resolved `dns_sd.h` function pointers for system and test dynamic providers.
#[derive(Clone, Copy)]
pub struct DnsSdApiTable {
    /// `DNSServiceQueryRecord`
    pub query_record: unsafe extern "C" fn(
        sd_ref: *mut DnsServiceRef,
        flags: DnsServiceFlags,
        interface_index: u32,
        fullname: *const std::os::raw::c_char,
        rrtype: u16,
        rrclass: u16,
        callback: DnsServiceQueryRecordReply,
        context: *mut c_void,
    ) -> DnsServiceErrorType,
    /// `DNSServiceBrowse`
    pub browse: unsafe extern "C" fn(
        sd_ref: *mut DnsServiceRef,
        flags: DnsServiceFlags,
        interface_index: u32,
        regtype: *const std::os::raw::c_char,
        domain: *const std::os::raw::c_char,
        callback: DnsServiceBrowseReply,
        context: *mut c_void,
    ) -> DnsServiceErrorType,
    /// `DNSServiceResolve`
    pub resolve: unsafe extern "C" fn(
        sd_ref: *mut DnsServiceRef,
        flags: DnsServiceFlags,
        interface_index: u32,
        name: *const std::os::raw::c_char,
        regtype: *const std::os::raw::c_char,
        domain: *const std::os::raw::c_char,
        callback: DnsServiceResolveReply,
        context: *mut c_void,
    ) -> DnsServiceErrorType,
    /// `DNSServiceRegister`
    pub register: unsafe extern "C" fn(
        sd_ref: *mut DnsServiceRef,
        flags: DnsServiceFlags,
        interface_index: u32,
        name: *const std::os::raw::c_char,
        regtype: *const std::os::raw::c_char,
        domain: *const std::os::raw::c_char,
        host: *const std::os::raw::c_char,
        port: u16,
        txt_len: u16,
        txt_record: *const c_void,
        callback: DnsServiceRegisterReply,
        context: *mut c_void,
    ) -> DnsServiceErrorType,
    /// `DNSServiceRefSockFD`
    pub sock_fd: unsafe extern "C" fn(DnsServiceRef) -> c_int,
    /// `DNSServiceProcessResult`
    pub process_result: unsafe extern "C" fn(DnsServiceRef) -> DnsServiceErrorType,
    /// `DNSServiceRefDeallocate`
    pub deallocate: unsafe extern "C" fn(DnsServiceRef),
}

// SAFETY: Process-lifetime function pointers resolved from `libSystem` or `libdns_sd.so.1` are
// thread-safe to retain; per-ref thread safety is upheld by `RawServiceRef` single ownership.
unsafe impl Send for DnsSdApiTable {}
// SAFETY: See above.
unsafe impl Sync for DnsSdApiTable {}

impl DnsSdProvider for DnsSdApiTable {
    fn query_record(
        &self,
        route: &'static str,
        interface_index: u32,
        fullname: &CStr,
        rrtype: u16,
        rrclass: u16,
        callback: DnsServiceQueryRecordReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError> {
        let mut sd_ref: DnsServiceRef = std::ptr::null_mut();
        // SAFETY: `sd_ref` is a valid out-pointer, `fullname` is NUL-terminated for the call,
        // and `callback` / `context` remain valid for synchronous and `process_result` calls
        // until `deallocate` completes.
        let err = unsafe {
            (self.query_record)(
                &raw mut sd_ref,
                0,
                interface_index,
                fullname.as_ptr(),
                rrtype,
                rrclass,
                callback,
                context,
            )
        };
        if err != K_DNS_SERVICE_ERR_NO_ERROR {
            if let Some(raw) = RawServiceRef::new(sd_ref) {
                self.deallocate(raw);
            }
            return Err(map_dns_sd_error(route, err));
        }
        RawServiceRef::new(sd_ref)
            .ok_or_else(|| LeafError::unavailable(route, "DNSServiceQueryRecord returned null ref"))
    }

    fn browse(
        &self,
        route: &'static str,
        interface_index: u32,
        regtype: &CStr,
        domain: &CStr,
        callback: DnsServiceBrowseReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError> {
        let mut sd_ref: DnsServiceRef = std::ptr::null_mut();
        // SAFETY: `sd_ref` is a valid out-pointer, `regtype` and `domain` are NUL-terminated for
        // the call, and `callback` / `context` remain valid until `deallocate` completes.
        let err = unsafe {
            (self.browse)(
                &raw mut sd_ref,
                0,
                interface_index,
                regtype.as_ptr(),
                domain.as_ptr(),
                callback,
                context,
            )
        };
        if err != K_DNS_SERVICE_ERR_NO_ERROR {
            if let Some(raw) = RawServiceRef::new(sd_ref) {
                self.deallocate(raw);
            }
            return Err(map_dns_sd_error(route, err));
        }
        RawServiceRef::new(sd_ref)
            .ok_or_else(|| LeafError::unavailable(route, "DNSServiceBrowse returned null ref"))
    }

    fn resolve(
        &self,
        route: &'static str,
        interface_index: u32,
        name: &CStr,
        regtype: &CStr,
        domain: &CStr,
        callback: DnsServiceResolveReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError> {
        let mut sd_ref: DnsServiceRef = std::ptr::null_mut();
        // SAFETY: `sd_ref` is a valid out-pointer, `name`, `regtype`, and `domain` are
        // NUL-terminated for the call, and `callback` / `context` remain valid until `deallocate`
        // completes.
        let err = unsafe {
            (self.resolve)(
                &raw mut sd_ref,
                0,
                interface_index,
                name.as_ptr(),
                regtype.as_ptr(),
                domain.as_ptr(),
                callback,
                context,
            )
        };
        if err != K_DNS_SERVICE_ERR_NO_ERROR {
            if let Some(raw) = RawServiceRef::new(sd_ref) {
                self.deallocate(raw);
            }
            return Err(map_dns_sd_error(route, err));
        }
        RawServiceRef::new(sd_ref)
            .ok_or_else(|| LeafError::unavailable(route, "DNSServiceResolve returned null ref"))
    }

    fn register(
        &self,
        route: &'static str,
        flags: DnsServiceFlags,
        interface_index: u32,
        name: &CStr,
        regtype: &CStr,
        domain: &CStr,
        port_be: u16,
        txt_record: &[u8],
        callback: DnsServiceRegisterReply,
        context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError> {
        let (txt_len, txt_ptr): (u16, *const c_void) = if txt_record.is_empty() {
            (0, std::ptr::null())
        } else {
            let len = u16::try_from(txt_record.len())
                .map_err(|_| LeafError::invalid_argument(route, "TXT record exceeds u16 length"))?;
            (len, txt_record.as_ptr().cast::<c_void>())
        };
        let mut sd_ref: DnsServiceRef = std::ptr::null_mut();
        // SAFETY: `sd_ref` is a valid out-pointer, `name`, `regtype`, and `domain` are
        // NUL-terminated for the call, `host` is null (local host default), `txt_ptr` is either
        // null or valid for `txt_len` bytes during the call, and `callback` / `context` remain
        // valid until `deallocate` completes.
        let err = unsafe {
            (self.register)(
                &raw mut sd_ref,
                flags,
                interface_index,
                name.as_ptr(),
                regtype.as_ptr(),
                domain.as_ptr(),
                std::ptr::null(),
                port_be,
                txt_len,
                txt_ptr,
                callback,
                context,
            )
        };
        if err != K_DNS_SERVICE_ERR_NO_ERROR {
            if let Some(raw) = RawServiceRef::new(sd_ref) {
                self.deallocate(raw);
            }
            return Err(map_dns_sd_error(route, err));
        }
        RawServiceRef::new(sd_ref)
            .ok_or_else(|| LeafError::unavailable(route, "DNSServiceRegister returned null ref"))
    }

    fn sock_fd(&self, route: &'static str, sd_ref: &RawServiceRef) -> Result<ServiceFd, LeafError> {
        // SAFETY: `sd_ref` is a live single-owner `DNSServiceRef` for the duration of this call.
        let fd = unsafe { (self.sock_fd)(sd_ref.as_ptr()) };
        if fd < 0 {
            return Err(LeafError::unavailable(
                route,
                "DNSServiceRefSockFD returned invalid descriptor",
            ));
        }
        Ok(fd)
    }

    fn process_result(&self, route: &'static str, sd_ref: &RawServiceRef) -> Result<(), LeafError> {
        // SAFETY: `sd_ref` is a live single-owner `DNSServiceRef` exclusively held by the waiter.
        let err = unsafe { (self.process_result)(sd_ref.as_ptr()) };
        if err == K_DNS_SERVICE_ERR_NO_ERROR {
            Ok(())
        } else {
            Err(map_dns_sd_error(route, err))
        }
    }

    fn deallocate(&self, sd_ref: RawServiceRef) {
        // SAFETY: `sd_ref` is consumed by value, guaranteeing exactly-once deallocation.
        unsafe {
            (self.deallocate)(sd_ref.as_ptr());
        }
    }
}

/// Resolve the required `dns_sd.h` symbols via a caller-supplied symbol lookup function.
///
/// # Errors
///
/// Returns [`LeafErrorKind::Unavailable`] when any required symbol is missing or null.
///
/// # Safety
///
/// Any non-null pointer returned by `lookup` for `"DNSServiceQueryRecord"`,
/// `"DNSServiceBrowse"`, `"DNSServiceResolve"`, `"DNSServiceRegister"`,
/// `"DNSServiceRefSockFD"`, `"DNSServiceProcessResult"`, or `"DNSServiceRefDeallocate"` must
/// match the exact `dns_sd.h` C ABI function signature and remain valid for the process lifetime.
pub unsafe fn resolve_dns_sd_table<F>(
    route: &'static str,
    mut lookup: F,
) -> Result<DnsSdApiTable, LeafError>
where
    F: FnMut(&'static CStr) -> Option<*const c_void>,
{
    let query_ptr = lookup(c"DNSServiceQueryRecord")
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| {
            LeafError::unavailable(route, "missing dns_sd symbol DNSServiceQueryRecord")
        })?;
    let browse_ptr = lookup(c"DNSServiceBrowse")
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| LeafError::unavailable(route, "missing dns_sd symbol DNSServiceBrowse"))?;
    let resolve_ptr = lookup(c"DNSServiceResolve")
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| LeafError::unavailable(route, "missing dns_sd symbol DNSServiceResolve"))?;
    let register_ptr = lookup(c"DNSServiceRegister")
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| LeafError::unavailable(route, "missing dns_sd symbol DNSServiceRegister"))?;
    let sock_ptr = lookup(c"DNSServiceRefSockFD")
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| {
            LeafError::unavailable(route, "missing dns_sd symbol DNSServiceRefSockFD")
        })?;
    let process_ptr = lookup(c"DNSServiceProcessResult")
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| {
            LeafError::unavailable(route, "missing dns_sd symbol DNSServiceProcessResult")
        })?;
    let dealloc_ptr = lookup(c"DNSServiceRefDeallocate")
        .filter(|ptr| !ptr.is_null())
        .ok_or_else(|| {
            LeafError::unavailable(route, "missing dns_sd symbol DNSServiceRefDeallocate")
        })?;

    // SAFETY: Caller guarantees each resolved symbol pointer matches the `dns_sd.h` C ABI.
    unsafe {
        Ok(DnsSdApiTable {
            query_record: std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(
                    *mut DnsServiceRef,
                    DnsServiceFlags,
                    u32,
                    *const std::os::raw::c_char,
                    u16,
                    u16,
                    DnsServiceQueryRecordReply,
                    *mut c_void,
                ) -> DnsServiceErrorType,
            >(query_ptr),
            browse: std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(
                    *mut DnsServiceRef,
                    DnsServiceFlags,
                    u32,
                    *const std::os::raw::c_char,
                    *const std::os::raw::c_char,
                    DnsServiceBrowseReply,
                    *mut c_void,
                ) -> DnsServiceErrorType,
            >(browse_ptr),
            resolve: std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(
                    *mut DnsServiceRef,
                    DnsServiceFlags,
                    u32,
                    *const std::os::raw::c_char,
                    *const std::os::raw::c_char,
                    *const std::os::raw::c_char,
                    DnsServiceResolveReply,
                    *mut c_void,
                ) -> DnsServiceErrorType,
            >(resolve_ptr),
            register: std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(
                    *mut DnsServiceRef,
                    DnsServiceFlags,
                    u32,
                    *const std::os::raw::c_char,
                    *const std::os::raw::c_char,
                    *const std::os::raw::c_char,
                    *const std::os::raw::c_char,
                    u16,
                    u16,
                    *const c_void,
                    DnsServiceRegisterReply,
                    *mut c_void,
                ) -> DnsServiceErrorType,
            >(register_ptr),
            sock_fd: std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(DnsServiceRef) -> c_int,
            >(sock_ptr),
            process_result: std::mem::transmute::<
                *const c_void,
                unsafe extern "C" fn(DnsServiceRef) -> DnsServiceErrorType,
            >(process_ptr),
            deallocate: std::mem::transmute::<*const c_void, unsafe extern "C" fn(DnsServiceRef)>(
                dealloc_ptr,
            ),
        })
    }
}

#[cfg(target_os = "macos")]
mod platform_provider {
    use super::{
        DnsSdApiTable, DnsSdProvider, DnsServiceBrowseReply, DnsServiceErrorType, DnsServiceFlags,
        DnsServiceQueryRecordReply, DnsServiceRef, DnsServiceRegisterReply, DnsServiceResolveReply,
    };
    use crate::error::LeafError;
    use std::os::raw::{c_char, c_int, c_void};
    use std::sync::Arc;

    unsafe extern "C" {
        fn DNSServiceQueryRecord(
            sd_ref: *mut DnsServiceRef,
            flags: DnsServiceFlags,
            interface_index: u32,
            fullname: *const c_char,
            rrtype: u16,
            rrclass: u16,
            callback: DnsServiceQueryRecordReply,
            context: *mut c_void,
        ) -> DnsServiceErrorType;
        fn DNSServiceBrowse(
            sd_ref: *mut DnsServiceRef,
            flags: DnsServiceFlags,
            interface_index: u32,
            regtype: *const c_char,
            domain: *const c_char,
            callback: DnsServiceBrowseReply,
            context: *mut c_void,
        ) -> DnsServiceErrorType;
        fn DNSServiceResolve(
            sd_ref: *mut DnsServiceRef,
            flags: DnsServiceFlags,
            interface_index: u32,
            name: *const c_char,
            regtype: *const c_char,
            domain: *const c_char,
            callback: DnsServiceResolveReply,
            context: *mut c_void,
        ) -> DnsServiceErrorType;
        fn DNSServiceRegister(
            sd_ref: *mut DnsServiceRef,
            flags: DnsServiceFlags,
            interface_index: u32,
            name: *const c_char,
            regtype: *const c_char,
            domain: *const c_char,
            host: *const c_char,
            port: u16,
            txt_len: u16,
            txt_record: *const c_void,
            callback: DnsServiceRegisterReply,
            context: *mut c_void,
        ) -> DnsServiceErrorType;
        fn DNSServiceRefSockFD(sd_ref: DnsServiceRef) -> c_int;
        fn DNSServiceProcessResult(sd_ref: DnsServiceRef) -> DnsServiceErrorType;
        fn DNSServiceRefDeallocate(sd_ref: DnsServiceRef);
    }

    pub(super) fn load_system(_route: &'static str) -> Result<Arc<dyn DnsSdProvider>, LeafError> {
        Ok(Arc::new(DnsSdApiTable {
            query_record: DNSServiceQueryRecord,
            browse: DNSServiceBrowse,
            resolve: DNSServiceResolve,
            register: DNSServiceRegister,
            sock_fd: DNSServiceRefSockFD,
            process_result: DNSServiceProcessResult,
            deallocate: DNSServiceRefDeallocate,
        }))
    }
}

#[cfg(target_os = "linux")]
mod platform_provider {
    use super::{DnsSdApiTable, DnsSdProvider, resolve_dns_sd_table};
    use crate::error::LeafError;
    use std::os::raw::c_void;
    use std::sync::{Arc, OnceLock};

    struct LinuxDnsSdHandle {
        _lib: *mut c_void,
        table: DnsSdApiTable,
    }

    // SAFETY: `dlopen` handle is kept open for process lifetime inside `OnceLock` and
    // `DnsSdApiTable` holds thread-safe function pointers.
    unsafe impl Send for LinuxDnsSdHandle {}
    // SAFETY: See above.
    unsafe impl Sync for LinuxDnsSdHandle {}

    static LINUX_API: OnceLock<Result<LinuxDnsSdHandle, String>> = OnceLock::new();

    pub(super) fn load_system(route: &'static str) -> Result<Arc<dyn DnsSdProvider>, LeafError> {
        let state = LINUX_API.get_or_init(|| {
            let lib_name = c"libdns_sd.so.1";
            // SAFETY: `lib_name` is a static NUL-terminated string; lazy `dlopen` loads only on demand.
            let lib = unsafe { libc::dlopen(lib_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if lib.is_null() {
                return Err("libdns_sd.so.1 unavailable".to_owned());
            }
            // SAFETY: `lib` is a valid `dlopen` handle and `dlsym` resolves standard `dns_sd.h` symbols.
            let table = unsafe {
                resolve_dns_sd_table(route, |sym| {
                    let ptr = libc::dlsym(lib, sym.as_ptr());
                    if ptr.is_null() {
                        None
                    } else {
                        Some(ptr.cast_const())
                    }
                })
            };
            match table {
                Ok(table) => Ok(LinuxDnsSdHandle { _lib: lib, table }),
                Err(err) => {
                    // SAFETY: `lib` was opened above and is closed because symbol resolution failed.
                    unsafe {
                        libc::dlclose(lib);
                    }
                    Err(err.to_string())
                }
            }
        });
        match state {
            Ok(handle) => Ok(Arc::new(handle.table)),
            Err(reason) => Err(LeafError::unavailable(route, reason.clone())),
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod platform_provider {
    use super::DnsSdProvider;
    use crate::error::LeafError;
    use std::sync::Arc;

    pub(super) fn load_system(route: &'static str) -> Result<Arc<dyn DnsSdProvider>, LeafError> {
        Err(LeafError::unavailable(
            route,
            "mDNS provider unavailable on this platform",
        ))
    }
}

/// Lazily load the platform DNS-SD provider on demand.
///
/// Never called during ordinary TCP/UDP operations or [`reset_handles`].
///
/// # Errors
///
/// Returns [`LeafErrorKind::Unavailable`] when the platform lacks DNS-SD support or required
/// dynamic library symbols.
pub fn load_system_provider(route: &'static str) -> Result<Arc<dyn DnsSdProvider>, LeafError> {
    SYSTEM_LOAD_COUNT.fetch_add(1, Ordering::Relaxed);
    platform_provider::load_system(route)
}

/// Return the number of on-demand [`load_system_provider`] invocations in this process.
pub fn system_load_count() -> usize {
    SYSTEM_LOAD_COUNT.load(Ordering::Relaxed)
}

/// Validate a concrete DNS-SD interface index (`1..=u32::MAX`).
///
/// Rejects `0` (`kDNSServiceInterfaceIndexAny`), negative values, and values above `u32::MAX`.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] when `index` is out of range.
pub fn validate_interface_index(route: &'static str, index: i64) -> Result<u32, LeafError> {
    if index <= 0 {
        return Err(LeafError::invalid_argument(
            route,
            "interface_index must be positive",
        ));
    }
    u32::try_from(index)
        .map_err(|_| LeafError::invalid_argument(route, "interface_index out of range"))
}

/// Validate a bounded non-negative timeout in milliseconds (`0..=MAX_TIMEOUT_MS`).
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] when `timeout_ms` is negative or exceeds
/// [`MAX_TIMEOUT_MS`].
pub fn validate_timeout_ms(route: &'static str, timeout_ms: i64) -> Result<Duration, LeafError> {
    if timeout_ms < 0 {
        return Err(LeafError::invalid_argument(
            route,
            "timeout_ms must be non-negative",
        ));
    }
    if timeout_ms > MAX_TIMEOUT_MS {
        return Err(LeafError::invalid_argument(
            route,
            "timeout_ms exceeds maximum bound",
        ));
    }
    let millis = u64::try_from(timeout_ms)
        .map_err(|_| LeafError::invalid_argument(route, "timeout_ms out of range"))?;
    Ok(Duration::from_millis(millis))
}

/// Bounded per-operation queue collecting owned observation payloads from FFI callbacks.
#[derive(Debug)]
pub struct ObservationQueue<T> {
    items: VecDeque<T>,
    capacity: usize,
    overflowed: bool,
    error: Option<LeafError>,
}

impl<T> ObservationQueue<T> {
    /// Create a bounded queue with capacity clamped to at least 1.
    pub fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        Self {
            items: VecDeque::with_capacity(capacity.min(DEFAULT_QUEUE_CAPACITY)),
            capacity,
            overflowed: false,
            error: None,
        }
    }

    /// Return the configured maximum item capacity.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Return the number of currently buffered items.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Return whether the buffer currently holds zero items.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Return whether a push exceeded [`Self::capacity`].
    pub fn is_overflowed(&self) -> bool {
        self.overflowed
    }

    /// Borrow any recorded terminal callback error.
    pub fn error(&self) -> Option<&LeafError> {
        self.error.as_ref()
    }

    /// Push one owned observation, recording overflow without growing past [`Self::capacity`].
    pub fn push(&mut self, item: T) {
        if self.error.is_some() || self.overflowed {
            drop(item);
            return;
        }
        if self.items.len() >= self.capacity {
            self.overflowed = true;
            drop(item);
            return;
        }
        self.items.push_back(item);
    }

    /// Record the first callback or FFI error into the queue.
    pub fn record_error(&mut self, error: LeafError) {
        if self.error.is_none() {
            self.error = Some(error);
        }
    }

    /// Pop the next ready observation or terminal error/overflow condition.
    pub fn pop_ready(&mut self, route: &'static str) -> Option<Result<T, LeafError>> {
        if let Some(err) = self.error.clone() {
            return Some(Err(err));
        }
        if let Some(item) = self.items.pop_front() {
            return Some(Ok(item));
        }
        if self.overflowed {
            return Some(Err(LeafError::with_kind_and_path(
                LeafErrorKind::Io,
                route,
                "",
                "mDNS observation queue overflowed",
            )));
        }
        None
    }
}

impl<T> Default for ObservationQueue<T> {
    fn default() -> Self {
        Self::new(DEFAULT_QUEUE_CAPACITY)
    }
}

/// Heap-allocated callback context passed via `*mut c_void` to `dns_sd.h` callbacks.
///
/// Owned exclusively by [`OwnedServiceRef`] and dropped strictly after `DNSServiceRefDeallocate`.
pub struct CallbackBox<T> {
    route: &'static str,
    queue: ObservationQueue<T>,
    on_drop: Option<Box<dyn FnOnce() + Send>>,
}

impl<T> CallbackBox<T> {
    /// Construct a callback box with the specified queue capacity.
    pub fn new(route: &'static str, capacity: usize) -> Self {
        Self {
            route,
            queue: ObservationQueue::new(capacity),
            on_drop: None,
        }
    }

    /// Attach a drop-order hook invoked when this context box is dropped.
    pub fn with_on_drop(mut self, hook: Box<dyn FnOnce() + Send>) -> Self {
        self.on_drop = Some(hook);
        self
    }

    /// Return the static route name associated with this operation.
    pub fn route(&self) -> &'static str {
        self.route
    }

    /// Borrow the underlying [`ObservationQueue`].
    pub fn queue(&self) -> &ObservationQueue<T> {
        &self.queue
    }

    /// Mutably borrow the underlying [`ObservationQueue`].
    pub fn queue_mut(&mut self) -> &mut ObservationQueue<T> {
        &mut self.queue
    }
}

impl<T> Drop for CallbackBox<T> {
    fn drop(&mut self) {
        if let Some(hook) = self.on_drop.take() {
            hook();
        }
    }
}

/// Execute an FFI callback body under `catch_unwind` so panics never unwind across `extern "C"`.
///
/// All observation data derived from C pointers must be copied into owned Rust values inside `f`
/// before returning.
///
/// # Safety
///
/// `context` must be null or a valid, non-aliased pointer to a live [`CallbackBox<T>`] for the
/// duration of this synchronous callback invocation.
pub unsafe fn run_ffi_callback<T, F>(context: *mut c_void, f: F)
where
    F: FnOnce(&mut ObservationQueue<T>),
{
    if context.is_null() {
        return;
    }
    // SAFETY: Caller guarantees `context` points to a live, non-aliased `CallbackBox<T>`
    // owned by `OwnedServiceRef` for the duration of `process_result`.
    let state = unsafe { &mut *context.cast::<CallbackBox<T>>() };
    let route = state.route;
    let queue = &mut state.queue;
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(queue))).is_err() {
        queue.record_error(LeafError::with_kind_and_path(
            LeafErrorKind::Io,
            route,
            "",
            "mDNS callback panicked",
        ));
    }
}

struct OwnedContext {
    ptr: NonNull<c_void>,
    type_id: TypeId,
    drop_fn: unsafe fn(NonNull<c_void>),
}

// SAFETY: `OwnedContext` exclusively owns the heap `CallbackBox<T>` (`T: Send`) and drops it
// exactly once after `DNSServiceRefDeallocate` completes.
unsafe impl Send for OwnedContext {}

unsafe fn drop_callback_box<T: Send + 'static>(ptr: NonNull<c_void>) {
    // SAFETY: `ptr` was created with `Box::into_raw(Box::new(CallbackBox::<T>::...))` and is
    // reclaimed here once after `DNSServiceRefDeallocate`.
    unsafe {
        drop(Box::from_raw(ptr.as_ptr().cast::<CallbackBox<T>>()));
    }
}

impl OwnedContext {
    fn from_box<T: Send + 'static>(boxed: Box<CallbackBox<T>>) -> (Self, *mut c_void) {
        let raw = Box::into_raw(boxed);
        let Some(ptr) = NonNull::new(raw.cast::<c_void>()) else {
            // `Box::into_raw` never returns null; unreachable by allocation invariant.
            unreachable_fallback(raw)
        };
        let ctx = Self {
            ptr,
            type_id: TypeId::of::<T>(),
            drop_fn: drop_callback_box::<T>,
        };
        (ctx, raw.cast::<c_void>())
    }

    fn as_mut<T: Send + 'static>(&mut self) -> Option<&mut CallbackBox<T>> {
        if self.type_id != TypeId::of::<T>() {
            return None;
        }
        // SAFETY: `type_id` matches `T`, `&mut self` grants exclusive access, and no FFI callback
        // is running outside `process_result`.
        Some(unsafe { &mut *self.ptr.as_ptr().cast::<CallbackBox<T>>() })
    }
}

impl Drop for OwnedContext {
    fn drop(&mut self) {
        // SAFETY: `self.drop_fn` matches the `T` originally stored in `self.ptr` and runs after
        // `provider.deallocate` has guaranteed no further callbacks can fire.
        unsafe {
            (self.drop_fn)(self.ptr);
        }
    }
}

fn unreachable_fallback<T>(_raw: *mut CallbackBox<T>) -> ! {
    std::process::abort()
}

/// Single-owner bundle pairing a [`RawServiceRef`], its [`DnsSdProvider`], and its
/// [`CallbackBox`].
///
/// Dropping this value guarantees [`DnsSdProvider::deallocate`] completes **before** the
/// callback context box is dropped.
pub struct OwnedServiceRef {
    sd_ref: Option<RawServiceRef>,
    provider: Arc<dyn DnsSdProvider>,
    context: Option<OwnedContext>,
}

impl OwnedServiceRef {
    pub(crate) fn open_with_drop_hook<T, F>(
        route: &'static str,
        provider: Arc<dyn DnsSdProvider>,
        capacity: usize,
        on_drop: Option<Box<dyn FnOnce() + Send>>,
        init: F,
    ) -> Result<Self, LeafError>
    where
        T: Send + 'static,
        F: FnOnce(*mut c_void) -> Result<RawServiceRef, LeafError>,
    {
        let mut cb_box = CallbackBox::<T>::new(route, capacity);
        if let Some(hook) = on_drop {
            cb_box = cb_box.with_on_drop(hook);
        }
        let (context_guard, raw_ctx) = OwnedContext::from_box(Box::new(cb_box));
        let sd_ref = init(raw_ctx)?;
        Ok(Self {
            sd_ref: Some(sd_ref),
            provider,
            context: Some(context_guard),
        })
    }

    pub(crate) fn sock_fd(&self, route: &'static str) -> Result<ServiceFd, LeafError> {
        let Some(raw) = self.sd_ref.as_ref() else {
            return Err(LeafError::closed(route, "mDNS handle closed"));
        };
        self.provider.sock_fd(route, raw)
    }

    pub(crate) fn process_result(&self, route: &'static str) -> Result<(), LeafError> {
        let Some(raw) = self.sd_ref.as_ref() else {
            return Err(LeafError::closed(route, "mDNS handle closed"));
        };
        self.provider.process_result(route, raw)
    }

    fn raw_ref(&self) -> Option<&RawServiceRef> {
        self.sd_ref.as_ref()
    }

    pub(crate) fn pop_ready<T: Send + 'static>(
        &mut self,
        route: &'static str,
    ) -> Option<Result<T, LeafError>> {
        self.context
            .as_mut()
            .and_then(OwnedContext::as_mut::<T>)
            .and_then(|cb| cb.queue_mut().pop_ready(route))
    }
}

impl Drop for OwnedServiceRef {
    fn drop(&mut self) {
        if let Some(sd_ref) = self.sd_ref.take() {
            self.provider.deallocate(sd_ref);
        }
        drop(self.context.take());
    }
}

/// Weak generational token identifying an opened mDNS operation handle.
#[derive(Clone, Debug)]
pub struct CallbackToken {
    id: i64,
    alive: Weak<AtomicBool>,
}

impl CallbackToken {
    /// Return the handle id assigned to this operation.
    pub fn id(&self) -> i64 {
        self.id
    }

    /// Return `true` only while this operation remains open and un-reset.
    pub fn is_alive(&self) -> bool {
        self.alive
            .upgrade()
            .is_some_and(|flag| flag.load(Ordering::Acquire))
    }
}

#[cfg(unix)]
struct WakePipe {
    read_fd: ServiceFd,
    write_fd: ServiceFd,
}

#[cfg(unix)]
impl WakePipe {
    fn new(route: &'static str) -> Result<Self, LeafError> {
        let (read_fd, write_fd) = faber_channel_wire::sys::make_wake_pipe()
            .map_err(|err| LeafError::from_io(route, "", &err))?;
        Ok(Self { read_fd, write_fd })
    }

    fn read_fd(&self) -> ServiceFd {
        self.read_fd
    }

    fn signal(&self) {
        faber_channel_wire::sys::trigger_wake(self.write_fd);
    }
}

#[cfg(unix)]
impl Drop for WakePipe {
    fn drop(&mut self) {
        faber_channel_wire::sys::close_fd(self.read_fd);
        faber_channel_wire::sys::close_fd(self.write_fd);
    }
}

#[cfg(not(unix))]
struct WakePipe;

#[cfg(not(unix))]
impl WakePipe {
    fn new(_route: &'static str) -> Result<Self, LeafError> {
        Ok(Self)
    }

    fn signal(&self) {}
}

struct SlotState {
    closed: bool,
    in_wait: bool,
    owned_ref: Option<OwnedServiceRef>,
}

struct OperationSlot<T> {
    alive: Arc<AtomicBool>,
    wake: WakePipe,
    state: Mutex<SlotState>,
    _marker: std::marker::PhantomData<fn() -> T>,
}

impl<T> OperationSlot<T> {
    fn new(route: &'static str, owned_ref: OwnedServiceRef) -> Result<Self, LeafError> {
        let wake = WakePipe::new(route)?;
        Ok(Self {
            alive: Arc::new(AtomicBool::new(true)),
            wake,
            state: Mutex::new(SlotState {
                closed: false,
                in_wait: false,
                owned_ref: Some(owned_ref),
            }),
            _marker: std::marker::PhantomData,
        })
    }
}

trait CloseableSlot: Send + Sync {
    fn close_and_take_owned(&self) -> Option<OwnedServiceRef>;
    fn alive_weak(&self) -> Weak<AtomicBool>;
}

impl<T: Send + 'static> CloseableSlot for OperationSlot<T> {
    fn close_and_take_owned(&self) -> Option<OwnedServiceRef> {
        self.alive.store(false, Ordering::Release);
        let (to_drop, should_wake) = {
            let mut state = lock_unpoisoned(&self.state);
            state.closed = true;
            let owned = state.owned_ref.take();
            let wake = state.in_wait;
            (owned, wake)
        };
        if should_wake {
            self.wake.signal();
        }
        to_drop
    }

    fn alive_weak(&self) -> Weak<AtomicBool> {
        Arc::downgrade(&self.alive)
    }
}

struct RegistryEntry {
    closeable: Arc<dyn CloseableSlot>,
    typed: Arc<dyn Any + Send + Sync>,
}

fn lookup_slot<T: Send + 'static>(
    id: i64,
    route: &'static str,
) -> Result<Arc<OperationSlot<T>>, LeafError> {
    let typed = with_registry_if_init(|map| map.get(&id).map(|entry| Arc::clone(&entry.typed)))
        .flatten()
        .ok_or_else(|| LeafError::closed(route, "mDNS handle closed"))?;
    typed
        .downcast::<OperationSlot<T>>()
        .map_err(|_| LeafError::invalid_argument(route, "mDNS handle kind mismatch"))
}

/// Open and register a new mDNS operation handle with bounded callback queue `capacity`.
///
/// Allocates the wake pipe and heap callback context first, invokes `init(context_ptr)` outside
/// any registry or slot lock, and binds the returned [`RawServiceRef`] into the handle table.
///
/// # Errors
///
/// Returns [`LeafError`] if wake-pipe creation fails or `init` returns an error.
pub fn open_operation<T, F>(
    route: &'static str,
    provider: Arc<dyn DnsSdProvider>,
    capacity: usize,
    init: F,
) -> Result<i64, LeafError>
where
    T: Send + 'static,
    F: FnOnce(*mut c_void) -> Result<RawServiceRef, LeafError>,
{
    open_operation_with_drop_hook::<T, F>(route, provider, capacity, None, init)
}

/// Open and register a new mDNS operation handle with an optional context drop hook for testing.
///
/// # Errors
///
/// Returns [`LeafError`] if wake-pipe creation fails or `init` returns an error.
pub fn open_operation_with_drop_hook<T, F>(
    route: &'static str,
    provider: Arc<dyn DnsSdProvider>,
    capacity: usize,
    on_drop: Option<Box<dyn FnOnce() + Send>>,
    init: F,
) -> Result<i64, LeafError>
where
    T: Send + 'static,
    F: FnOnce(*mut c_void) -> Result<RawServiceRef, LeafError>,
{
    let mut cb_box = CallbackBox::<T>::new(route, capacity);
    if let Some(hook) = on_drop {
        cb_box = cb_box.with_on_drop(hook);
    }
    let (context_guard, raw_ctx) = OwnedContext::from_box(Box::new(cb_box));
    let sd_ref = init(raw_ctx)?;
    let owned_ref = OwnedServiceRef {
        sd_ref: Some(sd_ref),
        provider,
        context: Some(context_guard),
    };
    let slot = Arc::new(OperationSlot::<T>::new(route, owned_ref)?);
    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let entry = RegistryEntry {
        closeable: Arc::clone(&slot) as Arc<dyn CloseableSlot>,
        typed: slot,
    };
    insert_registry_entry(id, entry);
    Ok(id)
}

struct WaitGuard<'a, T: Send + 'static> {
    slot: &'a OperationSlot<T>,
    owned_ref: Option<OwnedServiceRef>,
    close_on_exit: bool,
    finished: bool,
}

impl<T: Send + 'static> WaitGuard<'_, T> {
    fn finish_ok(&mut self) -> bool {
        self.finished = true;
        let (was_closed, to_drop) = {
            let mut state = lock_unpoisoned(&self.slot.state);
            state.in_wait = false;
            if state.closed {
                self.slot.alive.store(false, Ordering::Release);
                (true, self.owned_ref.take())
            } else {
                if let Some(owned) = self.owned_ref.take() {
                    state.owned_ref = Some(owned);
                }
                (false, None)
            }
        };
        drop(to_drop);
        was_closed
    }
}

impl<T: Send + 'static> Drop for WaitGuard<'_, T> {
    fn drop(&mut self) {
        if self.finished {
            return;
        }
        let to_drop = {
            let mut state = lock_unpoisoned(&self.slot.state);
            state.in_wait = false;
            if self.close_on_exit {
                state.closed = true;
                self.slot.alive.store(false, Ordering::Release);
            }
            if state.closed {
                self.owned_ref.take()
            } else {
                if let Some(owned) = self.owned_ref.take() {
                    state.owned_ref = Some(owned);
                }
                None
            }
        };
        drop(to_drop);
    }
}

#[cfg(unix)]
enum PollOutcome {
    Wake,
    SockReadable { hangup: bool },
    SockDisconnected,
    Timeout,
}

#[cfg(unix)]
fn poll_once(
    sock_fd: ServiceFd,
    wake_read_fd: ServiceFd,
    timeout_ms: c_int,
    route: &'static str,
) -> Result<PollOutcome, LeafError> {
    let mut fds = [
        libc::pollfd {
            fd: wake_read_fd,
            events: libc::POLLIN,
            revents: 0,
        },
        libc::pollfd {
            fd: sock_fd,
            events: libc::POLLIN,
            revents: 0,
        },
    ];
    // SAFETY: `fds` points to 2 initialized `pollfd` entries for the duration of `poll`.
    let rc = unsafe { libc::poll(fds.as_mut_ptr(), 2, timeout_ms) };
    if rc < 0 {
        let err = std::io::Error::last_os_error();
        if err.kind() == std::io::ErrorKind::Interrupted {
            return Ok(PollOutcome::Timeout);
        }
        return Err(LeafError::from_io(route, "", &err));
    }
    if rc == 0 {
        return Ok(PollOutcome::Timeout);
    }
    if fds[0].revents & (libc::POLLIN | libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
        faber_channel_wire::sys::drain_wake(wake_read_fd);
        return Ok(PollOutcome::Wake);
    }
    let sock_revents = fds[1].revents;
    if sock_revents & libc::POLLNVAL != 0 {
        return Ok(PollOutcome::SockDisconnected);
    }
    if sock_revents & libc::POLLIN != 0 {
        return Ok(PollOutcome::SockReadable {
            hangup: (sock_revents & (libc::POLLERR | libc::POLLHUP)) != 0,
        });
    }
    if sock_revents & (libc::POLLERR | libc::POLLHUP) != 0 {
        return Ok(PollOutcome::SockDisconnected);
    }
    Ok(PollOutcome::Timeout)
}

#[cfg(unix)]
fn poll_wait_loop<T: Send + 'static>(
    route: &'static str,
    id: i64,
    slot: &OperationSlot<T>,
    guard: &mut WaitGuard<'_, T>,
    timeout: Duration,
) -> Result<T, LeafError> {
    let sock_fd = {
        let Some(owned) = guard.owned_ref.as_ref() else {
            guard.close_on_exit = true;
            return Err(LeafError::closed(route, "mDNS handle closed"));
        };
        let Some(raw) = owned.raw_ref() else {
            guard.close_on_exit = true;
            return Err(LeafError::closed(route, "mDNS handle closed"));
        };
        match owned.provider.sock_fd(route, raw) {
            Ok(fd) => fd,
            Err(err) => {
                guard.close_on_exit = true;
                return Err(err);
            }
        }
    };

    let start = Instant::now();
    let deadline = start.checked_add(timeout).unwrap_or(start);
    let mut polled_once = false;

    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if polled_once && remaining.is_zero() {
            if guard.finish_ok() {
                drop(remove_registry_entry(id));
                return Err(LeafError::closed(route, "mDNS handle closed"));
            }
            return Err(LeafError::with_kind_and_path(
                LeafErrorKind::TimedOut,
                route,
                "",
                "mDNS wait timed out",
            ));
        }
        let poll_ms: c_int = if remaining.is_zero() {
            0
        } else {
            let millis = remaining.as_nanos().saturating_add(999_999) / 1_000_000;
            i32::try_from(millis.max(1)).unwrap_or(i32::MAX)
        };
        polled_once = true;

        let outcome = match poll_once(sock_fd, slot.wake.read_fd(), poll_ms, route) {
            Ok(outcome) => outcome,
            Err(err) => {
                guard.close_on_exit = true;
                return Err(err);
            }
        };
        match outcome {
            PollOutcome::Wake => {
                guard.close_on_exit = true;
                return Err(LeafError::closed(route, "mDNS handle closed"));
            }
            PollOutcome::SockDisconnected => {
                guard.close_on_exit = true;
                return Err(LeafError::unavailable(route, "mDNS service disconnected"));
            }
            PollOutcome::Timeout => {}
            PollOutcome::SockReadable { hangup } => {
                let process_res = {
                    let Some(owned) = guard.owned_ref.as_ref() else {
                        guard.close_on_exit = true;
                        return Err(LeafError::closed(route, "mDNS handle closed"));
                    };
                    let Some(raw) = owned.raw_ref() else {
                        guard.close_on_exit = true;
                        return Err(LeafError::closed(route, "mDNS handle closed"));
                    };
                    owned.provider.process_result(route, raw)
                };
                if let Err(err) = process_res {
                    guard.close_on_exit = true;
                    return Err(err);
                }
                if let Some(ready) = guard
                    .owned_ref
                    .as_mut()
                    .and_then(|owned| owned.pop_ready::<T>(route))
                {
                    match ready {
                        Ok(item) => {
                            if guard.finish_ok() {
                                drop(remove_registry_entry(id));
                                return Err(LeafError::closed(route, "mDNS handle closed"));
                            }
                            return Ok(item);
                        }
                        Err(err) => {
                            guard.close_on_exit = true;
                            return Err(err);
                        }
                    }
                }
                if hangup {
                    guard.close_on_exit = true;
                    return Err(LeafError::unavailable(route, "mDNS service disconnected"));
                }
            }
        }
    }
}

#[cfg(not(unix))]
fn poll_wait_loop<T: Send + 'static>(
    route: &'static str,
    _id: i64,
    _slot: &OperationSlot<T>,
    guard: &mut WaitGuard<'_, T>,
    _timeout: Duration,
) -> Result<T, LeafError> {
    guard.close_on_exit = true;
    Err(LeafError::unavailable(
        route,
        "mDNS wait unavailable on this platform",
    ))
}

/// Wait up to `timeout` for the next owned observation on handle `id`.
///
/// Never holds the registry lock or slot lock across `poll`, `DNSServiceProcessResult`, callbacks,
/// or `DNSServiceRefDeallocate`.
///
/// # Errors
///
/// Returns [`LeafErrorKind::Closed`] if the handle was closed or reset,
/// [`LeafErrorKind::TimedOut`] on timeout, [`LeafErrorKind::Unavailable`] on daemon disconnect,
/// [`LeafErrorKind::InvalidArgument`] on concurrent wait or handle type mismatch, or
/// [`LeafErrorKind::Io`] on callback panic, queue overflow, or OS poll failure.
pub fn wait_next<T: Send + 'static>(
    route: &'static str,
    id: i64,
    timeout: Duration,
) -> Result<T, LeafError> {
    let slot = lookup_slot::<T>(id, route)?;
    let mut guard = {
        let mut state = lock_unpoisoned(&slot.state);
        if state.closed {
            return Err(LeafError::closed(route, "mDNS handle closed"));
        }
        if state.in_wait {
            return Err(LeafError::invalid_argument(
                route,
                "concurrent wait on mDNS handle",
            ));
        }
        if let Some(owned) = state.owned_ref.as_mut()
            && let Some(ready) = owned.pop_ready::<T>(route)
        {
            match ready {
                Ok(item) => return Ok(item),
                Err(err) => {
                    state.closed = true;
                    slot.alive.store(false, Ordering::Release);
                    let to_drop = state.owned_ref.take();
                    drop(state);
                    drop(to_drop);
                    drop(remove_registry_entry(id));
                    return Err(err);
                }
            }
        }
        let Some(owned) = state.owned_ref.take() else {
            state.closed = true;
            slot.alive.store(false, Ordering::Release);
            return Err(LeafError::closed(route, "mDNS handle closed"));
        };
        state.in_wait = true;
        WaitGuard {
            slot: &slot,
            owned_ref: Some(owned),
            close_on_exit: false,
            finished: false,
        }
    };

    let result = poll_wait_loop(route, id, &slot, &mut guard, timeout);
    let closed_on_exit = guard.close_on_exit;
    drop(guard);
    if closed_on_exit {
        drop(remove_registry_entry(id));
    }
    result
}

/// Close and deallocate handle `id` if present. Idempotent for already-closed or unknown ids.
pub fn close_handle(id: i64) {
    if let Some(entry) = remove_registry_entry(id) {
        let owned = entry.closeable.close_and_take_owned();
        drop(owned);
    }
}

/// Serve `caelum:mdns_close(id)` idempotently across all mDNS handle types.
///
/// # Errors
///
/// Returns [`LeafErrorKind::InvalidArgument`] when `id` is missing or not an integer.
pub fn close_route(args: &[Arg]) -> Result<Reply, LeafError> {
    const ROUTE: &str = "caelum:mdns_close";
    let id = super::expect_int(ROUTE, args, 0, "id")?;
    close_handle(id);
    Ok(Reply::Unit)
}

/// Return a weak generational [`CallbackToken`] for a live handle `id`, if present.
pub fn handle_token(id: i64) -> Option<CallbackToken> {
    with_registry_if_init(|map| {
        map.get(&id).map(|entry| CallbackToken {
            id,
            alive: entry.closeable.alive_weak(),
        })
    })
    .flatten()
}

/// Return the number of currently registered mDNS handles without initializing the registry.
pub fn active_handle_count() -> usize {
    with_registry_if_init(|map| map.len()).unwrap_or(0)
}

/// Close and deallocate every registered mDNS handle, waking any active waiters.
///
/// Performs zero library loading, socket creation, or provider work when no mDNS handles have
/// been created.
pub fn reset_handles() {
    let entries: Vec<RegistryEntry> =
        with_registry_if_init(|map| map.drain().map(|(_, entry)| entry).collect())
            .unwrap_or_default();
    if entries.is_empty() {
        return;
    }
    let mut to_drop = Vec::with_capacity(entries.len());
    for entry in entries {
        if let Some(owned) = entry.closeable.close_and_take_owned() {
            to_drop.push(owned);
        }
    }
    drop(to_drop);
}
