use super::{
    CallbackToken, DnsSdProvider, DnsServiceBrowseReply, DnsServiceErrorType, DnsServiceFlags,
    DnsServiceQueryRecordReply, DnsServiceRef, DnsServiceRegisterReply, DnsServiceResolveReply,
    K_DNS_SERVICE_CLASS_IN, K_DNS_SERVICE_ERR_ALREADY_REGISTERED, K_DNS_SERVICE_ERR_BAD_FLAGS,
    K_DNS_SERVICE_ERR_BAD_INTERFACE_INDEX, K_DNS_SERVICE_ERR_BAD_PARAM,
    K_DNS_SERVICE_ERR_BAD_REFERENCE, K_DNS_SERVICE_ERR_BAD_STATE, K_DNS_SERVICE_ERR_INVALID,
    K_DNS_SERVICE_ERR_NAME_CONFLICT, K_DNS_SERVICE_ERR_NO_ERROR, K_DNS_SERVICE_ERR_NO_MEMORY,
    K_DNS_SERVICE_ERR_NO_SUCH_NAME, K_DNS_SERVICE_ERR_NO_SUCH_RECORD,
    K_DNS_SERVICE_ERR_NOT_INITIALIZED, K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
    K_DNS_SERVICE_ERR_TIMEOUT, K_DNS_SERVICE_ERR_UNKNOWN, K_DNS_SERVICE_ERR_UNSUPPORTED,
    K_DNS_SERVICE_TYPE_A, MAX_TIMEOUT_MS, ObservationQueue, RawServiceRef, ServiceFd,
    active_handle_count, close_handle, handle_token, load_system_provider, map_dns_sd_error,
    open_operation, open_operation_with_drop_hook, reset_handles, resolve_dns_sd_table,
    run_ffi_callback, system_load_count, validate_interface_index, validate_timeout_ms, wait_next,
};
use crate::tcp;
use crate::{Arg, LeafErrorKind, Reply};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const TEST_ROUTE: &str = "caelum:mdns_test";

#[derive(Debug, Clone, PartialEq, Eq)]
struct OwnedObservation {
    name: String,
    payload: Vec<u8>,
}

struct TestPipe {
    read_fd: ServiceFd,
    write_fd: Mutex<Option<ServiceFd>>,
}

impl TestPipe {
    fn new() -> Self {
        let (read_fd, write_fd) = faber_channel_wire::sys::make_wake_pipe().expect("wake pipe");
        Self {
            read_fd,
            write_fd: Mutex::new(Some(write_fd)),
        }
    }

    fn signal(&self) {
        let guard = self.write_fd.lock().expect("write_fd lock");
        if let Some(fd) = *guard {
            faber_channel_wire::sys::trigger_wake(fd);
        }
    }

    fn close_write_end(&self) {
        let mut guard = self.write_fd.lock().expect("write_fd lock");
        if let Some(fd) = guard.take() {
            faber_channel_wire::sys::close_fd(fd);
        }
    }

    fn drain_read_end(&self) {
        faber_channel_wire::sys::drain_wake(self.read_fd);
    }
}

impl Drop for TestPipe {
    fn drop(&mut self) {
        faber_channel_wire::sys::close_fd(self.read_fd);
        self.close_write_end();
    }
}

type ProcessAction = Box<dyn FnMut(*mut c_void) -> Result<(), super::LeafError> + Send>;

struct FakeRefEntry {
    pipe: Arc<TestPipe>,
    context: *mut c_void,
    actions: Vec<ProcessAction>,
    deallocated: bool,
}

// SAFETY: `context` points to a `CallbackBox<T>` only touched synchronously inside
// `process_result` on the exclusive waiter thread.
unsafe impl Send for FakeRefEntry {}

struct FakeDnsSdProvider {
    refs: Mutex<HashMap<usize, FakeRefEntry>>,
    next_ptr: AtomicUsize,
    sock_fd_calls: AtomicUsize,
    process_calls: AtomicUsize,
    deallocate_calls: AtomicUsize,
    deallocate_counts: Mutex<HashMap<usize, usize>>,
    drop_log: Mutex<Vec<&'static str>>,
}

impl FakeDnsSdProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            refs: Mutex::new(HashMap::new()),
            next_ptr: AtomicUsize::new(0x1000),
            sock_fd_calls: AtomicUsize::new(0),
            process_calls: AtomicUsize::new(0),
            deallocate_calls: AtomicUsize::new(0),
            deallocate_counts: Mutex::new(HashMap::new()),
            drop_log: Mutex::new(Vec::new()),
        })
    }

    fn register_ref(
        &self,
        pipe: Arc<TestPipe>,
        context: *mut c_void,
        actions: Vec<ProcessAction>,
    ) -> RawServiceRef {
        let key = self.next_ptr.fetch_add(16, Ordering::Relaxed);
        let mut refs = self.refs.lock().expect("refs lock");
        refs.insert(
            key,
            FakeRefEntry {
                pipe,
                context,
                actions,
                deallocated: false,
            },
        );
        RawServiceRef::new(key as DnsServiceRef).expect("non-null fake ref")
    }

    fn deallocate_count_for(&self, key: usize) -> usize {
        self.deallocate_counts
            .lock()
            .expect("deallocate_counts lock")
            .get(&key)
            .copied()
            .unwrap_or(0)
    }

    fn all_deallocated_once(&self) -> bool {
        let refs = self.refs.lock().expect("refs lock");
        let counts = self.deallocate_counts.lock().expect("counts lock");
        !refs.is_empty()
            && refs
                .keys()
                .all(|key| counts.get(key).copied().unwrap_or(0) == 1)
    }

    fn take_drop_log(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.drop_log.lock().expect("drop_log lock"))
    }
}

impl DnsSdProvider for FakeDnsSdProvider {
    fn query_record(
        &self,
        route: &'static str,
        _interface_index: u32,
        _fullname: &CStr,
        _rrtype: u16,
        _rrclass: u16,
        _callback: DnsServiceQueryRecordReply,
        _context: *mut c_void,
    ) -> Result<RawServiceRef, super::LeafError> {
        Err(super::LeafError::unavailable(
            route,
            "query_record not configured in base fake provider",
        ))
    }

    fn browse(
        &self,
        route: &'static str,
        _interface_index: u32,
        _regtype: &CStr,
        _domain: &CStr,
        _callback: DnsServiceBrowseReply,
        _context: *mut c_void,
    ) -> Result<RawServiceRef, super::LeafError> {
        Err(super::LeafError::unavailable(
            route,
            "browse not configured in base fake provider",
        ))
    }

    fn resolve(
        &self,
        route: &'static str,
        _interface_index: u32,
        _name: &CStr,
        _regtype: &CStr,
        _domain: &CStr,
        _callback: DnsServiceResolveReply,
        _context: *mut c_void,
    ) -> Result<RawServiceRef, super::LeafError> {
        Err(super::LeafError::unavailable(
            route,
            "resolve not configured in base fake provider",
        ))
    }

    fn register(
        &self,
        route: &'static str,
        _flags: DnsServiceFlags,
        _interface_index: u32,
        _name: &CStr,
        _regtype: &CStr,
        _domain: &CStr,
        _port_be: u16,
        _txt_record: &[u8],
        _callback: DnsServiceRegisterReply,
        _context: *mut c_void,
    ) -> Result<RawServiceRef, super::LeafError> {
        Err(super::LeafError::unavailable(
            route,
            "register not configured in base fake provider",
        ))
    }

    fn sock_fd(
        &self,
        route: &'static str,
        sd_ref: &RawServiceRef,
    ) -> Result<ServiceFd, super::LeafError> {
        self.sock_fd_calls.fetch_add(1, Ordering::Relaxed);
        let key = sd_ref.as_ptr() as usize;
        let refs = self.refs.lock().expect("refs lock");
        let entry = refs
            .get(&key)
            .ok_or_else(|| super::LeafError::closed(route, "unknown fake ref"))?;
        Ok(entry.pipe.read_fd)
    }

    fn process_result(
        &self,
        _route: &'static str,
        sd_ref: &RawServiceRef,
    ) -> Result<(), super::LeafError> {
        self.process_calls.fetch_add(1, Ordering::Relaxed);
        let key = sd_ref.as_ptr() as usize;
        let (pipe, context, action) = {
            let mut refs = self.refs.lock().expect("refs lock");
            let entry = refs.get_mut(&key).expect("registered fake ref");
            assert!(!entry.deallocated, "process_result called after deallocate");
            let action = if entry.actions.is_empty() {
                None
            } else {
                Some(entry.actions.remove(0))
            };
            (Arc::clone(&entry.pipe), entry.context, action)
        };
        pipe.drain_read_end();
        if let Some(mut act) = action {
            act(context)
        } else {
            Ok(())
        }
    }

    fn deallocate(&self, sd_ref: RawServiceRef) {
        self.deallocate_calls.fetch_add(1, Ordering::Relaxed);
        let key = sd_ref.as_ptr() as usize;
        self.drop_log
            .lock()
            .expect("drop_log lock")
            .push("deallocate");
        {
            let mut counts = self.deallocate_counts.lock().expect("counts lock");
            let count = counts.entry(key).or_insert(0);
            *count += 1;
        }
        let mut refs = self.refs.lock().expect("refs lock");
        if let Some(entry) = refs.get_mut(&key) {
            entry.deallocated = true;
        }
    }
}

#[test]
fn zero_provider_work_on_ordinary_tcp_udp_and_reset() {
    let _guard = crate::test_support::handle_table_guard();
    tcp::reset_handles();
    let loads_before = system_load_count();
    let provider = FakeDnsSdProvider::new();

    let Reply::Int(listener_id) = tcp::serve("caelum:ausculta", &[Arg::Int(0)])
        .expect("tcp route")
        .expect("tcp listen")
    else {
        panic!("expected listener id");
    };
    let Reply::Int(udp_a) = tcp::serve(
        "caelum:udp_bind",
        &[Arg::Str("127.0.0.1".to_owned()), Arg::Int(0)],
    )
    .expect("udp route")
    .expect("udp bind a") else {
        panic!("expected udp id");
    };
    let Reply::Int(udp_b) = tcp::serve(
        "caelum:udp_bind",
        &[Arg::Str("127.0.0.1".to_owned()), Arg::Int(0)],
    )
    .expect("udp route")
    .expect("udp bind b") else {
        panic!("expected udp id");
    };
    let Reply::Int(port_b) = tcp::serve("caelum:portus", &[Arg::Int(udp_b)])
        .expect("portus route")
        .expect("udp port b")
    else {
        panic!("expected udp port");
    };
    tcp::serve(
        "caelum:udp_send_to",
        &[
            Arg::Int(udp_a),
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(port_b),
            Arg::Bytes(b"hi".to_vec()),
        ],
    )
    .expect("udp send_to")
    .expect("send ok");
    tcp::serve("caelum:udp_recv_from", &[Arg::Int(udp_b), Arg::Int(16)])
        .expect("udp recv_from")
        .expect("recv ok");

    assert_eq!(active_handle_count(), 0);
    tcp::reset_handles();

    assert_eq!(system_load_count(), loads_before);
    assert_eq!(provider.sock_fd_calls.load(Ordering::Relaxed), 0);
    assert_eq!(provider.process_calls.load(Ordering::Relaxed), 0);
    assert_eq!(provider.deallocate_calls.load(Ordering::Relaxed), 0);
    assert_eq!(active_handle_count(), 0);

    // Existing TCP/UDP handles were reset cleanly by `tcp::reset_handles()`.
    let tcp_err = tcp::serve("caelum:portus", &[Arg::Int(listener_id)])
        .expect("portus route")
        .expect_err("tcp listener closed");
    assert_eq!(tcp_err.kind(), LeafErrorKind::Closed);
    let udp_err = tcp::serve("caelum:portus", &[Arg::Int(udp_a)])
        .expect("portus route")
        .expect_err("udp socket closed");
    assert_eq!(udp_err.kind(), LeafErrorKind::Closed);
}

#[test]
fn interface_index_and_timeout_validation() {
    for bad in [0, -1, i64::MIN, i64::from(u32::MAX) + 1] {
        let err = validate_interface_index(TEST_ROUTE, bad).expect_err("invalid index");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument, "index {bad}");
    }
    assert_eq!(validate_interface_index(TEST_ROUTE, 1).expect("1"), 1);
    assert_eq!(validate_interface_index(TEST_ROUTE, 42).expect("42"), 42);
    assert_eq!(
        validate_interface_index(TEST_ROUTE, i64::from(u32::MAX)).expect("u32::MAX"),
        u32::MAX
    );

    for bad in [-1, i64::MIN, MAX_TIMEOUT_MS + 1] {
        let err = validate_timeout_ms(TEST_ROUTE, bad).expect_err("invalid timeout");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument, "timeout {bad}");
    }
    assert_eq!(
        validate_timeout_ms(TEST_ROUTE, 0).expect("0"),
        Duration::ZERO
    );
    assert_eq!(
        validate_timeout_ms(TEST_ROUTE, 150).expect("150"),
        Duration::from_millis(150)
    );
    assert_eq!(
        validate_timeout_ms(TEST_ROUTE, MAX_TIMEOUT_MS).expect("max"),
        Duration::from_millis(u64::try_from(MAX_TIMEOUT_MS).expect("non-negative"))
    );
}

unsafe extern "C" fn dummy_query_record(
    sd_ref: *mut DnsServiceRef,
    _flags: DnsServiceFlags,
    _interface_index: u32,
    _fullname: *const c_char,
    _rrtype: u16,
    _rrclass: u16,
    _callback: DnsServiceQueryRecordReply,
    _context: *mut c_void,
) -> DnsServiceErrorType {
    // SAFETY: Caller passes a valid non-null out-pointer `sd_ref`.
    unsafe {
        *sd_ref = 0x3000 as DnsServiceRef;
    }
    K_DNS_SERVICE_ERR_NO_ERROR
}

unsafe extern "C" fn dummy_query_callback(
    _sd_ref: DnsServiceRef,
    _flags: DnsServiceFlags,
    _interface_index: u32,
    _error_code: DnsServiceErrorType,
    _fullname: *const c_char,
    _rrtype: u16,
    _rrclass: u16,
    _rdlen: u16,
    _rdata: *const c_void,
    _ttl: u32,
    _context: *mut c_void,
) {
}

unsafe extern "C" fn dummy_browse(
    sd_ref: *mut DnsServiceRef,
    _flags: DnsServiceFlags,
    _interface_index: u32,
    _regtype: *const c_char,
    _domain: *const c_char,
    _callback: DnsServiceBrowseReply,
    _context: *mut c_void,
) -> DnsServiceErrorType {
    // SAFETY: Caller passes a valid non-null out-pointer `sd_ref`.
    unsafe {
        *sd_ref = 0x3010 as DnsServiceRef;
    }
    K_DNS_SERVICE_ERR_NO_ERROR
}

unsafe extern "C" fn dummy_browse_callback(
    _sd_ref: DnsServiceRef,
    _flags: DnsServiceFlags,
    _interface_index: u32,
    _error_code: DnsServiceErrorType,
    _service_name: *const c_char,
    _regtype: *const c_char,
    _reply_domain: *const c_char,
    _context: *mut c_void,
) {
}

unsafe extern "C" fn dummy_resolve(
    sd_ref: *mut DnsServiceRef,
    _flags: DnsServiceFlags,
    _interface_index: u32,
    _name: *const c_char,
    _regtype: *const c_char,
    _domain: *const c_char,
    _callback: DnsServiceResolveReply,
    _context: *mut c_void,
) -> DnsServiceErrorType {
    // SAFETY: Caller passes a valid non-null out-pointer `sd_ref`.
    unsafe {
        *sd_ref = 0x3020 as DnsServiceRef;
    }
    K_DNS_SERVICE_ERR_NO_ERROR
}

unsafe extern "C" fn dummy_resolve_callback(
    _sd_ref: DnsServiceRef,
    _flags: DnsServiceFlags,
    _interface_index: u32,
    _error_code: DnsServiceErrorType,
    _fullname: *const c_char,
    _hosttarget: *const c_char,
    _port: u16,
    _txt_len: u16,
    _txt_record: *const u8,
    _context: *mut c_void,
) {
}

unsafe extern "C" fn dummy_register(
    sd_ref: *mut DnsServiceRef,
    _flags: DnsServiceFlags,
    _interface_index: u32,
    _name: *const c_char,
    _regtype: *const c_char,
    _domain: *const c_char,
    _host: *const c_char,
    _port: u16,
    _txt_len: u16,
    _txt_record: *const c_void,
    _callback: DnsServiceRegisterReply,
    _context: *mut c_void,
) -> DnsServiceErrorType {
    // SAFETY: Caller passes a valid non-null out-pointer `sd_ref`.
    unsafe {
        *sd_ref = 0x3030 as DnsServiceRef;
    }
    K_DNS_SERVICE_ERR_NO_ERROR
}

unsafe extern "C" fn dummy_register_callback(
    _sd_ref: DnsServiceRef,
    _flags: DnsServiceFlags,
    _error_code: DnsServiceErrorType,
    _name: *const c_char,
    _regtype: *const c_char,
    _domain: *const c_char,
    _context: *mut c_void,
) {
}

unsafe extern "C" fn dummy_sock_fd(_sd_ref: DnsServiceRef) -> c_int {
    7
}

unsafe extern "C" fn dummy_process_result(_sd_ref: DnsServiceRef) -> DnsServiceErrorType {
    K_DNS_SERVICE_ERR_NO_ERROR
}

unsafe extern "C" fn dummy_deallocate(_sd_ref: DnsServiceRef) {}

#[test]
fn unavailable_provider_missing_symbols_and_error_mapping() {
    let _guard = crate::test_support::handle_table_guard();
    let required = [
        "DNSServiceQueryRecord",
        "DNSServiceBrowse",
        "DNSServiceResolve",
        "DNSServiceRegister",
        "DNSServiceRefSockFD",
        "DNSServiceProcessResult",
        "DNSServiceRefDeallocate",
    ];
    for missing in required {
        // SAFETY: Test symbol table returns pointers to `dummy_*` C ABI functions.
        let err = unsafe {
            resolve_dns_sd_table(TEST_ROUTE, |sym| {
                let name = sym.to_str().expect("utf8");
                if name == missing {
                    return None;
                }
                match name {
                    "DNSServiceQueryRecord" => Some(dummy_query_record as *const c_void),
                    "DNSServiceBrowse" => Some(dummy_browse as *const c_void),
                    "DNSServiceResolve" => Some(dummy_resolve as *const c_void),
                    "DNSServiceRegister" => Some(dummy_register as *const c_void),
                    "DNSServiceRefSockFD" => Some(dummy_sock_fd as *const c_void),
                    "DNSServiceProcessResult" => Some(dummy_process_result as *const c_void),
                    "DNSServiceRefDeallocate" => Some(dummy_deallocate as *const c_void),
                    _ => None,
                }
            })
        };
        let err = match err {
            Ok(_) => panic!("missing symbol {missing} must fail"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), LeafErrorKind::Unavailable, "missing {missing}");
    }

    // SAFETY: All returned pointers match the `dns_sd.h` C ABI signatures above.
    let table = unsafe {
        resolve_dns_sd_table(TEST_ROUTE, |sym| match sym.to_str().expect("utf8") {
            "DNSServiceQueryRecord" => Some(dummy_query_record as *const c_void),
            "DNSServiceBrowse" => Some(dummy_browse as *const c_void),
            "DNSServiceResolve" => Some(dummy_resolve as *const c_void),
            "DNSServiceRegister" => Some(dummy_register as *const c_void),
            "DNSServiceRefSockFD" => Some(dummy_sock_fd as *const c_void),
            "DNSServiceProcessResult" => Some(dummy_process_result as *const c_void),
            "DNSServiceRefDeallocate" => Some(dummy_deallocate as *const c_void),
            _ => None,
        })
    }
    .expect("complete table");
    let query_ref = table
        .query_record(
            TEST_ROUTE,
            1,
            c"printer.local.",
            K_DNS_SERVICE_TYPE_A,
            K_DNS_SERVICE_CLASS_IN,
            dummy_query_callback,
            std::ptr::null_mut(),
        )
        .expect("query_record");
    assert_eq!(query_ref.as_ptr() as usize, 0x3000);
    table.deallocate(query_ref);
    let browse_ref = table
        .browse(
            TEST_ROUTE,
            1,
            c"_http._tcp",
            c"local.",
            dummy_browse_callback,
            std::ptr::null_mut(),
        )
        .expect("browse");
    assert_eq!(browse_ref.as_ptr() as usize, 0x3010);
    table.deallocate(browse_ref);
    let resolve_ref = table
        .resolve(
            TEST_ROUTE,
            1,
            c"My Service",
            c"_http._tcp",
            c"local.",
            dummy_resolve_callback,
            std::ptr::null_mut(),
        )
        .expect("resolve");
    assert_eq!(resolve_ref.as_ptr() as usize, 0x3020);
    table.deallocate(resolve_ref);
    let register_ref = table
        .register(
            TEST_ROUTE,
            super::K_DNS_SERVICE_FLAGS_NO_AUTO_RENAME,
            1,
            c"My Service",
            c"_http._tcp",
            c"local.",
            8080u16.to_be(),
            b"\x07path=/a",
            dummy_register_callback,
            std::ptr::null_mut(),
        )
        .expect("register");
    assert_eq!(register_ref.as_ptr() as usize, 0x3030);
    table.deallocate(register_ref);
    let fake_ref = RawServiceRef::new(0x2000 as DnsServiceRef).expect("non-null");
    assert_eq!(table.sock_fd(TEST_ROUTE, &fake_ref).expect("fd"), 7);
    table
        .process_result(TEST_ROUTE, &fake_ref)
        .expect("process ok");
    table.deallocate(fake_ref);

    assert_eq!(
        map_dns_sd_error(TEST_ROUTE, K_DNS_SERVICE_ERR_NAME_CONFLICT).kind(),
        LeafErrorKind::AlreadyExists
    );
    assert_eq!(
        map_dns_sd_error(TEST_ROUTE, K_DNS_SERVICE_ERR_ALREADY_REGISTERED).kind(),
        LeafErrorKind::AlreadyExists
    );
    for code in [
        K_DNS_SERVICE_ERR_BAD_PARAM,
        K_DNS_SERVICE_ERR_BAD_FLAGS,
        K_DNS_SERVICE_ERR_INVALID,
        K_DNS_SERVICE_ERR_BAD_INTERFACE_INDEX,
    ] {
        assert_eq!(
            map_dns_sd_error(TEST_ROUTE, code).kind(),
            LeafErrorKind::InvalidArgument
        );
    }
    assert_eq!(
        map_dns_sd_error(TEST_ROUTE, K_DNS_SERVICE_ERR_NO_SUCH_NAME).kind(),
        LeafErrorKind::NotFound
    );
    assert_eq!(
        map_dns_sd_error(TEST_ROUTE, K_DNS_SERVICE_ERR_NO_SUCH_RECORD).kind(),
        LeafErrorKind::NotFound
    );
    for code in [
        K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
        K_DNS_SERVICE_ERR_UNSUPPORTED,
        K_DNS_SERVICE_ERR_NOT_INITIALIZED,
    ] {
        assert_eq!(
            map_dns_sd_error(TEST_ROUTE, code).kind(),
            LeafErrorKind::Unavailable
        );
    }
    assert_eq!(
        map_dns_sd_error(TEST_ROUTE, K_DNS_SERVICE_ERR_TIMEOUT).kind(),
        LeafErrorKind::TimedOut
    );
    for code in [
        K_DNS_SERVICE_ERR_UNKNOWN,
        K_DNS_SERVICE_ERR_NO_MEMORY,
        K_DNS_SERVICE_ERR_BAD_REFERENCE,
        K_DNS_SERVICE_ERR_BAD_STATE,
    ] {
        assert_eq!(map_dns_sd_error(TEST_ROUTE, code).kind(), LeafErrorKind::Io);
    }

    if cfg!(target_os = "macos") {
        assert!(load_system_provider(TEST_ROUTE).is_ok());
    } else if !cfg!(any(target_os = "macos", target_os = "linux")) {
        let err = match load_system_provider(TEST_ROUTE) {
            Ok(_) => panic!("expected unavailable"),
            Err(err) => err,
        };
        assert_eq!(err.kind(), LeafErrorKind::Unavailable);
    }
}

#[test]
fn normal_callback_delivery_copies_owned_bytes() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();
    let pipe = Arc::new(TestPipe::new());
    let mut ref_key = 0usize;

    let id = open_operation::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        16,
        |ctx| {
            let action: ProcessAction = Box::new(|cb_ctx| {
                // Simulate C pointers backed by short-lived buffers wiped immediately after callback.
                let cname = CString::new("printer.local").expect("cstring");
                let mut raw_bytes = b"\x05hello".to_vec();
                let name_ptr: *const c_char = cname.as_ptr();
                let data_ptr: *const u8 = raw_bytes.as_ptr();
                let data_len = raw_bytes.len();
                // SAFETY: `cb_ctx` is a valid `CallbackBox<OwnedObservation>` for this invocation.
                unsafe {
                    run_ffi_callback::<OwnedObservation, _>(cb_ctx, |queue| {
                        let copied_name = CStr::from_ptr(name_ptr).to_string_lossy().into_owned();
                        let copied_bytes = std::slice::from_raw_parts(data_ptr, data_len).to_vec();
                        queue.push(OwnedObservation {
                            name: copied_name,
                            payload: copied_bytes,
                        });
                    });
                }
                raw_bytes.fill(0xFF);
                drop(cname);
                drop(raw_bytes);
                Ok(())
            });
            let sd_ref = provider.register_ref(Arc::clone(&pipe), ctx, vec![action]);
            ref_key = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open operation");

    pipe.signal();
    let obs = wait_next::<OwnedObservation>(TEST_ROUTE, id, Duration::from_secs(1))
        .expect("observation received");
    assert_eq!(
        obs,
        OwnedObservation {
            name: "printer.local".to_owned(),
            payload: b"\x05hello".to_vec(),
        }
    );

    close_handle(id);
    assert_eq!(provider.deallocate_count_for(ref_key), 1);
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn daemon_disconnect_via_process_result_and_pollhup_deallocates_once() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();

    // Case A: `DNSServiceProcessResult` reports `ServiceNotRunning`.
    let pipe_a = Arc::new(TestPipe::new());
    let mut key_a = 0usize;
    let id_a = open_operation::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| {
            let action: ProcessAction = Box::new(|_| {
                Err(map_dns_sd_error(
                    TEST_ROUTE,
                    K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
                ))
            });
            let sd_ref = provider.register_ref(Arc::clone(&pipe_a), ctx, vec![action]);
            key_a = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open a");

    pipe_a.signal();
    let err_a = wait_next::<OwnedObservation>(TEST_ROUTE, id_a, Duration::from_secs(1))
        .expect_err("service not running");
    assert_eq!(err_a.kind(), LeafErrorKind::Unavailable);
    assert_eq!(provider.deallocate_count_for(key_a), 1);
    let err_after = wait_next::<OwnedObservation>(TEST_ROUTE, id_a, Duration::from_millis(10))
        .expect_err("closed after disconnect");
    assert_eq!(err_after.kind(), LeafErrorKind::Closed);
    assert_eq!(provider.deallocate_count_for(key_a), 1);

    // Case B: `POLLHUP` without `POLLIN` on socket fd.
    let pipe_b = Arc::new(TestPipe::new());
    let mut key_b = 0usize;
    let id_b = open_operation::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| {
            let sd_ref = provider.register_ref(Arc::clone(&pipe_b), ctx, vec![]);
            key_b = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open b");

    let process_before = provider.process_calls.load(Ordering::Relaxed);
    pipe_b.close_write_end();
    let err_b = wait_next::<OwnedObservation>(TEST_ROUTE, id_b, Duration::from_secs(1))
        .expect_err("pollhup disconnect");
    assert_eq!(err_b.kind(), LeafErrorKind::Unavailable);
    assert!(provider.process_calls.load(Ordering::Relaxed) <= process_before + 1);
    assert_eq!(provider.deallocate_count_for(key_b), 1);
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn bounded_timeout_returns_timed_out_without_busy_polling() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();
    let pipe = Arc::new(TestPipe::new());
    let mut ref_key = 0usize;

    let id = open_operation::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| {
            let sd_ref = provider.register_ref(Arc::clone(&pipe), ctx, vec![]);
            ref_key = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open");

    let start = Instant::now();
    let err = wait_next::<OwnedObservation>(TEST_ROUTE, id, Duration::from_millis(45))
        .expect_err("timeout");
    let elapsed = start.elapsed();
    assert_eq!(err.kind(), LeafErrorKind::TimedOut);
    assert!(
        elapsed >= Duration::from_millis(25),
        "expected genuine bounded wait, elapsed={elapsed:?}"
    );
    assert_eq!(provider.process_calls.load(Ordering::Relaxed), 0);

    let zero_err =
        wait_next::<OwnedObservation>(TEST_ROUTE, id, Duration::ZERO).expect_err("zero timeout");
    assert_eq!(zero_err.kind(), LeafErrorKind::TimedOut);
    assert_eq!(provider.process_calls.load(Ordering::Relaxed), 0);

    close_handle(id);
    assert_eq!(provider.deallocate_count_for(ref_key), 1);
}

#[test]
fn queue_overflow_enforces_bound_and_surfaces_error() {
    let mut direct_q = ObservationQueue::<u32>::new(4);
    for idx in 1..=5 {
        direct_q.push(idx);
    }
    assert_eq!(direct_q.len(), 4);
    assert!(direct_q.is_overflowed());

    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();
    let pipe = Arc::new(TestPipe::new());
    let mut ref_key = 0usize;

    let id = open_operation::<u32, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        4,
        |ctx| {
            let action: ProcessAction = Box::new(|cb_ctx| {
                // SAFETY: `cb_ctx` points to a valid `CallbackBox<u32>`.
                unsafe {
                    run_ffi_callback::<u32, _>(cb_ctx, |queue| {
                        for n in 1..=5_u32 {
                            queue.push(n);
                        }
                        assert_eq!(queue.len(), 4);
                        assert!(queue.is_overflowed());
                    });
                }
                Ok(())
            });
            let sd_ref = provider.register_ref(Arc::clone(&pipe), ctx, vec![action]);
            ref_key = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open overflow handle");

    pipe.signal();
    for expected in 1..=4_u32 {
        let got = wait_next::<u32>(TEST_ROUTE, id, Duration::from_secs(1)).expect("buffered item");
        assert_eq!(got, expected);
    }
    let overflow_err =
        wait_next::<u32>(TEST_ROUTE, id, Duration::from_secs(1)).expect_err("overflow error");
    assert_eq!(overflow_err.kind(), LeafErrorKind::Io);
    assert_eq!(provider.deallocate_count_for(ref_key), 1);
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn close_during_outstanding_wait_wakes_promptly_and_deallocates_once() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();
    let pipe = Arc::new(TestPipe::new());
    let mut ref_key = 0usize;

    let id = open_operation::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| {
            let sd_ref = provider.register_ref(Arc::clone(&pipe), ctx, vec![]);
            ref_key = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open");

    let start = Instant::now();
    let closer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        close_handle(id);
    });

    let err = wait_next::<OwnedObservation>(TEST_ROUTE, id, Duration::from_secs(10))
        .expect_err("closed while waiting");
    let elapsed = start.elapsed();
    closer.join().expect("closer joined");

    assert_eq!(err.kind(), LeafErrorKind::Closed);
    assert!(
        elapsed < Duration::from_secs(2),
        "close wake took too long: {elapsed:?}"
    );
    assert_eq!(provider.deallocate_count_for(ref_key), 1);
    // Repeat close is idempotent and does not re-deallocate.
    close_handle(id);
    assert_eq!(provider.deallocate_count_for(ref_key), 1);
}

#[test]
fn reset_handles_wakes_waiter_deallocates_once_and_rejects_stale_ids_and_tokens() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();
    let pipe1 = Arc::new(TestPipe::new());
    let pipe2 = Arc::new(TestPipe::new());

    let id1 = open_operation::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| Ok(provider.register_ref(Arc::clone(&pipe1), ctx, vec![])),
    )
    .expect("open 1");
    let id2 = open_operation::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| Ok(provider.register_ref(Arc::clone(&pipe2), ctx, vec![])),
    )
    .expect("open 2");

    let token1: CallbackToken = handle_token(id1).expect("token 1");
    let token2: CallbackToken = handle_token(id2).expect("token 2");
    assert_eq!(token1.id(), id1);
    assert!(token1.is_alive());
    assert!(token2.is_alive());
    assert_eq!(active_handle_count(), 2);

    let waiter = thread::spawn(move || {
        let start = Instant::now();
        let err = wait_next::<OwnedObservation>(TEST_ROUTE, id1, Duration::from_secs(10))
            .expect_err("reset wakes waiter");
        (err, start.elapsed())
    });

    thread::sleep(Duration::from_millis(30));
    reset_handles();

    let (err, elapsed) = waiter.join().expect("waiter joined");
    assert_eq!(err.kind(), LeafErrorKind::Closed);
    assert!(
        elapsed < Duration::from_secs(2),
        "reset wake took too long: {elapsed:?}"
    );
    assert!(provider.all_deallocated_once());
    assert_eq!(active_handle_count(), 0);
    assert!(!token1.is_alive());
    assert!(!token2.is_alive());

    // Open a fresh handle; IDs must strictly advance and stale tokens/IDs must not affect it.
    let pipe3 = Arc::new(TestPipe::new());
    let mut key3 = 0usize;
    let id3 = open_operation::<u32, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| {
            let action: ProcessAction = Box::new(|cb_ctx| {
                // SAFETY: `cb_ctx` points to a valid `CallbackBox<u32>`.
                unsafe {
                    run_ffi_callback::<u32, _>(cb_ctx, |queue| queue.push(99));
                }
                Ok(())
            });
            let sd_ref = provider.register_ref(Arc::clone(&pipe3), ctx, vec![action]);
            key3 = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open 3");
    assert!(id3 > id2);
    let token3 = handle_token(id3).expect("token 3");
    assert!(token3.is_alive());
    assert!(!token1.is_alive());

    // Stale IDs are rejected and do not touch handle 3.
    let stale_err = wait_next::<OwnedObservation>(TEST_ROUTE, id1, Duration::from_millis(20))
        .expect_err("stale id rejected");
    assert_eq!(stale_err.kind(), LeafErrorKind::Closed);
    close_handle(id1);
    assert!(token3.is_alive());

    pipe3.signal();
    assert_eq!(
        wait_next::<u32>(TEST_ROUTE, id3, Duration::from_secs(1)).expect("live id3 works"),
        99
    );
    close_handle(id3);
    assert_eq!(provider.deallocate_count_for(key3), 1);
}

#[test]
fn callback_panic_caught_and_drop_order_strictly_after_deallocate() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();
    let pipe = Arc::new(TestPipe::new());
    let mut ref_key = 0usize;

    let provider_for_drop = Arc::clone(&provider);
    let drop_hook: Box<dyn FnOnce() + Send> = Box::new(move || {
        provider_for_drop
            .drop_log
            .lock()
            .expect("drop_log lock")
            .push("drop_context");
    });

    let id = open_operation_with_drop_hook::<OwnedObservation, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        Some(drop_hook),
        |ctx| {
            let action: ProcessAction = Box::new(|cb_ctx| {
                // SAFETY: `cb_ctx` points to a valid `CallbackBox<OwnedObservation>`.
                unsafe {
                    run_ffi_callback::<OwnedObservation, _>(cb_ctx, |_| {
                        panic!("simulated panic inside ffi callback");
                    });
                }
                Ok(())
            });
            let sd_ref = provider.register_ref(Arc::clone(&pipe), ctx, vec![action]);
            ref_key = sd_ref.as_ptr() as usize;
            Ok(sd_ref)
        },
    )
    .expect("open panic handle");

    pipe.signal();
    let err = wait_next::<OwnedObservation>(TEST_ROUTE, id, Duration::from_secs(1))
        .expect_err("callback panic surfaced");
    assert_eq!(err.kind(), LeafErrorKind::Io);
    assert_eq!(provider.deallocate_count_for(ref_key), 1);
    assert_eq!(provider.take_drop_log(), vec!["deallocate", "drop_context"]);
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn concurrent_wait_and_type_mismatch_rejected() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeDnsSdProvider::new();
    let pipe = Arc::new(TestPipe::new());
    let entered = Arc::new(AtomicBool::new(false));
    let entered_bg = Arc::clone(&entered);

    let id = open_operation::<u32, _>(
        TEST_ROUTE,
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        8,
        |ctx| Ok(provider.register_ref(Arc::clone(&pipe), ctx, vec![])),
    )
    .expect("open");

    let waiter = thread::spawn(move || {
        entered_bg.store(true, Ordering::Release);
        wait_next::<u32>(TEST_ROUTE, id, Duration::from_secs(5))
    });
    while !entered.load(Ordering::Acquire) {
        thread::yield_now();
    }
    // Give waiter a brief moment to enter `wait_next`.
    thread::sleep(Duration::from_millis(20));

    let mismatch =
        wait_next::<String>(TEST_ROUTE, id, Duration::from_millis(50)).expect_err("type mismatch");
    assert_eq!(mismatch.kind(), LeafErrorKind::InvalidArgument);

    let concurrent =
        wait_next::<u32>(TEST_ROUTE, id, Duration::from_millis(50)).expect_err("concurrent wait");
    assert_eq!(concurrent.kind(), LeafErrorKind::InvalidArgument);

    close_handle(id);
    let waiter_err = waiter.join().expect("waiter joined").expect_err("closed");
    assert_eq!(waiter_err.kind(), LeafErrorKind::Closed);
}
