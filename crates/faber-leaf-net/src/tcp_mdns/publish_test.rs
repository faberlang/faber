use super::{
    PUBLISH_ROUTE, PublishedService, TxtInput, encode_txt_entries, publish_route,
    publish_with_provider, publish_with_provider_and_drop_hook, published_service_to_reply,
};
use crate::tcp::mdns::browse::{MAX_TXT_ENTRY_LEN, MAX_TXT_RECORD_LEN, parse_txt_record};
use crate::tcp::mdns::{
    DnsSdProvider, DnsServiceBrowseReply, DnsServiceErrorType, DnsServiceFlags,
    DnsServiceQueryRecordReply, DnsServiceRef, DnsServiceRegisterReply, DnsServiceResolveReply,
    K_DNS_SERVICE_ERR_ALREADY_REGISTERED, K_DNS_SERVICE_ERR_NAME_CONFLICT,
    K_DNS_SERVICE_ERR_NO_ERROR, K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
    K_DNS_SERVICE_FLAGS_NO_AUTO_RENAME, MAX_TIMEOUT_MS, RawServiceRef, ServiceFd,
    active_handle_count, close_handle, close_route, reset_handles, system_load_count,
};
use crate::{Arg, LeafError, LeafErrorKind, Reply};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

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

#[derive(Clone)]
struct RegisterStep {
    flags: DnsServiceFlags,
    error_code: DnsServiceErrorType,
    name: String,
    regtype: String,
    domain: String,
}

impl RegisterStep {
    fn ok(name: &str, regtype: &str, domain: &str) -> Self {
        Self {
            flags: 0,
            error_code: K_DNS_SERVICE_ERR_NO_ERROR,
            name: name.to_owned(),
            regtype: regtype.to_owned(),
            domain: domain.to_owned(),
        }
    }

    fn err(error_code: DnsServiceErrorType) -> Self {
        Self {
            flags: 0,
            error_code,
            name: String::new(),
            regtype: String::new(),
            domain: String::new(),
        }
    }
}

#[derive(Clone)]
struct FakeRegisterPlan {
    open_error: Option<LeafError>,
    pipe: Arc<TestPipe>,
    batches: Vec<Vec<RegisterStep>>,
    process_error: Option<LeafError>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct RecordedRegisterCall {
    flags: DnsServiceFlags,
    interface_index: u32,
    name: String,
    regtype: String,
    domain: String,
    port_be: u16,
    txt_record: Vec<u8>,
}

struct FakeRegisterRef {
    pipe: Arc<TestPipe>,
    callback: DnsServiceRegisterReply,
    context: *mut c_void,
    batches: Vec<Vec<RegisterStep>>,
    process_error: Option<LeafError>,
    deallocated: bool,
}

// SAFETY: `context` belongs exclusively to the owning `OwnedServiceRef` and is invoked
// synchronously on the polling thread prior to `deallocate`.
unsafe impl Send for FakeRegisterRef {}

struct FakePublishProvider {
    plans: Mutex<HashMap<(u32, String, String), FakeRegisterPlan>>,
    recorded_calls: Mutex<Vec<RecordedRegisterCall>>,
    refs: Mutex<HashMap<usize, FakeRegisterRef>>,
    next_ptr: AtomicUsize,
    register_calls: AtomicUsize,
    deallocate_calls: AtomicUsize,
    deallocate_counts: Mutex<HashMap<usize, usize>>,
    drop_log: Mutex<Vec<&'static str>>,
}

impl FakePublishProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            plans: Mutex::new(HashMap::new()),
            recorded_calls: Mutex::new(Vec::new()),
            refs: Mutex::new(HashMap::new()),
            next_ptr: AtomicUsize::new(0x7000),
            register_calls: AtomicUsize::new(0),
            deallocate_calls: AtomicUsize::new(0),
            deallocate_counts: Mutex::new(HashMap::new()),
            drop_log: Mutex::new(Vec::new()),
        })
    }

    fn set_plan(&self, iface: u32, instance: &str, regtype: &str, plan: FakeRegisterPlan) {
        self.plans
            .lock()
            .expect("plans")
            .insert((iface, instance.to_owned(), regtype.to_owned()), plan);
    }

    fn register_count(&self) -> usize {
        self.register_calls.load(Ordering::Relaxed)
    }

    fn recorded_calls(&self) -> Vec<RecordedRegisterCall> {
        self.recorded_calls.lock().expect("recorded_calls").clone()
    }

    fn total_deallocates(&self) -> usize {
        self.deallocate_calls.load(Ordering::Relaxed)
    }

    fn all_deallocated_once(&self) -> bool {
        let refs = self.refs.lock().expect("refs");
        let counts = self.deallocate_counts.lock().expect("counts");
        !refs.is_empty()
            && refs
                .keys()
                .all(|key| counts.get(key).copied().unwrap_or(0) == 1)
    }

    fn take_drop_log(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.drop_log.lock().expect("drop_log"))
    }
}

impl DnsSdProvider for FakePublishProvider {
    fn query_record(
        &self,
        route: &'static str,
        _interface_index: u32,
        _fullname: &CStr,
        _rrtype: u16,
        _rrclass: u16,
        _callback: DnsServiceQueryRecordReply,
        _context: *mut c_void,
    ) -> Result<RawServiceRef, LeafError> {
        Err(LeafError::unavailable(
            route,
            "query_record not configured in fake publish provider",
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
    ) -> Result<RawServiceRef, LeafError> {
        Err(LeafError::unavailable(
            route,
            "browse not configured in fake publish provider",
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
    ) -> Result<RawServiceRef, LeafError> {
        Err(LeafError::unavailable(
            route,
            "resolve not configured in fake publish provider",
        ))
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
        self.register_calls.fetch_add(1, Ordering::Relaxed);
        let inst = name.to_string_lossy().into_owned();
        let reg = regtype.to_string_lossy().into_owned();
        let dom = domain.to_string_lossy().into_owned();
        self.recorded_calls
            .lock()
            .expect("recorded_calls")
            .push(RecordedRegisterCall {
                flags,
                interface_index,
                name: inst.clone(),
                regtype: reg.clone(),
                domain: dom,
                port_be,
                txt_record: txt_record.to_vec(),
            });

        let plan = self
            .plans
            .lock()
            .expect("plans")
            .remove(&(interface_index, inst.clone(), reg.clone()))
            .unwrap_or_else(|| FakeRegisterPlan {
                open_error: Some(LeafError::unavailable(
                    route,
                    format!("missing register plan for iface={interface_index} {inst} {reg}"),
                )),
                pipe: Arc::new(TestPipe::new()),
                batches: Vec::new(),
                process_error: None,
            });
        if let Some(err) = plan.open_error {
            return Err(err);
        }
        let key = self.next_ptr.fetch_add(16, Ordering::Relaxed);
        self.refs.lock().expect("refs").insert(
            key,
            FakeRegisterRef {
                pipe: plan.pipe,
                callback,
                context,
                batches: plan.batches,
                process_error: plan.process_error,
                deallocated: false,
            },
        );
        Ok(RawServiceRef::new(key as DnsServiceRef).expect("non-null fake ref"))
    }

    fn sock_fd(&self, route: &'static str, sd_ref: &RawServiceRef) -> Result<ServiceFd, LeafError> {
        let key = sd_ref.as_ptr() as usize;
        let refs = self.refs.lock().expect("refs");
        let entry = refs
            .get(&key)
            .ok_or_else(|| LeafError::closed(route, "unknown fake ref"))?;
        Ok(entry.pipe.read_fd)
    }

    fn process_result(
        &self,
        _route: &'static str,
        sd_ref: &RawServiceRef,
    ) -> Result<(), LeafError> {
        let key = sd_ref.as_ptr() as usize;
        let (pipe, callback, context, batch, process_error) = {
            let mut refs = self.refs.lock().expect("refs");
            let entry = refs.get_mut(&key).expect("registered fake ref");
            assert!(!entry.deallocated, "process_result called after deallocate");
            let batch = if entry.batches.is_empty() {
                Vec::new()
            } else {
                entry.batches.remove(0)
            };
            (
                Arc::clone(&entry.pipe),
                entry.callback,
                entry.context,
                batch,
                entry.process_error.clone(),
            )
        };
        pipe.drain_read_end();
        if let Some(err) = process_error {
            return Err(err);
        }
        for step in batch {
            let c_name = CString::new(step.name).expect("c_name");
            let c_reg = CString::new(step.regtype).expect("c_reg");
            let c_dom = CString::new(step.domain).expect("c_dom");
            // SAFETY: `callback` and `context` match the registered handle.
            unsafe {
                callback(
                    sd_ref.as_ptr(),
                    step.flags,
                    step.error_code,
                    c_name.as_ptr().cast::<c_char>(),
                    c_reg.as_ptr().cast::<c_char>(),
                    c_dom.as_ptr().cast::<c_char>(),
                    context,
                );
            }
        }
        Ok(())
    }

    fn deallocate(&self, sd_ref: RawServiceRef) {
        self.deallocate_calls.fetch_add(1, Ordering::Relaxed);
        let key = sd_ref.as_ptr() as usize;
        self.drop_log.lock().expect("drop_log").push("deallocate");
        {
            let mut counts = self.deallocate_counts.lock().expect("counts");
            *counts.entry(key).or_insert(0) += 1;
        }
        let mut refs = self.refs.lock().expect("refs");
        if let Some(entry) = refs.get_mut(&key) {
            entry.deallocated = true;
        }
    }
}

#[test]
fn network_port_byte_order_flags_interface_and_local_domain_verified() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakePublishProvider::new();
    let pipe = Arc::new(TestPipe::new());

    provider.set_plan(
        7,
        "Lab API",
        "_http._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe),
            batches: vec![vec![RegisterStep::ok("Lab API", "_http._tcp.", "local.")]],
            process_error: None,
        },
    );
    pipe.signal();

    let published = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "Lab API",
        "_HTTP._TCP.",
        7,
        8080,
        &[TxtInput {
            key: "path".to_owned(),
            value: Some(b"/v1".to_vec()),
        }],
        Duration::from_secs(1),
    )
    .expect("publish succeeds");

    assert_eq!(published.instance, "Lab API");
    assert_eq!(published.service_type, "_http._tcp");
    assert_eq!(published.domain, "local.");
    assert_eq!(published.interface_index, 7);
    assert_eq!(published.port, 8080);

    let calls = provider.recorded_calls();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].flags, K_DNS_SERVICE_FLAGS_NO_AUTO_RENAME);
    assert_eq!(calls[0].interface_index, 7);
    assert_eq!(calls[0].name, "Lab API");
    assert_eq!(calls[0].regtype, "_http._tcp");
    assert_eq!(calls[0].domain, "local.");
    assert_eq!(calls[0].port_be, 8080u16.to_be());
    assert_eq!(calls[0].port_be.to_ne_bytes(), 8080u16.to_be_bytes());
    assert_eq!(calls[0].txt_record, b"\x08path=/v1");

    // Stays published and live in registry until closed.
    assert_eq!(active_handle_count(), 1);
    assert_eq!(provider.total_deallocates(), 0);

    close_handle(published.id);
    assert_eq!(active_handle_count(), 0);
    assert!(provider.all_deallocated_once());
}

#[test]
fn txt_encoding_handles_empty_valueless_empty_value_binary_and_case_dedup() {
    let empty_wire = encode_txt_entries(PUBLISH_ROUTE, &[]).expect("empty txt");
    assert!(empty_wire.is_empty());

    let entries = vec![
        TxtInput {
            key: "Path".to_owned(),
            value: Some(b"/old".to_vec()),
        },
        TxtInput {
            key: "duplex".to_owned(),
            value: None,
        },
        TxtInput {
            key: "empty".to_owned(),
            value: Some(Vec::new()),
        },
        TxtInput {
            key: "bin".to_owned(),
            value: Some(vec![0xff, 0x00, 0x80, 0xab]),
        },
        TxtInput {
            key: "path".to_owned(),
            value: Some(b"/new".to_vec()),
        },
    ];
    let wire = encode_txt_entries(PUBLISH_ROUTE, &entries).expect("valid txt");
    let parsed = parse_txt_record(PUBLISH_ROUTE, &wire).expect("parse encoded txt");

    assert_eq!(parsed.len(), 4);
    // First-seen key order preserved: Path/path first, then duplex, empty, bin.
    assert_eq!(parsed[0].key.to_ascii_lowercase(), "path");
    assert_eq!(parsed[0].value.as_deref(), Some(b"/new".as_slice()));
    assert!(parsed[0].has_value);

    assert_eq!(parsed[1].key, "duplex");
    assert_eq!(parsed[1].value, None);
    assert!(!parsed[1].has_value);

    assert_eq!(parsed[2].key, "empty");
    assert_eq!(parsed[2].value.as_deref(), Some(b"".as_slice()));
    assert!(parsed[2].has_value);

    assert_eq!(parsed[3].key, "bin");
    assert_eq!(
        parsed[3].value.as_deref(),
        Some([0xff, 0x00, 0x80, 0xab].as_slice())
    );
    assert!(parsed[3].has_value);

    // Exact boundary: 255-byte single entry accepted; 256-byte rejected.
    let val_251 = vec![b'x'; MAX_TXT_ENTRY_LEN - 4]; // "k=" (2) + 253 = 255; "key=" (4) + 251 = 255
    let max_entry = encode_txt_entries(
        PUBLISH_ROUTE,
        &[TxtInput {
            key: "key".to_owned(),
            value: Some(val_251),
        }],
    )
    .expect("255-byte entry accepted");
    assert_eq!(max_entry.len(), 1 + MAX_TXT_ENTRY_LEN);

    let err_256 = encode_txt_entries(
        PUBLISH_ROUTE,
        &[TxtInput {
            key: "key".to_owned(),
            value: Some(vec![b'x'; MAX_TXT_ENTRY_LEN - 3]),
        }],
    )
    .expect_err("256-byte entry rejected");
    assert_eq!(err_256.kind(), LeafErrorKind::InvalidArgument);

    // Exact boundary: 1300-byte aggregate accepted; 1301-byte rejected.
    // Five entries of 250 bytes (each 251 wire bytes => 5 * 251 = 1255) + one 44-byte entry (45 wire bytes) = 1300.
    let mut boundary_entries = Vec::new();
    for idx in 0..5 {
        boundary_entries.push(TxtInput {
            key: format!("k{idx}"),
            value: Some(vec![b'a'; 247]), // 2 + 1 + 247 = 250 raw => 251 wire bytes
        });
    }
    boundary_entries.push(TxtInput {
        key: "tail".to_owned(),
        value: Some(vec![b'b'; 39]), // 4 + 1 + 39 = 44 raw => 45 wire bytes; total = 1300
    });
    let max_record =
        encode_txt_entries(PUBLISH_ROUTE, &boundary_entries).expect("1300-byte record accepted");
    assert_eq!(max_record.len(), MAX_TXT_RECORD_LEN);

    let mut over_entries = boundary_entries;
    over_entries[5].value = Some(vec![b'b'; 40]); // total = 1301
    let err_1301 =
        encode_txt_entries(PUBLISH_ROUTE, &over_entries).expect_err("1301-byte record rejected");
    assert_eq!(err_1301.kind(), LeafErrorKind::InvalidArgument);
}

#[test]
fn validation_failures_reject_before_any_provider_access() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakePublishProvider::new();
    let loads_before = system_load_count();

    let long_instance = "a".repeat(64);
    for bad_instance in ["", long_instance.as_str(), "bad\nname", "bad\x7fname"] {
        let err = publish_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            bad_instance,
            "_http._tcp",
            1,
            8080,
            &[],
            Duration::from_millis(50),
        )
        .expect_err("invalid instance");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }

    for bad_service in [
        "_services._dns-sd._udp",
        "_http._tcp,_sub",
        "http._tcp",
        "_http._sctp",
        "_a--b._tcp",
        "_123._tcp",
    ] {
        let err = publish_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            "Svc",
            bad_service,
            1,
            8080,
            &[],
            Duration::from_millis(50),
        )
        .expect_err("invalid service type");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }

    for bad_iface in [0, -1, i64::from(u32::MAX) + 1] {
        let err = publish_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            "Svc",
            "_http._tcp",
            bad_iface,
            8080,
            &[],
            Duration::from_millis(50),
        )
        .expect_err("invalid interface");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }

    let port_zero_err = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "Svc",
        "_http._tcp",
        1,
        0,
        &[],
        Duration::from_millis(50),
    )
    .expect_err("port 0");
    assert_eq!(port_zero_err.kind(), LeafErrorKind::InvalidArgument);

    let bad_timeout_err = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "Svc",
        "_http._tcp",
        1,
        8080,
        &[],
        Duration::from_millis(u64::try_from(MAX_TIMEOUT_MS + 1).expect("pos")),
    )
    .expect_err("timeout exceeds max");
    assert_eq!(bad_timeout_err.kind(), LeafErrorKind::InvalidArgument);

    for bad_key in ["", "a=b", "bad\nkey", "café"] {
        let err = publish_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            "Svc",
            "_http._tcp",
            1,
            8080,
            &[TxtInput {
                key: bad_key.to_owned(),
                value: None,
            }],
            Duration::from_millis(50),
        )
        .expect_err("invalid TXT key");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }

    // Route-level validation rejects port 0, -1, 65536, negative timeout, and bad TXT before loading provider.
    for bad_port in [0, -1, 65_536] {
        let err = publish_route(&[
            Arg::Str("Svc".to_owned()),
            Arg::Str("_http._tcp".to_owned()),
            Arg::Int(1),
            Arg::Int(bad_port),
        ])
        .expect_err("route invalid port");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }

    let bad_route_timeout = publish_route(&[
        Arg::Str("Svc".to_owned()),
        Arg::Str("_http._tcp".to_owned()),
        Arg::Int(1),
        Arg::Int(8080),
        Arg::Strs(Vec::new()),
        Arg::Int(-5),
    ])
    .expect_err("route negative timeout");
    assert_eq!(bad_route_timeout.kind(), LeafErrorKind::InvalidArgument);

    let bad_route_txt = publish_route(&[
        Arg::Str("Svc".to_owned()),
        Arg::Str("_http._tcp".to_owned()),
        Arg::Int(1),
        Arg::Int(8080),
        Arg::List(vec![Arg::Map(vec![
            ("key".to_owned(), Arg::Str("bad=key".to_owned())),
            ("value".to_owned(), Arg::Bytes(Vec::new())),
            ("has_value".to_owned(), Arg::Bool(false)),
        ])]),
    ])
    .expect_err("route invalid TXT key");
    assert_eq!(bad_route_txt.kind(), LeafErrorKind::InvalidArgument);

    assert_eq!(provider.register_count(), 0);
    assert_eq!(system_load_count(), loads_before);
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn name_collision_and_unexpected_rename_return_already_exists_and_deallocate_once() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakePublishProvider::new();

    // Case A: daemon reports kDNSServiceErr_NameConflict.
    let pipe_a = Arc::new(TestPipe::new());
    provider.set_plan(
        2,
        "Printer",
        "_ipp._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a),
            batches: vec![vec![RegisterStep::err(K_DNS_SERVICE_ERR_NAME_CONFLICT)]],
            process_error: None,
        },
    );
    pipe_a.signal();

    let err_a = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "Printer",
        "_ipp._tcp",
        2,
        631,
        &[],
        Duration::from_secs(1),
    )
    .expect_err("name conflict");
    assert_eq!(err_a.kind(), LeafErrorKind::AlreadyExists);

    // Case B: daemon reports kDNSServiceErr_AlreadyRegistered.
    let pipe_b = Arc::new(TestPipe::new());
    provider.set_plan(
        2,
        "Printer2",
        "_ipp._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_b),
            batches: vec![vec![RegisterStep::err(
                K_DNS_SERVICE_ERR_ALREADY_REGISTERED,
            )]],
            process_error: None,
        },
    );
    pipe_b.signal();

    let err_b = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "Printer2",
        "_ipp._tcp",
        2,
        631,
        &[],
        Duration::from_secs(1),
    )
    .expect_err("already registered");
    assert_eq!(err_b.kind(), LeafErrorKind::AlreadyExists);

    // Case C: provider silently renames instance despite NoAutoRename.
    let pipe_c = Arc::new(TestPipe::new());
    provider.set_plan(
        2,
        "Printer3",
        "_ipp._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_c),
            batches: vec![vec![RegisterStep::ok(
                "Printer3 (2)",
                "_ipp._tcp.",
                "local.",
            )]],
            process_error: None,
        },
    );
    pipe_c.signal();

    let err_c = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "Printer3",
        "_ipp._tcp",
        2,
        631,
        &[],
        Duration::from_secs(1),
    )
    .expect_err("silent rename rejected");
    assert_eq!(err_c.kind(), LeafErrorKind::AlreadyExists);

    assert!(provider.all_deallocated_once());
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn late_disconnect_error_and_timeout_deallocate_once_with_context_drop_order() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakePublishProvider::new();

    // Case A: daemon disconnects during wait via POLLHUP.
    let pipe_hup = Arc::new(TestPipe::new());
    provider.set_plan(
        3,
        "SvcHup",
        "_http._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_hup),
            batches: Vec::new(),
            process_error: None,
        },
    );
    pipe_hup.close_write_end();

    let provider_for_hook = Arc::clone(&provider);
    let err_hup = publish_with_provider_and_drop_hook(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "SvcHup",
        "_http._tcp",
        3,
        8080,
        &[],
        Duration::from_secs(1),
        Some(Box::new(move || {
            provider_for_hook
                .drop_log
                .lock()
                .expect("drop_log")
                .push("context_drop");
        })),
    )
    .expect_err("disconnect error");
    assert_eq!(err_hup.kind(), LeafErrorKind::Unavailable);
    assert_eq!(provider.take_drop_log(), vec!["deallocate", "context_drop"]);

    // Case B: daemon error during process_result.
    let pipe_proc = Arc::new(TestPipe::new());
    provider.set_plan(
        3,
        "SvcProc",
        "_http._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_proc),
            batches: Vec::new(),
            process_error: Some(LeafError::unavailable(PUBLISH_ROUTE, "service not running")),
        },
    );
    pipe_proc.signal();

    let err_proc = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "SvcProc",
        "_http._tcp",
        3,
        8080,
        &[],
        Duration::from_secs(1),
    )
    .expect_err("process error");
    assert_eq!(err_proc.kind(), LeafErrorKind::Unavailable);

    // Case C: registration timeout.
    let pipe_timeout = Arc::new(TestPipe::new());
    provider.set_plan(
        3,
        "SvcTimeout",
        "_http._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_timeout),
            batches: Vec::new(),
            process_error: None,
        },
    );

    let start = Instant::now();
    let err_timeout = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "SvcTimeout",
        "_http._tcp",
        3,
        8080,
        &[],
        Duration::from_millis(40),
    )
    .expect_err("timeout error");
    assert_eq!(err_timeout.kind(), LeafErrorKind::TimedOut);
    assert!(start.elapsed() >= Duration::from_millis(20));

    // Case D: callback reports K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING.
    let pipe_cb_err = Arc::new(TestPipe::new());
    provider.set_plan(
        3,
        "SvcCbErr",
        "_http._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_cb_err),
            batches: vec![vec![RegisterStep::err(
                K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
            )]],
            process_error: None,
        },
    );
    pipe_cb_err.signal();

    let err_cb = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "SvcCbErr",
        "_http._tcp",
        3,
        8080,
        &[],
        Duration::from_secs(1),
    )
    .expect_err("callback error");
    assert_eq!(err_cb.kind(), LeafErrorKind::Unavailable);

    assert!(provider.all_deallocated_once());
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn publication_stays_live_until_close_or_reset_and_close_is_idempotent() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakePublishProvider::new();
    let loads_before = system_load_count();

    let pipe1 = Arc::new(TestPipe::new());
    provider.set_plan(
        4,
        "SvcOne",
        "_http._tcp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe1),
            batches: vec![vec![RegisterStep::ok("SvcOne", "_http._tcp.", "local.")]],
            process_error: None,
        },
    );
    pipe1.signal();

    let pub1 = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "SvcOne",
        "_http._tcp",
        4,
        8001,
        &[],
        Duration::from_secs(1),
    )
    .expect("pub1");

    let pipe2 = Arc::new(TestPipe::new());
    provider.set_plan(
        5,
        "SvcTwo",
        "_udp-test._udp",
        FakeRegisterPlan {
            open_error: None,
            pipe: Arc::clone(&pipe2),
            batches: vec![vec![RegisterStep::ok(
                "SvcTwo",
                "_udp-test._udp.",
                "local.",
            )]],
            process_error: None,
        },
    );
    pipe2.signal();

    let pub2 = publish_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "SvcTwo",
        "_udp-test._udp",
        5,
        8002,
        &[],
        Duration::from_secs(1),
    )
    .expect("pub2");
    assert_eq!(pub2.port, 8002);

    assert_eq!(active_handle_count(), 2);
    assert_eq!(provider.total_deallocates(), 0);

    // Explicit close via shared caelum:mdns_close route is idempotent.
    assert_eq!(
        close_route(&[Arg::Int(pub1.id)]).expect("close1"),
        Reply::Unit
    );
    assert_eq!(
        close_route(&[Arg::Int(pub1.id)]).expect("close1 idempotent"),
        Reply::Unit
    );
    assert_eq!(active_handle_count(), 1);
    assert_eq!(provider.total_deallocates(), 1);

    // Remaining publication stays live until tcp::reset_handles().
    crate::tcp::reset_handles();
    assert_eq!(active_handle_count(), 0);
    assert!(provider.all_deallocated_once());

    // Idle reset does zero provider work.
    crate::tcp::reset_handles();
    assert_eq!(system_load_count(), loads_before);
    assert_eq!(provider.total_deallocates(), 2);
}

#[test]
fn wire_reply_shape_preserves_all_published_service_fields() {
    let reply = published_service_to_reply(PublishedService {
        id: 42,
        instance: "My Printer.v2 (Lab)".to_owned(),
        service_type: "_ipp._tcp".to_owned(),
        domain: "local.".to_owned(),
        interface_index: 3,
        port: 631,
    });
    assert_eq!(
        reply,
        Reply::Map(vec![
            ("id".to_owned(), Reply::Int(42)),
            (
                "instance".to_owned(),
                Reply::Str("My Printer.v2 (Lab)".to_owned())
            ),
            (
                "service_type".to_owned(),
                Reply::Str("_ipp._tcp".to_owned())
            ),
            ("domain".to_owned(), Reply::Str("local.".to_owned())),
            ("interface_index".to_owned(), Reply::Int(3)),
            ("port".to_owned(), Reply::Int(631)),
        ])
    );
}
