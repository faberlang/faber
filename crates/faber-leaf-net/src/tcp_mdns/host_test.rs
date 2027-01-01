use super::{
    HostAddressRecord, ROUTE, records_to_reply, resolve_host_route, resolve_host_with_provider,
    resolve_host_with_provider_and_drop_hooks, validate_local_hostname,
};
use crate::tcp::mdns::{
    DnsSdProvider, DnsServiceBrowseReply, DnsServiceErrorType, DnsServiceFlags,
    DnsServiceQueryRecordReply, DnsServiceRef, DnsServiceRegisterReply, DnsServiceResolveReply,
    K_DNS_SERVICE_CLASS_IN, K_DNS_SERVICE_ERR_NO_ERROR, K_DNS_SERVICE_ERR_NO_SUCH_NAME,
    K_DNS_SERVICE_ERR_NO_SUCH_RECORD, K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
    K_DNS_SERVICE_FLAGS_ADD, K_DNS_SERVICE_FLAGS_MORE_COMING, K_DNS_SERVICE_TYPE_A,
    K_DNS_SERVICE_TYPE_AAAA, MAX_TIMEOUT_MS, RawServiceRef, ServiceFd, system_load_count,
};
use crate::{Arg, LeafError, LeafErrorKind, Reply};
use std::collections::HashMap;
use std::ffi::CStr;
use std::os::raw::{c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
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
struct QueryStep {
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    rrtype: u16,
    rrclass: u16,
    rdata: Vec<u8>,
    ttl: u32,
}

impl QueryStep {
    fn add(interface_index: u32, rrtype: u16, rdata: Vec<u8>, ttl: u32, more_coming: bool) -> Self {
        let mut flags = K_DNS_SERVICE_FLAGS_ADD;
        if more_coming {
            flags |= K_DNS_SERVICE_FLAGS_MORE_COMING;
        }
        Self {
            flags,
            interface_index,
            error_code: K_DNS_SERVICE_ERR_NO_ERROR,
            rrtype,
            rrclass: K_DNS_SERVICE_CLASS_IN,
            rdata,
            ttl,
        }
    }

    fn remove(interface_index: u32, rrtype: u16, rdata: Vec<u8>, more_coming: bool) -> Self {
        let flags = if more_coming {
            K_DNS_SERVICE_FLAGS_MORE_COMING
        } else {
            0
        };
        Self {
            flags,
            interface_index,
            error_code: K_DNS_SERVICE_ERR_NO_ERROR,
            rrtype,
            rrclass: K_DNS_SERVICE_CLASS_IN,
            rdata,
            ttl: 0,
        }
    }

    fn err(interface_index: u32, rrtype: u16, error_code: DnsServiceErrorType) -> Self {
        Self {
            flags: 0,
            interface_index,
            error_code,
            rrtype,
            rrclass: K_DNS_SERVICE_CLASS_IN,
            rdata: Vec::new(),
            ttl: 0,
        }
    }
}

#[derive(Clone)]
struct FakeQueryPlan {
    open_error: Option<LeafError>,
    pipe: Arc<TestPipe>,
    batches: Vec<Vec<QueryStep>>,
    process_error: Option<LeafError>,
}

struct FakeQueryRef {
    pipe: Arc<TestPipe>,
    callback: DnsServiceQueryRecordReply,
    context: *mut c_void,
    fullname: String,
    batches: Vec<Vec<QueryStep>>,
    process_error: Option<LeafError>,
    deallocated: bool,
}

// SAFETY: `context` belongs exclusively to the `OwnedServiceRef` and is accessed synchronously
// during `process_result` on the polling thread before `deallocate`.
unsafe impl Send for FakeQueryRef {}

struct FakeHostProvider {
    plans: Mutex<HashMap<(u32, u16), FakeQueryPlan>>,
    refs: Mutex<HashMap<usize, FakeQueryRef>>,
    next_ptr: AtomicUsize,
    query_calls: AtomicUsize,
    deallocate_calls: AtomicUsize,
    deallocate_counts: Mutex<HashMap<usize, usize>>,
    drop_log: Mutex<Vec<&'static str>>,
}

impl FakeHostProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            plans: Mutex::new(HashMap::new()),
            refs: Mutex::new(HashMap::new()),
            next_ptr: AtomicUsize::new(0x4000),
            query_calls: AtomicUsize::new(0),
            deallocate_calls: AtomicUsize::new(0),
            deallocate_counts: Mutex::new(HashMap::new()),
            drop_log: Mutex::new(Vec::new()),
        })
    }

    fn set_plan(&self, iface: u32, rrtype: u16, plan: FakeQueryPlan) {
        self.plans
            .lock()
            .expect("plans")
            .insert((iface, rrtype), plan);
    }

    fn query_count(&self) -> usize {
        self.query_calls.load(Ordering::Relaxed)
    }

    fn all_deallocated_once(&self) -> bool {
        let refs = self.refs.lock().expect("refs");
        let counts = self.deallocate_counts.lock().expect("counts");
        !refs.is_empty()
            && refs
                .keys()
                .all(|key| counts.get(key).copied().unwrap_or(0) == 1)
    }

    fn ref_count(&self) -> usize {
        self.refs.lock().expect("refs").len()
    }

    fn take_drop_log(&self) -> Vec<&'static str> {
        std::mem::take(&mut *self.drop_log.lock().expect("drop_log"))
    }
}

impl DnsSdProvider for FakeHostProvider {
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
        self.query_calls.fetch_add(1, Ordering::Relaxed);
        assert_eq!(rrclass, K_DNS_SERVICE_CLASS_IN);
        let plan = self
            .plans
            .lock()
            .expect("plans")
            .remove(&(interface_index, rrtype))
            .unwrap_or_else(|| FakeQueryPlan {
                open_error: Some(LeafError::unavailable(
                    route,
                    format!("missing fake plan for iface={interface_index} rrtype={rrtype}"),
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
            FakeQueryRef {
                pipe: plan.pipe,
                callback,
                context,
                fullname: fullname.to_string_lossy().into_owned(),
                batches: plan.batches,
                process_error: plan.process_error,
                deallocated: false,
            },
        );
        Ok(RawServiceRef::new(key as DnsServiceRef).expect("non-null fake ref"))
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
            "browse not configured in fake host provider",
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
            "resolve not configured in fake host provider",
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
    ) -> Result<RawServiceRef, LeafError> {
        Err(LeafError::unavailable(
            route,
            "register not configured in fake host provider",
        ))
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
        let (pipe, callback, context, cname, batch, process_error) = {
            let mut refs = self.refs.lock().expect("refs");
            let entry = refs.get_mut(&key).expect("registered fake ref");
            assert!(!entry.deallocated, "process_result called after deallocate");
            let batch = if entry.batches.is_empty() {
                Vec::new()
            } else {
                entry.batches.remove(0)
            };
            let cname = std::ffi::CString::new(entry.fullname.as_str()).expect("cstring");
            (
                Arc::clone(&entry.pipe),
                entry.callback,
                entry.context,
                cname,
                batch,
                entry.process_error.clone(),
            )
        };
        pipe.drain_read_end();
        if let Some(err) = process_error {
            return Err(err);
        }
        for step in batch {
            let ptr: *const c_void = if step.rdata.is_empty() {
                std::ptr::null()
            } else {
                step.rdata.as_ptr().cast()
            };
            let rdlen = u16::try_from(step.rdata.len()).expect("rdlen");
            // SAFETY: `callback` and `context` match the registered query handle, and `ptr`
            // points to `step.rdata` for the synchronous callback call.
            unsafe {
                callback(
                    sd_ref.as_ptr(),
                    step.flags,
                    step.interface_index,
                    step.error_code,
                    cname.as_ptr().cast::<c_char>(),
                    step.rrtype,
                    step.rrclass,
                    rdlen,
                    ptr,
                    step.ttl,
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
fn dual_a_and_aaaa_returned_together_with_metadata() {
    let provider = FakeHostProvider::new();
    let pipe_a = Arc::new(TestPipe::new());
    let pipe_aaaa = Arc::new(TestPipe::new());

    provider.set_plan(
        4,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a),
            batches: vec![vec![QueryStep::add(
                4,
                K_DNS_SERVICE_TYPE_A,
                vec![192, 168, 1, 42],
                120,
                false,
            )]],
            process_error: None,
        },
    );
    provider.set_plan(
        4,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa),
            batches: vec![vec![QueryStep::add(
                4,
                K_DNS_SERVICE_TYPE_AAAA,
                vec![0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7],
                240,
                false,
            )]],
            process_error: None,
        },
    );
    pipe_a.signal();
    pipe_aaaa.signal();

    let records = resolve_host_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "Printer-01.LOCAL",
        4,
        Duration::from_secs(1),
    )
    .expect("dual lookup succeeds");

    assert_eq!(
        records,
        vec![
            HostAddressRecord {
                host: "printer-01.local.".to_owned(),
                interface_index: 4,
                family: "ipv4",
                address: "192.168.1.42".to_owned(),
                bytes: vec![192, 168, 1, 42],
                ttl: 120,
                scope_id: 0,
            },
            HostAddressRecord {
                host: "printer-01.local.".to_owned(),
                interface_index: 4,
                family: "ipv6",
                address: "fe80::7".to_owned(),
                bytes: vec![0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7],
                ttl: 240,
                scope_id: 4,
            },
        ]
    );
    assert!(provider.all_deallocated_once());
}

#[test]
fn ipv6_scope_id_set_only_for_link_local() {
    let provider = FakeHostProvider::new();
    let pipe_a = Arc::new(TestPipe::new());
    let pipe_aaaa = Arc::new(TestPipe::new());

    let link_local = vec![0xfe, 0x80, 0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8];
    let global = vec![0x20, 0x01, 0x0d, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];

    provider.set_plan(
        9,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a),
            batches: vec![vec![QueryStep::err(
                9,
                K_DNS_SERVICE_TYPE_A,
                K_DNS_SERVICE_ERR_NO_SUCH_RECORD,
            )]],
            process_error: None,
        },
    );
    provider.set_plan(
        9,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa),
            batches: vec![vec![
                QueryStep::add(9, K_DNS_SERVICE_TYPE_AAAA, global.clone(), 60, true),
                QueryStep::add(9, K_DNS_SERVICE_TYPE_AAAA, link_local.clone(), 90, false),
            ]],
            process_error: None,
        },
    );
    pipe_a.signal();
    pipe_aaaa.signal();

    let records = resolve_host_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "nas.local.",
        9,
        Duration::from_secs(1),
    )
    .expect("ipv6 records");

    assert_eq!(records.len(), 2);
    assert_eq!(records[0].address, "2001:db8::1");
    assert_eq!(records[0].bytes, global);
    assert_eq!(records[0].scope_id, 0);
    assert_eq!(records[1].address, "fe80::102:304:506:708");
    assert_eq!(records[1].bytes, link_local);
    assert_eq!(records[1].scope_id, 9);
    assert!(provider.all_deallocated_once());
}

#[test]
fn duplicate_additions_are_deduplicated_with_latest_ttl() {
    let provider = FakeHostProvider::new();
    let pipe_a = Arc::new(TestPipe::new());
    let pipe_aaaa = Arc::new(TestPipe::new());

    provider.set_plan(
        2,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a),
            batches: vec![vec![
                QueryStep::add(2, K_DNS_SERVICE_TYPE_A, vec![10, 0, 0, 5], 30, true),
                QueryStep::add(2, K_DNS_SERVICE_TYPE_A, vec![10, 0, 0, 5], 450, false),
            ]],
            process_error: None,
        },
    );
    provider.set_plan(
        2,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa),
            batches: vec![vec![QueryStep::err(
                2,
                K_DNS_SERVICE_TYPE_AAAA,
                K_DNS_SERVICE_ERR_NO_SUCH_NAME,
            )]],
            process_error: None,
        },
    );
    pipe_a.signal();
    pipe_aaaa.signal();

    let records = resolve_host_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "dup.local",
        2,
        Duration::from_secs(1),
    )
    .expect("dedup succeeds");

    assert_eq!(records.len(), 1);
    assert_eq!(records[0].address, "10.0.0.5");
    assert_eq!(records[0].ttl, 450);
    assert!(provider.all_deallocated_once());
}

#[test]
fn removal_event_removes_record_and_empty_settled_returns_not_found() {
    let provider = FakeHostProvider::new();
    let pipe_a = Arc::new(TestPipe::new());
    let pipe_aaaa = Arc::new(TestPipe::new());

    provider.set_plan(
        3,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a),
            batches: vec![vec![
                QueryStep::add(3, K_DNS_SERVICE_TYPE_A, vec![10, 0, 0, 9], 120, true),
                QueryStep::remove(3, K_DNS_SERVICE_TYPE_A, vec![10, 0, 0, 9], false),
            ]],
            process_error: None,
        },
    );
    provider.set_plan(
        3,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa),
            batches: vec![vec![QueryStep::err(
                3,
                K_DNS_SERVICE_TYPE_AAAA,
                K_DNS_SERVICE_ERR_NO_SUCH_RECORD,
            )]],
            process_error: None,
        },
    );
    pipe_a.signal();
    pipe_aaaa.signal();

    let err = resolve_host_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "gone.local",
        3,
        Duration::from_secs(1),
    )
    .expect_err("all removed must return NotFound");

    assert_eq!(err.kind(), LeafErrorKind::NotFound);
    assert!(provider.all_deallocated_once());
}

#[test]
fn shared_deadline_timeout_and_partial_results() {
    // Case A: neither A nor AAAA delivers -> TimedOut.
    let provider_empty = FakeHostProvider::new();
    let pipe_a = Arc::new(TestPipe::new());
    let pipe_aaaa = Arc::new(TestPipe::new());
    provider_empty.set_plan(
        5,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a),
            batches: Vec::new(),
            process_error: None,
        },
    );
    provider_empty.set_plan(
        5,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa),
            batches: Vec::new(),
            process_error: None,
        },
    );

    let start = Instant::now();
    let err = resolve_host_with_provider(
        Arc::clone(&provider_empty) as Arc<dyn DnsSdProvider>,
        "silent.local",
        5,
        Duration::from_millis(45),
    )
    .expect_err("must time out");
    let elapsed = start.elapsed();
    assert_eq!(err.kind(), LeafErrorKind::TimedOut);
    assert!(
        elapsed >= Duration::from_millis(25),
        "expected genuine bounded wait, elapsed={elapsed:?}"
    );
    assert!(provider_empty.all_deallocated_once());

    // Case B: A arrives before AAAA times out -> partial A results returned on deadline.
    let provider_partial = FakeHostProvider::new();
    let pipe_a2 = Arc::new(TestPipe::new());
    let pipe_aaaa2 = Arc::new(TestPipe::new());
    provider_partial.set_plan(
        5,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a2),
            batches: vec![vec![QueryStep::add(
                5,
                K_DNS_SERVICE_TYPE_A,
                vec![172, 16, 0, 12],
                60,
                false,
            )]],
            process_error: None,
        },
    );
    provider_partial.set_plan(
        5,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa2),
            batches: Vec::new(),
            process_error: None,
        },
    );
    pipe_a2.signal();

    let partial = resolve_host_with_provider(
        Arc::clone(&provider_partial) as Arc<dyn DnsSdProvider>,
        "partial.local",
        5,
        Duration::from_millis(45),
    )
    .expect("partial A result succeeds on shared deadline");

    assert_eq!(partial.len(), 1);
    assert_eq!(partial[0].family, "ipv4");
    assert_eq!(partial[0].address, "172.16.0.12");
    assert!(provider_partial.all_deallocated_once());
}

#[test]
fn interface_isolation_and_foreign_interface_events_ignored() {
    let provider = FakeHostProvider::new();

    let pipe_a_1 = Arc::new(TestPipe::new());
    let pipe_aaaa_1 = Arc::new(TestPipe::new());
    provider.set_plan(
        1,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a_1),
            batches: vec![vec![
                // Foreign interface event must be ignored completely (both record and settle).
                QueryStep::add(99, K_DNS_SERVICE_TYPE_A, vec![1, 2, 3, 4], 60, false),
                QueryStep::add(1, K_DNS_SERVICE_TYPE_A, vec![192, 168, 10, 1], 60, false),
            ]],
            process_error: None,
        },
    );
    provider.set_plan(
        1,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa_1),
            batches: vec![vec![QueryStep::err(
                1,
                K_DNS_SERVICE_TYPE_AAAA,
                K_DNS_SERVICE_ERR_NO_SUCH_RECORD,
            )]],
            process_error: None,
        },
    );
    pipe_a_1.signal();
    pipe_aaaa_1.signal();

    let pipe_a_2 = Arc::new(TestPipe::new());
    let pipe_aaaa_2 = Arc::new(TestPipe::new());
    provider.set_plan(
        2,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a_2),
            batches: vec![vec![QueryStep::add(
                2,
                K_DNS_SERVICE_TYPE_A,
                vec![192, 168, 20, 2],
                60,
                false,
            )]],
            process_error: None,
        },
    );
    provider.set_plan(
        2,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa_2),
            batches: vec![vec![QueryStep::err(
                2,
                K_DNS_SERVICE_TYPE_AAAA,
                K_DNS_SERVICE_ERR_NO_SUCH_RECORD,
            )]],
            process_error: None,
        },
    );
    pipe_a_2.signal();
    pipe_aaaa_2.signal();

    let res_1 = resolve_host_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "shared.local",
        1,
        Duration::from_secs(1),
    )
    .expect("iface 1");
    let res_2 = resolve_host_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "shared.local",
        2,
        Duration::from_secs(1),
    )
    .expect("iface 2");

    assert_eq!(res_1.len(), 1);
    assert_eq!(res_1[0].interface_index, 1);
    assert_eq!(res_1[0].address, "192.168.10.1");
    assert_eq!(res_2.len(), 1);
    assert_eq!(res_2[0].interface_index, 2);
    assert_eq!(res_2[0].address, "192.168.20.2");
    assert!(provider.all_deallocated_once());
}

#[test]
fn invalid_hostnames_and_interfaces_fail_before_provider_access() {
    let _guard = crate::test_support::handle_table_guard();
    let provider = FakeHostProvider::new();
    let loads_before = system_load_count();

    let too_long = format!("{}.local", "a".repeat(64));
    let max_len = format!("{}.local", "a".repeat(63));
    assert_eq!(
        validate_local_hostname(ROUTE, &max_len).expect("63-byte label valid"),
        format!("{}.local.", "a".repeat(63))
    );
    assert_eq!(
        validate_local_hostname(ROUTE, "a-b-1.Local.").expect("trailing dot valid"),
        "a-b-1.local."
    );

    let invalid_hosts = [
        "",
        "builder",
        "worker-7",
        "example.com",
        "a.b.local",
        "sub.host.local.",
        ".local",
        ".local.",
        "foo..local",
        "foo.local..",
        "-bad.local",
        "bad-.local",
        &too_long,
        "foo bar.local",
        "foo_bar.local",
        "foo\0.local",
        "caf\u{00e9}.local",
    ];
    for host in invalid_hosts {
        let err = resolve_host_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            host,
            1,
            Duration::from_millis(50),
        )
        .expect_err("invalid hostname must fail");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument, "host={host:?}");

        let route_err = resolve_host_route(&[Arg::Str(host.to_owned()), Arg::Int(1), Arg::Int(50)])
            .expect_err("route must reject invalid hostname");
        assert_eq!(route_err.kind(), LeafErrorKind::InvalidArgument);
    }

    for bad_iface in [0_i64, -1, i64::from(u32::MAX) + 1] {
        let err = resolve_host_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            "printer.local",
            bad_iface,
            Duration::from_millis(50),
        )
        .expect_err("invalid interface must fail");
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);

        let route_err = resolve_host_route(&[
            Arg::Str("printer.local".to_owned()),
            Arg::Int(bad_iface),
            Arg::Int(50),
        ])
        .expect_err("route must reject invalid interface");
        assert_eq!(route_err.kind(), LeafErrorKind::InvalidArgument);
    }

    for bad_timeout in [-5_i64, MAX_TIMEOUT_MS + 1] {
        let route_err = resolve_host_route(&[
            Arg::Str("printer.local".to_owned()),
            Arg::Int(1),
            Arg::Int(bad_timeout),
        ])
        .expect_err("route must reject invalid timeout");
        assert_eq!(route_err.kind(), LeafErrorKind::InvalidArgument);
    }

    assert_eq!(provider.query_count(), 0);
    assert_eq!(system_load_count(), loads_before);
}

#[test]
fn wire_reply_shape_preserves_all_host_address_fields() {
    let reply = records_to_reply(vec![HostAddressRecord {
        host: "printer.local.".to_owned(),
        interface_index: 4,
        family: "ipv6",
        address: "fe80::7".to_owned(),
        bytes: vec![0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7],
        ttl: 240,
        scope_id: 4,
    }]);
    assert_eq!(
        reply,
        Reply::List(vec![Reply::Map(vec![
            ("host".to_owned(), Reply::Str("printer.local.".to_owned())),
            ("interface_index".to_owned(), Reply::Int(4)),
            ("family".to_owned(), Reply::Str("ipv6".to_owned())),
            ("address".to_owned(), Reply::Str("fe80::7".to_owned())),
            (
                "bytes".to_owned(),
                Reply::Bytes(vec![0xfe, 0x80, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 7]),
            ),
            ("ttl".to_owned(), Reply::Int(240)),
            ("scope_id".to_owned(), Reply::Int(4)),
        ])])
    );
}

#[test]
fn deallocate_exactly_once_on_every_exit_path_and_drop_order() {
    // 1. Partial-open failure: A opens, AAAA open fails -> A is deallocated once and context dropped after.
    let provider_open_fail = FakeHostProvider::new();
    let pipe_a = Arc::new(TestPipe::new());
    provider_open_fail.set_plan(
        7,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a),
            batches: Vec::new(),
            process_error: None,
        },
    );
    provider_open_fail.set_plan(
        7,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: Some(LeafError::unavailable(ROUTE, "aaaa open failed")),
            pipe: Arc::new(TestPipe::new()),
            batches: Vec::new(),
            process_error: None,
        },
    );
    let log_a = Arc::clone(&provider_open_fail);
    let drop_a: Box<dyn FnOnce() + Send> = Box::new(move || {
        log_a.drop_log.lock().expect("drop_log").push("drop_a");
    });
    let log_aaaa = Arc::clone(&provider_open_fail);
    let drop_aaaa: Box<dyn FnOnce() + Send> = Box::new(move || {
        log_aaaa
            .drop_log
            .lock()
            .expect("drop_log")
            .push("drop_aaaa");
    });
    let err = resolve_host_with_provider_and_drop_hooks(
        Arc::clone(&provider_open_fail) as Arc<dyn DnsSdProvider>,
        "openfail.local",
        7,
        Duration::from_millis(50),
        Some(drop_a),
        Some(drop_aaaa),
    )
    .expect_err("partial open failure");
    assert_eq!(err.kind(), LeafErrorKind::Unavailable);
    assert_eq!(provider_open_fail.ref_count(), 1);
    assert!(provider_open_fail.all_deallocated_once());
    // `drop_aaaa` ran before `OwnedServiceRef` for A dropped (`deallocate` then `drop_a`).
    assert_eq!(
        provider_open_fail.take_drop_log(),
        vec!["drop_aaaa", "deallocate", "drop_a"]
    );

    // 2. Process/daemon error path -> both refs deallocated once.
    let provider_err = FakeHostProvider::new();
    let pipe_a_err = Arc::new(TestPipe::new());
    let pipe_aaaa_err = Arc::new(TestPipe::new());
    provider_err.set_plan(
        7,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a_err),
            batches: vec![vec![QueryStep::err(
                7,
                K_DNS_SERVICE_TYPE_A,
                K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
            )]],
            process_error: None,
        },
    );
    provider_err.set_plan(
        7,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa_err),
            batches: Vec::new(),
            process_error: None,
        },
    );
    pipe_a_err.signal();
    let err2 = resolve_host_with_provider(
        Arc::clone(&provider_err) as Arc<dyn DnsSdProvider>,
        "daemonerr.local",
        7,
        Duration::from_secs(1),
    )
    .expect_err("daemon error");
    assert_eq!(err2.kind(), LeafErrorKind::Unavailable);
    assert_eq!(provider_err.ref_count(), 2);
    assert!(provider_err.all_deallocated_once());

    // 3. Asynchronous delivery across thread boundary -> both refs deallocated once.
    let provider_async = FakeHostProvider::new();
    let pipe_a_async = Arc::new(TestPipe::new());
    let pipe_aaaa_async = Arc::new(TestPipe::new());
    provider_async.set_plan(
        8,
        K_DNS_SERVICE_TYPE_A,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_a_async),
            batches: vec![vec![QueryStep::add(
                8,
                K_DNS_SERVICE_TYPE_A,
                vec![192, 168, 8, 8],
                60,
                false,
            )]],
            process_error: None,
        },
    );
    provider_async.set_plan(
        8,
        K_DNS_SERVICE_TYPE_AAAA,
        FakeQueryPlan {
            open_error: None,
            pipe: Arc::clone(&pipe_aaaa_async),
            batches: vec![vec![QueryStep::err(
                8,
                K_DNS_SERVICE_TYPE_AAAA,
                K_DNS_SERVICE_ERR_NO_SUCH_RECORD,
            )]],
            process_error: None,
        },
    );
    let sig_a = Arc::clone(&pipe_a_async);
    let sig_aaaa = Arc::clone(&pipe_aaaa_async);
    let responder = thread::spawn(move || {
        thread::sleep(Duration::from_millis(15));
        sig_a.signal();
        sig_aaaa.signal();
    });
    let ok = resolve_host_with_provider(
        Arc::clone(&provider_async) as Arc<dyn DnsSdProvider>,
        "async.local",
        8,
        Duration::from_secs(1),
    )
    .expect("async resolve succeeds");
    responder.join().expect("responder joined");
    assert_eq!(ok.len(), 1);
    assert_eq!(provider_async.ref_count(), 2);
    assert!(provider_async.all_deallocated_once());
}
