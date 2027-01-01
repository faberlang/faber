use super::{
    BROWSE_ROUTE, BrowseEvent, MAX_TXT_RECORD_LEN, RESOLVE_ROUTE, ResolvedServiceRecord,
    TxtEntryRecord, browse_event_to_reply, browse_route, browse_with_provider,
    browse_with_provider_and_drop_hook, next_route, next_with_timeout, parse_txt_record,
    resolve_service_route, resolve_service_with_provider,
    resolve_service_with_provider_and_drop_hook, resolved_service_to_reply, validate_instance_name,
    validate_service_type,
};
use crate::tcp::mdns::{
    DnsSdProvider, DnsServiceBrowseReply, DnsServiceErrorType, DnsServiceFlags,
    DnsServiceQueryRecordReply, DnsServiceRef, DnsServiceRegisterReply, DnsServiceResolveReply,
    K_DNS_SERVICE_ERR_NO_ERROR, K_DNS_SERVICE_ERR_NO_SUCH_NAME,
    K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING, K_DNS_SERVICE_FLAGS_ADD, MAX_TIMEOUT_MS, RawServiceRef,
    ServiceFd, active_handle_count, close_handle, close_route, reset_handles, system_load_count,
};
use crate::{Arg, LeafError, LeafErrorKind, Reply};
use std::collections::HashMap;
use std::ffi::{CStr, CString};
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
struct BrowseStep {
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    service_name: String,
    regtype: String,
    reply_domain: String,
}

impl BrowseStep {
    fn add(interface_index: u32, service_name: &str, regtype: &str, reply_domain: &str) -> Self {
        Self {
            flags: K_DNS_SERVICE_FLAGS_ADD,
            interface_index,
            error_code: K_DNS_SERVICE_ERR_NO_ERROR,
            service_name: service_name.to_owned(),
            regtype: regtype.to_owned(),
            reply_domain: reply_domain.to_owned(),
        }
    }

    fn remove(interface_index: u32, service_name: &str, regtype: &str, reply_domain: &str) -> Self {
        Self {
            flags: 0,
            interface_index,
            error_code: K_DNS_SERVICE_ERR_NO_ERROR,
            service_name: service_name.to_owned(),
            regtype: regtype.to_owned(),
            reply_domain: reply_domain.to_owned(),
        }
    }

    fn err(interface_index: u32, error_code: DnsServiceErrorType) -> Self {
        Self {
            flags: 0,
            interface_index,
            error_code,
            service_name: String::new(),
            regtype: String::new(),
            reply_domain: String::new(),
        }
    }
}

#[derive(Clone)]
struct ResolveStep {
    flags: DnsServiceFlags,
    interface_index: u32,
    error_code: DnsServiceErrorType,
    fullname: String,
    hosttarget: String,
    port: u16,
    txt_bytes: Vec<u8>,
}

impl ResolveStep {
    fn ok(
        interface_index: u32,
        fullname: &str,
        hosttarget: &str,
        port_network_order: u16,
        txt_bytes: Vec<u8>,
    ) -> Self {
        Self {
            flags: 0,
            interface_index,
            error_code: K_DNS_SERVICE_ERR_NO_ERROR,
            fullname: fullname.to_owned(),
            hosttarget: hosttarget.to_owned(),
            port: port_network_order,
            txt_bytes,
        }
    }

    fn err(interface_index: u32, error_code: DnsServiceErrorType) -> Self {
        Self {
            flags: 0,
            interface_index,
            error_code,
            fullname: String::new(),
            hosttarget: String::new(),
            port: 0,
            txt_bytes: Vec::new(),
        }
    }
}

#[derive(Clone)]
struct FakeBrowsePlan {
    open_error: Option<LeafError>,
    pipe: Arc<TestPipe>,
    batches: Vec<Vec<BrowseStep>>,
    process_error: Option<LeafError>,
}

#[derive(Clone)]
struct FakeResolvePlan {
    open_error: Option<LeafError>,
    pipe: Arc<TestPipe>,
    batches: Vec<Vec<ResolveStep>>,
    process_error: Option<LeafError>,
}

enum FakeOpRef {
    Browse {
        pipe: Arc<TestPipe>,
        callback: DnsServiceBrowseReply,
        context: *mut c_void,
        batches: Vec<Vec<BrowseStep>>,
        process_error: Option<LeafError>,
        deallocated: bool,
    },
    Resolve {
        pipe: Arc<TestPipe>,
        callback: DnsServiceResolveReply,
        context: *mut c_void,
        batches: Vec<Vec<ResolveStep>>,
        process_error: Option<LeafError>,
        deallocated: bool,
    },
}

// SAFETY: `context` belongs exclusively to the owning `OwnedServiceRef` and is invoked
// synchronously on the polling thread prior to `deallocate`.
unsafe impl Send for FakeOpRef {}

struct FakeServiceProvider {
    browse_plans: Mutex<HashMap<(u32, String, String), FakeBrowsePlan>>,
    resolve_plans: Mutex<HashMap<(u32, String, String, String), FakeResolvePlan>>,
    refs: Mutex<HashMap<usize, FakeOpRef>>,
    next_ptr: AtomicUsize,
    browse_calls: AtomicUsize,
    resolve_calls: AtomicUsize,
    deallocate_counts: Mutex<HashMap<usize, usize>>,
    drop_log: Mutex<Vec<&'static str>>,
}

impl FakeServiceProvider {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            browse_plans: Mutex::new(HashMap::new()),
            resolve_plans: Mutex::new(HashMap::new()),
            refs: Mutex::new(HashMap::new()),
            next_ptr: AtomicUsize::new(0x5000),
            browse_calls: AtomicUsize::new(0),
            resolve_calls: AtomicUsize::new(0),
            deallocate_counts: Mutex::new(HashMap::new()),
            drop_log: Mutex::new(Vec::new()),
        })
    }

    fn set_browse_plan(&self, iface: u32, regtype: &str, domain: &str, plan: FakeBrowsePlan) {
        self.browse_plans
            .lock()
            .expect("browse_plans")
            .insert((iface, regtype.to_owned(), domain.to_owned()), plan);
    }

    fn set_resolve_plan(
        &self,
        iface: u32,
        instance: &str,
        regtype: &str,
        domain: &str,
        plan: FakeResolvePlan,
    ) {
        self.resolve_plans.lock().expect("resolve_plans").insert(
            (
                iface,
                instance.to_owned(),
                regtype.to_owned(),
                domain.to_owned(),
            ),
            plan,
        );
    }

    fn provider_call_count(&self) -> usize {
        self.browse_calls.load(Ordering::Relaxed) + self.resolve_calls.load(Ordering::Relaxed)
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

impl DnsSdProvider for FakeServiceProvider {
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
            "query_record not configured in fake service provider",
        ))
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
        self.browse_calls.fetch_add(1, Ordering::Relaxed);
        let reg = regtype.to_string_lossy().into_owned();
        let dom = domain.to_string_lossy().into_owned();
        let plan = self
            .browse_plans
            .lock()
            .expect("browse_plans")
            .remove(&(interface_index, reg.clone(), dom.clone()))
            .unwrap_or_else(|| FakeBrowsePlan {
                open_error: Some(LeafError::unavailable(
                    route,
                    format!("missing browse plan for iface={interface_index} {reg} {dom}"),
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
            FakeOpRef::Browse {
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
        self.resolve_calls.fetch_add(1, Ordering::Relaxed);
        let inst = name.to_string_lossy().into_owned();
        let reg = regtype.to_string_lossy().into_owned();
        let dom = domain.to_string_lossy().into_owned();
        let plan = self
            .resolve_plans
            .lock()
            .expect("resolve_plans")
            .remove(&(interface_index, inst.clone(), reg.clone(), dom.clone()))
            .unwrap_or_else(|| FakeResolvePlan {
                open_error: Some(LeafError::unavailable(
                    route,
                    format!("missing resolve plan for iface={interface_index} {inst} {reg} {dom}"),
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
            FakeOpRef::Resolve {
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
            "register not configured in fake service provider",
        ))
    }

    fn sock_fd(&self, route: &'static str, sd_ref: &RawServiceRef) -> Result<ServiceFd, LeafError> {
        let key = sd_ref.as_ptr() as usize;
        let refs = self.refs.lock().expect("refs");
        let entry = refs
            .get(&key)
            .ok_or_else(|| LeafError::closed(route, "unknown fake ref"))?;
        let fd = match entry {
            FakeOpRef::Browse { pipe, .. } | FakeOpRef::Resolve { pipe, .. } => pipe.read_fd,
        };
        Ok(fd)
    }

    fn process_result(
        &self,
        _route: &'static str,
        sd_ref: &RawServiceRef,
    ) -> Result<(), LeafError> {
        let key = sd_ref.as_ptr() as usize;
        enum Dispatched {
            Browse {
                pipe: Arc<TestPipe>,
                callback: DnsServiceBrowseReply,
                context: *mut c_void,
                batch: Vec<BrowseStep>,
                process_error: Option<LeafError>,
            },
            Resolve {
                pipe: Arc<TestPipe>,
                callback: DnsServiceResolveReply,
                context: *mut c_void,
                batch: Vec<ResolveStep>,
                process_error: Option<LeafError>,
            },
        }
        let dispatched = {
            let mut refs = self.refs.lock().expect("refs");
            let entry = refs.get_mut(&key).expect("registered fake ref");
            match entry {
                FakeOpRef::Browse {
                    pipe,
                    callback,
                    context,
                    batches,
                    process_error,
                    deallocated,
                } => {
                    assert!(!*deallocated, "process_result called after deallocate");
                    let batch = if batches.is_empty() {
                        Vec::new()
                    } else {
                        batches.remove(0)
                    };
                    Dispatched::Browse {
                        pipe: Arc::clone(pipe),
                        callback: *callback,
                        context: *context,
                        batch,
                        process_error: process_error.clone(),
                    }
                }
                FakeOpRef::Resolve {
                    pipe,
                    callback,
                    context,
                    batches,
                    process_error,
                    deallocated,
                } => {
                    assert!(!*deallocated, "process_result called after deallocate");
                    let batch = if batches.is_empty() {
                        Vec::new()
                    } else {
                        batches.remove(0)
                    };
                    Dispatched::Resolve {
                        pipe: Arc::clone(pipe),
                        callback: *callback,
                        context: *context,
                        batch,
                        process_error: process_error.clone(),
                    }
                }
            }
        };

        match dispatched {
            Dispatched::Browse {
                pipe,
                callback,
                context,
                batch,
                process_error,
            } => {
                pipe.drain_read_end();
                if let Some(err) = process_error {
                    return Err(err);
                }
                for step in batch {
                    let c_name = CString::new(step.service_name).expect("c_name");
                    let c_reg = CString::new(step.regtype).expect("c_reg");
                    let c_dom = CString::new(step.reply_domain).expect("c_dom");
                    // SAFETY: `callback` and `context` match the registered browse handle.
                    unsafe {
                        callback(
                            sd_ref.as_ptr(),
                            step.flags,
                            step.interface_index,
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
            Dispatched::Resolve {
                pipe,
                callback,
                context,
                batch,
                process_error,
            } => {
                pipe.drain_read_end();
                if let Some(err) = process_error {
                    return Err(err);
                }
                for step in batch {
                    let c_full = CString::new(step.fullname).expect("c_full");
                    let c_host = CString::new(step.hosttarget).expect("c_host");
                    let txt_ptr = if step.txt_bytes.is_empty() {
                        std::ptr::null()
                    } else {
                        step.txt_bytes.as_ptr()
                    };
                    let txt_len = u16::try_from(step.txt_bytes.len()).expect("txt_len");
                    // SAFETY: `callback` and `context` match the registered resolve handle.
                    unsafe {
                        callback(
                            sd_ref.as_ptr(),
                            step.flags,
                            step.interface_index,
                            step.error_code,
                            c_full.as_ptr().cast::<c_char>(),
                            c_host.as_ptr().cast::<c_char>(),
                            step.port,
                            txt_len,
                            txt_ptr,
                            context,
                        );
                    }
                }
                Ok(())
            }
        }
    }

    fn deallocate(&self, sd_ref: RawServiceRef) {
        let key = sd_ref.as_ptr() as usize;
        self.drop_log.lock().expect("drop_log").push("deallocate");
        {
            let mut counts = self.deallocate_counts.lock().expect("counts");
            *counts.entry(key).or_insert(0) += 1;
        }
        let mut refs = self.refs.lock().expect("refs");
        if let Some(entry) = refs.get_mut(&key) {
            match entry {
                FakeOpRef::Browse { deallocated, .. } | FakeOpRef::Resolve { deallocated, .. } => {
                    *deallocated = true;
                }
            }
        }
    }
}

fn encode_txt(entries: &[&[u8]]) -> Vec<u8> {
    let mut out = Vec::new();
    for entry in entries {
        out.push(u8::try_from(entry.len()).expect("entry <= 255"));
        out.extend_from_slice(entry);
    }
    out
}

#[test]
fn same_named_instances_isolated_per_interface_and_foreign_ignored() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeServiceProvider::new();

    let pipe1 = Arc::new(TestPipe::new());
    provider.set_browse_plan(
        1,
        "_http._tcp",
        "local.",
        FakeBrowsePlan {
            open_error: None,
            pipe: Arc::clone(&pipe1),
            batches: vec![vec![
                // Foreign interface and non-local domain must be ignored.
                BrowseStep::add(99, "SharedSvc", "_http._tcp.", "local."),
                BrowseStep::add(1, "RemoteSvc", "_http._tcp.", "example.com."),
                BrowseStep::add(1, "SharedSvc", "_http._tcp.", "local."),
            ]],
            process_error: None,
        },
    );
    let pipe2 = Arc::new(TestPipe::new());
    provider.set_browse_plan(
        2,
        "_http._tcp",
        "local.",
        FakeBrowsePlan {
            open_error: None,
            pipe: Arc::clone(&pipe2),
            batches: vec![vec![BrowseStep::add(
                2,
                "SharedSvc",
                "_http._tcp.",
                "local.",
            )]],
            process_error: None,
        },
    );
    pipe1.signal();
    pipe2.signal();

    let id1 = browse_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "_HTTP._TCP.",
        1,
    )
    .expect("browse iface 1");
    let id2 = browse_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "_http._tcp",
        2,
    )
    .expect("browse iface 2");

    let ev1 = next_with_timeout(id1, Duration::from_secs(1)).expect("iface 1 event");
    let ev2 = next_with_timeout(id2, Duration::from_secs(1)).expect("iface 2 event");

    assert_eq!(
        ev1,
        BrowseEvent {
            kind: "added",
            interface_index: 1,
            instance: "SharedSvc".to_owned(),
            service_type: "_http._tcp".to_owned(),
            domain: "local.".to_owned(),
        }
    );
    assert_eq!(
        ev2,
        BrowseEvent {
            kind: "added",
            interface_index: 2,
            instance: "SharedSvc".to_owned(),
            service_type: "_http._tcp".to_owned(),
            domain: "local.".to_owned(),
        }
    );

    close_handle(id1);
    close_handle(id2);
    assert!(provider.all_deallocated_once());
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn instance_names_with_spaces_dots_punctuation_and_mixed_case_preserved_verbatim() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeServiceProvider::new();

    let raw_instance = "My Printer.v2 (Lab)";
    let pipe_b = Arc::new(TestPipe::new());
    provider.set_browse_plan(
        3,
        "_ipp._tcp",
        "local.",
        FakeBrowsePlan {
            open_error: None,
            pipe: Arc::clone(&pipe_b),
            batches: vec![vec![BrowseStep::add(
                3,
                raw_instance,
                "_ipp._tcp.",
                "local.",
            )]],
            process_error: None,
        },
    );
    pipe_b.signal();

    let id = browse_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "_ipp._tcp",
        3,
    )
    .expect("browse");
    let ev = next_with_timeout(id, Duration::from_secs(1)).expect("browse event");
    assert_eq!(ev.instance, raw_instance);
    close_handle(id);

    let pipe_r = Arc::new(TestPipe::new());
    provider.set_resolve_plan(
        3,
        raw_instance,
        "_ipp._tcp",
        "local.",
        FakeResolvePlan {
            open_error: None,
            pipe: Arc::clone(&pipe_r),
            batches: vec![vec![ResolveStep::ok(
                3,
                r"My\032Printer\.v2\032\(Lab\)._ipp._tcp.local.",
                "Lab-Printer.LOCAL",
                631u16.to_be(),
                vec![0],
            )]],
            process_error: None,
        },
    );
    pipe_r.signal();

    let resolved = resolve_service_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        raw_instance,
        "_IPP._TCP.",
        3,
        Duration::from_secs(1),
    )
    .expect("resolve");
    assert_eq!(resolved.instance, raw_instance);
    assert_eq!(resolved.service_type, "_ipp._tcp");
    assert_eq!(resolved.domain, "local.");
    assert_eq!(resolved.interface_index, 3);
    assert_eq!(resolved.host, "lab-printer.local.");
    assert_eq!(resolved.port, 631);
    assert!(resolved.txt.is_empty());
    assert!(provider.all_deallocated_once());
}

#[test]
fn browse_coalesces_duplicate_adds_and_spurious_removes_and_tracks_add_remove_add() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeServiceProvider::new();
    let pipe = Arc::new(TestPipe::new());

    provider.set_browse_plan(
        4,
        "_http._tcp",
        "local.",
        FakeBrowsePlan {
            open_error: None,
            pipe: Arc::clone(&pipe),
            batches: vec![vec![
                // Spurious remove for unknown instance -> coalesced/skipped.
                BrowseStep::remove(4, "Ghost", "_http._tcp.", "local."),
                // First ADD -> emits added ("Web UI").
                BrowseStep::add(4, "Web UI", "_http._tcp.", "local."),
                // Case-insensitive duplicate ADD -> coalesced/skipped.
                BrowseStep::add(4, "web ui", "_http._tcp.", "local."),
                // REMOVE -> emits removed ("web ui" or "Web UI" from callback).
                BrowseStep::remove(4, "Web UI", "_http._tcp.", "local."),
                // Duplicate REMOVE -> coalesced/skipped.
                BrowseStep::remove(4, "Web UI", "_http._tcp.", "local."),
                // Second ADD -> emits added again.
                BrowseStep::add(4, "Web UI", "_http._tcp.", "local."),
            ]],
            process_error: None,
        },
    );
    pipe.signal();

    let id = browse_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "_http._tcp",
        4,
    )
    .expect("browse");

    let ev1 = next_with_timeout(id, Duration::from_secs(1)).expect("1st add");
    assert_eq!(ev1.kind, "added");
    assert_eq!(ev1.instance, "Web UI");

    let ev2 = next_with_timeout(id, Duration::from_secs(1)).expect("remove");
    assert_eq!(ev2.kind, "removed");
    assert_eq!(ev2.instance, "Web UI");

    let ev3 = next_with_timeout(id, Duration::from_secs(1)).expect("2nd add");
    assert_eq!(ev3.kind, "added");
    assert_eq!(ev3.instance, "Web UI");

    let timeout_err = next_with_timeout(id, Duration::from_millis(20)).expect_err("no more events");
    assert_eq!(timeout_err.kind(), LeafErrorKind::TimedOut);

    close_handle(id);
    assert!(provider.all_deallocated_once());
}

#[test]
fn service_resolution_converts_network_order_port_and_rejects_non_local_host() {
    let provider = FakeServiceProvider::new();
    let pipe = Arc::new(TestPipe::new());
    provider.set_resolve_plan(
        2,
        "api",
        "_http._tcp",
        "local.",
        FakeResolvePlan {
            open_error: None,
            pipe: Arc::clone(&pipe),
            batches: vec![vec![ResolveStep::ok(
                2,
                "api._http._tcp.local.",
                "Node-1.local.",
                8080u16.to_be(),
                encode_txt(&[b"path=/v1"]),
            )]],
            process_error: None,
        },
    );
    pipe.signal();

    let resolved = resolve_service_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "api",
        "_http._tcp",
        2,
        Duration::from_secs(1),
    )
    .expect("resolve port 8080");
    assert_eq!(resolved.port, 8080);
    assert_eq!(resolved.host, "node-1.local.");
    assert!(provider.all_deallocated_once());

    // Non-.local hosttarget must be rejected.
    let provider_bad_host = FakeServiceProvider::new();
    let pipe_bad = Arc::new(TestPipe::new());
    provider_bad_host.set_resolve_plan(
        2,
        "api",
        "_http._tcp",
        "local.",
        FakeResolvePlan {
            open_error: None,
            pipe: Arc::clone(&pipe_bad),
            batches: vec![vec![ResolveStep::ok(
                2,
                "api._http._tcp.local.",
                "evil.example.com.",
                8080u16.to_be(),
                vec![0],
            )]],
            process_error: None,
        },
    );
    pipe_bad.signal();
    let err = resolve_service_with_provider(
        Arc::clone(&provider_bad_host) as Arc<dyn DnsSdProvider>,
        "api",
        "_http._tcp",
        2,
        Duration::from_secs(1),
    )
    .expect_err("non-.local target must be rejected");
    assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    assert!(provider_bad_host.all_deallocated_once());
}

#[test]
fn txt_parsing_handles_binary_empty_valueless_and_rejects_truncated_or_oversized() {
    assert_eq!(
        parse_txt_record(RESOLVE_ROUTE, &[]).expect("empty slice"),
        Vec::new()
    );
    assert_eq!(
        parse_txt_record(RESOLVE_ROUTE, &[0]).expect("rfc6763 single zero byte"),
        Vec::new()
    );

    let bin_entry = b"bin=\xff\x00\xab";
    let empty_val = b"k=";
    let flag = b"flag";
    let wire = encode_txt(&[bin_entry, empty_val, flag]);
    let parsed = parse_txt_record(RESOLVE_ROUTE, &wire).expect("valid txt");
    assert_eq!(
        parsed,
        vec![
            TxtEntryRecord {
                key: "bin".to_owned(),
                value: Some(vec![0xff, 0x00, 0xab]),
                has_value: true,
                raw: bin_entry.to_vec(),
            },
            TxtEntryRecord {
                key: "k".to_owned(),
                value: Some(Vec::new()),
                has_value: true,
                raw: empty_val.to_vec(),
            },
            TxtEntryRecord {
                key: "flag".to_owned(),
                value: None,
                has_value: false,
                raw: flag.to_vec(),
            },
        ]
    );

    // Truncated entry rejected.
    let truncated = vec![5, b'a', b'=', b'1'];
    assert!(parse_txt_record(RESOLVE_ROUTE, &truncated).is_err());

    // Oversized (> 1300 bytes) TXT rejected.
    let mut oversized = Vec::with_capacity(MAX_TXT_RECORD_LEN + 1);
    while oversized.len() <= MAX_TXT_RECORD_LEN {
        oversized.push(200);
        oversized.extend(std::iter::repeat_n(b'x', 200));
    }
    assert!(parse_txt_record(RESOLVE_ROUTE, &oversized).is_err());

    // Also verify end-to-end through `resolve_service_with_provider`.
    let provider = FakeServiceProvider::new();
    let pipe = Arc::new(TestPipe::new());
    provider.set_resolve_plan(
        6,
        "dev",
        "_hap._tcp",
        "local.",
        FakeResolvePlan {
            open_error: None,
            pipe: Arc::clone(&pipe),
            batches: vec![vec![ResolveStep::ok(
                6,
                "dev._hap._tcp.local.",
                "dev.local.",
                0x1F90u16.to_be(),
                wire,
            )]],
            process_error: None,
        },
    );
    pipe.signal();
    let resolved = resolve_service_with_provider(
        Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
        "dev",
        "_hap._tcp",
        6,
        Duration::from_secs(1),
    )
    .expect("resolve with binary txt");
    assert_eq!(resolved.txt.len(), 3);
    assert_eq!(resolved.txt[0].value, Some(vec![0xff, 0x00, 0xab]));
    assert!(provider.all_deallocated_once());
}

#[test]
fn close_during_blocked_next_wakes_promptly_and_daemon_disconnect_surfaces_unavailable() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();

    // Case A: close_handle during blocked next wakes promptly with Closed and deallocates once.
    let provider_close = FakeServiceProvider::new();
    let pipe_close = Arc::new(TestPipe::new());
    let log_drop = Arc::clone(&provider_close);
    let drop_hook: Box<dyn FnOnce() + Send> = Box::new(move || {
        log_drop
            .drop_log
            .lock()
            .expect("drop_log")
            .push("drop_context");
    });
    provider_close.set_browse_plan(
        5,
        "_http._tcp",
        "local.",
        FakeBrowsePlan {
            open_error: None,
            pipe: Arc::clone(&pipe_close),
            batches: Vec::new(),
            process_error: None,
        },
    );
    let id_close = browse_with_provider_and_drop_hook(
        Arc::clone(&provider_close) as Arc<dyn DnsSdProvider>,
        "_http._tcp",
        5,
        Some(drop_hook),
    )
    .expect("open browse");

    let start = Instant::now();
    let closer = thread::spawn(move || {
        thread::sleep(Duration::from_millis(30));
        assert_eq!(
            close_route(&[Arg::Int(id_close)]).expect("close_route"),
            Reply::Unit
        );
    });
    let err = next_with_timeout(id_close, Duration::from_secs(10)).expect_err("woken by close");
    let elapsed = start.elapsed();
    closer.join().expect("closer joined");
    assert_eq!(err.kind(), LeafErrorKind::Closed);
    assert!(
        elapsed < Duration::from_secs(2),
        "close wake took too long: {elapsed:?}"
    );
    assert!(provider_close.all_deallocated_once());
    assert_eq!(
        provider_close.take_drop_log(),
        vec!["deallocate", "drop_context"]
    );
    // Repeat close is idempotent.
    assert_eq!(
        close_route(&[Arg::Int(id_close)]).expect("repeat close"),
        Reply::Unit
    );
    assert!(provider_close.all_deallocated_once());

    // Case B: daemon disconnect on browse surfaces Unavailable and deallocates once.
    let provider_disc = FakeServiceProvider::new();
    let pipe_disc = Arc::new(TestPipe::new());
    provider_disc.set_browse_plan(
        5,
        "_http._tcp",
        "local.",
        FakeBrowsePlan {
            open_error: None,
            pipe: Arc::clone(&pipe_disc),
            batches: vec![vec![BrowseStep::err(
                5,
                K_DNS_SERVICE_ERR_SERVICE_NOT_RUNNING,
            )]],
            process_error: None,
        },
    );
    pipe_disc.signal();
    let id_disc = browse_with_provider(
        Arc::clone(&provider_disc) as Arc<dyn DnsSdProvider>,
        "_http._tcp",
        5,
    )
    .expect("open browse disc");
    let disc_err = next_with_timeout(id_disc, Duration::from_secs(1)).expect_err("daemon error");
    assert_eq!(disc_err.kind(), LeafErrorKind::Unavailable);
    assert!(provider_disc.all_deallocated_once());
    assert_eq!(
        next_with_timeout(id_disc, Duration::from_millis(10))
            .expect_err("closed after error")
            .kind(),
        LeafErrorKind::Closed
    );

    // Case C: POLLHUP on resolve surfaces Unavailable and deallocates once.
    let provider_res_disc = FakeServiceProvider::new();
    let pipe_res_disc = Arc::new(TestPipe::new());
    provider_res_disc.set_resolve_plan(
        5,
        "svc",
        "_http._tcp",
        "local.",
        FakeResolvePlan {
            open_error: None,
            pipe: Arc::clone(&pipe_res_disc),
            batches: Vec::new(),
            process_error: None,
        },
    );
    pipe_res_disc.close_write_end();
    let log_res_drop = Arc::clone(&provider_res_disc);
    let res_drop_hook: Box<dyn FnOnce() + Send> = Box::new(move || {
        log_res_drop
            .drop_log
            .lock()
            .expect("drop_log")
            .push("drop_context");
    });
    let res_err = resolve_service_with_provider_and_drop_hook(
        Arc::clone(&provider_res_disc) as Arc<dyn DnsSdProvider>,
        "svc",
        "_http._tcp",
        5,
        Duration::from_secs(1),
        Some(res_drop_hook),
    )
    .expect_err("pollhup on resolve");
    assert_eq!(res_err.kind(), LeafErrorKind::Unavailable);
    assert!(provider_res_disc.all_deallocated_once());
    assert_eq!(
        provider_res_disc.take_drop_log(),
        vec!["deallocate", "drop_context"]
    );

    // Case D: callback error on resolve surfaces mapped error and deallocates once.
    let provider_res_nosuch = FakeServiceProvider::new();
    let pipe_res_nosuch = Arc::new(TestPipe::new());
    provider_res_nosuch.set_resolve_plan(
        5,
        "missing",
        "_http._tcp",
        "local.",
        FakeResolvePlan {
            open_error: None,
            pipe: Arc::clone(&pipe_res_nosuch),
            batches: vec![vec![ResolveStep::err(5, K_DNS_SERVICE_ERR_NO_SUCH_NAME)]],
            process_error: None,
        },
    );
    pipe_res_nosuch.signal();
    let err_nosuch = resolve_service_with_provider(
        Arc::clone(&provider_res_nosuch) as Arc<dyn DnsSdProvider>,
        "missing",
        "_http._tcp",
        5,
        Duration::from_secs(1),
    )
    .expect_err("no such name");
    assert_eq!(err_nosuch.kind(), LeafErrorKind::NotFound);
    assert!(provider_res_nosuch.all_deallocated_once());
    assert_eq!(active_handle_count(), 0);
}

#[test]
fn invalid_inputs_rejected_before_any_provider_access() {
    let _guard = crate::test_support::handle_table_guard();
    reset_handles();
    let provider = FakeServiceProvider::new();
    let loads_before = system_load_count();

    assert_eq!(
        validate_service_type(BROWSE_ROUTE, "_HTTP._TCP.").expect("valid"),
        "_http._tcp"
    );
    assert_eq!(
        validate_service_type(BROWSE_ROUTE, "_a-1._udp").expect("valid"),
        "_a-1._udp"
    );
    assert_eq!(
        validate_service_type(BROWSE_ROUTE, "_1a._tcp").expect("valid"),
        "_1a._tcp"
    );
    assert_eq!(
        validate_instance_name(RESOLVE_ROUTE, "Café ☕").expect("valid utf8"),
        "Café ☕"
    );

    let invalid_service_types = [
        "",
        "_services._dns-sd._udp",
        "_services._dns-sd._udp.",
        "_http._tcp,_sub",
        "_http._tcp..local",
        "_http._tcp..",
        "_a._b._tcp",
        "http._tcp",
        "_http._sctp",
        "_http",
        "_._tcp",
        "_123._tcp",
        "_-a._tcp",
        "_a-._tcp",
        "_a--b._tcp",
        "_1234567890123456._tcp",
        "_ht tp._tcp",
        " _http._tcp",
        "_http._tcp ",
        "_ht\0p._tcp",
        "_caf\u{00e9}._tcp",
    ];

    for bad_svc in invalid_service_types {
        let err = browse_with_provider(Arc::clone(&provider) as Arc<dyn DnsSdProvider>, bad_svc, 1)
            .expect_err("invalid service type");
        assert_eq!(
            err.kind(),
            LeafErrorKind::InvalidArgument,
            "svc={bad_svc:?}"
        );

        let route_err =
            browse_route(&[Arg::Str(bad_svc.to_owned()), Arg::Int(1)]).expect_err("route reject");
        assert_eq!(route_err.kind(), LeafErrorKind::InvalidArgument);

        let res_err = resolve_service_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            "My Printer",
            bad_svc,
            1,
            Duration::from_millis(50),
        )
        .expect_err("resolve reject");
        assert_eq!(res_err.kind(), LeafErrorKind::InvalidArgument);

        let res_route_err = resolve_service_route(&[
            Arg::Str("My Printer".to_owned()),
            Arg::Str(bad_svc.to_owned()),
            Arg::Int(1),
            Arg::Int(50),
        ])
        .expect_err("resolve route reject");
        assert_eq!(res_route_err.kind(), LeafErrorKind::InvalidArgument);
    }

    let too_long_instance = "a".repeat(64);
    let invalid_instances = [
        "",
        too_long_instance.as_str(),
        "bad\0name",
        "bad\nname",
        "bad\rname",
        "bad\tname",
        "bad\x1fname",
        "bad\x7fname",
    ];
    for bad_inst in invalid_instances {
        let res_err = resolve_service_with_provider(
            Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
            bad_inst,
            "_http._tcp",
            1,
            Duration::from_millis(50),
        )
        .expect_err("invalid instance");
        assert_eq!(
            res_err.kind(),
            LeafErrorKind::InvalidArgument,
            "inst={bad_inst:?}"
        );

        let res_route_err = resolve_service_route(&[
            Arg::Str(bad_inst.to_owned()),
            Arg::Str("_http._tcp".to_owned()),
            Arg::Int(1),
            Arg::Int(50),
        ])
        .expect_err("resolve route reject instance");
        assert_eq!(res_route_err.kind(), LeafErrorKind::InvalidArgument);
    }

    for bad_iface in [0_i64, -1, i64::from(u32::MAX) + 1] {
        assert_eq!(
            browse_with_provider(
                Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
                "_http._tcp",
                bad_iface,
            )
            .expect_err("bad iface")
            .kind(),
            LeafErrorKind::InvalidArgument
        );
        assert_eq!(
            browse_route(&[Arg::Str("_http._tcp".to_owned()), Arg::Int(bad_iface)])
                .expect_err("bad iface route")
                .kind(),
            LeafErrorKind::InvalidArgument
        );
        assert_eq!(
            resolve_service_with_provider(
                Arc::clone(&provider) as Arc<dyn DnsSdProvider>,
                "Printer",
                "_http._tcp",
                bad_iface,
                Duration::from_millis(50),
            )
            .expect_err("bad iface resolve")
            .kind(),
            LeafErrorKind::InvalidArgument
        );
        assert_eq!(
            resolve_service_route(&[
                Arg::Str("Printer".to_owned()),
                Arg::Str("_http._tcp".to_owned()),
                Arg::Int(bad_iface),
                Arg::Int(50),
            ])
            .expect_err("bad iface resolve route")
            .kind(),
            LeafErrorKind::InvalidArgument
        );
    }

    for bad_timeout in [-5_i64, MAX_TIMEOUT_MS + 1] {
        assert_eq!(
            next_route(&[Arg::Int(1), Arg::Int(bad_timeout)])
                .expect_err("bad timeout next")
                .kind(),
            LeafErrorKind::InvalidArgument
        );
        assert_eq!(
            resolve_service_route(&[
                Arg::Str("Printer".to_owned()),
                Arg::Str("_http._tcp".to_owned()),
                Arg::Int(1),
                Arg::Int(bad_timeout),
            ])
            .expect_err("bad timeout resolve")
            .kind(),
            LeafErrorKind::InvalidArgument
        );
    }

    assert_eq!(provider.provider_call_count(), 0);
    assert_eq!(system_load_count(), loads_before);
}

#[test]
fn wire_reply_shapes_for_browse_event_and_resolved_service() {
    let browse_reply = browse_event_to_reply(BrowseEvent {
        kind: "added",
        interface_index: 4,
        instance: "My Printer.v2 (Lab)".to_owned(),
        service_type: "_ipp._tcp".to_owned(),
        domain: "local.".to_owned(),
    });
    assert_eq!(
        browse_reply,
        Reply::Map(vec![
            ("kind".to_owned(), Reply::Str("added".to_owned())),
            ("interface_index".to_owned(), Reply::Int(4)),
            (
                "instance".to_owned(),
                Reply::Str("My Printer.v2 (Lab)".to_owned()),
            ),
            (
                "service_type".to_owned(),
                Reply::Str("_ipp._tcp".to_owned())
            ),
            ("domain".to_owned(), Reply::Str("local.".to_owned())),
        ])
    );

    let resolved_reply = resolved_service_to_reply(ResolvedServiceRecord {
        instance: "My Printer.v2 (Lab)".to_owned(),
        service_type: "_ipp._tcp".to_owned(),
        domain: "local.".to_owned(),
        interface_index: 4,
        host: "lab-printer.local.".to_owned(),
        port: 631,
        txt: vec![
            TxtEntryRecord {
                key: "rp".to_owned(),
                value: Some(b"ipp/print".to_vec()),
                has_value: true,
                raw: b"rp=ipp/print".to_vec(),
            },
            TxtEntryRecord {
                key: "duplex".to_owned(),
                value: None,
                has_value: false,
                raw: b"duplex".to_vec(),
            },
        ],
    });
    assert_eq!(
        resolved_reply,
        Reply::Map(vec![
            (
                "instance".to_owned(),
                Reply::Str("My Printer.v2 (Lab)".to_owned()),
            ),
            (
                "service_type".to_owned(),
                Reply::Str("_ipp._tcp".to_owned())
            ),
            ("domain".to_owned(), Reply::Str("local.".to_owned())),
            ("interface_index".to_owned(), Reply::Int(4)),
            (
                "host".to_owned(),
                Reply::Str("lab-printer.local.".to_owned())
            ),
            ("port".to_owned(), Reply::Int(631)),
            (
                "txt".to_owned(),
                Reply::List(vec![
                    Reply::Map(vec![
                        ("key".to_owned(), Reply::Str("rp".to_owned())),
                        ("value".to_owned(), Reply::Bytes(b"ipp/print".to_vec())),
                        ("has_value".to_owned(), Reply::Bool(true)),
                        ("raw".to_owned(), Reply::Bytes(b"rp=ipp/print".to_vec())),
                    ]),
                    Reply::Map(vec![
                        ("key".to_owned(), Reply::Str("duplex".to_owned())),
                        ("value".to_owned(), Reply::Bytes(Vec::new())),
                        ("has_value".to_owned(), Reply::Bool(false)),
                        ("raw".to_owned(), Reply::Bytes(b"duplex".to_vec())),
                    ]),
                ]),
            ),
        ])
    );
}
