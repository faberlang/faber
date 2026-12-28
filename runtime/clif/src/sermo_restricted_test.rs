//! Focused tests for restricted `sermo` recognition, dispatch, caching, fallback
//! precedence, local static handlers, and type-erased wire-stream cancellation/close.

use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use faber_leaf::registry::{
    FallbackDescriptor, STDIO_SERVICE, ServiceDescriptor, ServiceFamily, TCP_SERVICE,
};
use faber_leaf::{Arg, LeafError, LeafErrorKind, Reply};

use super::restricted;
use super::sermo_wire::{WireStreamEvent, WireStreamHandle, WireStreamHooks};
use super::{
    CONVERSATIONS, Conversation, Opener, drain_with, finish_with, receive_with, send_with, slot,
};
use crate::services::{ServiceBinding, with_binding};
use crate::{Arena, Present, TAG_INT, TAG_TEXT};

const CONSOLE_ONLY: &[ServiceDescriptor] = &[STDIO_SERVICE];
const TCP_ONLY: &[ServiceDescriptor] = &[TCP_SERVICE];

static PRIMARY_LEAF_CALLS: AtomicUsize = AtomicUsize::new(0);
static SECONDARY_LEAF_CALLS: AtomicUsize = AtomicUsize::new(0);
static CHANNEL_FB_CALLS: AtomicUsize = AtomicUsize::new(0);
static MESH_FB_CALLS: AtomicUsize = AtomicUsize::new(0);
static CHANNEL_FB_ACTIVE: AtomicBool = AtomicBool::new(false);
static MESH_FB_ACTIVE: AtomicBool = AtomicBool::new(false);
static LEAF_SHOULD_FAIL: AtomicBool = AtomicBool::new(false);
static FAKE_STREAM_CLOSES: AtomicUsize = AtomicUsize::new(0);
static FAKE_STREAM_FINISHES: AtomicUsize = AtomicUsize::new(0);

fn reset_fallback_counters() {
    PRIMARY_LEAF_CALLS.store(0, Ordering::SeqCst);
    SECONDARY_LEAF_CALLS.store(0, Ordering::SeqCst);
    CHANNEL_FB_CALLS.store(0, Ordering::SeqCst);
    MESH_FB_CALLS.store(0, Ordering::SeqCst);
    CHANNEL_FB_ACTIVE.store(false, Ordering::SeqCst);
    MESH_FB_ACTIVE.store(false, Ordering::SeqCst);
    LEAF_SHOULD_FAIL.store(false, Ordering::SeqCst);
}

fn reset_stream_counters() {
    FAKE_STREAM_CLOSES.store(0, Ordering::SeqCst);
    FAKE_STREAM_FINISHES.store(0, Ordering::SeqCst);
}

fn norm_id(route: &str) -> Cow<'_, str> {
    Cow::Borrowed(route)
}

fn primary_leaf_serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if route == "@acme/svc:leaf" || route == "faber:test/once" {
        PRIMARY_LEAF_CALLS.fetch_add(1, Ordering::SeqCst);
        if LEAF_SHOULD_FAIL.load(Ordering::SeqCst) {
            return Some(Err(LeafError::from_io(
                "@acme/svc:leaf",
                "/restricted/path",
                &std::io::Error::from(std::io::ErrorKind::PermissionDenied),
            )));
        }
        return Some(Ok(Reply::Int(42)));
    }
    None
}

fn secondary_leaf_serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if route == "@acme/svc:leaf" || route == "faber:test/once" {
        SECONDARY_LEAF_CALLS.fetch_add(1, Ordering::SeqCst);
        return Some(Ok(Reply::Int(99)));
    }
    None
}

fn channel_fb_has() -> bool {
    CHANNEL_FB_ACTIVE.load(Ordering::SeqCst)
}

fn channel_fb_serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    CHANNEL_FB_CALLS.fetch_add(1, Ordering::SeqCst);
    if !channel_fb_has() {
        return None;
    }
    Some(Ok(Reply::Str(format!("channel:{route}"))))
}

fn mesh_fb_has() -> bool {
    MESH_FB_ACTIVE.load(Ordering::SeqCst)
}

fn mesh_fb_serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    MESH_FB_CALLS.fetch_add(1, Ordering::SeqCst);
    if !mesh_fb_has() {
        return None;
    }
    Some(Ok(Reply::Str(format!("mesh:{route}"))))
}

const PRECEDENCE_SERVICES: &[ServiceDescriptor] = &[
    ServiceDescriptor {
        family: ServiceFamily::Stdio,
        dispatch_rank: ServiceFamily::Stdio.dispatch_rank(),
        teardown_rank: None,
        canonical_families: &[],
        legacy_prefixes: &[],
        normalize_route: norm_id,
        is_route: |r| r == "@acme/svc:leaf" || r == "faber:test/once",
        serve: primary_leaf_serve,
        reset: None,
    },
    ServiceDescriptor {
        family: ServiceFamily::Clock,
        dispatch_rank: ServiceFamily::Clock.dispatch_rank(),
        teardown_rank: None,
        canonical_families: &[],
        legacy_prefixes: &[],
        normalize_route: norm_id,
        is_route: |r| r == "@acme/svc:leaf" || r == "faber:test/once",
        serve: secondary_leaf_serve,
        reset: None,
    },
];

const FALLBACKS_CHANNEL_FIRST: &[FallbackDescriptor] = &[
    FallbackDescriptor {
        family: ServiceFamily::Channel,
        precedence_rank: 0,
        has_fallback: channel_fb_has,
        serve_fallback: channel_fb_serve,
    },
    FallbackDescriptor {
        family: ServiceFamily::Mesh,
        precedence_rank: 1,
        has_fallback: mesh_fb_has,
        serve_fallback: mesh_fb_serve,
    },
];

struct FakeWireStream {
    route: String,
    received: AtomicBool,
}

impl WireStreamHandle for FakeWireStream {
    fn target_route(&self) -> &str {
        &self.route
    }

    fn send(&self, _arg: &Arg) -> Result<(), LeafError> {
        Ok(())
    }

    fn finish_send(&self) -> Result<(), LeafError> {
        FAKE_STREAM_FINISHES.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn recv(&self) -> WireStreamEvent {
        if !self.received.swap(true, Ordering::SeqCst) {
            WireStreamEvent::Item(Reply::Str("frame-1".to_owned()))
        } else {
            WireStreamEvent::Done
        }
    }

    fn close(&self) {
        FAKE_STREAM_CLOSES.fetch_add(1, Ordering::SeqCst);
    }
}

fn fake_has_peer() -> bool {
    true
}

fn fake_open_stream(
    route: &str,
    _opener: &[Arg],
) -> Option<Result<Arc<dyn WireStreamHandle>, LeafError>> {
    Some(Ok(Arc::new(FakeWireStream {
        route: route.to_owned(),
        received: AtomicBool::new(false),
    })))
}

fn fake_stream_error(_route: &str, msg: String) -> LeafError {
    LeafError::unavailable("fake:stream", msg)
}

const FAKE_WIRE_HOOKS: WireStreamHooks = WireStreamHooks {
    has_default_peer: fake_has_peer,
    open_external_stream: fake_open_stream,
    stream_error: fake_stream_error,
};

unsafe fn raw_bytes(
    export: unsafe fn(*const Arena, i64, *mut i64) -> *const u8,
    arena: *const Arena,
    handle: i64,
) -> String {
    let mut len = -1_i64;
    let ptr = unsafe { export(arena, handle, &raw mut len) };
    let count = usize::try_from(len).expect("non-negative length");
    let bytes = unsafe { std::slice::from_raw_parts(ptr, count) };
    String::from_utf8(bytes.to_vec()).expect("valid utf8 fault bytes")
}

#[test]
fn console_only_restricted_binding_serves_console_and_fails_closed_on_unselected() {
    let console = ServiceBinding::from_services(CONSOLE_ONLY);
    let arena = crate::test_arena_ptr();

    // Outside any guard, restricted API fails closed to empty binding.
    assert!(restricted::open_route(arena, "faber:console/loquitur") == 0);
    assert!(restricted::open_route(arena, "faber:echo") > 0);
    let unguarded = Conversation::open("faber:console/loquitur")
        .materialize_active()
        .expect_err("empty fallback must fail closed");
    assert_eq!(unguarded.kind(), LeafErrorKind::Unavailable);
    assert_eq!(unguarded.path(), "faber:console/loquitur");

    with_binding(console, |_| {
        // Both canonical and legacy console spellings open and materialize cleanly.
        for route in [
            "faber:console/loquitur",
            "faber:stdio/loquitur",
            "consolum:loquitur",
        ] {
            let h = restricted::open_route(arena, route);
            assert!(h > 0, "expected console route accepted: {route}");
            let _ = restricted::materialize_i8(arena, h, -1);
            assert_eq!(restricted::failed(arena, h), 0, "route failed: {route}");
            assert_eq!(restricted::close(arena, h), 1);
        }

        // Core echo builtin works through opener -> reply completion and drain.
        let echo_h = restricted::open_route(arena, "faber:echo");
        assert!(echo_h > 0);
        let msg = Present {
            tag: TAG_TEXT,
            bits: crate::text_new(arena, b"hello") as i64,
        };
        unsafe { restricted::set_opener_valor(arena, echo_h, &raw const msg) };
        let reply_ptr = restricted::materialize_text(arena, echo_h, std::ptr::null());
        assert_eq!(
            unsafe { crate::text_str(crate::text_bytes(reply_ptr)) },
            "hello"
        );
        assert_eq!(restricted::failed(arena, echo_h), 0);
        restricted::drain(arena, echo_h);
        assert_eq!(restricted::failed(arena, echo_h), 0);
        assert_eq!(restricted::close(arena, echo_h), 1);

        // Unselected families fail closed at open and materialize with Unavailable.
        for unselected in [
            "faber:db/open",
            "db:open",
            "faber:http/get",
            "faber:websocket/connect",
            "faber:fs/lege",
            "@owner/pkg:op",
        ] {
            assert_eq!(
                restricted::open_route(arena, unselected),
                0,
                "unselected route must not open: {unselected}"
            );
            let err = Conversation::open(unselected)
                .materialize_active()
                .expect_err("unselected route must fail closed");
            assert_eq!(err.kind(), LeafErrorKind::Unavailable);
            assert_eq!(err.path(), unselected);
        }

        // Recognized stdio error propagates without falling through.
        let err_h = restricted::open_route(arena, "faber:console/dic");
        assert!(err_h > 0);
        let _ = restricted::materialize_text(arena, err_h, std::ptr::null());
        assert_eq!(restricted::failed(arena, err_h), 1);
        assert_eq!(
            unsafe { raw_bytes(restricted::fault_kind, arena, err_h) },
            "InvalidArgument"
        );
        assert_eq!(
            unsafe { raw_bytes(restricted::fault_path, arena, err_h) },
            ""
        );
    });
}

#[test]
fn local_static_handler_takes_precedence_over_restricted_binding() {
    let console = ServiceBinding::from_services(CONSOLE_ONLY);
    let arena = crate::test_arena_ptr();

    with_binding(console, |_| {
        let route = "faber:console/dic";
        let h = unsafe {
            restricted::open_handler(
                arena,
                route.as_ptr(),
                i64::try_from(route.len()).expect("len fits i64"),
            )
        };
        assert!(h > 0);
        let reply = crate::text_new(arena, b"from-local-answer");
        restricted::set_handler_reply(arena, h, TAG_TEXT, reply as i64);
        let got = restricted::materialize_text(arena, h, std::ptr::null());
        assert_eq!(
            unsafe { crate::text_str(crate::text_bytes(got)) },
            "from-local-answer"
        );
        assert_eq!(restricted::failed(arena, h), 0);
        assert_eq!(restricted::close(arena, h), 1);

        // Unselected route opened directly via open_handler still fails closed on drain.
        let db_route = "faber:db/open";
        let db_h = unsafe {
            restricted::open_handler(
                arena,
                db_route.as_ptr(),
                i64::try_from(db_route.len()).expect("len fits i64"),
            )
        };
        restricted::drain(arena, db_h);
        assert_eq!(restricted::failed(arena, db_h), 1);
        assert_eq!(
            unsafe { raw_bytes(restricted::fault_kind, arena, db_h) },
            "Unavailable"
        );
        assert_eq!(
            unsafe { raw_bytes(restricted::fault_path, arena, db_h) },
            db_route
        );
    });
}

#[test]
fn scoped_fallback_precedence_no_retry_on_leaf_error_and_single_materialization() {
    reset_fallback_counters();
    let scoped =
        ServiceBinding::with_services_and_fallbacks(PRECEDENCE_SERVICES, FALLBACKS_CHANNEL_FIRST)
            .with_scoped_external(true);
    let unbound =
        ServiceBinding::with_services_and_fallbacks(PRECEDENCE_SERVICES, FALLBACKS_CHANNEL_FIRST)
            .with_scoped_external(false);

    // 1. CHANNEL_FALLBACK wins over MESH_FALLBACK when both are active.
    CHANNEL_FB_ACTIVE.store(true, Ordering::SeqCst);
    MESH_FB_ACTIVE.store(true, Ordering::SeqCst);
    let ch_reply = Conversation::open("@acme/svc:remote")
        .text_with(scoped)
        .expect("channel fallback answers");
    assert_eq!(ch_reply, "channel:@acme/svc:remote");
    assert_eq!(CHANNEL_FB_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(MESH_FB_CALLS.load(Ordering::SeqCst), 0);

    // 2. MESH_FALLBACK handles when CHANNEL_FALLBACK is inactive.
    reset_fallback_counters();
    MESH_FB_ACTIVE.store(true, Ordering::SeqCst);
    let mesh_reply = Conversation::open("@acme/svc:remote")
        .text_with(scoped)
        .expect("mesh fallback answers");
    assert_eq!(mesh_reply, "mesh:@acme/svc:remote");
    assert_eq!(CHANNEL_FB_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(MESH_FB_CALLS.load(Ordering::SeqCst), 1);

    // 3. When scoped external is disabled (unbound), neither fallback runs.
    reset_fallback_counters();
    CHANNEL_FB_ACTIVE.store(true, Ordering::SeqCst);
    MESH_FB_ACTIVE.store(true, Ordering::SeqCst);
    let err = Conversation::open("@acme/svc:remote")
        .text_with(unbound)
        .expect_err("unbound scoped route must fail closed");
    assert_eq!(err.kind(), LeafErrorKind::Unavailable);
    assert_eq!(err.path(), "@acme/svc:remote");
    assert_eq!(CHANNEL_FB_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(MESH_FB_CALLS.load(Ordering::SeqCst), 0);

    // 4. Recognized leaf error NEVER retries another leaf or falls back.
    reset_fallback_counters();
    CHANNEL_FB_ACTIVE.store(true, Ordering::SeqCst);
    MESH_FB_ACTIVE.store(true, Ordering::SeqCst);
    LEAF_SHOULD_FAIL.store(true, Ordering::SeqCst);
    let leaf_err = Conversation::open("@acme/svc:leaf")
        .int_with(scoped)
        .expect_err("leaf error must propagate");
    assert_eq!(leaf_err.kind(), LeafErrorKind::Permission);
    assert_eq!(leaf_err.path(), "/restricted/path");
    assert_eq!(PRIMARY_LEAF_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(SECONDARY_LEAF_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(CHANNEL_FB_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(MESH_FB_CALLS.load(Ordering::SeqCst), 0);

    // 5. Repeated reply materialization caches the first result and never re-invokes.
    reset_fallback_counters();
    let mut conv = Conversation::open("faber:test/once").with_opener(&[Opener::Int(1)]);
    assert_eq!(conv.int_with(scoped), Ok(42));
    assert_eq!(conv.int_with(ServiceBinding::empty()), Ok(42));
    assert_eq!(conv.reply_with(scoped), Ok(Reply::Int(42)));
    assert_eq!(PRIMARY_LEAF_CALLS.load(Ordering::SeqCst), 1);
    assert_eq!(SECONDARY_LEAF_CALLS.load(Ordering::SeqCst), 0);
}

#[test]
fn type_erased_wire_stream_close_cancel_and_restricted_echo_stream() {
    reset_stream_counters();
    let arena = crate::test_arena_ptr();
    let console = ServiceBinding::from_services(CONSOLE_ONLY);
    let wire_binding = ServiceBinding::empty()
        .with_scoped_external(true)
        .with_wire_stream(true);

    // Restricted echo send/flush/receive/finish/release path works without channel hooks.
    with_binding(console, |_| {
        let h = restricted::open_route(arena, "faber:echo");
        assert!(h > 0);
        restricted::set_opener_i64(arena, h, 7);
        assert_eq!(restricted::send(arena, h, TAG_INT, 8), 1);
        assert_eq!(restricted::flush(arena, h), 1);
        let first = restricted::receive(arena, -h);
        assert!(!first.is_null());
        assert_eq!(unsafe { (*first).bits }, 7);
        let second = restricted::receive(arena, -h);
        assert!(!second.is_null());
        assert_eq!(unsafe { (*second).bits }, 8);
        assert!(restricted::receive(arena, -h).is_null());
        assert_eq!(restricted::finish(arena, h), 0);
        assert_eq!(restricted::send(arena, h, TAG_INT, 9), 0);
        restricted::release(arena, h);
        assert_eq!(restricted::close(arena, h), 0);
    });

    // Type-erased wire stream: send, finish_send, receive, EOF, and close on cancel/drop.
    let route = "@acme/stream:demo";
    let h = unsafe {
        super::open_with(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).expect("len fits i64"),
            wire_binding,
        )
    };
    assert!(h > 0);
    assert_eq!(
        send_with(arena, h, TAG_INT, 1, wire_binding, Some(FAKE_WIRE_HOOKS)),
        1
    );
    assert_eq!(
        finish_with(arena, h, wire_binding, Some(FAKE_WIRE_HOOKS)),
        0
    );
    assert_eq!(FAKE_STREAM_FINISHES.load(Ordering::SeqCst), 1);
    let item = receive_with(arena, -h, wire_binding, Some(FAKE_WIRE_HOOKS));
    assert!(!item.is_null());
    assert_eq!(unsafe { (*item).tag }, TAG_TEXT);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes((*item).bits as *const u8)) },
        "frame-1"
    );
    assert!(receive_with(arena, -h, wire_binding, Some(FAKE_WIRE_HOOKS)).is_null());
    assert_eq!(restricted::close(arena, h), 1);

    // Inbound cancel before first receive invokes close() via the trait object vtable.
    let cancel_h = unsafe {
        super::open_with(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).expect("len fits i64"),
            wire_binding,
        )
    };
    assert_eq!(
        finish_with(arena, -cancel_h, wire_binding, Some(FAKE_WIRE_HOOKS)),
        2
    );
    assert_eq!(FAKE_STREAM_CLOSES.load(Ordering::SeqCst), 1);

    // Release path also closes an attached wire stream outside the table lock.
    let rel_h = unsafe {
        super::open_with(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).expect("len fits i64"),
            wire_binding,
        )
    };
    assert_eq!(
        send_with(
            arena,
            rel_h,
            TAG_INT,
            2,
            wire_binding,
            Some(FAKE_WIRE_HOOKS)
        ),
        1
    );
    restricted::release(arena, rel_h);
    assert_eq!(FAKE_STREAM_CLOSES.load(Ordering::SeqCst), 2);
    drain_with(arena, rel_h, wire_binding);
    let mut table = CONVERSATIONS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    assert!(slot(&mut table, rel_h).is_none());
}

#[test]
fn restricted_tcp_loopback_listener_works_without_other_leaves() {
    let tcp = ServiceBinding::from_services(TCP_ONLY);
    let arena = crate::test_arena_ptr();

    with_binding(tcp, |_| {
        let listen_h = restricted::open_route(arena, "faber:tcp/ausculta");
        assert!(listen_h > 0);
        restricted::set_opener_i64(arena, listen_h, 0);
        let listener_id = restricted::materialize_i64(arena, listen_h, -1);
        assert!(listener_id > 0);
        assert_eq!(restricted::failed(arena, listen_h), 0);

        let port_h = restricted::open_route(arena, "faber:tcp/portus");
        restricted::set_opener_i64(arena, port_h, listener_id);
        let port = restricted::materialize_i64(arena, port_h, -1);
        assert!(port > 0);

        let close_h = restricted::open_route(arena, "faber:tcp/claude");
        restricted::set_opener_i64(arena, close_h, listener_id);
        restricted::drain(arena, close_h);
        assert_eq!(restricted::failed(arena, close_h), 0);

        // Unselected console/db remain unavailable under TCP-only binding.
        assert_eq!(restricted::open_route(arena, "faber:console/loquitur"), 0);
        assert_eq!(restricted::open_route(arena, "faber:db/open"), 0);
    });
}
