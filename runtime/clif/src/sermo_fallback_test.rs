#![cfg(unix)]

//! End-to-end verification of transparent `@owner/pkg:*` external-route fallback
//! through `runtime/clif`'s `Conversation::open_reply` and C-ABI fault exports
//! over both `faber:channel` and multi-hop `faber:mesh`.

use super::{
    __faber_clif_v1_sermo_failed, __faber_clif_v1_sermo_fault_kind,
    __faber_clif_v1_sermo_fault_path, __faber_clif_v1_sermo_materialize_i64,
    __faber_clif_v1_sermo_open, __faber_clif_v1_sermo_set_opener_i64,
    __faber_clif_v1_sermo_set_opener_valor, Conversation,
};
use faber_leaf::{Arg, LeafErrorKind, Reply};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

static FALLBACK_LOCK: Mutex<()> = Mutex::new(());
static TEST_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "faber-clif-fallback-{tag}-{}-{id}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn sock(&self, name: &str) -> String {
        self.path.join(name).to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        drop(std::fs::remove_dir_all(&self.path));
    }
}

struct ResetGuard;
impl Drop for ResetGuard {
    fn drop(&mut self) {
        faber_leaf::reset_execution_state();
    }
}

fn field<'a>(reply: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(rows) = reply else {
        return None;
    };
    rows.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn field_str<'a>(reply: &'a Reply, key: &str) -> Option<&'a str> {
    match field(reply, key) {
        Some(Reply::Str(s)) => Some(s.as_str()),
        _ => None,
    }
}

fn field_i64(reply: &Reply, key: &str) -> Option<i64> {
    match field(reply, key) {
        Some(Reply::Int(v)) => Some(*v),
        _ => None,
    }
}

fn start_mesh_node(id: i64, sock: &str, routes: &[&str]) -> i64 {
    let list = routes.iter().map(|s| Arg::Str((*s).to_owned())).collect();
    let Reply::Int(h) = faber_leaf::serve(
        "faber:mesh/start_node",
        &[Arg::Int(id), Arg::Str(sock.to_owned()), Arg::List(list)],
    )
    .unwrap()
    .unwrap() else {
        panic!("expected mesh handle");
    };
    h
}

fn link_mesh_pair(h_a: i64, id_a: i64, sock_a: &str, h_b: i64, id_b: i64, sock_b: &str) {
    faber_leaf::serve(
        "faber:mesh/add_link",
        &[Arg::Int(h_a), Arg::Int(id_b), Arg::Str(sock_b.to_owned())],
    )
    .unwrap()
    .unwrap();
    faber_leaf::serve(
        "faber:mesh/add_link",
        &[Arg::Int(h_b), Arg::Int(id_a), Arg::Str(sock_a.to_owned())],
    )
    .unwrap()
    .unwrap();
}

fn wait_mesh_route(handle: i64, target: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline {
        let reply = faber_leaf::serve("faber:mesh/routes", &[Arg::Int(handle)])
            .unwrap()
            .unwrap();
        if let Some(Reply::List(rows)) = field(&reply, "routes")
            && rows.iter().any(|r| field_str(r, "route") == Some(target))
        {
            return;
        }
        std::thread::sleep(Duration::from_millis(15));
    }
    panic!("mesh route {target} did not converge");
}

unsafe fn raw_fault_string(
    export: unsafe extern "C" fn(*const crate::Arena, i64, *mut i64) -> *const u8,
    handle: i64,
) -> String {
    let mut len = -1_i64;
    let ptr = unsafe { export(crate::test_arena_ptr(), handle, &raw mut len) };
    let n = usize::try_from(len).unwrap();
    let bytes = unsafe { std::slice::from_raw_parts(ptr, n) };
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[test]
fn clif_conversation_forwards_scoped_route_over_channel_default_peer() {
    let _lock = FALLBACK_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    faber_leaf::reset_execution_state();
    let _reset = ResetGuard;
    let dir = TempDir::new("channel");
    let sock = dir.sock("svc.sock");

    faber_leaf::serve(
        "faber:channel/listen",
        &[
            Arg::Str("svc".into()),
            Arg::Str(sock.clone()),
            Arg::Bool(true),
        ],
    )
    .unwrap()
    .unwrap();
    faber_leaf::serve(
        "faber:channel/connect",
        &[Arg::Str("gw".into()), Arg::Str(sock)],
    )
    .unwrap()
    .unwrap();
    faber_leaf::serve("faber:channel/set_default_peer", &[Arg::Str("gw".into())])
        .unwrap()
        .unwrap();

    // Unscoped routes still fail closed with Unavailable.
    let unscoped = Conversation::open("unknown:op").materialize().unwrap_err();
    assert_eq!(unscoped.kind(), LeafErrorKind::Unavailable);
    assert_eq!(unscoped.path(), "unknown:op");

    // Transparent scoped call with nested Arg::Map through CLIF Conversation.
    let worker = std::thread::spawn(|| {
        let mut conv = Conversation::open("@org/svc:double")
            .with_arguments(vec![Arg::Map(vec![("n".into(), Arg::Int(21))])]);
        conv.int().unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut served = false;
    while !served && Instant::now() < deadline {
        let Reply::List(evs) =
            faber_leaf::serve("faber:channel/next_events", &[Arg::Int(50), Arg::Int(32)])
                .unwrap()
                .unwrap()
        else {
            panic!("expected events");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("inbound_open")
                && field_str(&ev, "route") == Some("@org/svc:double")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let n = field_i64(field(&ev, "data").unwrap(), "n").unwrap();
                faber_leaf::serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(n * 2)])
                    .unwrap()
                    .unwrap();
                served = true;
            }
        }
    }
    assert!(served);
    assert_eq!(worker.join().unwrap(), 42);

    // Boxed `valor` C-ABI opener preserves nested byte-sized integer lists `[4, 8]` as Lists
    // (never coerced to Bytes) and rejects unsupported value tags with `InvalidArgument`.
    let arena = crate::test_arena_ptr();
    let list_route = "@org/svc:list";
    let list_handle = unsafe {
        __faber_clif_v1_sermo_open(
            arena,
            list_route.as_ptr(),
            i64::try_from(list_route.len()).unwrap(),
        )
    };
    let inner_list = crate::list_new_from(arena, &[(crate::TAG_INT, 4), (crate::TAG_INT, 8)]);
    let key_items = crate::text_new(arena, b"items") as i64;
    let map_val = crate::__faber_clif_v1_map_new(arena, 0);
    unsafe {
        crate::__faber_clif_v1_map_set(
            arena,
            map_val,
            crate::TAG_TEXT,
            key_items,
            crate::TAG_LIST,
            inner_list as i64,
        );
    }
    let map_present = crate::Present {
        tag: crate::TAG_MAP,
        bits: map_val as i64,
    };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, list_handle, &raw const map_present) };
    let list_server = std::thread::spawn(|| {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            let Reply::List(evs) =
                faber_leaf::serve("faber:channel/next_events", &[Arg::Int(25), Arg::Int(16)])
                    .unwrap()
                    .unwrap()
            else {
                panic!("expected events");
            };
            for ev in evs {
                if field_str(&ev, "kind") == Some("inbound_open")
                    && field_str(&ev, "route") == Some("@org/svc:list")
                {
                    let in_id = field_i64(&ev, "in_id").unwrap();
                    let data = field(&ev, "data").unwrap();
                    assert_eq!(
                        field(data, "items"),
                        Some(&Reply::List(vec![Reply::Int(4), Reply::Int(8)]))
                    );
                    faber_leaf::serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(12)])
                        .unwrap()
                        .unwrap();
                    return;
                }
            }
        }
        panic!("server did not receive @org/svc:list");
    });
    assert_eq!(
        __faber_clif_v1_sermo_materialize_i64(arena, list_handle, -1),
        12
    );
    list_server.join().unwrap();

    let bad_handle = unsafe {
        __faber_clif_v1_sermo_open(
            arena,
            list_route.as_ptr(),
            i64::try_from(list_route.len()).unwrap(),
        )
    };
    let bad_present = crate::Present { tag: 9999, bits: 0 };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, bad_handle, &raw const bad_present) };
    let _ = __faber_clif_v1_sermo_materialize_i64(arena, bad_handle, -1);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, bad_handle), 1);
    assert_eq!(
        unsafe { raw_fault_string(__faber_clif_v1_sermo_fault_kind, bad_handle) },
        "InvalidArgument"
    );
    assert_eq!(
        unsafe { raw_fault_string(__faber_clif_v1_sermo_fault_path, bad_handle) },
        "@org/svc:list"
    );

    // Disconnecting the default peer produces structured Unavailable with route path via C ABI.
    faber_leaf::serve("faber:channel/disconnect", &[Arg::Str("gw".into())])
        .unwrap()
        .unwrap();
    let route = "@org/svc:double";
    let arena = crate::test_arena_ptr();
    let handle = unsafe {
        __faber_clif_v1_sermo_open(arena, route.as_ptr(), i64::try_from(route.len()).unwrap())
    };
    assert!(handle > 0);
    __faber_clif_v1_sermo_set_opener_i64(arena, handle, 7);
    let _ = __faber_clif_v1_sermo_materialize_i64(arena, handle, 0);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, handle), 1);
    assert_eq!(
        unsafe { raw_fault_string(__faber_clif_v1_sermo_fault_kind, handle) },
        "Unavailable"
    );
    assert_eq!(
        unsafe { raw_fault_string(__faber_clif_v1_sermo_fault_path, handle) },
        "@org/svc:double"
    );
}

#[test]
fn clif_conversation_forwards_scoped_route_over_multihop_mesh_and_propagates_faults() {
    let _lock = FALLBACK_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    faber_leaf::reset_execution_state();
    let _reset = ResetGuard;
    let dir = TempDir::new("mesh");

    let s0 = dir.sock("n0.sock");
    let s1 = dir.sock("n1.sock");
    let s2 = dir.sock("n2.sock");
    let n0 = start_mesh_node(0, &s0, &[]);
    let n1 = start_mesh_node(1, &s1, &[]);
    let n2 = start_mesh_node(2, &s2, &["@org/svc:add", "@org/svc:hold"]);
    link_mesh_pair(n0, 0, &s0, n1, 1, &s1);
    link_mesh_pair(n1, 1, &s1, n2, 2, &s2);
    wait_mesh_route(n0, "@org/svc:add");

    faber_leaf::serve("faber:mesh/set_default_node", &[Arg::Int(n0)])
        .unwrap()
        .unwrap();

    // 1. Multi-hop call succeeds transparently via Conversation::open.
    let rpc = std::thread::spawn(|| {
        let mut conv =
            Conversation::open("@org/svc:add").with_arguments(vec![Arg::Int(19), Arg::Int(23)]);
        conv.int().unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut answered = false;
    while !answered && Instant::now() < deadline {
        let Reply::List(evs) = faber_leaf::serve(
            "faber:mesh/next_events",
            &[Arg::Int(n2), Arg::Int(25), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected events");
        };
        for ev in evs {
            if field_str(&ev, "kind") == Some("request")
                && field_str(&ev, "route") == Some("@org/svc:add")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let Some(Reply::List(items)) = field(&ev, "payload") else {
                    panic!("expected list payload");
                };
                let (Reply::Int(a), Reply::Int(b)) = (&items[0], &items[1]) else {
                    panic!("expected ints");
                };
                faber_leaf::serve(
                    "faber:mesh/reply",
                    &[Arg::Int(n2), Arg::Int(in_id), Arg::Int(a + b)],
                )
                .unwrap()
                .unwrap();
                answered = true;
            }
        }
    }
    assert!(answered);
    assert_eq!(rpc.join().unwrap(), 42);

    // 2. Unroutable route surfaces structured NotFound fault with target path.
    let missing = Conversation::open("@org/svc:missing")
        .materialize()
        .unwrap_err();
    assert_eq!(missing.kind(), LeafErrorKind::NotFound);
    assert_eq!(missing.path(), "@org/svc:missing");

    // 3. Mid-flight link disconnect surfaces ConnectionReset fault with target path.
    let hold = std::thread::spawn(|| Conversation::open("@org/svc:hold").int().unwrap_err());
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut held = false;
    while !held && Instant::now() < deadline {
        let Reply::List(evs) = faber_leaf::serve(
            "faber:mesh/next_events",
            &[Arg::Int(n2), Arg::Int(25), Arg::Int(16)],
        )
        .unwrap()
        .unwrap() else {
            panic!("expected events");
        };
        if evs
            .iter()
            .any(|e| field_str(e, "route") == Some("@org/svc:hold"))
        {
            held = true;
        }
    }
    assert!(held);
    faber_leaf::serve("faber:mesh/drop_link", &[Arg::Int(n1), Arg::Int(2)])
        .unwrap()
        .unwrap();
    let fault = hold.join().unwrap();
    assert_eq!(fault.kind(), LeafErrorKind::ConnectionReset);
    assert_eq!(fault.path(), "@org/svc:hold");

    // 4. Clearing fallback restores fail-closed Unavailable.
    faber_leaf::serve("faber:mesh/set_default_node", &[Arg::Int(0)])
        .unwrap()
        .unwrap();
    let closed = Conversation::open("@org/svc:add")
        .materialize()
        .unwrap_err();
    assert_eq!(closed.kind(), LeafErrorKind::Unavailable);
    assert_eq!(closed.path(), "@org/svc:add");
}
