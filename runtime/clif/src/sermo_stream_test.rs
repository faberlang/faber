#![cfg(unix)]

//! Unit tests for runtime `StaticRoute` registration/invocation builtins and
//! live wire-backed bidirectional `sermo_send` / `sermo_finish` / `sermo_receive` views.

use super::{
    __faber_clif_v1_sermo_close, __faber_clif_v1_sermo_failed, __faber_clif_v1_sermo_fault_message,
    __faber_clif_v1_sermo_finish, __faber_clif_v1_sermo_materialize_i8,
    __faber_clif_v1_sermo_materialize_valor, __faber_clif_v1_sermo_open,
    __faber_clif_v1_sermo_receive, __faber_clif_v1_sermo_send,
    __faber_clif_v1_sermo_set_opener_valor, reset_conversations,
};
use crate::arena::ArenaPointer;
use crate::sermo_static::__faber_clif_v1_sermo_register_static_route;
use crate::{Arena, Map, Present, TAG_BOOL, TAG_INT, TAG_LIST, TAG_MAP, TAG_OPT, TAG_TEXT};
use faber_leaf::{Arg, Reply};
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

static STREAM_TEST_LOCK: Mutex<()> = Mutex::new(());
static STREAM_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = STREAM_SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "faber-clif-stream-{tag}-{}-{id}",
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

unsafe extern "C" fn double_trampoline(
    arena: *const Arena,
    raw_opener: *const Present,
    out_reply: *mut i64,
) -> i32 {
    let Some(present) = (unsafe { raw_opener.as_ref() }) else {
        let msg = crate::text_new(arena, b"invalid_argument");
        unsafe { *out_reply = msg as i64 };
        return 1;
    };
    if present.tag != TAG_INT {
        let msg = crate::text_new(arena, b"invalid_argument");
        unsafe { *out_reply = msg as i64 };
        return 1;
    }
    if present.bits < 0 {
        let msg = crate::text_new(arena, b"negative");
        unsafe { *out_reply = msg as i64 };
        return 1;
    }
    let reply = arena.put(Present {
        tag: TAG_INT,
        bits: present.bits * 2,
    });
    unsafe { *out_reply = reply as i64 };
    0
}

fn open_route(arena: *const Arena, route: &str) -> i64 {
    unsafe {
        __faber_clif_v1_sermo_open(arena, route.as_ptr(), i64::try_from(route.len()).unwrap())
    }
}

fn read_map_entry(map: *const Map, key: &str) -> Option<(i32, i64)> {
    let entries = unsafe { &*map }.entries.as_slice();
    for &(kt, kb, vt, vb) in entries {
        if kt == TAG_TEXT {
            let name = unsafe { crate::text_str(crate::text_bytes(kb as *const u8)) };
            if name == key {
                return Some((vt, vb));
            }
        }
    }
    None
}

#[test]
fn static_route_register_has_and_invoke_builtins() {
    let _lock = STREAM_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_conversations();
    let arena = crate::test_arena_ptr();

    let route = "@acme/math:double";
    unsafe {
        __faber_clif_v1_sermo_register_static_route(
            arena,
            route.as_ptr(),
            i64::try_from(route.len()).unwrap(),
            Some(double_trampoline),
        );
    }

    // `runtime:has_static_route` distinguishes registered vs missing routes.
    let h_present = open_route(arena, "runtime:has_static_route");
    let present_arg = Present {
        tag: TAG_TEXT,
        bits: crate::text_new(arena, route.as_bytes()) as i64,
    };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, h_present, &raw const present_arg) };
    assert_eq!(__faber_clif_v1_sermo_materialize_i8(arena, h_present, 0), 1);

    let h_missing = open_route(arena, "runtime:has_static_route");
    let missing_arg = Present {
        tag: TAG_TEXT,
        bits: crate::text_new(arena, b"@acme/math:nope") as i64,
    };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, h_missing, &raw const missing_arg) };
    assert_eq!(__faber_clif_v1_sermo_materialize_i8(arena, h_missing, 1), 0);

    // `runtime:invoke_static_route` succeeds with {"ok": true, "data": 42}.
    let h_ok = open_route(arena, "runtime:invoke_static_route");
    let ok_payload = arena.put(Present {
        tag: TAG_INT,
        bits: 21,
    });
    let ok_list = crate::list_new_from(
        arena,
        &[
            (TAG_TEXT, crate::text_new(arena, route.as_bytes()) as i64),
            (TAG_OPT, ok_payload as i64),
        ],
    );
    let ok_arg = Present {
        tag: TAG_LIST,
        bits: ok_list as i64,
    };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, h_ok, &raw const ok_arg) };
    let ok_res = __faber_clif_v1_sermo_materialize_valor(arena, h_ok, std::ptr::null_mut());
    assert!(!ok_res.is_null());
    assert_eq!(unsafe { (*ok_res).tag }, TAG_MAP);
    let ok_map = unsafe { (*ok_res).bits as *const Map };
    assert_eq!(read_map_entry(ok_map, "ok"), Some((TAG_BOOL, 1)));
    assert_eq!(read_map_entry(ok_map, "data"), Some((TAG_INT, 42)));

    // Handler alternate exit surfaces {"ok": false, "error": "negative"}.
    let h_err = open_route(arena, "runtime:invoke_static_route");
    let err_list = crate::list_new_from(
        arena,
        &[
            (TAG_TEXT, crate::text_new(arena, route.as_bytes()) as i64),
            (TAG_INT, -5),
        ],
    );
    let err_arg = Present {
        tag: TAG_LIST,
        bits: err_list as i64,
    };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, h_err, &raw const err_arg) };
    let err_res = __faber_clif_v1_sermo_materialize_valor(arena, h_err, std::ptr::null_mut());
    let err_map = unsafe { (*err_res).bits as *const Map };
    assert_eq!(read_map_entry(err_map, "ok"), Some((TAG_BOOL, 0)));
    assert_eq!(read_map_entry(err_map, "stream"), Some((TAG_BOOL, 0)));
    let (et, eb) = read_map_entry(err_map, "error").unwrap();
    assert_eq!(et, TAG_TEXT);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(eb as *const u8)) },
        "negative"
    );

    // Generator trampoline returning status 2 surfaces {"ok": true, "stream": true, "data": [...]}.
    unsafe extern "C" fn seq_trampoline(
        arena: *const Arena,
        _raw_opener: *const Present,
        out_reply: *mut i64,
    ) -> i32 {
        let items = crate::list_new_from(arena, &[(TAG_INT, 10), (TAG_INT, 20)]);
        let boxed = arena.put(Present {
            tag: TAG_LIST,
            bits: items as i64,
        });
        unsafe { *out_reply = boxed as i64 };
        2
    }
    let gen_route = "@acme/math:seq";
    unsafe {
        __faber_clif_v1_sermo_register_static_route(
            arena,
            gen_route.as_ptr(),
            i64::try_from(gen_route.len()).unwrap(),
            Some(seq_trampoline),
        );
    }
    let h_gen = open_route(arena, "runtime:invoke_static_route");
    let gen_list = crate::list_new_from(
        arena,
        &[(
            TAG_TEXT,
            crate::text_new(arena, gen_route.as_bytes()) as i64,
        )],
    );
    let gen_arg = Present {
        tag: TAG_LIST,
        bits: gen_list as i64,
    };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, h_gen, &raw const gen_arg) };
    let gen_res = __faber_clif_v1_sermo_materialize_valor(arena, h_gen, std::ptr::null_mut());
    let gen_map = unsafe { (*gen_res).bits as *const Map };
    assert_eq!(read_map_entry(gen_map, "ok"), Some((TAG_BOOL, 1)));
    assert_eq!(read_map_entry(gen_map, "stream"), Some((TAG_BOOL, 1)));
    assert_eq!(
        read_map_entry(gen_map, "data").map(|(t, _)| t),
        Some(TAG_LIST)
    );

    reset_conversations();
    let h_after_reset = open_route(arena, "runtime:has_static_route");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, h_after_reset, &raw const present_arg) };
    assert_eq!(
        __faber_clif_v1_sermo_materialize_i8(arena, h_after_reset, 1),
        0
    );
}

#[test]
fn sermo_send_finish_receive_views_stream_over_default_channel_peer() {
    let _lock = STREAM_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_conversations();
    faber_leaf::reset_execution_state();
    let dir = TempDir::new("views");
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
        &[Arg::Str("svc".into()), Arg::Str(sock)],
    )
    .unwrap()
    .unwrap();
    faber_leaf::serve("faber:channel/set_default_peer", &[Arg::Str("svc".into())])
        .unwrap()
        .unwrap();

    let arena = crate::test_arena_ptr();
    let conv = open_route(arena, "@acme/stream:echo");
    let opener = Present {
        tag: TAG_TEXT,
        bits: crate::text_new(arena, b"seed") as i64,
    };
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, conv, &raw const opener) };

    assert_eq!(
        __faber_clif_v1_sermo_send(arena, conv, TAG_TEXT, crate::text_new(arena, b"one") as i64),
        1
    );
    assert_eq!(
        __faber_clif_v1_sermo_send(arena, conv, TAG_TEXT, crate::text_new(arena, b"two") as i64),
        1
    );
    assert_eq!(__faber_clif_v1_sermo_finish(arena, conv), 0);
    // Sending after outbound finish fails closed.
    assert_eq!(
        __faber_clif_v1_sermo_send(
            arena,
            conv,
            TAG_TEXT,
            crate::text_new(arena, b"late") as i64
        ),
        0
    );

    // Server drains inbound_open + inbound_send* + inbound_done and replies with 3 frames.
    let mut in_id = 0i64;
    let mut got_done = false;
    let mut seen = Vec::new();
    while !got_done {
        let Reply::List(evs) =
            faber_leaf::serve("faber:channel/next_events", &[Arg::Int(1000), Arg::Int(32)])
                .unwrap()
                .unwrap()
        else {
            panic!("expected event list");
        };
        for ev in evs {
            let Reply::Map(rows) = ev else { continue };
            let get = |k: &str| rows.iter().find(|(rk, _)| rk == k).map(|(_, v)| v);
            match get("kind") {
                Some(Reply::Str(k)) if k == "inbound_open" => {
                    if let Some(Reply::Int(id)) = get("in_id") {
                        in_id = *id;
                    }
                    if let Some(Reply::Str(s)) = get("data") {
                        seen.push(format!("open:{s}"));
                    }
                }
                Some(Reply::Str(k)) if k == "inbound_send" => {
                    if let Some(Reply::Str(s)) = get("data") {
                        seen.push(format!("send:{s}"));
                    }
                }
                Some(Reply::Str(k)) if k == "inbound_done" => got_done = true,
                other => panic!("unexpected event {other:?}"),
            }
        }
    }
    assert_eq!(seen, vec!["open:seed", "send:one", "send:two"]);
    for frame in &seen {
        faber_leaf::serve(
            "faber:channel/push_item",
            &[Arg::Int(in_id), Arg::Str(frame.clone())],
        )
        .unwrap()
        .unwrap();
    }
    faber_leaf::serve("faber:channel/finish", &[Arg::Int(in_id)])
        .unwrap()
        .unwrap();

    // Client receives all 3 frames via `sermo_receive`, followed by null EOF.
    let mut received = Vec::new();
    loop {
        let item = __faber_clif_v1_sermo_receive(arena, -conv);
        if item.is_null() {
            break;
        }
        assert_eq!(unsafe { (*item).tag }, TAG_TEXT);
        let text = unsafe { crate::text_str(crate::text_bytes((*item).bits as *const u8)) };
        received.push(text.into_owned());
    }
    assert_eq!(received, seen);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, conv), 0);
    assert_eq!(__faber_clif_v1_sermo_finish(arena, -conv), 0);
    assert_eq!(__faber_clif_v1_sermo_close(arena, conv), 1);

    // Remote `reply_error` during stream surfaces fault message and failed flag.
    let err_conv = open_route(arena, "@acme/stream:err");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, err_conv, &raw const opener) };
    assert_eq!(__faber_clif_v1_sermo_finish(arena, err_conv), 0);
    let Reply::List(evs) =
        faber_leaf::serve("faber:channel/next_events", &[Arg::Int(1000), Arg::Int(32)])
            .unwrap()
            .unwrap()
    else {
        panic!("expected events");
    };
    let err_in_id = evs
        .iter()
        .find_map(|ev| {
            let Reply::Map(rows) = ev else { return None };
            let is_open = rows
                .iter()
                .any(|(k, v)| k == "kind" && matches!(v, Reply::Str(s) if s == "inbound_open"));
            if !is_open {
                return None;
            }
            rows.iter().find_map(|(k, v)| match (k.as_str(), v) {
                ("in_id", Reply::Int(id)) => Some(*id),
                _ => None,
            })
        })
        .unwrap();
    faber_leaf::serve(
        "faber:channel/reply_error",
        &[Arg::Int(err_in_id), Arg::Str("stream_failed".into())],
    )
    .unwrap()
    .unwrap();
    assert!(__faber_clif_v1_sermo_receive(arena, -err_conv).is_null());
    assert_eq!(__faber_clif_v1_sermo_failed(arena, err_conv), 1);
    let msg_ptr = __faber_clif_v1_sermo_fault_message(arena, err_conv);
    assert_eq!(
        unsafe { crate::text_str(crate::text_bytes(msg_ptr)) },
        "stream_failed"
    );

    // Finishing the receive view BEFORE the first receive/send cancels immediately without
    // blocking on any remote reply, and notifies the server with `inbound_open` + `inbound_cancel`.
    let early_conv = open_route(arena, "@acme/stream:never_replies");
    unsafe { __faber_clif_v1_sermo_set_opener_valor(arena, early_conv, &raw const opener) };
    assert_eq!(__faber_clif_v1_sermo_finish(arena, -early_conv), 2);
    assert_eq!(__faber_clif_v1_sermo_failed(arena, early_conv), 1);
    assert!(__faber_clif_v1_sermo_receive(arena, -early_conv).is_null());
    let mut saw_open = false;
    let mut saw_cancel = false;
    let mut early_in_id = 0i64;
    while !(saw_open && saw_cancel) {
        let Reply::List(evs) =
            faber_leaf::serve("faber:channel/next_events", &[Arg::Int(1000), Arg::Int(32)])
                .unwrap()
                .unwrap()
        else {
            panic!("expected events");
        };
        for ev in evs {
            let Reply::Map(rows) = ev else { continue };
            let get = |k: &str| rows.iter().find(|(rk, _)| rk == k).map(|(_, v)| v);
            match get("kind") {
                Some(Reply::Str(k)) if k == "inbound_open" => {
                    if let Some(Reply::Str(r)) = get("route")
                        && r == "@acme/stream:never_replies"
                    {
                        saw_open = true;
                        if let Some(Reply::Int(id)) = get("in_id") {
                            early_in_id = *id;
                        }
                    }
                }
                Some(Reply::Str(k)) if k == "inbound_cancel" => {
                    if let Some(Reply::Int(id)) = get("in_id")
                        && *id == early_in_id
                    {
                        saw_cancel = true;
                    }
                }
                _ => {}
            }
        }
    }
    assert!(saw_open && saw_cancel);

    reset_conversations();
    faber_leaf::reset_execution_state();
}
