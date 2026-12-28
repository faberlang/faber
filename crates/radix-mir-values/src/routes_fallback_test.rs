#![cfg(unix)]

//! Lossless external-route opener conversion and structured fault tests for
//! `radix-mir-values::routes::serve_route`.

use super::serve_route;
use crate::{BufferHost, MapKey, Value};
use faber_leaf::{Arg, Reply};
use handroll::FxHashMap;
use radix_lexer::Span;
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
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
            "faber-mir-fallback-{tag}-{}-{id}",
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

fn fault_field(val: &Value, key: &str) -> Option<String> {
    let Value::Map(map) = val else {
        return None;
    };
    match map.borrow().get(&MapKey::Str(key.to_owned())) {
        Some(Value::Str(s)) => Some(s.to_string()),
        _ => None,
    }
}

#[test]
fn external_fallback_preserves_nested_integer_lists_and_rejects_unsupported_values() {
    let _lock = FALLBACK_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    faber_leaf::reset_execution_state();
    let _reset = ResetGuard;
    let dir = TempDir::new("lossless");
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

    // 1. Nested byte-sized integer list `[4, 8]` stays a wire List (never coerced to Bytes),
    // while explicit `Value::Bytes([1, 2])` stays wire Bytes.
    let mut map = FxHashMap::default();
    map.insert(
        MapKey::Str("items".to_owned()),
        Value::Array(Rc::new(RefCell::new(vec![Value::Int(4), Value::Int(8)]))),
    );
    map.insert(
        MapKey::Str("empty".to_owned()),
        Value::Array(Rc::new(RefCell::new(Vec::new()))),
    );
    map.insert(
        MapKey::Str("raw".to_owned()),
        Value::Bytes(vec![1, 2].into()),
    );
    let opener = Value::Map(Rc::new(RefCell::new(map)));

    let server = std::thread::spawn(|| {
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
                    && field_str(&ev, "route") == Some("@org/svc:inspect")
                {
                    let in_id = field_i64(&ev, "in_id").unwrap();
                    let data = field(&ev, "data").unwrap();
                    assert_eq!(
                        field(data, "items"),
                        Some(&Reply::List(vec![Reply::Int(4), Reply::Int(8)]))
                    );
                    assert_eq!(field(data, "empty"), Some(&Reply::List(Vec::new())));
                    assert_eq!(field(data, "raw"), Some(&Reply::Bytes(vec![1, 2])));
                    faber_leaf::serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(12)])
                        .unwrap()
                        .unwrap();
                    return;
                }
            }
        }
        panic!("server did not receive @org/svc:inspect");
    });

    let mut host = BufferHost::default();
    let result = serve_route(&mut host, "@org/svc:inspect", &opener, Span::default())
        .unwrap()
        .unwrap();
    assert_eq!(result, vec![Value::Int(12)]);
    server.join().unwrap();

    // 2. Unsupported bare value (`Value::UInt`), nested unsupported list item, nested unsupported
    // map value, and non-string map key MUST fail with `InvalidArgument` rather than dropping.
    let bad_bare = Value::UInt(9);
    let err = serve_route(&mut host, "@org/svc:inspect", &bad_bare, Span::default())
        .unwrap()
        .unwrap_err();
    assert_eq!(
        fault_field(&err, "kind").as_deref(),
        Some("InvalidArgument")
    );
    assert_eq!(
        fault_field(&err, "path").as_deref(),
        Some("@org/svc:inspect")
    );

    let bad_list = Value::Array(Rc::new(RefCell::new(vec![Value::Int(4), Value::UInt(8)])));
    let err = serve_route(&mut host, "@org/svc:inspect", &bad_list, Span::default())
        .unwrap()
        .unwrap_err();
    assert_eq!(
        fault_field(&err, "kind").as_deref(),
        Some("InvalidArgument")
    );
    assert_eq!(
        fault_field(&err, "path").as_deref(),
        Some("@org/svc:inspect")
    );

    let mut bad_map_fields = FxHashMap::default();
    bad_map_fields.insert(MapKey::Str("ok".to_owned()), Value::Int(1));
    bad_map_fields.insert(MapKey::Str("bad".to_owned()), Value::UInt(2));
    let bad_map = Value::Map(Rc::new(RefCell::new(bad_map_fields)));
    let err = serve_route(&mut host, "@org/svc:inspect", &bad_map, Span::default())
        .unwrap()
        .unwrap_err();
    assert_eq!(
        fault_field(&err, "kind").as_deref(),
        Some("InvalidArgument")
    );
    assert_eq!(
        fault_field(&err, "path").as_deref(),
        Some("@org/svc:inspect")
    );

    let mut non_str_key_fields = FxHashMap::default();
    non_str_key_fields.insert(MapKey::Int(1), Value::Str("x".into()));
    let non_str_key = Value::Map(Rc::new(RefCell::new(non_str_key_fields)));
    let err = serve_route(&mut host, "@org/svc:inspect", &non_str_key, Span::default())
        .unwrap()
        .unwrap_err();
    assert_eq!(
        fault_field(&err, "kind").as_deref(),
        Some("InvalidArgument")
    );
    assert_eq!(
        fault_field(&err, "path").as_deref(),
        Some("@org/svc:inspect")
    );
}
