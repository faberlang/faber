#![cfg(unix)]

//! End-to-end verification of transparent `@owner/pkg:*` external-route fallback
//! through `faber-rt-rust`'s default `frame::sermo_open` → `LeafDispatch` path
//! over both `faber:channel` and multi-hop `faber:mesh`.

use crate::Valor;
use crate::frame;
use faber_leaf::{Arg, Reply};
use std::collections::BTreeMap;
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
            "faber-rust-rt-fallback-{tag}-{}-{id}",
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

#[test]
fn rust_runtime_sermo_open_forwards_scoped_route_over_channel_peer() {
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

    // Unscoped routes never route to external fallback.
    let mut unknown = frame::sermo_open("unknown:op");
    let unknown_err = frame::try_sermo_materialize_valor(&mut unknown).unwrap_err();
    assert_eq!(unknown_err.issue, "frame_materialization_terminal_error");

    // Default `frame::sermo_open` transparently routes `@org/svc:triple` over `gw`,
    // keeping nested byte-sized integer lists `[4, 8]` as wire Lists (never coerced to Bytes)
    // while keeping explicit `Valor::Octeti` as wire Bytes.
    let rpc = std::thread::spawn(|| {
        let mut sermo = frame::sermo_open("@org/svc:triple");
        let mut map = BTreeMap::new();
        map.insert("n".to_owned(), Valor::Numerus(14));
        map.insert(
            "items".to_owned(),
            Valor::Lista(vec![Valor::Numerus(4), Valor::Numerus(8)]),
        );
        map.insert("raw".to_owned(), Valor::Octeti(vec![1, 2]));
        frame::sermo_set_opener(&mut sermo, Valor::Tabula(map.into()));
        frame::try_sermo_materialize_valor(&mut sermo).unwrap()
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
                && field_str(&ev, "route") == Some("@org/svc:triple")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let data = field(&ev, "data").unwrap();
                let n = field_i64(data, "n").unwrap();
                assert_eq!(
                    field(data, "items"),
                    Some(&Reply::List(vec![Reply::Int(4), Reply::Int(8)]))
                );
                assert_eq!(field(data, "raw"), Some(&Reply::Bytes(vec![1, 2])));
                faber_leaf::serve("faber:channel/reply", &[Arg::Int(in_id), Arg::Int(n * 3)])
                    .unwrap()
                    .unwrap();
                served = true;
            }
        }
    }
    assert!(served);
    assert_eq!(rpc.join().unwrap(), Valor::Numerus(42));

    // Unsupported nested value fails with structured InvalidArgument rather than dropping.
    let mut bad_sermo = frame::sermo_open("@org/svc:triple");
    let mut bad_map = BTreeMap::new();
    bad_map.insert(
        "when".to_owned(),
        Valor::Instans("2026-01-01T00:00:00Z".to_owned()),
    );
    frame::sermo_set_opener(&mut bad_sermo, Valor::Tabula(bad_map.into()));
    let bad_err = frame::try_sermo_materialize_valor(&mut bad_sermo).unwrap_err();
    assert_eq!(bad_err.fault_kind(), Some("InvalidArgument"));
    assert_eq!(bad_err.fault_path(), Some("@org/svc:triple"));

    // Disconnecting default peer surfaces structured Unavailable + route path.
    faber_leaf::serve("faber:channel/disconnect", &[Arg::Str("gw".into())])
        .unwrap()
        .unwrap();
    let mut sermo = frame::sermo_open("@org/svc:triple");
    let err = frame::try_sermo_materialize_valor(&mut sermo).unwrap_err();
    assert_eq!(err.fault_kind(), Some("Unavailable"));
    assert_eq!(err.fault_path(), Some("@org/svc:triple"));
}

#[test]
fn rust_runtime_sermo_open_forwards_scoped_route_over_multihop_mesh() {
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
    let n2 = start_mesh_node(2, &s2, &["@org/svc:echo", "@org/svc:hold"]);
    link_mesh_pair(n0, 0, &s0, n1, 1, &s1);
    link_mesh_pair(n1, 1, &s1, n2, 2, &s2);
    wait_mesh_route(n0, "@org/svc:echo");

    faber_leaf::serve("faber:mesh/set_default_node", &[Arg::Int(n0)])
        .unwrap()
        .unwrap();

    // 1. Multi-hop call through default `frame::sermo_open` returns exact Valor.
    let rpc = std::thread::spawn(|| {
        let mut sermo = frame::sermo_open("@org/svc:echo");
        frame::sermo_set_opener(&mut sermo, Valor::Textus("salve-mesh".into()));
        frame::try_sermo_materialize_textus(&mut sermo).unwrap()
    });
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut served = false;
    while !served && Instant::now() < deadline {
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
                && field_str(&ev, "route") == Some("@org/svc:echo")
            {
                let in_id = field_i64(&ev, "in_id").unwrap();
                let payload = match field(&ev, "payload") {
                    Some(Reply::Str(s)) => s.clone(),
                    other => panic!("unexpected payload {other:?}"),
                };
                faber_leaf::serve(
                    "faber:mesh/reply",
                    &[
                        Arg::Int(n2),
                        Arg::Int(in_id),
                        Arg::Str(format!("ok:{payload}")),
                    ],
                )
                .unwrap()
                .unwrap();
                served = true;
            }
        }
    }
    assert!(served);
    assert_eq!(rpc.join().unwrap(), "ok:salve-mesh");

    // 2. Unroutable route surfaces structured NotFound + route path.
    let mut missing = frame::sermo_open("@org/svc:missing");
    let missing_err = frame::try_sermo_materialize_valor(&mut missing).unwrap_err();
    assert_eq!(missing_err.fault_kind(), Some("NotFound"));
    assert_eq!(missing_err.fault_path(), Some("@org/svc:missing"));

    // 3. Mid-flight link drop surfaces structured ConnectionReset + route path.
    let hold = std::thread::spawn(|| {
        let mut sermo = frame::sermo_open("@org/svc:hold");
        frame::try_sermo_materialize_valor(&mut sermo).unwrap_err()
    });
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
    let drop_err = hold.join().unwrap();
    assert_eq!(drop_err.fault_kind(), Some("ConnectionReset"));
    assert_eq!(drop_err.fault_path(), Some("@org/svc:hold"));
}
