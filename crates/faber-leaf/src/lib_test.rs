//! Dispatch and normalization coverage for canonical `faber:<family>/<op>` leaf routes.

use super::{Arg, Reply, is_route, normalize_route, serve};

#[test]
fn faber_leaf_routes_normalize_to_legacy_families() {
    assert_eq!(normalize_route("faber:fs/lege"), "solum:lege");
    assert_eq!(normalize_route("faber:console/dic"), "consolum:dic");
    assert_eq!(normalize_route("faber:stdio/dic"), "consolum:dic");
    assert_eq!(
        normalize_route("faber:process/argumenta"),
        "processus:argumenta"
    );
    assert_eq!(normalize_route("faber:clock/nunc"), "tempus:nunc");
    assert_eq!(normalize_route("faber:entropy/uuid"), "aleator:uuid");
    assert_eq!(normalize_route("faber:tcp/necte"), "caelum:necte");
    assert_eq!(normalize_route("faber:http/get"), "http:get");
    assert_eq!(
        normalize_route("faber:websocket/connect"),
        "websocket:connect"
    );
    assert_eq!(normalize_route("faber:db/open"), "db:open");
    assert_eq!(
        normalize_route("faber:machine/specimen"),
        "machina:specimen"
    );
    assert_eq!(normalize_route("faber:echo"), "faber:echo");
    assert_eq!(normalize_route("solum:lege"), "solum:lege");
}

#[test]
fn faber_leaf_routes_are_recognized_and_served() {
    assert!(is_route("faber:fs/lege"));
    assert!(is_route("faber:entropy/uuid"));
    assert!(!is_route("faber:echo"));
    assert!(!is_route("faber:unknown/op"));

    let reply = serve("faber:entropy/uuid", &[] as &[Arg])
        .expect("recognized route")
        .expect("uuid generated");
    assert!(matches!(reply, Reply::Str(s) if s.len() == 36));
}

#[test]
fn non_unix_stub_leaves_resolve_owned_static_routes() {
    let owned = String::from("channel:connect");
    assert_eq!(
        crate::channel::static_route(&owned),
        Some("channel:connect")
    );
    assert_eq!(crate::channel::static_route("channel:unknown"), None);

    let owned = String::from("mesh:start_node");
    assert_eq!(crate::mesh::static_route(&owned), Some("mesh:start_node"));
    assert_eq!(crate::mesh::static_route("mesh:unknown"), None);

    let owned = String::from("processus:pool_spawn");
    assert_eq!(
        crate::process_pool::static_route(&owned),
        Some("processus:pool_spawn")
    );
    assert_eq!(crate::process_pool::static_route("processus:unknown"), None);
}

#[cfg(unix)]
#[test]
fn unix_socket_set_mode_updates_permissions() {
    let _guard = crate::test_support::handle_table_guard();
    crate::tcp::reset_handles();
    let dir = tempfile::tempdir().expect("tempdir");
    let path = dir
        .path()
        .join("mode.sock")
        .to_str()
        .expect("utf8 path")
        .to_owned();
    let Reply::Int(listener) = crate::tcp::serve("caelum:ausculta_unix", &[Arg::Str(path.clone())])
        .expect("tcp route")
        .expect("unix listen")
    else {
        panic!("expected unix listener id");
    };
    let set_reply = crate::fs::serve("solum:modum", &[Arg::Str(path.clone()), Arg::Int(0o666)])
        .expect("fs route")
        .expect("set_mode on unix socket");
    assert_eq!(set_reply, Reply::Unit);
    let mode_reply = crate::fs::serve("solum:modus", &[Arg::Str(path)])
        .expect("fs route")
        .expect("mode on unix socket");
    assert_eq!(mode_reply, Reply::Int(0o666));
    crate::tcp::serve("caelum:claude", &[Arg::Int(listener)])
        .expect("tcp route")
        .expect("close unix listener");
    crate::tcp::reset_handles();
}

fn missing_path(label: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let n = NEXT.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir()
        .join(format!("faber-leaf-error-{label}-{n}"))
        .join("absent");
    path.to_string_lossy().into_owned()
}

fn failure(route: &str, args: &[Arg]) -> crate::LeafError {
    match serve(route, args).expect("leaf route") {
        Ok(reply) => panic!("{route} unexpectedly succeeded: {reply:?}"),
        Err(error) => error,
    }
}

#[test]
fn fs_routes_keep_the_path_they_were_given() {
    let path = missing_path("fs");
    let other = missing_path("fs-dest");
    let text = |value: &str| Arg::Str(value.to_owned());
    let cases: Vec<(&str, Vec<Arg>)> = vec![
        ("solum:lege", vec![text(&path)]),
        ("solum:hauri", vec![text(&path)]),
        ("solum:hauri", vec![text(&path), Arg::Int(10)]),
        ("solum:partem", vec![text(&path), Arg::Int(0), Arg::Int(4)]),
        ("solum:carpe", vec![text(&path)]),
        ("solum:scribe", vec![text(&path), text("x")]),
        ("solum:funde", vec![text(&path), Arg::Bytes(vec![1])]),
        ("solum:appone", vec![text(&path), text("x")]),
        ("solum:mensura", vec![text(&path)]),
        #[cfg(unix)]
        ("solum:modus", vec![text(&path)]),
        ("solum:status", vec![text(&path)]),
        ("solum:sequere", vec![text(&path)]),
        ("solum:dele", vec![text(&path)]),
        ("solum:enumera", vec![text(&path)]),
        ("solum:amputa", vec![text(&path)]),
        #[cfg(unix)]
        ("solum:modum", vec![text(&path), Arg::Int(0o644)]),
        ("solum:tange", vec![text(&path)]),
        ("solum:copy", vec![text(&path), text(&other)]),
        ("solum:renomina", vec![text(&path), text(&other)]),
    ];
    for (route, args) in cases {
        let error = failure(route, &args);
        assert_eq!(error.path(), path, "{route}");
        assert_eq!(error.kind(), crate::LeafErrorKind::NotFound, "{route}");
        assert!(error.to_string().contains(&path), "{route}: {error}");
    }
}

#[test]
fn spawn_keeps_the_program_it_was_given() {
    let program = missing_path("spawn");
    let error = failure("processus:genera", &[Arg::Str(program.clone())]);
    assert_eq!(error.kind(), crate::LeafErrorKind::NotFound);
    assert_eq!(error.path(), program);
}

#[test]
fn listen_on_a_taken_port_names_the_address() {
    let taken = std::net::TcpListener::bind(("0.0.0.0", 0)).expect("bind probe");
    let port = taken.local_addr().expect("probe addr").port();
    let error = failure("caelum:ausculta", &[Arg::Int(i64::from(port))]);
    assert_eq!(error.kind(), crate::LeafErrorKind::AddrInUse);
    assert_eq!(error.path(), format!("0.0.0.0:{port}"));
}

#[test]
fn connect_to_a_closed_port_names_the_address() {
    let port = {
        let probe = std::net::TcpListener::bind(("127.0.0.1", 0)).expect("bind probe");
        probe.local_addr().expect("probe addr").port()
    };
    let error = failure(
        "caelum:necte",
        &[
            Arg::Str("127.0.0.1".to_owned()),
            Arg::Int(i64::from(port)),
            Arg::Bool(false),
        ],
    );
    assert_eq!(error.kind(), crate::LeafErrorKind::ConnectionRefused);
    assert_eq!(error.path(), format!("127.0.0.1:{port}"));
}
