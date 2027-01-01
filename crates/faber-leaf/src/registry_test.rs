//! Tests for the composable service descriptor registry and lifecycle ordering.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::{
    ALL_FALLBACKS, ALL_SERVICES, CHANNEL_FALLBACK, CLOCK_SERVICE, DB_SERVICE, ENTROPY_SERVICE,
    FS_SERVICE, HTTP_SERVICE, MACHINE_SERVICE, MESH_FALLBACK, PROCESS_SERVICE,
    SERVICE_REGISTRY_VERSION, STDIO_SERVICE, ServiceDescriptor, ServiceFamily, ServiceRegistry,
    TCP_SERVICE, WEBSOCKET_SERVICE, full_registry, sort_by_dispatch_rank,
};
use crate::error::LeafError;
use crate::value::{Arg, Reply};

static CALL_LOG: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
static FALLBACK_HITS: AtomicUsize = AtomicUsize::new(0);

fn record(label: &'static str) {
    let mut guard = CALL_LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.push(label);
}

fn take_log() -> Vec<&'static str> {
    let mut guard = CALL_LOG
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    std::mem::take(&mut *guard)
}

fn reset_entropy_marker() {
    record("entropy");
}

fn reset_process_marker() {
    record("process");
}

fn reset_tcp_marker() {
    record("tcp");
}

fn reset_fs_marker() {
    record("fs");
}

fn reset_fs_duplicate_marker() {
    record("fs_dup");
}

fn reset_db_marker() {
    record("db");
}

fn norm_identity(route: &str) -> Cow<'_, str> {
    Cow::Borrowed(route)
}

fn is_overlap_route(route: &str) -> bool {
    route == "consolum:dic" || route == "custom:err" || route == "custom:win"
}

fn serve_overlap_err(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    match route {
        "consolum:dic" => {
            record("first_err");
            Some(Err(LeafError::invalid_argument(
                "consolum:dic",
                "first handler failed",
            )))
        }
        "custom:err" => {
            record("first_err");
            Some(Err(LeafError::invalid_argument(
                "custom:err",
                "first handler failed",
            )))
        }
        _ => None,
    }
}

fn serve_overlap_second(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    if route == "consolum:dic" || route == "custom:err" || route == "custom:win" {
        record("second_ok");
        Some(Ok(Reply::Str("second".to_owned())))
    } else {
        None
    }
}

fn has_fb_false() -> bool {
    false
}

fn has_fb_true() -> bool {
    true
}

fn serve_fb_none(_route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    FALLBACK_HITS.fetch_add(1, Ordering::SeqCst);
    None
}

fn serve_fb_err(_route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    FALLBACK_HITS.fetch_add(1, Ordering::SeqCst);
    Some(Err(LeafError::unavailable(
        "@owner/pkg:op",
        "primary fallback fault",
    )))
}

fn serve_fb_ok(_route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    FALLBACK_HITS.fetch_add(1, Ordering::SeqCst);
    Some(Ok(Reply::Str("fallback_ok".to_owned())))
}

const OVERLAP_ERR: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Stdio,
    dispatch_rank: ServiceFamily::Stdio.dispatch_rank(),
    teardown_rank: None,
    canonical_families: &[],
    legacy_prefixes: &[],
    normalize_route: norm_identity,
    is_route: is_overlap_route,
    serve: serve_overlap_err,
    reset: None,
};

const OVERLAP_SECOND: ServiceDescriptor = ServiceDescriptor {
    family: ServiceFamily::Clock,
    dispatch_rank: ServiceFamily::Clock.dispatch_rank(),
    teardown_rank: None,
    canonical_families: &[],
    legacy_prefixes: &[],
    normalize_route: norm_identity,
    is_route: is_overlap_route,
    serve: serve_overlap_second,
    reset: None,
};

#[test]
fn registry_metadata_is_versioned_and_complete() {
    assert_eq!(SERVICE_REGISTRY_VERSION, 1);
    assert_eq!(ServiceFamily::all().len(), 12);
    assert_eq!(ALL_SERVICES.len(), 12);
    assert_eq!(ALL_FALLBACKS.len(), 2);
    assert_eq!(CHANNEL_FALLBACK.precedence_rank, 0);
    assert_eq!(MESH_FALLBACK.precedence_rank, 1);

    for (index, &family) in ServiceFamily::all().iter().enumerate() {
        assert_eq!(usize::from(family.dispatch_rank()), index);
        assert_eq!(ServiceFamily::from_id(family.id()), Some(family));
        assert_eq!(ALL_SERVICES[index].family, family);
        assert_eq!(ALL_SERVICES[index].dispatch_rank, family.dispatch_rank());
        assert_eq!(ALL_SERVICES[index].teardown_rank, family.teardown_rank());
        assert_eq!(
            ALL_SERVICES[index].reset.is_some(),
            family.teardown_rank().is_some()
        );
        let entry = family.entrypoints();
        assert_eq!(entry.family_id, family.id());
        assert_eq!(
            entry.reset_symbol.is_some(),
            family.teardown_rank().is_some()
        );
        assert_eq!(
            !entry.sub_reset_symbols.is_empty(),
            family.teardown_rank().is_some()
        );
    }
    assert_eq!(ServiceFamily::from_id("unknown"), None);
    assert!(STDIO_SERVICE.reset.is_none());
    assert!(CLOCK_SERVICE.reset.is_none());
}

#[test]
fn empty_registry_declines_all_routes_and_fallbacks() {
    let empty = ServiceRegistry::empty();
    assert!(empty.is_empty());
    assert!(!empty.is_route("faber:console/dic"));
    assert!(!empty.is_route("consolum:dic"));
    assert!(!empty.is_route("faber:fs/lege"));
    assert!(!empty.is_route("faber:echo"));
    assert!(!empty.is_route("faber:unknown/op"));
    assert_eq!(
        empty.normalize_route("faber:console/dic"),
        "faber:console/dic"
    );
    assert_eq!(empty.family_of("consolum:dic"), None);
    assert!(empty.serve("consolum:dic", &[]).is_none());
    assert!(!empty.has_external_fallback("@owner/pkg:op"));
    assert!(
        empty
            .serve_external_fallback("@owner/pkg:op", &[])
            .is_none()
    );
    assert!(empty.teardown_hooks().is_empty());
    empty.reset_execution_state();
}

#[test]
fn console_only_registry_normalizes_and_restricts_strictly() {
    let console = ServiceRegistry::from_services(&[STDIO_SERVICE]);
    assert!(!console.is_empty());
    assert!(console.has_family(ServiceFamily::Stdio));
    assert!(!console.has_family(ServiceFamily::Fs));
    assert!(!console.has_family(ServiceFamily::Db));
    assert!(console.teardown_hooks().is_empty());

    assert_eq!(console.normalize_route("faber:console/dic"), "consolum:dic");
    assert_eq!(console.normalize_route("faber:stdio/dic"), "consolum:dic");
    assert_eq!(console.normalize_route("consolum:dic"), "consolum:dic");
    assert_eq!(console.normalize_route("faber:fs/lege"), "faber:fs/lege");
    assert_eq!(console.normalize_route("faber:db/open"), "faber:db/open");
    assert_eq!(console.normalize_route("faber:console/"), "faber:console/");
    assert_eq!(console.normalize_route("faber:echo"), "faber:echo");

    assert!(console.is_route("faber:console/dic"));
    assert!(console.is_route("faber:stdio/dic"));
    assert!(console.is_route("consolum:dic"));
    assert_eq!(
        console.family_of("faber:console/dic"),
        Some(ServiceFamily::Stdio)
    );
    assert!(!console.is_route("consolum:unknown"));
    assert!(!console.is_route("faber:fs/lege"));
    assert!(!console.is_route("solum:lege"));
    assert!(!console.is_route("db:open"));
    assert!(!console.is_route("faber:http/get"));
    assert!(!console.is_route("faber:tcp/necte"));
    assert!(!console.is_route("faber:websocket/connect"));
    assert!(!console.is_route("faber:machine/specimen"));
    assert!(!console.is_route("faber:entropy/uuid"));
    assert!(!console.is_route("faber:clock/nunc"));
    assert!(!console.is_route("faber:process/argumenta"));
    assert!(!console.is_route("faber:channel/connect"));
    assert!(!console.is_route("faber:mesh/routes"));
    assert!(!console.is_route("faber:echo"));
    assert!(!console.is_route("faber:exit"));
    assert!(!console.is_route("runtime:has_static_route"));

    // Recognized route with invalid arguments returns Some(Err(..)) without falling through.
    let err = console.serve("faber:console/dic", &[]);
    assert!(matches!(err, Some(Err(_))));
    assert!(console.serve("faber:db/open", &[]).is_none());
    assert!(!console.has_external_fallback("@owner/pkg:op"));
    assert!(
        console
            .serve_external_fallback("@owner/pkg:op", &[])
            .is_none()
    );
}

#[test]
fn full_registry_matches_canonical_and_legacy_routes() {
    let full = full_registry();
    assert!(!full.is_empty());
    assert_eq!(full.services().len(), 12);
    assert_eq!(full.fallbacks().len(), 2);

    let cases = [
        ("faber:db/open", "db:open", ServiceFamily::Db),
        ("faber:fs/lege", "solum:lege", ServiceFamily::Fs),
        ("faber:lock/acquire", "seratura:acquire", ServiceFamily::Fs),
        (
            "faber:package_fs/read",
            "package_fs:read",
            ServiceFamily::Fs,
        ),
        ("file_reader:open", "file_reader:open", ServiceFamily::Fs),
        ("faber:console/dic", "consolum:dic", ServiceFamily::Stdio),
        ("faber:stdio/dic", "consolum:dic", ServiceFamily::Stdio),
        (
            "faber:process/argumenta",
            "processus:argumenta",
            ServiceFamily::Process,
        ),
        ("faber:clock/nunc", "tempus:nunc", ServiceFamily::Clock),
        ("faber:entropy/uuid", "aleator:uuid", ServiceFamily::Entropy),
        ("faber:tcp/necte", "caelum:necte", ServiceFamily::Tcp),
        ("faber:http/get", "http:get", ServiceFamily::Http),
        (
            "faber:machine/specimen",
            "machina:specimen",
            ServiceFamily::Machine,
        ),
        (
            "faber:websocket/connect",
            "websocket:connect",
            ServiceFamily::Websocket,
        ),
        (
            "faber:channel/connect",
            "channel:connect",
            ServiceFamily::Channel,
        ),
        ("faber:mesh/routes", "mesh:routes", ServiceFamily::Mesh),
        (
            "faber:mesh/add_link_ssh",
            "mesh:add_link_ssh",
            ServiceFamily::Mesh,
        ),
        (
            "faber:mesh/accept_link_ssh",
            "mesh:accept_link_ssh",
            ServiceFamily::Mesh,
        ),
    ];

    for (raw, expected_norm, expected_family) in cases {
        assert_eq!(full.normalize_route(raw), expected_norm, "normalize {raw}");
        assert_eq!(full.family_of(raw), Some(expected_family), "family {raw}");
        assert!(full.is_route(raw), "is_route {raw}");
    }

    assert_eq!(
        full.normalize_route("faber:fs/nonexistent"),
        "faber:fs/nonexistent"
    );
    assert_eq!(
        full.normalize_route("faber:machine/nonexistent"),
        "faber:machine/nonexistent"
    );
    assert!(!full.is_route("faber:fs/nonexistent"));
    assert!(!full.is_route("faber:machine/nonexistent"));
    assert!(!full.is_route("faber:unknown/op"));
    assert!(!full.is_route("faber:echo"));

    let uuid = full.serve("faber:entropy/uuid", &[]);
    assert!(matches!(uuid, Some(Ok(Reply::Str(s))) if s.len() == 36));
}

#[test]
fn overlapping_descriptors_preserve_first_match_and_stop_on_error() {
    let _guard = crate::TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(take_log());

    let services = [OVERLAP_ERR, OVERLAP_SECOND, STDIO_SERVICE];
    let registry = ServiceRegistry::from_services(&services);

    assert_eq!(
        registry.family_of("consolum:dic"),
        Some(ServiceFamily::Stdio)
    );
    let first = registry.serve("consolum:dic", &[]);
    assert!(matches!(first, Some(Err(_))));
    assert_eq!(take_log(), vec!["first_err"]);

    let second = registry.serve("custom:win", &[]);
    assert!(matches!(second, Some(Ok(Reply::Str(s))) if s == "second"));
    assert_eq!(take_log(), vec!["second_ok"]);

    // Non-overlapping stdio route still passes through to STDIO_SERVICE.
    let stdio_err = registry.serve("faber:console/hauri", &[]);
    assert!(matches!(stdio_err, Some(Err(_))));
    assert!(take_log().is_empty());

    // Canonical sorting restores dispatch_rank order while preserving tie order.
    let sorted = sort_by_dispatch_rank(&[MESH_SERVICE_COPY, DB_SERVICE, FS_SERVICE]);
    let families: Vec<_> = sorted.iter().map(|d| d.family).collect();
    assert_eq!(
        families,
        vec![ServiceFamily::Db, ServiceFamily::Fs, ServiceFamily::Mesh]
    );
}

const MESH_SERVICE_COPY: ServiceDescriptor = super::MESH_SERVICE;

#[test]
fn teardown_runs_in_canonical_order_and_deduplicates_families() {
    let _guard = crate::TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    drop(take_log());

    let make = |family: ServiceFamily, reset: Option<fn()>| ServiceDescriptor {
        family,
        dispatch_rank: family.dispatch_rank(),
        teardown_rank: family.teardown_rank(),
        canonical_families: &[],
        legacy_prefixes: &[],
        normalize_route: norm_identity,
        is_route: |_| false,
        serve: |_, _| None,
        reset,
    };

    let services = [
        make(ServiceFamily::Db, Some(reset_db_marker)),
        make(ServiceFamily::Stdio, None),
        make(ServiceFamily::Fs, Some(reset_fs_marker)),
        make(ServiceFamily::Clock, None),
        make(ServiceFamily::Tcp, Some(reset_tcp_marker)),
        make(ServiceFamily::Fs, Some(reset_fs_duplicate_marker)),
        make(ServiceFamily::Process, Some(reset_process_marker)),
        make(ServiceFamily::Entropy, Some(reset_entropy_marker)),
    ];
    let registry = ServiceRegistry::from_services(&services);
    registry.reset_execution_state();
    assert_eq!(take_log(), vec!["entropy", "process", "tcp", "fs", "db"]);

    let full_order: Vec<_> = full_registry()
        .teardown_hooks()
        .into_iter()
        .map(|(family, rank, _)| (family, rank))
        .collect();
    assert_eq!(
        full_order,
        vec![
            (ServiceFamily::Entropy, 0),
            (ServiceFamily::Process, 1),
            (ServiceFamily::Tcp, 2),
            (ServiceFamily::Fs, 3),
            (ServiceFamily::Http, 4),
            (ServiceFamily::Machine, 5),
            (ServiceFamily::Websocket, 6),
            (ServiceFamily::Channel, 7),
            (ServiceFamily::Mesh, 8),
            (ServiceFamily::Db, 9),
        ]
    );
}

#[test]
fn fallback_descriptors_respect_precedence_and_stop_on_error() {
    let _guard = crate::TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    FALLBACK_HITS.store(0, Ordering::SeqCst);

    let err_fb = super::FallbackDescriptor {
        family: ServiceFamily::Channel,
        precedence_rank: 0,
        has_fallback: has_fb_false,
        serve_fallback: serve_fb_err,
    };
    let ok_fb = super::FallbackDescriptor {
        family: ServiceFamily::Mesh,
        precedence_rank: 1,
        has_fallback: has_fb_true,
        serve_fallback: serve_fb_ok,
    };
    let none_fb = super::FallbackDescriptor {
        family: ServiceFamily::Channel,
        precedence_rank: 0,
        has_fallback: has_fb_false,
        serve_fallback: serve_fb_none,
    };

    let err_fallbacks = [err_fb, ok_fb];
    let err_reg = ServiceRegistry::new(&[], &err_fallbacks);
    assert!(err_reg.has_external_fallback("@owner/pkg:op"));
    assert!(!err_reg.has_external_fallback("solum:lege"));
    assert!(err_reg.serve_external_fallback("solum:lege", &[]).is_none());
    assert_eq!(FALLBACK_HITS.load(Ordering::SeqCst), 0);
    assert!(matches!(
        err_reg.serve_external_fallback("@owner/pkg:op", &[]),
        Some(Err(_))
    ));
    assert_eq!(FALLBACK_HITS.load(Ordering::SeqCst), 1);

    FALLBACK_HITS.store(0, Ordering::SeqCst);
    let ok_fallbacks = [none_fb, ok_fb];
    let ok_reg = ServiceRegistry::new(&[], &ok_fallbacks);
    assert!(matches!(
        ok_reg.serve_external_fallback("@owner/pkg:op", &[]),
        Some(Ok(Reply::Str(s))) if s == "fallback_ok"
    ));
    assert_eq!(FALLBACK_HITS.load(Ordering::SeqCst), 2);

    // Ensure every individual descriptor constant is directly usable by name.
    let subset = [
        DB_SERVICE,
        FS_SERVICE,
        STDIO_SERVICE,
        PROCESS_SERVICE,
        CLOCK_SERVICE,
        ENTROPY_SERVICE,
        TCP_SERVICE,
        HTTP_SERVICE,
        MACHINE_SERVICE,
        WEBSOCKET_SERVICE,
    ];
    assert_eq!(subset.len(), 10);
}

#[test]
fn leaf_routes_crate_matches_full_registry() {
    let full = full_registry();
    for table in faber_leaf_routes::ALL_ROUTE_TABLES {
        for &route in *table {
            assert!(
                full.is_route(route),
                "faber-leaf-routes lists `{route}` which faber-leaf does not claim"
            );
            assert!(
                faber_leaf_routes::is_route(route),
                "faber-leaf-routes::is_route must accept its own table entry `{route}`"
            );
        }
    }
    for canonical in [
        "faber:db/open",
        "faber:fs/lege",
        "faber:lock/acquire",
        "faber:package_fs/read",
        "faber:console/dic",
        "faber:stdio/dic",
        "faber:process/argumenta",
        "faber:clock/nunc",
        "faber:entropy/uuid",
        "faber:tcp/necte",
        "faber:http/get",
        "faber:machine/specimen",
        "faber:websocket/connect",
        "faber:channel/connect",
        "faber:mesh/routes",
        "faber:mesh/add_link_ssh",
        "faber:mesh/accept_link_ssh",
        "faber:unknown/op",
        "faber:echo",
    ] {
        assert_eq!(
            faber_leaf_routes::normalize_route(canonical),
            full.normalize_route(canonical),
            "normalization mismatch for `{canonical}`"
        );
        assert_eq!(
            faber_leaf_routes::is_route(canonical),
            full.is_route(canonical),
            "is_route mismatch for `{canonical}`"
        );
    }
}

#[cfg(unix)]
#[test]
fn canonical_and_legacy_mesh_ssh_routes_dispatch_end_to_end() {
    let _guard = match crate::TEST_LOCK.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    crate::reset_execution_state();

    let full = full_registry();

    // Both canonical and legacy spellings are claimed and reject invalid arity cleanly.
    for route in [
        "faber:mesh/add_link_ssh",
        "mesh:add_link_ssh",
        "faber:mesh/accept_link_ssh",
        "mesh:accept_link_ssh",
    ] {
        let Some(Err(err)) = full.serve(route, &[]) else {
            assert!(false, "expected InvalidArgument for {route}");
            return;
        };
        assert_eq!(err.kind(), crate::error::LeafErrorKind::InvalidArgument);
        assert!(err.path().is_empty());
    }

    // End-to-end canonical dispatch with a real unhosted node and ingress socket.
    let dir = tempfile::Builder::new()
        .prefix("fmesh-reg-ssh-")
        .tempdir_in("/tmp");
    let Ok(dir) = dir else {
        assert!(false, "tempdir creation failed");
        return;
    };
    use std::os::unix::fs::PermissionsExt;
    if std::fs::set_permissions(dir.path(), std::fs::Permissions::from_mode(0o700)).is_err() {
        assert!(false, "chmod 0700 failed");
        return;
    }
    let primary_sock = dir.path().join("primary.sock");
    let ingress_sock = dir.path().join("peer2.sock");
    let Some(Ok(Reply::Int(handle))) = full.serve(
        "faber:mesh/start_node",
        &[
            Arg::Int(1),
            Arg::Str(primary_sock.to_string_lossy().into_owned()),
        ],
    ) else {
        assert!(false, "start_node failed");
        return;
    };

    let ingress_str = ingress_sock.to_string_lossy().into_owned();
    assert_eq!(
        full.serve(
            "faber:mesh/accept_link_ssh",
            &[Arg::Int(handle), Arg::Int(2), Arg::Str(ingress_str.clone())],
        ),
        Some(Ok(Reply::Bool(true)))
    );
    assert_eq!(
        full.serve(
            "mesh:accept_link_ssh",
            &[Arg::Int(handle), Arg::Int(2), Arg::Str(ingress_str)],
        ),
        Some(Ok(Reply::Bool(false)))
    );
    assert_eq!(
        full.serve("faber:mesh/drop_link", &[Arg::Int(handle), Arg::Int(2)]),
        Some(Ok(Reply::Bool(true)))
    );
    assert_eq!(
        full.serve("faber:mesh/stop_node", &[Arg::Int(handle)]),
        Some(Ok(Reply::Bool(true)))
    );
    crate::reset_execution_state();
}
