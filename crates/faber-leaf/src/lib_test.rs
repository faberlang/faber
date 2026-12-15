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
