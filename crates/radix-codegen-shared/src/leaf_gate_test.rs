//! The leaf gate refuses `solum:*` on targets that declare no fs family and
//! admits it on rust / runner / Faber re-emit and the TypeScript lane.

use super::*;
use radix_hir::{HirBlock, HirId, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span};

fn ad_module(interner: &mut Interner, route: &str) -> HirModule {
    let route = interner.intern(route);
    let expression = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Route {
            route,
            opener: None,
        },
        ty: None,
        span: Span::new(0, 0),
    };
    let statement = HirStatement {
        id: HirId(2),
        kind: HirStatementKind::Expr(expression),
        span: Span::new(0, 0),
    };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(vec![statement], None, Span::new(0, 0))),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn issue_of(error: &CodegenError) -> Option<&str> {
    error
        .args
        .iter()
        .find(|arg| arg.name == "issue")
        .map(|arg| arg.value.as_str())
}

fn routes_of(hir: &HirModule, interner: &Interner) -> Vec<String> {
    let mut routes = Vec::new();
    collect_ad_routes(hir, interner, &mut routes);
    routes
}

#[test]
fn rust_and_runner_admit_the_n2_leaves() {
    let mut interner = Interner::new();
    let module = ad_module(&mut interner, "solum:lege");
    let routes = routes_of(&module, &interner);
    for target in [
        Target::HirRust,
        Target::MirStepper,
        Target::HirFaber,
        Target::HirFhir,
    ] {
        reject_unsupported_leaf(&routes, target)
            .unwrap_or_else(|error| panic!("{target} must declare fs: {error:?}"));
    }
}

#[test]
fn wasm_rejects_fs_by_name() {
    let mut interner = Interner::new();
    let module = ad_module(&mut interner, "solum:lege");
    let routes = routes_of(&module, &interner);
    let error = reject_unsupported_leaf(&routes, Target::MirWasm).expect_err("wasm refuses fs");
    assert_eq!(issue_of(&error), Some("leaf_unsupported_on_target_not_yet"));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "leaf" && arg.value == "fs")
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "route" && arg.value == "solum:lege")
    );
}

#[test]
fn typescript_admits_fs_stdio_clock_entropy_process_and_tcp_routes() {
    let mut interner = Interner::new();
    for route in [
        "solum:lege",
        "solum:scribe",
        "tempus:nunc",
        "tempus:dormiet",
        "aleator:uuid",
        "caelum:necte",
        "caelum:nectet",
        "caelum:hauri",
        "caelum:hauriet",
        "caelum:funde",
        "caelum:fundet",
        "caelum:claude",
        "caelum:remotus",
        "caelum:locus",
        "processus:lege",
        "processus:genera",
        "processus:exspecta",
        "processus:neca",
    ] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        reject_unsupported_leaf(&routes, Target::HirTypeScript)
            .unwrap_or_else(|error| panic!("{route} must be admitted on ts: {error:?}"));
    }
}

#[test]
fn typescript_tcp_client_aliases_pass_the_same_route_guard() {
    let mut interner = Interner::new();
    for route in ["caelum:nectet", "caelum:hauriet", "caelum:fundet"] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        reject_unsupported_leaf(&routes, Target::HirTypeScript)
            .unwrap_or_else(|error| panic!("{route} must be admitted: {error:?}"));
    }
}

#[test]
fn typescript_refuses_undeclared_families_by_name() {
    let mut interner = Interner::new();
    let route = "machina:specimen";
    let leaf = Leaf::Machine;
    let module = ad_module(&mut interner, route);
    let routes = routes_of(&module, &interner);
    let error = reject_unsupported_leaf(&routes, Target::HirTypeScript)
        .expect_err("families without a ts handler are refused");
    assert_eq!(issue_of(&error), Some("leaf_unsupported_on_target_not_yet"));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "leaf" && arg.value == leaf.as_str()),
        "{route} must be refused as the {} family: {error:?}",
        leaf.as_str()
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "route" && arg.value == route),
        "{route} must be named in the refusal: {error:?}"
    );
}

#[test]
fn typescript_names_server_route_refusals_and_admits_client_routes() {
    let mut interner = Interner::new();
    for route in [
        "caelum:ausculta",
        "caelum:auscultabit",
        "caelum:accipe",
        "caelum:accipiet",
        "caelum:portus",
        "http:listen",
        "http:listen_tls",
        "http:accept",
        "http:respond",
        "http:respond_open",
        "http:respond_chunk",
        "http:respond_finish",
        "http:port",
        "websocket:accept",
    ] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        let error = reject_unsupported_leaf(&routes, Target::HirTypeScript)
            .expect_err("server operations are refused by route name");
        assert_eq!(
            issue_of(&error),
            Some("network_server_route_refused_by_policy_not_yet")
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "route" && arg.value == route)
        );
    }

    let tcp_server = vec!["caelum:ausculta".to_owned()];
    reject_unsupported_leaf(&tcp_server, Target::HirRust)
        .expect("Rust keeps its declared TCP server route");

    // The TCP client route is admitted now that each client operation has a handler.
    let module = ad_module(&mut interner, "caelum:necte");
    let routes = routes_of(&module, &interner);
    reject_unsupported_leaf(&routes, Target::HirTypeScript)
        .expect("the TCP client family is implemented");

    // Every HTTP client operation is admitted now that its route table is complete.
    for route in [
        "http:agent",
        "http:get",
        "http:delete",
        "http:post",
        "http:put",
        "http:patch",
        "http:request",
        "http:request_open",
        "http:read",
        "http:request_send",
        "http:request_head",
        "http:stop",
        "faber:http/stop",
    ] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        reject_unsupported_leaf(&routes, Target::HirTypeScript)
            .unwrap_or_else(|error| panic!("{route} must be admitted: {error:?}"));
    }

    // WebSocket client routes are declared only with worker-backed handlers; accept remains a
    // named server-route refusal above.
    for route in [
        "websocket:connect",
        "websocket:connect_open",
        "websocket:connect_finish",
        "websocket:send",
        "websocket:send_bytes",
        "websocket:receive",
        "websocket:close",
    ] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        reject_unsupported_leaf(&routes, Target::HirTypeScript)
            .unwrap_or_else(|error| panic!("{route} must be admitted: {error:?}"));
    }
}

#[test]
fn builtins_and_unknown_routes_are_untouched() {
    let mut interner = Interner::new();
    for route in ["processus:exi", "runtime:echo", "ignotum:route"] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        reject_unsupported_leaf(&routes, Target::HirGo)
            .unwrap_or_else(|error| panic!("{route} is not a leaf: {error:?}"));
    }
}

#[test]
fn browser_host_refuses_node_only_leaves_and_admits_browser_safe_leaves() {
    let mut interner = Interner::new();
    for (route, expected_leaf) in [
        ("solum:lege", "fs"),
        ("processus:identitas", "process"),
        ("caelum:necte", "tcp"),
        ("http:get", "http"),
        ("websocket:connect", "websocket"),
    ] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        let error = reject_unsupported_leaf_for_host(
            &routes,
            Target::HirTypeScript,
            HostEnvironment::Browser,
        )
        .expect_err("browser host must refuse Node-only leaves by name");
        assert_eq!(issue_of(&error), Some("leaf_unsupported_on_target_not_yet"));
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "leaf" && arg.value == expected_leaf),
            "{route}: {error:?}"
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "host" && arg.value == "browser"),
            "{route}: {error:?}"
        );
    }

    for route in ["consolum:dic", "tempus:monotonicum", "aleator:uuid"] {
        let module = ad_module(&mut interner, route);
        let routes = routes_of(&module, &interner);
        reject_unsupported_leaf_for_host(&routes, Target::HirTypeScript, HostEnvironment::Browser)
            .unwrap_or_else(|error| panic!("browser host must admit {route}: {error:?}"));
    }
}

#[test]
fn unix_resources_refuse_unsupported_targets_with_identity() {
    for (route, leaf) in [
        ("caelum:necte_unix", "tcp"),
        ("caelum:ausculta_unix", "tcp"),
        ("seratura:acquire", "fs"),
        ("seratura:release", "fs"),
    ] {
        for target in [
            Target::HirGo,
            Target::HirTypeScript,
            Target::MirWasm,
            Target::HirC,
            Target::HirPython,
            Target::HirSwift,
        ] {
            let err = reject_unsupported_leaf(&[route.to_owned()], target).unwrap_err();
            for (name, value) in [
                ("issue", "leaf_unsupported_on_target_not_yet"),
                ("leaf", leaf),
                ("route", route),
                ("target", target.as_str()),
            ] {
                assert!(
                    err.args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value),
                    "{err:?}"
                );
            }
        }
        let browser_err = reject_unsupported_leaf_for_host(
            &[route.to_owned()],
            Target::HirTypeScript,
            HostEnvironment::Browser,
        )
        .unwrap_err();
        for (name, value) in [
            ("issue", "leaf_unsupported_on_target_not_yet"),
            ("leaf", leaf),
            ("route", route),
            ("target", "ts"),
            ("host", "browser"),
        ] {
            assert!(
                browser_err
                    .args
                    .iter()
                    .any(|arg| arg.name == name && arg.value == value),
                "{browser_err:?}"
            );
        }
        for target in [Target::MirClif, Target::HirRust] {
            let non_unix_err = reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                false,
            )
            .unwrap_err();
            for (name, value) in [
                ("issue", "leaf_unsupported_on_target_not_yet"),
                ("leaf", leaf),
                ("route", route),
                ("target", target.as_str()),
                ("host", "non-unix"),
            ] {
                assert!(
                    non_unix_err
                        .args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value),
                    "{non_unix_err:?}"
                );
            }
            reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                true,
            )
            .unwrap();
        }
        #[cfg(unix)]
        reject_unsupported_leaf(&[route.to_owned()], Target::MirClif).unwrap();
    }
}

#[test]
fn http_client_reactor_routes_admit_unix_clif_rust_and_refuse_others() {
    for route in [
        "http:client_open_pool",
        "faber:http/client_open_pool",
        "http:client_close_pool",
        "faber:http/client_close_pool",
        "http:client_start",
        "faber:http/client_start",
        "http:client_start_stream",
        "faber:http/client_start_stream",
        "http:client_send_body",
        "faber:http/client_send_body",
        "http:client_finish_body",
        "faber:http/client_finish_body",
        "http:client_cancel",
        "faber:http/client_cancel",
        "http:client_ws_connect",
        "faber:http/client_ws_connect",
        "http:client_ws_send",
        "faber:http/client_ws_send",
        "http:client_ws_close",
        "faber:http/client_ws_close",
        "http:client_next_events",
        "faber:http/client_next_events",
        "http:client_stats",
        "faber:http/client_stats",
    ] {
        for target in [
            Target::HirGo,
            Target::HirTypeScript,
            Target::MirWasm,
            Target::HirC,
            Target::HirPython,
            Target::HirSwift,
        ] {
            let err = reject_unsupported_leaf(&[route.to_owned()], target).unwrap_err();
            for (name, value) in [
                ("issue", "leaf_unsupported_on_target_not_yet"),
                ("leaf", "http"),
                ("route", route),
                ("target", target.as_str()),
            ] {
                assert!(
                    err.args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value),
                    "{err:?}"
                );
            }
        }
        let browser_err = reject_unsupported_leaf_for_host(
            &[route.to_owned()],
            Target::HirTypeScript,
            HostEnvironment::Browser,
        )
        .unwrap_err();
        assert!(
            browser_err
                .args
                .iter()
                .any(|arg| arg.name == "leaf" && arg.value == "http"),
            "{browser_err:?}"
        );
        assert!(
            browser_err
                .args
                .iter()
                .any(|arg| arg.name == "host" && arg.value == "browser"),
            "{browser_err:?}"
        );
        for target in [Target::MirClif, Target::HirRust] {
            let non_unix_err = reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                false,
            )
            .unwrap_err();
            assert!(
                non_unix_err
                    .args
                    .iter()
                    .any(|arg| arg.name == "leaf" && arg.value == "http"),
                "{non_unix_err:?}"
            );
            assert!(
                non_unix_err
                    .args
                    .iter()
                    .any(|arg| arg.name == "host" && arg.value == "non-unix"),
                "{non_unix_err:?}"
            );
            reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                true,
            )
            .unwrap();
        }
        for target in [Target::HirFaber, Target::HirFhir] {
            for is_unix in [true, false] {
                reject_unsupported_leaf_for_platform(
                    &[route.to_owned()],
                    target,
                    HostEnvironment::Process,
                    is_unix,
                )
                .unwrap();
            }
        }
    }
}

#[test]
fn tcp_relay_routes_admit_clif_rust_and_refuse_unsupported_targets() {
    for route in [
        "caelum:claude_scribe",
        "faber:tcp/claude_scribe",
        "caelum:relay",
        "faber:tcp/relay",
        "caelum:relay_start",
        "faber:tcp/relay_start",
        "caelum:relay_wait",
        "faber:tcp/relay_wait",
    ] {
        for target in [
            Target::HirGo,
            Target::HirTypeScript,
            Target::MirWasm,
            Target::HirC,
            Target::HirPython,
            Target::HirSwift,
        ] {
            let err = reject_unsupported_leaf(&[route.to_owned()], target).unwrap_err();
            for (name, value) in [
                ("issue", "leaf_unsupported_on_target_not_yet"),
                ("leaf", "tcp"),
                ("route", route),
                ("target", target.as_str()),
            ] {
                assert!(
                    err.args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value),
                    "{err:?}"
                );
            }
        }
        let browser_err = reject_unsupported_leaf_for_host(
            &[route.to_owned()],
            Target::HirTypeScript,
            HostEnvironment::Browser,
        )
        .unwrap_err();
        assert!(
            browser_err
                .args
                .iter()
                .any(|arg| arg.name == "host" && arg.value == "browser"),
            "{browser_err:?}"
        );
        for target in [
            Target::MirClif,
            Target::HirRust,
            Target::HirFaber,
            Target::HirFhir,
        ] {
            for is_unix in [true, false] {
                reject_unsupported_leaf_for_platform(
                    &[route.to_owned()],
                    target,
                    HostEnvironment::Process,
                    is_unix,
                )
                .unwrap();
            }
        }
    }
}

#[test]
fn udp_routes_admit_clif_rust_and_refuse_unsupported_targets() {
    for route in [
        "caelum:udp_bind",
        "faber:tcp/udp_bind",
        "caelum:udp_send_to",
        "caelum:udp_recv_from",
        "caelum:udp_connect",
        "caelum:udp_send",
        "caelum:udp_recv",
        "caelum:udp_set_timeout",
        "caelum:udp_set_broadcast",
    ] {
        for target in [
            Target::HirGo,
            Target::HirTypeScript,
            Target::MirWasm,
            Target::HirC,
            Target::HirPython,
            Target::HirSwift,
        ] {
            let err = reject_unsupported_leaf(&[route.to_owned()], target).unwrap_err();
            for (name, value) in [
                ("issue", "leaf_unsupported_on_target_not_yet"),
                ("leaf", "tcp"),
                ("route", route),
                ("target", target.as_str()),
            ] {
                assert!(
                    err.args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value),
                    "{err:?}"
                );
            }
        }
        let browser_err = reject_unsupported_leaf_for_host(
            &[route.to_owned()],
            Target::HirTypeScript,
            HostEnvironment::Browser,
        )
        .unwrap_err();
        assert!(
            browser_err
                .args
                .iter()
                .any(|arg| arg.name == "host" && arg.value == "browser"),
            "{browser_err:?}"
        );
        for target in [
            Target::MirClif,
            Target::HirRust,
            Target::HirFaber,
            Target::HirFhir,
        ] {
            for is_unix in [true, false] {
                reject_unsupported_leaf_for_platform(
                    &[route.to_owned()],
                    target,
                    HostEnvironment::Process,
                    is_unix,
                )
                .unwrap();
            }
        }
    }
}

#[test]
fn http_server_reactor_routes_gate_to_unix_clif_rust_faber_fhir() {
    for route in [
        "http:server_bind",
        "faber:http/server_bind",
        "http:server_next_events",
        "http:server_reply",
        "http:server_open_stream",
        "http:server_push_chunk",
        "http:server_finish_writer",
        "http:server_upgrade_ws",
        "http:server_ws_send",
        "http:server_ws_close",
        "http:server_body_credit",
        "http:server_stats",
    ] {
        for target in [
            Target::HirGo,
            Target::HirTypeScript,
            Target::MirWasm,
            Target::HirC,
            Target::HirPython,
            Target::HirSwift,
        ] {
            let err = reject_unsupported_leaf(&[route.to_owned()], target).unwrap_err();
            for (name, value) in [
                ("issue", "leaf_unsupported_on_target_not_yet"),
                ("leaf", "http"),
                ("route", route),
                ("target", target.as_str()),
            ] {
                assert!(
                    err.args
                        .iter()
                        .any(|arg| arg.name == name && arg.value == value),
                    "{err:?}"
                );
            }
        }
        let browser_err = reject_unsupported_leaf_for_host(
            &[route.to_owned()],
            Target::HirTypeScript,
            HostEnvironment::Browser,
        )
        .unwrap_err();
        assert!(
            browser_err
                .args
                .iter()
                .any(|arg| arg.name == "host" && arg.value == "browser"),
            "{browser_err:?}"
        );
        for target in [Target::MirClif, Target::HirRust] {
            let non_unix_err = reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                false,
            )
            .unwrap_err();
            assert!(
                non_unix_err
                    .args
                    .iter()
                    .any(|arg| arg.name == "host" && arg.value == "non-unix"),
                "{non_unix_err:?}"
            );
            reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                true,
            )
            .unwrap();
        }
        for target in [Target::HirFaber, Target::HirFhir] {
            reject_unsupported_leaf_for_platform(
                &[route.to_owned()],
                target,
                HostEnvironment::Process,
                false,
            )
            .unwrap();
        }
    }
}
