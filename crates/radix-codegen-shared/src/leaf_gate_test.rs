//! The leaf gate refuses `solum:*` on emit-only targets and admits it on
//! rust / runner / Faber re-emit.

use super::*;
use radix_hir::{HirBlock, HirId, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span};

/// The refusal issue the shared gate raises, with the constructors' `_not_yet` suffix.
const ISSUE_NOT_YET: &str = "leaf_unsupported_on_target_not_yet";

fn ad_module(interner: &mut Interner, route: &str) -> HirModule {
    let route = interner.intern(route);
    let expression = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Ad {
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
        Target::MirFmir,
        Target::HirFaber,
        Target::HirFhir,
    ] {
        reject_unsupported_leaf(&routes, target)
            .unwrap_or_else(|error| panic!("{target} must declare fs: {error:?}"));
    }
}

#[test]
fn typescript_and_wasm_reject_fs_by_name() {
    let mut interner = Interner::new();
    let module = ad_module(&mut interner, "solum:lege");
    let routes = routes_of(&module, &interner);
    for target in [Target::HirTypeScript, Target::MirWasm] {
        let error =
            reject_unsupported_leaf(&routes, target).expect_err("emit-only target refuses fs");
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
}

#[test]
fn typescript_admits_clock_entropy_and_process_routes() {
    let mut interner = Interner::new();
    for route in [
        "tempus:nunc",
        "tempus:dormiet",
        "aleator:uuid",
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
fn typescript_still_rejects_fs_by_name() {
    let mut interner = Interner::new();
    let module = ad_module(&mut interner, "solum:lege");
    let routes = routes_of(&module, &interner);
    let error = reject_unsupported_leaf(&routes, Target::HirTypeScript)
        .expect_err("ts refuses the fs family");
    assert_eq!(issue_of(&error), Some("leaf_unsupported_on_target_not_yet"));
    assert_eq!(issue_of(&error), Some(ISSUE_NOT_YET));
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "leaf" && arg.value == "fs")
    );
}

#[test]
fn typescript_names_server_route_refusals_and_keeps_client_family_guard() {
    let mut interner = Interner::new();
    for route in [
        "caelum:ausculta",
        "caelum:auscultabit",
        "caelum:accipe",
        "caelum:accipiet",
        "http:listen",
        "http:listen_tls",
        "http:accept",
        "http:respond",
        "http:respond_open",
        "http:respond_chunk",
        "http:respond_finish",
        "http:stop",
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

    // A neighboring client operation remains governed by whole-family admission until
    // its worker-backed implementation is complete.
    let module = ad_module(&mut interner, "caelum:necte");
    let routes = routes_of(&module, &interner);
    let error = reject_unsupported_leaf(&routes, Target::HirTypeScript)
        .expect_err("the TCP client family is not yet admitted");
    assert_eq!(issue_of(&error), Some(ISSUE_NOT_YET));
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
