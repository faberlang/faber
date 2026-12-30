//! Route collection and target admission for native effect leaves.
//!
//! The collector reads HIR `Ad` expressions using the same analysis's interner
//! and appends distinct route strings to a caller-owned vector. Imported routes
//! not present in HIR must be added by the caller, as module codegen dispatch does.
//! The rejection pass maps those strings through `Leaf::from_route` and the target
//! support table; it neither resolves calls nor checks compiled-in availability.
//!
//! Unknown routes and language builtins are ignored, not certified as executable.
//! The first unsupported recognized leaf returns a structured `CodegenError`.
//! Collection mutates only the supplied vector; neither pass invokes leaves,
//! reports diagnostics directly, accesses files, or launches processes.

use crate::{CodegenError, HostEnvironment};
use radix_diagnostics::DiagnosticArg;
use radix_hir::visit::{HirVisitor, walk_expr, walk_program};
use radix_hir::{HirExpression, HirExpressionKind, HirModule};
use radix_lexer::Interner;
use radix_target::{Leaf, Target};

const ISSUE: &str = "leaf_unsupported_on_target";
const SERVER_ROUTE_ISSUE: &str = "network_server_route_refused_by_policy";

/// Leaves that rely on Node built-in modules (`node:fs`, `node:child_process`,
/// `node:worker_threads`, `node:net`) and are therefore unavailable on browser hosts.
const fn is_browser_supported_leaf(leaf: Leaf) -> bool {
    matches!(leaf, Leaf::Stdio | Leaf::Clock | Leaf::Entropy)
}

/// Normalize a canonical `faber:<family>/<op>` route onto the legacy `<prefix>:<op>` spelling
/// checked by this policy table, leaving other routes borrowed unchanged.
fn normalize_policy_route(route: &str) -> std::borrow::Cow<'_, str> {
    let Some(rest) = route.strip_prefix("faber:") else {
        return std::borrow::Cow::Borrowed(route);
    };
    let Some((family, op)) = rest.split_once('/') else {
        return std::borrow::Cow::Borrowed(route);
    };
    if op.is_empty() {
        return std::borrow::Cow::Borrowed(route);
    }
    let legacy = match family {
        "tcp" => "caelum",
        "lock" => "seratura",
        "http" => "http",
        "websocket" => "websocket",
        _ => return std::borrow::Cow::Borrowed(route),
    };
    std::borrow::Cow::Owned(format!("{legacy}:{op}"))
}

/// Non-blocking HTTP/1.1 + WebSocket client reactor routes (Unix `clif`/`rust` only).
fn is_http_client_reactor_route(normalized_route: &str) -> bool {
    matches!(
        normalized_route,
        "http:client_open_pool"
            | "http:client_close_pool"
            | "http:client_start"
            | "http:client_start_stream"
            | "http:client_send_body"
            | "http:client_finish_body"
            | "http:client_cancel"
            | "http:client_ws_connect"
            | "http:client_ws_send"
            | "http:client_ws_close"
            | "http:client_next_events"
            | "http:client_stats"
    )
}

/// Half-close and full-duplex relay routes currently implemented on `faber-leaf` backends (`clif`, `rust`).
fn is_tcp_relay_route(normalized_route: &str) -> bool {
    matches!(
        normalized_route,
        "caelum:claude_scribe" | "caelum:relay" | "caelum:relay_start" | "caelum:relay_wait"
    )
}

/// UDP socket routes currently implemented only on `faber-leaf` backends (`clif`, `rust`).
fn is_udp_route(normalized_route: &str) -> bool {
    matches!(
        normalized_route,
        "caelum:udp_bind"
            | "caelum:udp_send_to"
            | "caelum:udp_recv_from"
            | "caelum:udp_connect"
            | "caelum:udp_send"
            | "caelum:udp_recv"
            | "caelum:udp_set_timeout"
            | "caelum:udp_set_broadcast"
    )
}

/// Sharded HTTP/SSE/WebSocket server reactor routes implemented on `faber-leaf` Unix hosts.
fn is_http_server_reactor_route(normalized_route: &str) -> bool {
    matches!(
        normalized_route,
        "http:server_bind"
            | "http:server_next_events"
            | "http:server_reply"
            | "http:server_open_stream"
            | "http:server_push_chunk"
            | "http:server_finish_writer"
            | "http:server_upgrade_ws"
            | "http:server_ws_send"
            | "http:server_ws_close"
            | "http:server_body_credit"
            | "http:server_stats"
    )
}

/// Listener and server-response routes intentionally refused on TypeScript.
fn is_typescript_server_route(route: &str) -> bool {
    matches!(
        normalize_policy_route(route).as_ref(),
        "caelum:ausculta"
            | "caelum:auscultabit"
            | "caelum:accipe"
            | "caelum:accipiet"
            | "caelum:portus"
            | "http:listen"
            | "http:listen_tls"
            | "http:accept"
            | "http:respond"
            | "http:respond_open"
            | "http:respond_chunk"
            | "http:respond_finish"
            | "http:stop"
            | "http:port"
            | "websocket:accept"
    )
}

/// Append distinct HIR `Ad` routes in visitor encounter order.
///
/// Existing entries and their order are preserved, even if they already contain
/// duplicates; new entries are skipped if equal to any existing string. Symbols
/// must belong to `interner`. Imported declarations outside HIR are not collected.
///
/// # Panics
///
/// Panics if a visited route symbol is outside `interner`'s symbol range.
pub fn collect_ad_routes(hir: &HirModule, interner: &Interner, routes: &mut Vec<String>) {
    struct Collector<'a> {
        interner: &'a Interner,
        routes: &'a mut Vec<String>,
    }
    impl HirVisitor for Collector<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Route { route, .. } = &expr.kind {
                routes_push(self.routes, self.interner.resolve(*route));
            }
            walk_expr(self, expr);
        }
    }
    walk_program(&mut Collector { interner, routes }, hir);
}

/// Preserve first occurrence order so rejection selects a reproducible route.
fn routes_push(routes: &mut Vec<String>, route: &str) {
    if !routes.iter().any(|existing| existing == route) {
        routes.push(route.to_owned());
    }
}

/// Check recognized leaf routes against the target's declared support table.
///
/// Empty input succeeds. Unknown routes are skipped; success is not a general
/// route-validity or runtime-availability proof. Input order selects the failure.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `leaf_unsupported_on_target` and leaf,
/// route, and canonical target labels for the first unsupported recognized leaf.
pub fn reject_unsupported_leaf(routes: &[String], target: Target) -> Result<(), CodegenError> {
    reject_unsupported_leaf_for_host(routes, target, HostEnvironment::Process)
}

/// Check recognized leaf routes against the target and host environment's support table.
///
/// On [`HostEnvironment::Browser`], Node-only native leaves (`fs`, `process`,
/// `tcp`, `http`, `websocket`) are refused by name in addition to target-level
/// exclusions. Process hosts keep the target's full leaf table.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `leaf_unsupported_on_target` for the first
/// unsupported recognized leaf (with `host = "browser"` when excluded by the
/// browser host policy), or `network_server_route_refused_by_policy` for refused
/// TypeScript server routes.
pub fn reject_unsupported_leaf_for_host(
    routes: &[String],
    target: Target,
    host_environment: HostEnvironment,
) -> Result<(), CodegenError> {
    reject_unsupported_leaf_for_platform(routes, target, host_environment, cfg!(unix))
}

/// Check recognized leaf routes against the target, host environment, and host OS family.
///
/// Exposed alongside [`reject_unsupported_leaf_for_host`] so non-Unix host refusals
/// for Unix-only resource routes (`caelum:ausculta_unix`, `caelum:necte_unix`,
/// `seratura:acquire`, `seratura:release`) can be verified deterministically on any host.
///
/// # Errors
///
/// Returns [`CodegenError`] with issue `leaf_unsupported_on_target` for the first
/// unsupported recognized leaf (with `host = "non-unix"` when a Unix-only route is
/// refused solely by host OS, or `host = "browser"` when excluded by browser policy),
/// or `network_server_route_refused_by_policy` for refused TypeScript server routes.
pub fn reject_unsupported_leaf_for_platform(
    routes: &[String],
    target: Target,
    host_environment: HostEnvironment,
    is_unix_host: bool,
) -> Result<(), CodegenError> {
    for route in routes {
        let normalized = normalize_policy_route(route);
        if matches!(
            normalized.as_ref(),
            "caelum:ausculta_unix" | "caelum:necte_unix" | "seratura:acquire" | "seratura:release"
        ) {
            if matches!(target.as_str(), "faber" | "fhir") {
                continue;
            }
            let leaf = if normalized.starts_with("seratura:") {
                "fs"
            } else {
                "tcp"
            };
            if !matches!(target.as_str(), "clif" | "rust") {
                let mut args = vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("leaf", leaf),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                ];
                if host_environment == HostEnvironment::Browser {
                    args.push(DiagnosticArg::new("host", "browser"));
                }
                return Err(CodegenError::not_yet(
                    format!(
                        "the unix resource route `{route}` is not supported on the {target} target"
                    ),
                    args,
                ));
            }
            if !is_unix_host {
                return Err(CodegenError::not_yet(
                    format!(
                        "the unix resource route `{route}` is not supported on a non-unix {target} host"
                    ),
                    vec![
                        DiagnosticArg::new("issue", ISSUE),
                        DiagnosticArg::new("leaf", leaf),
                        DiagnosticArg::new("route", route.as_str()),
                        DiagnosticArg::new("target", target.as_str()),
                        DiagnosticArg::new("host", "non-unix"),
                    ],
                ));
            }
        }
        if is_http_server_reactor_route(normalized.as_ref()) {
            if matches!(target.as_str(), "faber" | "fhir") {
                continue;
            }
            if !matches!(target.as_str(), "clif" | "rust") {
                let mut args = vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("leaf", "http"),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                ];
                if host_environment == HostEnvironment::Browser {
                    args.push(DiagnosticArg::new("host", "browser"));
                }
                return Err(CodegenError::not_yet(
                    format!(
                        "the HTTP server reactor route `{route}` is not supported on the {target} target"
                    ),
                    args,
                ));
            }
            if !is_unix_host {
                return Err(CodegenError::not_yet(
                    format!(
                        "the HTTP server reactor route `{route}` is not supported on a non-unix {target} host"
                    ),
                    vec![
                        DiagnosticArg::new("issue", ISSUE),
                        DiagnosticArg::new("leaf", "http"),
                        DiagnosticArg::new("route", route.as_str()),
                        DiagnosticArg::new("target", target.as_str()),
                        DiagnosticArg::new("host", "non-unix"),
                    ],
                ));
            }
        }
        if is_http_client_reactor_route(normalized.as_ref()) {
            if matches!(target.as_str(), "faber" | "fhir") {
                continue;
            }
            if !matches!(target.as_str(), "clif" | "rust") {
                let mut args = vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("leaf", "http"),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                ];
                if host_environment == HostEnvironment::Browser {
                    args.push(DiagnosticArg::new("host", "browser"));
                }
                return Err(CodegenError::not_yet(
                    format!(
                        "the HTTP client reactor route `{route}` is not supported on the {target} target"
                    ),
                    args,
                ));
            }
            if !is_unix_host {
                return Err(CodegenError::not_yet(
                    format!(
                        "the HTTP client reactor route `{route}` is not supported on a non-unix {target} host"
                    ),
                    vec![
                        DiagnosticArg::new("issue", ISSUE),
                        DiagnosticArg::new("leaf", "http"),
                        DiagnosticArg::new("route", route.as_str()),
                        DiagnosticArg::new("target", target.as_str()),
                        DiagnosticArg::new("host", "non-unix"),
                    ],
                ));
            }
        }
        if is_tcp_relay_route(normalized.as_ref()) {
            if matches!(target.as_str(), "faber" | "fhir") {
                continue;
            }
            if !matches!(target.as_str(), "clif" | "rust") {
                let mut args = vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("leaf", "tcp"),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                ];
                if host_environment == HostEnvironment::Browser {
                    args.push(DiagnosticArg::new("host", "browser"));
                }
                return Err(CodegenError::not_yet(
                    format!(
                        "the TCP half-close/relay route `{route}` is not supported on the {target} target"
                    ),
                    args,
                ));
            }
        }
        if is_udp_route(normalized.as_ref()) {
            if matches!(target.as_str(), "faber" | "fhir") {
                continue;
            }
            if !matches!(target.as_str(), "clif" | "rust") {
                let mut args = vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("leaf", "tcp"),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                ];
                if host_environment == HostEnvironment::Browser {
                    args.push(DiagnosticArg::new("host", "browser"));
                }
                return Err(CodegenError::not_yet(
                    format!("the UDP route `{route}` is not supported on the {target} target"),
                    args,
                ));
            }
        }
        if target.as_str() == "ts" && is_typescript_server_route(route) {
            return Err(CodegenError::not_yet(
                format!("the server route `{route}` is refused on the {target} target"),
                vec![
                    DiagnosticArg::new("issue", SERVER_ROUTE_ISSUE),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                ],
            ));
        }
        let Some(leaf) = Leaf::from_route(route) else {
            continue;
        };
        if !target.supports_leaf(leaf) {
            return Err(CodegenError::not_yet(
                format!(
                    "the {leaf} leaf is not supported on the {target} target \
                     (route `{route}`)"
                ),
                vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("leaf", leaf.as_str()),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                ],
            ));
        }
        if host_environment == HostEnvironment::Browser && !is_browser_supported_leaf(leaf) {
            return Err(CodegenError::not_yet(
                format!(
                    "the {leaf} leaf is not supported on the browser {target} host \
                     (route `{route}`)"
                ),
                vec![
                    DiagnosticArg::new("issue", ISSUE),
                    DiagnosticArg::new("leaf", leaf.as_str()),
                    DiagnosticArg::new("route", route.as_str()),
                    DiagnosticArg::new("target", target.as_str()),
                    DiagnosticArg::new("host", "browser"),
                ],
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "leaf_gate_test.rs"]
mod tests;
