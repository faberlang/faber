//! Zero-dependency built-in native leaf route tables and canonical-to-legacy normalizers.
//!
//! Shared by compiler analysis/planning crates (`radix-module`, `radix-program`) and the native
//! leaf implementation (`faber-leaf`) so route-membership checks never pull in SQLite, TLS, HTTP,
//! WebSocket, or transport code.

use std::borrow::Cow;

/// Database routes (`db:*`).
pub const DB_ROUTES: &[&str] = &[
    "db:open",
    "db:execute",
    "db:query",
    "db:next",
    "db:close",
    "db:begin",
    "db:prepare",
    "db:prepared_execute",
    "db:prepared_returning_id",
    "db:prepared_close",
    "db:commit",
    "db:rollback",
    "db:tx_cleanup",
];

/// Filesystem, lock, confined-read, and file-reader routes.
pub const FS_ROUTES: &[&str] = &[
    "seratura:acquire",
    "seratura:release",
    "solum:lege",
    "solum:hauri",
    "package_fs:read",
    "package_fs:sha256_matches",
    "solum:hauriet",
    "solum:digere",
    "solum:partem",
    "file_reader:open",
    "file_reader:next",
    "file_reader:close",
    "solum:inveni",
    "solum:carpe",
    "solum:carpiet",
    "solum:scribe",
    "solum:scribet",
    "solum:funde",
    "solum:conde",
    "solum:appone",
    "solum:apponet",
    "solum:exstat",
    "solum:exstabit",
    "solum:directoriumne",
    "solum:regularene",
    "solum:legibilene",
    "solum:vinculumne",
    "solum:mensura",
    "solum:modus",
    "solum:status",
    "solum:status_async",
    "solum:sequere",
    "solum:sequetur",
    "solum:vincula",
    "solum:dele",
    "solum:delet",
    "solum:copy",
    "solum:copy_async",
    "solum:renomina",
    "solum:renominabit",
    "solum:tange",
    "solum:tanget",
    "solum:modum",
    "solum:crea",
    "solum:creabit",
    "solum:enumera",
    "solum:enumerabit",
    "solum:amputa",
    "solum:amputabit",
    "solum:iunge",
    "solum:parens",
    "solum:nomen",
    "solum:suffixum",
    "solum:absolve",
    "solum:domus",
    "solum:temporarium",
    "solum:crea_temporarium",
];

/// Console routes (`consolum:*`).
pub const STDIO_ROUTES: &[&str] = &[
    "consolum:hauri",
    "consolum:hauriet",
    "consolum:lege",
    "consolum:leget",
    "consolum:funde",
    "consolum:dic",
    "consolum:dicet",
    "consolum:mone",
    "consolum:monet",
    "consolum:audit",
    "consolum:loquitur",
    "consolum:admonet",
    "consolum:desinit",
    "consolum:metire",
    "consolum:raw",
    "consolum:key",
];

/// Core child-process routes (`processus:*`).
pub const PROCESS_ROUTES: &[&str] = &[
    "processus:genera",
    "processus:dimitte",
    "processus:captura",
    "processus:exsequi",
    "processus:exsequetur",
    "processus:lege",
    "processus:sedes",
    "processus:muta",
    "processus:identitas",
    "processus:argumenta",
    "processus:scriptum",
    "processus:exspecta",
    "processus:neca",
    "processus:kill_group",
    "processus:pid_alive",
    "processus:pgid_alive",
];

/// Supervised process-pool routes (`processus:pool_*`).
pub const PROCESS_POOL_ROUTES: &[&str] = &[
    "processus:pool_spawn",
    "processus:pool_list",
    "processus:pool_replay",
    "processus:pool_send",
    "processus:pool_eof",
    "processus:pool_signal",
    "processus:pool_cancel",
    "processus:pool_ack",
    "processus:pool_next_events",
    "processus:pool_shutdown",
];

/// Clock routes (`tempus:*`).
pub const CLOCK_ROUTES: &[&str] = &[
    "tempus:nunc",
    "tempus:monotonicum",
    "tempus:activum",
    "tempus:dormiet",
];

/// Entropy routes (`aleator:*`).
pub const ENTROPY_ROUTES: &[&str] = &[
    "aleator:fractum",
    "aleator:sortire",
    "aleator:octetos",
    "aleator:uuid",
    "aleator:semina",
];

/// TCP/UDP/Unix socket routes (`caelum:*`).
pub const TCP_ROUTES: &[&str] = &[
    "caelum:ausculta_unix",
    "caelum:necte_unix",
    "caelum:ausculta",
    "caelum:auscultabit",
    "caelum:necte",
    "caelum:nectet",
    "caelum:accipe",
    "caelum:accipiet",
    "caelum:hauri",
    "caelum:hauriet",
    "caelum:funde",
    "caelum:fundet",
    "caelum:claude",
    "caelum:claude_scribe",
    "caelum:relay",
    "caelum:relay_start",
    "caelum:relay_wait",
    "caelum:portus",
    "caelum:remotus",
    "caelum:locus",
    "caelum:udp_bind",
    "caelum:udp_send_to",
    "caelum:udp_recv_from",
    "caelum:udp_connect",
    "caelum:udp_send",
    "caelum:udp_recv",
    "caelum:udp_set_timeout",
    "caelum:udp_set_broadcast",
    "caelum:mdns_host",
    "caelum:mdns_browse",
    "caelum:mdns_next",
    "caelum:mdns_close",
    "caelum:mdns_resolve",
    "caelum:mdns_publish",
    "caelum:mdns_check_listener",
];

/// HTTP/1.1 client and server routes (`http:*`).
pub const HTTP_ROUTES: &[&str] = &[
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
    "http:upload_open",
    "http:upload_chunk",
    "http:upload_finish",
    "http:request_head",
    "http:listen",
    "http:listen_tls",
    "http:accept",
    "http:respond",
    "http:respond_open",
    "http:respond_chunk",
    "http:respond_finish",
    "http:stop",
    "http:port",
    "http:server_bind",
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
    "http:client_open_pool",
    "http:client_close_pool",
    "http:client_start",
    "http:client_start_stream",
    "http:client_send_body",
    "http:client_finish_body",
    "http:client_cancel",
    "http:client_ws_connect",
    "http:client_ws_send",
    "http:client_ws_close",
    "http:client_next_events",
    "http:client_stats",
];

/// Machine telemetry and capability routes (`machina:*`).
pub const MACHINE_ROUTES: &[&str] = &[
    "machina:specimen",
    "machina:capability",
    "machina:rss_bytes",
];

/// WebSocket routes (`websocket:*`).
pub const WEBSOCKET_ROUTES: &[&str] = &[
    "websocket:connect",
    "websocket:connect_open",
    "websocket:connect_finish",
    "websocket:accept",
    "websocket:send",
    "websocket:send_bytes",
    "websocket:receive",
    "websocket:close",
];

/// Multiplexed channel routes (`channel:*`).
pub const CHANNEL_ROUTES: &[&str] = &[
    "channel:connect",
    "channel:disconnect",
    "channel:discover",
    "channel:call",
    "channel:open",
    "channel:send",
    "channel:close",
    "channel:next_events",
    "channel:listen",
    "channel:listener_addr",
    "channel:stop_listen",
    "channel:reply",
    "channel:reply_error",
    "channel:push_item",
    "channel:finish",
    "channel:set_default_peer",
];

/// Multi-hop mesh routing routes (`mesh:*`).
pub const MESH_ROUTES: &[&str] = &[
    "mesh:start_node",
    "mesh:stop_node",
    "mesh:addr",
    "mesh:set_default_node",
    "mesh:add_link",
    "mesh:add_link_ssh",
    "mesh:accept_link_ssh",
    "mesh:drop_link",
    "mesh:set_endpoints",
    "mesh:endpoints",
    "mesh:configure_names",
    "mesh:set_names",
    "mesh:clear_names",
    "mesh:resolve_name",
    "mesh:add_route",
    "mesh:remove_route",
    "mesh:call_async",
    "mesh:call_named",
    "mesh:cancel_call",
    "mesh:open",
    "mesh:open_named",
    "mesh:send",
    "mesh:finish_send",
    "mesh:close",
    "mesh:reply",
    "mesh:reply_error",
    "mesh:push_item",
    "mesh:finish",
    "mesh:next_events",
    "mesh:routes",
    "mesh:stats",
];

/// All built-in native leaf route tables in dispatch order.
pub const ALL_ROUTE_TABLES: &[&[&str]] = &[
    DB_ROUTES,
    FS_ROUTES,
    STDIO_ROUTES,
    PROCESS_ROUTES,
    PROCESS_POOL_ROUTES,
    CLOCK_ROUTES,
    ENTROPY_ROUTES,
    TCP_ROUTES,
    HTTP_ROUTES,
    MACHINE_ROUTES,
    WEBSOCKET_ROUTES,
    CHANNEL_ROUTES,
    MESH_ROUTES,
];

fn split_canonical_route(route: &str) -> Option<(&str, &str)> {
    let (family, op) = route.strip_prefix("faber:")?.split_once('/')?;
    if op.is_empty() {
        return None;
    }
    Some((family, op))
}

/// Resolve an operation name under `faber:fs/<op>` to its registered legacy route string.
pub fn legacy_fs_route_for_op(op: &str) -> Option<&'static str> {
    FS_ROUTES.iter().copied().find(|route| {
        let Some((prefix, suffix)) = route.split_once(':') else {
            return false;
        };
        suffix == op && prefix != "seratura" && prefix != "package_fs" && prefix != "file_reader"
    })
}

/// Resolve an operation name under `faber:machine/<op>` to its registered legacy route string.
pub fn legacy_machine_route_for_op(op: &str) -> Option<&'static str> {
    MACHINE_ROUTES.iter().copied().find(|route| {
        route
            .split_once(':')
            .is_some_and(|(_, suffix)| suffix == op)
    })
}

/// Map a canonical `faber:<family>/<op>` built-in leaf route onto its internal leaf spelling,
/// leaving legacy `<prefix>:<op>` and unrecognized routes unchanged.
pub fn normalize_route(route: &str) -> Cow<'_, str> {
    match split_canonical_route(route) {
        Some(("db", op)) => Cow::Owned(format!("db:{op}")),
        Some(("fs", op)) => Cow::Borrowed(legacy_fs_route_for_op(op).unwrap_or(route)),
        Some(("lock", op)) => Cow::Owned(format!("seratura:{op}")),
        Some(("package_fs", op)) => Cow::Owned(format!("package_fs:{op}")),
        Some(("console" | "stdio", op)) => Cow::Owned(format!("consolum:{op}")),
        Some(("process", op)) => Cow::Owned(format!("processus:{op}")),
        Some(("clock", op)) => Cow::Owned(format!("tempus:{op}")),
        Some(("entropy", op)) => Cow::Owned(format!("aleator:{op}")),
        Some(("tcp", op)) => Cow::Owned(format!("caelum:{op}")),
        Some(("http", op)) => Cow::Owned(format!("http:{op}")),
        Some(("machine", op)) => Cow::Borrowed(legacy_machine_route_for_op(op).unwrap_or(route)),
        Some(("websocket", op)) => Cow::Owned(format!("websocket:{op}")),
        Some(("channel", op)) => Cow::Owned(format!("channel:{op}")),
        Some(("mesh", op)) => Cow::Owned(format!("mesh:{op}")),
        _ => Cow::Borrowed(route),
    }
}

/// Test whether a registered built-in leaf claims this exact route name, accepting both canonical
/// `faber:<family>/<op>` and legacy `<prefix>:<op>` spellings.
pub fn is_route(route: &str) -> bool {
    let normalized = normalize_route(route);
    let candidate = normalized.as_ref();
    ALL_ROUTE_TABLES
        .iter()
        .any(|table| table.contains(&candidate))
}
