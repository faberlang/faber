//! Route handlers for the 11 `http:server_*` non-blocking sharded reactor routes.

use crate::error::LeafError;
use crate::value::{Arg, Reply};

/// Exact route names served by the sharded HTTP/SSE/WebSocket server reactor.
pub(crate) const SERVER_ROUTES: &[&str] = &[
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
];

#[cfg(unix)]
mod unix_routes {
    use super::super::server_engine::{bind_server, next_events, server_stats};
    use super::super::server_engine_dispatch::{
        alloc_writer_id, alloc_ws_id, lookup_request_target, remove_writer_id, remove_ws_id,
        send_request_cmd, send_writer_cmd, send_ws_cmd,
    };
    use super::super::server_types::{ServerConfig, ShardCmd};
    use super::super::sys::build_http_server_tls;
    use crate::error::LeafError;
    use crate::value::{Arg, Reply};
    use std::time::Duration;

    pub(super) fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
        let res = match route {
            "http:server_bind" => server_bind(args),
            "http:server_next_events" => server_next_events(args),
            "http:server_reply" => server_reply(args),
            "http:server_open_stream" => server_open_stream(args),
            "http:server_push_chunk" => server_push_chunk(args),
            "http:server_finish_writer" => server_finish_writer(args),
            "http:server_upgrade_ws" => server_upgrade_ws(args),
            "http:server_ws_send" => server_ws_send(args),
            "http:server_ws_close" => server_ws_close(args),
            "http:server_body_credit" => server_body_credit(args),
            "http:server_stats" => server_stats_route(args),
            _ => return None,
        };
        Some(res)
    }

    fn expect_int(
        route: &'static str,
        args: &[Arg],
        index: usize,
        name: &str,
    ) -> Result<i64, LeafError> {
        match args.get(index) {
            Some(Arg::Int(v)) => Ok(*v),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                format!("{name} must be numerus"),
            )),
            None => Err(LeafError::invalid_argument(
                route,
                format!("missing {name}"),
            )),
        }
    }

    fn expect_str<'a>(
        route: &'static str,
        args: &'a [Arg],
        index: usize,
        name: &str,
    ) -> Result<&'a str, LeafError> {
        match args.get(index) {
            Some(Arg::Str(v)) => Ok(v),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                format!("{name} must be textus"),
            )),
            None => Err(LeafError::invalid_argument(
                route,
                format!("missing {name}"),
            )),
        }
    }

    fn data_from_arg(arg: Option<&Arg>, route: &'static str) -> Result<Vec<u8>, LeafError> {
        match arg {
            None | Some(Arg::Nil) => Ok(Vec::new()),
            Some(Arg::Bytes(bytes)) => Ok(bytes.clone()),
            Some(Arg::Str(text)) => Ok(text.as_bytes().to_vec()),
            Some(Arg::List(items)) if items.is_empty() => Ok(Vec::new()),
            Some(Arg::Strs(items)) if items.is_empty() => Ok(Vec::new()),
            Some(_) => Err(LeafError::invalid_argument(
                route,
                "payload must be bytes or textus",
            )),
        }
    }

    fn parse_config(args: &[Arg]) -> Result<ServerConfig, LeafError> {
        const ROUTE: &str = "http:server_bind";
        let mut cfg = ServerConfig::default();
        let Some(arg) = args.first() else {
            return Ok(cfg);
        };
        let entries = match arg {
            Arg::Nil => return Ok(cfg),
            Arg::Map(entries) => entries,
            _ => {
                return Err(LeafError::invalid_argument(ROUTE, "config must be a map"));
            }
        };
        let mut cert: Option<&str> = None;
        let mut key: Option<&str> = None;
        let mut ca: Option<&str> = None;
        for (k, v) in entries {
            if matches!(v, Arg::Nil) {
                continue;
            }
            match k.as_str() {
                "host" => {
                    let Arg::Str(s) = v else {
                        return Err(LeafError::invalid_argument(ROUTE, "host must be textus"));
                    };
                    cfg.host.clone_from(s);
                }
                "port" => {
                    let Arg::Int(p) = v else {
                        return Err(LeafError::invalid_argument(ROUTE, "port must be numerus"));
                    };
                    cfg.port = u16::try_from(*p)
                        .map_err(|_| LeafError::invalid_argument(ROUTE, "port out of range"))?;
                }
                "workers" => {
                    if let Arg::Int(n) = v
                        && *n > 0
                    {
                        cfg.workers = usize::try_from(*n).unwrap_or(cfg.workers).max(1);
                    }
                }
                "backlog" => {
                    if let Arg::Int(n) = v
                        && *n > 0
                    {
                        cfg.backlog = i32::try_from(*n).unwrap_or(cfg.backlog);
                    }
                }
                "reuse_port" => {
                    if let Arg::Bool(b) = v {
                        cfg.reuse_port = *b;
                    }
                }
                "max_connections" => {
                    if let Arg::Int(n) = v
                        && *n > 0
                    {
                        cfg.max_connections = usize::try_from(*n).unwrap_or(cfg.max_connections);
                    }
                }
                "max_in_flight" => {
                    if let Arg::Int(n) = v
                        && *n > 0
                    {
                        cfg.max_in_flight = usize::try_from(*n).unwrap_or(cfg.max_in_flight);
                    }
                }
                "max_header_bytes" => {
                    if let Arg::Int(n) = v
                        && *n > 0
                    {
                        cfg.max_header_bytes = usize::try_from(*n).unwrap_or(cfg.max_header_bytes);
                    }
                }
                "max_body_bytes" => {
                    if let Arg::Int(n) = v
                        && *n >= 0
                    {
                        cfg.max_body_bytes = usize::try_from(*n).unwrap_or(cfg.max_body_bytes);
                    }
                }
                "stream_bodies" => {
                    if let Arg::Bool(b) = v {
                        cfg.stream_bodies = *b;
                    }
                }
                "write_high_water" => {
                    if let Arg::Int(n) = v
                        && *n > 0
                    {
                        cfg.write_high_water = usize::try_from(*n).unwrap_or(cfg.write_high_water);
                    }
                }
                "write_low_water" => {
                    if let Arg::Int(n) = v
                        && *n >= 0
                    {
                        cfg.write_low_water = usize::try_from(*n).unwrap_or(cfg.write_low_water);
                    }
                }
                "max_ws_message_bytes" => {
                    if let Arg::Int(n) = v
                        && *n > 0
                    {
                        cfg.max_ws_message_bytes =
                            usize::try_from(*n).unwrap_or(cfg.max_ws_message_bytes);
                    }
                }
                "handshake_timeout_ms" => set_duration_ms(&mut cfg.handshake_timeout, v),
                "header_timeout_ms" => set_duration_ms(&mut cfg.header_timeout, v),
                "body_timeout_ms" => set_duration_ms(&mut cfg.body_timeout, v),
                "idle_timeout_ms" => set_duration_ms(&mut cfg.idle_timeout, v),
                "write_stall_timeout_ms" => set_duration_ms(&mut cfg.write_stall_timeout, v),
                "cert" => {
                    let Arg::Str(s) = v else {
                        return Err(LeafError::invalid_argument(ROUTE, "cert must be textus"));
                    };
                    cert = Some(s.as_str());
                }
                "key" => {
                    let Arg::Str(s) = v else {
                        return Err(LeafError::invalid_argument(ROUTE, "key must be textus"));
                    };
                    key = Some(s.as_str());
                }
                "ca" => {
                    let Arg::Str(s) = v else {
                        return Err(LeafError::invalid_argument(ROUTE, "ca must be textus"));
                    };
                    ca = Some(s.as_str());
                }
                _ => {}
            }
        }
        if cfg.write_low_water > cfg.write_high_water {
            cfg.write_low_water = cfg.write_high_water / 2;
        }
        match (cert, key) {
            (Some(c), Some(k)) => {
                let tls = build_http_server_tls(c, k, ca)
                    .map_err(|err| LeafError::invalid_argument(ROUTE, format!("tls: {err}")))?;
                cfg.tls = Some(tls);
            }
            (Some(_), None) | (None, Some(_)) => {
                return Err(LeafError::invalid_argument(
                    ROUTE,
                    "both cert and key are required for TLS",
                ));
            }
            (None, None) => {}
        }
        Ok(cfg)
    }

    fn set_duration_ms(slot: &mut Duration, arg: &Arg) {
        if let Arg::Int(ms) = arg
            && *ms > 0
        {
            *slot = Duration::from_millis(u64::try_from(*ms).unwrap_or(60_000));
        }
    }

    fn server_bind(args: &[Arg]) -> Result<Reply, LeafError> {
        let cfg = parse_config(args)?;
        bind_server(&cfg).map(Reply::Int)
    }

    fn server_next_events(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_next_events";
        let id = expect_int(ROUTE, args, 0, "listener_id")?;
        let timeout_ms = match args.get(1) {
            Some(Arg::Int(ms)) if *ms > 0 => u64::try_from(*ms).unwrap_or(0),
            _ => 0,
        };
        let max_events = match args.get(2) {
            Some(Arg::Int(n)) if *n > 0 => usize::try_from(*n).unwrap_or(64),
            _ => 64,
        };
        let events = next_events(id, timeout_ms, max_events)?;
        Ok(Reply::List(
            events
                .into_iter()
                .map(super::super::server_events::ServerEvent::into_reply)
                .collect(),
        ))
    }

    fn server_reply(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_reply";
        let req_id = expect_str(ROUTE, args, 0, "req_id")?;
        let status_i64 = expect_int(ROUTE, args, 1, "status")?;
        let status = u16::try_from(status_i64)
            .ok()
            .filter(|c| (100..=599).contains(c))
            .ok_or_else(|| LeafError::invalid_argument(ROUTE, "invalid response status"))?;
        let headers = crate::http::optional_headers(args, 2)?;
        let body = data_from_arg(args.get(3), ROUTE)?;
        let queued = send_request_cmd(req_id, ROUTE, |target, result| ShardCmd::Reply {
            req_id: req_id.to_owned(),
            conn_key: target.conn_key,
            status,
            headers,
            body,
            result,
        })?;
        Ok(Reply::Bool(queued))
    }

    fn server_open_stream(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_open_stream";
        let req_id = expect_str(ROUTE, args, 0, "req_id")?;
        let status_i64 = expect_int(ROUTE, args, 1, "status")?;
        let status = u16::try_from(status_i64)
            .ok()
            .filter(|c| (100..=599).contains(c))
            .ok_or_else(|| LeafError::invalid_argument(ROUTE, "invalid response status"))?;
        let headers = crate::http::optional_headers(args, 2)?;
        let target = lookup_request_target(req_id)
            .ok_or_else(|| LeafError::closed(ROUTE, "request closed"))?;
        let writer_id = alloc_writer_id(target);
        let res = send_request_cmd(req_id, ROUTE, |t, result| ShardCmd::OpenStream {
            req_id: req_id.to_owned(),
            conn_key: t.conn_key,
            status,
            headers,
            writer_id,
            result,
        });
        if let Err(err) = res {
            remove_writer_id(writer_id);
            return Err(err);
        }
        Ok(Reply::Int(writer_id))
    }

    fn server_push_chunk(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_push_chunk";
        let writer_id = expect_int(ROUTE, args, 0, "writer_id")?;
        let data = data_from_arg(args.get(1), ROUTE)?;
        let shed = matches!(args.get(2), Some(Arg::Bool(true)));
        let queued = send_writer_cmd(writer_id, ROUTE, |target, result| ShardCmd::PushChunk {
            writer_id,
            conn_key: target.conn_key,
            data,
            shed,
            result,
        })?;
        Ok(Reply::Bool(queued))
    }

    fn server_finish_writer(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_finish_writer";
        let writer_id = expect_int(ROUTE, args, 0, "writer_id")?;
        let keep_alive = matches!(args.get(1), Some(Arg::Bool(true)));
        send_writer_cmd(writer_id, ROUTE, |target, result| ShardCmd::FinishWriter {
            writer_id,
            conn_key: target.conn_key,
            keep_alive,
            result,
        })?;
        Ok(Reply::Unit)
    }

    fn server_upgrade_ws(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_upgrade_ws";
        let req_id = expect_str(ROUTE, args, 0, "req_id")?;
        let target = lookup_request_target(req_id)
            .ok_or_else(|| LeafError::closed(ROUTE, "request closed"))?;
        let ws_id = alloc_ws_id(target);
        let res = send_request_cmd(req_id, ROUTE, |t, result| ShardCmd::UpgradeWs {
            req_id: req_id.to_owned(),
            conn_key: t.conn_key,
            ws_id,
            result,
        });
        if let Err(err) = res {
            remove_ws_id(ws_id);
            return Err(err);
        }
        Ok(Reply::Int(ws_id))
    }

    fn server_ws_send(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_ws_send";
        let ws_id = expect_int(ROUTE, args, 0, "ws_id")?;
        let is_binary = match args.get(1) {
            Some(Arg::Bool(b)) => *b,
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    ROUTE,
                    "is_binary must be bivalens",
                ));
            }
            None => {
                return Err(LeafError::invalid_argument(ROUTE, "missing is_binary"));
            }
        };
        let data = data_from_arg(args.get(2), ROUTE)?;
        let shed = matches!(args.get(3), Some(Arg::Bool(true)));
        let queued = send_ws_cmd(ws_id, ROUTE, |target, result| ShardCmd::WsSend {
            ws_id,
            conn_key: target.conn_key,
            is_binary,
            data,
            shed,
            result,
        })?;
        Ok(Reply::Bool(queued))
    }

    fn server_ws_close(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_ws_close";
        let ws_id = expect_int(ROUTE, args, 0, "ws_id")?;
        let code = match args.get(1) {
            Some(Arg::Int(c)) => Some(
                u16::try_from(*c)
                    .map_err(|_| LeafError::invalid_argument(ROUTE, "invalid close code"))?,
            ),
            None | Some(Arg::Nil) => None,
            Some(_) => {
                return Err(LeafError::invalid_argument(ROUTE, "code must be numerus"));
            }
        };
        let reason = match args.get(2) {
            Some(Arg::Str(s)) => s.clone(),
            None | Some(Arg::Nil) => String::new(),
            Some(_) => {
                return Err(LeafError::invalid_argument(ROUTE, "reason must be textus"));
            }
        };
        drop(send_ws_cmd(ws_id, ROUTE, |target, result| {
            ShardCmd::WsClose {
                ws_id,
                conn_key: target.conn_key,
                code,
                reason,
                result,
            }
        }));
        Ok(Reply::Unit)
    }

    fn server_body_credit(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_body_credit";
        let req_id = expect_str(ROUTE, args, 0, "req_id")?;
        let bytes_i64 = expect_int(ROUTE, args, 1, "bytes")?;
        if bytes_i64 <= 0 {
            return Ok(Reply::Unit);
        }
        let bytes = usize::try_from(bytes_i64).unwrap_or(usize::MAX);
        send_request_cmd(req_id, ROUTE, |target, result| ShardCmd::BodyCredit {
            req_id: req_id.to_owned(),
            conn_key: target.conn_key,
            bytes,
            result,
        })?;
        Ok(Reply::Unit)
    }

    fn server_stats_route(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:server_stats";
        let id = expect_int(ROUTE, args, 0, "listener_id")?;
        server_stats(id)
    }
}

#[cfg(unix)]
pub(crate) fn serve(route: &str, args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    unix_routes::serve(route, args)
}

#[cfg(not(unix))]
pub(crate) fn serve(route: &str, _args: &[Arg]) -> Option<Result<Reply, LeafError>> {
    let static_route = SERVER_ROUTES.iter().copied().find(|r| *r == route)?;
    Some(Err(LeafError::unavailable(
        static_route,
        "HTTP server reactor requires a Unix host",
    )))
}
