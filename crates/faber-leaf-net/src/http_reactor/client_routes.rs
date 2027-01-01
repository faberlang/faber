//! Leaf route handlers backing the 12 `http:client_*` non-blocking HTTP/1.1 +
//! WebSocket client reactor routes.

#[cfg(test)]
#[path = "client_test.rs"]
mod tests;

#[cfg(not(unix))]
use crate::error::LeafError;
#[cfg(not(unix))]
use crate::value::{Arg, Reply};

#[cfg(unix)]
mod unix_routes {
    use super::super::client_args::{
        bytes_or_str, event_to_reply, expect_int, expect_str, optional_bool, optional_timeout_ms,
        parse_headers_arg, parse_pool_config,
    };
    use super::super::client_io::validate_streaming_request_headers;
    use super::super::client_pool::{ClientPool, next_client_id};
    use super::super::client_types::{ClientCmd, ClientPoolConfig, parse_client_url};
    use crate::error::LeafError;
    use crate::readiness::{
        RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
    };
    use crate::value::{Arg, Reply};
    use std::collections::HashMap;
    use std::sync::atomic::{AtomicI64, Ordering};
    use std::sync::{Arc, Mutex, mpsc};

    static NEXT_POOL_ID: AtomicI64 = AtomicI64::new(1);
    static POOLS: Mutex<Option<HashMap<i64, Arc<ClientPool>>>> = Mutex::new(None);

    fn with_pools<T>(f: impl FnOnce(&mut HashMap<i64, Arc<ClientPool>>) -> T) -> T {
        let mut guard = match POOLS.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };
        f(guard.get_or_insert_with(HashMap::new))
    }

    fn get_pool(route: &'static str, pool_id: i64) -> Result<Arc<ClientPool>, LeafError> {
        with_pools(|map| {
            map.get(&pool_id)
                .cloned()
                .ok_or_else(|| LeafError::closed(route, format!("unknown client pool {pool_id}")))
        })
    }

    /// Close and drop all active client reactor pools (called from `http::reset_handles`).
    pub(crate) fn reset_client_pools() {
        let pools = with_pools(std::mem::take);
        for (_, pool) in pools {
            pool.close();
        }
    }

    /// Subscribe to readiness notifications for `pool_id`'s event queue.
    pub(crate) fn subscribe_pool_readiness(
        pool_id: i64,
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> RegisterStatus {
        let Some(pool) = with_pools(|map| map.get(&pool_id).cloned()) else {
            return RegisterStatus::Closed;
        };
        pool.subscribe_readiness(mode, target)
    }

    /// Re-arm a persistent readiness subscription for `pool_id`'s event queue.
    pub(crate) fn rearm_pool_readiness(pool_id: i64, lease: SubscriptionLease) -> RearmStatus {
        let Some(pool) = with_pools(|map| map.get(&pool_id).cloned()) else {
            return RearmStatus::Closed;
        };
        pool.rearm_readiness(lease)
    }

    /// Cancel a readiness subscription for `pool_id`'s event queue.
    pub(crate) fn cancel_pool_readiness(pool_id: i64, lease: SubscriptionLease) -> bool {
        let Some(pool) = with_pools(|map| map.get(&pool_id).cloned()) else {
            return false;
        };
        pool.cancel_readiness(lease)
    }

    /// `http:client_open_pool([config_map?]) -> Int`
    pub(crate) fn open_pool(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_open_pool";
        let config = match args.first() {
            None | Some(Arg::Nil) => ClientPoolConfig::default(),
            Some(Arg::Map(entries)) => parse_pool_config(ROUTE, entries)?,
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    ROUTE,
                    "config must be a map or nil",
                ));
            }
        };
        let pool = ClientPool::open(config)
            .map_err(|err| LeafError::from_io(ROUTE, "client_pool", &err))?;
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        with_pools(|map| {
            map.insert(pool_id, Arc::new(pool));
        });
        Ok(Reply::Int(pool_id))
    }

    /// `http:client_close_pool([pool_id]) -> Unit`
    pub(crate) fn close_pool(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_close_pool";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let removed = with_pools(|map| map.remove(&pool_id));
        if let Some(pool) = removed {
            pool.close();
        }
        Ok(Reply::Unit)
    }

    /// `http:client_start([pool_id, method, url, headers?, body?, stream_response?, timeout_ms?]) -> Int`
    pub(crate) fn start(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_start";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let method = expect_str(ROUTE, args, 1, "method")?.to_owned();
        let url_str = expect_str(ROUTE, args, 2, "url")?;
        let url = parse_client_url(ROUTE, url_str, false)?;
        let headers = parse_headers_arg(ROUTE, args.get(3))?;
        let body = match args.get(4) {
            Some(arg) => bytes_or_str(ROUTE, arg, "body")?,
            None => Vec::new(),
        };
        let stream_response = optional_bool(ROUTE, args.get(5), "stream_response")?;
        let timeout_ms = optional_timeout_ms(ROUTE, args.get(6))?;
        let pool = get_pool(ROUTE, pool_id)?;
        let req_id = next_client_id();
        if !pool.send_cmd(ClientCmd::StartHttp {
            req_id,
            url,
            method,
            headers,
            body,
            streaming_req: false,
            stream_response,
            timeout_ms,
        }) {
            return Err(LeafError::closed(ROUTE, "client pool is closed"));
        }
        Ok(Reply::Int(req_id))
    }

    /// `http:client_start_stream([pool_id, method, url, headers?, stream_response?, timeout_ms?]) -> Int`
    pub(crate) fn start_stream(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_start_stream";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let method = expect_str(ROUTE, args, 1, "method")?.to_owned();
        let url_str = expect_str(ROUTE, args, 2, "url")?;
        let url = parse_client_url(ROUTE, url_str, false)?;
        let headers = parse_headers_arg(ROUTE, args.get(3))?;
        validate_streaming_request_headers(&headers)
            .map_err(|err| LeafError::invalid_argument(ROUTE, err.to_string()))?;
        let stream_response = optional_bool(ROUTE, args.get(4), "stream_response")?;
        let timeout_ms = optional_timeout_ms(ROUTE, args.get(5))?;
        let pool = get_pool(ROUTE, pool_id)?;
        let req_id = next_client_id();
        if !pool.send_cmd(ClientCmd::StartHttp {
            req_id,
            url,
            method,
            headers,
            body: Vec::new(),
            streaming_req: true,
            stream_response,
            timeout_ms,
        }) {
            return Err(LeafError::closed(ROUTE, "client pool is closed"));
        }
        Ok(Reply::Int(req_id))
    }

    /// `http:client_send_body([pool_id, req_id, data]) -> Bool`
    pub(crate) fn send_body(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_send_body";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let req_id = expect_int(ROUTE, args, 1, "req_id")?;
        let data = match args.get(2) {
            Some(arg) => bytes_or_str(ROUTE, arg, "data")?,
            None => Vec::new(),
        };
        let pool = get_pool(ROUTE, pool_id)?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if !pool.send_cmd(ClientCmd::SendBody {
            req_id,
            data,
            reply_tx,
        }) {
            return Ok(Reply::Bool(false));
        }
        Ok(Reply::Bool(reply_rx.recv().unwrap_or(false)))
    }

    /// `http:client_finish_body([pool_id, req_id]) -> Unit`
    pub(crate) fn finish_body(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_finish_body";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let req_id = expect_int(ROUTE, args, 1, "req_id")?;
        let pool = get_pool(ROUTE, pool_id)?;
        pool.notify_cmd(ClientCmd::FinishBody { req_id });
        Ok(Reply::Unit)
    }

    /// `http:client_cancel([pool_id, req_id]) -> Unit`
    pub(crate) fn cancel(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_cancel";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let req_id = expect_int(ROUTE, args, 1, "req_id")?;
        let pool = get_pool(ROUTE, pool_id)?;
        pool.notify_cmd(ClientCmd::Cancel { req_id });
        Ok(Reply::Unit)
    }

    /// `http:client_ws_connect([pool_id, url, headers?, timeout_ms?]) -> Int`
    pub(crate) fn ws_connect(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_ws_connect";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let url_str = expect_str(ROUTE, args, 1, "url")?;
        let url = parse_client_url(ROUTE, url_str, true)?;
        let headers = parse_headers_arg(ROUTE, args.get(2))?;
        let timeout_ms = optional_timeout_ms(ROUTE, args.get(3))?;
        let pool = get_pool(ROUTE, pool_id)?;
        let ws_id = next_client_id();
        if !pool.send_cmd(ClientCmd::WsConnect {
            ws_id,
            url,
            headers,
            timeout_ms,
        }) {
            return Err(LeafError::closed(ROUTE, "client pool is closed"));
        }
        Ok(Reply::Int(ws_id))
    }

    /// `http:client_ws_send([pool_id, ws_id, is_binary, data, shed_on_backpressure?]) -> Bool`
    pub(crate) fn ws_send(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_ws_send";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let ws_id = expect_int(ROUTE, args, 1, "ws_id")?;
        let is_binary = match args.get(2) {
            Some(Arg::Bool(b)) => *b,
            Some(_) => {
                return Err(LeafError::invalid_argument(ROUTE, "is_binary must be bool"));
            }
            None => return Err(LeafError::invalid_argument(ROUTE, "missing is_binary")),
        };
        let data = match args.get(3) {
            Some(arg) => bytes_or_str(ROUTE, arg, "data")?,
            None => Vec::new(),
        };
        let shed_on_backpressure = optional_bool(ROUTE, args.get(4), "shed_on_backpressure")?;
        let pool = get_pool(ROUTE, pool_id)?;
        let (reply_tx, reply_rx) = mpsc::sync_channel(1);
        if !pool.send_cmd(ClientCmd::WsSend {
            ws_id,
            is_binary,
            data,
            shed_on_backpressure,
            reply_tx,
        }) {
            return Ok(Reply::Bool(false));
        }
        Ok(Reply::Bool(reply_rx.recv().unwrap_or(false)))
    }

    /// `http:client_ws_close([pool_id, ws_id, code?, reason?]) -> Unit`
    pub(crate) fn ws_close(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_ws_close";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let ws_id = expect_int(ROUTE, args, 1, "ws_id")?;
        let code =
            match args.get(2) {
                None | Some(Arg::Nil) => Some(1000),
                Some(Arg::Int(v)) => Some(u16::try_from(*v).map_err(|_| {
                    LeafError::invalid_argument(ROUTE, "close code must fit in u16")
                })?),
                Some(_) => {
                    return Err(LeafError::invalid_argument(
                        ROUTE,
                        "code must be numerus or nil",
                    ));
                }
            };
        let reason = match args.get(3) {
            None | Some(Arg::Nil) => String::new(),
            Some(Arg::Str(s)) => s.clone(),
            Some(_) => {
                return Err(LeafError::invalid_argument(
                    ROUTE,
                    "reason must be textus or nil",
                ));
            }
        };
        let pool = get_pool(ROUTE, pool_id)?;
        pool.notify_cmd(ClientCmd::WsClose {
            ws_id,
            code,
            reason,
        });
        Ok(Reply::Unit)
    }

    /// `http:client_next_events([pool_id, timeout_ms, max_events]) -> List<Map>`
    pub(crate) fn next_events(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_next_events";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let timeout_ms = expect_int(ROUTE, args, 1, "timeout_ms")?;
        let max_events = expect_int(ROUTE, args, 2, "max_events")?;
        let pool = get_pool(ROUTE, pool_id)?;
        let events = pool.next_events(timeout_ms, max_events);
        Ok(Reply::List(
            events.into_iter().map(event_to_reply).collect(),
        ))
    }

    /// `http:client_stats([pool_id]) -> Map`
    pub(crate) fn stats(args: &[Arg]) -> Result<Reply, LeafError> {
        const ROUTE: &str = "http:client_stats";
        let pool_id = expect_int(ROUTE, args, 0, "pool_id")?;
        let pool = get_pool(ROUTE, pool_id)?;
        let snap = pool.stats();
        Ok(Reply::Map(vec![
            ("active_conns".to_owned(), Reply::Int(snap.active_conns)),
            ("idle_conns".to_owned(), Reply::Int(snap.idle_conns)),
            ("in_flight_reqs".to_owned(), Reply::Int(snap.in_flight_reqs)),
            ("ws_conns".to_owned(), Reply::Int(snap.ws_conns)),
            ("pool_hits".to_owned(), Reply::Int(snap.pool_hits)),
            ("pool_misses".to_owned(), Reply::Int(snap.pool_misses)),
            ("total_requests".to_owned(), Reply::Int(snap.total_requests)),
            (
                "total_ws_messages".to_owned(),
                Reply::Int(snap.total_ws_messages),
            ),
            ("timeouts".to_owned(), Reply::Int(snap.timeouts)),
            ("errors".to_owned(), Reply::Int(snap.errors)),
            ("bytes_in".to_owned(), Reply::Int(snap.bytes_in)),
            ("bytes_out".to_owned(), Reply::Int(snap.bytes_out)),
        ]))
    }
}

#[cfg(unix)]
pub(crate) use unix_routes::{
    cancel, cancel_pool_readiness, close_pool, finish_body, next_events, open_pool,
    rearm_pool_readiness, reset_client_pools, send_body, start, start_stream, stats,
    subscribe_pool_readiness, ws_close, ws_connect, ws_send,
};

#[cfg(not(unix))]
fn unsupported(route: &'static str) -> Result<Reply, LeafError> {
    Err(LeafError::unavailable(
        route,
        "non-blocking HTTP client reactor requires Unix",
    ))
}

#[cfg(not(unix))]
pub(crate) fn subscribe_pool_readiness(
    _pool_id: i64,
    _mode: crate::readiness::SubscriptionMode,
    _target: crate::readiness::WakeTarget,
) -> crate::readiness::RegisterStatus {
    crate::readiness::RegisterStatus::Closed
}
#[cfg(not(unix))]
pub(crate) fn rearm_pool_readiness(
    _pool_id: i64,
    _lease: crate::readiness::SubscriptionLease,
) -> crate::readiness::RearmStatus {
    crate::readiness::RearmStatus::Closed
}
#[cfg(not(unix))]
pub(crate) fn cancel_pool_readiness(
    _pool_id: i64,
    _lease: crate::readiness::SubscriptionLease,
) -> bool {
    false
}
#[cfg(not(unix))]
pub(crate) fn reset_client_pools() {}
#[cfg(not(unix))]
pub(crate) fn open_pool(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_open_pool")
}
#[cfg(not(unix))]
pub(crate) fn close_pool(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_close_pool")
}
#[cfg(not(unix))]
pub(crate) fn start(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_start")
}
#[cfg(not(unix))]
pub(crate) fn start_stream(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_start_stream")
}
#[cfg(not(unix))]
pub(crate) fn send_body(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_send_body")
}
#[cfg(not(unix))]
pub(crate) fn finish_body(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_finish_body")
}
#[cfg(not(unix))]
pub(crate) fn cancel(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_cancel")
}
#[cfg(not(unix))]
pub(crate) fn ws_connect(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_ws_connect")
}
#[cfg(not(unix))]
pub(crate) fn ws_send(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_ws_send")
}
#[cfg(not(unix))]
pub(crate) fn ws_close(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_ws_close")
}
#[cfg(not(unix))]
pub(crate) fn next_events(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_next_events")
}
#[cfg(not(unix))]
pub(crate) fn stats(_args: &[Arg]) -> Result<Reply, LeafError> {
    unsupported("http:client_stats")
}
