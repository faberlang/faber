//! Non-blocking read/write stepping and HTTP/1.1 request-head dispatch for one shard.

#[cfg(unix)]
use super::parser::{BodyMode, HttpBodyDecoder, HttpParserConfig, ParsedRequestHead};
#[cfg(unix)]
use super::server_shard_decode::{step_body_decode, step_ws_decode};
#[cfg(unix)]
pub(crate) use super::server_transport::{
    Conn, ConnState, ConnTransport, RequestMeta, ShardEnv, StepOutcome, active_ids,
    cancel_conn_timers, decrement_state_stat,
};
#[cfg(unix)]
use super::server_transport::{alloc_req_id, sync_write_interest};
#[cfg(unix)]
use super::server_types::{
    IO_QUANTUM_BYTES, RouteTarget, ServerEvent, ServerStats, add_bytes, dec_stat,
    headers_to_strings,
};
#[cfg(unix)]
use super::slab::{IDLE_SHRINK_THRESHOLD, TimerKind, shrink_idle_buf};
#[cfg(unix)]
use std::io;
#[cfg(unix)]
use std::sync::atomic::Ordering;
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
const MAX_INFLIGHT_BUFFER: usize = 64 * 1024;

#[cfg(unix)]
pub(crate) fn flush_conn(conn: &mut Conn, env: &mut ShardEnv<'_>) -> StepOutcome {
    let was_backpressured = conn.flags.backpressured();
    match conn
        .transport
        .write_from(&mut conn.write_buf, IO_QUANTUM_BYTES)
    {
        Ok((written, _want_write)) => {
            add_bytes(&env.stats.bytes_out, written);
            if written > 0 && conn.flags.write_timer_armed() && !conn.write_buf.is_empty() {
                env.timers.schedule(
                    conn.key.pack_token(),
                    TimerKind::Write,
                    Instant::now() + env.config.write_stall_timeout,
                );
            }
            if was_backpressured && conn.write_buf.len() <= env.config.write_low_water {
                conn.flags.set_backpressured(false);
                if !matches!(conn.state, ConnState::DrainingClose { .. }) {
                    let (_, writer, ws_id) = active_ids(&conn.state);
                    env.events.push(ServerEvent::Writable {
                        connection: conn.id,
                        writer,
                        ws_id,
                    });
                }
            }
            if matches!(conn.state, ConnState::DrainingClose { .. })
                && conn.write_buf.is_empty()
                && !conn.transport.wants_write()
            {
                let reason = match conn.state {
                    ConnState::DrainingClose { reason } => reason,
                    _ => "closed",
                };
                return StepOutcome::Close(reason, false);
            }
            sync_write_interest(conn, env);
            if !conn.write_buf.is_empty() && written == IO_QUANTUM_BYTES {
                StepOutcome::YieldFair
            } else {
                StepOutcome::Continue
            }
        }
        Err(err) => {
            let is_reset = matches!(
                err.kind(),
                io::ErrorKind::ConnectionReset
                    | io::ErrorKind::BrokenPipe
                    | io::ErrorKind::ConnectionAborted
            );
            StepOutcome::Close(if is_reset { "reset" } else { "write_error" }, is_reset)
        }
    }
}

#[cfg(unix)]
pub(crate) fn enter_idle_keep_alive(conn: &mut Conn, env: &mut ShardEnv<'_>) {
    let token = conn.key.pack_token();
    env.timers.cancel(token, TimerKind::ReadBody);
    env.timers.cancel(token, TimerKind::ReadHeader);
    conn.parser.reset();
    if conn.flags.read_paused() {
        drop(env.reactor.add_read(conn.transport.fd(), token));
        conn.flags.set_read_paused(false);
    }
    if conn.read_buf.is_empty() {
        conn.read_buf.shrink_to_fit();
    }
    conn.write_buf.shrink_if_idle(0);
    decrement_state_stat(&conn.state, env.stats);
    conn.state = ConnState::IdleKeepAlive;
    env.stats.idle_conns.fetch_add(1, Ordering::Relaxed);
    env.timers.schedule(
        token,
        TimerKind::Idle,
        Instant::now() + env.config.idle_timeout,
    );
}

#[cfg(unix)]
pub(crate) fn enter_draining_close(
    conn: &mut Conn,
    env: &mut ShardEnv<'_>,
    reason: &'static str,
) -> StepOutcome {
    let token = conn.key.pack_token();
    let (req_id, writer_id, ws_id) = active_ids(&conn.state);
    if !req_id.is_empty() {
        env.cleanup.remove_request(&req_id);
    }
    if writer_id != 0 {
        env.cleanup.remove_writer(writer_id);
    }
    if ws_id != 0 {
        env.cleanup.remove_ws(ws_id);
    }
    decrement_state_stat(&conn.state, env.stats);
    conn.state = ConnState::DrainingClose { reason };
    for kind in [
        TimerKind::Handshake,
        TimerKind::ReadHeader,
        TimerKind::ReadBody,
        TimerKind::Idle,
    ] {
        env.timers.cancel(token, kind);
    }
    env.timers.schedule(
        token,
        TimerKind::Close,
        Instant::now() + env.config.write_stall_timeout.min(Duration::from_secs(5)),
    );
    if conn.write_buf.is_empty() && !conn.transport.wants_write() {
        return StepOutcome::Close(reason, false);
    }
    sync_write_interest(conn, env);
    StepOutcome::Continue
}

#[cfg(unix)]
pub(crate) fn drive_read_step(conn: &mut Conn, env: &mut ShardEnv<'_>) -> StepOutcome {
    if conn.flags.read_paused() {
        return StepOutcome::Continue;
    }
    let read_cap = match &conn.state {
        ConnState::ReadingBody {
            streaming: true,
            credit,
            ..
        } => (*credit).min(IO_QUANTUM_BYTES),
        ConnState::InFlight { .. } | ConnState::StreamingResponse { .. } => {
            MAX_INFLIGHT_BUFFER.saturating_sub(conn.read_buf.len())
        }
        ConnState::DrainingClose { .. } => return StepOutcome::Continue,
        _ => IO_QUANTUM_BYTES,
    };

    let (n, eof, _want_write) = if read_cap == 0 {
        (0, false, conn.transport.wants_write())
    } else {
        match conn
            .transport
            .read_into(&mut conn.read_buf, env.scratch, read_cap)
        {
            Ok(res) => res,
            Err(err) => {
                let is_reset = matches!(
                    err.kind(),
                    io::ErrorKind::ConnectionReset
                        | io::ErrorKind::BrokenPipe
                        | io::ErrorKind::ConnectionAborted
                );
                return StepOutcome::Close(if is_reset { "reset" } else { "read_error" }, is_reset);
            }
        }
    };
    add_bytes(&env.stats.bytes_in, n);

    if matches!(conn.state, ConnState::TlsHandshake) {
        sync_write_interest(conn, env);
        if conn.transport.is_handshaking() {
            return if eof {
                StepOutcome::Close("eof", true)
            } else {
                StepOutcome::Continue
            };
        }
        let token = conn.key.pack_token();
        env.timers.cancel(token, TimerKind::Handshake);
        conn.state = ConnState::ReadingHead;
        env.timers.schedule(
            token,
            TimerKind::ReadHeader,
            Instant::now() + env.config.header_timeout,
        );
    }

    if n > 0 && matches!(conn.state, ConnState::IdleKeepAlive) {
        let token = conn.key.pack_token();
        dec_stat(&env.stats.idle_conns);
        env.timers.cancel(token, TimerKind::Idle);
        conn.state = ConnState::ReadingHead;
        env.timers.schedule(
            token,
            TimerKind::ReadHeader,
            Instant::now() + env.config.header_timeout,
        );
    }

    let step = process_buffered(conn, env);
    if !matches!(step, StepOutcome::Continue) {
        return step;
    }

    if eof {
        let is_reset = matches!(
            conn.state,
            ConnState::InFlight { .. }
                | ConnState::StreamingResponse { .. }
                | ConnState::WebSocket { .. }
                | ConnState::ReadingBody { .. }
        );
        return StepOutcome::Close("eof", is_reset);
    }

    sync_write_interest(conn, env);
    if n == IO_QUANTUM_BYTES && !conn.flags.read_paused() {
        StepOutcome::YieldFair
    } else {
        StepOutcome::Continue
    }
}

#[cfg(unix)]
pub(crate) fn process_buffered(conn: &mut Conn, env: &mut ShardEnv<'_>) -> StepOutcome {
    loop {
        match &mut conn.state {
            ConnState::ReadingHead => {
                if conn.read_buf.is_empty() {
                    return StepOutcome::Continue;
                }
                match conn.parser.parse_request(&conn.read_buf) {
                    Ok(Some((head, end))) => {
                        conn.read_buf.drain(..end);
                        shrink_idle_buf(&mut conn.read_buf, IDLE_SHRINK_THRESHOLD);
                        match on_request_head(conn, env, head) {
                            StepOutcome::Continue => {}
                            other => return other,
                        }
                    }
                    Ok(None) => return StepOutcome::Continue,
                    Err(_) => return StepOutcome::Close("bad_request", false),
                }
            }
            ConnState::ReadingBody { .. } => {
                let res = step_body_decode(conn, env);
                if !matches!(res, StepOutcome::Continue) {
                    return res;
                }
                if matches!(conn.state, ConnState::ReadingBody { .. }) {
                    return StepOutcome::Continue;
                }
            }
            ConnState::WebSocket { .. } => return step_ws_decode(conn, env),
            ConnState::IdleKeepAlive => {
                if conn.read_buf.is_empty() {
                    return StepOutcome::Continue;
                }
                let token = conn.key.pack_token();
                dec_stat(&env.stats.idle_conns);
                env.timers.cancel(token, TimerKind::Idle);
                conn.state = ConnState::ReadingHead;
                env.timers.schedule(
                    token,
                    TimerKind::ReadHeader,
                    Instant::now() + env.config.header_timeout,
                );
            }
            ConnState::TlsHandshake
            | ConnState::InFlight { .. }
            | ConnState::StreamingResponse { .. }
            | ConnState::DrainingClose { .. } => return StepOutcome::Continue,
        }
    }
}

#[cfg(unix)]
pub(crate) fn mark_backpressure(conn: &mut Conn, high_water: usize, stats: &ServerStats) -> bool {
    if conn.write_buf.len() >= high_water {
        if !conn.flags.backpressured() {
            conn.flags.set_backpressured(true);
            stats.backpressure_events.fetch_add(1, Ordering::Relaxed);
        }
        false
    } else {
        true
    }
}

#[cfg(unix)]
fn on_request_head(
    conn: &mut Conn,
    env: &mut ShardEnv<'_>,
    head: ParsedRequestHead,
) -> StepOutcome {
    let token = conn.key.pack_token();
    env.timers.cancel(token, TimerKind::ReadHeader);
    let req_id = alloc_req_id(env.next_request);
    let headers = headers_to_strings(&head.headers);
    let content_length = match head.body_mode {
        BodyMode::None => 0,
        BodyMode::ContentLength(len) => i64::try_from(len).unwrap_or(-1),
        BodyMode::Chunked | BodyMode::UntilEof => -1,
    };
    let meta = RequestMeta {
        id: req_id.clone(),
        headers: headers.clone(),
        http10: head.version == 0,
        head_request: head.method == "HEAD",
        keep_alive: head.keep_alive,
    };
    env.stats.total_requests.fetch_add(1, Ordering::Relaxed);
    let target = RouteTarget {
        listener_id: env.listener_id,
        shard_idx: env.shard_idx,
        conn_key: conn.key,
    };
    let streaming = env.config.stream_bodies;
    if streaming {
        env.cleanup.register_request(req_id.clone(), target);
        env.stats.in_flight_reqs.fetch_add(1, Ordering::Relaxed);
        env.events.push(ServerEvent::RequestHead {
            id: req_id.clone(),
            connection: conn.id,
            method: head.method.clone(),
            path: head.target.clone(),
            headers: headers.clone(),
            content_length,
        });
    }
    if head.body_mode == BodyMode::None {
        if streaming {
            env.events.push(ServerEvent::RequestEnd {
                id: req_id,
                connection: conn.id,
            });
        } else {
            env.cleanup.register_request(req_id.clone(), target);
            env.stats.in_flight_reqs.fetch_add(1, Ordering::Relaxed);
            env.events.push(ServerEvent::Request {
                id: req_id,
                connection: conn.id,
                method: head.method,
                path: head.target,
                headers,
                body: Vec::new(),
            });
        }
        conn.state = ConnState::InFlight { meta };
        return StepOutcome::Continue;
    }
    let decoder = HttpBodyDecoder::new(
        head.body_mode,
        HttpParserConfig {
            max_header_bytes: env.config.max_header_bytes,
            max_body_bytes: env.config.max_body_bytes,
        },
    );
    conn.state = ConnState::ReadingBody {
        meta,
        method: head.method,
        path: head.target,
        decoder,
        streaming,
        body_buf: Vec::new(),
        credit: if streaming {
            env.config.write_high_water.max(1)
        } else {
            usize::MAX
        },
    };
    env.timers.schedule(
        token,
        TimerKind::ReadBody,
        Instant::now() + env.config.body_timeout,
    );
    StepOutcome::Continue
}
