//! Request-body and RFC 6455 WebSocket incremental decoding steps for one shard.

#[cfg(unix)]
use super::parser::BodyStep;
#[cfg(unix)]
use super::server_shard_io::{enter_draining_close, flush_conn};
#[cfg(unix)]
use super::server_transport::{Conn, ConnState, ShardEnv, StepOutcome};
#[cfg(unix)]
use super::server_types::{RouteTarget, ServerEvent};
#[cfg(unix)]
use super::slab::{IDLE_SHRINK_THRESHOLD, TimerKind, shrink_idle_buf};
#[cfg(unix)]
use super::ws_codec::{Role, WsMessage, encode_close, encode_pong};
#[cfg(unix)]
use std::sync::atomic::Ordering;
#[cfg(unix)]
use std::time::Instant;

#[cfg(unix)]
pub(super) fn step_body_decode(conn: &mut Conn, env: &mut ShardEnv<'_>) -> StepOutcome {
    let token = conn.key.pack_token();
    let ConnState::ReadingBody {
        meta,
        decoder,
        streaming,
        body_buf,
        credit,
        ..
    } = &mut conn.state
    else {
        return StepOutcome::Continue;
    };
    let mut offset = 0usize;
    let mut finished = false;
    let mut pause_read = false;
    loop {
        let limit = if *streaming {
            conn.read_buf.len().min(offset.saturating_add(*credit))
        } else {
            conn.read_buf.len()
        };
        let slice = &conn.read_buf[..limit];
        match decoder.feed_body(slice, &mut offset) {
            Ok(BodyStep::Chunk(chunk)) => {
                if *streaming {
                    let take = chunk.len();
                    *credit = credit.saturating_sub(take);
                    env.events.push(ServerEvent::RequestChunk {
                        id: meta.id.clone(),
                        connection: conn.id,
                        data: chunk,
                    });
                    if *credit == 0 {
                        // Probe once with an empty slice so exact-fit Content-Length completes immediately.
                        let mut probe = offset;
                        if matches!(
                            decoder.feed_body(&conn.read_buf[..offset], &mut probe),
                            Ok(BodyStep::Done { .. })
                        ) {
                            offset = probe;
                            finished = true;
                        } else {
                            pause_read = true;
                        }
                        break;
                    }
                } else {
                    body_buf.extend_from_slice(&chunk);
                }
            }
            Ok(BodyStep::Done { leftover_offset }) => {
                offset = leftover_offset;
                finished = true;
                break;
            }
            Ok(BodyStep::NeedMore) => {
                if *streaming && *credit == 0 {
                    pause_read = true;
                }
                break;
            }
            Err(_) => return StepOutcome::Close("bad_body", false),
        }
    }
    if offset > 0 {
        conn.read_buf.drain(..offset);
        shrink_idle_buf(&mut conn.read_buf, IDLE_SHRINK_THRESHOLD);
        env.timers.schedule(
            token,
            TimerKind::ReadBody,
            Instant::now() + env.config.body_timeout,
        );
    }
    if pause_read && !finished && !conn.flags.read_paused() {
        env.reactor.del_read(conn.transport.fd());
        conn.flags.set_read_paused(true);
    }
    if !finished {
        return StepOutcome::Continue;
    }
    env.timers.cancel(token, TimerKind::ReadBody);
    if conn.flags.read_paused() {
        drop(env.reactor.add_read(conn.transport.fd(), token));
        conn.flags.set_read_paused(false);
    }
    let old = std::mem::replace(&mut conn.state, ConnState::ReadingHead);
    let ConnState::ReadingBody {
        meta,
        method,
        path,
        streaming,
        body_buf,
        ..
    } = old
    else {
        return StepOutcome::Continue;
    };
    if streaming {
        env.events.push(ServerEvent::RequestEnd {
            id: meta.id.clone(),
            connection: conn.id,
        });
    } else {
        let target = RouteTarget {
            listener_id: env.listener_id,
            shard_idx: env.shard_idx,
            conn_key: conn.key,
        };
        env.cleanup.register_request(meta.id.clone(), target);
        env.stats.in_flight_reqs.fetch_add(1, Ordering::Relaxed);
        env.events.push(ServerEvent::Request {
            id: meta.id.clone(),
            connection: conn.id,
            method,
            path,
            headers: meta.headers.clone(),
            body: body_buf,
        });
    }
    conn.state = ConnState::InFlight { meta };
    StepOutcome::Continue
}

#[cfg(unix)]
pub(super) fn step_ws_decode(conn: &mut Conn, env: &mut ShardEnv<'_>) -> StepOutcome {
    let mut offset = 0usize;
    let mut send_close_frame: Option<Option<u16>> = None;
    let mut flush_pong = false;
    let ConnState::WebSocket {
        ws_id,
        decoder,
        close_sent,
    } = &mut conn.state
    else {
        return StepOutcome::Continue;
    };
    while offset < conn.read_buf.len() {
        match decoder.feed(&conn.read_buf, &mut offset) {
            Ok(Some(WsMessage::Text(text))) => {
                env.stats.total_ws_messages.fetch_add(1, Ordering::Relaxed);
                env.events.push(ServerEvent::WsText {
                    connection: conn.id,
                    ws_id: *ws_id,
                    text,
                });
            }
            Ok(Some(WsMessage::Binary(data))) => {
                env.stats.total_ws_messages.fetch_add(1, Ordering::Relaxed);
                env.events.push(ServerEvent::WsBytes {
                    connection: conn.id,
                    ws_id: *ws_id,
                    data,
                });
            }
            Ok(Some(WsMessage::Ping(payload))) => {
                if encode_pong(conn.write_buf.back_mut(), Role::Server, &payload).is_ok() {
                    flush_pong = true;
                }
            }
            Ok(Some(WsMessage::Pong(_))) => {}
            Ok(Some(WsMessage::Close { code, reason })) => {
                env.events.push(ServerEvent::WsClose {
                    connection: conn.id,
                    ws_id: *ws_id,
                    code: i64::from(code.unwrap_or(1005)),
                    reason,
                });
                if !*close_sent {
                    *close_sent = true;
                    send_close_frame = Some(code);
                }
                break;
            }
            Ok(None) => break,
            Err(_) => return StepOutcome::Close("ws_protocol_error", false),
        }
    }
    if offset > 0 {
        conn.read_buf.drain(..offset);
        shrink_idle_buf(&mut conn.read_buf, IDLE_SHRINK_THRESHOLD);
    }
    if flush_pong {
        let step = flush_conn(conn, env);
        if !matches!(step, StepOutcome::Continue | StepOutcome::YieldFair) {
            return step;
        }
    }
    if let Some(code) = send_close_frame {
        drop(encode_close(
            conn.write_buf.back_mut(),
            Role::Server,
            code,
            "",
        ));
        let _flushed = flush_conn(conn, env);
        return enter_draining_close(conn, env, "ws_close");
    }
    StepOutcome::Continue
}
