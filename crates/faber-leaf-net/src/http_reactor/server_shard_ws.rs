//! Shard command handlers for in-place `WebSocket` connections, inbound body credit,
//! and legacy upgrade detachment.

#[cfg(unix)]
use super::server_shard::Shard;
#[cfg(unix)]
use super::server_shard_io::{
    ConnState, ShardEnv, StepOutcome, cancel_conn_timers, decrement_state_stat,
    enter_draining_close, flush_conn, mark_backpressure, process_buffered,
};
#[cfg(unix)]
use super::server_types::{DetachedUpgrade, dec_stat};
#[cfg(unix)]
use super::slab::SlabKey;
#[cfg(unix)]
use super::ws_codec::{
    Role, WsDecoder, encode_binary, encode_close, encode_text, serialize_server_upgrade_response,
    validate_server_upgrade_headers,
};
#[cfg(unix)]
use crate::error::LeafError;
#[cfg(unix)]
use std::sync::atomic::Ordering;

#[cfg(unix)]
impl Shard {
    pub(super) fn cmd_upgrade_ws(
        &mut self,
        req_id: &str,
        key: SlabKey,
        ws_id: i64,
    ) -> Result<(), LeafError> {
        let Some(conn) = self.conns.get_mut(key) else {
            return Err(LeafError::closed(
                "http:server_upgrade_ws",
                "connection closed",
            ));
        };
        let ConnState::InFlight { meta } = &conn.state else {
            return Err(LeafError::closed(
                "http:server_upgrade_ws",
                "request not active",
            ));
        };
        if meta.id != req_id {
            return Err(LeafError::closed(
                "http:server_upgrade_ws",
                "request closed",
            ));
        }
        let accept_key = validate_server_upgrade_headers(&meta.headers).map_err(|err| {
            LeafError::invalid_argument("http:server_upgrade_ws", err.to_string())
        })?;
        let prev_len = conn.write_buf.back_mut().len();
        if let Err(err) =
            serialize_server_upgrade_response(conn.write_buf.back_mut(), &accept_key, &[])
        {
            conn.write_buf.back_mut().truncate(prev_len);
            return Err(LeafError::invalid_argument(
                "http:server_upgrade_ws",
                err.to_string(),
            ));
        }
        self.cleanup.remove_request(req_id);
        dec_stat(&self.stats.in_flight_reqs);
        self.stats.ws_conns.fetch_add(1, Ordering::Relaxed);
        conn.state = ConnState::WebSocket {
            ws_id,
            decoder: WsDecoder::new(Role::Server, self.config.max_ws_message_bytes),
            close_sent: false,
        };
        let mut env = ShardEnv {
            listener_id: self.listener_id,
            shard_idx: self.worker_idx,
            config: &self.config,
            stats: &self.stats,
            cleanup: &self.cleanup,
            next_request: &self.next_request,
            reactor: &mut self.reactor,
            timers: &mut self.timers,
            events: &mut self.events,
            scratch: &mut self.scratch,
        };
        let flush = flush_conn(conn, &mut env);
        let outcome = if matches!(flush, StepOutcome::Close(..)) {
            flush
        } else if !conn.read_buf.is_empty() {
            process_buffered(conn, &mut env)
        } else {
            flush
        };
        self.apply_outcome(key, outcome);
        Ok(())
    }

    pub(super) fn cmd_ws_send(
        &mut self,
        ws_id: i64,
        key: SlabKey,
        is_binary: bool,
        data: &[u8],
        shed: bool,
    ) -> Result<bool, LeafError> {
        let Some(conn) = self.conns.get_mut(key) else {
            return Err(LeafError::closed("http:server_ws_send", "websocket closed"));
        };
        let ConnState::WebSocket { ws_id: cur, .. } = conn.state else {
            return Err(LeafError::closed("http:server_ws_send", "websocket closed"));
        };
        if cur != ws_id {
            return Err(LeafError::closed("http:server_ws_send", "websocket closed"));
        }
        if conn.write_buf.len() >= self.config.write_high_water {
            conn.flags.set_backpressured(true);
            self.stats
                .backpressure_events
                .fetch_add(1, Ordering::Relaxed);
            if shed {
                return Ok(false);
            }
        }
        if is_binary {
            encode_binary(conn.write_buf.back_mut(), Role::Server, data).map_err(|err| {
                LeafError::invalid_argument("http:server_ws_send", err.to_string())
            })?;
        } else {
            let text = std::str::from_utf8(data).map_err(|_| {
                LeafError::invalid_argument("http:server_ws_send", "invalid UTF-8 text frame")
            })?;
            encode_text(conn.write_buf.back_mut(), Role::Server, text).map_err(|err| {
                LeafError::invalid_argument("http:server_ws_send", err.to_string())
            })?;
        }
        let mut env = ShardEnv {
            listener_id: self.listener_id,
            shard_idx: self.worker_idx,
            config: &self.config,
            stats: &self.stats,
            cleanup: &self.cleanup,
            next_request: &self.next_request,
            reactor: &mut self.reactor,
            timers: &mut self.timers,
            events: &mut self.events,
            scratch: &mut self.scratch,
        };
        let outcome = flush_conn(conn, &mut env);
        let ok = mark_backpressure(conn, env.config.write_high_water, env.stats);
        self.apply_outcome(key, outcome);
        Ok(ok)
    }

    pub(super) fn cmd_ws_close(
        &mut self,
        ws_id: i64,
        key: SlabKey,
        code: Option<u16>,
        reason: &str,
    ) {
        let Some(conn) = self.conns.get_mut(key) else {
            return;
        };
        let ConnState::WebSocket {
            ws_id: cur,
            close_sent,
            ..
        } = &mut conn.state
        else {
            return;
        };
        if *cur != ws_id {
            return;
        }
        if !*close_sent {
            *close_sent = true;
            drop(encode_close(
                conn.write_buf.back_mut(),
                Role::Server,
                code,
                reason,
            ));
        }
        let mut env = ShardEnv {
            listener_id: self.listener_id,
            shard_idx: self.worker_idx,
            config: &self.config,
            stats: &self.stats,
            cleanup: &self.cleanup,
            next_request: &self.next_request,
            reactor: &mut self.reactor,
            timers: &mut self.timers,
            events: &mut self.events,
            scratch: &mut self.scratch,
        };
        let _flushed = flush_conn(conn, &mut env);
        let outcome = enter_draining_close(conn, &mut env, "ws_close");
        self.apply_outcome(key, outcome);
    }

    pub(super) fn cmd_body_credit(
        &mut self,
        req_id: &str,
        key: SlabKey,
        bytes: usize,
    ) -> Result<(), LeafError> {
        let Some(conn) = self.conns.get_mut(key) else {
            return Err(LeafError::closed(
                "http:server_body_credit",
                "connection closed",
            ));
        };
        let rearm = match &mut conn.state {
            ConnState::ReadingBody {
                meta,
                streaming: true,
                credit,
                ..
            } if meta.id == req_id => {
                *credit = credit.saturating_add(bytes);
                let should_rearm = conn.flags.read_paused() && *credit > 0;
                if should_rearm {
                    drop(self.reactor.add_read(conn.transport.fd(), key.pack_token()));
                    conn.flags.set_read_paused(false);
                }
                should_rearm
            }
            ConnState::InFlight { meta } if meta.id == req_id => false,
            _ => {
                return Err(LeafError::closed(
                    "http:server_body_credit",
                    "request closed",
                ));
            }
        };
        if (rearm || !conn.read_buf.is_empty())
            && let Some(ready_token) = conn.ready_token
        {
            self.ready_queue.mark_ready(ready_token);
        }
        Ok(())
    }

    pub(super) fn cmd_detach_upgrade(
        &mut self,
        req_id: &str,
        key: SlabKey,
    ) -> Result<DetachedUpgrade, LeafError> {
        let headers = {
            let Some(conn) = self.conns.get(key) else {
                return Err(LeafError::closed("websocket:accept", "request closed"));
            };
            let ConnState::InFlight { meta } = &conn.state else {
                return Err(LeafError::closed("websocket:accept", "request closed"));
            };
            if meta.id != req_id {
                return Err(LeafError::closed("websocket:accept", "request closed"));
            }
            meta.headers.clone()
        };
        let Some(conn) = self.conns.remove(key) else {
            return Err(LeafError::closed("websocket:accept", "request closed"));
        };
        if let Some(ready_token) = conn.ready_token {
            self.ready_queue.unregister(ready_token);
        }
        let token = key.pack_token();
        cancel_conn_timers(token, &mut self.timers);
        let fd = conn.transport.fd();
        self.reactor.del_read(fd);
        if conn.flags.write_armed() {
            drop(self.reactor.set_write(fd, token, false));
        }
        self.cleanup.remove_request(req_id);
        decrement_state_stat(&conn.state, &self.stats);
        dec_stat(&self.stats.active_conns);
        let Some((raw_fd, tls)) = conn.transport.into_detached() else {
            return Err(LeafError::unavailable(
                "websocket:accept",
                "failed to detach TLS transport",
            ));
        };
        Ok(DetachedUpgrade {
            fd: raw_fd,
            tls,
            headers,
        })
    }
}
