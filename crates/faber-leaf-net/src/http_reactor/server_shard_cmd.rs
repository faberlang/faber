//! Shard command handlers for connection accept, HTTP replies, and chunked streaming.

#[cfg(unix)]
use super::parser::{
    ConnectionDirective, HttpHeadParser, HttpParserConfig, ResponseFraming, serialize_chunk,
    serialize_final_chunk, serialize_response_head,
};
#[cfg(unix)]
use super::server_shard::Shard;
#[cfg(unix)]
use super::server_shard_io::{
    Conn, ConnState, ConnTransport, ShardEnv, StepOutcome, enter_draining_close,
    enter_idle_keep_alive, flush_conn, mark_backpressure,
};
#[cfg(unix)]
use super::server_types::{ShardCmd, dec_stat, has_conn_token};
#[cfg(unix)]
use super::slab::{ByteQueue, SlabKey, TimerKind};
#[cfg(unix)]
use super::sys::AsyncTlsStream;
#[cfg(unix)]
use crate::error::LeafError;
#[cfg(unix)]
use faber_channel_wire::sys::close_fd;
#[cfg(unix)]
use std::os::unix::io::RawFd;
#[cfg(unix)]
use std::sync::Arc;
#[cfg(unix)]
use std::sync::atomic::Ordering;
#[cfg(unix)]
use std::time::Instant;

#[cfg(unix)]
impl Shard {
    pub(super) fn handle_cmd(&mut self, cmd: ShardCmd) {
        match cmd {
            ShardCmd::Accept { fd } => self.cmd_accept(fd),
            ShardCmd::Reply {
                req_id,
                conn_key,
                status,
                headers,
                body,
                result,
            } => drop(result.send(self.cmd_reply(&req_id, conn_key, status, &headers, &body))),
            ShardCmd::OpenStream {
                req_id,
                conn_key,
                status,
                headers,
                writer_id,
                result,
            } => drop(
                result.send(self.cmd_open_stream(&req_id, conn_key, status, &headers, writer_id)),
            ),
            ShardCmd::PushChunk {
                writer_id,
                conn_key,
                data,
                shed,
                result,
            } => drop(result.send(self.cmd_push_chunk(writer_id, conn_key, &data, shed))),
            ShardCmd::FinishWriter {
                writer_id,
                conn_key,
                keep_alive,
                result,
            } => drop(result.send(self.cmd_finish_writer(writer_id, conn_key, keep_alive))),
            ShardCmd::UpgradeWs {
                req_id,
                conn_key,
                ws_id,
                result,
            } => drop(result.send(self.cmd_upgrade_ws(&req_id, conn_key, ws_id))),
            ShardCmd::WsSend {
                ws_id,
                conn_key,
                is_binary,
                data,
                shed,
                result,
            } => drop(result.send(self.cmd_ws_send(ws_id, conn_key, is_binary, &data, shed))),
            ShardCmd::WsClose {
                ws_id,
                conn_key,
                code,
                reason,
            } => {
                self.cmd_ws_close(ws_id, conn_key, code, &reason);
            }
            ShardCmd::BodyCredit {
                req_id,
                conn_key,
                bytes,
                result,
            } => drop(result.send(self.cmd_body_credit(&req_id, conn_key, bytes))),
            ShardCmd::DetachUpgrade {
                req_id,
                conn_key,
                result,
            } => drop(result.send(self.cmd_detach_upgrade(&req_id, conn_key))),
            ShardCmd::Shutdown => self.shutdown = true,
        }
    }

    fn cmd_accept(&mut self, fd: RawFd) {
        let transport = if let Some(tls_cfg) = &self.config.tls {
            let Ok(stream) = AsyncTlsStream::new_server(fd, Arc::clone(tls_cfg)) else {
                close_fd(fd);
                return;
            };
            ConnTransport::Tls(Box::new(stream))
        } else {
            ConnTransport::Plain(fd)
        };
        let state = if self.config.tls.is_some() {
            ConnState::TlsHandshake
        } else {
            ConnState::ReadingHead
        };
        let conn_id = self.next_conn.fetch_add(1, Ordering::Relaxed);
        let parser = HttpHeadParser::new(HttpParserConfig {
            max_header_bytes: self.config.max_header_bytes,
            max_body_bytes: self.config.max_body_bytes,
        });
        let Some(key) = self.conns.insert(Conn {
            id: conn_id,
            key: SlabKey {
                index: 0,
                generation: 0,
            },
            ready_token: None,
            transport,
            state,
            parser,
            read_buf: Vec::new(),
            write_buf: ByteQueue::new(),
            flags: super::server_transport::ConnFlags::default(),
        }) else {
            close_fd(fd);
            return;
        };
        if let Some(conn) = self.conns.get_mut(key) {
            conn.key = key;
        }
        let token = key.pack_token();
        if self.reactor.add_read(fd, token).is_err() {
            if let Some(conn) = self.conns.remove(key) {
                conn.transport.close();
            }
            return;
        }
        if let Some(conn) = self.conns.get_mut(key) {
            conn.ready_token = self.ready_queue.register(key);
        }
        self.stats.active_conns.fetch_add(1, Ordering::Relaxed);
        self.stats.total_accepted.fetch_add(1, Ordering::Relaxed);
        let (kind, dur) = if self.config.tls.is_some() {
            (TimerKind::Handshake, self.config.handshake_timeout)
        } else {
            (TimerKind::ReadHeader, self.config.header_timeout)
        };
        self.timers.schedule(token, kind, Instant::now() + dur);
    }

    fn cmd_reply(
        &mut self,
        req_id: &str,
        key: SlabKey,
        status: u16,
        headers: &[(String, String)],
        body: &[u8],
    ) -> Result<bool, LeafError> {
        let header_refs: Vec<(&str, &str)> = headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let Some(conn) = self.conns.get_mut(key) else {
            return Err(LeafError::closed("http:server_reply", "connection closed"));
        };
        let ConnState::InFlight { meta } = &conn.state else {
            return Err(LeafError::closed("http:server_reply", "request not active"));
        };
        if meta.id != req_id {
            return Err(LeafError::closed("http:server_reply", "request closed"));
        }
        let keep_alive = meta.keep_alive
            && !has_conn_token(headers, "close")
            && !has_conn_token(headers, "upgrade")
            && !(100..200).contains(&status);
        let framing = ResponseFraming {
            chunked: false,
            head_request: meta.head_request,
            http10: meta.http10,
            connection: if keep_alive {
                if meta.http10 {
                    ConnectionDirective::KeepAlive
                } else {
                    ConnectionDirective::Default
                }
            } else {
                ConnectionDirective::Close
            },
        };
        let bodyless = (100..200).contains(&status) || matches!(status, 204 | 205 | 304);
        let prev_len = conn.write_buf.back_mut().len();
        let extra = if !bodyless && !meta.head_request {
            body.len()
        } else {
            0
        };
        conn.write_buf.back_mut().reserve(128 + extra);
        if let Err(err) = serialize_response_head(
            conn.write_buf.back_mut(),
            status,
            &header_refs,
            Some(body.len()),
            framing,
        ) {
            conn.write_buf.back_mut().truncate(prev_len);
            return Err(LeafError::invalid_argument(
                "http:server_reply",
                err.to_string(),
            ));
        }
        if extra > 0 {
            conn.write_buf.push_slice(body);
        }
        self.cleanup.remove_request(req_id);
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
        let queued = mark_backpressure(conn, env.config.write_high_water, env.stats);
        let outcome = if matches!(flush, StepOutcome::Close(..)) {
            flush
        } else if keep_alive {
            enter_idle_keep_alive(conn, &mut env);
            if !conn.read_buf.is_empty()
                && let Some(ready_token) = conn.ready_token
            {
                self.ready_queue.mark_ready(ready_token);
            }
            flush
        } else {
            enter_draining_close(conn, &mut env, "response_close")
        };
        self.apply_outcome(key, outcome);
        Ok(queued)
    }

    fn cmd_open_stream(
        &mut self,
        req_id: &str,
        key: SlabKey,
        status: u16,
        headers: &[(String, String)],
        writer_id: i64,
    ) -> Result<(), LeafError> {
        let header_refs: Vec<(&str, &str)> = headers
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
            .collect();
        let Some(conn) = self.conns.get_mut(key) else {
            return Err(LeafError::closed(
                "http:server_open_stream",
                "connection closed",
            ));
        };
        let ConnState::InFlight { meta } = &conn.state else {
            return Err(LeafError::closed(
                "http:server_open_stream",
                "request not active",
            ));
        };
        if meta.id != req_id {
            return Err(LeafError::closed(
                "http:server_open_stream",
                "request closed",
            ));
        }
        let suppress_body =
            meta.head_request || (100..200).contains(&status) || matches!(status, 204 | 205 | 304);
        let chunked = !meta.http10 && !suppress_body;
        let keep_alive = meta.keep_alive
            && !(100..200).contains(&status)
            && (!meta.http10 || suppress_body)
            && !has_conn_token(headers, "close")
            && !has_conn_token(headers, "upgrade");
        let framing = ResponseFraming {
            chunked,
            head_request: meta.head_request,
            http10: meta.http10,
            connection: if keep_alive {
                if meta.http10 {
                    ConnectionDirective::KeepAlive
                } else {
                    ConnectionDirective::Default
                }
            } else {
                ConnectionDirective::Close
            },
        };
        let prev_len = conn.write_buf.back_mut().len();
        if let Err(err) = serialize_response_head(
            conn.write_buf.back_mut(),
            status,
            &header_refs,
            None,
            framing,
        ) {
            conn.write_buf.back_mut().truncate(prev_len);
            return Err(LeafError::invalid_argument(
                "http:server_open_stream",
                err.to_string(),
            ));
        }
        self.cleanup.remove_request(req_id);
        dec_stat(&self.stats.in_flight_reqs);
        self.stats.streaming_resps.fetch_add(1, Ordering::Relaxed);
        conn.state = ConnState::StreamingResponse {
            writer_id,
            chunked,
            suppress_body,
            keep_alive,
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
        let outcome = flush_conn(conn, &mut env);
        self.apply_outcome(key, outcome);
        Ok(())
    }

    fn cmd_push_chunk(
        &mut self,
        writer_id: i64,
        key: SlabKey,
        data: &[u8],
        shed: bool,
    ) -> Result<bool, LeafError> {
        let Some(conn) = self.conns.get_mut(key) else {
            return Err(LeafError::closed("http:server_push_chunk", "writer closed"));
        };
        let ConnState::StreamingResponse {
            writer_id: cur,
            chunked,
            suppress_body,
            ..
        } = conn.state
        else {
            return Err(LeafError::closed("http:server_push_chunk", "writer closed"));
        };
        if cur != writer_id {
            return Err(LeafError::closed("http:server_push_chunk", "writer closed"));
        }
        if data.is_empty() || suppress_body {
            return Ok(true);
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
        if chunked {
            serialize_chunk(conn.write_buf.back_mut(), data);
        } else {
            conn.write_buf.push_slice(data);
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

    fn cmd_finish_writer(
        &mut self,
        writer_id: i64,
        key: SlabKey,
        want_keep_alive: bool,
    ) -> Result<(), LeafError> {
        let Some(conn) = self.conns.get_mut(key) else {
            return Err(LeafError::closed(
                "http:server_finish_writer",
                "writer closed",
            ));
        };
        let ConnState::StreamingResponse {
            writer_id: cur,
            chunked,
            keep_alive,
            ..
        } = conn.state
        else {
            return Err(LeafError::closed(
                "http:server_finish_writer",
                "writer closed",
            ));
        };
        if cur != writer_id {
            return Err(LeafError::closed(
                "http:server_finish_writer",
                "writer closed",
            ));
        }
        if chunked {
            serialize_final_chunk(conn.write_buf.back_mut());
        }
        self.cleanup.remove_writer(writer_id);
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
        } else if want_keep_alive && keep_alive {
            enter_idle_keep_alive(conn, &mut env);
            if !conn.read_buf.is_empty()
                && let Some(ready_token) = conn.ready_token
            {
                self.ready_queue.mark_ready(ready_token);
            }
            flush
        } else {
            enter_draining_close(conn, &mut env, "stream_finish")
        };
        self.apply_outcome(key, outcome);
        Ok(())
    }
}
