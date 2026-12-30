//! Client reactor event loop, HTTP command dispatch, DNS completion, and timer sweep.

#[cfg(unix)]
mod unix_engine {
    use super::super::client_dns::{DnsResult, parse_numeric_addr};
    use super::super::client_io::{classify_io_error, classify_parse_error, encode_http_request};
    use super::super::client_state::{ActiveReq, ClientConn, ReactorState};
    use super::super::client_types::{
        ClientCmd, ClientEvent, ConnPhase, ParsedUrl, ResponseDelivery,
    };
    use super::super::parser::{serialize_chunk, serialize_final_chunk};
    use super::super::slab::{SlabKey, TimerKind};
    use faber_channel_wire::sys::{close_fd, drain_wake};
    use std::os::unix::io::RawFd;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{Receiver, TryRecvError};
    use std::time::Instant;

    /// Sentinel reactor token reserved for the cross-thread wake pipe.
    pub(in crate::http_reactor) const WAKE_TOKEN: u64 = u64::MAX;

    impl ReactorState {
        #[allow(clippy::too_many_arguments)]
        fn start_http_cmd(
            &mut self,
            req_id: i64,
            url: &ParsedUrl,
            method: String,
            headers: &[(String, String)],
            body: &[u8],
            streaming_req: bool,
            stream_response: bool,
            timeout_ms: Option<u64>,
        ) {
            let mut serialized = Vec::with_capacity(256 + body.len());
            if let Err(err) = encode_http_request(
                &mut serialized,
                &method,
                &url.target,
                &url.host_header,
                headers,
                body,
                streaming_req,
            ) {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                self.emit(ClientEvent::Error {
                    req_id,
                    ws_id: 0,
                    error_kind: classify_parse_error(&err).to_owned(),
                    message: err.to_string(),
                });
                return;
            }
            self.stats.total_requests.fetch_add(1, Ordering::Relaxed);
            let delivery = if stream_response {
                ResponseDelivery::Streaming
            } else {
                ResponseDelivery::Buffered
            };
            let host_key = url.host_key();
            if let Some(key) = self.acquire_idle(&host_key) {
                let token = key.pack_token();
                if let Some(conn) = self.conns.get_mut(key) {
                    conn.req = Some(ActiveReq::new_http(req_id, method, delivery, streaming_req));
                    conn.write_buf.push_slice(&serialized);
                    conn.phase = ConnPhase::HttpSending;
                    self.req_index.insert(req_id, key);
                    self.stats.in_flight_reqs.fetch_add(1, Ordering::Relaxed);
                    self.arm_http_deadlines(token, timeout_ms, true);
                    self.drive_write_stage(key);
                }
                return;
            }
            if !self.check_conn_capacity() {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                self.emit(ClientEvent::Error {
                    req_id,
                    ws_id: 0,
                    error_kind: "Unavailable".to_owned(),
                    message: "client connection pool reached max_total_conns".to_owned(),
                });
                return;
            }
            self.stats.pool_misses.fetch_add(1, Ordering::Relaxed);
            let parser_cfg = ClientConn::parser_config(&self.config);
            let mut conn = ClientConn::new(
                host_key,
                parser_cfg,
                ActiveReq::new_http(req_id, method, delivery, streaming_req),
            );
            conn.write_buf.push_slice(&serialized);
            let Some(key) = self.conns.insert(conn) else {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                self.emit(ClientEvent::Error {
                    req_id,
                    ws_id: 0,
                    error_kind: "Unavailable".to_owned(),
                    message: "client connection slab exhausted".to_owned(),
                });
                return;
            };
            self.req_index.insert(req_id, key);
            self.stats.active_conns.fetch_add(1, Ordering::Relaxed);
            self.stats.in_flight_reqs.fetch_add(1, Ordering::Relaxed);
            let token = key.pack_token();
            self.arm_http_deadlines(token, timeout_ms, false);
            if let Some(addr) = parse_numeric_addr(&url.host, url.port) {
                self.begin_connect(key, addr);
            } else if let Err(err) = self.dns.submit(token, url.host.clone(), url.port) {
                self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
            }
        }

        fn handle_command(&mut self, cmd: ClientCmd) -> bool {
            match cmd {
                ClientCmd::StartHttp {
                    req_id,
                    url,
                    method,
                    headers,
                    body,
                    streaming_req,
                    stream_response,
                    timeout_ms,
                } => self.start_http_cmd(
                    req_id,
                    &url,
                    method,
                    &headers,
                    &body,
                    streaming_req,
                    stream_response,
                    timeout_ms,
                ),
                ClientCmd::SendBody {
                    req_id,
                    data,
                    reply_tx,
                } => {
                    let queued = self.handle_send_body(req_id, &data);
                    if reply_tx.send(queued).is_err() {
                        // Caller dropped receiver before reading confirmation.
                    }
                }
                ClientCmd::FinishBody { req_id } => self.handle_finish_body(req_id),
                ClientCmd::Cancel { req_id } => {
                    if let Some(key) = self.req_index.get(&req_id).copied() {
                        self.emit(ClientEvent::Error {
                            req_id,
                            ws_id: 0,
                            error_kind: "Cancelled".to_owned(),
                            message: "request cancelled".to_owned(),
                        });
                        self.close_conn(key);
                    }
                }
                ClientCmd::WsConnect {
                    ws_id,
                    url,
                    headers,
                    timeout_ms,
                } => self.start_ws_cmd(ws_id, &url, &headers, timeout_ms),
                ClientCmd::WsSend {
                    ws_id,
                    is_binary,
                    data,
                    shed_on_backpressure,
                    reply_tx,
                } => {
                    let queued = self.handle_ws_send(ws_id, is_binary, &data, shed_on_backpressure);
                    if reply_tx.send(queued).is_err() {
                        // Caller dropped receiver before reading confirmation.
                    }
                }
                ClientCmd::WsClose {
                    ws_id,
                    code,
                    reason,
                } => self.handle_ws_close(ws_id, code, &reason),
                ClientCmd::Shutdown => return true,
            }
            false
        }

        fn handle_send_body(&mut self, req_id: i64, data: &[u8]) -> bool {
            let Some(&key) = self.req_index.get(&req_id) else {
                return false;
            };
            let high_water = self.config.write_high_water;
            let (queued, should_drive) = match self.conns.get_mut(key) {
                Some(conn) => {
                    if let Some(req) = conn.req.as_mut()
                        && req.flags.http.streaming_body_open
                    {
                        serialize_chunk(conn.write_buf.back_mut(), data);
                        if conn.write_buf.len() >= high_water {
                            req.flags.write_high_water_hit = true;
                        }
                        (true, conn.phase == ConnPhase::HttpSending)
                    } else {
                        (false, false)
                    }
                }
                None => (false, false),
            };
            if should_drive {
                self.drive_write_stage(key);
            }
            queued
        }

        fn handle_finish_body(&mut self, req_id: i64) {
            let Some(&key) = self.req_index.get(&req_id) else {
                return;
            };
            let should_drive = self.conns.get_mut(key).is_some_and(|conn| {
                if let Some(req) = conn.req.as_mut()
                    && req.flags.http.streaming_body_open
                {
                    req.flags.http.streaming_body_open = false;
                    serialize_final_chunk(conn.write_buf.back_mut());
                    conn.phase == ConnPhase::HttpSending
                } else {
                    false
                }
            });
            if should_drive {
                self.drive_write_stage(key);
            }
        }

        fn handle_dns_results(&mut self, dns_buf: &mut Vec<DnsResult>) {
            dns_buf.clear();
            self.dns.drain_results(dns_buf);
            for item in dns_buf.drain(..) {
                let key = SlabKey::unpack_token(item.token);
                let still_dns = self
                    .conns
                    .get(key)
                    .is_some_and(|c| c.phase == ConnPhase::ResolvingDns);
                if !still_dns {
                    continue;
                }
                match item.result {
                    Ok(addr) => self.begin_connect(key, addr),
                    Err(err) => {
                        self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                    }
                }
            }
        }

        fn handle_timers(&mut self) {
            let expired = self.timers.pop_expired(Instant::now());
            for (token, kind) in expired {
                let key = SlabKey::unpack_token(token);
                let Some(conn) = self.conns.get(key) else {
                    continue;
                };
                match kind {
                    TimerKind::Idle => {
                        if conn.phase == ConnPhase::IdlePooled {
                            self.close_conn(key);
                        }
                    }
                    TimerKind::Close => {
                        if let Some(req) = conn.req.as_ref()
                            && req.flags.is_ws
                        {
                            let ws_id = req.id;
                            self.emit(ClientEvent::WsClose {
                                ws_id,
                                code: 1000,
                                reason: String::new(),
                            });
                        }
                        self.close_conn(key);
                    }
                    TimerKind::Handshake
                    | TimerKind::ReadHeader
                    | TimerKind::ReadBody
                    | TimerKind::Write => {
                        let msg = match kind {
                            TimerKind::Handshake => "connect/TLS handshake timed out",
                            TimerKind::ReadHeader => "response header timeout",
                            TimerKind::ReadBody => "response timeout",
                            _ => "write timeout",
                        };
                        self.fail_conn(key, "TimedOut", msg.to_owned(), true);
                    }
                }
            }
        }

        pub(in crate::http_reactor) fn run(
            mut self,
            cmd_rx: &Receiver<ClientCmd>,
            wake_read_fd: RawFd,
            wake_pending: &AtomicBool,
            closed: &AtomicBool,
        ) {
            let mut events = Vec::with_capacity(256);
            let mut dns_buf = Vec::new();
            let mut shutting_down = false;
            loop {
                wake_pending.store(false, Ordering::SeqCst);
                loop {
                    match cmd_rx.try_recv() {
                        Ok(cmd) => {
                            if self.handle_command(cmd) {
                                shutting_down = true;
                            }
                        }
                        Err(TryRecvError::Empty) => break,
                        Err(TryRecvError::Disconnected) => {
                            shutting_down = true;
                            break;
                        }
                    }
                }
                self.handle_dns_results(&mut dns_buf);
                self.handle_timers();
                self.flush_events();
                if shutting_down {
                    break;
                }
                if wake_pending.load(Ordering::Acquire) {
                    drain_wake(wake_read_fd);
                    continue;
                }
                let timeout_ms = self.timers.next_deadline().map(|dl| {
                    let dur = dl.saturating_duration_since(Instant::now());
                    u64::try_from(dur.as_millis()).unwrap_or(u64::MAX).max(1)
                });
                if self.reactor.wait(&mut events, timeout_ms).is_err() {
                    continue;
                }
                for ev in &events {
                    if ev.token == WAKE_TOKEN {
                        drain_wake(wake_read_fd);
                    } else {
                        let key = SlabKey::unpack_token(ev.token);
                        self.on_conn_event(key, *ev);
                    }
                }
                self.flush_events();
            }
            let live_keys: Vec<SlabKey> = self.conns.iter_mut().map(|(k, _)| k).collect();
            for key in live_keys {
                self.close_conn(key);
            }
            closed.store(true, Ordering::Release);
            let (_lock, cvar) = &*self.event_queue;
            cvar.notify_all();
            self.reactor.del_read(wake_read_fd);
            close_fd(wake_read_fd);
        }
    }
}

#[cfg(unix)]
pub(in crate::http_reactor) use unix_engine::WAKE_TOKEN;
