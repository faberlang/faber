//! WebSocket command handlers for the non-blocking client reactor.

#[cfg(unix)]
mod unix_ws {
    use super::super::client_dns::parse_numeric_addr;
    use super::super::client_io::classify_io_error;
    use super::super::client_state::{ActiveReq, ClientConn, ReactorState};
    use super::super::client_types::{ClientEvent, ConnPhase, ParsedUrl};
    use super::super::slab::TimerKind;
    use super::super::ws_codec::{
        Role, build_client_upgrade_request, encode_binary, encode_close, encode_text,
    };
    use std::sync::atomic::Ordering;
    use std::time::{Duration, Instant};

    /// Default grace window waiting for a peer WebSocket Close echo (ms).
    const WS_CLOSE_TIMEOUT_MS: u64 = 2_000;

    impl ReactorState {
        pub(in crate::http_reactor) fn start_ws_cmd(
            &mut self,
            ws_id: i64,
            url: &ParsedUrl,
            headers: &[(String, String)],
            timeout_ms: Option<u64>,
        ) {
            if !self.check_conn_capacity() {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                self.emit(ClientEvent::Error {
                    req_id: 0,
                    ws_id,
                    error_kind: "Unavailable".to_owned(),
                    message: "client connection pool reached max_total_conns".to_owned(),
                });
                return;
            }
            let header_refs: Vec<(&str, &str)> = headers
                .iter()
                .map(|(k, v)| (k.as_str(), v.as_str()))
                .collect();
            let mut serialized = Vec::with_capacity(256);
            let ws_key = match build_client_upgrade_request(
                &mut serialized,
                &url.host_header,
                &url.target,
                &header_refs,
            ) {
                Ok(k) => k,
                Err(err) => {
                    self.stats.errors.fetch_add(1, Ordering::Relaxed);
                    self.emit(ClientEvent::Error {
                        req_id: 0,
                        ws_id,
                        error_kind: "Handshake".to_owned(),
                        message: err.to_string(),
                    });
                    return;
                }
            };
            self.stats.pool_misses.fetch_add(1, Ordering::Relaxed);
            let parser_cfg = ClientConn::parser_config(&self.config);
            let mut req = ActiveReq::new_ws(ws_id, self.config.max_ws_message_bytes);
            req.ws_key = ws_key;
            let mut conn = ClientConn::new(url.host_key(), parser_cfg, req);
            conn.write_buf.push_slice(&serialized);
            let Some(key) = self.conns.insert(conn) else {
                self.stats.errors.fetch_add(1, Ordering::Relaxed);
                self.emit(ClientEvent::Error {
                    req_id: 0,
                    ws_id,
                    error_kind: "Unavailable".to_owned(),
                    message: "client connection slab exhausted".to_owned(),
                });
                return;
            };
            self.ws_index.insert(ws_id, key);
            self.stats.active_conns.fetch_add(1, Ordering::Relaxed);
            let token = key.pack_token();
            let hs_ms = timeout_ms.unwrap_or_else(|| {
                self.config
                    .connect_timeout_ms
                    .max(self.config.header_timeout_ms)
            });
            if hs_ms > 0 {
                self.timers.schedule(
                    token,
                    TimerKind::Handshake,
                    Instant::now() + Duration::from_millis(hs_ms),
                );
            }
            if let Some(addr) = parse_numeric_addr(&url.host, url.port) {
                self.begin_connect_addrs(key, vec![addr]);
            } else if let Err(err) = self.dns.submit(token, url.host.clone(), url.port) {
                self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
            }
        }

        pub(in crate::http_reactor) fn handle_ws_send(
            &mut self,
            ws_id: i64,
            is_binary: bool,
            data: &[u8],
            shed_on_backpressure: bool,
        ) -> bool {
            let Some(&key) = self.ws_index.get(&ws_id) else {
                return false;
            };
            let high_water = self.config.write_high_water;
            let mut frame = Vec::new();
            let encode_res = if is_binary {
                encode_binary(&mut frame, Role::Client, data)
            } else {
                let Ok(text) = std::str::from_utf8(data) else {
                    return false;
                };
                encode_text(&mut frame, Role::Client, text)
            };
            if encode_res.is_err() {
                return false;
            }
            let (queued, should_drive) = match self.conns.get_mut(key) {
                Some(conn) => {
                    let Some(req) = conn.req.as_mut() else {
                        return false;
                    };
                    if req.flags.ws_close_sent {
                        return false;
                    }
                    if conn.phase == ConnPhase::WebSocket {
                        if shed_on_backpressure && conn.write_buf.len() >= high_water {
                            req.flags.write_high_water_hit = true;
                            (false, false)
                        } else {
                            conn.write_buf.push_slice(&frame);
                            if conn.write_buf.len() >= high_water {
                                req.flags.write_high_water_hit = true;
                            }
                            (true, true)
                        }
                    } else if shed_on_backpressure && req.ws_pending_frames.len() >= high_water {
                        req.flags.write_high_water_hit = true;
                        (false, false)
                    } else {
                        req.ws_pending_frames.extend_from_slice(&frame);
                        (true, false)
                    }
                }
                None => (false, false),
            };
            if should_drive {
                self.drive_write_stage(key);
            }
            queued
        }

        pub(in crate::http_reactor) fn handle_ws_close(
            &mut self,
            ws_id: i64,
            code: Option<u16>,
            reason: &str,
        ) {
            let Some(&key) = self.ws_index.get(&ws_id) else {
                return;
            };
            let token = key.pack_token();
            let mut frame = Vec::new();
            if encode_close(&mut frame, Role::Client, code, reason).is_err() {
                drop(encode_close(&mut frame, Role::Client, Some(1000), ""));
            }
            let Some((in_ws, already_sent)) = self.conns.get_mut(key).map(|conn| {
                let already = conn.req.as_ref().is_some_and(|r| r.flags.ws_close_sent);
                if let Some(req) = conn.req.as_mut() {
                    req.flags.ws_close_sent = true;
                }
                if conn.phase == ConnPhase::WebSocket && !already {
                    conn.write_buf.push_slice(&frame);
                }
                (conn.phase == ConnPhase::WebSocket, already)
            }) else {
                return;
            };
            if in_ws && !already_sent {
                self.timers.schedule(
                    token,
                    TimerKind::Close,
                    Instant::now() + Duration::from_millis(WS_CLOSE_TIMEOUT_MS),
                );
                self.drive_write_stage(key);
            } else if !in_ws {
                self.emit(ClientEvent::WsClose {
                    ws_id,
                    code: i64::from(code.unwrap_or(1000)),
                    reason: reason.to_owned(),
                });
                self.close_conn(key);
            }
        }
    }
}
