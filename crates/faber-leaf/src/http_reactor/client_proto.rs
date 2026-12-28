//! Incremental HTTP/1.1 response parsing and RFC 6455 WebSocket frame processing
//! for the non-blocking client reactor.

#[cfg(unix)]
mod unix_proto {
    use super::super::client_io::{
        classify_parse_error, classify_ws_error, header_bytes_to_strings,
    };
    use super::super::client_state::ReactorState;
    use super::super::client_types::{ClientEvent, ConnPhase, ResponseDelivery};
    use super::super::parser::{BodyMode, BodyStep, HttpBodyDecoder, HttpParserConfig};
    use super::super::slab::{SlabKey, TimerKind};
    use super::super::ws_codec::{
        Role, WsMessage, encode_close, encode_pong, validate_client_upgrade_response,
    };
    use std::sync::atomic::Ordering;

    impl ReactorState {
        pub(in crate::http_reactor) fn process_http_head(
            &mut self,
            key: SlabKey,
            eof: bool,
        ) -> bool {
            let parser_cfg = HttpParserConfig {
                max_header_bytes: self.config.max_header_bytes,
                max_body_bytes: self.config.max_body_bytes,
            };
            let parsed_res = match self.conns.get_mut(key) {
                Some(conn) => {
                    let is_head = conn
                        .req
                        .as_ref()
                        .is_some_and(|r| r.method.eq_ignore_ascii_case("HEAD"));
                    match conn.head_parser.parse_response(&conn.read_buf, is_head) {
                        Ok(Some((head, head_end))) => {
                            conn.read_buf.drain(..head_end);
                            Ok(Some(head))
                        }
                        Ok(None) => Ok(None),
                        Err(err) => Err(err),
                    }
                }
                None => return false,
            };
            let head = match parsed_res {
                Ok(Some(h)) => h,
                Ok(None) => {
                    if eof {
                        self.fail_conn(
                            key,
                            "ConnectionReset",
                            "peer closed before HTTP response head".to_owned(),
                            false,
                        );
                    }
                    return false;
                }
                Err(err) => {
                    self.fail_conn(key, classify_parse_error(&err), err.to_string(), false);
                    return false;
                }
            };
            if (100..200).contains(&head.status) {
                if let Some(conn) = self.conns.get_mut(key) {
                    conn.head_parser.reset();
                }
                return true;
            }
            let token = key.pack_token();
            self.timers.cancel(token, TimerKind::ReadHeader);
            let until_eof = matches!(head.body_mode, BodyMode::UntilEof);
            let headers = header_bytes_to_strings(head.headers);
            let head_event = if let Some(conn) = self.conns.get_mut(key) {
                conn.phase = ConnPhase::HttpReadingBody;
                let Some(req) = conn.req.as_mut() else {
                    return false;
                };
                req.resp_status = head.status;
                req.resp_headers = headers;
                req.flags.http.resp_keep_alive =
                    head.keep_alive && !req.flags.http.streaming_body_open;
                req.flags.http.resp_until_eof = until_eof;
                req.body_decoder = Some(HttpBodyDecoder::new(head.body_mode, parser_cfg));
                if req.delivery == ResponseDelivery::Streaming {
                    Some(ClientEvent::ResponseHead {
                        req_id: req.id,
                        status: req.resp_status,
                        headers: req.resp_headers.clone(),
                    })
                } else {
                    None
                }
            } else {
                return false;
            };
            if let Some(ev) = head_event {
                self.emit(ev);
            }
            true
        }

        pub(in crate::http_reactor) fn process_http_body(&mut self, key: SlabKey, eof: bool) {
            let mut chunks = Vec::new();
            let mut done = false;
            let mut leftover = 0usize;
            let mut parse_err = None;
            let mut until_eof = false;
            let mut req_id = 0i64;
            let mut keep_alive = false;

            if let Some(conn) = self.conns.get_mut(key) {
                let Some(req) = conn.req.as_mut() else {
                    return;
                };
                let delivery = req.delivery;
                req_id = req.id;
                keep_alive = req.flags.http.resp_keep_alive;
                until_eof = req.flags.http.resp_until_eof;
                let Some(decoder) = req.body_decoder.as_mut() else {
                    return;
                };
                let mut offset = 0usize;
                loop {
                    match decoder.feed_body(&conn.read_buf, &mut offset) {
                        Ok(BodyStep::Chunk(data)) => {
                            if delivery == ResponseDelivery::Streaming {
                                chunks.push(data);
                            } else {
                                req.resp_body.extend_from_slice(&data);
                            }
                        }
                        Ok(BodyStep::Done { leftover_offset }) => {
                            done = true;
                            leftover = leftover_offset;
                            break;
                        }
                        Ok(BodyStep::NeedMore) => {
                            leftover = offset;
                            break;
                        }
                        Err(err) => {
                            parse_err = Some(err);
                            break;
                        }
                    }
                }
                if parse_err.is_none() && leftover > 0 {
                    conn.read_buf.drain(..leftover);
                }
            }

            if let Some(err) = parse_err {
                self.fail_conn(key, classify_parse_error(&err), err.to_string(), false);
                return;
            }
            for data in chunks {
                self.emit(ClientEvent::ResponseChunk { req_id, data });
            }
            if done {
                self.complete_http_response(key, keep_alive);
            } else if eof {
                if until_eof {
                    self.complete_http_response(key, false);
                } else {
                    self.fail_conn(
                        key,
                        "ConnectionReset",
                        "peer closed before HTTP response body completed".to_owned(),
                        false,
                    );
                }
            }
        }

        fn complete_http_response(&mut self, key: SlabKey, keep_alive: bool) {
            let Some(event) = self.conns.get_mut(key).and_then(|conn| {
                let req = conn.req.as_mut()?;
                Some(match req.delivery {
                    ResponseDelivery::Buffered => ClientEvent::Response {
                        req_id: req.id,
                        status: req.resp_status,
                        headers: std::mem::take(&mut req.resp_headers),
                        body: std::mem::take(&mut req.resp_body),
                    },
                    ResponseDelivery::Streaming => ClientEvent::ResponseEnd { req_id: req.id },
                })
            }) else {
                return;
            };
            self.emit(event);
            if keep_alive {
                self.park_idle(key);
            } else {
                self.close_conn(key);
            }
        }

        pub(in crate::http_reactor) fn process_ws_handshake(
            &mut self,
            key: SlabKey,
            eof: bool,
        ) -> bool {
            let parsed_res = match self.conns.get_mut(key) {
                Some(conn) => match conn.head_parser.parse_response(&conn.read_buf, false) {
                    Ok(Some((head, head_end))) => {
                        conn.read_buf.drain(..head_end);
                        Ok(Some(head))
                    }
                    Ok(None) => Ok(None),
                    Err(err) => Err(err),
                },
                None => return false,
            };
            let head = match parsed_res {
                Ok(Some(h)) => h,
                Ok(None) => {
                    if eof {
                        self.fail_conn(
                            key,
                            "ConnectionReset",
                            "peer closed during WebSocket handshake".to_owned(),
                            false,
                        );
                    }
                    return false;
                }
                Err(err) => {
                    self.fail_conn(key, classify_parse_error(&err), err.to_string(), false);
                    return false;
                }
            };
            let headers = header_bytes_to_strings(head.headers);
            let Some((ws_id, validation, has_pending)) = self.conns.get_mut(key).and_then(|conn| {
                let req = conn.req.as_mut()?;
                let res = validate_client_upgrade_response(head.status, &headers, &req.ws_key);
                if res.is_ok() {
                    conn.phase = ConnPhase::WebSocket;
                    if !req.ws_pending_frames.is_empty() {
                        conn.write_buf.push_slice(&req.ws_pending_frames);
                        req.ws_pending_frames.clear();
                    }
                }
                Some((req.id, res, !conn.write_buf.is_empty()))
            }) else {
                return false;
            };
            if let Err(err) = validation {
                self.fail_conn(key, classify_ws_error(&err), err.to_string(), false);
                return false;
            }
            let token = key.pack_token();
            self.cancel_conn_timers(token);
            self.stats.ws_conns.fetch_add(1, Ordering::Relaxed);
            self.emit(ClientEvent::WsOpen { ws_id, headers });
            if has_pending {
                self.drive_write_stage(key);
            }
            true
        }

        pub(in crate::http_reactor) fn process_ws_frames(&mut self, key: SlabKey, eof: bool) {
            let mut out_events = Vec::new();
            let mut should_write = false;
            let mut peer_closed = false;
            let mut close_code = 1005i64;
            let mut close_reason = String::new();
            let mut err_out = None;
            let mut ws_id = 0i64;

            if let Some(conn) = self.conns.get_mut(key) {
                let Some(req) = conn.req.as_mut() else {
                    return;
                };
                ws_id = req.id;
                let Some(decoder) = req.ws_decoder.as_mut() else {
                    return;
                };
                let mut offset = 0usize;
                loop {
                    match decoder.feed(&conn.read_buf, &mut offset) {
                        Ok(Some(WsMessage::Text(text))) => {
                            self.stats.total_ws_messages.fetch_add(1, Ordering::Relaxed);
                            out_events.push(ClientEvent::WsText { ws_id, text });
                        }
                        Ok(Some(WsMessage::Binary(data))) => {
                            self.stats.total_ws_messages.fetch_add(1, Ordering::Relaxed);
                            out_events.push(ClientEvent::WsBytes { ws_id, data });
                        }
                        Ok(Some(WsMessage::Ping(payload))) => {
                            if encode_pong(conn.write_buf.back_mut(), Role::Client, &payload)
                                .is_ok()
                            {
                                should_write = true;
                            }
                        }
                        Ok(Some(WsMessage::Pong(_))) => {}
                        Ok(Some(WsMessage::Close { code, reason })) => {
                            peer_closed = true;
                            close_code = i64::from(code.unwrap_or(1005));
                            close_reason.clone_from(&reason);
                            if !req.flags.ws_close_sent {
                                req.flags.ws_close_sent = true;
                                if encode_close(
                                    conn.write_buf.back_mut(),
                                    Role::Client,
                                    code,
                                    &reason,
                                )
                                .is_ok()
                                {
                                    should_write = true;
                                }
                            }
                            break;
                        }
                        Ok(None) => break,
                        Err(err) => {
                            err_out = Some(err);
                            break;
                        }
                    }
                }
                if offset > 0 {
                    conn.read_buf.drain(..offset);
                }
            }

            for ev in out_events {
                self.emit(ev);
            }
            if let Some(err) = err_out {
                self.fail_conn(key, classify_ws_error(&err), err.to_string(), false);
                return;
            }
            if should_write {
                self.drive_write_stage(key);
            }
            if peer_closed {
                self.emit(ClientEvent::WsClose {
                    ws_id,
                    code: close_code,
                    reason: close_reason,
                });
                self.close_conn(key);
                return;
            }
            if eof {
                self.emit(ClientEvent::WsClose {
                    ws_id,
                    code: 1006,
                    reason: String::new(),
                });
                self.close_conn(key);
            }
        }
    }
}
