//! Non-blocking TCP connect, TLS 1.3 handshake, and read/write readiness dispatch
//! for the HTTP/1.1 + WebSocket client reactor.

#[cfg(unix)]
mod unix_fsm {
    use super::super::client_io::{
        READ_CHUNK_BYTES, classify_io_error, read_transport, write_transport,
    };
    use super::super::client_state::ReactorState;
    use super::super::client_types::{ClientEvent, ConnPhase};
    use super::super::slab::{SlabKey, TimerKind};
    use super::super::sys::{
        AsyncTlsStream, check_connect_complete, connect_tcp_nonblocking, is_fd_limit_error,
    };
    use faber_channel_wire::reactor::Event;
    use std::collections::VecDeque;
    use std::io;
    use std::net::SocketAddr;
    use std::sync::atomic::Ordering;

    impl ReactorState {
        /// Store the ordered candidate addresses and initiate non-blocking TCP connects.
        pub(in crate::http_reactor) fn begin_connect_addrs(
            &mut self,
            key: SlabKey,
            addrs: Vec<SocketAddr>,
        ) {
            let Some(conn) = self.conns.get_mut(key) else {
                return;
            };
            conn.connect_addrs = VecDeque::from(addrs);
            self.try_next_connect(key, None);
        }

        fn try_next_connect(&mut self, key: SlabKey, mut last_err: Option<io::Error>) {
            loop {
                let next_addr = self
                    .conns
                    .get_mut(key)
                    .and_then(|c| c.connect_addrs.pop_front());
                let Some(addr) = next_addr else {
                    let err = last_err.unwrap_or_else(|| {
                        io::Error::new(
                            io::ErrorKind::AddrNotAvailable,
                            "could not resolve host addresses",
                        )
                    });
                    self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                    return;
                };
                let (fd, connected_now) = match connect_tcp_nonblocking(addr) {
                    Ok(pair) => pair,
                    Err(err) => {
                        if is_fd_limit_error(&err) {
                            self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                            return;
                        }
                        last_err = Some(err);
                        continue;
                    }
                };
                let fd_token = self.alloc_sock_token();
                if let Err(err) = self.reactor.add_read(fd, fd_token) {
                    faber_channel_wire::sys::close_fd(fd);
                    self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                    return;
                }
                self.sock_tokens.insert(fd_token, key);
                if let Some(conn) = self.conns.get_mut(key) {
                    conn.fd = Some(fd);
                    conn.fd_token = Some(fd_token);
                    conn.phase = ConnPhase::Connecting;
                }
                if connected_now {
                    if let Some(err) = self.attempt_connect_complete(key) {
                        last_err = Some(err);
                        continue;
                    }
                    return;
                }
                self.sync_write_interest(key, true);
                return;
            }
        }

        /// Dispatch one `kqueue`/`epoll` readiness notification for `key` if `ev_token` matches
        /// the currently attached socket attempt.
        pub(in crate::http_reactor) fn on_conn_event(
            &mut self,
            key: SlabKey,
            ev_token: u64,
            ev: Event,
        ) {
            let Some(phase) = self
                .conns
                .get(key)
                .filter(|c| c.fd_token == Some(ev_token))
                .map(|c| c.phase)
            else {
                return;
            };
            match phase {
                ConnPhase::ResolvingDns => {}
                ConnPhase::IdlePooled => {
                    if ev.is_readable() || ev.is_hup() {
                        self.close_conn(key);
                    }
                }
                ConnPhase::Connecting => {
                    if (ev.is_writable() || ev.is_readable() || ev.is_hup())
                        && let Some(err) = self.attempt_connect_complete(key)
                    {
                        self.try_next_connect(key, Some(err));
                    }
                }
                ConnPhase::TlsHandshake => {
                    self.drive_tls_handshake(key);
                }
                ConnPhase::HttpSending
                | ConnPhase::HttpReadingHead
                | ConnPhase::HttpReadingBody
                | ConnPhase::WsHandshake
                | ConnPhase::WebSocket => {
                    if ev.is_writable() {
                        self.drive_write_stage(key);
                    }
                    if ev.is_readable() || ev.is_hup() {
                        self.drive_read_stage(key);
                    }
                }
            }
        }

        /// Verify TCP connect completion. Returns `Some(err)` after retiring the failed socket
        /// when the TCP connect itself failed (before any TLS or application bytes were sent),
        /// signaling the caller to try the next candidate address.
        fn attempt_connect_complete(&mut self, key: SlabKey) -> Option<io::Error> {
            let Some((fd, secure, host, is_ws)) = self.conns.get(key).and_then(|c| {
                Some((
                    c.fd?,
                    c.is_secure(),
                    c.host_key.host.clone(),
                    c.req.as_ref().is_some_and(|r| r.flags.is_ws),
                ))
            }) else {
                return None;
            };
            if let Err(err) = check_connect_complete(fd) {
                self.retire_conn_socket(key);
                return Some(err);
            }
            if let Some(conn) = self.conns.get_mut(key) {
                conn.connect_addrs.clear();
            }
            if secure {
                let tls_cfg = match self.ensure_tls_config() {
                    Ok(c) => c,
                    Err(err) => {
                        self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                        return None;
                    }
                };
                let tls = match AsyncTlsStream::new_client(fd, tls_cfg, &host) {
                    Ok(stream) => stream,
                    Err(err) => {
                        self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                        return None;
                    }
                };
                if let Some(conn) = self.conns.get_mut(key) {
                    conn.tls = Some(tls);
                    conn.phase = ConnPhase::TlsHandshake;
                }
                self.drive_tls_handshake(key);
            } else {
                let token = key.pack_token();
                self.timers.cancel(token, TimerKind::Handshake);
                if let Some(conn) = self.conns.get_mut(key) {
                    conn.phase = if is_ws {
                        ConnPhase::WsHandshake
                    } else {
                        ConnPhase::HttpSending
                    };
                }
                self.drive_write_stage(key);
            }
            None
        }

        fn drive_tls_handshake(&mut self, key: SlabKey) {
            let step_res = match self.conns.get_mut(key) {
                Some(conn) => {
                    let Some(fd) = conn.fd else {
                        return;
                    };
                    let mut wrote = Ok(());
                    if conn.tls.as_ref().is_some_and(AsyncTlsStream::wants_write) {
                        wrote =
                            write_transport(fd, conn.tls.as_mut(), &mut conn.write_buf).map(|_| ());
                    }
                    match wrote {
                        Ok(()) => read_transport(
                            fd,
                            conn.tls.as_mut(),
                            &mut conn.read_buf,
                            READ_CHUNK_BYTES,
                        ),
                        Err(err) => Err(err),
                    }
                }
                None => return,
            };
            let step = match step_res {
                Ok(s) => s,
                Err(err) => {
                    self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                    return;
                }
            };
            let Some((handshaking, is_ws, want_write)) = self.conns.get(key).map(|c| {
                (
                    c.tls.as_ref().is_some_and(AsyncTlsStream::is_handshaking),
                    c.req.as_ref().is_some_and(|r| r.flags.is_ws),
                    step.want_write || c.tls.as_ref().is_some_and(AsyncTlsStream::wants_write),
                )
            }) else {
                return;
            };
            if handshaking {
                self.sync_write_interest(key, want_write);
                return;
            }
            let token = key.pack_token();
            self.timers.cancel(token, TimerKind::Handshake);
            if let Some(conn) = self.conns.get_mut(key) {
                conn.phase = if is_ws {
                    ConnPhase::WsHandshake
                } else {
                    ConnPhase::HttpSending
                };
            }
            self.drive_write_stage(key);
            if self.conns.get(key).is_some_and(|c| !c.read_buf.is_empty()) {
                self.dispatch_inbound(key, step.eof);
            }
        }

        pub(in crate::http_reactor) fn drive_write_stage(&mut self, key: SlabKey) {
            let low_water = self.config.write_high_water / 2;
            let outcome = match self.conns.get_mut(key) {
                Some(conn) => {
                    let Some(fd) = conn.fd else {
                        return;
                    };
                    match write_transport(fd, conn.tls.as_mut(), &mut conn.write_buf) {
                        Ok(step) => {
                            if step.bytes > 0 {
                                let delta = u64::try_from(step.bytes).unwrap_or(u64::MAX);
                                self.stats.bytes_out.fetch_add(delta, Ordering::Relaxed);
                            }
                            let mut writable = None;
                            if let Some(req) = conn.req.as_mut() {
                                if req.flags.write_high_water_hit
                                    && conn.write_buf.len() <= low_water
                                {
                                    req.flags.write_high_water_hit = false;
                                    writable = Some(if req.flags.is_ws {
                                        ClientEvent::Writable {
                                            req_id: 0,
                                            ws_id: req.id,
                                        }
                                    } else {
                                        ClientEvent::Writable {
                                            req_id: req.id,
                                            ws_id: 0,
                                        }
                                    });
                                }
                                if conn.phase == ConnPhase::HttpSending
                                    && conn.write_buf.is_empty()
                                    && !step.want_write
                                    && !req.flags.http.streaming_body_open
                                {
                                    conn.phase = ConnPhase::HttpReadingHead;
                                }
                            }
                            let interest = step.want_write || !conn.write_buf.is_empty();
                            Ok((writable, interest))
                        }
                        Err(err) => Err(err),
                    }
                }
                None => return,
            };
            match outcome {
                Ok((writable_ev, next_interest)) => {
                    if let Some(ev) = writable_ev {
                        self.emit(ev);
                    }
                    self.sync_write_interest(key, next_interest);
                }
                Err(err) => {
                    self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                }
            }
        }

        fn drive_read_stage(&mut self, key: SlabKey) {
            let step_res = match self.conns.get_mut(key) {
                Some(conn) => {
                    let Some(fd) = conn.fd else {
                        return;
                    };
                    read_transport(fd, conn.tls.as_mut(), &mut conn.read_buf, READ_CHUNK_BYTES)
                }
                None => return,
            };
            let step = match step_res {
                Ok(s) => s,
                Err(err) => {
                    self.fail_conn(key, classify_io_error(&err), err.to_string(), false);
                    return;
                }
            };
            if step.bytes > 0 {
                let delta = u64::try_from(step.bytes).unwrap_or(u64::MAX);
                self.stats.bytes_in.fetch_add(delta, Ordering::Relaxed);
            }
            if step.want_write {
                self.sync_write_interest(key, true);
            }
            self.dispatch_inbound(key, step.eof);
        }

        fn dispatch_inbound(&mut self, key: SlabKey, eof: bool) {
            loop {
                let Some(phase) = self.conns.get(key).map(|c| c.phase) else {
                    return;
                };
                match phase {
                    ConnPhase::HttpSending | ConnPhase::HttpReadingHead => {
                        if !self.process_http_head(key, eof) {
                            break;
                        }
                    }
                    ConnPhase::HttpReadingBody => {
                        self.process_http_body(key, eof);
                        break;
                    }
                    ConnPhase::WsHandshake => {
                        if !self.process_ws_handshake(key, eof) {
                            break;
                        }
                    }
                    ConnPhase::WebSocket => {
                        self.process_ws_frames(key, eof);
                        break;
                    }
                    ConnPhase::ResolvingDns
                    | ConnPhase::Connecting
                    | ConnPhase::TlsHandshake
                    | ConnPhase::IdlePooled => break,
                }
            }
        }

        fn sync_write_interest(&mut self, key: SlabKey, want: bool) {
            let Some(conn) = self.conns.get_mut(key) else {
                return;
            };
            if conn.write_interest == want {
                return;
            }
            if let (Some(fd), Some(fd_token)) = (conn.fd, conn.fd_token) {
                drop(self.reactor.set_write(fd, fd_token, want));
                conn.write_interest = want;
            }
        }

        pub(in crate::http_reactor) fn fail_conn(
            &mut self,
            key: SlabKey,
            error_kind: &str,
            message: String,
            is_timeout: bool,
        ) {
            if is_timeout {
                self.stats.timeouts.fetch_add(1, Ordering::Relaxed);
            }
            self.stats.errors.fetch_add(1, Ordering::Relaxed);
            let ids = self
                .conns
                .get(key)
                .and_then(|c| c.req.as_ref().map(|r| (r.id, r.flags.is_ws)));
            if let Some((id, is_ws)) = ids {
                self.emit(ClientEvent::Error {
                    req_id: if is_ws { 0 } else { id },
                    ws_id: if is_ws { id } else { 0 },
                    error_kind: error_kind.to_owned(),
                    message,
                });
            }
            self.close_conn(key);
        }
    }
}
