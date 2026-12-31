//! Per-connection state, `ReactorState` storage, idle keep-alive pool management,
//! and deadline arming for the non-blocking HTTP/1.1 + WebSocket client reactor.

#[cfg(unix)]
mod unix_state {
    use super::super::client_dns::DnsResolver;
    use super::super::client_engine::WAKE_TOKEN;
    use super::super::client_io::is_idle_socket_alive;
    use super::super::client_pool::{SharedClientEvents, push_client_events};
    use super::super::client_types::{
        ClientEvent, ClientPoolConfig, ClientStats, ConnPhase, HostKey, ResponseDelivery,
    };
    use super::super::parser::{HttpBodyDecoder, HttpHeadParser, HttpParserConfig};
    use super::super::slab::{
        ByteQueue, DeadlineHeap, IDLE_SHRINK_THRESHOLD, Slab, SlabKey, TimerKind,
    };
    use super::super::sys::{AsyncTlsStream, build_http_client_tls};
    use super::super::ws_codec::{Role, WsDecoder};
    use faber_channel_wire::reactor::Reactor;
    use faber_channel_wire::sys::close_fd;
    use rustls::ClientConfig;
    use std::collections::{HashMap, VecDeque};
    use std::io;
    use std::net::SocketAddr;
    use std::os::unix::io::RawFd;
    use std::sync::atomic::Ordering;
    use std::sync::{Arc, Condvar, Mutex};
    use std::time::{Duration, Instant};

    /// Compact per-request boolean flags split by lifecycle role.
    #[derive(Clone, Copy, Debug, Default)]
    pub(in crate::http_reactor) struct HttpFlags {
        pub streaming_body_open: bool,
        pub resp_keep_alive: bool,
        pub resp_until_eof: bool,
    }

    /// Compact per-request protocol and backpressure flags.
    #[derive(Clone, Copy, Debug, Default)]
    pub(in crate::http_reactor) struct ReqFlags {
        pub is_ws: bool,
        pub write_high_water_hit: bool,
        pub ws_close_sent: bool,
        pub http: HttpFlags,
    }

    /// Per-request mutable state carried by a [`ClientConn`].
    pub(in crate::http_reactor) struct ActiveReq {
        pub id: i64,
        pub flags: ReqFlags,
        pub method: String,
        pub delivery: ResponseDelivery,
        pub resp_status: u16,
        pub resp_headers: Vec<(String, String)>,
        pub resp_body: Vec<u8>,
        pub body_decoder: Option<HttpBodyDecoder>,
        pub ws_key: String,
        pub ws_decoder: Option<WsDecoder>,
        pub ws_pending_frames: Vec<u8>,
    }

    impl ActiveReq {
        pub(in crate::http_reactor) fn new_http(
            id: i64,
            method: String,
            delivery: ResponseDelivery,
            streaming_body_open: bool,
        ) -> Self {
            Self {
                id,
                flags: ReqFlags {
                    http: HttpFlags {
                        streaming_body_open,
                        ..HttpFlags::default()
                    },
                    ..ReqFlags::default()
                },
                method,
                delivery,
                resp_status: 0,
                resp_headers: Vec::new(),
                resp_body: Vec::new(),
                body_decoder: None,
                ws_key: String::new(),
                ws_decoder: None,
                ws_pending_frames: Vec::new(),
            }
        }

        pub(in crate::http_reactor) fn new_ws(id: i64, max_ws_message_bytes: usize) -> Self {
            Self {
                id,
                flags: ReqFlags {
                    is_ws: true,
                    ..ReqFlags::default()
                },
                method: "GET".to_owned(),
                delivery: ResponseDelivery::Buffered,
                resp_status: 0,
                resp_headers: Vec::new(),
                resp_body: Vec::new(),
                body_decoder: None,
                ws_key: String::new(),
                ws_decoder: Some(WsDecoder::new(Role::Client, max_ws_message_bytes)),
                ws_pending_frames: Vec::new(),
            }
        }
    }

    /// One pooled or active non-blocking client TCP/TLS connection.
    pub(in crate::http_reactor) struct ClientConn {
        pub fd: Option<RawFd>,
        pub fd_token: Option<u64>,
        pub tls: Option<AsyncTlsStream>,
        pub host_key: HostKey,
        pub phase: ConnPhase,
        pub write_interest: bool,
        pub read_buf: Vec<u8>,
        pub write_buf: ByteQueue,
        pub head_parser: HttpHeadParser,
        pub req: Option<ActiveReq>,
        pub connect_addrs: VecDeque<SocketAddr>,
    }

    impl ClientConn {
        pub(in crate::http_reactor) fn new(
            host_key: HostKey,
            parser_cfg: HttpParserConfig,
            req: ActiveReq,
        ) -> Self {
            Self {
                fd: None,
                fd_token: None,
                tls: None,
                host_key,
                phase: ConnPhase::ResolvingDns,
                write_interest: false,
                read_buf: Vec::new(),
                write_buf: ByteQueue::new(),
                head_parser: HttpHeadParser::new(parser_cfg),
                req: Some(req),
                connect_addrs: VecDeque::new(),
            }
        }

        pub(in crate::http_reactor) const fn is_secure(&self) -> bool {
            self.host_key.secure
        }

        pub(in crate::http_reactor) const fn parser_config(
            config: &ClientPoolConfig,
        ) -> HttpParserConfig {
            HttpParserConfig {
                max_header_bytes: config.max_header_bytes,
                max_body_bytes: config.max_body_bytes,
            }
        }
    }

    /// Event-loop state owned exclusively by the client reactor thread.
    pub(in crate::http_reactor) struct ReactorState {
        pub reactor: Reactor,
        pub conns: Slab<ClientConn>,
        pub timers: DeadlineHeap,
        pub idle_pools: HashMap<HostKey, VecDeque<SlabKey>>,
        pub req_index: HashMap<i64, SlabKey>,
        pub ws_index: HashMap<i64, SlabKey>,
        pub sock_tokens: HashMap<u64, SlabKey>,
        pub next_sock_token: u64,
        pub dns: DnsResolver,
        pub tls_config: Option<Arc<ClientConfig>>,
        pub config: ClientPoolConfig,
        pub stats: Arc<ClientStats>,
        pub event_queue: SharedClientEvents,
        pub pending_events: Vec<ClientEvent>,
    }

    impl ReactorState {
        pub(in crate::http_reactor) fn emit(&mut self, event: ClientEvent) {
            self.pending_events.push(event);
        }

        pub(in crate::http_reactor) fn flush_events(&mut self) {
            push_client_events(&self.event_queue, &mut self.pending_events);
        }

        pub(in crate::http_reactor) fn ensure_tls_config(
            &mut self,
        ) -> io::Result<Arc<ClientConfig>> {
            if let Some(cfg) = &self.tls_config {
                return Ok(Arc::clone(cfg));
            }
            let cfg = build_http_client_tls(self.config.ca_pem.as_deref())?;
            self.tls_config = Some(Arc::clone(&cfg));
            Ok(cfg)
        }

        pub(in crate::http_reactor) fn cancel_conn_timers(&mut self, token: u64) {
            for kind in [
                TimerKind::Handshake,
                TimerKind::ReadHeader,
                TimerKind::ReadBody,
                TimerKind::Write,
                TimerKind::Idle,
                TimerKind::Close,
            ] {
                self.timers.cancel(token, kind);
            }
        }

        fn remove_from_idle_pool(&mut self, host_key: &HostKey, target: SlabKey) {
            if let Some(queue) = self.idle_pools.get_mut(host_key) {
                queue.retain(|&k| k != target);
                if queue.is_empty() {
                    self.idle_pools.remove(host_key);
                }
            }
        }

        pub(in crate::http_reactor) fn alloc_sock_token(&mut self) -> u64 {
            loop {
                let token = self.next_sock_token;
                self.next_sock_token = self.next_sock_token.wrapping_add(1);
                if token != 0 && token != WAKE_TOKEN && !self.sock_tokens.contains_key(&token) {
                    return token;
                }
            }
        }

        fn retire_raw_socket(
            &mut self,
            fd: Option<RawFd>,
            tls: Option<AsyncTlsStream>,
            fd_token: Option<u64>,
            write_interest: bool,
        ) {
            if let Some(mut tls) = tls {
                tls.send_close_notify();
            }
            if let Some(fd_token) = fd_token {
                self.sock_tokens.remove(&fd_token);
                if write_interest && let Some(fd) = fd {
                    drop(self.reactor.set_write(fd, fd_token, false));
                }
            }
            if let Some(fd) = fd {
                self.reactor.del_read(fd);
                close_fd(fd);
            }
        }

        /// Unregister and close the active socket attached to `key` without closing the request.
        pub(in crate::http_reactor) fn retire_conn_socket(&mut self, key: SlabKey) {
            let Some(conn) = self.conns.get_mut(key) else {
                return;
            };
            let fd = conn.fd.take();
            let tls = conn.tls.take();
            let fd_token = conn.fd_token.take();
            let write_interest = conn.write_interest;
            conn.write_interest = false;
            self.retire_raw_socket(fd, tls, fd_token, write_interest);
        }

        pub(in crate::http_reactor) fn close_conn(&mut self, key: SlabKey) {
            let token = key.pack_token();
            self.cancel_conn_timers(token);
            let Some(mut conn) = self.conns.remove(key) else {
                return;
            };
            self.stats.active_conns.fetch_sub(1, Ordering::Relaxed);
            if conn.phase == ConnPhase::IdlePooled {
                self.stats.idle_conns.fetch_sub(1, Ordering::Relaxed);
                self.remove_from_idle_pool(&conn.host_key, key);
            }
            if conn.phase == ConnPhase::WebSocket {
                self.stats.ws_conns.fetch_sub(1, Ordering::Relaxed);
            }
            if let Some(req) = conn.req.take() {
                if req.flags.is_ws {
                    self.ws_index.remove(&req.id);
                } else {
                    self.req_index.remove(&req.id);
                    self.stats.in_flight_reqs.fetch_sub(1, Ordering::Relaxed);
                }
            }
            let fd = conn.fd.take();
            let tls = conn.tls.take();
            let fd_token = conn.fd_token.take();
            self.retire_raw_socket(fd, tls, fd_token, conn.write_interest);
        }

        pub(in crate::http_reactor) fn park_idle(&mut self, key: SlabKey) {
            let token = key.pack_token();
            self.cancel_conn_timers(token);
            let max_idle_per_host = self.config.max_idle_per_host;
            let max_total = self.config.max_total_conns;
            let idle_timeout_ms = self.config.idle_timeout_ms;
            let current_idle =
                usize::try_from(self.stats.idle_conns.load(Ordering::Relaxed).max(0))
                    .unwrap_or(usize::MAX);
            let can_pool = self.conns.get(key).is_some_and(|conn| {
                let host_idle = self.idle_pools.get(&conn.host_key).map_or(0, VecDeque::len);
                idle_timeout_ms > 0
                    && max_idle_per_host > 0
                    && host_idle < max_idle_per_host
                    && current_idle < max_total
                    && conn.fd.is_some()
                    && conn.read_buf.is_empty()
                    && conn.write_buf.is_empty()
            });
            if !can_pool {
                self.close_conn(key);
                return;
            }
            let Some(conn) = self.conns.get_mut(key) else {
                return;
            };
            if let Some(req) = conn.req.take() {
                self.req_index.remove(&req.id);
                self.stats.in_flight_reqs.fetch_sub(1, Ordering::Relaxed);
            }
            conn.head_parser.reset();
            conn.read_buf.clear();
            let target_cap = IDLE_SHRINK_THRESHOLD.min(conn.read_buf.capacity());
            conn.read_buf.shrink_to(target_cap);
            conn.write_buf.clear();
            if conn.write_interest
                && let (Some(fd), Some(fd_token)) = (conn.fd, conn.fd_token)
            {
                drop(self.reactor.set_write(fd, fd_token, false));
                conn.write_interest = false;
            }
            conn.phase = ConnPhase::IdlePooled;
            let host_key = conn.host_key.clone();
            self.idle_pools.entry(host_key).or_default().push_back(key);
            self.stats.idle_conns.fetch_add(1, Ordering::Relaxed);
            let deadline = Instant::now() + Duration::from_millis(idle_timeout_ms);
            self.timers.schedule(token, TimerKind::Idle, deadline);
        }

        pub(in crate::http_reactor) fn acquire_idle(
            &mut self,
            host_key: &HostKey,
        ) -> Option<SlabKey> {
            loop {
                let key = self.idle_pools.get_mut(host_key)?.pop_back()?;
                if self
                    .idle_pools
                    .get(host_key)
                    .is_some_and(VecDeque::is_empty)
                {
                    self.idle_pools.remove(host_key);
                }
                let token = key.pack_token();
                self.timers.cancel(token, TimerKind::Idle);
                let Some(conn) = self.conns.get(key) else {
                    continue;
                };
                if conn.phase != ConnPhase::IdlePooled {
                    continue;
                }
                let fd = conn.fd?;
                if is_idle_socket_alive(fd) {
                    self.stats.idle_conns.fetch_sub(1, Ordering::Relaxed);
                    self.stats.pool_hits.fetch_add(1, Ordering::Relaxed);
                    return Some(key);
                }
                // Stale keep-alive socket: evict immediately and try the next pooled socket.
                self.close_conn(key);
            }
        }

        fn evict_one_idle(&mut self) -> bool {
            let victim = self.idle_pools.values().find_map(VecDeque::front).copied();
            if let Some(key) = victim {
                self.close_conn(key);
                true
            } else {
                false
            }
        }

        pub(in crate::http_reactor) fn arm_http_deadlines(
            &mut self,
            token: u64,
            timeout_ms: Option<u64>,
            reused: bool,
        ) {
            let now = Instant::now();
            let header_ms = timeout_ms.map_or(self.config.header_timeout_ms, |ms| {
                ms.min(self.config.header_timeout_ms)
            });
            let body_ms = timeout_ms.unwrap_or(self.config.response_timeout_ms);
            if !reused {
                let connect_ms = timeout_ms.map_or(self.config.connect_timeout_ms, |ms| {
                    ms.min(self.config.connect_timeout_ms)
                });
                if connect_ms > 0 {
                    self.timers.schedule(
                        token,
                        TimerKind::Handshake,
                        now + Duration::from_millis(connect_ms),
                    );
                }
            }
            if header_ms > 0 {
                self.timers.schedule(
                    token,
                    TimerKind::ReadHeader,
                    now + Duration::from_millis(header_ms),
                );
            }
            if body_ms > 0 {
                self.timers.schedule(
                    token,
                    TimerKind::ReadBody,
                    now + Duration::from_millis(body_ms),
                );
            }
        }

        pub(in crate::http_reactor) fn check_conn_capacity(&mut self) -> bool {
            let active = usize::try_from(self.stats.active_conns.load(Ordering::Relaxed).max(0))
                .unwrap_or(usize::MAX);
            active < self.config.max_total_conns || self.evict_one_idle()
        }
    }
}

#[cfg(unix)]
pub(in crate::http_reactor) use unix_state::{ActiveReq, ClientConn, ReactorState};
