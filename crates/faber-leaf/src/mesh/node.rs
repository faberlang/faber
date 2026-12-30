//! Mesh node initialization, reactor event loop, connection teardown, and thread spawn.

use super::types::{
    BestRoute, CALL_TTL, DesiredPeer, FIRST_CONN_TOKEN, InboundReq, LocalLoopbackStream, LsaEntry,
    NodeCmd, NodeConn, NodeConnRole, NodeHandle, NodeStats, OutboundCall, OutboundReplySink,
    OutboundStream, QueuedNodeEvent, SplicePeer, StreamTarget, TOKEN_LISTENER, TOKEN_WAKE,
    push_node_event,
};
use crate::channel::tls::{TlsClientBundle, TlsServerBundle};
use crate::channel::transport::{ResolvedEndpoint, TransportListener};
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_value_vec};
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::routing::{encode_lsa, fnv1a_64};
use faber_channel_wire::sys::{close_fd, current_uid, drain_wake, ignore_sigpipe, make_wake_pipe};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Inbound peer admission policy for a mesh listener.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PeerAdmission {
    /// Admit only peers registered in `desired_peers`.
    DesiredOnly,
    /// Admit any inbound peer passing transport/header authentication (e.g. relay hubs).
    Dynamic,
}

/// Opt-in admission for host-owned, single-reply message endpoints.
#[derive(Clone, Copy)]
pub(super) struct InboundLimits {
    pub per_connection: usize,
    pub global: usize,
    pub payload_bytes: usize,
}

/// Reactor state owned exclusively by one mesh node background thread.
pub(super) struct NodeState {
    pub(super) my_id: u16,
    pub(super) my_uid: u32,
    pub(super) reactor: Reactor,
    pub(super) listener: TransportListener,
    pub(super) tls_client: Option<TlsClientBundle>,
    pub(super) peer_admission: PeerAdmission,
    pub(super) inbound_limits: Option<InboundLimits>,
    pub(super) next_conn_id: u64,
    pub(super) conns: HashMap<u64, NodeConn>,
    pub(super) peer_to_conn: HashMap<u16, u64>,
    pub(super) pending_dials: HashSet<u16>,
    pub(super) desired_peers: HashMap<u16, DesiredPeer>,

    pub(super) local_routes: HashMap<String, u64>,
    pub(super) local_routes_sorted: Vec<String>,
    pub(super) local_endpoints: Vec<String>,
    pub(super) best_routes: HashMap<String, BestRoute>,

    // Link-State (OSPF-lite) database + reusable BFS scratch & coalescing timers
    pub(super) my_incarnation: u64,
    pub(super) my_lsa_seq: u64,
    pub(super) lsdb: HashMap<u16, LsaEntry>,
    pub(super) ls_dirty: bool,
    pub(super) my_lsa_dirty_since: Option<Instant>,
    pub(super) last_spf: Instant,
    pub(super) route_gen: u64,
    pub(super) bfs_dist: Vec<u32>,
    pub(super) bfs_fh: Vec<u32>,
    pub(super) bfs_visited: Vec<u16>,
    pub(super) bfs_queue: VecDeque<u16>,

    pub(super) splices: HashMap<(u64, u32), SplicePeer>,
    pub(super) outbound_calls: HashMap<(u64, u32), OutboundCall>,
    pub(super) outbound_streams: HashMap<(u64, u32), OutboundStream>,
    pub(super) stream_to_target: HashMap<i64, StreamTarget>,
    pub(super) inbound_reqs: HashMap<i64, InboundReq>,
    pub(super) local_loopback: HashMap<i64, OutboundReplySink>,
    pub(super) local_loopback_streams: HashMap<i64, LocalLoopbackStream>,
    pub(super) next_in_id: i64,
    pub(super) next_stream_id: i64,

    pub(super) stats: NodeStats,
    pub(super) events: Arc<(Mutex<VecDeque<QueuedNodeEvent>>, Condvar)>,
    pub(super) pending_drops: Vec<u64>,
    pub(super) more_reads_pending: bool,
    pub(super) stopping: bool,
}

/// Transport credentials and admission options for spawning a mesh node reactor.
struct NodeBindOptions {
    tls_server: Option<TlsServerBundle>,
    tls_client: Option<TlsClientBundle>,
    ws_headers: Vec<(String, String)>,
    peer_admission: PeerAdmission,
    inbound_limits: Option<InboundLimits>,
}

impl NodeState {
    fn new(
        my_id: u16,
        target: &ResolvedEndpoint,
        local_routes_list: Vec<String>,
        opts: NodeBindOptions,
        events: Arc<(Mutex<VecDeque<QueuedNodeEvent>>, Condvar)>,
    ) -> io::Result<Self> {
        let mut listener = TransportListener::bind(target, opts.tls_server, opts.ws_headers)?;
        let mut reactor = match Reactor::new() {
            Ok(r) => r,
            Err(err) => {
                listener.cleanup();
                return Err(err);
            }
        };
        if let Err(err) = reactor.add_read(listener.as_raw_fd(), TOKEN_LISTENER) {
            listener.cleanup();
            return Err(err);
        }

        let mut local_routes = HashMap::new();
        let mut local_routes_sorted = local_routes_list;
        local_routes_sorted.sort();
        local_routes_sorted.dedup();
        let mut best_routes = HashMap::new();
        for route in &local_routes_sorted {
            let sig = fnv1a_64(route);
            local_routes.insert(route.clone(), sig);
            best_routes.insert(
                route.clone(),
                BestRoute {
                    next_hop: None,
                    origin: my_id,
                    sig_hash: sig,
                    hops: 0,
                    route_gen: 1,
                },
            );
        }

        let my_incarnation = SystemTime::now().duration_since(UNIX_EPOCH).map_or(1, |d| {
            #[allow(clippy::cast_possible_truncation)]
            let ns = d.as_nanos() as u64;
            ns.max(1)
        });
        let init_raw = encode_lsa(my_id, my_incarnation, 1, &[], &local_routes_sorted);
        let mut lsdb = HashMap::new();
        lsdb.insert(
            my_id,
            LsaEntry {
                origin: my_id,
                incarnation: my_incarnation,
                seq: 1,
                neighbors: Vec::new(),
                routes: local_routes_sorted.clone(),
                endpoints: Vec::new(),
                raw_payload: init_raw,
            },
        );

        let last_spf = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);

        Ok(Self {
            my_id,
            my_uid: current_uid(),
            reactor,
            listener,
            tls_client: opts.tls_client,
            peer_admission: opts.peer_admission,
            inbound_limits: opts.inbound_limits,
            next_conn_id: FIRST_CONN_TOKEN,
            conns: HashMap::new(),
            peer_to_conn: HashMap::new(),
            pending_dials: HashSet::new(),
            desired_peers: HashMap::new(),
            local_routes,
            local_routes_sorted,
            local_endpoints: Vec::new(),
            best_routes,
            my_incarnation,
            my_lsa_seq: 1,
            lsdb,
            ls_dirty: false,
            my_lsa_dirty_since: None,
            last_spf,
            route_gen: 1,
            bfs_dist: Vec::new(),
            bfs_fh: Vec::new(),
            bfs_visited: Vec::new(),
            bfs_queue: VecDeque::new(),
            splices: HashMap::new(),
            outbound_calls: HashMap::new(),
            outbound_streams: HashMap::new(),
            stream_to_target: HashMap::new(),
            inbound_reqs: HashMap::new(),
            local_loopback: HashMap::new(),
            local_loopback_streams: HashMap::new(),
            next_in_id: 1,
            next_stream_id: 1,
            stats: NodeStats::default(),
            events,
            pending_drops: Vec::new(),
            more_reads_pending: false,
            stopping: false,
        })
    }

    pub(super) fn cleanup_listener(&mut self) {
        self.listener.cleanup();
    }

    pub(super) fn send_packet_to_cid(&mut self, cid: u64, bytes: Vec<u8>) {
        let ok = if let Some(conn) = self.conns.get_mut(&cid) {
            if conn.raw.closing {
                return;
            }
            conn.raw.queue_packet(bytes, &mut self.reactor)
        } else {
            return;
        };
        if !ok {
            self.pending_drops.push(cid);
        }
    }

    pub(super) fn send_frame_to_cid(&mut self, cid: u64, frame: &RawFrame) {
        let ok = if let Some(conn) = self.conns.get_mut(&cid) {
            if conn.raw.closing {
                return;
            }
            conn.raw.queue_frame(frame, &mut self.reactor)
        } else {
            return;
        };
        if !ok {
            self.pending_drops.push(cid);
        }
    }

    pub(super) fn drain_pending_drops(&mut self) {
        while let Some(cid) = self.pending_drops.pop() {
            if self.conns.contains_key(&cid) {
                self.drop_conn(cid);
            }
        }
    }

    pub(super) fn send_hello_mesh(&mut self, cid: u64) {
        let payload = encode_value_vec(&Value::Map(vec![
            ("kind".to_owned(), Value::Str("mesh".to_owned())),
            ("lsa_endpoints".to_owned(), Value::Int(1)),
            ("node_id".to_owned(), Value::Int(i64::from(self.my_id))),
        ]));
        let frame = RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload,
        };
        self.send_frame_to_cid(cid, &frame);
    }

    pub(super) fn send_error_frame(&mut self, cid: u64, conv_id: u32, hops: u8, msg: &str) {
        let frame = RawFrame {
            kind: FrameKind::Error,
            flags: FLAG_END_STREAM,
            ttl: CALL_TTL,
            hops,
            conv_id,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(&Value::Str(msg.to_owned())),
        };
        self.send_frame_to_cid(cid, &frame);
    }

    pub(super) fn drop_conn(&mut self, cid: u64) {
        let Some(conn) = self.conns.remove(&cid) else {
            return;
        };
        let fd = conn.raw.stream.as_raw_fd();
        self.reactor.del_read(fd);
        if conn.raw.write_armed {
            drop(self.reactor.set_write(fd, cid, false));
        }

        // O(affected): fail all in-flight outbound calls and streams traversing this connection.
        for conv_id in conn.active_outbound {
            if let Some(call) = self.outbound_calls.remove(&(cid, conv_id)) {
                self.deliver_outbound_err(call.sink, 0, "peer_disconnected");
            }
        }

        for conv_id in conn.active_outbound_streams {
            if let Some(st) = self.outbound_streams.remove(&(cid, conv_id)) {
                self.stream_to_target.remove(&st.stream_id);
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("error".to_owned())),
                        ("stream_id".to_owned(), Value::Int(st.stream_id)),
                        ("hops".to_owned(), Value::Int(0)),
                        (
                            "error".to_owned(),
                            Value::Str("peer_disconnected".to_owned()),
                        ),
                    ]),
                );
            }
        }

        for (_, in_id) in conn.active_inbound {
            if self.inbound_reqs.remove(&in_id).is_some() {
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("inbound_cancel".to_owned())),
                        ("in_id".to_owned(), Value::Int(in_id)),
                    ]),
                );
            }
        }

        // O(affected): tear down transit splices and notify the surviving end.
        let mut notify_peers = Vec::new();
        for conv_id in conn.active_splices {
            if let Some(sp) = self.splices.remove(&(cid, conv_id)) {
                self.splices.remove(&(sp.peer_cid, sp.peer_conv));
                if let Some(other) = self.conns.get_mut(&sp.peer_cid) {
                    other.active_splices.remove(&sp.peer_conv);
                    notify_peers.push((sp.peer_cid, sp.peer_conv));
                }
            }
        }
        for (peer_cid, peer_conv) in notify_peers {
            self.send_error_frame(peer_cid, peer_conv, 0, "peer_disconnected");
        }

        match conn.role {
            NodeConnRole::ConnectingMesh { peer_id, .. } => {
                self.pending_dials.remove(&peer_id);
            }
            NodeConnRole::Mesh { peer_id, .. } => {
                self.pending_dials.remove(&peer_id);
                if self.peer_to_conn.get(&peer_id) == Some(&cid) {
                    self.peer_to_conn.remove(&peer_id);
                    self.mark_my_lsa_dirty();
                }
            }
            NodeConnRole::PendingAccept => {}
        }
    }

    fn dispatch_event(&mut self, ev: &Event, wake_rx: i32, cmd_rx: &mpsc::Receiver<NodeCmd>) {
        match ev.token {
            TOKEN_WAKE => {
                drain_wake(wake_rx);
                while let Ok(cmd) = cmd_rx.try_recv() {
                    self.handle_cmd(cmd);
                    self.drain_pending_drops();
                    if self.stopping {
                        return;
                    }
                }
            }
            TOKEN_LISTENER => self.accept_pending(),
            cid => {
                if let Some(NodeConnRole::ConnectingMesh { peer_id, addr_idx }) =
                    self.conns.get(&cid).map(|c| c.role.clone())
                {
                    if ev.is_writable() || ev.is_hup() || ev.is_readable() {
                        self.finish_connecting_mesh(cid, peer_id, addr_idx);
                        self.drain_pending_drops();
                    }
                    return;
                }
                if ev.is_readable() {
                    self.read_conn(cid);
                    self.drain_pending_drops();
                }
                if ev.is_writable() && self.conns.contains_key(&cid) {
                    let ok = self
                        .conns
                        .get_mut(&cid)
                        .is_none_or(|c| c.raw.flush_nonblocking(&mut self.reactor));
                    if !ok {
                        self.drop_conn(cid);
                    }
                    self.drain_pending_drops();
                }
                if ev.is_hup() && self.conns.contains_key(&cid) {
                    self.read_conn(cid);
                    self.drain_pending_drops();
                    if self.conns.contains_key(&cid) {
                        self.drop_conn(cid);
                        self.drain_pending_drops();
                    }
                }
            }
        }
    }

    fn run(mut self, wake_rx: i32, cmd_rx: mpsc::Receiver<NodeCmd>) {
        let cmd_rx = cmd_rx;
        let mut evs: Vec<Event> = Vec::with_capacity(256);
        let mut last_retry = Instant::now();
        while !self.stopping {
            while let Ok(cmd) = cmd_rx.try_recv() {
                self.handle_cmd(cmd);
                self.drain_pending_drops();
                if self.stopping {
                    break;
                }
            }
            if self.stopping {
                break;
            }
            let wait_ms = if self.more_reads_pending { 0 } else { 10 };
            self.more_reads_pending = false;
            if self.reactor.wait(&mut evs, Some(wait_ms)).is_err() {
                break;
            }
            for ev in &evs {
                self.dispatch_event(ev, wake_rx, &cmd_rx);
                if self.stopping {
                    break;
                }
            }
            self.drain_buffered_reads();
            self.drain_pending_drops();
            self.flush_ls_updates(false);
            if last_retry.elapsed() >= Duration::from_millis(10) {
                last_retry = Instant::now();
                self.retry_desired_peers();
                self.drain_pending_drops();
                self.flush_ls_updates(false);
            }
        }
        self.cleanup_listener();
        close_fd(wake_rx);
    }

    fn drain_buffered_reads(&mut self) {
        let buffered: Vec<u64> = self
            .conns
            .iter()
            .filter(|(_, c)| c.raw.stream.has_buffered_read())
            .map(|(&cid, _)| cid)
            .collect();
        for cid in buffered {
            if self.conns.contains_key(&cid) {
                self.read_conn(cid);
                self.drain_pending_drops();
            }
        }
    }
}

/// Spawn a standalone mesh node reactor thread bound to pre-resolved `target`.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn spawn_node_instance(
    my_id: u16,
    target: ResolvedEndpoint,
    local_routes: Vec<String>,
    tls_server: Option<TlsServerBundle>,
    tls_client: Option<TlsClientBundle>,
) -> io::Result<Arc<NodeHandle>> {
    spawn_node_instance_with_options(
        my_id,
        target,
        local_routes,
        tls_server,
        tls_client,
        Vec::new(),
        false,
        None,
    )
}

/// Spawn a standalone mesh node reactor thread with optional WS headers and dynamic peer admission.
pub(super) fn spawn_node_instance_with_options(
    my_id: u16,
    target: ResolvedEndpoint,
    local_routes: Vec<String>,
    tls_server: Option<TlsServerBundle>,
    tls_client: Option<TlsClientBundle>,
    ws_headers: Vec<(String, String)>,
    accept_peers: bool,
    inbound_limits: Option<InboundLimits>,
) -> io::Result<Arc<NodeHandle>> {
    ignore_sigpipe();
    let (wake_rx, wake_tx) = make_wake_pipe()?;
    let (cmd_tx, cmd_rx) = mpsc::channel::<NodeCmd>();
    let events = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
    let (ready_tx, ready_rx) = mpsc::channel::<io::Result<String>>();
    let ev_clone = Arc::clone(&events);
    let has_tls_client = tls_client.is_some();

    let bind_opts = NodeBindOptions {
        tls_server,
        tls_client,
        ws_headers,
        inbound_limits,
        peer_admission: if accept_peers {
            PeerAdmission::Dynamic
        } else {
            PeerAdmission::DesiredOnly
        },
    };

    std::thread::Builder::new()
        .name(format!("faber-mesh-n{my_id}"))
        .spawn(move || {
            let state = match NodeState::new(my_id, &target, local_routes, bind_opts, ev_clone) {
                Ok(mut s) => {
                    if let Err(err) = s.reactor.add_read(wake_rx, TOKEN_WAKE) {
                        s.cleanup_listener();
                        close_fd(wake_rx);
                        drop(ready_tx.send(Err(err)));
                        return;
                    }
                    let bound = s.listener.bound_addr().to_owned();
                    drop(ready_tx.send(Ok(bound)));
                    s
                }
                Err(err) => {
                    close_fd(wake_rx);
                    drop(ready_tx.send(Err(err)));
                    return;
                }
            };
            state.run(wake_rx, cmd_rx);
        })?;

    match ready_rx.recv() {
        Ok(Ok(bound_addr)) => Ok(Arc::new(NodeHandle::new(
            cmd_tx,
            wake_tx,
            events,
            bound_addr,
            has_tls_client,
        ))),
        Ok(Err(err)) => {
            close_fd(wake_tx);
            Err(err)
        }
        Err(_) => {
            close_fd(wake_tx);
            Err(io::Error::other("mesh node thread exited during startup"))
        }
    }
}
