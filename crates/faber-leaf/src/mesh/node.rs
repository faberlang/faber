//! Mesh node initialization, reactor event loop, connection teardown, and thread spawn.

use super::types::{
    BestRoute, CALL_TTL, FIRST_CONN_TOKEN, InboundReq, LsaEntry, NodeCmd, NodeConn, NodeConnRole,
    NodeHandle, NodeStats, OutboundCall, READ_CHUNK_BYTES, SplicePeer, TOKEN_LISTENER, TOKEN_WAKE,
    push_node_event,
};
use crate::channel::conn::prepare_bind_path;
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_value_vec};
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::routing::{encode_lsa, fnv1a_64};
use faber_channel_wire::sys::{
    close_fd, current_uid, drain_wake, ignore_sigpipe, make_wake_pipe, set_nonblocking,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixListener;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

/// Reactor state owned exclusively by one mesh node background thread.
pub(super) struct NodeState {
    pub(super) my_id: u16,
    pub(super) my_uid: u32,
    pub(super) sock_path: Option<String>,
    pub(super) reactor: Reactor,
    pub(super) listener: UnixListener,
    pub(super) next_conn_id: u64,
    pub(super) conns: HashMap<u64, NodeConn>,
    pub(super) peer_to_conn: HashMap<u16, u64>,
    pub(super) pending_dials: HashSet<u16>,
    pub(super) desired_peers: HashMap<u16, String>,

    pub(super) local_routes: HashMap<String, u64>,
    pub(super) local_routes_sorted: Vec<String>,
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
    pub(super) inbound_reqs: HashMap<i64, InboundReq>,
    pub(super) local_loopback: HashMap<i64, i64>,
    pub(super) next_in_id: i64,

    pub(super) stats: NodeStats,
    pub(super) events: Arc<(Mutex<VecDeque<Value>>, Condvar)>,
    pub(super) pending_drops: Vec<u64>,
    pub(super) read_scratch: Vec<u8>,
    pub(super) more_reads_pending: bool,
    pub(super) stopping: bool,
}

impl NodeState {
    fn new(
        my_id: u16,
        sock_path: String,
        local_routes_list: Vec<String>,
        events: Arc<(Mutex<VecDeque<Value>>, Condvar)>,
    ) -> io::Result<Self> {
        let path = Path::new(&sock_path);
        prepare_bind_path(path)?;
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let listener = UnixListener::bind(path)?;
        drop(std::fs::set_permissions(
            path,
            std::fs::Permissions::from_mode(0o600),
        ));
        if let Err(err) = set_nonblocking(listener.as_raw_fd()) {
            drop(std::fs::remove_file(path));
            return Err(err);
        }
        let mut reactor = match Reactor::new() {
            Ok(r) => r,
            Err(err) => {
                drop(std::fs::remove_file(path));
                return Err(err);
            }
        };
        if let Err(err) = reactor.add_read(listener.as_raw_fd(), TOKEN_LISTENER) {
            drop(std::fs::remove_file(path));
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
                raw_payload: init_raw,
            },
        );

        let last_spf = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);

        Ok(Self {
            my_id,
            my_uid: current_uid(),
            sock_path: Some(sock_path),
            reactor,
            listener,
            next_conn_id: FIRST_CONN_TOKEN,
            conns: HashMap::new(),
            peer_to_conn: HashMap::new(),
            pending_dials: HashSet::new(),
            desired_peers: HashMap::new(),
            local_routes,
            local_routes_sorted,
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
            inbound_reqs: HashMap::new(),
            local_loopback: HashMap::new(),
            next_in_id: 1,
            stats: NodeStats::default(),
            events,
            pending_drops: Vec::new(),
            read_scratch: vec![0u8; READ_CHUNK_BYTES],
            more_reads_pending: false,
            stopping: false,
        })
    }

    pub(super) fn unlink_socket_once(&mut self) {
        if let Some(path) = self.sock_path.take() {
            drop(std::fs::remove_file(path));
        }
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

    pub(super) fn send_hello_admin_ack(&mut self, cid: u64) {
        let payload = encode_value_vec(&Value::Map(vec![
            ("kind".to_owned(), Value::Str("node".to_owned())),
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

        // O(affected): fail all in-flight outbound calls traversing this connection.
        for conv_id in conn.active_outbound {
            if let Some(call) = self.outbound_calls.remove(&(cid, conv_id)) {
                push_node_event(
                    &self.events,
                    Value::Map(vec![
                        ("kind".to_owned(), Value::Str("reply".to_owned())),
                        ("req_id".to_owned(), Value::Int(call.req_id)),
                        ("ok".to_owned(), Value::Bool(false)),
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
            self.inbound_reqs.remove(&in_id);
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
            NodeConnRole::ConnectingMesh { peer_id } => {
                self.pending_dials.remove(&peer_id);
            }
            NodeConnRole::Mesh { peer_id, .. } => {
                self.pending_dials.remove(&peer_id);
                if self.peer_to_conn.get(&peer_id) == Some(&cid) {
                    self.peer_to_conn.remove(&peer_id);
                    self.mark_my_lsa_dirty();
                }
            }
            NodeConnRole::PendingAccept | NodeConnRole::Admin => {}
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
                if let Some(NodeConnRole::ConnectingMesh { peer_id }) =
                    self.conns.get(&cid).map(|c| c.role.clone())
                {
                    if ev.is_writable() || ev.is_hup() || ev.is_readable() {
                        self.finish_connecting_mesh(cid, peer_id);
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
            self.drain_pending_drops();
            self.flush_ls_updates(false);
            if last_retry.elapsed() >= Duration::from_millis(10) {
                last_retry = Instant::now();
                self.retry_desired_peers();
                self.drain_pending_drops();
                self.flush_ls_updates(false);
            }
        }
        self.unlink_socket_once();
        close_fd(wake_rx);
    }
}

/// Spawn a standalone mesh node reactor thread bound to `sock_path`.
pub(super) fn spawn_node_instance(
    my_id: u16,
    sock_path: String,
    local_routes: Vec<String>,
) -> io::Result<Arc<NodeHandle>> {
    ignore_sigpipe();
    let (wake_rx, wake_tx) = make_wake_pipe()?;
    let (cmd_tx, cmd_rx) = mpsc::channel::<NodeCmd>();
    let events = Arc::new((Mutex::new(VecDeque::new()), Condvar::new()));
    let (ready_tx, ready_rx) = mpsc::channel::<io::Result<()>>();
    let ev_clone = Arc::clone(&events);

    std::thread::Builder::new()
        .name(format!("faber-mesh-n{my_id}"))
        .spawn(move || {
            let state = match NodeState::new(my_id, sock_path, local_routes, ev_clone) {
                Ok(mut s) => {
                    if let Err(err) = s.reactor.add_read(wake_rx, TOKEN_WAKE) {
                        s.unlink_socket_once();
                        close_fd(wake_rx);
                        drop(ready_tx.send(Err(err)));
                        return;
                    }
                    drop(ready_tx.send(Ok(())));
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
        Ok(Ok(())) => Ok(Arc::new(NodeHandle::new(cmd_tx, wake_tx, events))),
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
