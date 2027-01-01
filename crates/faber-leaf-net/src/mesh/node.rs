//! Mesh node initialization, reactor event loop, connection teardown, and thread spawn.

use super::names::delivery::{internal_delivery_route, is_reserved_internal_delivery_route};
use super::names::publish::LocalNameState;
#[cfg(test)]
use super::ssh::client::TestSupervisorConfig;
use super::ssh::{
    LazySshSupervisor, SshIngressTable, SshLifecycleTable, SshPeerTarget, SshPolicyTable,
    SshSupervisorEvent, SshWakeCallback,
};
use super::types::{
    BestRoute, CALL_TTL, ConnProvenance, DesiredPeer, FIRST_CONN_TOKEN, InboundReq,
    LocalLoopbackStream, LsaEntry, NodeCmd, NodeConn, NodeConnRole, NodeEventQueue, NodeHandle,
    NodeStats, OutboundCall, OutboundReplySink, OutboundStream, SplicePeer, StreamTarget,
    TOKEN_LISTENER, TOKEN_WAKE, is_ssh_ingress_token, push_node_event,
};
use crate::channel::tls::{TlsClientBundle, TlsServerBundle};
use crate::channel::transport::{ResolvedEndpoint, TransportListener, TransportStream};
use crate::deadline_heap::DeadlineHeap;
use crate::reactor_wake::{CommandReceiver, DrainOutcome, wake_channel};
use crate::ready_queue::{ReadyQueue, ReadyToken};
use faber_channel_wire::protocol::{FLAG_END_STREAM, FrameKind, RawFrame, Value, encode_value_vec};
use faber_channel_wire::reactor::{Event, Reactor};
use faber_channel_wire::routing::{encode_lsa, fnv1a_64};
use faber_channel_wire::sys::{
    DEFAULT_UDS_BUF_BYTES, current_uid, ignore_sigpipe, tune_socket_buffers,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::io;
use std::os::unix::io::AsRawFd;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub(super) struct WorkerEventGuard(Arc<(Mutex<NodeEventQueue>, Condvar)>);

impl WorkerEventGuard {
    pub(super) fn new(events: Arc<(Mutex<NodeEventQueue>, Condvar)>) -> Self {
        Self(events)
    }
}

impl Drop for WorkerEventGuard {
    fn drop(&mut self) {
        let (lock, cv) = &*self.0;
        let mut batch = crate::readiness::WakeBatch::new();
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.close(
            Some("mesh worker exited unexpectedly".to_owned()),
            &mut batch,
        );
        cv.notify_all();
        drop(guard);
        batch.flush();
    }
}

const RETRY_PEERS_MS: u64 = 10;

/// Timer category tracked by [`NodeState::deadlines`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) enum MeshTimerKind {
    LsaFlush,
    SpfRecompute,
    RetryPeers,
    NameRenew,
    SshLifecycle,
}

pub(super) fn current_wall_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
pub(super) use crate::deadline_heap::duration_to_wait_ms as ceiling_wait_ms;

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
    pub(super) ssh_policies: SshPolicyTable,
    pub(super) ssh_ingress: SshIngressTable,
    pub(super) ssh_supervisor: LazySshSupervisor,
    pub(super) ssh_lifecycle: SshLifecycleTable,

    pub(super) local_routes: HashMap<String, u64>,
    pub(super) local_routes_sorted: Vec<String>,
    pub(super) local_endpoints: Vec<String>,
    pub(super) best_routes: HashMap<String, BestRoute>,
    pub(super) names: LocalNameState,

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
    pub(super) events: Arc<(Mutex<NodeEventQueue>, Condvar)>,
    pub(super) pending_drops: Vec<u64>,
    pub(super) buffered_reads: ReadyQueue<u64>,
    buffered_batch: Vec<ReadyToken>,
    pub(super) deadlines: DeadlineHeap<u8, MeshTimerKind>,
    pub(super) lsa_timer_armed: bool,
    pub(super) spf_timer_armed: bool,
    pub(super) retry_timer_armed: bool,
    pub(super) name_renew_timer_armed: bool,
    pub(super) name_renew_scheduled_at: Option<Instant>,
    pub(super) ssh_lifecycle_timer_armed: bool,
    pub(super) ssh_lifecycle_scheduled_at: Option<Instant>,
    pub(super) stopping: bool,
}

/// Transport credentials and admission options for spawning a mesh node reactor.
struct NodeBindOptions {
    tls_server: Option<TlsServerBundle>,
    tls_client: Option<TlsClientBundle>,
    ws_headers: Vec<(String, String)>,
    peer_admission: PeerAdmission,
    inbound_limits: Option<InboundLimits>,
    ssh_wake: Option<SshWakeCallback>,
    #[cfg(test)]
    ssh_test_config: Option<TestSupervisorConfig>,
    #[cfg(test)]
    ssh_lifecycle_config: Option<super::ssh::SshLifecycleConfig>,
}

impl NodeState {
    #[cfg(test)]
    pub(super) fn new_for_test(my_id: u16, target: &ResolvedEndpoint) -> io::Result<Self> {
        let events = Arc::new((Mutex::new(NodeEventQueue::default()), Condvar::new()));
        Self::new(
            my_id,
            target,
            Vec::new(),
            NodeBindOptions {
                tls_server: None,
                tls_client: None,
                ws_headers: Vec::new(),
                peer_admission: PeerAdmission::Dynamic,
                inbound_limits: None,
                ssh_wake: None,
                ssh_test_config: None,
                ssh_lifecycle_config: None,
            },
            events,
        )
    }

    fn new(
        my_id: u16,
        target: &ResolvedEndpoint,
        local_routes_list: Vec<String>,
        opts: NodeBindOptions,
        events: Arc<(Mutex<NodeEventQueue>, Condvar)>,
    ) -> io::Result<Self> {
        for route in &local_routes_list {
            if is_reserved_internal_delivery_route(route) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "reserved internal delivery route cannot be registered",
                ));
            }
        }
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
                names_record: None,
                raw_payload: init_raw,
            },
        );

        let last_spf = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);

        #[cfg(not(test))]
        let ssh_supervisor = LazySshSupervisor::new(opts.ssh_wake);
        #[cfg(test)]
        let ssh_supervisor = match opts.ssh_test_config {
            Some(cfg) => LazySshSupervisor::with_test_config(opts.ssh_wake, cfg),
            None => LazySshSupervisor::new(opts.ssh_wake),
        };

        #[cfg(not(test))]
        let ssh_lifecycle = SshLifecycleTable::new();
        #[cfg(test)]
        let ssh_lifecycle = match opts.ssh_lifecycle_config {
            Some(cfg) => SshLifecycleTable::with_config(cfg),
            None => SshLifecycleTable::new(),
        };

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
            ssh_policies: SshPolicyTable::new(),
            ssh_ingress: SshIngressTable::new(),
            ssh_supervisor,
            ssh_lifecycle,
            local_routes,
            local_routes_sorted,
            local_endpoints: Vec::new(),
            best_routes,
            names: LocalNameState::new(),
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
            buffered_reads: ReadyQueue::new(),
            buffered_batch: Vec::new(),
            deadlines: DeadlineHeap::new(),
            lsa_timer_armed: false,
            spf_timer_armed: false,
            retry_timer_armed: false,
            name_renew_timer_armed: false,
            name_renew_scheduled_at: None,
            ssh_lifecycle_timer_armed: false,
            ssh_lifecycle_scheduled_at: None,
            stopping: false,
        })
    }

    pub(super) fn local_internal_delivery_route(&self) -> Option<String> {
        self.names
            .is_enabled()
            .then(|| internal_delivery_route(self.my_id, self.my_incarnation))
    }

    pub(in crate::mesh) fn is_hello_authorized(
        &self,
        peer_id: u16,
        provenance: ConnProvenance,
    ) -> bool {
        self.ssh_policies
            .validate_hello_provenance(peer_id, provenance)
    }

    pub(super) fn register_conn(&mut self, mut conn: NodeConn) -> u64 {
        let cid = conn.raw.id;
        conn.buffered_read_token = self.buffered_reads.register(cid);
        self.conns.insert(cid, conn);
        cid
    }

    pub(super) fn mark_buffered_read_ready(&mut self, cid: u64) -> bool {
        let Some(token) = self.conns.get(&cid).and_then(|c| c.buffered_read_token) else {
            return false;
        };
        self.buffered_reads.mark_ready(token)
    }

    pub(super) fn cleanup_listener(&mut self) {
        self.listener.cleanup();
        self.ssh_ingress.unregister_and_clear(&mut self.reactor);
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
        let _sent = self.try_send_frame_to_cid(cid, frame);
    }

    pub(super) fn try_send_frame_to_cid(&mut self, cid: u64, frame: &RawFrame) -> bool {
        let ok = if let Some(conn) = self.conns.get_mut(&cid) {
            if conn.raw.closing {
                return false;
            }
            conn.raw.queue_frame(frame, &mut self.reactor)
        } else {
            return false;
        };
        if !ok {
            self.pending_drops.push(cid);
        }
        ok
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
            ("lsa_names".to_owned(), Value::Int(1)),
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
        let _sent = self.try_send_error_frame(cid, conv_id, hops, msg);
    }

    pub(super) fn try_send_error_frame(
        &mut self,
        cid: u64,
        conv_id: u32,
        hops: u8,
        msg: &str,
    ) -> bool {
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
        self.try_send_frame_to_cid(cid, &frame)
    }

    fn has_pending_dial_conn(&self, peer_id: u16) -> bool {
        self.conns.values().any(|conn| {
            matches!(
                conn.role,
                NodeConnRole::ConnectingMesh { peer_id: p, .. }
                    | NodeConnRole::Mesh {
                        peer_id: p,
                        handshake_done: false,
                    } if p == peer_id
            )
        })
    }

    pub(super) fn drop_conn(&mut self, cid: u64) {
        let Some(conn) = self.conns.remove(&cid) else {
            return;
        };
        if let Some(token) = conn.buffered_read_token {
            self.buffered_reads.unregister(token);
        }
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

        if matches!(conn.provenance, ConnProvenance::SshIngress { .. })
            && self.ssh_lifecycle.on_ingress_dropped(cid)
        {
            self.sync_ssh_lifecycle_timer();
        }

        match conn.role {
            NodeConnRole::ConnectingMesh { peer_id, .. } => {
                if !self.has_pending_dial_conn(peer_id) {
                    self.pending_dials.remove(&peer_id);
                }
                self.sync_retry_timer(Instant::now());
            }
            NodeConnRole::Mesh {
                peer_id,
                handshake_done,
            } => {
                if !handshake_done && !self.has_pending_dial_conn(peer_id) {
                    self.pending_dials.remove(&peer_id);
                }
                if self.peer_to_conn.get(&peer_id) == Some(&cid) {
                    self.peer_to_conn.remove(&peer_id);
                    self.mark_my_lsa_dirty();
                }
                self.sync_retry_timer(Instant::now());
            }
            NodeConnRole::PendingAccept => {}
        }

        if let ConnProvenance::SshDial {
            peer_id,
            generation,
            attempt_id,
        } = conn.provenance
            && !self
                .conns
                .values()
                .any(|other| other.provenance == conn.provenance)
        {
            if !self.stopping {
                let policy_matches = self.ssh_policies.get(peer_id).is_some_and(|policy| {
                    matches!(policy.target, SshPeerTarget::Dial(_))
                        && policy.generation == generation
                });
                if policy_matches {
                    self.on_ssh_dial_attempt_ended(
                        peer_id,
                        generation,
                        attempt_id,
                        Some(cid),
                        Instant::now(),
                    );
                } else {
                    let _cancelled = self.ssh_supervisor.cancel(attempt_id);
                }
            }
        }
    }

    pub(super) fn sync_retry_timer(&mut self, now: Instant) {
        let needs_retry = self.desired_peers.iter().any(|(&pid, desired)| {
            self.should_dial(pid, &desired.target)
                && !self.peer_to_conn.contains_key(&pid)
                && !self.pending_dials.contains(&pid)
        });
        if needs_retry {
            if !self.retry_timer_armed {
                self.deadlines.schedule(
                    0u8,
                    MeshTimerKind::RetryPeers,
                    now + Duration::from_millis(RETRY_PEERS_MS),
                );
                self.retry_timer_armed = true;
            }
        } else if self.retry_timer_armed {
            self.deadlines.cancel(0u8, MeshTimerKind::RetryPeers);
            self.retry_timer_armed = false;
        }
    }

    pub(super) fn sync_name_renew_timer(&mut self) {
        if let Some(due) = self.names.renewal_due() {
            if !self.name_renew_timer_armed || self.name_renew_scheduled_at != Some(due) {
                if self.name_renew_timer_armed {
                    self.deadlines.cancel(0u8, MeshTimerKind::NameRenew);
                }
                self.deadlines.schedule(0u8, MeshTimerKind::NameRenew, due);
                self.name_renew_timer_armed = true;
                self.name_renew_scheduled_at = Some(due);
            }
        } else if self.name_renew_timer_armed {
            self.deadlines.cancel(0u8, MeshTimerKind::NameRenew);
            self.name_renew_timer_armed = false;
            self.name_renew_scheduled_at = None;
        }
    }

    pub(super) fn sync_ssh_lifecycle_timer(&mut self) {
        if let Some(due) = self.ssh_lifecycle.next_deadline() {
            if !self.ssh_lifecycle_timer_armed || self.ssh_lifecycle_scheduled_at != Some(due) {
                if self.ssh_lifecycle_timer_armed {
                    self.deadlines.cancel(0u8, MeshTimerKind::SshLifecycle);
                }
                self.deadlines
                    .schedule(0u8, MeshTimerKind::SshLifecycle, due);
                self.ssh_lifecycle_timer_armed = true;
                self.ssh_lifecycle_scheduled_at = Some(due);
            }
        } else if self.ssh_lifecycle_timer_armed {
            self.deadlines.cancel(0u8, MeshTimerKind::SshLifecycle);
            self.ssh_lifecycle_timer_armed = false;
            self.ssh_lifecycle_scheduled_at = None;
        }
    }

    pub(super) fn next_wait_ms(&mut self, now: Instant) -> Option<u64> {
        if self.buffered_reads.has_ready() {
            return Some(0);
        }
        self.deadlines.next_wait_ms(now)
    }

    pub(super) fn fire_expired_timers(&mut self, now: Instant) {
        self.fire_expired_timers_at(now, current_wall_ms());
    }

    pub(super) fn fire_expired_timers_at(&mut self, now_mono: Instant, now_wall_ms: u64) {
        let expired = self.deadlines.pop_expired(now_mono);
        if expired.is_empty() {
            return;
        }
        let mut run_ls = false;
        let mut run_retry = false;
        let mut run_name_renew = false;
        let mut run_ssh_lifecycle = false;
        for (_, kind) in expired {
            match kind {
                MeshTimerKind::LsaFlush => {
                    self.lsa_timer_armed = false;
                    run_ls = true;
                }
                MeshTimerKind::SpfRecompute => {
                    self.spf_timer_armed = false;
                    run_ls = true;
                }
                MeshTimerKind::RetryPeers => {
                    self.retry_timer_armed = false;
                    run_retry = true;
                }
                MeshTimerKind::NameRenew => {
                    self.name_renew_timer_armed = false;
                    self.name_renew_scheduled_at = None;
                    run_name_renew = true;
                }
                MeshTimerKind::SshLifecycle => {
                    self.ssh_lifecycle_timer_armed = false;
                    self.ssh_lifecycle_scheduled_at = None;
                    run_ssh_lifecycle = true;
                }
            }
        }
        if run_ls {
            self.flush_ls_updates_at(false, now_mono, now_wall_ms);
            self.sync_ls_timers();
        }
        if run_name_renew
            && self.names.is_active()
            && self.names.renewal_due().is_none_or(|due| due <= now_mono)
        {
            self.originate_my_lsa_at(None, now_mono, now_wall_ms);
            self.sync_ls_timers();
        }
        if run_retry {
            self.retry_desired_peers();
            self.drain_pending_drops();
            self.flush_ls_updates_at(false, now_mono, now_wall_ms);
            self.sync_ls_timers();
            self.sync_retry_timer(now_mono);
        }
        if run_ssh_lifecycle {
            self.run_ssh_lifecycle_tick(now_mono);
            self.drain_pending_drops();
            self.flush_ls_updates_at(false, now_mono, now_wall_ms);
            self.sync_ls_timers();
        }
    }

    pub(super) fn run_ssh_lifecycle_tick(&mut self, now: Instant) {
        let actions = self.ssh_lifecycle.take_expired(now);
        for cid in actions.expired_ingress_cids {
            if self
                .conns
                .get(&cid)
                .is_some_and(|conn| conn.role == NodeConnRole::PendingAccept)
            {
                self.drop_conn(cid);
            }
        }
        for (peer_id, generation, attempt_id, cid) in actions.expired_dial_attempts {
            self.retire_expired_ssh_dial_attempt(peer_id, generation, attempt_id, cid);
        }
        for (peer_id, generation) in actions.due_retries {
            self.launch_due_ssh_retry(peer_id, generation, now);
        }
        self.sync_ssh_lifecycle_timer();
    }

    fn retire_expired_ssh_dial_attempt(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        cid: Option<u64>,
    ) {
        let policy_matches = !self.stopping
            && self.ssh_policies.get(peer_id).is_some_and(|policy| {
                matches!(policy.target, SshPeerTarget::Dial(_)) && policy.generation == generation
            });
        if !policy_matches {
            return;
        }
        self.ssh_policies.clear_attempt(peer_id, attempt_id);
        let _cancelled = self.ssh_supervisor.cancel(attempt_id);
        let expected_prov = ConnProvenance::SshDial {
            peer_id,
            generation,
            attempt_id,
        };
        if let Some(target_cid) = cid
            && self
                .conns
                .get(&target_cid)
                .is_some_and(|conn| conn.provenance == expected_prov)
        {
            self.drop_conn(target_cid);
        }
        let extra_cids: Vec<u64> = self
            .conns
            .iter()
            .filter_map(|(&c, conn)| (conn.provenance == expected_prov).then_some(c))
            .collect();
        for c in extra_cids {
            self.drop_conn(c);
        }
    }

    fn launch_due_ssh_retry(&mut self, peer_id: u16, generation: u64, now: Instant) {
        if self.stopping || self.peer_to_conn.contains_key(&peer_id) {
            return;
        }
        let Some(profile) = self.ssh_policies.get(peer_id).and_then(|policy| {
            if policy.generation == generation && policy.active_attempt_id.is_none() {
                match &policy.target {
                    SshPeerTarget::Dial(profile) => Some(profile.clone()),
                    SshPeerTarget::Ingress { .. } => None,
                }
            } else {
                None
            }
        }) else {
            return;
        };
        let Some((alloc_gen, attempt_id)) = self.ssh_policies.allocate_attempt(peer_id) else {
            return;
        };
        if alloc_gen != generation {
            return;
        }
        let connect_timeout_secs = profile.connect_timeout_secs();
        if self
            .ssh_supervisor
            .launch(peer_id, generation, attempt_id, profile)
            .is_ok()
        {
            let deadline = self
                .ssh_lifecycle
                .dial_deadline_at(connect_timeout_secs, now);
            self.ssh_lifecycle
                .on_dial_launched(peer_id, generation, attempt_id, deadline);
        } else {
            self.ssh_policies.clear_attempt(peer_id, attempt_id);
            let _recorded = self
                .ssh_lifecycle
                .on_dial_failed(peer_id, generation, attempt_id, now);
        }
    }

    pub(super) fn on_ssh_dial_attempt_ended(
        &mut self,
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
        dropped_cid: Option<u64>,
        now: Instant,
    ) {
        let policy_matches = !self.stopping
            && self.ssh_policies.get(peer_id).is_some_and(|policy| {
                matches!(policy.target, SshPeerTarget::Dial(_)) && policy.generation == generation
            });
        if !policy_matches {
            return;
        }
        self.ssh_policies.clear_attempt(peer_id, attempt_id);
        let newly_recorded = self
            .ssh_lifecycle
            .on_dial_failed(peer_id, generation, attempt_id, now);
        if newly_recorded {
            let _cancelled = self.ssh_supervisor.cancel(attempt_id);
            self.sync_ssh_lifecycle_timer();
        }
        if dropped_cid.is_none() {
            let expected_prov = ConnProvenance::SshDial {
                peer_id,
                generation,
                attempt_id,
            };
            let matching_cids: Vec<u64> = self
                .conns
                .iter()
                .filter_map(|(&cid, conn)| (conn.provenance == expected_prov).then_some(cid))
                .collect();
            for cid in matching_cids {
                self.drop_conn(cid);
            }
        }
    }

    pub(super) fn teardown_connections_and_ssh(&mut self) {
        // 1. Disarm SSH lifecycle and all pending deadlines.
        self.ssh_lifecycle.clear();
        self.sync_ssh_lifecycle_timer();
        self.deadlines = DeadlineHeap::new();
        self.lsa_timer_armed = false;
        self.spf_timer_armed = false;
        self.retry_timer_armed = false;
        self.name_renew_timer_armed = false;
        self.name_renew_scheduled_at = None;

        // 2. Unregister and clean up peer-specific SSH ingress listeners.
        self.ssh_ingress.unregister_and_clear(&mut self.reactor);

        // 3. Clear policies and desired peers before dropping connections so
        //    connection teardown emits single terminal errors without re-arming timers.
        self.ssh_policies.clear();
        self.desired_peers.clear();
        self.pending_dials.clear();

        let cids: Vec<u64> = self.conns.keys().copied().collect();
        for cid in cids {
            self.drop_conn(cid);
        }
        let pending_local: Vec<OutboundReplySink> =
            self.local_loopback.drain().map(|(_, sink)| sink).collect();
        for sink in pending_local {
            self.deliver_outbound_err(sink, 0, "peer_disconnected");
        }
        let pending_streams: Vec<i64> = self
            .local_loopback_streams
            .drain()
            .map(|(_, ls)| ls.stream_id)
            .collect();
        for stream_id in pending_streams {
            self.stream_to_target.remove(&stream_id);
            push_node_event(
                &self.events,
                Value::Map(vec![
                    ("kind".to_owned(), Value::Str("error".to_owned())),
                    ("stream_id".to_owned(), Value::Int(stream_id)),
                    ("hops".to_owned(), Value::Int(0)),
                    (
                        "error".to_owned(),
                        Value::Str("peer_disconnected".to_owned()),
                    ),
                ]),
            );
        }

        // 4. Terminate and reap every owned SSH child process.
        self.ssh_supervisor.shutdown();
    }

    fn drain_commands(
        &mut self,
        cmd_rx: &mut CommandReceiver<NodeCmd>,
        saw_wake: bool,
        wake_registered: &mut bool,
    ) -> bool {
        let outcome = cmd_rx.drain_commands(saw_wake, |cmd| {
            if self.stopping {
                return;
            }
            self.handle_cmd(cmd);
            self.drain_pending_drops();
        });
        if outcome == DrainOutcome::WakePipeClosed && *wake_registered {
            if let Some(fd) = cmd_rx.read_fd() {
                self.reactor.del_read(fd);
            }
            *wake_registered = false;
        }
        self.stopping || outcome == DrainOutcome::Closed
    }

    pub(super) fn drain_ssh_events(&mut self) {
        if !self.ssh_supervisor.is_running() {
            return;
        }
        loop {
            match self.ssh_supervisor.try_recv() {
                Ok(event) => {
                    self.handle_ssh_event(event);
                    self.drain_pending_drops();
                }
                Err(mpsc::TryRecvError::Empty | mpsc::TryRecvError::Disconnected) => break,
            }
        }
    }

    #[cfg(test)]
    pub(super) fn handle_ssh_event_for_test(&mut self, event: SshSupervisorEvent) {
        self.handle_ssh_event(event);
        self.drain_pending_drops();
    }

    fn handle_ssh_event(&mut self, event: SshSupervisorEvent) {
        let now = Instant::now();
        match event {
            SshSupervisorEvent::Started {
                peer_id,
                generation,
                attempt_id,
                stream,
            } => {
                let is_current = !self.stopping
                    && self.ssh_policies.get(peer_id).is_some_and(|policy| {
                        matches!(policy.target, SshPeerTarget::Dial(_))
                            && policy.generation == generation
                            && policy.active_attempt_id == Some(attempt_id)
                    });
                if !is_current {
                    drop(stream);
                    let _cancelled = self.ssh_supervisor.cancel(attempt_id);
                    return;
                }
                tune_socket_buffers(stream.as_raw_fd(), DEFAULT_UDS_BUF_BYTES);
                let installed = self.install_outbound_mesh_stream(
                    peer_id,
                    TransportStream::Unix(stream),
                    ConnProvenance::SshDial {
                        peer_id,
                        generation,
                        attempt_id,
                    },
                );
                if let Some(cid) = installed {
                    self.ssh_lifecycle
                        .on_dial_stream_attached(peer_id, generation, attempt_id, cid);
                } else {
                    self.on_ssh_dial_attempt_ended(peer_id, generation, attempt_id, None, now);
                }
            }
            SshSupervisorEvent::Failed {
                peer_id,
                generation,
                attempt_id,
                reason: _,
            }
            | SshSupervisorEvent::Exited {
                peer_id,
                generation,
                attempt_id,
                ..
            } => {
                self.on_ssh_dial_attempt_ended(peer_id, generation, attempt_id, None, now);
            }
        }
    }

    #[cfg(test)]
    pub(in crate::mesh) fn dispatch_event_for_test(&mut self, ev: &Event) {
        self.dispatch_event(ev);
    }

    fn dispatch_event(&mut self, ev: &Event) {
        if ev.token == TOKEN_LISTENER {
            self.accept_pending();
            return;
        }
        if is_ssh_ingress_token(ev.token) {
            self.accept_ssh_ingress(ev.token);
            return;
        }
        let cid = ev.token;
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
            self.flush_conn(cid);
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

    #[cfg(test)]
    pub(super) fn run_for_test(self, cmd_rx: &mut CommandReceiver<NodeCmd>) {
        self.run(cmd_rx);
    }

    fn run(mut self, cmd_rx: &mut CommandReceiver<NodeCmd>) {
        let mut evs: Vec<Event> = Vec::with_capacity(256);
        let mut wake_registered = true;
        let mut failure = None;
        while !self.stopping {
            if self.drain_commands(cmd_rx, false, &mut wake_registered) {
                break;
            }
            self.drain_ssh_events();
            self.drain_pending_drops();
            if self.stopping {
                break;
            }
            self.fire_expired_timers(Instant::now());
            let deadline_timeout = if cmd_rx.is_pending() {
                Some(0)
            } else {
                self.next_wait_ms(Instant::now())
            };
            let wait_ms = if wake_registered {
                deadline_timeout
            } else {
                // Wake fd is deregistered after EOF to avoid hot-spinning; poll
                // at a bounded interval so future commands and close still progress.
                Some(deadline_timeout.map_or(50, |ms| ms.min(50)))
            };
            if let Err(err) = self.reactor.wait(&mut evs, wait_ms) {
                failure = Some(format!("mesh worker reactor failed: {err}"));
                break;
            }
            for ev in &evs {
                if ev.token == TOKEN_WAKE {
                    if self.drain_commands(cmd_rx, true, &mut wake_registered) {
                        self.stopping = true;
                        break;
                    }
                    self.drain_ssh_events();
                    self.drain_pending_drops();
                    continue;
                }
                self.dispatch_event(ev);
                if self.stopping {
                    break;
                }
            }
            if self.stopping {
                break;
            }
            self.drain_buffered_reads();
            self.drain_pending_drops();
            self.flush_ls_updates(false);
            self.fire_expired_timers(Instant::now());
        }
        if !self.stopping {
            self.teardown_connections_and_ssh();
        }
        self.ssh_supervisor.shutdown();
        if wake_registered && let Some(fd) = cmd_rx.read_fd() {
            self.reactor.del_read(fd);
        }
        self.cleanup_listener();
        cmd_rx.close_read_fd();
        if let Some(message) = failure {
            let (lock, cv) = &*self.events;
            let mut batch = crate::readiness::WakeBatch::new();
            let mut guard = lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.close(Some(message), &mut batch);
            cv.notify_all();
            drop(guard);
            batch.flush();
        }
    }

    pub(super) fn drain_buffered_reads(&mut self) {
        let max_items = self.buffered_reads.ready_len();
        if max_items == 0 {
            return;
        }
        let mut batch = std::mem::take(&mut self.buffered_batch);
        batch.clear();
        self.buffered_reads.drain_ready(max_items, &mut batch);
        for token in batch.drain(..) {
            if self.stopping {
                break;
            }
            let Some(&cid) = self.buffered_reads.get(token) else {
                continue;
            };
            if !self.conns.contains_key(&cid) {
                continue;
            }
            let still_ready = self.read_conn_continuation(cid);
            self.drain_pending_drops();
            self.buffered_reads
                .finish_turn(token, still_ready && self.conns.contains_key(&cid));
        }
        self.buffered_batch = batch;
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
    spawn_node_instance_inner(
        my_id,
        target,
        local_routes,
        tls_server,
        tls_client,
        ws_headers,
        accept_peers,
        inbound_limits,
        #[cfg(test)]
        None,
        #[cfg(test)]
        None,
    )
}

#[cfg(test)]
pub(super) fn spawn_node_instance_with_ssh_test_config(
    my_id: u16,
    target: ResolvedEndpoint,
    local_routes: Vec<String>,
    accept_peers: bool,
    ssh_test_config: TestSupervisorConfig,
) -> io::Result<Arc<NodeHandle>> {
    spawn_node_instance_inner(
        my_id,
        target,
        local_routes,
        None,
        None,
        Vec::new(),
        accept_peers,
        None,
        Some(ssh_test_config),
        None,
    )
}

#[cfg(test)]
pub(super) fn spawn_node_instance_with_ssh_lifecycle_test_config(
    my_id: u16,
    target: ResolvedEndpoint,
    local_routes: Vec<String>,
    accept_peers: bool,
    ssh_test_config: TestSupervisorConfig,
    ssh_lifecycle_config: super::ssh::SshLifecycleConfig,
) -> io::Result<Arc<NodeHandle>> {
    spawn_node_instance_inner(
        my_id,
        target,
        local_routes,
        None,
        None,
        Vec::new(),
        accept_peers,
        None,
        Some(ssh_test_config),
        Some(ssh_lifecycle_config),
    )
}

#[allow(clippy::too_many_arguments)]
fn spawn_node_instance_inner(
    my_id: u16,
    target: ResolvedEndpoint,
    local_routes: Vec<String>,
    tls_server: Option<TlsServerBundle>,
    tls_client: Option<TlsClientBundle>,
    ws_headers: Vec<(String, String)>,
    accept_peers: bool,
    inbound_limits: Option<InboundLimits>,
    #[cfg(test)] ssh_test_config: Option<TestSupervisorConfig>,
    #[cfg(test)] ssh_lifecycle_config: Option<super::ssh::SshLifecycleConfig>,
) -> io::Result<Arc<NodeHandle>> {
    ignore_sigpipe();
    let (cmd_sender, mut cmd_rx) = wake_channel::<NodeCmd>()?;
    let events = Arc::new((Mutex::new(NodeEventQueue::default()), Condvar::new()));
    let (ready_tx, ready_rx) = mpsc::channel::<io::Result<String>>();
    let ev_clone = Arc::clone(&events);
    let has_tls_client = tls_client.is_some();
    let wake_notifier = cmd_sender.wake().clone();
    let ssh_wake: SshWakeCallback = Arc::new(move || {
        let _woke = wake_notifier.notify();
    });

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
        ssh_wake: Some(ssh_wake),
        #[cfg(test)]
        ssh_test_config,
        #[cfg(test)]
        ssh_lifecycle_config,
    };

    let spawn_res = std::thread::Builder::new()
        .name(format!("faber-mesh-n{my_id}"))
        .spawn(move || {
            let _event_guard = WorkerEventGuard::new(Arc::clone(&ev_clone));
            let state = match NodeState::new(my_id, &target, local_routes, bind_opts, ev_clone) {
                Ok(mut s) => {
                    let Some(wake_rx) = cmd_rx.read_fd() else {
                        s.cleanup_listener();
                        cmd_rx.close_read_fd();
                        drop(ready_tx.send(Err(io::Error::other("mesh wake pipe missing"))));
                        return;
                    };
                    if let Err(err) = s.reactor.add_read(wake_rx, TOKEN_WAKE) {
                        s.cleanup_listener();
                        cmd_rx.close_read_fd();
                        drop(ready_tx.send(Err(err)));
                        return;
                    }
                    let bound = s.listener.bound_addr().to_owned();
                    drop(ready_tx.send(Ok(bound)));
                    s
                }
                Err(err) => {
                    cmd_rx.close_read_fd();
                    drop(ready_tx.send(Err(err)));
                    return;
                }
            };
            state.run(&mut cmd_rx);
        });
    let join_handle = match spawn_res {
        Ok(handle) => handle,
        Err(err) => {
            cmd_sender.close_write_fd();
            return Err(err);
        }
    };

    match ready_rx.recv() {
        Ok(Ok(bound_addr)) => Ok(Arc::new(NodeHandle::with_node_id(
            my_id,
            cmd_sender,
            events,
            join_handle,
            bound_addr,
            has_tls_client,
        ))),
        Ok(Err(err)) => {
            cmd_sender.close_write_fd();
            join_handle.join().ok();
            Err(err)
        }
        Err(_) => {
            cmd_sender.close_write_fd();
            join_handle.join().ok();
            Err(io::Error::other("mesh node thread exited during startup"))
        }
    }
}
