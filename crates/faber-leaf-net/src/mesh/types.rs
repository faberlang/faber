//! Internal routing, splice, command, and event-inbox state types for `faber:mesh`.

use super::names::MachineNames;
use super::names::auth::NameTrustConfig;
use super::names::publish::NamePublishError;
use super::names::resolve::{ResolveError, ResolvedMachine};
use super::ssh::SshDialProfile;
pub(super) use super::wire::{MeshConn, WirePacket};
use crate::channel::codec::value_to_reply;
use crate::channel::tls::TlsClientBundle;
use crate::channel::transport::{ResolvedEndpoint, TransportStream};
use crate::error::LeafError;
use crate::reactor_wake::{CommandSender, WakeWrite};
use crate::readiness::{
    ReadinessHub, RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeBatch,
    WakeTarget,
};
use crate::ready_queue::ReadyToken;
use crate::value::Reply;
use faber_channel_wire::protocol::{DECODER_SHRINK_THRESHOLD, DEFAULT_TTL, Value};
use faber_channel_wire::routing::{ExtendedLsaData, LsaData};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

pub(super) const TOKEN_WAKE: u64 = 0;
pub(super) const TOKEN_LISTENER: u64 = 1;
pub(super) const FIRST_CONN_TOKEN: u64 = 2;
pub(in crate::mesh) const SSH_INGRESS_TOKEN_BIT: u64 = 1u64 << 63;

#[inline]
pub(in crate::mesh) const fn is_ssh_ingress_token(token: u64) -> bool {
    (token & SSH_INGRESS_TOKEN_BIT) != 0
}
pub(super) const CALL_TTL: u8 = DEFAULT_TTL;
pub(super) const OUTBOUND_SHRINK_TARGET: usize = DECODER_SHRINK_THRESHOLD;
pub(super) const STREAM_HIGH_WATER: usize = 1024 * 1024;
pub(super) const MAX_OUTBOUND_HARD: usize = 16 * 1024 * 1024;
pub(super) const INITIAL_STREAM_WINDOW: u32 = 1024 * 1024;
pub(super) const WINDOW_UPDATE_THRESHOLD: u32 = 256 * 1024;
pub(super) const MAX_READ_BYTES_PER_TURN: usize = 256 * 1024;
pub(super) const LSA_COALESCE_MS: u64 = 5;
pub(super) const SPF_COALESCE_MS: u64 = 15;

/// Desired outbound peer endpoint, optional TLS client override, and optional WS upgrade headers.
#[derive(Clone)]
pub(super) struct DesiredPeer {
    pub target: ResolvedEndpoint,
    pub tls: Option<TlsClientBundle>,
    pub headers: Vec<(String, String)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum NodeConnRole {
    PendingAccept,
    ConnectingMesh { peer_id: u16, addr_idx: usize },
    Mesh { peer_id: u16, handshake_done: bool },
}

/// Trusted local origin of a mesh transport connection, assigned strictly at
/// [`NodeConn`] creation time and never derived from `FCH1` wire bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnProvenance {
    /// Direct listener accept or ordinary `desired_peers` outbound dial.
    Ordinary,
    /// Outbound SSH subsystem client launch pinned to one peer, policy generation, and attempt.
    SshDial {
        peer_id: u16,
        generation: u64,
        attempt_id: u64,
    },
    /// Inbound connection accepted on a peer-specific SSH ingress Unix socket.
    SshIngress { peer_id: u16, generation: u64 },
}

pub(super) struct NodeConn {
    pub raw: MeshConn,
    pub role: NodeConnRole,
    pub(super) provenance: ConnProvenance,
    pub lsa_endpoints: bool,
    pub lsa_names: bool,
    pub buffered_read_token: Option<ReadyToken>,
    next_conv_id: u32,
    pub active_outbound: HashSet<u32>,
    pub active_outbound_streams: HashSet<u32>,
    pub active_splices: HashSet<u32>,
    pub active_inbound: HashMap<u32, i64>,
}

impl NodeConn {
    pub(super) fn new(id: u64, stream: TransportStream, role: NodeConnRole) -> Self {
        Self::with_provenance(id, stream, role, ConnProvenance::Ordinary)
    }

    pub(super) fn with_provenance(
        id: u64,
        stream: TransportStream,
        role: NodeConnRole,
        provenance: ConnProvenance,
    ) -> Self {
        Self {
            raw: MeshConn::new(id, stream),
            role,
            provenance,
            lsa_endpoints: false,
            lsa_names: false,
            buffered_read_token: None,
            next_conv_id: 1,
            active_outbound: HashSet::new(),
            active_outbound_streams: HashSet::new(),
            active_splices: HashSet::new(),
            active_inbound: HashMap::new(),
        }
    }

    pub(super) fn init_parity(&mut self, my_id: u16, peer_id: u16) {
        self.next_conv_id = if my_id < peer_id { 1 } else { 2 };
    }

    pub(super) fn alloc_conv(&mut self, my_id: u16, peer_id: u16) -> u32 {
        let id = self.next_conv_id;
        let next = id.wrapping_add(2);
        self.next_conv_id = if next == 0 {
            if my_id < peer_id { 1 } else { 2 }
        } else {
            next
        };
        id
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LsaEntry {
    pub origin: u16,
    pub incarnation: u64,
    pub seq: u64,
    pub neighbors: Vec<u16>,
    pub routes: Vec<String>,
    pub endpoints: Vec<String>,
    pub names_record: Option<Vec<u8>>,
    pub raw_payload: Vec<u8>,
}

impl LsaEntry {
    pub(super) fn to_extended_lsa(&self) -> ExtendedLsaData {
        ExtendedLsaData {
            base: LsaData {
                origin: self.origin,
                incarnation: self.incarnation,
                seq: self.seq,
                neighbors: self.neighbors.clone(),
                routes: self.routes.clone(),
                endpoints: self.endpoints.clone(),
            },
            names_record: self.names_record.clone(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BestRoute {
    pub next_hop: Option<u16>,
    pub origin: u16,
    pub sig_hash: u64,
    pub hops: u16,
    pub route_gen: u64,
}

#[derive(Clone, Copy)]
pub(super) struct SplicePeer {
    pub peer_cid: u64,
    pub peer_conv: u32,
    /// `true` on the `(initiator_cid, initiator_conv)` half; `false` on the responder half.
    /// Client half-close (`Done` from initiator) preserves the splice until the responder terminates.
    pub is_initiator: bool,
}

pub(super) enum OutboundReplySink {
    Event {
        req_id: i64,
    },
    Sync {
        tx: mpsc::Sender<Result<Value, String>>,
    },
}

pub(super) struct OutboundCall {
    pub sink: OutboundReplySink,
    pub item: Option<Value>,
    pub hops: u8,
}

/// Active outbound bidirectional client stream traversing one mesh link.
pub(super) struct OutboundStream {
    pub stream_id: i64,
    pub send_seq: u32,
    pub unacked_bytes: u32,
    pub send_finished: bool,
}

/// Destination for an active outbound stream handle (`stream_id`).
#[derive(Clone, Copy)]
pub(super) enum StreamTarget {
    Remote { cid: u64, conv_id: u32 },
    Local { in_id: i64 },
}

/// Active 0-hop local loopback stream pair (`stream_id` ↔ `in_id`).
pub(super) struct LocalLoopbackStream {
    pub stream_id: i64,
    pub send_seq: u32,
    pub item_seq: u32,
    pub send_finished: bool,
}

pub(super) struct InboundReq {
    pub cid: u64,
    pub conv_id: u32,
    pub hops: u8,
    pub seq: u32,
    pub peer_credit: u32,
}

/// Event item paired with optional stream credit accounting for `WindowUpdate` feedback.
pub(super) struct QueuedNodeEvent {
    pub value: Value,
    pub credit: Option<(i64, u32)>,
}

#[derive(Default)]
pub(super) struct NodeStats {
    pub gossip_tx: u64,
    pub gossip_rx: u64,
    pub transit_forwarded: u64,
    pub ttl_exceeded: u64,
    pub local_served: u64,
}

pub(super) enum OpenNamedError {
    Resolve(ResolveError),
    Delivery(String),
}

pub(super) enum NodeCmd {
    AddLink {
        peer_id: u16,
        target: ResolvedEndpoint,
        tls: Option<TlsClientBundle>,
        headers: Vec<(String, String)>,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    AddLinkSsh {
        peer_id: u16,
        profile: SshDialProfile,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    AcceptLinkSsh {
        peer_id: u16,
        socket_path: PathBuf,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    DropLink {
        peer_id: u16,
        tx: mpsc::Sender<bool>,
    },
    AddRoute {
        route: String,
        tx: mpsc::Sender<bool>,
    },
    RemoveRoute {
        route: String,
        tx: mpsc::Sender<bool>,
    },
    CallAsync {
        req_id: i64,
        route: String,
        payload: Value,
    },
    CallNamed {
        req_id: i64,
        name: String,
        route: String,
        payload: Value,
    },
    CancelCall {
        req_id: i64,
        tx: mpsc::Sender<bool>,
    },
    CallSync {
        route: String,
        payload: Value,
        tx: mpsc::Sender<Result<Value, String>>,
    },
    Open {
        route: String,
        payload: Value,
        tx: mpsc::Sender<Result<i64, String>>,
    },
    OpenNamed {
        name: String,
        route: String,
        payload: Value,
        tx: mpsc::Sender<Result<i64, OpenNamedError>>,
    },
    Send {
        stream_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<(), String>>,
    },
    FinishSend {
        stream_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Close {
        stream_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    Reply {
        in_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<(), String>>,
    },
    ReplyError {
        in_id: i64,
        message: String,
        tx: mpsc::Sender<Result<(), String>>,
    },
    PushItem {
        in_id: i64,
        payload: Value,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    Finish {
        in_id: i64,
        tx: mpsc::Sender<Result<(), String>>,
    },
    GrantCredit {
        grants: Vec<(i64, u32)>,
    },
    SetEndpoints {
        endpoints: Vec<String>,
        tx: mpsc::Sender<bool>,
    },
    ConfigureNames {
        config: NameTrustConfig,
        tx: mpsc::Sender<Result<(), NamePublishError>>,
    },
    SetNames {
        primary: String,
        aliases: Vec<String>,
        tx: mpsc::Sender<Result<MachineNames, NamePublishError>>,
    },
    ClearNames {
        tx: mpsc::Sender<Result<bool, NamePublishError>>,
    },
    DisableNames {
        tx: mpsc::Sender<bool>,
    },
    ResolveName {
        name: String,
        tx: mpsc::Sender<Result<ResolvedMachine, ResolveError>>,
    },
    Endpoints {
        tx: mpsc::Sender<Value>,
    },
    Routes {
        tx: mpsc::Sender<Value>,
    },
    Stats {
        tx: mpsc::Sender<Value>,
    },
    Stop {
        tx: mpsc::Sender<()>,
    },
}

/// Predicate selecting which queued Mesh node events satisfy a readiness subscription.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshReadinessFilter {
    /// Ready when at least one server-side event (`request`, `inbound_send`,
    /// `inbound_done`, `inbound_cancel`, or `shutdown`) is queued.
    ServerOnly,
    /// Ready when any queued node event (server-side or client-side) is available.
    General,
}

/// Condvar- and readiness-hub-backed event queue shared between a mesh node thread and callers.
#[derive(Default)]
pub(super) struct NodeEventQueue {
    items: VecDeque<QueuedNodeEvent>,
    server_event_count: usize,
    server_readiness: ReadinessHub<()>,
    general_readiness: ReadinessHub<()>,
    pub(super) terminal: Option<Option<String>>,
}

impl NodeEventQueue {
    #[cfg(test)]
    pub(super) const fn server_event_count(&self) -> usize {
        self.server_event_count
    }

    pub(super) fn iter_items(&self) -> impl Iterator<Item = &QueuedNodeEvent> {
        self.items.iter()
    }

    pub(super) fn retain_items(&mut self, mut f: impl FnMut(&QueuedNodeEvent) -> bool) {
        let server_event_count = &mut self.server_event_count;
        self.items.retain(|ev| {
            let keep = f(ev);
            if !keep && is_server_event(&ev.value) {
                *server_event_count = server_event_count.saturating_sub(1);
            }
            keep
        });
    }

    fn push_back(&mut self, ev: QueuedNodeEvent) {
        if is_server_event(&ev.value) {
            self.server_event_count = self.server_event_count.saturating_add(1);
        }
        self.items.push_back(ev);
    }

    fn push_front(&mut self, ev: QueuedNodeEvent) {
        if is_server_event(&ev.value) {
            self.server_event_count = self.server_event_count.saturating_add(1);
        }
        self.items.push_front(ev);
    }

    fn pop_front(&mut self) -> Option<QueuedNodeEvent> {
        let ev = self.items.pop_front()?;
        if is_server_event(&ev.value) {
            self.server_event_count = self.server_event_count.saturating_sub(1);
        }
        Some(ev)
    }

    pub(super) fn is_ready(&self, filter: MeshReadinessFilter) -> bool {
        if self.terminal.is_some() {
            return true;
        }
        match filter {
            MeshReadinessFilter::ServerOnly => self.server_event_count > 0,
            MeshReadinessFilter::General => !self.items.is_empty(),
        }
    }

    fn has_matching_data(&self, filter: MeshReadinessFilter) -> bool {
        match filter {
            MeshReadinessFilter::General => !self.items.is_empty(),
            MeshReadinessFilter::ServerOnly => self.server_event_count > 0,
        }
    }

    pub(super) fn subscribe_readiness(
        &mut self,
        filter: MeshReadinessFilter,
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> RegisterStatus {
        let ready = self.is_ready(filter);
        let status = match filter {
            MeshReadinessFilter::ServerOnly => {
                self.server_readiness
                    .register_and_recheck((), mode, target, ready)
            }
            MeshReadinessFilter::General => {
                self.general_readiness
                    .register_and_recheck((), mode, target, ready)
            }
        };
        status
    }

    pub(super) fn rearm_readiness(
        &mut self,
        lease: SubscriptionLease,
        filter: MeshReadinessFilter,
    ) -> RearmStatus {
        if self.terminal.is_some() {
            return if self.has_matching_data(filter) {
                RearmStatus::Ready
            } else {
                RearmStatus::Closed
            };
        }
        let ready = self.is_ready(filter);
        match filter {
            MeshReadinessFilter::ServerOnly => self.server_readiness.rearm(lease, ready),
            MeshReadinessFilter::General => self.general_readiness.rearm(lease, ready),
        }
    }

    pub(super) fn cancel_readiness(&mut self, lease: SubscriptionLease) -> bool {
        let cancelled = if self.server_readiness.is_live(lease) {
            self.server_readiness.cancel(lease)
        } else {
            self.general_readiness.cancel(lease)
        };
        cancelled
    }

    pub(super) fn drain(
        &mut self,
        filter: MeshReadinessFilter,
        limit: usize,
    ) -> Vec<QueuedNodeEvent> {
        let mut matched = Vec::new();
        let mut skipped = Vec::new();
        while matched.len() < limit && self.has_matching_data(filter) {
            let Some(event) = self.pop_front() else { break };
            if filter == MeshReadinessFilter::General || is_server_event(&event.value) {
                matched.push(event);
                if filter == MeshReadinessFilter::General && matched.len() >= limit {
                    break;
                }
            } else {
                skipped.push(event);
            }
        }
        for event in skipped.into_iter().rev() {
            self.push_front(event);
        }
        matched
    }

    pub(super) fn close(&mut self, failure: Option<String>, batch: &mut WakeBatch) {
        if self.terminal.is_some() {
            return;
        }
        self.terminal = Some(failure);
        self.server_readiness.close(batch);
        self.general_readiness.close(batch);
    }
}

pub(super) struct NodeHandle {
    node_id: u16,
    cmd_sender: Arc<CommandSender<NodeCmd>>,
    pub(super) events: Arc<(Mutex<NodeEventQueue>, Condvar)>,
    worker: Mutex<Option<std::thread::JoinHandle<()>>>,
    bound_addr: String,
    has_tls_client: bool,
}

impl NodeHandle {
    #[cfg(test)]
    pub(super) fn queued_replies(&self) -> usize {
        self.events
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .items
            .iter()
            .filter(|event| event.value.get_str("kind") == Some("reply"))
            .count()
    }

    #[cfg(test)]
    pub(super) fn events_handle(&self) -> Arc<(Mutex<NodeEventQueue>, Condvar)> {
        Arc::clone(&self.events)
    }

    #[cfg(test)]
    pub(super) fn new(
        cmd_sender: CommandSender<NodeCmd>,
        events: Arc<(Mutex<NodeEventQueue>, Condvar)>,
        worker: std::thread::JoinHandle<()>,
        bound_addr: String,
        has_tls_client: bool,
    ) -> Self {
        Self::with_node_id(0, cmd_sender, events, worker, bound_addr, has_tls_client)
    }

    pub(super) fn with_node_id(
        node_id: u16,
        cmd_sender: CommandSender<NodeCmd>,
        events: Arc<(Mutex<NodeEventQueue>, Condvar)>,
        worker: std::thread::JoinHandle<()>,
        bound_addr: String,
        has_tls_client: bool,
    ) -> Self {
        Self {
            node_id,
            cmd_sender: Arc::new(cmd_sender),
            events,
            worker: Mutex::new(Some(worker)),
            bound_addr,
            has_tls_client,
        }
    }

    pub(super) const fn node_id(&self) -> u16 {
        self.node_id
    }

    pub(super) fn subscribe_readiness(
        &self,
        filter: MeshReadinessFilter,
        mode: SubscriptionMode,
        target: WakeTarget,
    ) -> RegisterStatus {
        let (lock, _) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.subscribe_readiness(filter, mode, target)
    }

    pub(super) fn rearm_readiness(
        &self,
        lease: SubscriptionLease,
        filter: MeshReadinessFilter,
    ) -> RearmStatus {
        let (lock, _) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.rearm_readiness(lease, filter)
    }

    pub(super) fn cancel_readiness(&self, lease: SubscriptionLease) -> bool {
        let (lock, _) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.cancel_readiness(lease)
    }

    pub(super) fn bound_addr(&self) -> &str {
        &self.bound_addr
    }

    pub(super) const fn has_tls_client(&self) -> bool {
        self.has_tls_client
    }

    pub(super) fn send_cmd(&self, cmd: NodeCmd) -> bool {
        self.cmd_sender.send(cmd).is_accepted()
    }

    /// Configure and launch an outbound SSH subsystem link to `peer_id`.
    ///
    /// Returns `Ok(true)` when newly configured and launched, `Ok(false)` on an
    /// idempotent repeat for the same `peer_id` and `profile`, or `Err(...)`
    /// on policy conflict, self-peer, or supervisor initialization failure.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn add_link_ssh(
        &self,
        peer_id: u16,
        profile: SshDialProfile,
    ) -> Result<bool, String> {
        let (tx, rx) = mpsc::channel();
        if !self.send_cmd(NodeCmd::AddLinkSsh {
            peer_id,
            profile,
            tx,
        }) {
            return Err("mesh node stopped".to_owned());
        }
        rx.recv().map_err(|_| "mesh node stopped".to_owned())?
    }

    /// Bind and authorize a peer-specific SSH ingress Unix socket for `peer_id`.
    ///
    /// Returns `Ok(true)` when newly bound, `Ok(false)` on an idempotent repeat
    /// for the same `peer_id` and `socket_path`, or `Err(...)` on validation,
    /// permission, occupancy, or policy conflict failures.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn accept_link_ssh(
        &self,
        peer_id: u16,
        socket_path: PathBuf,
    ) -> Result<bool, String> {
        let (tx, rx) = mpsc::channel();
        if !self.send_cmd(NodeCmd::AcceptLinkSsh {
            peer_id,
            socket_path,
            tx,
        }) {
            return Err("mesh node stopped".to_owned());
        }
        rx.recv().map_err(|_| "mesh node stopped".to_owned())?
    }

    #[allow(dead_code)]
    pub(super) fn next_events(&self, timeout_ms: i64, max_batch: usize) -> Vec<Value> {
        self.next_events_filtered(timeout_ms, max_batch, false)
    }

    pub(super) fn next_events_filtered(
        &self,
        timeout_ms: i64,
        max_batch: usize,
        server_only: bool,
    ) -> Vec<Value> {
        self.next_events_filtered_result(timeout_ms, max_batch, server_only)
            .unwrap_or_default()
    }

    pub(super) fn next_events_filtered_result(
        &self,
        timeout_ms: i64,
        max_batch: usize,
        server_only: bool,
    ) -> Result<Vec<Value>, LeafError> {
        let filter = if server_only {
            MeshReadinessFilter::ServerOnly
        } else {
            MeshReadinessFilter::General
        };
        let (lock, cv) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !guard.is_ready(filter) && timeout_ms != 0 {
            if timeout_ms < 0 {
                while !guard.is_ready(filter) {
                    guard = match cv.wait(guard) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            } else if let Ok(ms) = u64::try_from(timeout_ms) {
                let deadline = Instant::now() + Duration::from_millis(ms);
                while !guard.is_ready(filter) {
                    let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                        break;
                    };
                    if rem.is_zero() {
                        break;
                    }
                    let (g, res) = match cv.wait_timeout(guard, rem) {
                        Ok(pair) => pair,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                    guard = g;
                    if res.timed_out() {
                        break;
                    }
                }
            }
        }
        let events = guard.drain(filter, max_batch.max(1));
        let failure = guard.terminal.as_ref().and_then(Clone::clone);
        let mut credits = Vec::new();
        let out: Vec<Value> = events
            .into_iter()
            .map(|ev| {
                if let Some(c) = ev.credit {
                    credits.push(c);
                }
                ev.value
            })
            .collect();
        if guard.items.is_empty() && guard.items.capacity() > 4096 {
            guard.items.shrink_to(1024);
        }
        drop(guard);
        if !credits.is_empty() {
            let _sent = self.send_cmd(NodeCmd::GrantCredit { grants: credits });
        }
        if out.is_empty()
            && let Some(message) = failure
        {
            return Err(LeafError::unavailable("mesh:next_events", message));
        }
        Ok(out)
    }

    pub(super) fn stop(&self) {
        let (tx, rx) = mpsc::channel();
        if self.cmd_sender.begin_shutdown(Some(NodeCmd::Stop { tx })) != WakeWrite::Closed {
            rx.recv_timeout(Duration::from_secs(5)).ok();
        }
        let worker = self
            .worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if let Some(handle) = worker
            && handle.thread().id() != std::thread::current().id()
        {
            handle.join().ok();
        }
        self.cmd_sender.close_write_fd();
    }

    #[cfg(test)]
    pub(super) fn is_worker_joined(&self) -> bool {
        self.worker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_none()
    }
}

/// Cloneable attachment to one Mesh event queue. It remains valid after registry removal.
#[derive(Clone)]
pub struct MeshWait {
    events: Arc<(Mutex<NodeEventQueue>, Condvar)>,
    cmd_sender: Arc<CommandSender<NodeCmd>>,
    filter: MeshReadinessFilter,
}

impl MeshWait {
    pub(super) fn new(node: &NodeHandle, filter: MeshReadinessFilter) -> Self {
        Self {
            events: Arc::clone(&node.events),
            cmd_sender: Arc::clone(&node.cmd_sender),
            filter,
        }
    }

    /// Drain at most `max_events` matching replies without blocking.
    pub fn drain(&self, max_events: usize) -> Result<Vec<Reply>, LeafError> {
        let (lock, _) = &*self.events;
        let mut guard = lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let events = guard.drain(self.filter, max_events);
        let failure = guard.terminal.as_ref().and_then(Clone::clone);
        drop(guard);
        let mut credits = Vec::new();
        let replies = events
            .into_iter()
            .map(|event| {
                if let Some(credit) = event.credit {
                    credits.push(credit);
                }
                value_to_reply(event.value)
            })
            .collect::<Vec<_>>();
        if !credits.is_empty() {
            match self
                .cmd_sender
                .send(NodeCmd::GrantCredit { grants: credits })
            {
                crate::reactor_wake::SendStatus::Accepted(_) => {}
                crate::reactor_wake::SendStatus::Closed => {}
            }
        }
        if replies.is_empty()
            && let Some(message) = failure
        {
            return Err(LeafError::unavailable("mesh:next_events", message));
        }
        Ok(replies)
    }

    pub fn subscribe(&self, mode: SubscriptionMode, target: WakeTarget) -> RegisterStatus {
        let (lock, _) = &*self.events;
        lock.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .subscribe_readiness(self.filter, mode, target)
    }
    pub fn rearm(&self, lease: SubscriptionLease) -> RearmStatus {
        let (lock, _) = &*self.events;
        lock.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .rearm_readiness(lease, self.filter)
    }
    pub fn cancel(&self, lease: SubscriptionLease) -> bool {
        let (lock, _) = &*self.events;
        lock.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .cancel_readiness(lease)
    }
}

impl Drop for NodeHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn is_server_event(ev: &Value) -> bool {
    matches!(
        ev.get_str("kind"),
        Some("request" | "inbound_send" | "inbound_done" | "inbound_cancel" | "shutdown")
    )
}

pub(super) fn push_node_event(events: &Arc<(Mutex<NodeEventQueue>, Condvar)>, ev: Value) {
    push_node_event_with_credit(events, ev, None);
}

pub(super) fn push_node_event_with_credit(
    events: &Arc<(Mutex<NodeEventQueue>, Condvar)>,
    ev: Value,
    credit: Option<(i64, u32)>,
) {
    let is_server = is_server_event(&ev);
    let mut batch = WakeBatch::new();
    let (lock, cv) = &**events;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.push_back(QueuedNodeEvent { value: ev, credit });
    if is_server {
        guard.server_readiness.collect_key(&(), &mut batch);
    }
    guard.general_readiness.collect_key(&(), &mut batch);
    cv.notify_all();
    drop(guard);
    batch.flush();
}

pub(super) fn push_shutdown_and_close_events(
    events: &Arc<(Mutex<NodeEventQueue>, Condvar)>,
    ev: Value,
) {
    let mut batch = WakeBatch::new();
    let (lock, cv) = &**events;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.terminal.is_none() {
        guard.push_back(QueuedNodeEvent {
            value: ev,
            credit: None,
        });
    }
    guard.close(None, &mut batch);
    cv.notify_all();
    drop(guard);
    batch.flush();
}
