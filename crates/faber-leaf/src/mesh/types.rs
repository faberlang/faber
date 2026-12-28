//! Internal routing, splice, command, and event-inbox state types for `faber:mesh`.

pub(super) use super::wire::{MeshConn, WirePacket};
use crate::channel::tls::TlsClientBundle;
use crate::channel::transport::{ResolvedEndpoint, TransportStream};
use faber_channel_wire::protocol::{DECODER_SHRINK_THRESHOLD, DEFAULT_TTL, Value};
use faber_channel_wire::sys::trigger_wake;
use std::collections::{HashMap, HashSet, VecDeque};
use std::os::unix::io::RawFd;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

pub(super) const TOKEN_WAKE: u64 = 0;
pub(super) const TOKEN_LISTENER: u64 = 1;
pub(super) const FIRST_CONN_TOKEN: u64 = 2;
pub(super) const CALL_TTL: u8 = DEFAULT_TTL;
pub(super) const OUTBOUND_SHRINK_TARGET: usize = DECODER_SHRINK_THRESHOLD;
pub(super) const MAX_OUTBOUND_HARD: usize = 16 * 1024 * 1024;
pub(super) const MAX_READ_BYTES_PER_TURN: usize = 256 * 1024;
pub(super) const LSA_COALESCE_MS: u64 = 5;
pub(super) const SPF_COALESCE_MS: u64 = 15;

/// Desired outbound peer endpoint and optional per-link TLS client override.
#[derive(Clone)]
pub(super) struct DesiredPeer {
    pub target: ResolvedEndpoint,
    pub tls: Option<TlsClientBundle>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum NodeConnRole {
    PendingAccept,
    ConnectingMesh { peer_id: u16, addr_idx: usize },
    Mesh { peer_id: u16, handshake_done: bool },
}

pub(super) struct NodeConn {
    pub raw: MeshConn,
    pub role: NodeConnRole,
    next_conv_id: u32,
    pub active_outbound: HashSet<u32>,
    pub active_splices: HashSet<u32>,
    pub active_inbound: HashMap<u32, i64>,
}

impl NodeConn {
    pub(super) fn new(id: u64, stream: TransportStream, role: NodeConnRole) -> Self {
        Self {
            raw: MeshConn::new(id, stream),
            role,
            next_conv_id: 1,
            active_outbound: HashSet::new(),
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
    pub raw_payload: Vec<u8>,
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

pub(super) struct InboundReq {
    pub cid: u64,
    pub conv_id: u32,
    pub hops: u8,
}

#[derive(Default)]
pub(super) struct NodeStats {
    pub gossip_tx: u64,
    pub gossip_rx: u64,
    pub transit_forwarded: u64,
    pub ttl_exceeded: u64,
    pub local_served: u64,
}

pub(super) enum NodeCmd {
    AddLink {
        peer_id: u16,
        target: ResolvedEndpoint,
        tls: Option<TlsClientBundle>,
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
    CallSync {
        route: String,
        payload: Value,
        tx: mpsc::Sender<Result<Value, String>>,
    },
    Reply {
        in_id: i64,
        payload: Value,
    },
    ReplyError {
        in_id: i64,
        message: String,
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

pub(super) struct NodeHandle {
    cmd_tx: Mutex<mpsc::Sender<NodeCmd>>,
    wake_tx: RawFd,
    events: Arc<(Mutex<VecDeque<Value>>, Condvar)>,
    bound_addr: String,
    has_tls_client: bool,
}

impl NodeHandle {
    pub(super) fn new(
        cmd_tx: mpsc::Sender<NodeCmd>,
        wake_tx: RawFd,
        events: Arc<(Mutex<VecDeque<Value>>, Condvar)>,
        bound_addr: String,
        has_tls_client: bool,
    ) -> Self {
        Self {
            cmd_tx: Mutex::new(cmd_tx),
            wake_tx,
            events,
            bound_addr,
            has_tls_client,
        }
    }

    pub(super) fn bound_addr(&self) -> &str {
        &self.bound_addr
    }

    pub(super) const fn has_tls_client(&self) -> bool {
        self.has_tls_client
    }

    pub(super) fn send_cmd(&self, cmd: NodeCmd) -> bool {
        let guard = match self.cmd_tx.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        let ok = guard.send(cmd).is_ok();
        drop(guard);
        if ok {
            trigger_wake(self.wake_tx);
        }
        ok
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
        let is_ready = |q: &VecDeque<Value>| {
            if server_only {
                q.iter().any(is_server_event)
            } else {
                !q.is_empty()
            }
        };
        let (lock, cv) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !is_ready(&guard) && timeout_ms != 0 {
            if timeout_ms < 0 {
                while !is_ready(&guard) {
                    guard = match cv.wait(guard) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            } else if let Ok(ms) = u64::try_from(timeout_ms) {
                let deadline = Instant::now() + Duration::from_millis(ms);
                while !is_ready(&guard) {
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
        let limit = max_batch.max(1);
        let out = if server_only {
            let mut matched = Vec::new();
            let mut remaining = VecDeque::with_capacity(guard.len());
            while let Some(ev) = guard.pop_front() {
                if matched.len() < limit && is_server_event(&ev) {
                    matched.push(ev);
                } else {
                    remaining.push_back(ev);
                }
            }
            *guard = remaining;
            matched
        } else {
            let n = guard.len().min(limit);
            let mut batch = Vec::with_capacity(n);
            for _ in 0..n {
                if let Some(ev) = guard.pop_front() {
                    batch.push(ev);
                }
            }
            batch
        };
        if guard.is_empty() && guard.capacity() > 4096 {
            guard.shrink_to(1024);
        }
        out
    }

    pub(super) fn stop(&self) {
        let (tx, rx) = mpsc::channel();
        if self.send_cmd(NodeCmd::Stop { tx }) {
            rx.recv_timeout(Duration::from_secs(5)).ok();
        }
    }
}

fn is_server_event(ev: &Value) -> bool {
    matches!(ev.get_str("kind"), Some("request" | "shutdown"))
}

pub(super) fn push_node_event(events: &Arc<(Mutex<VecDeque<Value>>, Condvar)>, ev: Value) {
    let (lock, cv) = &**events;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.push_back(ev);
    cv.notify_all();
}
