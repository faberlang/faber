//! Internal connection, routing, splice, command, and event-inbox types for `faber:mesh`.

use faber_channel_wire::protocol::{
    DECODER_SHRINK_THRESHOLD, DEFAULT_TTL, FrameDecoder, RawFrame, Value, encode_raw_frame,
};
use faber_channel_wire::reactor::Reactor;
use faber_channel_wire::sys::trigger_wake;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Write};
use std::os::unix::io::{AsRawFd, RawFd};
use std::os::unix::net::UnixStream;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

/// Reactor wake-pipe token.
pub(super) const TOKEN_WAKE: u64 = 0;
/// Reactor listener token.
pub(super) const TOKEN_LISTENER: u64 = 1;
/// First connection token ID allocated on a node or admin reactor.
pub(super) const FIRST_CONN_TOKEN: u64 = 2;
/// Default hop limit for multi-hop mesh calls.
pub(super) const CALL_TTL: u8 = DEFAULT_TTL;
/// Outbound buffer capacity ceiling retained after draining (64 KiB).
pub(super) const OUTBOUND_SHRINK_TARGET: usize = DECODER_SHRINK_THRESHOLD;
/// Hard outbound buffer limit beyond which a stalled connection is dropped (16 MiB).
pub(super) const MAX_OUTBOUND_HARD: usize = 16 * 1024 * 1024;
/// Maximum bytes read from one socket per reactor wake to guarantee peer fairness.
pub(super) const MAX_READ_BYTES_PER_TURN: usize = 256 * 1024;
/// Scratch read chunk size per `read(2)` syscall.
pub(super) const READ_CHUNK_BYTES: usize = 64 * 1024;
/// Minimum interval coalescing bursts of local link-state changes (5 ms).
pub(super) const LSA_COALESCE_MS: u64 = 5;
/// Minimum interval coalescing SPF BFS recalculations (15 ms).
pub(super) const SPF_COALESCE_MS: u64 = 15;

/// Non-blocking `UnixStream` paired with an incremental `FCH1` decoder and shrinking write buffer.
pub(super) struct MeshConn {
    pub id: u64,
    pub stream: UnixStream,
    pub decoder: FrameDecoder,
    outbound: Vec<u8>,
    out_head: usize,
    pub write_armed: bool,
    pub closing: bool,
}

impl MeshConn {
    pub(super) fn new(id: u64, stream: UnixStream) -> Self {
        Self {
            id,
            stream,
            decoder: FrameDecoder::default(),
            outbound: Vec::new(),
            out_head: 0,
            write_armed: false,
            closing: false,
        }
    }

    pub(super) fn pending_bytes(&self) -> usize {
        self.outbound.len().saturating_sub(self.out_head)
    }

    pub(super) fn queue_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        if self.closing || self.pending_bytes() > MAX_OUTBOUND_HARD {
            self.closing = true;
            return false;
        }
        if encode_raw_frame(frame, &mut self.outbound).is_err() {
            self.closing = true;
            return false;
        }
        self.flush_nonblocking(reactor)
    }

    pub(super) fn flush_nonblocking(&mut self, reactor: &mut Reactor) -> bool {
        while self.out_head < self.outbound.len() {
            match self.stream.write(&self.outbound[self.out_head..]) {
                Ok(0) => {
                    self.closing = true;
                    return false;
                }
                Ok(n) => self.out_head += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    self.closing = true;
                    return false;
                }
            }
        }
        if self.out_head == self.outbound.len() {
            self.outbound.clear();
            self.out_head = 0;
            if self.outbound.capacity() > OUTBOUND_SHRINK_TARGET {
                self.outbound.shrink_to(OUTBOUND_SHRINK_TARGET);
            }
            if self.write_armed {
                drop(reactor.set_write(self.stream.as_raw_fd(), self.id, false));
                self.write_armed = false;
            }
        } else {
            if self.out_head >= OUTBOUND_SHRINK_TARGET {
                self.outbound.drain(..self.out_head);
                self.out_head = 0;
            }
            if !self.write_armed {
                drop(reactor.set_write(self.stream.as_raw_fd(), self.id, true));
                self.write_armed = true;
            }
        }
        true
    }
}

/// Role negotiated over a node's single multiplexed Unix domain socket.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum NodeConnRole {
    /// Accepted socket awaiting initial `Hello` frame (`"mesh"` or `"admin"`).
    PendingAccept,
    /// Outbound mesh peer dial awaiting non-blocking `connect(2)` completion.
    ConnectingMesh { peer_id: u16 },
    /// Authenticated admin control client.
    Admin,
    /// Authenticated peer-to-peer mesh link.
    Mesh { peer_id: u16, handshake_done: bool },
}

/// One socket managed by a mesh node with `O(affected)` conversation teardown indices.
pub(super) struct NodeConn {
    pub raw: MeshConn,
    pub role: NodeConnRole,
    next_conv_id: u32,
    pub active_outbound: HashSet<u32>,
    pub active_splices: HashSet<u32>,
    pub active_inbound: HashMap<u32, i64>,
}

impl NodeConn {
    pub(super) fn new(id: u64, stream: UnixStream, role: NodeConnRole) -> Self {
        Self {
            raw: MeshConn::new(id, stream),
            role,
            next_conv_id: 1,
            active_outbound: HashSet::new(),
            active_splices: HashSet::new(),
            active_inbound: HashMap::new(),
        }
    }

    /// Lower node ID allocates odd conversation IDs (`1, 3, 5, ...`); higher allocates even (`2, 4, 6, ...`).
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

/// Stored Link-State Advertisement in a node's LSDB.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct LsaEntry {
    pub origin: u16,
    pub incarnation: u64,
    pub seq: u64,
    pub neighbors: Vec<u16>,
    pub routes: Vec<String>,
    pub raw_payload: Vec<u8>,
}

/// Best forwarding entry computed by zero-alloc OSPF-lite BFS.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct BestRoute {
    pub next_hop: Option<u16>,
    pub origin: u16,
    pub sig_hash: u64,
    pub hops: u16,
    pub route_gen: u64,
}

/// Opposite half of a zero-copy transit conversation splice.
#[derive(Clone, Copy)]
pub(super) struct SplicePeer {
    pub peer_cid: u64,
    pub peer_conv: u32,
}

/// Pending outbound mesh RPC initiated by this node.
pub(super) struct OutboundCall {
    pub req_id: i64,
    pub item: Option<Value>,
    pub hops: u8,
}

/// Pending inbound local request awaiting a reply from the host Faber program.
pub(super) struct InboundReq {
    pub cid: u64,
    pub conv_id: u32,
    pub hops: u8,
}

/// Live router counters exposed via `stats` and `admin:info`.
#[derive(Default)]
pub(super) struct NodeStats {
    pub gossip_tx: u64,
    pub gossip_rx: u64,
    pub transit_forwarded: u64,
    pub ttl_exceeded: u64,
    pub local_served: u64,
}

/// Commands dispatched from `faber:mesh/*` callers to the node reactor thread.
pub(super) enum NodeCmd {
    AddLink {
        peer_id: u16,
        sock_path: String,
        tx: mpsc::Sender<Result<bool, String>>,
    },
    DropLink {
        peer_id: u16,
        tx: mpsc::Sender<bool>,
    },
    CallAsync {
        req_id: i64,
        route: String,
        payload: Value,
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

/// Handle to one running mesh node reactor thread.
pub(super) struct NodeHandle {
    cmd_tx: Mutex<mpsc::Sender<NodeCmd>>,
    wake_tx: RawFd,
    events: Arc<(Mutex<VecDeque<Value>>, Condvar)>,
}

impl NodeHandle {
    pub(super) fn new(
        cmd_tx: mpsc::Sender<NodeCmd>,
        wake_tx: RawFd,
        events: Arc<(Mutex<VecDeque<Value>>, Condvar)>,
    ) -> Self {
        Self {
            cmd_tx: Mutex::new(cmd_tx),
            wake_tx,
            events,
        }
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

    pub(super) fn next_events(&self, timeout_ms: i64, max_batch: usize) -> Vec<Value> {
        let (lock, cv) = &*self.events;
        let mut guard = match lock.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.is_empty() && timeout_ms != 0 {
            if timeout_ms < 0 {
                while guard.is_empty() {
                    guard = match cv.wait(guard) {
                        Ok(g) => g,
                        Err(poisoned) => poisoned.into_inner(),
                    };
                }
            } else if let Ok(ms) = u64::try_from(timeout_ms) {
                let deadline = Instant::now() + Duration::from_millis(ms);
                while guard.is_empty() {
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
        let n = guard.len().min(max_batch.max(1));
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            if let Some(ev) = guard.pop_front() {
                out.push(ev);
            }
        }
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

pub(super) fn push_node_event(events: &Arc<(Mutex<VecDeque<Value>>, Condvar)>, ev: Value) {
    let (lock, cv) = &**events;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    guard.push_back(ev);
    cv.notify_all();
}
