//! One host-owned Mesh endpoint multiplexing independently registered sessions.
//!
//! Signed opaque envelopes bind each sender to a host-pinned runtime key even
//! across relays. Signatures identify a runtime, not an operator or an agent;
//! the host's local grant still authorizes each origin and destination.
use crate::agent_address::{AgentAddress, AgentEnvelope, PeerGrant, RuntimeId};
use crate::mesh_auth::{MAX_AUTH_BYTES, MeshIdentity, now};
use crate::{AgentHandle, HandleKind};
use faber_leaf::{Arg, Reply};
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};

#[derive(Clone, Copy, Debug)]
pub struct MeshLimits {
    pub queued_per_session: usize,
    pub queued_per_peer: usize,
    pub queued_global: usize,
    pub rpc_per_peer: usize,
    pub rpc_global: usize,
}

impl Default for MeshLimits {
    fn default() -> Self {
        Self {
            queued_per_session: 16,
            queued_per_peer: 64,
            queued_global: 256,
            rpc_per_peer: 16,
            rpc_global: 64,
        }
    }
}

pub struct MeshDelivery {
    pub envelope: AgentEnvelope,
    pub hops: i64,
}

pub struct MeshCompletion {
    pub ok: bool,
    pub hops: i64,
    pub error: Option<String>,
}

struct Pending {
    peer: RuntimeId,
    owner: Option<AgentHandle>,
    completion: Option<MeshCompletion>,
}

/// The owner must regularly call `poll`. Dropping it stops only its own node.
pub struct HostedMesh {
    runtime: RuntimeId,
    node: i64,
    endpoint: String,
    grant: Option<IndexedGrant>,
    identity: Option<MeshIdentity>,
    limits: MeshLimits,
    sessions: HashMap<AgentHandle, VecDeque<MeshDelivery>>,
    ready: VecDeque<AgentHandle>,
    queued_global: usize,
    queued_by_peer: HashMap<RuntimeId, usize>,
    pending: HashMap<i64, Pending>,
    next_request: i64,
    replay: HashSet<(RuntimeId, [u8; 16])>,
    replay_expiry: BinaryHeap<Reverse<(u64, RuntimeId, [u8; 16])>>,
    replay_limit: usize,
    replay_clock: u64,
}

struct IndexedGrant {
    origins: HashSet<AgentAddress>,
    destinations: HashSet<AgentAddress>,
}

fn leaf(route: &str, args: &[Arg]) -> Result<Reply, String> {
    faber_leaf::serve(route, args)
        .ok_or_else(|| format!("{route} unavailable"))?
        .map_err(|e| e.to_string())
}

fn field<'a>(event: &'a Reply, key: &str) -> Option<&'a Reply> {
    let Reply::Map(fields) = event else {
        return None;
    };
    fields
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value)
}
fn integer(event: &Reply, key: &str) -> Option<i64> {
    match field(event, key)? {
        Reply::Int(n) => Some(*n),
        _ => None,
    }
}
fn text<'a>(event: &'a Reply, key: &str) -> Option<&'a str> {
    match field(event, key)? {
        Reply::Str(s) => Some(s),
        _ => None,
    }
}

impl HostedMesh {
    /// Unauthenticated endpoints refuse agent sends and receives.
    pub fn start(
        runtime: RuntimeId,
        node_id: u16,
        bind: &str,
        tls: Arg,
        grant: Option<PeerGrant>,
        limits: MeshLimits,
    ) -> Result<Self, String> {
        if grant.is_some() {
            return Err("peer identity required; use start_authenticated".into());
        }
        Self::start_inner(runtime, node_id, bind, tls, None, None, limits)
    }

    /// Provision the local signing identity and the host's explicit session grants.
    pub fn start_authenticated(
        runtime: RuntimeId,
        node_id: u16,
        bind: &str,
        tls: Arg,
        grant: PeerGrant,
        identity: MeshIdentity,
        limits: MeshLimits,
    ) -> Result<Self, String> {
        if identity.local() != &runtime {
            return Err("identity runtime mismatch".into());
        }
        Self::start_inner(
            runtime,
            node_id,
            bind,
            tls,
            Some(grant),
            Some(identity),
            limits,
        )
    }

    fn start_inner(
        runtime: RuntimeId,
        node_id: u16,
        bind: &str,
        tls: Arg,
        grant: Option<PeerGrant>,
        identity: Option<MeshIdentity>,
        limits: MeshLimits,
    ) -> Result<Self, String> {
        if [
            limits.queued_per_session,
            limits.queued_per_peer,
            limits.queued_global,
            limits.rpc_per_peer,
            limits.rpc_global,
        ]
        .contains(&0)
        {
            return Err("mesh limits must be nonzero".into());
        }
        if grant.as_ref().is_some_and(|g| g.local_runtime != runtime) {
            return Err("grant runtime mismatch".into());
        }
        let route = Self::route(&runtime);
        let inbound = Arg::Map(vec![
            (
                "per_connection".into(),
                Arg::Int(i64::try_from(limits.rpc_per_peer).map_err(|_| "invalid RPC limit")?),
            ),
            (
                "global".into(),
                Arg::Int(i64::try_from(limits.rpc_global).map_err(|_| "invalid RPC limit")?),
            ),
            (
                "payload_bytes".into(),
                Arg::Int(i64::try_from(MAX_AUTH_BYTES + 64).map_err(|_| "invalid payload limit")?),
            ),
        ]);
        let node = match leaf(
            "mesh:start_node",
            &[
                Arg::Int(i64::from(node_id)),
                Arg::Str(bind.into()),
                Arg::Strs(vec![route]),
                tls,
                Arg::Nil,
                Arg::Bool(true),
                inbound,
            ],
        )? {
            Reply::Int(node) => node,
            _ => return Err("invalid mesh start response".into()),
        };
        let endpoint = match leaf("mesh:addr", &[Arg::Int(node)]) {
            Ok(Reply::Str(endpoint)) => endpoint,
            other => {
                drop(leaf("mesh:stop_node", &[Arg::Int(node)]));
                return Err(format!("invalid mesh address: {other:?}"));
            }
        };
        Ok(Self {
            runtime,
            node,
            endpoint,
            grant: grant.map(|grant| IndexedGrant {
                origins: grant.origins.into_iter().collect(),
                destinations: grant.destinations.into_iter().collect(),
            }),
            identity,
            limits,
            sessions: HashMap::new(),
            ready: VecDeque::new(),
            queued_global: 0,
            queued_by_peer: HashMap::new(),
            pending: HashMap::new(),
            next_request: 1,
            replay: HashSet::new(),
            replay_expiry: BinaryHeap::new(),
            replay_limit: limits.queued_global.saturating_mul(64).max(1024),
            replay_clock: 0,
        })
    }

    pub fn route(runtime: &RuntimeId) -> String {
        format!("@host/{}:agent", runtime.as_str())
    }
    pub fn node_id(&self) -> i64 {
        self.node
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }
    /// Check whether the reactor has converged on a runtime route.
    pub fn route_hops(&self, runtime: &RuntimeId) -> Result<Option<i64>, String> {
        let routes = leaf("mesh:routes", &[Arg::Int(self.node)])?;
        let Some(Reply::List(rows)) = field(&routes, "routes") else {
            return Err("invalid mesh routes".into());
        };
        let route = Self::route(runtime);
        Ok(rows
            .iter()
            .find(|row| text(row, "route") == Some(route.as_str()))
            .and_then(|row| integer(row, "hops")))
    }

    pub(crate) fn permits_peer(&self, local: AgentHandle, peer: &AgentAddress) -> bool {
        let Some(identity) = &self.identity else {
            return false;
        };
        let Some(grant) = &self.grant else {
            return false;
        };
        let Ok(destination) = AgentAddress::new(self.runtime.clone(), local) else {
            return false;
        };
        identity.has_peer(&peer.runtime)
            && grant.origins.contains(peer)
            && grant.destinations.contains(&destination)
    }

    /// Link this endpoint to a Mesh peer. TLS and WebSocket arguments are
    /// passed to the existing reactor; they do not themselves establish the
    /// end-to-end identity needed by `grant` across a relay.
    pub fn link(&self, peer_id: u16, endpoint: &str, tls: Arg, headers: Arg) -> Result<(), String> {
        match leaf(
            "mesh:add_link",
            &[
                Arg::Int(self.node),
                Arg::Int(i64::from(peer_id)),
                Arg::Str(endpoint.into()),
                tls,
                headers,
            ],
        )? {
            Reply::Bool(true) => Ok(()),
            _ => Err("mesh link refused".into()),
        }
    }

    pub fn register(&mut self, handle: AgentHandle) -> Result<AgentAddress, String> {
        let address = AgentAddress::new(self.runtime.clone(), handle)?;
        if self.sessions.contains_key(&handle) {
            return Err("session already registered".into());
        }
        self.sessions.insert(handle, VecDeque::new());
        Ok(address)
    }

    /// Remove this session and its deliveries and completed receipts. In-flight
    /// RPCs retain capacity until the reactor reports their terminal outcome.
    pub fn unregister(&mut self, handle: AgentHandle) -> bool {
        let Some(queue) = self.sessions.remove(&handle) else {
            return false;
        };
        self.ready.retain(|id| *id != handle);
        for delivery in queue {
            self.release_delivery(&delivery);
        }
        self.pending.retain(|_, pending| {
            if pending.owner != Some(handle) {
                return true;
            }
            pending.owner = None;
            pending.completion.is_none()
        });
        true
    }

    /// Send a bounded RPC. Completion slots count against limits until taken.
    pub fn send(&mut self, envelope: &AgentEnvelope) -> Result<i64, String> {
        if envelope.origin.runtime != self.runtime
            || !envelope.origin.handle.is_kind(HandleKind::Agent)
            || !self.sessions.contains_key(&envelope.origin.handle)
        {
            return Err("origin is not a registered local session".into());
        }
        let peer = &envelope.destination.runtime;
        if self.pending.len() >= self.limits.rpc_global
            || self.pending.values().filter(|p| &p.peer == peer).count() >= self.limits.rpc_per_peer
        {
            return Err("mesh RPC limit reached".into());
        }
        let bytes = self
            .identity
            .as_ref()
            .ok_or("peer identity unavailable")?
            .seal(peer, &envelope.encode()?)?;
        let request = self.next_request;
        self.next_request = request.checked_add(1).ok_or("mesh request IDs exhausted")?;
        self.pending.insert(
            request,
            Pending {
                peer: peer.clone(),
                owner: Some(envelope.origin.handle),
                completion: None,
            },
        );
        if let Err(e) = leaf(
            "mesh:call_async",
            &[
                Arg::Int(self.node),
                Arg::Int(request),
                Arg::Str(Self::route(peer)),
                Arg::Bytes(bytes),
            ],
        ) {
            self.pending.remove(&request);
            return Err(e);
        }
        Ok(request)
    }

    pub fn take_completion(&mut self, request: i64) -> Option<MeshCompletion> {
        if self.pending.get(&request)?.completion.is_none() {
            return None;
        }
        self.pending.remove(&request)?.completion
    }

    /// Remove local RPC state and request cancellation. A true result does not
    /// mean the remote peer observed or honored that request.
    pub fn cancel_call(&mut self, request: i64) -> Result<bool, String> {
        if !self.pending.contains_key(&request) {
            return Ok(false);
        }
        let locally_removed = match leaf(
            "mesh:cancel_call",
            &[Arg::Int(self.node), Arg::Int(request)],
        )? {
            Reply::Bool(removed) => removed,
            _ => return Err("invalid cancellation result".into()),
        };
        self.pending.remove(&request);
        Ok(locally_removed)
    }

    /// Revoke a pinned peer and discard its queued deliveries and RPCs.
    pub fn disconnect_peer(&mut self, peer: &RuntimeId) -> Result<(), String> {
        if let Some(identity) = &mut self.identity {
            identity.revoke(peer);
        }
        let requests: Vec<i64> = self
            .pending
            .iter()
            .filter(|(_, p)| &p.peer == peer)
            .map(|(id, _)| *id)
            .collect();
        for id in requests {
            self.cancel_call(id)?;
        }
        let mut removed = Vec::new();
        for queue in self.sessions.values_mut() {
            queue.retain(|delivery| {
                if &delivery.envelope.origin.runtime == peer {
                    removed.push(delivery.envelope.origin.runtime.clone());
                    false
                } else {
                    true
                }
            });
        }
        for runtime in removed {
            self.queued_global -= 1;
            let count = self
                .queued_by_peer
                .get_mut(&runtime)
                .expect("queued peer accounting");
            *count -= 1;
            if *count == 0 {
                self.queued_by_peer.remove(&runtime);
            }
        }
        self.ready
            .retain(|id| self.sessions.get(id).is_some_and(|q| !q.is_empty()));
        Ok(())
    }

    pub fn receive(&mut self, handle: AgentHandle) -> Option<MeshDelivery> {
        let queue = self.sessions.get_mut(&handle)?;
        let delivery = queue.pop_front()?;
        if queue.is_empty() {
            if self.ready.front() == Some(&handle) {
                self.ready.pop_front();
            } else {
                self.ready.retain(|id| *id != handle);
            }
        }
        self.release_delivery(&delivery);
        Some(delivery)
    }

    /// Next session with queued input; `receive` advances its FIFO.
    pub fn next_ready(&self) -> Option<AgentHandle> {
        self.ready.front().copied()
    }

    fn release_delivery(&mut self, delivery: &MeshDelivery) {
        self.queued_global -= 1;
        let peer = &delivery.envelope.origin.runtime;
        let count = self
            .queued_by_peer
            .get_mut(peer)
            .expect("queued peer accounting");
        *count -= 1;
        if *count == 0 {
            self.queued_by_peer.remove(peer);
        }
    }

    /// Drain a bounded batch; never waits for a slow session to consume its queue.
    pub fn poll(&mut self, timeout_ms: i64) -> Result<(), String> {
        self.poll_admitting(timeout_ms, |_| Ok(()))
    }

    /// Apply host application admission after transport authorization and before ACK.
    pub fn poll_admitting(
        &mut self,
        timeout_ms: i64,
        admit: impl FnMut(&AgentEnvelope) -> Result<(), String>,
    ) -> Result<(), String> {
        self.poll_events(timeout_ms.clamp(0, 100), 64, false, admit)
            .map(|_| ())
    }

    /// Drain at most `max_events` queued Mesh events without blocking, returning
    /// the number of events consumed from the node queue.
    pub fn poll_bounded(
        &mut self,
        max_events: usize,
        server_only: bool,
        admit: impl FnMut(&AgentEnvelope) -> Result<(), String>,
    ) -> Result<usize, String> {
        let limit = i64::try_from(max_events.max(1)).map_err(|_| "mesh event limit overflow")?;
        self.poll_events(0, limit, server_only, admit)
    }

    fn poll_events(
        &mut self,
        timeout_ms: i64,
        max_events: i64,
        server_only: bool,
        mut admit: impl FnMut(&AgentEnvelope) -> Result<(), String>,
    ) -> Result<usize, String> {
        let abandoned: Vec<i64> = self
            .pending
            .iter()
            .filter(|(_, pending)| pending.owner.is_none())
            .map(|(id, _)| *id)
            .collect();
        for id in abandoned {
            if self.cancel_call(id).is_err() {
                break;
            }
        }
        let events = match leaf(
            "mesh:next_events",
            &[
                Arg::Int(self.node),
                Arg::Int(timeout_ms),
                Arg::Int(max_events),
                Arg::Bool(server_only),
            ],
        )? {
            Reply::List(events) => events,
            _ => return Err("invalid mesh events".into()),
        };
        let count = events.len();
        for event in events {
            match text(&event, "kind") {
                Some("request") => self.inbound(&event, &mut admit),
                Some("reply") => self.complete(&event),
                _ => {}
            }
        }
        Ok(count)
    }

    fn inbound(
        &mut self,
        event: &Reply,
        admit: &mut impl FnMut(&AgentEnvelope) -> Result<(), String>,
    ) {
        let Some(in_id) = integer(event, "in_id") else {
            return;
        };
        let result = self.accept(event, admit);
        let (route, arg) = match result {
            Ok(()) => ("mesh:reply", Arg::Bool(true)),
            Err(err) => ("mesh:reply_error", Arg::Str(err)),
        };
        drop(leaf(route, &[Arg::Int(self.node), Arg::Int(in_id), arg]));
    }

    fn accept(
        &mut self,
        event: &Reply,
        admit: &mut impl FnMut(&AgentEnvelope) -> Result<(), String>,
    ) -> Result<(), String> {
        let grant = self.grant.as_ref().ok_or("no trusted peer context")?;
        let bytes = match field(event, "payload") {
            Some(Reply::Bytes(bytes)) => bytes,
            _ => return Err("invalid mesh envelope".into()),
        };
        let (source, nonce, expires, payload) = self
            .identity
            .as_ref()
            .ok_or("peer identity unavailable")?
            .open(bytes)?;
        let current = now()?;
        if current < self.replay_clock {
            return Err("clock moved backwards".into());
        }
        self.replay_clock = current;
        while self
            .replay_expiry
            .peek()
            .is_some_and(|Reverse((expiry, _, _))| *expiry <= current)
        {
            let Reverse((_, peer, nonce)) = self.replay_expiry.pop().expect("replay expiry");
            self.replay.remove(&(peer, nonce));
        }
        if self.replay.contains(&(source.clone(), nonce)) || self.replay.len() >= self.replay_limit
        {
            return Err("replayed envelope or replay capacity exceeded".into());
        }
        let envelope = AgentEnvelope::decode_authorized(payload, |origin, destination| {
            origin.runtime == source
                && destination.runtime == self.runtime
                && grant.origins.contains(origin)
                && grant.destinations.contains(destination)
        })?;
        let destination = envelope.destination.handle;
        let queue = self.sessions.get(&destination).ok_or("unknown session")?;
        let was_empty = queue.is_empty();
        let peer_queued = self
            .queued_by_peer
            .get(&envelope.origin.runtime)
            .copied()
            .unwrap_or(0);
        if queue.len() >= self.limits.queued_per_session
            || peer_queued >= self.limits.queued_per_peer
            || self.queued_global >= self.limits.queued_global
        {
            return Err("mesh delivery queue full".into());
        }
        admit(&envelope)?;
        self.replay.insert((source.clone(), nonce));
        self.replay_expiry.push(Reverse((expires, source, nonce)));
        *self
            .queued_by_peer
            .entry(envelope.origin.runtime.clone())
            .or_default() += 1;
        self.queued_global += 1;
        self.sessions
            .get_mut(&destination)
            .ok_or("unknown session")?
            .push_back(MeshDelivery {
                envelope,
                hops: integer(event, "hops").unwrap_or(0),
            });
        if was_empty {
            self.ready.push_back(destination);
        }
        Ok(())
    }

    fn complete(&mut self, event: &Reply) {
        let Some(id) = integer(event, "req_id") else {
            return;
        };
        let Some(pending) = self.pending.get_mut(&id) else {
            return;
        };
        if pending.owner.is_none() {
            self.pending.remove(&id);
            return;
        }
        if pending.completion.is_some() {
            return;
        }
        pending.completion = Some(MeshCompletion {
            ok: matches!(field(event, "ok"), Some(Reply::Bool(true))),
            hops: integer(event, "hops").unwrap_or(0),
            error: text(event, "error").map(str::to_owned),
        });
    }
}

impl Drop for HostedMesh {
    fn drop(&mut self) {
        drop(leaf("mesh:stop_node", &[Arg::Int(self.node)]));
    }
}

#[cfg(test)]
#[path = "hosted_mesh_test.rs"]
mod tests;
