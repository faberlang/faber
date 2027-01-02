//! Opt-in hosted conversation tools over one caller-driven Mesh endpoint.
//!
//! Session bindings and peer grants are host capabilities, never read from a
//! model response. Mesh's transport acknowledgement only confirms queueing;
//! application replies are separate, fully correlated envelopes. The host must
//! call `poll` whenever its Mesh reactor can make progress. Peer provenance
//! remains the independently trusted boundary documented by `HostedMesh`.
use crate::agent_address::{AgentAddress, AgentEnvelope, MessageKind, RuntimeId};
use crate::hosted_mesh::HostedMesh;
use crate::{AgentHandle, AgentTool, CliDispatch, TaskOutcome, ToolCtx, ToolInvocation};
use radix_mcp::protocol::{ToolAnnotations, ToolDefinition};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};

type Finish = Box<dyn FnOnce(TaskOutcome) + Send>;
type Notify = dyn Fn() + Send + Sync;
struct Call {
    done: Finish,
    cancelled: Arc<AtomicBool>,
    expires: Instant,
}
struct Command {
    owner: AgentHandle,
    action: Action,
    call_id: String,
    args: Value,
    call: Call,
}
#[derive(Clone, Copy)]
enum Action {
    Send,
    Receive,
    Reply,
}
struct Session {
    generation: u64,
    address: AgentAddress,
    peers: Vec<AgentAddress>,
    inbox: VecDeque<u64>,
    waiting: Option<Call>,
}
struct Incoming {
    owner: AgentHandle,
    envelope: AgentEnvelope,
    expires: Instant,
}
struct Request {
    envelope: AgentEnvelope,
    call: Call,
}
struct Outbound {
    envelope: AgentEnvelope,
    completion: Option<Call>,
    expires: Instant,
}
struct Active {
    owner: AgentHandle,
    peer: RuntimeId,
    request: Option<String>,
    completion: Option<Call>,
    expires: Instant,
}
struct State {
    mesh: HostedMesh,
    capacity: usize,
    timeout: Duration,
    sessions: HashMap<AgentHandle, Session>,
    waiting_count: usize,
    waiting_owners: HashSet<AgentHandle>,
    commands: VecDeque<Command>,
    incoming: HashMap<u64, Incoming>,
    requests: HashMap<String, Request>,
    outbound: VecDeque<Outbound>,
    active: HashMap<i64, Active>,
    next: u64,
}
#[derive(Clone)]
pub struct HostedConversations {
    state: Arc<Mutex<State>>,
    notify: Arc<Notify>,
}

impl HostedConversations {
    pub fn new(
        mesh: HostedMesh,
        capacity: usize,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> Result<Self, String> {
        Self::with_timeout(mesh, capacity, Duration::from_secs(30), notify)
    }

    /// The owner must poll even when idle to enforce deadlines.
    pub fn with_timeout(
        mesh: HostedMesh,
        capacity: usize,
        timeout: Duration,
        notify: impl Fn() + Send + Sync + 'static,
    ) -> Result<Self, String> {
        if capacity == 0 || timeout.is_zero() || timeout > Duration::from_secs(86_400) {
            return Err("invalid conversation capacity or timeout".into());
        }
        Ok(Self {
            state: Arc::new(Mutex::new(State {
                mesh,
                capacity,
                timeout,
                sessions: HashMap::new(),
                waiting_count: 0,
                waiting_owners: HashSet::new(),
                commands: VecDeque::new(),
                incoming: HashMap::new(),
                requests: HashMap::new(),
                outbound: VecDeque::new(),
                active: HashMap::new(),
                next: 1,
            })),
            notify: Arc::new(notify),
        })
    }

    /// Register opt-in, session-bound tools; `peers` is a host-owned allowlist.
    pub fn register(
        &self,
        dispatch: &CliDispatch,
        local: AgentHandle,
        peers: Vec<AgentAddress>,
    ) -> Result<AgentAddress, String> {
        let mut s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if s.sessions.contains_key(&local) {
            return Err("conversation session already registered".into());
        }
        let mut unique = std::collections::HashSet::new();
        if peers
            .iter()
            .any(|peer| !s.mesh.permits_peer(local, peer) || !unique.insert(peer))
        {
            return Err("peer is not uniquely pinned and granted".into());
        }
        let generation = s.allocate()?;
        let address = s.mesh.register(local)?;
        s.sessions.insert(
            local,
            Session {
                generation,
                address: address.clone(),
                peers,
                inbox: VecDeque::new(),
                waiting: None,
            },
        );
        drop(s);
        for action in [Action::Send, Action::Receive, Action::Reply] {
            dispatch.register_tool(Arc::new(ConversationTool {
                service: self.clone(),
                owner: local,
                generation,
                action,
            }));
        }
        Ok(address)
    }

    /// Drive ready network events and queued tool operations without parking a thread.
    pub fn poll(&self) -> Result<(), String> {
        let mut done = Vec::new();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.cancelled(&mut done);
        let State {
            mesh,
            capacity,
            sessions,
            incoming,
            requests,
            ..
        } = &mut *state;
        let mut reserved: Vec<(AgentAddress, AgentAddress, String, String)> = incoming
            .values()
            .map(|i| {
                (
                    i.envelope.origin.clone(),
                    i.envelope.destination.clone(),
                    i.envelope.conversation.clone(),
                    i.envelope.request.clone(),
                )
            })
            .collect();
        let polled = mesh.poll_admitting(0, |envelope| match envelope.kind {
            MessageKind::Request => {
                if !sessions
                    .get(&envelope.destination.handle)
                    .is_some_and(|s| s.peers.contains(&envelope.origin))
                {
                    return Err("peer not authorized for session".into());
                }
                if reserved.len() >= *capacity {
                    return Err("conversation capacity exceeded".into());
                }
                let key = (
                    envelope.origin.clone(),
                    envelope.destination.clone(),
                    envelope.conversation.clone(),
                    envelope.request.clone(),
                );
                if reserved.contains(&key) {
                    return Err("duplicate conversation request".into());
                }
                reserved.push(key);
                Ok(())
            }
            MessageKind::Reply => {
                if requests
                    .get(&envelope.request)
                    .is_some_and(|r| reply_matches(&r.envelope, envelope))
                {
                    Ok(())
                } else {
                    Err("unknown conversation reply".into())
                }
            }
            MessageKind::Cancel => Err("conversation cancellation unavailable".into()),
        });
        if polled.is_ok() {
            state.tick(&mut done);
        }
        drop(state);
        for (call, result) in done {
            finish(call, result);
        }
        polled
    }

    /// Number of retained application correlations and pending work.
    pub fn pending(&self) -> usize {
        let s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        s.commands.len()
            + s.requests.len()
            + s.incoming.len()
            + s.outbound.len()
            + s.active.len()
            + s.waiting_count
    }

    /// Close a session and cancel its retained operations. The underlying
    /// transport keeps any in-flight charge until its own terminal outcome.
    pub fn unregister(&self, owner: AgentHandle) -> bool {
        let mut done = Vec::new();
        let mut s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(mut session) = s.sessions.remove(&owner) else {
            return false;
        };
        if let Some(call) = session.waiting.take() {
            s.waiting_count -= 1;
            s.waiting_owners.remove(&owner);
            done.push(call);
        }
        s.incoming.retain(|_, incoming| incoming.owner != owner);
        s.commands.retain_mut(|cmd| {
            if cmd.owner == owner {
                let call = std::mem::replace(
                    &mut cmd.call,
                    Call {
                        done: Box::new(|_| {}),
                        cancelled: Arc::new(AtomicBool::new(true)),
                        expires: Instant::now(),
                    },
                );
                done.push(call);
                false
            } else {
                true
            }
        });
        let keys: Vec<String> = s
            .requests
            .iter()
            .filter(|(_, request)| request.envelope.origin.handle == owner)
            .map(|(key, _)| key.clone())
            .collect();
        for key in keys {
            if let Some(request) = s.requests.remove(&key) {
                done.push(request.call);
            }
        }
        s.outbound.retain_mut(|outbound| {
            if outbound.envelope.origin.handle == owner {
                if let Some(call) = outbound.completion.take() {
                    done.push(call);
                }
                false
            } else {
                true
            }
        });
        let ids: Vec<i64> = s
            .active
            .iter()
            .filter(|(_, active)| active.owner == owner)
            .map(|(id, _)| *id)
            .collect();
        let mut cancel_available = true;
        for id in ids {
            if cancel_available && s.mesh.cancel_call(id).is_err() {
                cancel_available = false;
            }
            if let Some(active) = s.active.remove(&id)
                && let Some(call) = active.completion
            {
                done.push(call);
            }
        }
        s.mesh.unregister(owner);
        drop(s);
        for call in done {
            (call.done)(TaskOutcome::Cancelled);
        }
        true
    }

    /// Revoke a host-observed disconnected peer. This is local cleanup, not
    /// confirmation that the remote runtime stopped work or saw cancellation.
    pub fn disconnect_peer(&self, peer: &RuntimeId) -> Result<(), String> {
        let mut done = Vec::new();
        let mut s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        s.mesh.disconnect_peer(peer)?;
        // Keep revoked slots in place: model-visible peer indices must never
        // silently retarget a different peer after a disconnect.
        let no_peers: Vec<AgentHandle> = s
            .sessions
            .iter()
            .filter(|(owner, session)| {
                !session
                    .peers
                    .iter()
                    .any(|p| s.mesh.permits_peer(**owner, p))
            })
            .map(|(owner, _)| *owner)
            .collect();
        let mut no_wait = Vec::new();
        for owner in no_peers {
            if let Some(session) = s.sessions.get_mut(&owner)
                && let Some(call) = session.waiting.take()
            {
                done.push(call);
                no_wait.push(owner);
            }
        }
        for owner in no_wait {
            s.waiting_owners.remove(&owner);
        }
        s.waiting_count -= done.len();
        let tokens: Vec<u64> = s
            .incoming
            .iter()
            .filter(|(_, input)| &input.envelope.origin.runtime == peer)
            .map(|(id, _)| *id)
            .collect();
        for token in tokens {
            if let Some(input) = s.incoming.remove(&token)
                && let Some(session) = s.sessions.get_mut(&input.owner)
            {
                session.inbox.retain(|id| *id != token);
            }
        }
        let keys: Vec<String> = s
            .requests
            .iter()
            .filter(|(_, request)| &request.envelope.destination.runtime == peer)
            .map(|(key, _)| key.clone())
            .collect();
        for key in keys {
            if let Some(request) = s.requests.remove(&key) {
                done.push(request.call);
            }
        }
        s.outbound.retain_mut(|outbound| {
            if &outbound.envelope.destination.runtime == peer {
                if let Some(call) = outbound.completion.take() {
                    done.push(call);
                }
                false
            } else {
                true
            }
        });
        let ids: Vec<i64> = s
            .active
            .iter()
            .filter(|(_, active)| &active.peer == peer)
            .map(|(id, _)| *id)
            .collect();
        for id in ids {
            if let Some(active) = s.active.remove(&id)
                && let Some(call) = active.completion
            {
                done.push(call);
            }
        }
        drop(s);
        for call in done {
            finish(
                call,
                Err("peer disconnected locally; remote outcome unconfirmed".into()),
            );
        }
        Ok(())
    }

    /// Add a preprovisioned peer to one session; available only to the host.
    pub fn grant_peer(&self, owner: AgentHandle, peer: AgentAddress) -> Result<(), String> {
        let mut s = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !s.mesh.permits_peer(owner, &peer) {
            return Err("peer is not pinned and granted".into());
        }
        let session = s.sessions.get_mut(&owner).ok_or("session closed")?;
        if session.peers.contains(&peer) {
            return Err("peer already granted".into());
        }
        session.peers.push(peer);
        Ok(())
    }
}

fn finish(call: Call, result: Result<String, String>) {
    (call.done)(if call.cancelled.load(Ordering::Acquire) {
        TaskOutcome::Cancelled
    } else {
        result.into()
    });
}
fn field<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    args.get(key)
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty() && s.len() <= 256)
        .ok_or_else(|| format!("invalid {key}"))
}
fn reply_matches(request: &AgentEnvelope, reply: &AgentEnvelope) -> bool {
    request.origin == reply.destination
        && request.destination == reply.origin
        && request.conversation == reply.conversation
        && request.request == reply.request
        && request.tool_call_id == reply.tool_call_id
}
fn peer_output(envelope: &AgentEnvelope) -> Value {
    json!({"source":{"kind":"peer","runtime":envelope.origin.runtime.as_str(),"agent":envelope.origin.handle.to_string()},"message":envelope.payload})
}

struct ConversationTool {
    service: HostedConversations,
    owner: AgentHandle,
    generation: u64,
    action: Action,
}
impl AgentTool for ConversationTool {
    fn inherit_to_child(&self) -> bool {
        false
    }
    fn supports_hosted_async(&self) -> bool {
        true
    }
    fn definition(&self) -> ToolDefinition {
        let (name, description, schema) = match self.action {
            Action::Send => (
                "conversation_send",
                "Send a question to a host-authorized peer and wait for its reply.",
                json!({"type":"object", "properties":{"peer":{"type":"integer","minimum":0},"conversation":{"type":"string"},"message":{}},"required":["peer","conversation","message"]}),
            ),
            Action::Receive => (
                "conversation_receive",
                "Wait for an incoming question and receive its reply token.",
                json!({"type":"object","properties":{}}),
            ),
            Action::Reply => (
                "conversation_reply",
                "Reply once to a previously received question using its token.",
                json!({"type":"object","properties":{"token":{"type":"integer","minimum":1},"message":{}},"required":["token","message"]}),
            ),
        };
        ToolDefinition {
            name: name.into(),
            description: description.into(),
            input_schema: schema,
            annotations: ToolAnnotations {
                title: Some(name.into()),
                read_only_hint: Some(false),
                destructive_hint: Some(false),
                idempotent_hint: Some(false),
                open_world_hint: Some(true),
            },
        }
    }
    fn call(&self, _: &ToolCtx, _: &Value) -> Result<String, String> {
        Err("hosted conversation requires asynchronous dispatch".into())
    }
    fn start_hosted_async_controlled(
        &self,
        _: ToolCtx,
        args: Value,
        invocation: ToolInvocation,
        done: Finish,
    ) {
        let Some(id) = invocation
            .provider_call_id()
            .filter(|id| !id.is_empty() && id.len() <= 256)
        else {
            done(TaskOutcome::Failed("missing provider tool-call ID".into()));
            return;
        };
        let cancelled = Arc::new(AtomicBool::new(false));
        if let Some(control) = invocation.control() {
            let flag = cancelled.clone();
            let notify = self.service.notify.clone();
            control.on_cancel(move || {
                flag.store(true, Ordering::Release);
                notify();
            });
        }
        let mut state = self
            .service
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let call = Call {
            done,
            cancelled,
            expires: Instant::now() + state.timeout,
        };
        if !state
            .sessions
            .get(&self.owner)
            .is_some_and(|s| s.generation == self.generation)
            || state.commands.len() >= state.capacity
        {
            drop(state);
            finish(
                call,
                Err("conversation capacity exceeded or session closed".into()),
            );
            return;
        }
        state.commands.push_back(Command {
            owner: self.owner,
            action: self.action,
            call_id: id.into(),
            args,
            call,
        });
        drop(state);
        (self.service.notify)();
    }
}

impl State {
    fn tick(&mut self, done: &mut Vec<(Call, Result<String, String>)>) {
        self.cancelled(done);
        while let Some(command) = self.commands.pop_front() {
            self.command(command, done);
        }
        let ids: Vec<i64> = self.active.keys().copied().collect();
        for id in ids {
            if let Some(result) = self.mesh.take_completion(id) {
                let Some(active) = self.active.remove(&id) else {
                    continue;
                };
                if let Some(call) = active.completion {
                    done.push((
                        call,
                        if result.ok {
                            Ok(
                                json!({"status":"locally_submitted","remote_confirmation":false})
                                    .to_string(),
                            )
                        } else {
                            Err(result
                                .error
                                .clone()
                                .unwrap_or_else(|| "mesh send failed".into()))
                        },
                    ));
                }
                if !result.ok
                    && let Some(request) = active.request
                    && let Some(pending) = self.requests.remove(&request)
                {
                    done.push((
                        pending.call,
                        Err(result.error.unwrap_or_else(|| "mesh send failed".into())),
                    ));
                }
            }
        }
        while let Some(handle) = self.mesh.next_ready() {
            let Some(delivery) = self.mesh.receive(handle) else {
                break;
            };
            self.deliver(delivery.envelope, done);
        }
        while let Some(outbound) = self.outbound.pop_front() {
            match self.mesh.send(&outbound.envelope) {
                Ok(id) => {
                    let request = matches!(outbound.envelope.kind, MessageKind::Request)
                        .then(|| outbound.envelope.request.clone());
                    self.active.insert(
                        id,
                        Active {
                            owner: outbound.envelope.origin.handle,
                            peer: outbound.envelope.destination.runtime.clone(),
                            request,
                            completion: outbound.completion,
                            expires: outbound.expires,
                        },
                    );
                }
                Err(e) if e == "mesh RPC limit reached" => {
                    self.outbound.push_front(outbound);
                    break;
                }
                Err(e) => {
                    if let Some(call) = outbound.completion {
                        done.push((call, Err(e.clone())));
                    }
                    if matches!(outbound.envelope.kind, MessageKind::Request)
                        && let Some(request) = self.requests.remove(&outbound.envelope.request)
                    {
                        done.push((request.call, Err(e)));
                    }
                }
            }
        }
    }

    fn command(&mut self, cmd: Command, done: &mut Vec<(Call, Result<String, String>)>) {
        if cmd.call.cancelled.load(Ordering::Acquire) || Instant::now() >= cmd.call.expires {
            done.push((
                cmd.call,
                Err("local cancellation or deadline; remote outcome unconfirmed".into()),
            ));
            return;
        }
        match cmd.action {
            Action::Send => self.send(cmd, done),
            Action::Receive => self.receive(cmd, done),
            Action::Reply => self.reply(cmd, done),
        }
    }
    fn allocate(&mut self) -> Result<u64, String> {
        let n = self.next;
        self.next = n.checked_add(1).ok_or("correlation IDs exhausted")?;
        Ok(n)
    }
    fn send(&mut self, cmd: Command, done: &mut Vec<(Call, Result<String, String>)>) {
        let prepared = (|| {
            if self.requests.len() >= self.capacity
                || self.outbound.len() + self.active.len() >= self.capacity
            {
                return Err("conversation capacity exceeded".into());
            }
            let peer = cmd
                .args
                .get("peer")
                .and_then(Value::as_u64)
                .and_then(|n| usize::try_from(n).ok())
                .ok_or("invalid peer")?;
            let conversation = field(&cmd.args, "conversation")?.to_owned();
            let payload = cmd.args.get("message").cloned().ok_or("missing message")?;
            let session = self.sessions.get(&cmd.owner).ok_or("session closed")?;
            let origin = session.address.clone();
            let destination = session
                .peers
                .get(peer)
                .ok_or("peer not authorized")?
                .clone();
            if !self.mesh.permits_peer(cmd.owner, &destination) {
                return Err("peer not authorized".into());
            }
            let request = self.allocate()?.to_string();
            Ok(AgentEnvelope {
                origin,
                destination,
                conversation,
                request,
                kind: MessageKind::Request,
                tool_call_id: Some(cmd.call_id.clone()),
                payload,
            })
        })();
        match prepared {
            Ok(envelope) => {
                let expires = cmd.call.expires;
                self.requests.insert(
                    envelope.request.clone(),
                    Request {
                        envelope: envelope.clone(),
                        call: cmd.call,
                    },
                );
                self.outbound.push_back(Outbound {
                    envelope,
                    completion: None,
                    expires,
                });
            }
            Err(e) => done.push((cmd.call, Err(e))),
        }
    }
    fn receive(&mut self, cmd: Command, done: &mut Vec<(Call, Result<String, String>)>) {
        let Some(session) = self.sessions.get_mut(&cmd.owner) else {
            done.push((cmd.call, Err("session closed".into())));
            return;
        };
        if session.waiting.is_some() {
            done.push((cmd.call, Err("receive already pending".into())));
            return;
        }
        if let Some(token) = session.inbox.pop_front() {
            let result = self
                .incoming
                .get(&token)
                .filter(|inbound| inbound.owner == cmd.owner)
                .map(|incoming| {
                    let mut output = peer_output(&incoming.envelope);
                    output["token"] = json!(token);
                    output["conversation"] = json!(incoming.envelope.conversation);
                    output.to_string()
                })
                .ok_or_else(|| "queued conversation request no longer exists".to_owned());
            done.push((cmd.call, result));
        } else if self.waiting_count < self.capacity {
            session.waiting = Some(cmd.call);
            self.waiting_count += 1;
            self.waiting_owners.insert(cmd.owner);
        } else {
            done.push((cmd.call, Err("conversation capacity exceeded".into())));
        }
    }
    fn reply(&mut self, cmd: Command, done: &mut Vec<(Call, Result<String, String>)>) {
        let Some(token) = cmd.args.get("token").and_then(Value::as_u64) else {
            done.push((cmd.call, Err("invalid reply token".into())));
            return;
        };
        if self.outbound.len() + self.active.len() >= self.capacity {
            done.push((cmd.call, Err("conversation capacity exceeded".into())));
            return;
        }
        if !self
            .incoming
            .get(&token)
            .is_some_and(|inbound| inbound.owner == cmd.owner)
            || !self
                .sessions
                .get(&cmd.owner)
                .is_some_and(|session| !session.inbox.contains(&token))
        {
            done.push((cmd.call, Err("unknown reply token".into())));
            return;
        }
        let Some(payload) = cmd.args.get("message").cloned() else {
            done.push((cmd.call, Err("missing message".into())));
            return;
        };
        let Some(incoming) = self.incoming.remove(&token) else {
            done.push((cmd.call, Err("invalid or expired token".into())));
            return;
        };
        let incoming = incoming.envelope;
        let envelope = AgentEnvelope {
            origin: incoming.destination,
            destination: incoming.origin,
            conversation: incoming.conversation,
            request: incoming.request,
            kind: MessageKind::Reply,
            tool_call_id: incoming.tool_call_id,
            payload,
        };
        self.outbound.push_back(Outbound {
            envelope,
            expires: cmd.call.expires,
            completion: Some(cmd.call),
        });
    }
    fn deliver(&mut self, envelope: AgentEnvelope, done: &mut Vec<(Call, Result<String, String>)>) {
        match envelope.kind {
            MessageKind::Reply => {
                let valid = self.requests.get(&envelope.request).is_some_and(|r| {
                    r.envelope.origin == envelope.destination
                        && r.envelope.destination == envelope.origin
                        && r.envelope.conversation == envelope.conversation
                        && r.envelope.tool_call_id == envelope.tool_call_id
                });
                if valid && let Some(request) = self.requests.remove(&envelope.request) {
                    done.push((request.call, Ok(peer_output(&envelope).to_string())));
                }
            }
            MessageKind::Request => {
                if self.incoming.len() >= self.capacity {
                    return;
                }
                let owner = envelope.destination.handle;
                if !self
                    .sessions
                    .get(&owner)
                    .is_some_and(|s| s.peers.contains(&envelope.origin))
                {
                    return;
                }
                if self.incoming.values().any(|i| {
                    i.envelope.origin == envelope.origin
                        && i.envelope.destination == envelope.destination
                        && i.envelope.conversation == envelope.conversation
                        && i.envelope.request == envelope.request
                }) {
                    return;
                }
                let Ok(token) = self.allocate() else {
                    return;
                };
                let Some(session) = self.sessions.get_mut(&owner) else {
                    return;
                };
                let mut output = peer_output(&envelope);
                output["token"] = json!(token);
                output["conversation"] = json!(envelope.conversation);
                let output = output.to_string();
                self.incoming.insert(
                    token,
                    Incoming {
                        owner,
                        envelope,
                        expires: Instant::now() + self.timeout,
                    },
                );
                if let Some(call) = session.waiting.take() {
                    self.waiting_count -= 1;
                    self.waiting_owners.remove(&owner);
                    done.push((call, Ok(output)));
                } else {
                    session.inbox.push_back(token);
                }
            }
            MessageKind::Cancel => {}
        }
    }
    fn cancelled(&mut self, done: &mut Vec<(Call, Result<String, String>)>) {
        let now = Instant::now();
        let mut cancel_available = true;
        let waiting: Vec<AgentHandle> = self.waiting_owners.iter().copied().collect();
        for owner in waiting {
            let Some(session) = self.sessions.get_mut(&owner) else {
                continue;
            };
            if let Some(call) = session.waiting.as_ref()
                && (call.cancelled.load(Ordering::Acquire) || call.expires <= now)
                && let Some(call) = session.waiting.take()
            {
                self.waiting_count -= 1;
                self.waiting_owners.remove(&owner);
                done.push((
                    call,
                    Err("local cancellation or deadline; remote outcome unconfirmed".into()),
                ));
            }
        }
        let cancelled: Vec<String> = self
            .requests
            .iter()
            .filter(|(_, r)| r.call.cancelled.load(Ordering::Acquire) || r.call.expires <= now)
            .map(|(k, _)| k.clone())
            .collect();
        for key in cancelled {
            if let Some(request) = self.requests.remove(&key) {
                self.outbound.retain(|o| {
                    o.envelope.request != key || !matches!(o.envelope.kind, MessageKind::Request)
                });
                let ids: Vec<i64> = self
                    .active
                    .iter()
                    .filter(|(_, active)| active.request.as_deref() == Some(key.as_str()))
                    .map(|(id, _)| *id)
                    .collect();
                for id in ids {
                    if cancel_available && self.mesh.cancel_call(id).is_ok() {
                        self.active.remove(&id);
                    } else {
                        cancel_available = false;
                    }
                }
                done.push((
                    request.call,
                    Err("local cancellation or deadline; remote outcome unconfirmed".into()),
                ));
            }
        }
        let expired: Vec<u64> = self
            .incoming
            .iter()
            .filter(|(_, incoming)| incoming.expires <= now)
            .map(|(id, _)| *id)
            .collect();
        for token in expired {
            if let Some(incoming) = self.incoming.remove(&token)
                && let Some(session) = self.sessions.get_mut(&incoming.owner)
            {
                session.inbox.retain(|id| *id != token);
            }
        }
        self.outbound.retain_mut(|outbound| {
            if outbound.expires <= now
                || outbound
                    .completion
                    .as_ref()
                    .is_some_and(|call| call.cancelled.load(Ordering::Acquire))
            {
                if let Some(call) = outbound.completion.take() {
                    done.push((
                        call,
                        Err("local cancellation or deadline; remote outcome unconfirmed".into()),
                    ));
                }
                false
            } else {
                true
            }
        });
        let ids: Vec<i64> = self
            .active
            .iter()
            .filter(|(_, active)| {
                active.expires <= now
                    || active
                        .completion
                        .as_ref()
                        .is_some_and(|c| c.cancelled.load(Ordering::Acquire))
            })
            .map(|(id, _)| *id)
            .collect();
        for id in ids {
            if !cancel_available {
                break;
            }
            if self.mesh.cancel_call(id).is_ok()
                && let Some(active) = self.active.remove(&id)
                && let Some(call) = active.completion
            {
                done.push((
                    call,
                    Err("local cancellation or deadline; remote outcome unconfirmed".into()),
                ));
            } else if self.active.contains_key(&id) {
                break;
            }
        }
    }
}

#[cfg(all(test, unix))]
#[path = "conversation_test.rs"]
mod tests;
