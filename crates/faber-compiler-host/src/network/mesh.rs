//! Outbound and inbound `faber:mesh` tools (`mesh_node_start`, `mesh_link`,
//! `mesh_call`, `mesh_reply`, `mesh_events`, `mesh_node_stop`) backed by
//! `faber-leaf`'s OSPF-lite routing mesh and [`TaskSupervisor`].

use super::{
    DoneSignalSlot, MAX_RECORDED_EVENTS, NetworkManager, json_to_leaf_arg, leaf_reply_to_json,
    lock_unpoisoned, network_annotations, optional_bool, optional_str, optional_u64,
    parse_headers_object, require_i64, require_str, truncate_utf8_preview, wait_done_signal,
    wait_timeout_unpoisoned,
};
use crate::tasks::{TaskControl, TaskSupervisor};
use crate::{AgentTool, CliDispatch, ToolCtx};
use faber_leaf::{Arg, Reply};
use radix_mcp::protocol::ToolDefinition;
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU16, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

const PUMP_POLL_MS: i64 = 25;
const PUMP_MAX_BATCH: i64 = 64;
const STOP_WAIT_TIMEOUT: Duration = Duration::from_millis(300);
const DEFAULT_LINK_WAIT_MS: u64 = 2_000;
const DEFAULT_CALL_ROUTE_WAIT_MS: u64 = 500;
const ROUTE_POLL_SLEEP: Duration = Duration::from_millis(10);

pub(super) fn register(dispatch: &CliDispatch, manager: Arc<NetworkManager>) {
    dispatch.register_tool(Arc::new(MeshNodeStartTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(MeshLinkTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(MeshCallTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(MeshReplyTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(MeshEventsTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(MeshNodeStopTool { manager }));
}

struct MeshCallOutcome {
    ok: bool,
    hops: i64,
    data: Value,
    error: Option<String>,
}

struct RecordedMeshEvent {
    seq: u64,
    in_id: i64,
    route: String,
    hops: i64,
    payload: Value,
    pending: bool,
    replied: bool,
    cancelled: bool,
}

impl RecordedMeshEvent {
    fn to_json(&self) -> Value {
        json!({
            "seq": self.seq,
            "in_id": self.in_id,
            "route": self.route,
            "hops": self.hops,
            "payload": self.payload,
            "pending": self.pending,
            "replied": self.replied,
            "cancelled": self.cancelled,
        })
    }
}

struct MeshNodeEntry {
    handle: i64,
    node_id: u16,
    addr: String,
    task_id: Mutex<String>,
    notify: bool,
    echo: bool,
    auto_replies: HashMap<String, Value>,
    stop_flag: AtomicBool,
    running: AtomicBool,
    exited: (Mutex<bool>, Condvar),
    done_signal: DoneSignalSlot,
    pending_calls: Mutex<HashMap<i64, mpsc::Sender<MeshCallOutcome>>>,
    events: Mutex<VecDeque<RecordedMeshEvent>>,
}

impl MeshNodeEntry {
    fn summary(&self) -> Value {
        let events = lock_unpoisoned(&self.events);
        let pending = events.iter().filter(|e| e.pending).count();
        let task_id = lock_unpoisoned(&self.task_id).clone();
        json!({
            "handle": self.handle,
            "node_id": self.node_id,
            "addr": self.addr,
            "task_id": task_id,
            "running": self.running.load(Ordering::Acquire),
            "notify": self.notify,
            "echo": self.echo,
            "recorded_events": events.len(),
            "pending_requests": pending,
        })
    }

    fn record_event(&self, event: RecordedMeshEvent) {
        let mut guard = lock_unpoisoned(&self.events);
        if guard.len() >= MAX_RECORDED_EVENTS {
            drop(guard.pop_front());
        }
        guard.push_back(event);
    }

    fn mark_replied(&self, in_id: i64) {
        let mut guard = lock_unpoisoned(&self.events);
        if let Some(item) = guard.iter_mut().rev().find(|e| e.in_id == in_id) {
            item.pending = false;
            item.replied = true;
        }
    }

    fn mark_cancelled(&self, in_id: i64) {
        let mut guard = lock_unpoisoned(&self.events);
        if let Some(item) = guard.iter_mut().rev().find(|e| e.in_id == in_id) {
            item.pending = false;
            item.cancelled = true;
        }
    }

    fn fail_pending_calls(&self, message: &str) {
        let waiters: Vec<mpsc::Sender<MeshCallOutcome>> = lock_unpoisoned(&self.pending_calls)
            .drain()
            .map(|(_, tx)| tx)
            .collect();
        for tx in waiters {
            drop(tx.send(MeshCallOutcome {
                ok: false,
                hops: 0,
                data: Value::Null,
                error: Some(message.to_owned()),
            }));
        }
    }

    fn mark_exited(&self) {
        self.running.store(false, Ordering::Release);
        let mut done = lock_unpoisoned(&self.exited.0);
        *done = true;
        self.exited.1.notify_all();
    }

    fn wait_exited(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        let mut done = lock_unpoisoned(&self.exited.0);
        while !*done {
            let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
                break;
            };
            let (next, _) = wait_timeout_unpoisoned(&self.exited.1, done, rem);
            done = next;
        }
    }
}

pub(super) struct MeshRegistry {
    next_node_id: AtomicU16,
    next_req_id: AtomicI64,
    next_event_seq: AtomicU64,
    nodes: Mutex<BTreeMap<i64, Arc<MeshNodeEntry>>>,
}

impl MeshRegistry {
    pub(super) fn new() -> Self {
        Self {
            next_node_id: AtomicU16::new(1),
            next_req_id: AtomicI64::new(1),
            next_event_seq: AtomicU64::new(1),
            nodes: Mutex::new(BTreeMap::new()),
        }
    }

    fn alloc_node_id(&self) -> u16 {
        let nodes = lock_unpoisoned(&self.nodes);
        for _ in 0..u16::MAX {
            let candidate = self.next_node_id.fetch_add(1, Ordering::Relaxed);
            if candidate == 0 {
                continue;
            }
            if !nodes
                .values()
                .any(|n| n.running.load(Ordering::Acquire) && n.node_id == candidate)
            {
                return candidate;
            }
        }
        self.next_node_id.fetch_add(1, Ordering::Relaxed)
    }

    fn stop_entry(entry: &MeshNodeEntry) {
        entry.stop_flag.store(true, Ordering::Release);
        drop(faber_leaf::serve(
            "mesh:stop_node",
            &[Arg::Int(entry.handle)],
        ));
        entry.fail_pending_calls("mesh node stopped");
        entry.wait_exited(STOP_WAIT_TIMEOUT);
        wait_done_signal(&entry.done_signal, STOP_WAIT_TIMEOUT);
    }

    pub(super) fn stop_all(&self) {
        let entries: Vec<Arc<MeshNodeEntry>> =
            lock_unpoisoned(&self.nodes).values().cloned().collect();
        for entry in entries {
            Self::stop_entry(&entry);
        }
    }
}

struct MeshNodeStartTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for MeshNodeStartTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "mesh_node_start".to_owned(),
            description: "Start a local faber:mesh OSPF-lite node with a detached event pump. Supports tcp://, unix://, ws:// endpoints, advertised routes, auto_replies/echo, and optional inbox notify on inbound mesh requests."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "node_id": { "type": "integer", "description": "Optional unique mesh node id 0..=65535 (auto-assigned if omitted)" },
                    "endpoint": { "type": "string", "description": "Bind endpoint (default: 'tcp://127.0.0.1:0'; supports tcp://, unix://, ws://)" },
                    "routes": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of routes served by this node (e.g. ['@demo/ping:echo'])"
                    },
                    "accept_peers": { "type": "boolean", "description": "Dynamically admit inbound peer links without requiring symmetric add_link (default: true)" },
                    "echo": { "type": "boolean", "description": "Automatically reply to inbound requests echoing { route, payload } (default: false)" },
                    "auto_replies": {
                        "type": "object",
                        "description": "Optional map of route -> JSON value to reply automatically on inbound requests"
                    },
                    "notify": { "type": "boolean", "description": "Push inbox notifications on inbound mesh requests (default: false)" }
                },
                "required": []
            }),
            annotations: network_annotations("Start Mesh Node"),
        }
    }

    fn manages_own_task(&self) -> bool {
        true
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let node_id = match arguments.get("node_id") {
            None | Some(Value::Null) => self.manager.mesh.alloc_node_id(),
            Some(_) => {
                u16::try_from(optional_u64(arguments, "node_id", 1, 0, 65_535)?).unwrap_or(1)
            }
        };
        let endpoint = optional_str(arguments, "endpoint")?
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("tcp://127.0.0.1:0");
        let routes = parse_string_list(arguments.get("routes"), "routes")?;
        let accept_peers = optional_bool(arguments, "accept_peers", true)?;
        let echo = optional_bool(arguments, "echo", false)?;
        let notify = optional_bool(arguments, "notify", false)?;
        let auto_replies = parse_auto_replies(arguments.get("auto_replies"))?;

        let start_reply = faber_leaf::serve(
            "mesh:start_node",
            &[
                Arg::Int(i64::from(node_id)),
                Arg::Str(endpoint.to_owned()),
                Arg::Strs(routes.clone()),
                Arg::Nil,
                Arg::Nil,
                Arg::Bool(accept_peers),
            ],
        )
        .ok_or_else(|| "mesh:start_node leaf unavailable".to_owned())?
        .map_err(|err| err.to_string())?;
        let Reply::Int(handle) = start_reply else {
            return Err("unexpected mesh:start_node reply".to_owned());
        };

        let addr_reply = match faber_leaf::serve("mesh:addr", &[Arg::Int(handle)]) {
            Some(Ok(Reply::Str(addr))) => addr,
            Some(Ok(_)) => {
                drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(handle)]));
                return Err("unexpected mesh:addr reply".to_owned());
            }
            Some(Err(err)) => {
                drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(handle)]));
                return Err(err.to_string());
            }
            None => {
                drop(faber_leaf::serve("mesh:stop_node", &[Arg::Int(handle)]));
                return Err("mesh:addr leaf unavailable".to_owned());
            }
        };

        let entry = Arc::new(MeshNodeEntry {
            handle,
            node_id,
            addr: addr_reply.clone(),
            task_id: Mutex::new(String::new()),
            notify,
            echo,
            auto_replies,
            stop_flag: AtomicBool::new(false),
            running: AtomicBool::new(true),
            exited: (Mutex::new(false), Condvar::new()),
            done_signal: Mutex::new(None),
            pending_calls: Mutex::new(HashMap::new()),
            events: Mutex::new(VecDeque::new()),
        });
        lock_unpoisoned(&self.manager.mesh.nodes).insert(handle, Arc::clone(&entry));

        let manager = Arc::clone(&self.manager);
        let entry_for_pump = Arc::clone(&entry);
        let tasks = ctx.tasks.clone();
        let (task_id, done_signal) =
            ctx.tasks
                .spawn_tracked_with_id("mesh_node_start", notify, move |tid, control| {
                    Ok(run_mesh_pump(
                        &manager,
                        &entry_for_pump,
                        &tasks,
                        &tid,
                        &control,
                    ))
                });
        lock_unpoisoned(&entry.task_id).clone_from(&task_id);
        *lock_unpoisoned(&entry.done_signal) = Some(done_signal);

        let payload = json!({
            "handle": handle,
            "node_id": node_id,
            "addr": addr_reply,
            "task_id": task_id,
            "routes": routes,
            "notify": notify,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct MeshLinkTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for MeshLinkTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "mesh_link".to_owned(),
            description: "Connect a running mesh node to a peer endpoint and/or add local routes, optionally waiting for a route to converge in the OSPF-lite routing table."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "handle": { "type": "integer", "description": "Local mesh node handle returned by mesh_node_start" },
                    "peer_id": { "type": "integer", "description": "Remote peer node_id 0..=65535 (required with endpoint)" },
                    "endpoint": { "type": "string", "description": "Remote peer endpoint (e.g. tcp://127.0.0.1:54321)" },
                    "headers": { "type": "object", "additionalProperties": { "type": "string" }, "description": "Optional WebSocket upgrade headers for ws:// or wss:// links" },
                    "bidirectional": { "type": "boolean", "description": "When peer_id/endpoint matches another local mesh node in this session, also link the peer back automatically so symmetric tcp:///unix:// links converge regardless of node_id order (default: true)" },
                    "add_routes": { "type": "array", "items": { "type": "string" }, "description": "Optional additional routes to advertise on this node" },
                    "wait_for_route": { "type": "string", "description": "Optional route name to wait for convergence before returning" },
                    "wait_timeout_ms": { "type": "integer", "description": "Convergence wait timeout in milliseconds (default: 2000)" }
                },
                "required": ["handle"]
            }),
            annotations: network_annotations("Link Mesh Peer"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let handle = require_i64(arguments, "handle")?;
        let entry = lock_unpoisoned(&self.manager.mesh.nodes)
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("unknown mesh node handle {handle}"))?;
        if !entry.running.load(Ordering::Acquire) {
            return Err(format!("mesh node handle {handle} is stopped"));
        }
        let add_routes = parse_string_list(arguments.get("add_routes"), "add_routes")?;
        let endpoint = optional_str(arguments, "endpoint")?
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let has_peer = arguments.get("peer_id").is_some_and(|v| !v.is_null());

        if endpoint.is_none() && !has_peer && add_routes.is_empty() {
            return Err("provide peer_id + endpoint and/or add_routes".to_owned());
        }
        let mut linked = false;
        let mut reciprocal_linked = false;
        let bidirectional = optional_bool(arguments, "bidirectional", true)?;
        if let Some(ep) = endpoint {
            if !has_peer {
                return Err("missing required argument: peer_id".to_owned());
            }
            let peer_id = u16::try_from(optional_u64(arguments, "peer_id", 0, 0, 65_535)?)
                .map_err(|_| "peer_id out of range".to_owned())?;
            let headers = parse_headers_object(arguments.get("headers"))?;
            let headers_arg = if headers.is_empty() {
                Arg::Nil
            } else {
                Arg::Map(headers.into_iter().map(|(k, v)| (k, Arg::Str(v))).collect())
            };
            let reply = faber_leaf::serve(
                "mesh:add_link",
                &[
                    Arg::Int(handle),
                    Arg::Int(i64::from(peer_id)),
                    Arg::Str(ep.to_owned()),
                    Arg::Nil,
                    headers_arg.clone(),
                ],
            )
            .ok_or_else(|| "mesh:add_link leaf unavailable".to_owned())?
            .map_err(|err| err.to_string())?;
            linked = matches!(reply, Reply::Bool(true));

            if bidirectional {
                let local_peer = lock_unpoisoned(&self.manager.mesh.nodes)
                    .values()
                    .find(|other| {
                        other.handle != handle
                            && other.running.load(Ordering::Acquire)
                            && other.node_id == peer_id
                            && other.addr == ep
                    })
                    .cloned();
                if let Some(peer_entry) = local_peer {
                    let back = faber_leaf::serve(
                        "mesh:add_link",
                        &[
                            Arg::Int(peer_entry.handle),
                            Arg::Int(i64::from(entry.node_id)),
                            Arg::Str(entry.addr.clone()),
                            Arg::Nil,
                            headers_arg,
                        ],
                    );
                    reciprocal_linked = matches!(back, Some(Ok(Reply::Bool(true))));
                }
            }
        } else if has_peer {
            return Err("missing required argument: endpoint".to_owned());
        }

        for route in &add_routes {
            drop(
                faber_leaf::serve(
                    "mesh:add_route",
                    &[Arg::Int(handle), Arg::Str(route.clone())],
                )
                .ok_or_else(|| "mesh:add_route leaf unavailable".to_owned())?
                .map_err(|err| err.to_string())?,
            );
        }

        let wait_timeout_ms = optional_u64(
            arguments,
            "wait_timeout_ms",
            DEFAULT_LINK_WAIT_MS,
            50,
            30_000,
        )?;
        let converged = if let Some(target_route) = optional_str(arguments, "wait_for_route")?
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            wait_for_mesh_route(handle, target_route, Duration::from_millis(wait_timeout_ms))
        } else {
            true
        };

        let routes = query_mesh_json("mesh:routes", handle);
        let stats = query_mesh_json("mesh:stats", handle);
        let payload = json!({
            "handle": handle,
            "linked": linked,
            "reciprocal_linked": reciprocal_linked,
            "converged": converged,
            "routes": routes,
            "stats": stats,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct MeshCallTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for MeshCallTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "mesh_call".to_owned(),
            description: "Send an outbound RPC call across a running faber:mesh node and return the reply. Supports parallel batching and detached=true / notify=false."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "handle": { "type": "integer", "description": "Local mesh node handle returned by mesh_node_start" },
                    "route": { "type": "string", "description": "Target mesh route (e.g. '@demo/ping:echo')" },
                    "payload": { "description": "Optional JSON payload sent with the mesh call" },
                    "timeout_ms": { "type": "integer", "description": "Reply timeout in milliseconds (default: 10000, range: 100..=120000)" },
                    "wait_for_route_ms": { "type": "integer", "description": "Brief route-convergence wait before sending (default: 500, 0 to disable)" }
                },
                "required": ["handle", "route"]
            }),
            annotations: network_annotations("Mesh RPC Call"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let handle = require_i64(arguments, "handle")?;
        let route = require_str(arguments, "route")?;
        let payload_val = arguments.get("payload").cloned().unwrap_or(Value::Null);
        let timeout_ms = optional_u64(
            arguments,
            "timeout_ms",
            self.manager.config.mesh_timeout_ms,
            100,
            120_000,
        )?;
        let wait_route_ms = optional_u64(
            arguments,
            "wait_for_route_ms",
            DEFAULT_CALL_ROUTE_WAIT_MS,
            0,
            30_000,
        )?;

        let entry = lock_unpoisoned(&self.manager.mesh.nodes)
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("unknown mesh node handle {handle}"))?;
        if !entry.running.load(Ordering::Acquire) {
            return Err(format!("mesh node handle {handle} is stopped"));
        }

        if wait_route_ms > 0 {
            wait_for_mesh_route(handle, route, Duration::from_millis(wait_route_ms));
        }

        let req_id = self
            .manager
            .mesh
            .next_req_id
            .fetch_add(1, Ordering::Relaxed);
        let (tx, rx) = mpsc::channel();
        lock_unpoisoned(&entry.pending_calls).insert(req_id, tx);

        let sent = faber_leaf::serve(
            "mesh:call_async",
            &[
                Arg::Int(handle),
                Arg::Int(req_id),
                Arg::Str(route.to_owned()),
                json_to_leaf_arg(&payload_val),
            ],
        );
        match sent {
            Some(Ok(_)) => {}
            Some(Err(err)) => {
                drop(lock_unpoisoned(&entry.pending_calls).remove(&req_id));
                return Err(err.to_string());
            }
            None => {
                drop(lock_unpoisoned(&entry.pending_calls).remove(&req_id));
                return Err("mesh:call_async leaf unavailable".to_owned());
            }
        }

        match rx.recv_timeout(Duration::from_millis(timeout_ms)) {
            Ok(outcome) => {
                let mut out = json!({
                    "ok": outcome.ok,
                    "hops": outcome.hops,
                });
                if let Value::Object(fields) = &mut out {
                    if outcome.ok {
                        fields.insert("data".to_owned(), outcome.data);
                    } else if let Some(err) = outcome.error {
                        fields.insert("error".to_owned(), Value::String(err));
                    }
                }
                serde_json::to_string_pretty(&out).map_err(|err| err.to_string())
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                drop(lock_unpoisoned(&entry.pending_calls).remove(&req_id));
                Err(format!(
                    "mesh call to '{route}' timed out after {timeout_ms}ms"
                ))
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                Err(format!("mesh node handle {handle} stopped during call"))
            }
        }
    }
}

struct MeshReplyTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for MeshReplyTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "mesh_reply".to_owned(),
            description: "Reply to an inbound mesh request received by a local mesh node (via mesh_events or inbox notification)."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "handle": { "type": "integer", "description": "Local mesh node handle" },
                    "in_id": { "type": "integer", "description": "Inbound request in_id" },
                    "payload": { "description": "JSON response payload (ignored if error is set)" },
                    "error": { "type": "string", "description": "Optional error string to fail the inbound request instead of replying" }
                },
                "required": ["handle", "in_id"]
            }),
            annotations: network_annotations("Reply to Mesh Request"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let handle = require_i64(arguments, "handle")?;
        let entry = lock_unpoisoned(&self.manager.mesh.nodes)
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("unknown mesh node handle {handle}"))?;
        if !entry.running.load(Ordering::Acquire) {
            return Err(format!("mesh node handle {handle} is stopped"));
        }
        let in_id = require_i64(arguments, "in_id")?;
        let error_msg = optional_str(arguments, "error")?
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if let Some(msg) = error_msg {
            drop(
                faber_leaf::serve(
                    "mesh:reply_error",
                    &[Arg::Int(handle), Arg::Int(in_id), Arg::Str(msg.to_owned())],
                )
                .ok_or_else(|| "mesh:reply_error leaf unavailable".to_owned())?
                .map_err(|err| err.to_string())?,
            );
        } else {
            let payload_val = arguments.get("payload").cloned().unwrap_or(Value::Null);
            drop(
                faber_leaf::serve(
                    "mesh:reply",
                    &[
                        Arg::Int(handle),
                        Arg::Int(in_id),
                        json_to_leaf_arg(&payload_val),
                    ],
                )
                .ok_or_else(|| "mesh:reply leaf unavailable".to_owned())?
                .map_err(|err| err.to_string())?,
            );
        }

        entry.mark_replied(in_id);
        let payload = json!({
            "handle": handle,
            "in_id": in_id,
            "replied": true,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct MeshEventsTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for MeshEventsTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "mesh_events".to_owned(),
            description: "Inspect recorded inbound requests, routing table, and stats for a local mesh node (or omit handle to list all local mesh nodes)."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "handle": { "type": "integer", "description": "Optional mesh node handle (omit to list all nodes)" },
                    "since_seq": { "type": "integer", "description": "Only return events with seq > since_seq" },
                    "pending_only": { "type": "boolean", "description": "Only return inbound requests still awaiting mesh_reply" },
                    "limit": { "type": "integer", "description": "Maximum events to return (default: 50, max: 256)" }
                },
                "required": []
            }),
            annotations: network_annotations("Inspect Mesh Node Events"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let handle = match arguments.get("handle") {
            None | Some(Value::Null) => None,
            Some(_) => Some(require_i64(arguments, "handle")?),
        };
        let Some(handle) = handle else {
            let nodes: Vec<Value> = lock_unpoisoned(&self.manager.mesh.nodes)
                .values()
                .map(|entry| entry.summary())
                .collect();
            return serde_json::to_string_pretty(&json!({ "nodes": nodes }))
                .map_err(|err| err.to_string());
        };
        let entry = lock_unpoisoned(&self.manager.mesh.nodes)
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("unknown mesh node handle {handle}"))?;
        let since_seq = optional_u64(arguments, "since_seq", 0, 0, u64::MAX)?;
        let pending_only = optional_bool(arguments, "pending_only", false)?;
        let limit = usize::try_from(optional_u64(arguments, "limit", 50, 1, 256)?).unwrap_or(50);

        let events: Vec<Value> = lock_unpoisoned(&entry.events)
            .iter()
            .filter(|e| e.seq > since_seq && (!pending_only || e.pending))
            .take(limit)
            .map(RecordedMeshEvent::to_json)
            .collect();
        let routes = query_mesh_json("mesh:routes", handle);
        let stats = query_mesh_json("mesh:stats", handle);
        let payload = json!({
            "node": entry.summary(),
            "routes": routes,
            "stats": stats,
            "events": events,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct MeshNodeStopTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for MeshNodeStopTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "mesh_node_stop".to_owned(),
            description: "Stop a running local faber:mesh node and clean up its links and socket."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "handle": { "type": "integer", "description": "Mesh node handle returned by mesh_node_start" }
                },
                "required": ["handle"]
            }),
            annotations: network_annotations("Stop Mesh Node"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let handle = require_i64(arguments, "handle")?;
        let entry = lock_unpoisoned(&self.manager.mesh.nodes)
            .get(&handle)
            .cloned()
            .ok_or_else(|| format!("unknown mesh node handle {handle}"))?;
        MeshRegistry::stop_entry(&entry);
        let payload = json!({
            "handle": handle,
            "stopped": true,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

fn parse_string_list(value: Option<&Value>, key: &str) -> Result<Vec<String>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let arr = value
        .as_array()
        .ok_or_else(|| format!("argument '{key}' must be an array of strings"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let text = item
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| format!("argument '{key}' entries must be non-empty strings"))?;
        out.push(text.to_owned());
    }
    Ok(out)
}

fn parse_auto_replies(value: Option<&Value>) -> Result<HashMap<String, Value>, String> {
    let Some(value) = value else {
        return Ok(HashMap::new());
    };
    if value.is_null() {
        return Ok(HashMap::new());
    }
    let map = value
        .as_object()
        .ok_or_else(|| "argument 'auto_replies' must be an object".to_owned())?;
    Ok(map.iter().map(|(k, v)| (k.clone(), v.clone())).collect())
}

fn query_mesh_json(route: &str, handle: i64) -> Value {
    match faber_leaf::serve(route, &[Arg::Int(handle)]) {
        Some(Ok(reply)) => leaf_reply_to_json(&reply),
        _ => Value::Null,
    }
}

fn wait_for_mesh_route(handle: i64, target_route: &str, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    loop {
        let routes_json = query_mesh_json("mesh:routes", handle);
        let found = routes_json
            .get("routes")
            .and_then(Value::as_array)
            .is_some_and(|rows| {
                rows.iter()
                    .any(|row| row.get("route").and_then(Value::as_str) == Some(target_route))
            });
        if found {
            return true;
        }
        if Instant::now() >= deadline {
            return false;
        }
        thread::sleep(ROUTE_POLL_SLEEP);
    }
}

fn run_mesh_pump(
    manager: &NetworkManager,
    entry: &Arc<MeshNodeEntry>,
    tasks: &TaskSupervisor,
    task_id: &str,
    control: &TaskControl,
) -> String {
    let cancel_entry = Arc::clone(entry);
    control.on_cancel(move || {
        cancel_entry.stop_flag.store(true, Ordering::Release);
        drop(faber_leaf::serve(
            "mesh:stop_node",
            &[Arg::Int(cancel_entry.handle)],
        ));
        cancel_entry.fail_pending_calls("mesh node cancelled");
    });

    while !entry.stop_flag.load(Ordering::Acquire) && !control.is_cancelled() {
        let batch = faber_leaf::serve(
            "mesh:next_events",
            &[
                Arg::Int(entry.handle),
                Arg::Int(PUMP_POLL_MS),
                Arg::Int(PUMP_MAX_BATCH),
                Arg::Bool(false),
            ],
        );
        let events = match batch {
            Some(Ok(Reply::List(items))) => items,
            Some(Ok(_)) => Vec::new(),
            Some(Err(_)) | None => break,
        };
        let mut shutdown = false;
        for item in events {
            let ev = leaf_reply_to_json(&item);
            let kind = ev.get("kind").and_then(Value::as_str).unwrap_or_default();
            match kind {
                "shutdown" => {
                    shutdown = true;
                    break;
                }
                "reply" => handle_mesh_reply_event(entry, &ev),
                "request" => handle_mesh_request_event(manager, entry, tasks, task_id, &ev),
                "inbound_cancel" => {
                    if let Some(in_id) = ev.get("in_id").and_then(Value::as_i64) {
                        entry.mark_cancelled(in_id);
                    }
                }
                _ => {}
            }
        }
        if shutdown {
            break;
        }
    }

    drop(faber_leaf::serve(
        "mesh:stop_node",
        &[Arg::Int(entry.handle)],
    ));
    entry.fail_pending_calls("mesh node stopped");
    entry.mark_exited();
    format!(
        "mesh node {} (handle {}) stopped",
        entry.node_id, entry.handle
    )
}

fn handle_mesh_reply_event(entry: &MeshNodeEntry, ev: &Value) {
    let Some(req_id) = ev.get("req_id").and_then(Value::as_i64) else {
        return;
    };
    let Some(tx) = lock_unpoisoned(&entry.pending_calls).remove(&req_id) else {
        return;
    };
    let ok = ev.get("ok").and_then(Value::as_bool).unwrap_or(false);
    let hops = ev.get("hops").and_then(Value::as_i64).unwrap_or(0);
    let data = ev.get("data").cloned().unwrap_or(Value::Null);
    let error = ev
        .get("error")
        .and_then(Value::as_str)
        .map(ToOwned::to_owned);
    drop(tx.send(MeshCallOutcome {
        ok,
        hops,
        data,
        error,
    }));
}

fn handle_mesh_request_event(
    manager: &NetworkManager,
    entry: &MeshNodeEntry,
    tasks: &TaskSupervisor,
    task_id: &str,
    ev: &Value,
) {
    let in_id = ev.get("in_id").and_then(Value::as_i64).unwrap_or(0);
    let route = ev
        .get("route")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let hops = ev.get("hops").and_then(Value::as_i64).unwrap_or(0);
    let payload = ev.get("payload").cloned().unwrap_or(Value::Null);

    let auto_reply = entry.auto_replies.get(&route).cloned().or_else(|| {
        if entry.echo {
            Some(json!({ "route": route, "payload": payload }))
        } else {
            None
        }
    });

    let replied = if let Some(reply_val) = auto_reply {
        drop(faber_leaf::serve(
            "mesh:reply",
            &[
                Arg::Int(entry.handle),
                Arg::Int(in_id),
                json_to_leaf_arg(&reply_val),
            ],
        ));
        true
    } else {
        false
    };

    let seq = manager.mesh.next_event_seq.fetch_add(1, Ordering::Relaxed);
    entry.record_event(RecordedMeshEvent {
        seq,
        in_id,
        route: route.clone(),
        hops,
        payload: payload.clone(),
        pending: !replied,
        replied,
        cancelled: false,
    });

    if entry.notify {
        let raw_payload = payload.to_string();
        let (snippet, _) = truncate_utf8_preview(&raw_payload, 512);
        let note = if replied {
            format!(
                "mesh node {} (handle {}) auto-replied to in_id={} route={}\n{}",
                entry.node_id, entry.handle, in_id, route, snippet
            )
        } else {
            format!(
                "mesh node {} (handle {}) received in_id={} route={} (awaiting mesh_reply)\n{}",
                entry.node_id, entry.handle, in_id, route, snippet
            )
        };
        tasks.push_event(task_id, note);
    }
}
