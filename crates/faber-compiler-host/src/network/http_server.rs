//! Inbound local HTTP/1.1 server tools (`http_server_start`,
//! `http_server_requests`, `http_server_respond`, `http_server_stop`) backed
//! by `TaskSupervisor` detached workers.

use super::http_wire::{ParsedHttpRequest, read_http_request, write_simple_response};
use super::{
    DoneSignalSlot, MAX_CONCURRENT_CONNS, MAX_RECORDED_EVENTS, NetworkManager, lock_unpoisoned,
    network_annotations, optional_bool, optional_str, optional_u64, parse_headers_object,
    require_str, truncate_utf8_preview, wait_done_signal, wait_timeout_unpoisoned,
};
use crate::tasks::{TaskControl, TaskSupervisor};
use crate::{AgentHandle, AgentTool, CliDispatch, TaskOutcome, ToolCtx};
use radix_mcp::protocol::ToolDefinition;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::io::ErrorKind;
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const SOCKET_IO_TIMEOUT: Duration = Duration::from_secs(10);
const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(15);
const DEFAULT_MANUAL_TIMEOUT_MS: u64 = 30_000;
const STOP_WAIT_TIMEOUT: Duration = Duration::from_millis(300);

pub(super) fn register(dispatch: &CliDispatch, manager: Arc<NetworkManager>) {
    dispatch.register_tool(Arc::new(HttpServerStartTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(HttpServerRequestsTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(HttpServerRespondTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(HttpServerStopTool { manager }));
}

#[derive(Clone)]
struct CannedResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: String,
}

#[derive(Clone)]
struct RouteRule {
    method: Option<String>,
    path: String,
    response: CannedResponse,
}

struct RecordedRequest {
    seq: u64,
    request_id: String,
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: String,
    remote_addr: String,
    response_status: Option<u16>,
    pending: bool,
}

impl RecordedRequest {
    fn to_json(&self) -> Value {
        let mut hdrs = Map::new();
        for (name, val) in &self.headers {
            hdrs.insert(name.clone(), Value::String(val.clone()));
        }
        json!({
            "seq": self.seq,
            "request_id": self.request_id,
            "method": self.method,
            "path": self.path,
            "headers": Value::Object(hdrs),
            "body": self.body,
            "remote_addr": self.remote_addr,
            "response_status": self.response_status,
            "pending": self.pending,
        })
    }
}

struct PendingManualReply {
    owner: AgentHandle,
    server_id: String,
    slot: Mutex<Option<CannedResponse>>,
    cvar: Condvar,
}

struct HttpServerEntry {
    owner: AgentHandle,
    id: String,
    task_id: Mutex<Option<AgentHandle>>,
    addr: String,
    url: String,
    manual: bool,
    echo: bool,
    notify: bool,
    max_requests: Option<u64>,
    response_timeout: Duration,
    routes: Vec<RouteRule>,
    default_response: CannedResponse,
    stop_flag: AtomicBool,
    running: AtomicBool,
    done_signal: DoneSignalSlot,
    served_count: AtomicU64,
    requests: Mutex<VecDeque<RecordedRequest>>,
}

impl HttpServerEntry {
    fn summary(&self) -> Value {
        let requests = lock_unpoisoned(&self.requests);
        let pending = requests.iter().filter(|r| r.pending).count();
        let task_id = lock_unpoisoned(&self.task_id).map(|id| id.to_string());
        json!({
            "server_id": self.id,
            "owner_id": self.owner.to_string(),
            "task_id": task_id,
            "addr": self.addr,
            "url": self.url,
            "running": self.running.load(Ordering::Acquire),
            "mode": if self.manual { "manual" } else { "auto" },
            "notify": self.notify,
            "requests_served": self.served_count.load(Ordering::Acquire),
            "recorded_requests": requests.len(),
            "pending_requests": pending,
        })
    }

    fn record_request(&self, entry: RecordedRequest) {
        let mut guard = lock_unpoisoned(&self.requests);
        if guard.len() >= MAX_RECORDED_EVENTS {
            drop(guard.pop_front());
        }
        guard.push_back(entry);
    }

    fn finish_recorded(&self, request_id: &str, status: u16) {
        let mut guard = lock_unpoisoned(&self.requests);
        if let Some(item) = guard.iter_mut().rev().find(|r| r.request_id == request_id) {
            item.response_status = Some(status);
            item.pending = false;
        }
    }

    fn match_route(&self, method: &str, path: &str) -> Option<&CannedResponse> {
        let path_only = path.split('?').next().unwrap_or(path);
        for rule in &self.routes {
            if let Some(rule_method) = &rule.method
                && rule_method == method
                && (rule.path == path || rule.path == path_only)
            {
                return Some(&rule.response);
            }
        }
        for rule in &self.routes {
            if rule.method.is_none() && (rule.path == path || rule.path == path_only) {
                return Some(&rule.response);
            }
        }
        for rule in &self.routes {
            if rule.path == "*"
                && rule
                    .method
                    .as_deref()
                    .is_none_or(|rule_method| rule_method == method)
            {
                return Some(&rule.response);
            }
        }
        None
    }
}

pub(super) struct HttpServerRegistry {
    next_server_seq: AtomicU64,
    next_req_seq: AtomicU64,
    servers: Mutex<BTreeMap<String, Arc<HttpServerEntry>>>,
    pending: Mutex<BTreeMap<String, Arc<PendingManualReply>>>,
}

impl HttpServerRegistry {
    pub(super) fn new() -> Self {
        Self {
            next_server_seq: AtomicU64::new(1),
            next_req_seq: AtomicU64::new(1),
            servers: Mutex::new(BTreeMap::new()),
            pending: Mutex::new(BTreeMap::new()),
        }
    }

    fn abort_pending_for(&self, server_id: &str) {
        let waiters: Vec<Arc<PendingManualReply>> = {
            let mut map = lock_unpoisoned(&self.pending);
            let keys: Vec<String> = map
                .iter()
                .filter(|(_, p)| p.server_id == server_id)
                .map(|(k, _)| k.clone())
                .collect();
            let mut out = Vec::with_capacity(keys.len());
            for key in keys {
                if let Some(waiter) = map.remove(&key) {
                    out.push(waiter);
                }
            }
            out
        };
        for waiter in waiters {
            let mut slot = lock_unpoisoned(&waiter.slot);
            if slot.is_none() {
                *slot = Some(CannedResponse {
                    status: 503,
                    headers: vec![("Content-Type".to_owned(), "text/plain".to_owned())],
                    body: "server stopped".to_owned(),
                });
            }
            waiter.cvar.notify_all();
        }
    }

    fn stop_server_entry(&self, entry: &HttpServerEntry) -> bool {
        entry.stop_flag.store(true, Ordering::Release);
        self.abort_pending_for(&entry.id);
        wait_done_signal(&entry.done_signal, STOP_WAIT_TIMEOUT * 2)
    }

    pub(super) fn stop_all(&self) {
        let entries: Vec<Arc<HttpServerEntry>> =
            lock_unpoisoned(&self.servers).values().cloned().collect();
        for entry in entries {
            self.stop_server_entry(&entry);
        }
    }
}

struct HttpServerStartTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for HttpServerStartTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "http_server_start".to_owned(),
            description: "Start a detached HTTP server. Use http_server_respond for unmatched manual requests.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "bind_address": { "type": "string", "default": "127.0.0.1" },
                    "bind_port": { "type": "integer", "minimum": 0, "maximum": 65535, "default": 0 },
                    "routes": { "type": "object", "description": "Map path, METHOD /path or * to text or {status, headers, body}." },
                    "default_response_status": { "type": "integer", "minimum": 100, "maximum": 599, "default": 200 },
                    "default_response_headers": { "type": "object", "additionalProperties": { "type": "string" } },
                    "default_response_body": { "type": "string" },
                    "echo_unmatched_requests": { "type": "boolean", "default": false },
                    "manual_response": { "type": "boolean", "default": false },
                    "response_timeout_ms": { "type": "integer", "minimum": 100, "maximum": 120000, "default": DEFAULT_MANUAL_TIMEOUT_MS },
                    "notify_on_request": { "type": "boolean", "description": "Defaults to manual_response." },
                    "stop_after_requests": { "type": "integer", "minimum": 1, "maximum": 100000 }
                }
            }),
            annotations: network_annotations("Start Local HTTP Server"),
        }
    }

    fn manages_own_task(&self) -> bool {
        true
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let owner = ctx.tasks.agent_id()?;
        let host = optional_str(arguments, "bind_address")?
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("127.0.0.1");
        let port = u16::try_from(optional_u64(arguments, "bind_port", 0, 0, 65_535)?).unwrap_or(0);
        let manual = optional_bool(arguments, "manual_response", false)?;
        let echo = optional_bool(arguments, "echo_unmatched_requests", false)?;
        let notify = optional_bool(arguments, "notify_on_request", manual)?;
        let response_timeout_ms = optional_u64(
            arguments,
            "response_timeout_ms",
            DEFAULT_MANUAL_TIMEOUT_MS,
            100,
            120_000,
        )?;
        let max_requests = match arguments.get("stop_after_requests") {
            None | Some(Value::Null) => None,
            Some(_) => Some(optional_u64(
                arguments,
                "stop_after_requests",
                1,
                1,
                100_000,
            )?),
        };
        let default_status = u16::try_from(optional_u64(
            arguments,
            "default_response_status",
            200,
            100,
            599,
        )?)
        .unwrap_or(200);
        let default_headers = parse_headers_object(arguments.get("default_response_headers"))?;
        let default_body = optional_str(arguments, "default_response_body")?
            .unwrap_or_default()
            .to_owned();
        let routes = parse_routes(arguments.get("routes"))?;

        let listener = TcpListener::bind((host, port))
            .map_err(|err| format!("failed to bind HTTP server on {host}:{port}: {err}"))?;
        let local = listener
            .local_addr()
            .map_err(|err| format!("failed to inspect bound HTTP address: {err}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|err| format!("failed to configure HTTP listener: {err}"))?;

        let addr = local.to_string();
        let url = format!("http://{addr}");
        let seq = self
            .manager
            .http
            .next_server_seq
            .fetch_add(1, Ordering::Relaxed);
        let server_id = format!("http-{seq}");

        let entry = Arc::new(HttpServerEntry {
            owner,
            id: server_id.clone(),
            task_id: Mutex::new(None),
            addr: addr.clone(),
            url: url.clone(),
            manual,
            echo,
            notify,
            max_requests,
            response_timeout: Duration::from_millis(response_timeout_ms),
            routes,
            default_response: CannedResponse {
                status: default_status,
                headers: default_headers,
                body: default_body,
            },
            stop_flag: AtomicBool::new(false),
            running: AtomicBool::new(true),
            done_signal: Mutex::new(None),
            served_count: AtomicU64::new(0),
            requests: Mutex::new(VecDeque::new()),
        });
        lock_unpoisoned(&self.manager.http.servers).insert(server_id.clone(), Arc::clone(&entry));

        let manager = Arc::clone(&self.manager);
        let entry_for_loop = Arc::clone(&entry);
        let tasks = ctx.tasks.clone();
        let (task_id, done_signal) = ctx
            .tasks
            .spawn_passive_tracked_with_id("http_server_start", notify, move |tid, control| {
                run_http_server_loop(listener, &manager, &entry_for_loop, &tasks, tid, &control)
            })
            .map_err(|err| {
                lock_unpoisoned(&self.manager.http.servers).remove(&server_id);
                err
            })?;
        *lock_unpoisoned(&entry.task_id) = Some(task_id);
        *lock_unpoisoned(&entry.done_signal) = Some(done_signal);

        let payload = json!({
            "server_id": server_id,
            "owner_id": owner.to_string(),
            "task_id": task_id.to_string(),
            "addr": addr,
            "url": url,
            "mode": if manual { "manual" } else { "auto" },
            "notify": notify,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct HttpServerRequestsTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for HttpServerRequestsTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "http_server_requests".to_owned(),
            description: "Inspect recorded requests or omit server_id to list servers.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "server_id": { "type": "string" },
                    "since_seq": { "type": "integer", "minimum": 0, "default": 0 },
                    "pending_only": { "type": "boolean", "default": false },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 256, "default": 50 }
                }
            }),
            annotations: network_annotations("Inspect HTTP Server Requests"),
        }
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let owner = ctx.tasks.agent_id()?;
        let server_id = optional_str(arguments, "server_id")?
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let Some(server_id) = server_id else {
            let servers: Vec<Value> = lock_unpoisoned(&self.manager.http.servers)
                .values()
                .filter(|entry| entry.owner == owner)
                .map(|entry| entry.summary())
                .collect();
            return serde_json::to_string_pretty(&json!({ "servers": servers }))
                .map_err(|err| err.to_string());
        };
        let entry = lock_unpoisoned(&self.manager.http.servers)
            .get(server_id)
            .filter(|entry| entry.owner == owner)
            .cloned()
            .ok_or_else(|| format!("unknown HTTP server '{server_id}'"))?;
        let since_seq = optional_u64(arguments, "since_seq", 0, 0, u64::MAX)?;
        let pending_only = optional_bool(arguments, "pending_only", false)?;
        let limit = usize::try_from(optional_u64(arguments, "limit", 50, 1, 256)?).unwrap_or(50);

        let rows: Vec<Value> = {
            let guard = lock_unpoisoned(&entry.requests);
            guard
                .iter()
                .filter(|r| r.seq > since_seq && (!pending_only || r.pending))
                .take(limit)
                .map(RecordedRequest::to_json)
                .collect()
        };
        let payload = json!({
            "server": entry.summary(),
            "requests": rows,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct HttpServerRespondTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for HttpServerRespondTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "http_server_respond".to_owned(),
            description: "Answer a pending manual HTTP request.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "request_id": { "type": "string" },
                    "status": { "type": "integer", "minimum": 100, "maximum": 599, "default": 200 },
                    "headers": { "type": "object", "additionalProperties": { "type": "string" } },
                    "body": { "type": "string" }
                },
                "required": ["request_id"]
            }),
            annotations: network_annotations("Respond to HTTP Request"),
        }
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let owner = ctx.tasks.agent_id()?;
        let request_id = require_str(arguments, "request_id")?;
        let status =
            u16::try_from(optional_u64(arguments, "status", 200, 100, 599)?).unwrap_or(200);
        let headers = parse_headers_object(arguments.get("headers"))?;
        let body = optional_str(arguments, "body")?
            .unwrap_or_default()
            .to_owned();

        let waiter = {
            let mut pending = lock_unpoisoned(&self.manager.http.pending);
            if !pending
                .get(request_id)
                .is_some_and(|waiter| waiter.owner == owner)
            {
                return Err(format!("no pending HTTP request '{request_id}'"));
            }
            pending
                .remove(request_id)
                .ok_or_else(|| format!("no pending HTTP request '{request_id}'"))?
        };
        {
            let mut slot = lock_unpoisoned(&waiter.slot);
            *slot = Some(CannedResponse {
                status,
                headers,
                body,
            });
            waiter.cvar.notify_all();
        }
        let payload = json!({
            "request_id": request_id,
            "status": status,
            "sent": true,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct HttpServerStopTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for HttpServerStopTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "http_server_stop".to_owned(),
            description: "Stop an HTTP server and release its port.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "server_id": { "type": "string" }
                },
                "required": ["server_id"]
            }),
            annotations: network_annotations("Stop Local HTTP Server"),
        }
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let owner = ctx.tasks.agent_id()?;
        let server_id = require_str(arguments, "server_id")?;
        let entry = lock_unpoisoned(&self.manager.http.servers)
            .get(server_id)
            .filter(|entry| entry.owner == owner)
            .cloned()
            .ok_or_else(|| format!("unknown HTTP server '{server_id}'"))?;
        if !self.manager.http.stop_server_entry(&entry) {
            return Err("shutdown unconfirmed".to_owned());
        }
        let payload = json!({
            "server_id": server_id,
            "stopped": true,
            "requests_served": entry.served_count.load(Ordering::Acquire),
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

fn parse_routes(value: Option<&Value>) -> Result<Vec<RouteRule>, String> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    if value.is_null() {
        return Ok(Vec::new());
    }
    let map = value
        .as_object()
        .ok_or_else(|| "argument 'routes' must be an object".to_owned())?;
    let mut rules = Vec::with_capacity(map.len());
    for (pattern, spec) in map {
        let trimmed = pattern.trim();
        let (method, path) = match trimmed.split_once(' ') {
            Some((m, p)) if !p.trim().is_empty() => {
                (Some(m.trim().to_ascii_uppercase()), p.trim().to_owned())
            }
            _ => (None, trimmed.to_owned()),
        };
        let response = match spec {
            Value::String(body) => CannedResponse {
                status: 200,
                headers: vec![("Content-Type".to_owned(), "text/plain".to_owned())],
                body: body.clone(),
            },
            Value::Object(_) => {
                let status =
                    u16::try_from(optional_u64(spec, "status", 200, 100, 599)?).unwrap_or(200);
                let headers = parse_headers_object(spec.get("headers"))?;
                let body = optional_str(spec, "body")?.unwrap_or_default().to_owned();
                CannedResponse {
                    status,
                    headers,
                    body,
                }
            }
            _ => {
                return Err(format!(
                    "route '{pattern}' must map to a string body or response object"
                ));
            }
        };
        rules.push(RouteRule {
            method,
            path,
            response,
        });
    }
    Ok(rules)
}

fn run_http_server_loop(
    listener: TcpListener,
    manager: &Arc<NetworkManager>,
    entry: &Arc<HttpServerEntry>,
    tasks: &TaskSupervisor,
    task_id: AgentHandle,
    control: &TaskControl,
) -> TaskOutcome {
    let cancel_manager = Arc::clone(manager);
    let cancel_entry = Arc::clone(entry);
    control.on_cancel(move || {
        cancel_entry.stop_flag.store(true, Ordering::Release);
        cancel_manager.http.abort_pending_for(&cancel_entry.id);
    });

    let mut accepted: u64 = 0;
    let mut connections = super::Connections::default();
    loop {
        if entry.stop_flag.load(Ordering::Acquire) || control.is_cancelled() {
            break;
        }
        if let Some(limit) = entry.max_requests
            && accepted >= limit
        {
            break;
        }
        match listener.accept() {
            Ok((stream, peer)) => {
                if connections.active() >= MAX_CONCURRENT_CONNS {
                    drop(write_simple_response(
                        stream,
                        503,
                        &[],
                        "too many concurrent connections",
                    ));
                    continue;
                }
                let Ok(socket) = connections.track(&stream) else {
                    continue;
                };
                accepted = accepted.saturating_add(1);
                let conn_manager = Arc::clone(manager);
                let conn_entry = Arc::clone(entry);
                let conn_tasks = tasks.clone();
                let conn_task_id = task_id;
                drop(thread::spawn(move || {
                    handle_http_connection(
                        stream,
                        peer.to_string(),
                        &conn_manager,
                        &conn_entry,
                        &conn_tasks,
                        conn_task_id,
                    );
                    drop(socket);
                }));
            }
            Err(err) if err.kind() == ErrorKind::WouldBlock => {
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
            Err(_) => {
                if entry.stop_flag.load(Ordering::Acquire) || control.is_cancelled() {
                    break;
                }
                thread::sleep(ACCEPT_POLL_INTERVAL);
            }
        }
    }

    drop(listener);
    if !entry.stop_flag.load(Ordering::Acquire) && !control.is_cancelled() {
        let drain_deadline = Instant::now() + entry.response_timeout + Duration::from_secs(1);
        while connections.active() > 0
            && !entry.stop_flag.load(Ordering::Acquire)
            && !control.is_cancelled()
            && Instant::now() < drain_deadline
        {
            thread::sleep(ACCEPT_POLL_INTERVAL);
        }
    }
    manager.http.abort_pending_for(&entry.id);
    let drained = connections.interrupt_and_drain(STOP_WAIT_TIMEOUT);
    entry.running.store(false, Ordering::Release);
    if !drained {
        return TaskOutcome::ShutdownUnconfirmed("connection shutdown unconfirmed".to_owned());
    }
    if control.is_cancelled() {
        TaskOutcome::Cancelled
    } else {
        TaskOutcome::Completed(format!(
            "HTTP server {} stopped after {} request(s)",
            entry.id,
            entry.served_count.load(Ordering::Acquire)
        ))
    }
}

fn handle_http_connection(
    mut stream: TcpStream,
    remote_addr: String,
    manager: &NetworkManager,
    entry: &HttpServerEntry,
    tasks: &TaskSupervisor,
    task_id: AgentHandle,
) {
    drop(stream.set_nonblocking(false));
    drop(stream.set_read_timeout(Some(SOCKET_IO_TIMEOUT)));
    drop(stream.set_write_timeout(Some(SOCKET_IO_TIMEOUT)));

    let parsed = match read_http_request(&mut stream) {
        Ok(req) => req,
        Err((status, message)) => {
            drop(write_simple_response(stream, status, &[], &message));
            return;
        }
    };

    let seq = manager.http.next_req_seq.fetch_add(1, Ordering::Relaxed);
    let request_id = format!("req-{seq}");
    let matched = entry.match_route(&parsed.method, &parsed.path).cloned();
    let is_manual = matched.is_none() && entry.manual;

    let waiter = if is_manual {
        let w = Arc::new(PendingManualReply {
            owner: entry.owner,
            server_id: entry.id.clone(),
            slot: Mutex::new(None),
            cvar: Condvar::new(),
        });
        lock_unpoisoned(&manager.http.pending).insert(request_id.clone(), Arc::clone(&w));
        // A request already being parsed can arrive after the stop hook ran.
        if entry.stop_flag.load(Ordering::Acquire) {
            manager.http.abort_pending_for(&entry.id);
        }
        Some(w)
    } else {
        None
    };

    entry.record_request(RecordedRequest {
        seq,
        request_id: request_id.clone(),
        method: parsed.method.clone(),
        path: parsed.path.clone(),
        headers: parsed.headers.clone(),
        body: parsed.body.clone(),
        remote_addr,
        response_status: None,
        pending: is_manual,
    });

    if entry.notify {
        let (snippet, _) = truncate_utf8_preview(&parsed.body, 512);
        let note = if is_manual {
            format!(
                "http_server {} received {} ({} {}, awaiting http_server_respond)\n{}",
                entry.id, request_id, parsed.method, parsed.path, snippet
            )
        } else {
            format!(
                "http_server {} received {} ({} {})\n{}",
                entry.id, request_id, parsed.method, parsed.path, snippet
            )
        };
        drop(tasks.push_event(task_id, note.trim_end()));
    }

    let response = if let Some(canned) = matched {
        canned
    } else if let Some(waiter) = waiter {
        wait_manual_response(manager, &request_id, &waiter, entry.response_timeout)
    } else if entry.echo {
        build_echo_response(&parsed)
    } else {
        entry.default_response.clone()
    };

    entry.finish_recorded(&request_id, response.status);
    entry.served_count.fetch_add(1, Ordering::AcqRel);
    drop(write_simple_response(
        stream,
        response.status,
        &response.headers,
        &response.body,
    ));
}

fn wait_manual_response(
    manager: &NetworkManager,
    request_id: &str,
    waiter: &PendingManualReply,
    timeout: Duration,
) -> CannedResponse {
    let deadline = Instant::now() + timeout;
    let mut slot = lock_unpoisoned(&waiter.slot);
    loop {
        if let Some(response) = slot.take() {
            return response;
        }
        let Some(rem) = deadline.checked_duration_since(Instant::now()) else {
            drop(slot);
            drop(lock_unpoisoned(&manager.http.pending).remove(request_id));
            return CannedResponse {
                status: 504,
                headers: vec![("Content-Type".to_owned(), "text/plain".to_owned())],
                body: "manual response timed out".to_owned(),
            };
        };
        let (next, _) = wait_timeout_unpoisoned(&waiter.cvar, slot, rem);
        slot = next;
    }
}

fn build_echo_response(req: &ParsedHttpRequest) -> CannedResponse {
    let mut hdrs = Map::new();
    for (k, v) in &req.headers {
        hdrs.insert(k.clone(), Value::String(v.clone()));
    }
    let body = json!({
        "method": req.method,
        "path": req.path,
        "headers": Value::Object(hdrs),
        "body": req.body,
    })
    .to_string();
    CannedResponse {
        status: 200,
        headers: vec![("Content-Type".to_owned(), "application/json".to_owned())],
        body,
    }
}
