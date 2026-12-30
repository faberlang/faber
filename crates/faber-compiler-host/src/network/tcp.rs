//! Outbound and inbound TCP tools (`tcp_request`, `tcp_listen`, `tcp_events`,
//! `tcp_stop`) integrated with [`TaskSupervisor`].

use super::{
    DoneSignalSlot, MAX_CONCURRENT_CONNS, MAX_RECORDED_EVENTS, NetworkManager, bytes_to_hex,
    encode_payload, lock_unpoisoned, network_annotations, optional_bool, optional_str,
    optional_u64, require_str, truncate_utf8_preview, wait_done_signal,
};
use crate::tasks::{TaskControl, TaskSupervisor};
use crate::{AgentHandle, AgentTool, CliDispatch, TaskOutcome, ToolCtx};
use radix_mcp::protocol::ToolDefinition;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};
use std::io::{ErrorKind, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const ACCEPT_POLL_INTERVAL: Duration = Duration::from_millis(15);
const STOP_WAIT_TIMEOUT: Duration = Duration::from_millis(300);
const MAX_TCP_READ_BYTES: u64 = 1024 * 1024;
const DEFAULT_TCP_READ_BYTES: u64 = 64 * 1024;
const DEFAULT_LISTENER_READ_TIMEOUT_MS: u64 = 2_000;

pub(super) fn register(dispatch: &CliDispatch, manager: Arc<NetworkManager>) {
    dispatch.register_tool(Arc::new(TcpRequestTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(TcpListenTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(TcpEventsTool {
        manager: Arc::clone(&manager),
    }));
    dispatch.register_tool(Arc::new(TcpStopTool { manager }));
}

struct RecordedTcpEvent {
    seq: u64,
    remote_addr: String,
    bytes_received: usize,
    data: String,
    hex: Option<String>,
    bytes_sent: usize,
    error: Option<String>,
}

impl RecordedTcpEvent {
    fn to_json(&self) -> Value {
        let mut obj = json!({
            "seq": self.seq,
            "remote_addr": self.remote_addr,
            "bytes_received": self.bytes_received,
            "data": self.data,
            "bytes_sent": self.bytes_sent,
        });
        if let Value::Object(fields) = &mut obj {
            if let Some(hex) = &self.hex {
                fields.insert("hex".to_owned(), Value::String(hex.clone()));
            }
            if let Some(error) = &self.error {
                fields.insert("error".to_owned(), Value::String(error.clone()));
            }
        }
        obj
    }
}

struct TcpListenerEntry {
    owner: AgentHandle,
    id: String,
    task_id: Mutex<Option<AgentHandle>>,
    addr: String,
    echo: bool,
    reply: Option<Vec<u8>>,
    read_first: bool,
    read_timeout: Duration,
    notify: bool,
    max_connections: Option<u64>,
    stop_flag: AtomicBool,
    running: AtomicBool,
    done_signal: DoneSignalSlot,
    served_count: AtomicU64,
    events: Mutex<VecDeque<RecordedTcpEvent>>,
}

impl TcpListenerEntry {
    fn summary(&self) -> Value {
        let events = lock_unpoisoned(&self.events);
        let task_id = lock_unpoisoned(&self.task_id).map(|id| id.to_string());
        json!({
            "listener_id": self.id,
            "owner_id": self.owner.to_string(),
            "task_id": task_id,
            "addr": self.addr,
            "running": self.running.load(Ordering::Acquire),
            "echo": self.echo,
            "notify": self.notify,
            "connections_served": self.served_count.load(Ordering::Acquire),
            "recorded_events": events.len(),
        })
    }

    fn record(&self, event: RecordedTcpEvent) {
        let mut guard = lock_unpoisoned(&self.events);
        if guard.len() >= MAX_RECORDED_EVENTS {
            drop(guard.pop_front());
        }
        guard.push_back(event);
    }
}

pub(super) struct TcpListenerRegistry {
    next_id: AtomicU64,
    next_event_seq: AtomicU64,
    listeners: Mutex<BTreeMap<String, Arc<TcpListenerEntry>>>,
}

impl TcpListenerRegistry {
    pub(super) fn new() -> Self {
        Self {
            next_id: AtomicU64::new(1),
            next_event_seq: AtomicU64::new(1),
            listeners: Mutex::new(BTreeMap::new()),
        }
    }

    fn stop_entry(entry: &TcpListenerEntry) -> bool {
        entry.stop_flag.store(true, Ordering::Release);
        wait_done_signal(&entry.done_signal, STOP_WAIT_TIMEOUT * 2)
    }

    pub(super) fn stop_all(&self) {
        let entries: Vec<Arc<TcpListenerEntry>> =
            lock_unpoisoned(&self.listeners).values().cloned().collect();
        for entry in entries {
            Self::stop_entry(&entry);
        }
    }
}

struct TcpRequestTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for TcpRequestTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "tcp_request".to_owned(),
            description: "Exchange data with a TCP host:port and close the connection.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "address": { "type": "string" },
                    "data": { "type": "string" },
                    "encoding": { "type": "string", "enum": ["utf8", "hex"], "default": "utf8" },
                    "shutdown_write": { "type": "boolean", "default": false },
                    "read_reply": { "type": "boolean", "default": true },
                    "max_reply_bytes": { "type": "integer", "minimum": 1, "maximum": MAX_TCP_READ_BYTES, "default": DEFAULT_TCP_READ_BYTES },
                    "timeout_ms": { "type": "integer", "minimum": 50, "maximum": 120000, "default": self.manager.config.tcp_timeout_ms }
                },
                "required": ["address"]
            }),
            annotations: network_annotations("TCP Request"),
        }
    }

    fn call(&self, _ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let addr = require_str(arguments, "address")?;
        let encoding = optional_str(arguments, "encoding")?.unwrap_or("utf8");
        let send_bytes = match optional_str(arguments, "data")? {
            Some(text) => encode_payload(text, encoding)?,
            None => Vec::new(),
        };
        let shutdown_write = optional_bool(arguments, "shutdown_write", false)?;
        let read_reply = optional_bool(arguments, "read_reply", true)?;
        let max_bytes = usize::try_from(optional_u64(
            arguments,
            "max_reply_bytes",
            DEFAULT_TCP_READ_BYTES,
            1,
            MAX_TCP_READ_BYTES,
        )?)
        .unwrap_or(65_536);
        let timeout_ms = optional_u64(
            arguments,
            "timeout_ms",
            self.manager.config.tcp_timeout_ms,
            50,
            120_000,
        )?;
        let timeout = Duration::from_millis(timeout_ms);

        let mut stream = connect_with_timeout(addr, timeout)?;
        drop(stream.set_read_timeout(Some(timeout)));
        drop(stream.set_write_timeout(Some(timeout)));

        if !send_bytes.is_empty() {
            stream
                .write_all(&send_bytes)
                .and_then(|()| stream.flush())
                .map_err(|err| format!("TCP write to {addr} failed: {err}"))?;
        }
        if shutdown_write {
            drop(stream.shutdown(Shutdown::Write));
        }

        let (received, eof, timed_out) = if read_reply {
            read_bounded(&mut stream, max_bytes)?
        } else {
            (Vec::new(), false, false)
        };

        let utf8_ok = std::str::from_utf8(&received).is_ok();
        let data_str = String::from_utf8_lossy(&received).into_owned();
        let mut payload = json!({
            "addr": addr,
            "bytes_sent": send_bytes.len(),
            "bytes_received": received.len(),
            "data": data_str,
            "eof": eof,
            "timed_out": timed_out,
        });
        if (!utf8_ok || encoding == "hex")
            && let Value::Object(fields) = &mut payload
        {
            fields.insert("hex".to_owned(), Value::String(bytes_to_hex(&received)));
        }
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct TcpListenTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for TcpListenTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "tcp_listen".to_owned(),
            description: "Start a detached TCP listener. Bind port 0 selects a free port."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "bind_address": { "type": "string", "default": "127.0.0.1" },
                    "bind_port": { "type": "integer", "minimum": 0, "maximum": 65535, "default": 0 },
                    "echo": { "type": "boolean", "default": false },
                    "reply": { "type": "string" },
                    "reply_encoding": { "type": "string", "enum": ["utf8", "hex"], "default": "utf8" },
                    "read_before_reply": { "type": "boolean", "default": true },
                    "read_timeout_ms": { "type": "integer", "minimum": 50, "maximum": 60000, "default": DEFAULT_LISTENER_READ_TIMEOUT_MS },
                    "notify_on_connection": { "type": "boolean", "default": false },
                    "stop_after_connections": { "type": "integer", "minimum": 1, "maximum": 100000 }
                }
            }),
            annotations: network_annotations("Start Local TCP Listener"),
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
        let echo = optional_bool(arguments, "echo", false)?;
        let reply_encoding = optional_str(arguments, "reply_encoding")?.unwrap_or("utf8");
        let reply = match optional_str(arguments, "reply")? {
            Some(text) => Some(encode_payload(text, reply_encoding)?),
            None => None,
        };
        let read_first = optional_bool(arguments, "read_before_reply", true)?;
        let read_timeout_ms = optional_u64(
            arguments,
            "read_timeout_ms",
            DEFAULT_LISTENER_READ_TIMEOUT_MS,
            50,
            60_000,
        )?;
        let notify = optional_bool(arguments, "notify_on_connection", false)?;
        let max_connections = match arguments.get("stop_after_connections") {
            None | Some(Value::Null) => None,
            Some(_) => Some(optional_u64(
                arguments,
                "stop_after_connections",
                1,
                1,
                100_000,
            )?),
        };

        let listener = TcpListener::bind((host, port))
            .map_err(|err| format!("failed to bind TCP listener on {host}:{port}: {err}"))?;
        let local = listener
            .local_addr()
            .map_err(|err| format!("failed to inspect bound TCP address: {err}"))?;
        listener
            .set_nonblocking(true)
            .map_err(|err| format!("failed to configure TCP listener: {err}"))?;

        let addr = local.to_string();
        let seq = self.manager.tcp.next_id.fetch_add(1, Ordering::Relaxed);
        let listener_id = format!("tcp-{seq}");
        let entry = Arc::new(TcpListenerEntry {
            owner,
            id: listener_id.clone(),
            task_id: Mutex::new(None),
            addr: addr.clone(),
            echo,
            reply,
            read_first,
            read_timeout: Duration::from_millis(read_timeout_ms),
            notify,
            max_connections,
            stop_flag: AtomicBool::new(false),
            running: AtomicBool::new(true),
            done_signal: Mutex::new(None),
            served_count: AtomicU64::new(0),
            events: Mutex::new(VecDeque::new()),
        });
        lock_unpoisoned(&self.manager.tcp.listeners)
            .insert(listener_id.clone(), Arc::clone(&entry));

        let manager = Arc::clone(&self.manager);
        let entry_for_loop = Arc::clone(&entry);
        let tasks = ctx.tasks.clone();
        let (task_id, done_signal) = ctx
            .tasks
            .spawn_passive_tracked_with_id("tcp_listen", notify, move |tid, control| {
                run_tcp_listener_loop(listener, &manager, &entry_for_loop, &tasks, tid, &control)
            })
            .map_err(|err| {
                lock_unpoisoned(&self.manager.tcp.listeners).remove(&listener_id);
                err
            })?;
        *lock_unpoisoned(&entry.task_id) = Some(task_id);
        *lock_unpoisoned(&entry.done_signal) = Some(done_signal);

        let payload = json!({
            "listener_id": listener_id,
            "owner_id": owner.to_string(),
            "task_id": task_id.to_string(),
            "addr": addr,
            "echo": echo,
            "notify": notify,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct TcpEventsTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for TcpEventsTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "tcp_events".to_owned(),
            description: "Inspect recorded connections or omit listener_id to list listeners."
                .to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "listener_id": { "type": "string" },
                    "since_seq": { "type": "integer", "minimum": 0, "default": 0 },
                    "limit": { "type": "integer", "minimum": 1, "maximum": 256, "default": 50 }
                }
            }),
            annotations: network_annotations("Inspect TCP Listener Events"),
        }
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let owner = ctx.tasks.agent_id()?;
        let listener_id = optional_str(arguments, "listener_id")?
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let Some(listener_id) = listener_id else {
            let listeners: Vec<Value> = lock_unpoisoned(&self.manager.tcp.listeners)
                .values()
                .filter(|entry| entry.owner == owner)
                .map(|entry| entry.summary())
                .collect();
            return serde_json::to_string_pretty(&json!({ "listeners": listeners }))
                .map_err(|err| err.to_string());
        };
        let entry = lock_unpoisoned(&self.manager.tcp.listeners)
            .get(listener_id)
            .filter(|entry| entry.owner == owner)
            .cloned()
            .ok_or_else(|| format!("unknown TCP listener '{listener_id}'"))?;
        let since_seq = optional_u64(arguments, "since_seq", 0, 0, u64::MAX)?;
        let limit = usize::try_from(optional_u64(arguments, "limit", 50, 1, 256)?).unwrap_or(50);

        let events: Vec<Value> = lock_unpoisoned(&entry.events)
            .iter()
            .filter(|ev| ev.seq > since_seq)
            .take(limit)
            .map(RecordedTcpEvent::to_json)
            .collect();
        let payload = json!({
            "listener": entry.summary(),
            "events": events,
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

struct TcpStopTool {
    manager: Arc<NetworkManager>,
}

impl AgentTool for TcpStopTool {
    fn definition(&self) -> ToolDefinition {
        ToolDefinition {
            name: "tcp_stop".to_owned(),
            description: "Stop a TCP listener and release its port.".to_owned(),
            input_schema: json!({
                "type": "object",
                "properties": {
                    "listener_id": { "type": "string" }
                },
                "required": ["listener_id"]
            }),
            annotations: network_annotations("Stop Local TCP Listener"),
        }
    }

    fn call(&self, ctx: &ToolCtx, arguments: &Value) -> Result<String, String> {
        let owner = ctx.tasks.agent_id()?;
        let listener_id = require_str(arguments, "listener_id")?;
        let entry = lock_unpoisoned(&self.manager.tcp.listeners)
            .get(listener_id)
            .filter(|entry| entry.owner == owner)
            .cloned()
            .ok_or_else(|| format!("unknown TCP listener '{listener_id}'"))?;
        if !TcpListenerRegistry::stop_entry(&entry) {
            return Err("shutdown unconfirmed".to_owned());
        }
        let payload = json!({
            "listener_id": listener_id,
            "stopped": true,
            "connections_served": entry.served_count.load(Ordering::Acquire),
        });
        serde_json::to_string_pretty(&payload).map_err(|err| err.to_string())
    }
}

fn connect_with_timeout(addr: &str, timeout: Duration) -> Result<TcpStream, String> {
    let addrs: Vec<_> = addr
        .to_socket_addrs()
        .map_err(|err| format!("failed to resolve TCP address '{addr}': {err}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("no socket addresses resolved for '{addr}'"));
    }
    let mut last_err = None;
    for sock in addrs {
        match TcpStream::connect_timeout(&sock, timeout) {
            Ok(stream) => return Ok(stream),
            Err(err) => last_err = Some(err),
        }
    }
    match last_err {
        Some(err) => Err(format!("TCP connect to '{addr}' failed: {err}")),
        None => Err(format!("TCP connect to '{addr}' failed")),
    }
}

fn read_bounded(stream: &mut TcpStream, max_bytes: usize) -> Result<(Vec<u8>, bool, bool), String> {
    let mut buf = Vec::new();
    let mut chunk = [0_u8; 4096];
    let mut eof = false;
    let mut timed_out = false;
    while buf.len() < max_bytes {
        let want = (max_bytes - buf.len()).min(chunk.len());
        match stream.read(&mut chunk[..want]) {
            Ok(0) => {
                eof = true;
                break;
            }
            Ok(n) => buf.extend_from_slice(&chunk[..n]),
            Err(err) if matches!(err.kind(), ErrorKind::TimedOut | ErrorKind::WouldBlock) => {
                timed_out = true;
                break;
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => {}
            Err(err) => return Err(format!("TCP read failed: {err}")),
        }
    }
    Ok((buf, eof, timed_out))
}

fn run_tcp_listener_loop(
    listener: TcpListener,
    manager: &Arc<NetworkManager>,
    entry: &Arc<TcpListenerEntry>,
    tasks: &TaskSupervisor,
    task_id: AgentHandle,
    control: &TaskControl,
) -> TaskOutcome {
    let cancel_entry = Arc::clone(entry);
    control.on_cancel(move || {
        cancel_entry.stop_flag.store(true, Ordering::Release);
    });

    let mut accepted: u64 = 0;
    let mut connections = super::Connections::default();
    loop {
        if entry.stop_flag.load(Ordering::Acquire) || control.is_cancelled() {
            break;
        }
        if let Some(limit) = entry.max_connections
            && accepted >= limit
        {
            break;
        }
        match listener.accept() {
            Ok((stream, peer)) => {
                if connections.active() >= MAX_CONCURRENT_CONNS {
                    drop(stream);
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
                    handle_tcp_connection(
                        stream,
                        &peer.to_string(),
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
        let drain_deadline = Instant::now() + entry.read_timeout + Duration::from_secs(1);
        while connections.active() > 0
            && !entry.stop_flag.load(Ordering::Acquire)
            && !control.is_cancelled()
            && Instant::now() < drain_deadline
        {
            thread::sleep(ACCEPT_POLL_INTERVAL);
        }
    }
    let drained = connections.interrupt_and_drain(STOP_WAIT_TIMEOUT);
    entry.running.store(false, Ordering::Release);
    if !drained {
        return TaskOutcome::ShutdownUnconfirmed("connection shutdown unconfirmed".to_owned());
    }
    if control.is_cancelled() {
        TaskOutcome::Cancelled
    } else {
        TaskOutcome::Completed(format!(
            "TCP listener {} stopped after {} connection(s)",
            entry.id,
            entry.served_count.load(Ordering::Acquire)
        ))
    }
}

fn handle_tcp_connection(
    mut stream: TcpStream,
    remote_addr: &str,
    manager: &NetworkManager,
    entry: &TcpListenerEntry,
    tasks: &TaskSupervisor,
    task_id: AgentHandle,
) {
    drop(stream.set_nonblocking(false));
    drop(stream.set_read_timeout(Some(entry.read_timeout)));
    drop(stream.set_write_timeout(Some(entry.read_timeout)));

    let mut received = Vec::new();
    let mut error_msg: Option<String> = None;

    if entry.read_first {
        match read_bounded(&mut stream, 256 * 1024) {
            Ok((bytes, _, _)) => received = bytes,
            Err(err) => error_msg = Some(err),
        }
    }

    let mut bytes_sent = 0_usize;
    let outbound = if entry.echo {
        Some(received.as_slice())
    } else {
        entry.reply.as_deref()
    };
    if let Some(payload) = outbound
        && !payload.is_empty()
    {
        match stream.write_all(payload).and_then(|()| stream.flush()) {
            Ok(()) => bytes_sent = payload.len(),
            Err(err) => error_msg = Some(format!("write failed: {err}")),
        }
    }
    drop(stream.shutdown(Shutdown::Both));

    let seq = manager.tcp.next_event_seq.fetch_add(1, Ordering::Relaxed);
    let utf8_ok = std::str::from_utf8(&received).is_ok();
    let data = String::from_utf8_lossy(&received).into_owned();
    let hex = if utf8_ok {
        None
    } else {
        Some(bytes_to_hex(&received))
    };

    entry.record(RecordedTcpEvent {
        seq,
        remote_addr: remote_addr.to_owned(),
        bytes_received: received.len(),
        data: data.clone(),
        hex,
        bytes_sent,
        error: error_msg,
    });
    entry.served_count.fetch_add(1, Ordering::AcqRel);

    if entry.notify {
        let (snippet, _) = truncate_utf8_preview(&data, 512);
        let note = format!(
            "tcp_listen {} accepted conn #{} from {} (rx={}B, tx={}B)\n{}",
            entry.id,
            seq,
            remote_addr,
            received.len(),
            bytes_sent,
            snippet
        );
        drop(tasks.push_event(task_id, note.trim_end()));
    }
}
