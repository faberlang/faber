//! Process-global sharded HTTP/SSE/WebSocket server engine: listener lifecycle,
//! dedicated bounded-burst acceptor with `EMFILE`/`ENFILE` backoff, and shard spawning.

#[cfg(unix)]
use super::deadline_wait_ms;
#[cfg(unix)]
use super::server_events::{cancel_inbox, rearm_inbox, subscribe_inbox};
#[cfg(unix)]
use super::server_shard::{Shard, ShardInit};
#[cfg(unix)]
use super::server_types::{
    EventInbox, HandleCleanup, RouteTarget, ServerConfig, ServerEvent, ServerStats, ShardCmd,
    SharedInbox, close_inbox,
};
#[cfg(unix)]
use super::sys::{
    accept_nonblocking, bind_tcp_listener, ignore_sigpipe, is_fd_limit_error,
    is_transient_accept_error,
};
#[cfg(unix)]
use crate::error::LeafError;
#[cfg(unix)]
use crate::reactor_wake::{CommandSender, WakeDrain, drain_wake_fd, signal_wake_fd, wake_channel};
#[cfg(unix)]
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
#[cfg(unix)]
use faber_channel_wire::reactor::Reactor;
#[cfg(unix)]
use faber_channel_wire::sys::{close_fd, make_wake_pipe};
#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::os::unix::io::RawFd;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
#[cfg(unix)]
use std::sync::mpsc;
#[cfg(unix)]
use std::sync::{Arc, Condvar, Mutex};
#[cfg(unix)]
use std::thread::{self, JoinHandle};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
const MAX_ACCEPT_BURST: usize = 256;
#[cfg(unix)]
const EMFILE_PAUSE_MS: u64 = 20;
#[cfg(unix)]
const CAP_PAUSE_MS: u64 = 10;
#[cfg(unix)]
const LISTENER_TOKEN: u64 = 1;
#[cfg(unix)]
const WAKE_TOKEN: u64 = 2;

#[cfg(unix)]
struct ListenerTeardown {
    acceptor_wake_tx: Option<RawFd>,
    acceptor_join: Option<JoinHandle<()>>,
    shard_joins: Vec<JoinHandle<()>>,
}

#[cfg(unix)]
pub(super) struct ListenerEntry {
    pub port: u16,
    pub stats: Arc<ServerStats>,
    pub inbox: SharedInbox,
    pub shards: Vec<Arc<CommandSender<ShardCmd>>>,
    pub acceptor_stop: Arc<AtomicBool>,
    teardown: Mutex<ListenerTeardown>,
}

#[cfg(unix)]
impl ListenerEntry {
    fn shutdown_and_join(&self) {
        self.acceptor_stop.store(true, Ordering::Release);
        let mut guard = match self.teardown.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        if guard.acceptor_wake_tx.is_none()
            && guard.acceptor_join.is_none()
            && guard.shard_joins.is_empty()
        {
            return;
        }
        if let Some(wake_tx) = guard.acceptor_wake_tx {
            signal_wake_fd(wake_tx);
        }
        for cmd in &self.shards {
            cmd.begin_shutdown(Some(ShardCmd::Shutdown));
        }
        close_inbox(&self.inbox);
        if let Some(join) = guard.acceptor_join.take() {
            drop(join.join());
        }
        if let Some(wake_tx) = guard.acceptor_wake_tx.take() {
            close_fd(wake_tx);
        }
        for join in guard.shard_joins.drain(..) {
            drop(join.join());
        }
        for cmd in &self.shards {
            cmd.close_write_fd();
        }
        close_inbox(&self.inbox);
    }

    #[cfg(test)]
    pub(super) fn is_fully_torn_down(&self) -> bool {
        let guard = match self.teardown.lock() {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
        guard.acceptor_wake_tx.is_none()
            && guard.acceptor_join.is_none()
            && guard.shard_joins.is_empty()
    }
}

#[cfg(all(test, unix))]
pub(super) fn listener_entry_for_test(id: i64) -> Option<Arc<ListenerEntry>> {
    with_engine(|eng| eng.listeners.get(&id).cloned())
}

#[cfg(unix)]
impl Drop for ListenerEntry {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}

#[cfg(unix)]
pub(super) struct EngineState {
    pub listeners: HashMap<i64, Arc<ListenerEntry>>,
    pub requests: Arc<Mutex<HashMap<String, RouteTarget>>>,
    pub writers: Arc<Mutex<HashMap<i64, RouteTarget>>>,
    pub websockets: Arc<Mutex<HashMap<i64, RouteTarget>>>,
    pub next_conn: Arc<AtomicI64>,
    pub next_request: Arc<AtomicI64>,
    pub next_writer: AtomicI64,
    pub next_ws: AtomicI64,
}

#[cfg(unix)]
impl EngineState {
    fn new() -> Self {
        Self {
            listeners: HashMap::new(),
            requests: Arc::new(Mutex::new(HashMap::new())),
            writers: Arc::new(Mutex::new(HashMap::new())),
            websockets: Arc::new(Mutex::new(HashMap::new())),
            next_conn: Arc::new(AtomicI64::new(1)),
            next_request: Arc::new(AtomicI64::new(1)),
            next_writer: AtomicI64::new(1),
            next_ws: AtomicI64::new(1),
        }
    }
}

#[cfg(unix)]
static ENGINE: Mutex<Option<EngineState>> = Mutex::new(None);

#[cfg(unix)]
pub(super) fn with_engine<T>(f: impl FnOnce(&mut EngineState) -> T) -> T {
    let mut guard = match ENGINE.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    f(guard.get_or_insert_with(EngineState::new))
}

#[cfg(unix)]
pub(crate) fn bind_server(config: &ServerConfig) -> Result<i64, LeafError> {
    const ROUTE: &str = "http:server_bind";
    ignore_sigpipe();
    let (listener_fd, local_addr) =
        bind_tcp_listener(&config.host, config.port, config.backlog, config.reuse_port)
            .map_err(|err| LeafError::from_io(ROUTE, &config.host, &err))?;
    let handle_id = crate::http::alloc_handle_id();
    let stats = Arc::new(ServerStats::default());
    let inbox: SharedInbox = Arc::new((Mutex::new(EventInbox::default()), Condvar::new()));
    let (requests, writers, websockets, next_conn, next_request) = with_engine(|eng| {
        (
            Arc::clone(&eng.requests),
            Arc::clone(&eng.writers),
            Arc::clone(&eng.websockets),
            Arc::clone(&eng.next_conn),
            Arc::clone(&eng.next_request),
        )
    });
    let cleanup = Arc::new(HandleCleanup {
        requests,
        writers,
        websockets,
    });
    let worker_count = config.workers.max(1);
    let mut shard_cmds = Vec::with_capacity(worker_count);
    let mut shard_joins = Vec::with_capacity(worker_count);
    let mut dispatch = Vec::with_capacity(worker_count);
    for shard_idx in 0..worker_count {
        let (cmd_sender, cmd_rx) = match wake_channel::<ShardCmd>() {
            Ok(pair) => pair,
            Err(err) => {
                shutdown_shards(&shard_cmds, &mut shard_joins);
                close_fd(listener_fd);
                return Err(LeafError::from_io(ROUTE, "", &err));
            }
        };
        let cmd_sender = Arc::new(cmd_sender);
        let (ready_tx, ready_rx) = mpsc::sync_channel::<std::io::Result<()>>(1);
        let init = ShardInit {
            listener_id: handle_id,
            shard_idx,
            config: config.clone(),
            stats: Arc::clone(&stats),
            inbox: Arc::clone(&inbox),
            cleanup: Arc::clone(&cleanup),
            next_conn: Arc::clone(&next_conn),
            next_request: Arc::clone(&next_request),
        };
        let join = match thread::Builder::new()
            .name(format!("http-shard-{handle_id}-{shard_idx}"))
            .spawn(move || {
                let mut cmd_rx = cmd_rx;
                match Shard::new(init, &cmd_rx) {
                    Ok(shard) => {
                        drop(ready_tx.send(Ok(())));
                        shard.run(&mut cmd_rx);
                    }
                    Err(err) => {
                        cmd_rx.close_read_fd();
                        drop(ready_tx.send(Err(err)));
                    }
                }
            }) {
            Ok(h) => h,
            Err(err) => {
                cmd_sender.close_write_fd();
                shutdown_shards(&shard_cmds, &mut shard_joins);
                close_fd(listener_fd);
                return Err(LeafError::from_io(ROUTE, "", &err));
            }
        };
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                drop(join.join());
                cmd_sender.close_write_fd();
                shutdown_shards(&shard_cmds, &mut shard_joins);
                close_fd(listener_fd);
                return Err(LeafError::from_io(ROUTE, "", &err));
            }
            Err(_) => {
                drop(join.join());
                cmd_sender.close_write_fd();
                shutdown_shards(&shard_cmds, &mut shard_joins);
                close_fd(listener_fd);
                return Err(LeafError::unavailable(ROUTE, "shard failed to initialize"));
            }
        }
        dispatch.push(Arc::clone(&cmd_sender));
        shard_cmds.push(cmd_sender);
        shard_joins.push(join);
    }

    let (acc_wake_rx, acc_wake_tx) = match make_wake_pipe() {
        Ok(pair) => pair,
        Err(err) => {
            shutdown_shards(&shard_cmds, &mut shard_joins);
            close_fd(listener_fd);
            return Err(LeafError::from_io(ROUTE, "", &err));
        }
    };
    let acceptor_stop = Arc::new(AtomicBool::new(false));
    let acc_stop_flag = Arc::clone(&acceptor_stop);
    let acc_stats = Arc::clone(&stats);
    let max_conns = config.max_connections.max(1);
    let acceptor_join = match thread::Builder::new()
        .name(format!("http-accept-{handle_id}"))
        .spawn(move || {
            run_acceptor(
                listener_fd,
                acc_wake_rx,
                &acc_stop_flag,
                &acc_stats,
                max_conns,
                &dispatch,
            );
        }) {
        Ok(h) => h,
        Err(err) => {
            close_fd(acc_wake_rx);
            close_fd(acc_wake_tx);
            shutdown_shards(&shard_cmds, &mut shard_joins);
            close_fd(listener_fd);
            return Err(LeafError::from_io(ROUTE, "", &err));
        }
    };

    let entry = Arc::new(ListenerEntry {
        port: local_addr.port(),
        stats,
        inbox,
        shards: shard_cmds,
        acceptor_stop,
        teardown: Mutex::new(ListenerTeardown {
            acceptor_wake_tx: Some(acc_wake_tx),
            acceptor_join: Some(acceptor_join),
            shard_joins,
        }),
    });
    with_engine(|eng| {
        eng.listeners.insert(handle_id, entry);
    });
    Ok(handle_id)
}

#[cfg(unix)]
fn run_acceptor(
    listener_fd: RawFd,
    wake_rx: RawFd,
    stop: &AtomicBool,
    stats: &ServerStats,
    max_connections: usize,
    shards: &[Arc<CommandSender<ShardCmd>>],
) {
    let Ok(mut reactor) = Reactor::new() else {
        close_fd(listener_fd);
        close_fd(wake_rx);
        return;
    };
    if reactor.add_read(wake_rx, WAKE_TOKEN).is_err()
        || reactor.add_read(listener_fd, LISTENER_TOKEN).is_err()
    {
        close_fd(listener_fd);
        close_fd(wake_rx);
        return;
    }
    let mut wake_registered = true;
    let mut events = Vec::with_capacity(16);
    let mut touched = vec![false; shards.len()];
    let mut next_shard = 0usize;
    let mut paused_until: Option<Instant> = None;

    while !stop.load(Ordering::Acquire) {
        let timeout_ms = paused_until.map(|deadline| deadline_wait_ms(deadline, Instant::now()));
        if reactor.wait(&mut events, timeout_ms).is_err() {
            break;
        }
        if stop.load(Ordering::Acquire) {
            break;
        }
        let mut listener_ready = false;
        for ev in &events {
            if ev.token == WAKE_TOKEN {
                if drain_wake_fd(wake_rx) == WakeDrain::Closed && wake_registered {
                    reactor.del_read(wake_rx);
                    wake_registered = false;
                }
            } else if ev.token == LISTENER_TOKEN {
                listener_ready = true;
            }
        }
        if let Some(deadline) = paused_until {
            if Instant::now() >= deadline {
                paused_until = None;
                drop(reactor.add_read(listener_fd, LISTENER_TOKEN));
                listener_ready = true;
            } else {
                continue;
            }
        }
        if !listener_ready {
            continue;
        }
        touched.fill(false);
        let mut dispatched = 0usize;
        for _ in 0..MAX_ACCEPT_BURST {
            if stop.load(Ordering::Acquire) {
                break;
            }
            let active =
                usize::try_from(stats.active_conns.load(Ordering::Relaxed)).unwrap_or(usize::MAX);
            if active.saturating_add(dispatched) >= max_connections {
                reactor.del_read(listener_fd);
                paused_until = Some(Instant::now() + Duration::from_millis(CAP_PAUSE_MS));
                break;
            }
            match accept_nonblocking(listener_fd) {
                Ok(Some((fd, _peer))) => {
                    let idx = next_shard % shards.len();
                    next_shard = next_shard.wrapping_add(1);
                    if shards[idx].send_deferred_wake(ShardCmd::Accept { fd }) {
                        touched[idx] = true;
                        dispatched += 1;
                    } else {
                        close_fd(fd);
                        break;
                    }
                }
                Ok(None) => break,
                Err(err) if is_fd_limit_error(&err) => {
                    stats.emfile_pauses.fetch_add(1, Ordering::Relaxed);
                    reactor.del_read(listener_fd);
                    paused_until = Some(Instant::now() + Duration::from_millis(EMFILE_PAUSE_MS));
                    break;
                }
                Err(err) if is_transient_accept_error(&err) => break,
                Err(_) => {
                    reactor.del_read(listener_fd);
                    paused_until = Some(Instant::now() + Duration::from_millis(EMFILE_PAUSE_MS));
                    break;
                }
            }
        }
        if dispatched > 0 {
            for (&did_touch, sender) in touched.iter().zip(shards) {
                if did_touch {
                    sender.wake().notify();
                }
            }
        }
    }
    if wake_registered {
        reactor.del_read(wake_rx);
    }
    close_fd(listener_fd);
    close_fd(wake_rx);
}

#[cfg(unix)]
fn shutdown_shards(cmds: &[Arc<CommandSender<ShardCmd>>], joins: &mut Vec<JoinHandle<()>>) {
    for cmd in cmds {
        cmd.begin_shutdown(Some(ShardCmd::Shutdown));
    }
    for join in joins.drain(..) {
        drop(join.join());
    }
    for cmd in cmds {
        cmd.close_write_fd();
    }
}

#[cfg(unix)]
fn stop_arc(arc: &Arc<ListenerEntry>) {
    arc.shutdown_and_join();
}

#[cfg(unix)]
pub(crate) fn server_port(id: i64) -> Option<u16> {
    with_engine(|eng| eng.listeners.get(&id).map(|entry| entry.port))
}

#[cfg(unix)]
pub(crate) fn server_stop(id: i64) -> bool {
    let Some(arc) = with_engine(|eng| eng.listeners.remove(&id)) else {
        return false;
    };
    stop_arc(&arc);
    true
}

#[cfg(unix)]
pub(crate) fn reset_server_handles() {
    let entries: Vec<Arc<ListenerEntry>> =
        with_engine(|eng| eng.listeners.drain().map(|(_, v)| v).collect());
    for arc in entries {
        stop_arc(&arc);
    }
    with_engine(|eng| {
        if let Ok(mut r) = eng.requests.lock() {
            r.clear();
        }
        if let Ok(mut w) = eng.writers.lock() {
            w.clear();
        }
        if let Ok(mut ws) = eng.websockets.lock() {
            ws.clear();
        }
    });
}

#[cfg(unix)]
pub(crate) fn server_stats(id: i64) -> Result<crate::value::Reply, LeafError> {
    let stats = with_engine(|eng| eng.listeners.get(&id).map(|entry| Arc::clone(&entry.stats)))
        .ok_or_else(|| LeafError::closed("http:server_stats", "listener closed"))?;
    Ok(stats.snapshot_reply())
}

#[cfg(unix)]
pub(crate) fn subscribe_listener_readiness(
    id: i64,
    mode: SubscriptionMode,
    target: WakeTarget,
) -> RegisterStatus {
    let Some(inbox) =
        with_engine(|eng| eng.listeners.get(&id).map(|entry| Arc::clone(&entry.inbox)))
    else {
        return RegisterStatus::Closed;
    };
    subscribe_inbox(&inbox, mode, target)
}

#[cfg(unix)]
pub(crate) fn rearm_listener_readiness(id: i64, lease: SubscriptionLease) -> RearmStatus {
    let Some(inbox) =
        with_engine(|eng| eng.listeners.get(&id).map(|entry| Arc::clone(&entry.inbox)))
    else {
        return RearmStatus::Closed;
    };
    rearm_inbox(&inbox, lease)
}

#[cfg(unix)]
pub(crate) fn cancel_listener_readiness(id: i64, lease: SubscriptionLease) -> bool {
    let Some(inbox) =
        with_engine(|eng| eng.listeners.get(&id).map(|entry| Arc::clone(&entry.inbox)))
    else {
        return false;
    };
    cancel_inbox(&inbox, lease)
}

#[cfg(unix)]
pub(crate) fn next_events(
    id: i64,
    timeout_ms: u64,
    max_events: usize,
) -> Result<Vec<ServerEvent>, LeafError> {
    let inbox = with_engine(|eng| eng.listeners.get(&id).map(|entry| Arc::clone(&entry.inbox)))
        .ok_or_else(|| LeafError::closed("http:server_next_events", "listener closed"))?;
    let limit = max_events.max(1);
    let (lock, cv) = &*inbox;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    if guard.events.is_empty() && !guard.closed && timeout_ms > 0 {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);
        while guard.events.is_empty() && !guard.closed {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let wait = deadline.saturating_duration_since(now);
            guard = match cv.wait_timeout(guard, wait) {
                Ok((g, _)) => g,
                Err(poisoned) => poisoned.into_inner().0,
            };
        }
    }
    if guard.events.is_empty() && guard.closed {
        return Err(LeafError::closed(
            "http:server_next_events",
            "listener closed",
        ));
    }
    let mut out = Vec::with_capacity(guard.events.len().min(limit));
    while out.len() < limit {
        let Some(ev) = guard.events.pop_front() else {
            break;
        };
        out.push(ev);
    }
    if guard.events.is_empty() && guard.events.capacity() > 4096 {
        guard.events.shrink_to(1024);
    }
    Ok(out)
}
