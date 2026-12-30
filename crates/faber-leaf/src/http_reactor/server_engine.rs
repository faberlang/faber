//! Process-global sharded HTTP/SSE/WebSocket server engine: listener lifecycle,
//! dedicated bounded-burst acceptor with `EMFILE`/`ENFILE` backoff, and shard spawning.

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
use crate::readiness::{
    RearmStatus, RegisterStatus, SubscriptionLease, SubscriptionMode, WakeTarget,
};
#[cfg(unix)]
use faber_channel_wire::reactor::Reactor;
#[cfg(unix)]
use faber_channel_wire::sys::{close_fd, drain_wake, make_wake_pipe, trigger_wake};
#[cfg(unix)]
use std::collections::HashMap;
#[cfg(unix)]
use std::os::unix::io::RawFd;
#[cfg(unix)]
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
#[cfg(unix)]
use std::sync::mpsc::{self, Sender};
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
pub(super) struct ShardHandle {
    pub tx: Sender<ShardCmd>,
    pub wake_tx: RawFd,
    pub wake_pending: Arc<AtomicBool>,
    pub join: Option<JoinHandle<()>>,
}

#[cfg(unix)]
impl ShardHandle {
    pub(super) fn send(&self, cmd: ShardCmd) -> bool {
        if self.tx.send(cmd).is_err() {
            return false;
        }
        if !self.wake_pending.swap(true, Ordering::SeqCst) {
            trigger_wake(self.wake_tx);
        }
        true
    }
}

#[cfg(unix)]
pub(super) struct ListenerEntry {
    pub port: u16,
    pub stats: Arc<ServerStats>,
    pub inbox: SharedInbox,
    pub shards: Vec<ShardHandle>,
    pub acceptor_stop: Arc<AtomicBool>,
    pub acceptor_wake_tx: RawFd,
    pub acceptor_join: Option<JoinHandle<()>>,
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
    let mut shards = Vec::with_capacity(worker_count);
    let mut dispatch = Vec::with_capacity(worker_count);
    for shard_idx in 0..worker_count {
        let (wake_rx, wake_tx) = match make_wake_pipe() {
            Ok(pair) => pair,
            Err(err) => {
                shutdown_shards(shards);
                close_fd(listener_fd);
                return Err(LeafError::from_io(ROUTE, "", &err));
            }
        };
        let (cmd_tx, cmd_rx) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::sync_channel::<std::io::Result<()>>(1);
        let wake_pending = Arc::new(AtomicBool::new(false));
        let init = ShardInit {
            listener_id: handle_id,
            shard_idx,
            config: config.clone(),
            stats: Arc::clone(&stats),
            inbox: Arc::clone(&inbox),
            cleanup: Arc::clone(&cleanup),
            next_conn: Arc::clone(&next_conn),
            next_request: Arc::clone(&next_request),
            wake_rx,
            wake_pending: Arc::clone(&wake_pending),
            cmd_rx,
        };
        let join = match thread::Builder::new()
            .name(format!("http-shard-{handle_id}-{shard_idx}"))
            .spawn(move || match Shard::new(init) {
                Ok(shard) => {
                    drop(ready_tx.send(Ok(())));
                    shard.run();
                }
                Err(err) => {
                    close_fd(wake_rx);
                    drop(ready_tx.send(Err(err)));
                }
            }) {
            Ok(h) => h,
            Err(err) => {
                close_fd(wake_rx);
                close_fd(wake_tx);
                shutdown_shards(shards);
                close_fd(listener_fd);
                return Err(LeafError::from_io(ROUTE, "", &err));
            }
        };
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(err)) => {
                drop(join.join());
                close_fd(wake_tx);
                shutdown_shards(shards);
                close_fd(listener_fd);
                return Err(LeafError::from_io(ROUTE, "", &err));
            }
            Err(_) => {
                drop(join.join());
                close_fd(wake_tx);
                shutdown_shards(shards);
                close_fd(listener_fd);
                return Err(LeafError::unavailable(ROUTE, "shard failed to initialize"));
            }
        }
        dispatch.push((cmd_tx.clone(), wake_tx, Arc::clone(&wake_pending)));
        shards.push(ShardHandle {
            tx: cmd_tx,
            wake_tx,
            wake_pending,
            join: Some(join),
        });
    }

    let (acc_wake_rx, acc_wake_tx) = match make_wake_pipe() {
        Ok(pair) => pair,
        Err(err) => {
            shutdown_shards(shards);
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
            shutdown_shards(shards);
            close_fd(listener_fd);
            return Err(LeafError::from_io(ROUTE, "", &err));
        }
    };

    let entry = Arc::new(ListenerEntry {
        port: local_addr.port(),
        stats,
        inbox,
        shards,
        acceptor_stop,
        acceptor_wake_tx: acc_wake_tx,
        acceptor_join: Some(acceptor_join),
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
    shards: &[(Sender<ShardCmd>, RawFd, Arc<AtomicBool>)],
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
    let mut events = Vec::with_capacity(16);
    let mut touched = vec![false; shards.len()];
    let mut next_shard = 0usize;
    let mut paused_until: Option<Instant> = None;

    while !stop.load(Ordering::Acquire) {
        let timeout_ms = paused_until.map(|deadline| {
            let rem = deadline.saturating_duration_since(Instant::now());
            u64::try_from(rem.as_millis()).unwrap_or(0)
        });
        if reactor.wait(&mut events, timeout_ms).is_err() {
            break;
        }
        if stop.load(Ordering::Acquire) {
            break;
        }
        let mut listener_ready = false;
        for ev in &events {
            if ev.token == WAKE_TOKEN {
                drain_wake(wake_rx);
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
                    if shards[idx].0.send(ShardCmd::Accept { fd }).is_ok() {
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
            for (&did_touch, (_, wake_tx, wake_pending)) in touched.iter().zip(shards) {
                if did_touch && !wake_pending.swap(true, Ordering::SeqCst) {
                    trigger_wake(*wake_tx);
                }
            }
        }
    }
    close_fd(listener_fd);
    close_fd(wake_rx);
}

#[cfg(unix)]
fn shutdown_shards(shards: Vec<ShardHandle>) {
    for shard in &shards {
        let _sent = shard.send(ShardCmd::Shutdown);
    }
    for mut shard in shards {
        if let Some(join) = shard.join.take() {
            drop(join.join());
        }
        close_fd(shard.wake_tx);
    }
}

#[cfg(unix)]
fn shutdown_entry(mut entry: ListenerEntry) {
    entry.acceptor_stop.store(true, Ordering::Release);
    trigger_wake(entry.acceptor_wake_tx);
    if let Some(join) = entry.acceptor_join.take() {
        drop(join.join());
    }
    close_fd(entry.acceptor_wake_tx);
    shutdown_shards(entry.shards);
    close_inbox(&entry.inbox);
}

#[cfg(unix)]
fn stop_arc(arc: Arc<ListenerEntry>) {
    match Arc::try_unwrap(arc) {
        Ok(owned) => shutdown_entry(owned),
        Err(shared) => {
            shared.acceptor_stop.store(true, Ordering::Release);
            trigger_wake(shared.acceptor_wake_tx);
            for shard in &shared.shards {
                let _sent = shard.send(ShardCmd::Shutdown);
            }
            close_inbox(&shared.inbox);
        }
    }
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
    stop_arc(arc);
    true
}

#[cfg(unix)]
pub(crate) fn reset_server_handles() {
    let entries: Vec<Arc<ListenerEntry>> =
        with_engine(|eng| eng.listeners.drain().map(|(_, v)| v).collect());
    for arc in entries {
        stop_arc(arc);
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
    let entry = with_engine(|eng| eng.listeners.get(&id).cloned())
        .ok_or_else(|| LeafError::closed("http:server_stats", "listener closed"))?;
    Ok(entry.stats.snapshot_reply())
}

#[cfg(unix)]
pub(crate) fn subscribe_listener_readiness(
    id: i64,
    mode: SubscriptionMode,
    target: WakeTarget,
) -> RegisterStatus {
    let Some(entry) = with_engine(|eng| eng.listeners.get(&id).cloned()) else {
        return RegisterStatus::Closed;
    };
    subscribe_inbox(&entry.inbox, mode, target)
}

#[cfg(unix)]
pub(crate) fn rearm_listener_readiness(id: i64, lease: SubscriptionLease) -> RearmStatus {
    let Some(entry) = with_engine(|eng| eng.listeners.get(&id).cloned()) else {
        return RearmStatus::Closed;
    };
    rearm_inbox(&entry.inbox, lease)
}

#[cfg(unix)]
pub(crate) fn cancel_listener_readiness(id: i64, lease: SubscriptionLease) -> bool {
    let Some(entry) = with_engine(|eng| eng.listeners.get(&id).cloned()) else {
        return false;
    };
    cancel_inbox(&entry.inbox, lease)
}

#[cfg(unix)]
pub(crate) fn next_events(
    id: i64,
    timeout_ms: u64,
    max_events: usize,
) -> Result<Vec<ServerEvent>, LeafError> {
    let entry = with_engine(|eng| eng.listeners.get(&id).cloned())
        .ok_or_else(|| LeafError::closed("http:server_next_events", "listener closed"))?;
    let limit = max_events.max(1);
    let (lock, cv) = &*entry.inbox;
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
    Ok(out)
}
