//! Cross-shard command dispatch, ID allocation, legacy `accept_blocking`,
//! and `take_server_upgrade` detachment for the HTTP/SSE/WebSocket server engine.

#[cfg(unix)]
use super::server_engine::with_engine;
#[cfg(unix)]
use super::server_types::{RouteTarget, ServerEvent, ShardCmd};
#[cfg(unix)]
use crate::error::LeafError;
#[cfg(unix)]
use crate::http::IoStream;
#[cfg(unix)]
use std::net::TcpStream;
#[cfg(unix)]
use std::os::unix::io::FromRawFd;
#[cfg(unix)]
use std::sync::atomic::Ordering;
#[cfg(unix)]
use std::sync::mpsc;
#[cfg(unix)]
use std::time::Duration;

#[cfg(unix)]
pub(crate) fn accept_blocking(id: i64) -> Result<ServerEvent, LeafError> {
    let entry = with_engine(|eng| eng.listeners.get(&id).cloned())
        .ok_or_else(|| LeafError::closed("http:accept", "listener closed"))?;
    let (lock, cv) = &*entry.inbox;
    let mut guard = match lock.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    };
    loop {
        if let Some(pos) = guard
            .events
            .iter()
            .position(|ev| matches!(ev, ServerEvent::Request { .. }))
            && let Some(ev) = guard.events.remove(pos)
        {
            return Ok(ev);
        }
        if guard.closed {
            return Err(LeafError::closed("http:accept", "listener closed"));
        }
        guard = match cv.wait(guard) {
            Ok(g) => g,
            Err(poisoned) => poisoned.into_inner(),
        };
    }
}

#[cfg(unix)]
pub(crate) fn send_request_cmd<T>(
    req_id: &str,
    route: &'static str,
    build: impl FnOnce(RouteTarget, mpsc::SyncSender<Result<T, LeafError>>) -> ShardCmd,
) -> Result<T, LeafError> {
    let (target, entry) = with_engine(|eng| {
        let target = eng
            .requests
            .lock()
            .ok()
            .and_then(|map| map.get(req_id).copied())?;
        let entry = eng.listeners.get(&target.listener_id).cloned()?;
        Some((target, entry))
    })
    .ok_or_else(|| LeafError::closed(route, "request closed"))?;
    let shard = entry
        .shards
        .get(target.shard_idx)
        .ok_or_else(|| LeafError::closed(route, "shard closed"))?;
    let (tx, rx) = mpsc::sync_channel(1);
    if !shard.send(build(target, tx)) {
        return Err(LeafError::closed(route, "shard closed"));
    }
    rx.recv()
        .map_err(|_| LeafError::closed(route, "shard closed"))?
}

#[cfg(unix)]
pub(crate) fn send_writer_cmd<T>(
    writer_id: i64,
    route: &'static str,
    build: impl FnOnce(RouteTarget, mpsc::SyncSender<Result<T, LeafError>>) -> ShardCmd,
) -> Result<T, LeafError> {
    let (target, entry) = with_engine(|eng| {
        let target = eng
            .writers
            .lock()
            .ok()
            .and_then(|map| map.get(&writer_id).copied())?;
        let entry = eng.listeners.get(&target.listener_id).cloned()?;
        Some((target, entry))
    })
    .ok_or_else(|| LeafError::closed(route, "writer closed"))?;
    let shard = entry
        .shards
        .get(target.shard_idx)
        .ok_or_else(|| LeafError::closed(route, "shard closed"))?;
    let (tx, rx) = mpsc::sync_channel(1);
    if !shard.send(build(target, tx)) {
        return Err(LeafError::closed(route, "shard closed"));
    }
    rx.recv()
        .map_err(|_| LeafError::closed(route, "shard closed"))?
}

#[cfg(unix)]
pub(crate) fn send_ws_cmd<T>(
    ws_id: i64,
    route: &'static str,
    build: impl FnOnce(RouteTarget, mpsc::SyncSender<Result<T, LeafError>>) -> ShardCmd,
) -> Result<T, LeafError> {
    let (target, entry) = with_engine(|eng| {
        let target = eng
            .websockets
            .lock()
            .ok()
            .and_then(|map| map.get(&ws_id).copied())?;
        let entry = eng.listeners.get(&target.listener_id).cloned()?;
        Some((target, entry))
    })
    .ok_or_else(|| LeafError::closed(route, "websocket closed"))?;
    let shard = entry
        .shards
        .get(target.shard_idx)
        .ok_or_else(|| LeafError::closed(route, "shard closed"))?;
    let (tx, rx) = mpsc::sync_channel(1);
    if !shard.send(build(target, tx)) {
        return Err(LeafError::closed(route, "shard closed"));
    }
    rx.recv()
        .map_err(|_| LeafError::closed(route, "shard closed"))?
}

#[cfg(unix)]
pub(crate) fn fire_ws_cmd(ws_id: i64, build: impl FnOnce(RouteTarget) -> ShardCmd) {
    let found = with_engine(|eng| {
        let target = eng
            .websockets
            .lock()
            .ok()
            .and_then(|map| map.get(&ws_id).copied())?;
        let entry = eng.listeners.get(&target.listener_id).cloned()?;
        Some((target, entry))
    });
    if let Some((target, entry)) = found
        && let Some(shard) = entry.shards.get(target.shard_idx)
    {
        let _sent = shard.send(build(target));
    }
}

#[cfg(unix)]
pub(crate) fn alloc_writer_id(target: RouteTarget) -> i64 {
    with_engine(|eng| {
        let id = eng.next_writer.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut map) = eng.writers.lock() {
            map.insert(id, target);
        }
        id
    })
}

#[cfg(unix)]
pub(crate) fn alloc_ws_id(target: RouteTarget) -> i64 {
    with_engine(|eng| {
        let id = eng.next_ws.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut map) = eng.websockets.lock() {
            map.insert(id, target);
        }
        id
    })
}

#[cfg(unix)]
pub(crate) fn remove_writer_id(id: i64) {
    with_engine(|eng| {
        if let Ok(mut map) = eng.writers.lock() {
            map.remove(&id);
        }
    });
}

#[cfg(unix)]
pub(crate) fn remove_ws_id(id: i64) {
    with_engine(|eng| {
        if let Ok(mut map) = eng.websockets.lock() {
            map.remove(&id);
        }
    });
}

#[cfg(unix)]
pub(crate) fn lookup_request_target(req_id: &str) -> Option<RouteTarget> {
    with_engine(|eng| eng.requests.lock().ok()?.get(req_id).copied())
}

#[cfg(unix)]
type UpgradeResult = Result<(IoStream, Vec<(String, String)>), LeafError>;

#[cfg(unix)]
pub(crate) fn take_server_upgrade(request_id: &str) -> Option<UpgradeResult> {
    lookup_request_target(request_id)?;
    let detached = send_request_cmd(request_id, "websocket:accept", |target, tx| {
        ShardCmd::DetachUpgrade {
            req_id: request_id.to_owned(),
            conn_key: target.conn_key,
            result: tx,
        }
    });
    let detached = match detached {
        Ok(d) => d,
        Err(err) => return Some(Err(err)),
    };
    // SAFETY: `detached.fd` was exclusively detached from the shard slab and is owned here.
    let tcp = unsafe { TcpStream::from_raw_fd(detached.fd) };
    if let Err(err) = tcp
        .set_nonblocking(false)
        .and_then(|()| tcp.set_read_timeout(Some(Duration::from_secs(60))))
        .and_then(|()| tcp.set_write_timeout(Some(Duration::from_secs(60))))
    {
        return Some(Err(LeafError::from_io("websocket:accept", "", &err)));
    }
    let stream = match detached.tls {
        Some(server) => IoStream::TlsServer(rustls::StreamOwned::new(server, tcp)),
        None => IoStream::Plain(tcp),
    };
    Some(Ok((stream, detached.headers)))
}
