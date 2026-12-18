//! Listener-owned, bounded nonblocking request intake.
use super::*;
use std::io;
use std::sync::atomic::AtomicUsize;

/// Includes the existing 64-idle retention budget plus up to 64 fresh intakes.
/// Keeping separate headroom lets new work progress while the idle pool is full.
pub(super) const MAX_INTAKE_CONNECTIONS: usize = MAX_IDLE_CONNECTIONS * 2;
const RETRY_DELAY: Duration = Duration::from_millis(5);

pub(super) struct Scheduler {
    active: VecDeque<ServerStream>,
    ready: VecDeque<(ServerStream, ParsedMessage)>,
    pub(super) count: Arc<AtomicUsize>,
    prefer_active: bool,
}

impl Scheduler {
    pub(super) fn new(count: Arc<AtomicUsize>) -> Self {
        Self {
            active: VecDeque::new(),
            ready: VecDeque::new(),
            count,
            prefer_active: false,
        }
    }
}

/// Replay buffered wire bytes and record every newly read byte for an incomplete retry.
/// The existing bounded framing parser is rerun from the beginning after WouldBlock;
/// this retains partial heads, fixed bodies, chunk lines and trailers without a second parser.
pub(super) struct Replay<'a, R: Read> {
    pub(super) bytes: Vec<u8>,
    pub(super) offset: usize,
    pub(super) stream: &'a mut R,
    pub(super) blocked: bool,
}
impl<R: Read> Read for Replay<'_, R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.offset < self.bytes.len() {
            let n = out.len().min(self.bytes.len() - self.offset);
            out[..n].copy_from_slice(&self.bytes[self.offset..self.offset + n]);
            self.offset += n;
            return Ok(n);
        }
        if self.blocked {
            return Err(io::Error::from(io::ErrorKind::WouldBlock));
        }
        loop {
            match self.stream.read(out) {
                Ok(n) => {
                    self.bytes.extend_from_slice(&out[..n]);
                    self.offset += n;
                    return Ok(n);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    self.blocked = e.kind() == io::ErrorKind::WouldBlock;
                    return Err(e);
                }
            }
        }
    }
}

fn socket(stream: &IoStream) -> &TcpStream {
    match stream {
        IoStream::Plain(s) => s,
        IoStream::TlsServer(s) => &s.sock,
        IoStream::TlsClient(s) => &s.sock,
    }
}

fn attempt(
    connection: &mut ServerStream,
    max_body: usize,
) -> Result<Option<ParsedMessage>, LeafError> {
    let mut replay = Replay {
        bytes: std::mem::take(&mut connection.pending),
        offset: 0,
        stream: &mut connection.stream,
        blocked: false,
    };
    let mut remaining = Vec::new();
    let result = read_http_message_pending(&mut replay, max_body, false, true, &mut remaining);
    if replay.blocked {
        connection.pending = replay.bytes;
        Ok(None)
    } else {
        remaining.extend_from_slice(&replay.bytes[replay.offset..]);
        connection.pending = remaining;
        result.map(Some)
    }
}

fn dispatch(
    state: &mut Scheduler,
) -> Result<(ServerStream, ParsedMessage, Arc<AtomicUsize>), LeafError> {
    let Some((conn, parsed)) = state.ready.pop_front() else {
        return Err(LeafError::closed("http:accept", "ready queue empty"));
    };
    let result = socket(&conn.stream)
        .set_nonblocking(false)
        .map_err(|e| LeafError::from_io("http:accept", "", &e))
        .and_then(|()| configure_stream(socket(&conn.stream), "", DEFAULT_TIMEOUT, "http:accept"));
    if let Err(err) = result {
        state.count.fetch_sub(1, Ordering::Relaxed);
        return Err(err);
    }
    Ok((conn, parsed, state.count.clone()))
}

pub(super) fn next(id: i64) -> Result<(ServerStream, ParsedMessage, Arc<AtomicUsize>), LeafError> {
    const ROUTE: &str = "http:accept";
    let (listener, max_body, tls, scheduler) = with_handles(|map| match map.get(&id) {
        Some(Handle::Listener {
            listener,
            max_body,
            tls,
            intake,
            ..
        }) => listener
            .try_clone()
            .map(|s| (s, *max_body, tls.clone(), intake.clone()))
            .map_err(|e| LeafError::from_io(ROUTE, "", &e)),
        Some(_) => Err(LeafError::invalid_argument(ROUTE, "id is not a listener")),
        None => Err(LeafError::closed(ROUTE, "listener closed")),
    })?;
    // WHY: On Windows, `TcpListener::try_clone` duplicates the socket via
    // `WSADuplicateSocketW`/`WSASocketW`, which does not preserve `FIONBIO`
    // non-blocking mode on the new handle. Re-applying it ensures
    // `listener.accept()` never blocks while polling idle/active connections.
    listener
        .set_nonblocking(true)
        .map_err(|e| LeafError::from_io(ROUTE, "", &e))?;
    // One accept call drives a listener at a time; no global registry lock spans I/O.
    let mut state = scheduler.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        if !with_handles(|map| matches!(map.get(&id), Some(Handle::Listener { .. }))) {
            return Err(LeafError::closed(ROUTE, "listener closed"));
        }
        // Already-parsed requests precede newly discovered work and failures.
        if !state.ready.is_empty() {
            return dispatch(&mut state);
        }
        // Alternate the first class examined so a continuously busy idle pool
        // cannot starve partial fresh connections (or vice versa).
        let prefer_active = state.prefer_active;
        state.prefer_active = !prefer_active;
        for active_first in [prefer_active, !prefer_active] {
            if active_first {
                let active_count = state.active.len();
                for _ in 0..active_count {
                    let Some(mut conn) = state.active.pop_front() else {
                        break;
                    };
                    match attempt(&mut conn, max_body) {
                        Ok(Some(parsed)) => {
                            state.ready.push_back((conn, parsed));
                            break;
                        }
                        Ok(None) => state.active.push_back(conn),
                        Err(err) => {
                            state.count.fetch_sub(1, Ordering::Relaxed);
                            return Err(err);
                        }
                    }
                }
            } else {
                // Try every retained idle connection once without holding the registry lock.
                let idle_count = with_handles(|map| match map.get(&id) {
                    Some(Handle::Listener { idle, .. }) => idle.len(),
                    _ => 0,
                });
                for _ in 0..idle_count {
                    let conn = with_handles(|map| match map.get_mut(&id) {
                        Some(Handle::Listener { idle, .. }) => {
                            let conn = idle.pop_front();
                            if conn.is_some() {
                                state.count.fetch_add(1, Ordering::Relaxed);
                            }
                            conn
                        }
                        _ => None,
                    });
                    let Some(mut conn) = conn else { break };
                    if socket(&conn.stream).set_nonblocking(true).is_err() {
                        state.count.fetch_sub(1, Ordering::Relaxed);
                        continue;
                    }
                    match attempt(&mut conn, max_body) {
                        Ok(Some(parsed)) => state.ready.push_back((conn, parsed)),
                        Ok(None) => {
                            let dropped = with_handles(|map| {
                                state.count.fetch_sub(1, Ordering::Relaxed);
                                match map.get_mut(&id) {
                                    Some(Handle::Listener { idle, .. }) => {
                                        let evicted = if idle.len() >= MAX_IDLE_CONNECTIONS {
                                            idle.pop_front()
                                        } else {
                                            None
                                        };
                                        idle.push_back(conn);
                                        evicted
                                    }
                                    _ => Some(conn),
                                }
                            });
                            drop(dropped);
                        }
                        Err(_) => {
                            state.count.fetch_sub(1, Ordering::Relaxed);
                        }
                    }
                }
            }
            // Fresh failures must not overtake already parsed requests.
            if !state.ready.is_empty() {
                break;
            }
        }
        // Reserve a vacant place before accepting, so concurrent responses cannot
        // consume it. At capacity an idle peer is evicted only after accept succeeds.
        let reservation = with_handles(|map| match map.get(&id) {
            Some(Handle::Listener { idle, .. }) => {
                if idle.len() + state.count.load(Ordering::Relaxed) < MAX_INTAKE_CONNECTIONS {
                    state.count.fetch_add(1, Ordering::Relaxed);
                    Some(true)
                } else if !idle.is_empty() {
                    Some(false)
                } else {
                    None
                }
            }
            _ => None,
        });
        if let Some(reserved) = reservation {
            let accepted = listener.accept();
            if reserved && accepted.is_err() {
                state.count.fetch_sub(1, Ordering::Relaxed);
            }
            match accepted {
                Ok((tcp, _)) => {
                    let (admitted, evicted) = with_handles(|map| match map.get_mut(&id) {
                        Some(Handle::Listener { idle, .. }) => {
                            let evicted = if !reserved { idle.pop_front() } else { None };
                            if reserved || evicted.is_some() {
                                if !reserved {
                                    state.count.fetch_add(1, Ordering::Relaxed);
                                }
                                (true, evicted)
                            } else {
                                (false, None)
                            }
                        }
                        _ => (false, None),
                    });
                    drop(evicted);
                    if !admitted {
                        if reserved {
                            state.count.fetch_sub(1, Ordering::Relaxed);
                        }
                        drop(tcp);
                        continue;
                    }
                    let stream = (|| {
                        configure_stream(&tcp, "", DEFAULT_TIMEOUT, ROUTE)?;
                        tcp.set_nonblocking(true)
                            .map_err(|e| LeafError::from_io(ROUTE, "", &e))?;
                        Ok::<_, LeafError>(match &tls {
                            Some(config) => IoStream::TlsServer(rustls::StreamOwned::new(
                                ServerConnection::new(config.clone()).map_err(|e| {
                                    LeafError::unavailable(
                                        ROUTE,
                                        format!("tls server handshake: {e}"),
                                    )
                                })?,
                                tcp,
                            )),
                            None => IoStream::Plain(tcp),
                        })
                    })();
                    let stream = match stream {
                        Ok(stream) => stream,
                        Err(err) => {
                            state.count.fetch_sub(1, Ordering::Relaxed);
                            return Err(err);
                        }
                    };
                    state.active.push_back(ServerStream {
                        stream,
                        pending: Vec::new(),
                        listener: id,
                        id: NEXT_CONN.fetch_add(1, Ordering::Relaxed),
                        reusable: true,
                        http10: false,
                        head: false,
                        chunked_response: false,
                        suppress_body: false,
                    });
                    continue;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                    ) => {}
                Err(e) => return Err(LeafError::from_io(ROUTE, "", &e)),
            }
        }
        if state.ready.is_empty() {
            std::thread::sleep(RETRY_DELAY);
        }
    }
}
