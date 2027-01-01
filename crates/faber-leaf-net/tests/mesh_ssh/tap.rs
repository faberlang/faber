//! Loopback TCP SSH wire tap (`TcpSshTap`) and local Unix `FCH1` boundary tap (`UnixFch1Tap`).

use faber_leaf_net::faber_channel_wire::protocol::{
    FLAG_END_STREAM, FrameKind, HEADER_LEN, MAGIC, MAX_PAYLOAD_BYTES, MAX_ROUTE_BYTES,
};
use std::fs::{self, Permissions};
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU16, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

const SSH_BANNER_PREFIX: &[u8; 8] = b"SSH-2.0-";

/// Point-in-time snapshot of encrypted TCP SSH wire observations.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TcpTapSnapshot {
    pub accepted_connections: usize,
    pub client_to_server_bytes: u64,
    pub server_to_client_bytes: u64,
    pub client_banners_ok: usize,
    pub server_banners_ok: usize,
    pub forbidden_marker_hits: usize,
}

struct TcpTapShared {
    target_port: AtomicU16,
    accepted_connections: AtomicUsize,
    client_to_server_bytes: AtomicU64,
    server_to_client_bytes: AtomicU64,
    client_banners_ok: AtomicUsize,
    server_banners_ok: AtomicUsize,
    forbidden_marker_hits: AtomicUsize,
    active_streams: Mutex<Vec<TcpStream>>,
    relay_joins: Mutex<Vec<JoinHandle<()>>>,
}

impl TcpTapShared {
    fn new(target_port: u16) -> Self {
        Self {
            target_port: AtomicU16::new(target_port),
            accepted_connections: AtomicUsize::new(0),
            client_to_server_bytes: AtomicU64::new(0),
            server_to_client_bytes: AtomicU64::new(0),
            client_banners_ok: AtomicUsize::new(0),
            server_banners_ok: AtomicUsize::new(0),
            forbidden_marker_hits: AtomicUsize::new(0),
            active_streams: Mutex::new(Vec::new()),
            relay_joins: Mutex::new(Vec::new()),
        }
    }
}

/// Transparent loopback TCP proxy forwarding `127.0.0.1:<proxy_port>` -> `127.0.0.1:<target_port>`
/// while counting connections, bytes, `SSH-2.0-` banners, and scanning for forbidden plaintext leaks.
pub struct TcpSshTap {
    proxy_port: u16,
    stop: Arc<AtomicBool>,
    shared: Arc<TcpTapShared>,
    accept_join: Option<JoinHandle<()>>,
}

impl TcpSshTap {
    /// Bind a loopback TCP listener forwarding transparently to `127.0.0.1:<target_sshd_port>`.
    ///
    /// # Errors
    ///
    /// Returns an error if binding the loopback listener or configuring nonblocking mode fails.
    pub fn start(target_sshd_port: u16, forbidden_markers: Vec<Vec<u8>>) -> Result<Self, String> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|err| format!("failed binding TcpSshTap listener: {err}"))?;
        let proxy_port = listener
            .local_addr()
            .map_err(|err| format!("failed reading TcpSshTap local addr: {err}"))?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|err| format!("failed setting TcpSshTap nonblocking: {err}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(TcpTapShared::new(target_sshd_port));
        let markers = Arc::new(forbidden_markers);

        let stop_flag = Arc::clone(&stop);
        let shared_ref = Arc::clone(&shared);
        let markers_ref = Arc::clone(&markers);

        let accept_join = thread::spawn(move || {
            while !stop_flag.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((client_stream, _)) => {
                        shared_ref
                            .accepted_connections
                            .fetch_add(1, Ordering::Release);
                        let port = shared_ref.target_port.load(Ordering::Acquire);
                        let target_addr = SocketAddr::from(([127, 0, 0, 1], port));
                        let Ok(server_stream) =
                            TcpStream::connect_timeout(&target_addr, Duration::from_secs(3))
                        else {
                            continue;
                        };
                        drop(client_stream.set_nonblocking(false));
                        drop(server_stream.set_nonblocking(false));

                        if let Ok(mut streams) = shared_ref.active_streams.lock() {
                            if let Ok(c_dup) = client_stream.try_clone() {
                                streams.push(c_dup);
                            }
                            if let Ok(s_dup) = server_stream.try_clone() {
                                streams.push(s_dup);
                            }
                        }

                        let Ok(client_writer) = client_stream.try_clone() else {
                            continue;
                        };
                        let Ok(server_writer) = server_stream.try_clone() else {
                            continue;
                        };

                        let c2s_shared = Arc::clone(&shared_ref);
                        let c2s_markers = Arc::clone(&markers_ref);
                        let c2s_stop = Arc::clone(&stop_flag);
                        let c2s_join = thread::spawn(move || {
                            relay_tcp_direction(
                                client_stream,
                                server_writer,
                                &c2s_stop,
                                &c2s_markers,
                                &c2s_shared.client_to_server_bytes,
                                &c2s_shared.client_banners_ok,
                                &c2s_shared.forbidden_marker_hits,
                            );
                        });

                        let s2c_shared = Arc::clone(&shared_ref);
                        let s2c_markers = Arc::clone(&markers_ref);
                        let s2c_stop = Arc::clone(&stop_flag);
                        let s2c_join = thread::spawn(move || {
                            relay_tcp_direction(
                                server_stream,
                                client_writer,
                                &s2c_stop,
                                &s2c_markers,
                                &s2c_shared.server_to_client_bytes,
                                &s2c_shared.server_banners_ok,
                                &s2c_shared.forbidden_marker_hits,
                            );
                        });

                        if let Ok(mut joins) = shared_ref.relay_joins.lock() {
                            joins.push(c2s_join);
                            joins.push(s2c_join);
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            proxy_port,
            stop,
            shared,
            accept_join: Some(accept_join),
        })
    }

    /// Bound loopback TCP port for `TcpSshTap`.
    pub const fn proxy_port(&self) -> u16 {
        self.proxy_port
    }

    /// Dial URI `ssh://127.0.0.1:<proxy_port>` targeting the tap.
    pub fn endpoint(&self) -> String {
        format!("ssh://127.0.0.1:{}", self.proxy_port)
    }

    /// Retarget future accepted connections to a different loopback `sshd` port.
    pub fn set_target_port(&self, new_target_sshd_port: u16) {
        self.shared
            .target_port
            .store(new_target_sshd_port, Ordering::Release);
    }

    /// Shut down currently open proxied TCP streams without stopping the tap listener.
    pub fn drop_active_connections(&self) {
        let streams = match self.shared.active_streams.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        for stream in streams {
            drop(stream.shutdown(Shutdown::Both));
        }
    }

    /// Snapshot observed TCP connection count, byte counts, banners, and leak hits.
    pub fn snapshot(&self) -> TcpTapSnapshot {
        TcpTapSnapshot {
            accepted_connections: self.shared.accepted_connections.load(Ordering::Acquire),
            client_to_server_bytes: self.shared.client_to_server_bytes.load(Ordering::Acquire),
            server_to_client_bytes: self.shared.server_to_client_bytes.load(Ordering::Acquire),
            client_banners_ok: self.shared.client_banners_ok.load(Ordering::Acquire),
            server_banners_ok: self.shared.server_banners_ok.load(Ordering::Acquire),
            forbidden_marker_hits: self.shared.forbidden_marker_hits.load(Ordering::Acquire),
        }
    }

    /// Stop the proxy, shut down any open streams, join all relay threads, and return the final snapshot.
    pub fn stop(mut self) -> TcpTapSnapshot {
        self.shutdown_and_join();
        self.snapshot()
    }

    fn shutdown_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.accept_join.take() {
            drop(join.join());
        }
        let streams = match self.shared.active_streams.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        for stream in streams {
            drop(stream.shutdown(Shutdown::Both));
        }
        let joins = match self.shared.relay_joins.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        for join in joins {
            drop(join.join());
        }
    }
}

impl Drop for TcpSshTap {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}

fn relay_tcp_direction(
    mut src: TcpStream,
    mut dst: TcpStream,
    stop: &AtomicBool,
    markers: &[Vec<u8>],
    byte_counter: &AtomicU64,
    banner_counter: &AtomicUsize,
    marker_hit_counter: &AtomicUsize,
) {
    let mut scanner = WireMarkerScanner::new(markers);
    let mut prefix = [0u8; 8];
    let mut prefix_len = 0usize;
    let mut banner_checked = false;
    let mut buf = [0u8; 16 * 1024];

    while !stop.load(Ordering::Acquire) {
        match src.read(&mut buf) {
            Ok(0) => {
                drop(dst.shutdown(Shutdown::Write));
                break;
            }
            Ok(n) => {
                let chunk = &buf[..n];
                if !banner_checked {
                    let need = 8usize.saturating_sub(prefix_len);
                    let take = need.min(chunk.len());
                    prefix[prefix_len..prefix_len + take].copy_from_slice(&chunk[..take]);
                    prefix_len += take;
                    if prefix_len == 8 {
                        banner_checked = true;
                        if &prefix == SSH_BANNER_PREFIX {
                            banner_counter.fetch_add(1, Ordering::Release);
                        }
                    }
                }
                let hits = scanner.scan_chunk(chunk);
                if hits > 0 {
                    marker_hit_counter.fetch_add(hits, Ordering::Release);
                }
                byte_counter.fetch_add(u64::try_from(n).unwrap_or(u64::MAX), Ordering::Release);
                if dst.write_all(chunk).is_err() {
                    break;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

/// Boundary-safe streaming substring scanner that retains at most `max_marker_len - 1` overlap bytes.
pub struct WireMarkerScanner<'a> {
    markers: &'a [Vec<u8>],
    max_len: usize,
    overlap: Vec<u8>,
}

impl<'a> WireMarkerScanner<'a> {
    /// Construct a scanner for `markers`.
    pub fn new(markers: &'a [Vec<u8>]) -> Self {
        let max_len = markers.iter().map(Vec::len).max().unwrap_or(0);
        Self {
            markers,
            max_len,
            overlap: Vec::with_capacity(max_len),
        }
    }

    /// Scan `chunk` (including matches spanning across previous chunk boundary) and return hit count.
    pub fn scan_chunk(&mut self, chunk: &[u8]) -> usize {
        if self.max_len == 0 || chunk.is_empty() {
            return 0;
        }
        let mut combined = Vec::with_capacity(self.overlap.len() + chunk.len());
        combined.extend_from_slice(&self.overlap);
        combined.extend_from_slice(chunk);

        let mut hits = 0usize;
        let boundary = self.overlap.len();
        for marker in self.markers {
            if marker.is_empty() || combined.len() < marker.len() {
                continue;
            }
            // Start at `boundary.saturating_sub(marker.len() - 1)` so we never double-count
            // matches completely inside the old overlap buffer.
            let start = boundary.saturating_sub(marker.len().saturating_sub(1));
            for pos in start..=combined.len() - marker.len() {
                if &combined[pos..pos + marker.len()] == marker.as_slice() {
                    hits += 1;
                }
            }
        }

        let keep = self.max_len.saturating_sub(1).min(combined.len());
        self.overlap.clear();
        self.overlap
            .extend_from_slice(&combined[combined.len() - keep..]);
        hits
    }
}

/// Per-direction `FCH1` frame-kind counts observed at the local Unix ingress boundary.
///
/// Tallies headers only — never retains payload or route bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Fch1DirectionTally {
    pub hello: usize,
    pub lsa: usize,
    pub dbd: usize,
    pub open: usize,
    pub open_end_stream: usize,
    pub send: usize,
    pub item: usize,
    pub item_end_stream: usize,
    pub done: usize,
    pub error: usize,
    pub cancel: usize,
    pub ping: usize,
    pub pong: usize,
    pub window_update: usize,
    pub parse_errors: usize,
    pub trailing_partial_bytes: usize,
}

/// Snapshot of local Unix ingress FCH1 tap activity across both directions.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct UnixFch1Snapshot {
    pub accepted_connections: usize,
    pub a_to_b_bytes: u64,
    pub b_to_a_bytes: u64,
    pub a_to_b: Fch1DirectionTally,
    pub b_to_a: Fch1DirectionTally,
}

/// Streaming O(1)-memory parser that inspects `FCH1` 28-byte headers without storing payloads.
#[derive(Default)]
pub struct Fch1HeaderParser {
    header_buf: [u8; HEADER_LEN],
    header_len: usize,
    skip_remaining: usize,
    corrupted: bool,
}

impl Fch1HeaderParser {
    /// Feed arbitrary byte chunks into the parser and update `tally` as headers complete.
    pub fn feed(&mut self, mut data: &[u8], tally: &mut Fch1DirectionTally) {
        if self.corrupted {
            return;
        }
        while !data.is_empty() {
            if self.skip_remaining > 0 {
                let take = data.len().min(self.skip_remaining);
                self.skip_remaining -= take;
                data = &data[take..];
                continue;
            }
            let need = HEADER_LEN - self.header_len;
            let take = data.len().min(need);
            self.header_buf[self.header_len..self.header_len + take].copy_from_slice(&data[..take]);
            self.header_len += take;
            data = &data[take..];

            if self.header_len == HEADER_LEN {
                self.header_len = 0;
                if self.header_buf[0..4] != MAGIC {
                    tally.parse_errors += 1;
                    self.corrupted = true;
                    return;
                }
                let Ok(kind) = FrameKind::from_u8(self.header_buf[4]) else {
                    tally.parse_errors += 1;
                    self.corrupted = true;
                    return;
                };
                let flags = self.header_buf[5];
                let route_len = usize::from(u16::from_le_bytes([
                    self.header_buf[20],
                    self.header_buf[21],
                ]));
                let payload_len = usize::try_from(u32::from_le_bytes([
                    self.header_buf[24],
                    self.header_buf[25],
                    self.header_buf[26],
                    self.header_buf[27],
                ]))
                .unwrap_or(usize::MAX);
                if route_len > MAX_ROUTE_BYTES || payload_len > MAX_PAYLOAD_BYTES {
                    tally.parse_errors += 1;
                    self.corrupted = true;
                    return;
                }
                match kind {
                    FrameKind::Hello => tally.hello += 1,
                    FrameKind::Lsa => tally.lsa += 1,
                    FrameKind::Dbd => tally.dbd += 1,
                    FrameKind::Open => {
                        tally.open += 1;
                        if (flags & FLAG_END_STREAM) != 0 {
                            tally.open_end_stream += 1;
                        }
                    }
                    FrameKind::Send => tally.send += 1,
                    FrameKind::Item => {
                        tally.item += 1;
                        if (flags & FLAG_END_STREAM) != 0 {
                            tally.item_end_stream += 1;
                        }
                    }
                    FrameKind::Done => tally.done += 1,
                    FrameKind::Error => tally.error += 1,
                    FrameKind::Cancel => tally.cancel += 1,
                    FrameKind::Ping => tally.ping += 1,
                    FrameKind::Pong => tally.pong += 1,
                    FrameKind::WindowUpdate => tally.window_update += 1,
                }
                self.skip_remaining = route_len.saturating_add(payload_len);
            }
        }
    }

    /// Record any incomplete trailing frame bytes at stream EOF.
    pub fn finish(&self, tally: &mut Fch1DirectionTally) {
        tally.trailing_partial_bytes = tally
            .trailing_partial_bytes
            .saturating_add(self.header_len.saturating_add(self.skip_remaining));
    }
}

/// Loopback TCP listener that accepts connections and sends nothing, holding `/usr/bin/ssh` in setup.
pub struct StalledTcpListener {
    port: u16,
    stop: Arc<AtomicBool>,
    accepted: Arc<AtomicUsize>,
    join: Option<JoinHandle<()>>,
}

impl StalledTcpListener {
    /// Bind an ephemeral `127.0.0.1:0` listener that holds every accepted TCP stream open silently.
    ///
    /// # Errors
    ///
    /// Returns an error if binding or setting nonblocking mode fails.
    pub fn start() -> Result<Self, String> {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|err| format!("failed binding StalledTcpListener: {err}"))?;
        let port = listener
            .local_addr()
            .map_err(|err| format!("failed reading StalledTcpListener addr: {err}"))?
            .port();
        listener
            .set_nonblocking(true)
            .map_err(|err| format!("failed setting StalledTcpListener nonblocking: {err}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let accepted = Arc::new(AtomicUsize::new(0));
        let stop_flag = Arc::clone(&stop);
        let accepted_count = Arc::clone(&accepted);

        let join = thread::spawn(move || {
            let mut held: Vec<TcpStream> = Vec::new();
            while !stop_flag.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((stream, _)) => {
                        accepted_count.fetch_add(1, Ordering::Release);
                        held.push(stream);
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
            drop(held);
        });

        Ok(Self {
            port,
            stop,
            accepted,
            join: Some(join),
        })
    }

    /// Dial URI `ssh://127.0.0.1:<port>` targeting this stalled listener.
    pub fn endpoint(&self) -> String {
        format!("ssh://127.0.0.1:{}", self.port)
    }

    /// Number of accepted TCP connections held open so far.
    pub fn accepted_count(&self) -> usize {
        self.accepted.load(Ordering::Acquire)
    }

    /// Stop the stalled listener and join its accept thread.
    pub fn stop(mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            drop(join.join());
        }
    }
}

impl Drop for StalledTcpListener {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.join.take() {
            drop(join.join());
        }
    }
}

struct UnixFch1Shared {
    accepted_connections: AtomicUsize,
    a_to_b_bytes: AtomicU64,
    b_to_a_bytes: AtomicU64,
    a_to_b_tally: Mutex<Fch1DirectionTally>,
    b_to_a_tally: Mutex<Fch1DirectionTally>,
    active_streams: Mutex<Vec<UnixStream>>,
    relay_joins: Mutex<Vec<JoinHandle<()>>>,
}

impl UnixFch1Shared {
    fn new() -> Self {
        Self {
            accepted_connections: AtomicUsize::new(0),
            a_to_b_bytes: AtomicU64::new(0),
            b_to_a_bytes: AtomicU64::new(0),
            a_to_b_tally: Mutex::new(Fch1DirectionTally::default()),
            b_to_a_tally: Mutex::new(Fch1DirectionTally::default()),
            active_streams: Mutex::new(Vec::new()),
            relay_joins: Mutex::new(Vec::new()),
        }
    }
}

/// Local Unix ingress tap listening on `listen_sock` (enrolled in `authorized_keys`) and
/// forwarding transparently to Node B's `mesh:accept_link_ssh` socket `upstream_sock`.
pub struct UnixFch1Tap {
    listen_sock: PathBuf,
    stop: Arc<AtomicBool>,
    shared: Arc<UnixFch1Shared>,
    accept_join: Option<JoinHandle<()>>,
}

impl UnixFch1Tap {
    /// Bind `listen_sock` with `0600` permissions and start relaying accepted connections to `upstream_sock`.
    ///
    /// # Errors
    ///
    /// Returns an error if binding `listen_sock` or setting permissions fails.
    pub fn start(listen_sock: PathBuf, upstream_sock: PathBuf) -> Result<Self, String> {
        let listener = UnixListener::bind(&listen_sock).map_err(|err| {
            format!(
                "failed binding UnixFch1Tap at {}: {err}",
                listen_sock.display()
            )
        })?;
        fs::set_permissions(&listen_sock, Permissions::from_mode(0o600))
            .map_err(|err| format!("failed setting 0600 on {}: {err}", listen_sock.display()))?;
        listener
            .set_nonblocking(true)
            .map_err(|err| format!("failed setting UnixFch1Tap nonblocking: {err}"))?;

        let stop = Arc::new(AtomicBool::new(false));
        let shared = Arc::new(UnixFch1Shared::new());
        let stop_flag = Arc::clone(&stop);
        let shared_ref = Arc::clone(&shared);

        let accept_join = thread::spawn(move || {
            while !stop_flag.load(Ordering::Acquire) {
                match listener.accept() {
                    Ok((client_stream, _)) => {
                        shared_ref
                            .accepted_connections
                            .fetch_add(1, Ordering::Release);
                        let Ok(upstream_stream) = UnixStream::connect(&upstream_sock) else {
                            continue;
                        };
                        drop(client_stream.set_nonblocking(false));
                        drop(upstream_stream.set_nonblocking(false));

                        if let Ok(mut streams) = shared_ref.active_streams.lock() {
                            if let Ok(c_dup) = client_stream.try_clone() {
                                streams.push(c_dup);
                            }
                            if let Ok(u_dup) = upstream_stream.try_clone() {
                                streams.push(u_dup);
                            }
                        }

                        let Ok(client_writer) = client_stream.try_clone() else {
                            continue;
                        };
                        let Ok(upstream_writer) = upstream_stream.try_clone() else {
                            continue;
                        };

                        let a2b_shared = Arc::clone(&shared_ref);
                        let a2b_stop = Arc::clone(&stop_flag);
                        let a2b_join = thread::spawn(move || {
                            relay_unix_direction(
                                client_stream,
                                upstream_writer,
                                &a2b_stop,
                                &a2b_shared.a_to_b_bytes,
                                &a2b_shared.a_to_b_tally,
                            );
                        });

                        let b2a_shared = Arc::clone(&shared_ref);
                        let b2a_stop = Arc::clone(&stop_flag);
                        let b2a_join = thread::spawn(move || {
                            relay_unix_direction(
                                upstream_stream,
                                client_writer,
                                &b2a_stop,
                                &b2a_shared.b_to_a_bytes,
                                &b2a_shared.b_to_a_tally,
                            );
                        });

                        if let Ok(mut joins) = shared_ref.relay_joins.lock() {
                            joins.push(a2b_join);
                            joins.push(b2a_join);
                        }
                    }
                    Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        Ok(Self {
            listen_sock,
            stop,
            shared,
            accept_join: Some(accept_join),
        })
    }

    /// Snapshot accepted Unix connection count, byte counts, and `FCH1` frame tallies.
    pub fn snapshot(&self) -> UnixFch1Snapshot {
        let a_to_b = match self.shared.a_to_b_tally.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let b_to_a = match self.shared.b_to_a_tally.lock() {
            Ok(g) => g.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        UnixFch1Snapshot {
            accepted_connections: self.shared.accepted_connections.load(Ordering::Acquire),
            a_to_b_bytes: self.shared.a_to_b_bytes.load(Ordering::Acquire),
            b_to_a_bytes: self.shared.b_to_a_bytes.load(Ordering::Acquire),
            a_to_b,
            b_to_a,
        }
    }

    /// Stop the tap, shut down any remaining sockets, join relay threads, and return the final snapshot.
    pub fn stop(mut self) -> UnixFch1Snapshot {
        self.shutdown_and_join();
        self.snapshot()
    }

    fn shutdown_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(join) = self.accept_join.take() {
            drop(join.join());
        }
        let streams = match self.shared.active_streams.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        for stream in streams {
            drop(stream.shutdown(Shutdown::Both));
        }
        let joins = match self.shared.relay_joins.lock() {
            Ok(mut g) => std::mem::take(&mut *g),
            Err(poisoned) => std::mem::take(&mut *poisoned.into_inner()),
        };
        for join in joins {
            drop(join.join());
        }
        drop(fs::remove_file(&self.listen_sock));
    }
}

impl Drop for UnixFch1Tap {
    fn drop(&mut self) {
        self.shutdown_and_join();
    }
}

fn relay_unix_direction(
    mut src: UnixStream,
    mut dst: UnixStream,
    stop: &AtomicBool,
    byte_counter: &AtomicU64,
    tally_mutex: &Mutex<Fch1DirectionTally>,
) {
    let mut parser = Fch1HeaderParser::default();
    let mut buf = [0u8; 16 * 1024];

    while !stop.load(Ordering::Acquire) {
        match src.read(&mut buf) {
            Ok(0) => {
                let mut tally = match tally_mutex.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                parser.finish(&mut tally);
                drop(tally);
                drop(dst.shutdown(Shutdown::Write));
                break;
            }
            Ok(n) => {
                let chunk = &buf[..n];
                let mut tally = match tally_mutex.lock() {
                    Ok(g) => g,
                    Err(poisoned) => poisoned.into_inner(),
                };
                parser.feed(chunk, &mut tally);
                drop(tally);
                byte_counter.fetch_add(u64::try_from(n).unwrap_or(u64::MAX), Ordering::Release);
                if dst.write_all(chunk).is_err() {
                    break;
                }
            }
            Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}
