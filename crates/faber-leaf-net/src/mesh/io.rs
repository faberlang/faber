//! Non-blocking peer dialing (Unix, TCP, TLS 1.3 / mTLS, and WebSocket `ws://`/`wss://`),
//! listener accept with peer-UID enforcement on Unix sockets, and bounded incremental reads.

use super::node::NodeState;
use super::ssh::{MAX_PENDING_SSH_INGRESS_PER_PEER, MAX_SSH_INGRESS_ACCEPTS_PER_TURN, SshLinkRole};
use super::types::{ConnProvenance, MAX_READ_BYTES_PER_TURN, NodeConn, NodeConnRole};
use super::wire::ReadOutcome;
use crate::channel::conn::{NonBlockingConnect, start_nonblocking_connect, take_socket_error};
use crate::channel::transport::{ResolvedEndpoint, TransportStream, start_nonblocking_tcp_connect};
use faber_channel_wire::sys::{
    DEFAULT_UDS_BUF_BYTES, peer_uid, set_nonblocking, tune_socket_buffers,
};
use std::io;

impl NodeState {
    /// Whether this node initiates outbound dialing toward `peer_id`.
    ///
    /// Symmetric Unix/TCP/TLS links dial only from the lower `node_id` (`my_id < peer_id`)
    /// to avoid duplicate dials; `ws://`/`wss://` links always dial outbound so NAT'd clients
    /// can connect to a relay with a lower `node_id` (for example Node 0).
    pub(super) const fn should_dial(&self, peer_id: u16, target: &ResolvedEndpoint) -> bool {
        self.my_id < peer_id || target.is_ws()
    }

    pub(super) fn drop_pending_dial_conn(&mut self, peer_id: u16) {
        self.pending_dials.remove(&peer_id);
        let stale: Vec<u64> = self
            .conns
            .iter()
            .filter_map(|(&cid, conn)| match conn.role {
                NodeConnRole::ConnectingMesh { peer_id: p, .. } if p == peer_id => Some(cid),
                NodeConnRole::Mesh {
                    peer_id: p,
                    handshake_done: false,
                } if p == peer_id => Some(cid),
                _ => None,
            })
            .collect();
        for cid in stale {
            self.drop_conn(cid);
        }
    }

    fn activate_dialed_stream(&mut self, peer_id: u16, stream: TransportStream) {
        let upgraded = match self.desired_peers.get(&peer_id) {
            Some(desired) => match &desired.target {
                ResolvedEndpoint::Ws {
                    host,
                    port,
                    path_and_query,
                    tls,
                    ..
                } => {
                    let bundle = if *tls {
                        let Some(b) = desired.tls.as_ref().or(self.tls_client.as_ref()) else {
                            return;
                        };
                        Some(b)
                    } else {
                        None
                    };
                    match stream.into_ws_client(
                        bundle,
                        host,
                        *port,
                        path_and_query,
                        &desired.headers,
                    ) {
                        Ok(s) => s,
                        Err(_) => return,
                    }
                }
                ResolvedEndpoint::Tcp {
                    host, tls: true, ..
                } => {
                    let Some(bundle) = desired.tls.as_ref().or(self.tls_client.as_ref()) else {
                        return;
                    };
                    match stream.into_tls_client(bundle, host) {
                        Ok(s) => s,
                        Err(_) => return,
                    }
                }
                ResolvedEndpoint::Unix(_) | ResolvedEndpoint::Tcp { tls: false, .. } => stream,
            },
            None => return,
        };
        let _installed =
            self.install_outbound_mesh_stream(peer_id, upgraded, ConnProvenance::Ordinary);
    }

    pub(super) fn install_outbound_mesh_stream(
        &mut self,
        peer_id: u16,
        stream: TransportStream,
        provenance: ConnProvenance,
    ) -> Option<u64> {
        let cid = self.next_conn_id;
        self.next_conn_id = self.next_conn_id.saturating_add(1);
        if self.reactor.add_read(stream.as_raw_fd(), cid).is_err() {
            return None;
        }
        let mut conn = NodeConn::with_provenance(
            cid,
            stream,
            NodeConnRole::Mesh {
                peer_id,
                handshake_done: false,
            },
            provenance,
        );
        conn.init_parity(self.my_id, peer_id);
        self.register_conn(conn);
        if provenance == ConnProvenance::Ordinary {
            self.pending_dials.insert(peer_id);
        }
        self.send_hello_mesh(cid);
        Some(cid)
    }

    pub(super) fn dial_peer(&mut self, peer_id: u16) {
        self.dial_peer_from(peer_id, 0);
    }

    fn dial_peer_from(&mut self, peer_id: u16, mut addr_idx: usize) {
        if peer_id == self.my_id
            || self.peer_to_conn.contains_key(&peer_id)
            || self.pending_dials.contains(&peer_id)
        {
            return;
        }
        let Some(target) = self.desired_peers.get(&peer_id).map(|d| d.target.clone()) else {
            return;
        };
        if !self.should_dial(peer_id, &target) {
            return;
        }
        loop {
            let attempt = match &target {
                ResolvedEndpoint::Unix(path) => start_nonblocking_connect(path),
                ResolvedEndpoint::Tcp { addrs, .. } | ResolvedEndpoint::Ws { addrs, .. } => {
                    let Some(&addr) = addrs.get(addr_idx) else {
                        return;
                    };
                    start_nonblocking_tcp_connect(addr)
                }
            };
            match attempt {
                Ok(NonBlockingConnect::Connected(stream)) => {
                    self.activate_dialed_stream(peer_id, stream);
                    return;
                }
                Ok(NonBlockingConnect::InProgress(stream)) => {
                    let cid = self.next_conn_id;
                    self.next_conn_id = self.next_conn_id.saturating_add(1);
                    if self
                        .reactor
                        .set_write(stream.as_raw_fd(), cid, true)
                        .is_err()
                    {
                        return;
                    }
                    let mut conn = NodeConn::new(
                        cid,
                        stream,
                        NodeConnRole::ConnectingMesh { peer_id, addr_idx },
                    );
                    conn.raw.write_armed = true;
                    conn.init_parity(self.my_id, peer_id);
                    self.conns.insert(cid, conn);
                    self.pending_dials.insert(peer_id);
                    return;
                }
                Ok(NonBlockingConnect::BacklogFull) => return,
                Err(_) => {
                    if target
                        .tcp_addrs()
                        .is_some_and(|addrs| addr_idx + 1 < addrs.len())
                    {
                        addr_idx += 1;
                        continue;
                    }
                    return;
                }
            }
        }
    }

    pub(super) fn finish_connecting_mesh(&mut self, cid: u64, peer_id: u16, addr_idx: usize) {
        let Some(conn) = self.conns.remove(&cid) else {
            return;
        };
        let fd = conn.raw.stream.as_raw_fd();
        drop(self.reactor.set_write(fd, cid, false));
        self.pending_dials.remove(&peer_id);

        if take_socket_error(fd).is_err() {
            let next_idx = addr_idx + 1;
            let has_next = self.desired_peers.get(&peer_id).is_some_and(|d| {
                d.target
                    .tcp_addrs()
                    .is_some_and(|addrs| next_idx < addrs.len())
            });
            if has_next {
                self.dial_peer_from(peer_id, next_idx);
            }
            self.sync_retry_timer(std::time::Instant::now());
            return;
        }
        self.activate_dialed_stream(peer_id, conn.raw.stream);
        self.sync_retry_timer(std::time::Instant::now());
    }

    pub(super) fn retry_desired_peers(&mut self) {
        let to_try: Vec<u16> = self
            .desired_peers
            .iter()
            .filter(|&(&pid, desired)| {
                self.should_dial(pid, &desired.target)
                    && !self.peer_to_conn.contains_key(&pid)
                    && !self.pending_dials.contains(&pid)
            })
            .map(|(&pid, _)| pid)
            .collect();
        for pid in to_try {
            self.dial_peer(pid);
        }
        self.sync_retry_timer(std::time::Instant::now());
    }

    fn register_accepted_stream(
        &mut self,
        stream: TransportStream,
        provenance: ConnProvenance,
    ) -> Option<u64> {
        let fd = stream.as_raw_fd();
        if stream.is_unix() {
            if peer_uid(fd).ok() != Some(self.my_uid) {
                return None;
            }
            if set_nonblocking(fd).is_err() {
                return None;
            }
            tune_socket_buffers(fd, DEFAULT_UDS_BUF_BYTES);
        }
        let cid = self.next_conn_id;
        self.next_conn_id = self.next_conn_id.saturating_add(1);
        if self.reactor.add_read(fd, cid).is_err() {
            return None;
        }
        self.register_conn(NodeConn::with_provenance(
            cid,
            stream,
            NodeConnRole::PendingAccept,
            provenance,
        ));
        Some(cid)
    }

    pub(super) fn accept_pending(&mut self) {
        loop {
            match self.listener.accept() {
                Ok(stream) => {
                    let _registered =
                        self.register_accepted_stream(stream, ConnProvenance::Ordinary);
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
    }

    pub(super) fn accept_ssh_ingress(&mut self, token: u64) {
        let Some((peer_id, generation)) = self
            .ssh_ingress
            .get_by_token(token)
            .map(|b| (b.peer_id, b.generation))
        else {
            return;
        };
        let policy_matches = self.ssh_policies.get(peer_id).is_some_and(|policy| {
            policy.generation == generation && policy.role() == SshLinkRole::Ingress
        });
        if !policy_matches {
            return;
        }

        let mut pending_candidates = self
            .conns
            .values()
            .filter(|conn| {
                conn.role == NodeConnRole::PendingAccept
                    && conn.provenance
                        == ConnProvenance::SshIngress {
                            peer_id,
                            generation,
                        }
            })
            .count();

        let now = std::time::Instant::now();
        let mut armed_ingress = false;
        for _ in 0..MAX_SSH_INGRESS_ACCEPTS_PER_TURN {
            let Some(accept_res) = self
                .ssh_ingress
                .get_by_token(token)
                .and_then(|binding| binding.listener())
                .map(std::os::unix::net::UnixListener::accept)
            else {
                break;
            };
            match accept_res {
                Ok((stream, _)) => {
                    if pending_candidates >= MAX_PENDING_SSH_INGRESS_PER_PEER {
                        drop(stream);
                        continue;
                    }
                    if let Some(cid) = self.register_accepted_stream(
                        TransportStream::Unix(stream),
                        ConnProvenance::SshIngress {
                            peer_id,
                            generation,
                        },
                    ) {
                        pending_candidates += 1;
                        self.ssh_lifecycle
                            .on_ingress_pending(cid, peer_id, generation, now);
                        armed_ingress = true;
                    }
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
        if armed_ingress {
            self.sync_ssh_lifecycle_timer();
        }
    }

    pub(super) fn read_conn(&mut self, cid: u64) {
        if self.read_conn_continuation(cid) {
            self.mark_buffered_read_ready(cid);
        }
    }

    pub(super) fn read_conn_continuation(&mut self, cid: u64) -> bool {
        let mut packets = Vec::new();
        let outcome = match self.conns.get_mut(&cid) {
            Some(conn) => conn
                .raw
                .read_packets_bounded(MAX_READ_BYTES_PER_TURN, &mut packets),
            None => return false,
        };
        for pkt in packets {
            if !self.conns.contains_key(&cid) {
                return false;
            }
            self.handle_packet(cid, pkt);
            self.drain_pending_drops();
        }
        match outcome {
            ReadOutcome::Closed if self.conns.contains_key(&cid) => {
                self.drop_conn(cid);
                false
            }
            ReadOutcome::BudgetHit => {
                self.flush_if_needed(cid);
                self.conns.contains_key(&cid)
            }
            ReadOutcome::Drained => {
                self.flush_if_needed(cid);
                false
            }
            ReadOutcome::Closed => false,
        }
    }

    pub(super) fn flush_conn(&mut self, cid: u64) {
        let Some(conn) = self.conns.get_mut(&cid) else {
            return;
        };
        let was_ready = conn.raw.stream.is_ready();
        let ok = conn.raw.flush_nonblocking(&mut self.reactor);
        let enqueue =
            ok && !was_ready && conn.raw.stream.is_ready() && conn.raw.stream.has_buffered_read();
        if !ok {
            self.drop_conn(cid);
            return;
        }
        if enqueue {
            self.mark_buffered_read_ready(cid);
        }
    }

    fn flush_if_needed(&mut self, cid: u64) {
        let needs_flush = self
            .conns
            .get(&cid)
            .is_some_and(|conn| conn.raw.needs_flush());
        if needs_flush {
            self.flush_conn(cid);
        }
    }
}
