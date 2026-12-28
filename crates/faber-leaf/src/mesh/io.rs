//! Non-blocking peer dialing (Unix, TCP, TLS 1.3 / mTLS), listener accept with
//! peer-UID enforcement on Unix sockets, and bounded incremental socket reads for `NodeState`.

use super::node::NodeState;
use super::types::{MAX_READ_BYTES_PER_TURN, NodeConn, NodeConnRole};
use super::wire::ReadOutcome;
use crate::channel::conn::{NonBlockingConnect, start_nonblocking_connect, take_socket_error};
use crate::channel::transport::{ResolvedEndpoint, TransportStream, start_nonblocking_tcp_connect};
use faber_channel_wire::sys::{
    DEFAULT_UDS_BUF_BYTES, peer_uid, set_nonblocking, tune_socket_buffers,
};
use std::io;

impl NodeState {
    fn activate_dialed_stream(&mut self, peer_id: u16, stream: TransportStream) {
        let upgraded = match self.desired_peers.get(&peer_id) {
            Some(desired) => match &desired.target {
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
        let cid = self.next_conn_id;
        self.next_conn_id = self.next_conn_id.saturating_add(1);
        if self.reactor.add_read(upgraded.as_raw_fd(), cid).is_err() {
            return;
        }
        let mut conn = NodeConn::new(
            cid,
            upgraded,
            NodeConnRole::Mesh {
                peer_id,
                handshake_done: false,
            },
        );
        conn.init_parity(self.my_id, peer_id);
        self.conns.insert(cid, conn);
        self.pending_dials.insert(peer_id);
        self.send_hello_mesh(cid);
    }

    pub(super) fn dial_peer(&mut self, peer_id: u16) {
        self.dial_peer_from(peer_id, 0);
    }

    fn dial_peer_from(&mut self, peer_id: u16, mut addr_idx: usize) {
        if peer_id == self.my_id
            || self.my_id >= peer_id
            || self.peer_to_conn.contains_key(&peer_id)
            || self.pending_dials.contains(&peer_id)
        {
            return;
        }
        let Some(target) = self.desired_peers.get(&peer_id).map(|d| d.target.clone()) else {
            return;
        };
        loop {
            let attempt = match &target {
                ResolvedEndpoint::Unix(path) => start_nonblocking_connect(path),
                ResolvedEndpoint::Tcp { addrs, .. } => {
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
                    if let ResolvedEndpoint::Tcp { addrs, .. } = &target
                        && addr_idx + 1 < addrs.len()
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
                matches!(&d.target, ResolvedEndpoint::Tcp { addrs, .. } if next_idx < addrs.len())
            });
            if has_next {
                self.dial_peer_from(peer_id, next_idx);
            }
            return;
        }
        self.activate_dialed_stream(peer_id, conn.raw.stream);
    }

    pub(super) fn retry_desired_peers(&mut self) {
        let to_try: Vec<u16> = self
            .desired_peers
            .keys()
            .copied()
            .filter(|&pid| {
                self.my_id < pid
                    && !self.peer_to_conn.contains_key(&pid)
                    && !self.pending_dials.contains(&pid)
            })
            .collect();
        for pid in to_try {
            self.dial_peer(pid);
        }
    }

    pub(super) fn accept_pending(&mut self) {
        loop {
            match self.listener.accept() {
                Ok(stream) => {
                    let fd = stream.as_raw_fd();
                    if stream.is_unix() {
                        if peer_uid(fd).ok() != Some(self.my_uid) {
                            continue;
                        }
                        if set_nonblocking(fd).is_err() {
                            continue;
                        }
                        tune_socket_buffers(fd, DEFAULT_UDS_BUF_BYTES);
                    }
                    let cid = self.next_conn_id;
                    self.next_conn_id = self.next_conn_id.saturating_add(1);
                    if self.reactor.add_read(fd, cid).is_err() {
                        continue;
                    }
                    self.conns
                        .insert(cid, NodeConn::new(cid, stream, NodeConnRole::PendingAccept));
                }
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => break,
            }
        }
    }

    pub(super) fn read_conn(&mut self, cid: u64) {
        let mut packets = Vec::new();
        let outcome = match self.conns.get_mut(&cid) {
            Some(conn) => conn
                .raw
                .read_packets_bounded(MAX_READ_BYTES_PER_TURN, &mut packets),
            None => return,
        };
        for pkt in packets {
            if !self.conns.contains_key(&cid) {
                return;
            }
            self.handle_packet(cid, pkt);
            self.drain_pending_drops();
        }
        match outcome {
            ReadOutcome::Closed if self.conns.contains_key(&cid) => self.drop_conn(cid),
            ReadOutcome::BudgetHit => {
                self.more_reads_pending = true;
                self.flush_if_needed(cid);
            }
            ReadOutcome::Drained => self.flush_if_needed(cid),
            ReadOutcome::Closed => {}
        }
    }

    fn flush_if_needed(&mut self, cid: u64) {
        let needs_flush = self
            .conns
            .get(&cid)
            .is_some_and(|conn| conn.raw.needs_flush());
        if needs_flush
            && let Some(conn) = self.conns.get_mut(&cid)
            && !conn.raw.flush_nonblocking(&mut self.reactor)
        {
            self.drop_conn(cid);
        }
    }
}
