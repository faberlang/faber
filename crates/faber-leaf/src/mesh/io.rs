//! Non-blocking peer dialing, listener accept with peer-UID enforcement,
//! and bounded incremental socket reads for `NodeState`.

use super::node::NodeState;
use super::types::{MAX_READ_BYTES_PER_TURN, NodeConn, NodeConnRole};
use crate::channel::conn::{NonBlockingConnect, start_nonblocking_connect, take_socket_error};
use faber_channel_wire::sys::{
    DEFAULT_UDS_BUF_BYTES, peer_uid, set_nonblocking, tune_socket_buffers,
};
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;

impl NodeState {
    pub(super) fn dial_peer(&mut self, peer_id: u16, sock_path: &str) {
        if peer_id == self.my_id
            || self.my_id >= peer_id
            || self.peer_to_conn.contains_key(&peer_id)
            || self.pending_dials.contains(&peer_id)
        {
            return;
        }
        match start_nonblocking_connect(sock_path) {
            Ok(NonBlockingConnect::Connected(stream)) => {
                let cid = self.next_conn_id;
                self.next_conn_id = self.next_conn_id.saturating_add(1);
                if self.reactor.add_read(stream.as_raw_fd(), cid).is_err() {
                    return;
                }
                let mut conn = NodeConn::new(
                    cid,
                    stream,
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
                let mut conn = NodeConn::new(cid, stream, NodeConnRole::ConnectingMesh { peer_id });
                conn.raw.write_armed = true;
                conn.init_parity(self.my_id, peer_id);
                self.conns.insert(cid, conn);
                self.pending_dials.insert(peer_id);
            }
            Ok(NonBlockingConnect::BacklogFull) | Err(_) => {}
        }
    }

    pub(super) fn finish_connecting_mesh(&mut self, cid: u64, peer_id: u16) {
        let fd = match self.conns.get(&cid) {
            Some(c) => c.raw.stream.as_raw_fd(),
            None => return,
        };
        drop(self.reactor.set_write(fd, cid, false));
        if let Some(c) = self.conns.get_mut(&cid) {
            c.raw.write_armed = false;
        }
        if take_socket_error(fd).is_err() || self.reactor.add_read(fd, cid).is_err() {
            self.drop_conn(cid);
            return;
        }
        if let Some(c) = self.conns.get_mut(&cid) {
            c.role = NodeConnRole::Mesh {
                peer_id,
                handshake_done: false,
            };
        }
        self.send_hello_mesh(cid);
    }

    pub(super) fn retry_desired_peers(&mut self) {
        let to_try: Vec<(u16, String)> = self
            .desired_peers
            .iter()
            .filter(|&(&pid, _)| {
                self.my_id < pid
                    && !self.peer_to_conn.contains_key(&pid)
                    && !self.pending_dials.contains(&pid)
            })
            .map(|(&pid, s)| (pid, s.clone()))
            .collect();
        for (pid, sock) in to_try {
            self.dial_peer(pid, &sock);
        }
    }

    pub(super) fn accept_pending(&mut self) {
        loop {
            match self.listener.accept() {
                Ok((stream, _)) => {
                    let fd = stream.as_raw_fd();
                    if peer_uid(fd).ok() != Some(self.my_uid) {
                        continue;
                    }
                    if set_nonblocking(fd).is_err() {
                        continue;
                    }
                    tune_socket_buffers(fd, DEFAULT_UDS_BUF_BYTES);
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
        let mut bytes_read = 0usize;
        let mut should_drop = false;
        let mut frames = Vec::new();

        while bytes_read < MAX_READ_BYTES_PER_TURN {
            let mut hit_would_block = false;
            {
                let Some(conn) = self.conns.get_mut(&cid) else {
                    return;
                };
                loop {
                    match conn.raw.stream.read(&mut self.read_scratch) {
                        Ok(0) => {
                            should_drop = true;
                            break;
                        }
                        Ok(n) => {
                            conn.raw.decoder.push(&self.read_scratch[..n]);
                            bytes_read = bytes_read.saturating_add(n);
                            break;
                        }
                        Err(err) if err.kind() == io::ErrorKind::WouldBlock => {
                            hit_would_block = true;
                            break;
                        }
                        Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                        Err(_) => {
                            should_drop = true;
                            break;
                        }
                    }
                }
                while !should_drop {
                    match conn.raw.decoder.next_frame() {
                        Ok(Some(f)) => frames.push(f),
                        Ok(None) => break,
                        Err(_) => {
                            should_drop = true;
                            break;
                        }
                    }
                }
            }
            for frame in frames.drain(..) {
                if !self.conns.contains_key(&cid) {
                    return;
                }
                self.handle_frame(cid, frame);
                self.drain_pending_drops();
            }
            if should_drop || hit_would_block {
                break;
            }
        }
        if should_drop && self.conns.contains_key(&cid) {
            self.drop_conn(cid);
        } else if bytes_read >= MAX_READ_BYTES_PER_TURN {
            self.more_reads_pending = true;
        }
    }
}
