//! Owned zero-copy `FCH1` wire packet buffer and non-blocking socket connection
//! wrapper shared by mesh node links and the persistent admin client.

use super::types::{MAX_OUTBOUND_HARD, OUTBOUND_SHRINK_TARGET};
use faber_channel_wire::protocol::{
    FrameKind, HEADER_LEN, MAGIC, MAX_PAYLOAD_BYTES, MAX_ROUTE_BYTES, ProtoError, RawFrame,
    encode_raw_frame,
};
use faber_channel_wire::reactor::Reactor;
use std::collections::VecDeque;
use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;

/// Owned raw `FCH1` wire frame buffer allowing in-place header mutation (`conv_id`, `ttl`, `hops`)
/// without copying, decoding, or re-encoding payload bytes on transit hops.
#[derive(Debug)]
pub(super) struct WirePacket {
    bytes: Vec<u8>,
    kind: FrameKind,
    route_end: usize,
}

impl WirePacket {
    pub(super) fn from_raw_frame(frame: &RawFrame) -> Result<Self, ProtoError> {
        let mut bytes = Vec::with_capacity(HEADER_LEN + frame.route.len() + frame.payload.len());
        encode_raw_frame(frame, &mut bytes)?;
        let route_end = HEADER_LEN + frame.route.len();
        Ok(Self {
            bytes,
            kind: frame.kind,
            route_end,
        })
    }

    pub(super) const fn kind(&self) -> FrameKind {
        self.kind
    }

    pub(super) fn flags(&self) -> u8 {
        self.bytes.get(5).copied().unwrap_or(0)
    }

    pub(super) fn ttl(&self) -> u8 {
        self.bytes.get(6).copied().unwrap_or(0)
    }

    pub(super) fn hops(&self) -> u8 {
        self.bytes.get(7).copied().unwrap_or(0)
    }

    pub(super) fn conv_id(&self) -> u32 {
        read_u32_at(&self.bytes, 8)
    }

    pub(super) fn seq(&self) -> u32 {
        read_u32_at(&self.bytes, 12)
    }

    pub(super) fn route(&self) -> &str {
        self.bytes
            .get(HEADER_LEN..self.route_end)
            .and_then(|s| std::str::from_utf8(s).ok())
            .unwrap_or("")
    }

    pub(super) fn payload(&self) -> &[u8] {
        self.bytes.get(self.route_end..).unwrap_or(&[])
    }

    /// Mutate `conv_id` in-place inside the existing 28-byte wire header.
    pub(super) fn set_conv_id(&mut self, conv_id: u32) {
        if let Some(slot) = self.bytes.get_mut(8..12) {
            slot.copy_from_slice(&conv_id.to_le_bytes());
        }
    }

    /// Mutate `ttl` in-place inside the existing 28-byte wire header.
    pub(super) fn set_ttl(&mut self, ttl: u8) {
        if let Some(slot) = self.bytes.get_mut(6) {
            *slot = ttl;
        }
    }

    /// Mutate `hops` in-place inside the existing 28-byte wire header.
    pub(super) fn set_hops(&mut self, hops: u8) {
        if let Some(slot) = self.bytes.get_mut(7) {
            *slot = hops;
        }
    }

    /// Transfer ownership of the exact wire bytes into an outbound queue with zero copying.
    pub(super) fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    #[cfg(test)]
    pub(super) fn buffer_ptr(&self) -> *const u8 {
        self.bytes.as_ptr()
    }
}

fn read_u32_at(bytes: &[u8], offset: usize) -> u32 {
    bytes
        .get(offset..offset + 4)
        .and_then(|s| s.try_into().ok())
        .map_or(0, u32::from_le_bytes)
}

/// Non-blocking `UnixStream` with zero-copy packet framing and shrinking outbound queue.
pub(super) struct MeshConn {
    pub id: u64,
    pub stream: UnixStream,
    rx_buf: Vec<u8>,
    rx_head: usize,
    active_write: Vec<u8>,
    active_head: usize,
    outbound: VecDeque<Vec<u8>>,
    queued_bytes: usize,
    pub write_armed: bool,
    pub closing: bool,
}

impl MeshConn {
    pub(super) fn new(id: u64, stream: UnixStream) -> Self {
        Self {
            id,
            stream,
            rx_buf: Vec::new(),
            rx_head: 0,
            active_write: Vec::new(),
            active_head: 0,
            outbound: VecDeque::new(),
            queued_bytes: 0,
            write_armed: false,
            closing: false,
        }
    }

    pub(super) fn push_rx(&mut self, chunk: &[u8]) {
        self.rx_buf.extend_from_slice(chunk);
    }

    /// Extract the next complete [`WirePacket`] from the receive buffer.
    /// When the buffer holds exactly one frame at offset 0, takes ownership via `mem::take`.
    pub(super) fn next_packet(&mut self) -> Result<Option<WirePacket>, ProtoError> {
        let avail = self.rx_buf.len().saturating_sub(self.rx_head);
        if avail < HEADER_LEN {
            return Ok(None);
        }
        let Some(hdr) = self.rx_buf.get(self.rx_head..self.rx_head + HEADER_LEN) else {
            return Ok(None);
        };
        let magic: [u8; 4] = hdr
            .get(0..4)
            .and_then(|s| s.try_into().ok())
            .unwrap_or([0; 4]);
        if magic != MAGIC {
            return Err(ProtoError::BadMagic(magic));
        }
        let kind = FrameKind::from_u8(hdr.get(4).copied().unwrap_or(0))?;
        let route_len = usize::try_from(read_u32_at(hdr, 20)).unwrap_or(usize::MAX);
        let payload_len = usize::try_from(read_u32_at(hdr, 24)).unwrap_or(usize::MAX);
        if route_len > MAX_ROUTE_BYTES {
            return Err(ProtoError::RouteTooLong(route_len));
        }
        if payload_len > MAX_PAYLOAD_BYTES {
            return Err(ProtoError::PayloadTooLong(payload_len));
        }
        let route_end = HEADER_LEN
            .checked_add(route_len)
            .ok_or(ProtoError::RouteTooLong(route_len))?;
        let total = route_end
            .checked_add(payload_len)
            .ok_or(ProtoError::PayloadTooLong(payload_len))?;
        if avail < total {
            return Ok(None);
        }
        if let Some(route_slice) = self
            .rx_buf
            .get(self.rx_head + HEADER_LEN..self.rx_head + route_end)
            && std::str::from_utf8(route_slice).is_err()
        {
            return Err(ProtoError::InvalidUtf8);
        }

        let bytes = if self.rx_head == 0 && self.rx_buf.len() == total {
            std::mem::take(&mut self.rx_buf)
        } else {
            let start = self.rx_head;
            let out = self
                .rx_buf
                .get(start..start + total)
                .map_or_else(Vec::new, <[u8]>::to_vec);
            self.rx_head = start + total;
            if self.rx_head == self.rx_buf.len() {
                self.rx_buf.clear();
                self.rx_head = 0;
                if self.rx_buf.capacity() > OUTBOUND_SHRINK_TARGET {
                    self.rx_buf.shrink_to(OUTBOUND_SHRINK_TARGET);
                }
            } else if self.rx_head >= OUTBOUND_SHRINK_TARGET {
                self.rx_buf.drain(..self.rx_head);
                self.rx_head = 0;
            }
            out
        };
        Ok(Some(WirePacket {
            bytes,
            kind,
            route_end,
        }))
    }

    pub(super) fn pending_bytes(&self) -> usize {
        self.active_write
            .len()
            .saturating_sub(self.active_head)
            .saturating_add(self.queued_bytes)
    }

    /// Queue already-framed wire bytes without copying or re-encoding payload bytes.
    pub(super) fn queue_packet(&mut self, bytes: Vec<u8>, reactor: &mut Reactor) -> bool {
        if self.closing || self.pending_bytes() > MAX_OUTBOUND_HARD {
            self.closing = true;
            return false;
        }
        self.queued_bytes = self.queued_bytes.saturating_add(bytes.len());
        self.outbound.push_back(bytes);
        self.flush_nonblocking(reactor)
    }

    pub(super) fn queue_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        let Ok(pkt) = WirePacket::from_raw_frame(frame) else {
            self.closing = true;
            return false;
        };
        self.queue_packet(pkt.into_bytes(), reactor)
    }

    #[cfg(test)]
    pub(super) fn peek_back_packet_ptr(&self) -> Option<*const u8> {
        self.outbound.back().map(Vec::as_ptr)
    }

    fn promote_next_packet(&mut self) -> bool {
        if self.active_head < self.active_write.len() {
            return true;
        }
        self.active_write.clear();
        self.active_head = 0;
        if let Some(next) = self.outbound.pop_front() {
            self.queued_bytes = self.queued_bytes.saturating_sub(next.len());
            self.active_write = next;
            return true;
        }
        false
    }

    pub(super) fn flush_nonblocking(&mut self, reactor: &mut Reactor) -> bool {
        while self.promote_next_packet() {
            match self.stream.write(&self.active_write[self.active_head..]) {
                Ok(0) => {
                    self.closing = true;
                    return false;
                }
                Ok(n) => self.active_head += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    self.closing = true;
                    return false;
                }
            }
        }
        if self.pending_bytes() == 0 {
            self.active_write.clear();
            self.active_head = 0;
            if self.active_write.capacity() > OUTBOUND_SHRINK_TARGET {
                self.active_write.shrink_to(OUTBOUND_SHRINK_TARGET);
            }
            if self.outbound.capacity() > 256 {
                self.outbound.shrink_to(64);
            }
            if self.write_armed {
                drop(reactor.set_write(self.stream.as_raw_fd(), self.id, false));
                self.write_armed = false;
            }
        } else if !self.write_armed {
            drop(reactor.set_write(self.stream.as_raw_fd(), self.id, true));
            self.write_armed = true;
        }
        true
    }
}
