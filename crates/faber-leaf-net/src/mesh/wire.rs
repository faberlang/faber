//! Owned zero-copy `FCH1` wire packet buffer and non-blocking transport connection
//! wrapper for mesh node links over Unix, TCP, and TLS 1.3 / mTLS.
//!
//! Each incoming frame reads its 28-byte header first and then reads its exact
//! route + payload bytes directly into one owned `Vec<u8>`, so even coalesced frames
//! never copy payload bytes in userspace from receive through in-place header mutation
//! (`conv_id`, `ttl`, `hops`) to outbound write.

use super::types::{MAX_OUTBOUND_HARD, OUTBOUND_SHRINK_TARGET, STREAM_HIGH_WATER};
use crate::channel::transport::TransportStream;
use faber_channel_wire::protocol::{
    FrameKind, HEADER_LEN, MAGIC, MAX_PAYLOAD_BYTES, MAX_ROUTE_BYTES, ProtoError, RawFrame,
    encode_raw_frame,
};
use faber_channel_wire::reactor::Reactor;
use std::collections::VecDeque;
use std::io::{self, Read, Write};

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

/// Outcome of one bounded incremental socket read pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ReadOutcome {
    /// Socket drained to `WouldBlock` within the per-turn byte budget.
    Drained,
    /// Hit the per-turn byte budget while more bytes may remain readable.
    BudgetHit,
    /// Peer closed the stream or sent an invalid frame header/route.
    Closed,
}

enum RxState {
    Header {
        buf: [u8; HEADER_LEN],
        filled: usize,
    },
    Body {
        bytes: Vec<u8>,
        filled: usize,
        kind: FrameKind,
        route_end: usize,
    },
}

/// Non-blocking [`TransportStream`] with exact-frame zero-copy reading and shrinking outbound queue.
pub(super) struct MeshConn {
    pub id: u64,
    pub stream: TransportStream,
    rx: RxState,
    active_write: Vec<u8>,
    active_head: usize,
    outbound: VecDeque<Vec<u8>>,
    queued_bytes: usize,
    pub write_armed: bool,
    pub closing: bool,
}

impl MeshConn {
    pub(super) fn new(id: u64, stream: TransportStream) -> Self {
        Self {
            id,
            stream,
            rx: RxState::Header {
                buf: [0u8; HEADER_LEN],
                filled: 0,
            },
            active_write: Vec::new(),
            active_head: 0,
            outbound: VecDeque::new(),
            queued_bytes: 0,
            write_armed: false,
            closing: false,
        }
    }

    /// Read up to `max_bytes` directly from `self.stream` into independently owned
    /// [`WirePacket`] buffers without coalescing copies.
    pub(super) fn read_packets_bounded(
        &mut self,
        max_bytes: usize,
        out: &mut Vec<WirePacket>,
    ) -> ReadOutcome {
        let mut bytes_read = 0usize;
        while bytes_read < max_bytes {
            let budget = max_bytes - bytes_read;
            match &mut self.rx {
                RxState::Header { buf, filled } => {
                    let want = (HEADER_LEN - *filled).min(budget);
                    match read_nonblocking(&mut self.stream, &mut buf[*filled..*filled + want]) {
                        Ok(Some(0)) | Err(()) => return ReadOutcome::Closed,
                        Ok(None) => return ReadOutcome::Drained,
                        Ok(Some(n)) => {
                            *filled += n;
                            bytes_read = bytes_read.saturating_add(n);
                        }
                    }
                    if *filled < HEADER_LEN {
                        continue;
                    }
                    let hdr = *buf;
                    let Ok((kind, route_end, total)) = parse_header(&hdr) else {
                        return ReadOutcome::Closed;
                    };
                    let mut bytes = vec![0u8; total];
                    bytes[..HEADER_LEN].copy_from_slice(&hdr);
                    if total == HEADER_LEN {
                        self.rx = RxState::Header {
                            buf: [0u8; HEADER_LEN],
                            filled: 0,
                        };
                        out.push(WirePacket {
                            bytes,
                            kind,
                            route_end,
                        });
                    } else {
                        self.rx = RxState::Body {
                            bytes,
                            filled: HEADER_LEN,
                            kind,
                            route_end,
                        };
                    }
                }
                RxState::Body {
                    bytes,
                    filled,
                    kind,
                    route_end,
                } => {
                    let rem = bytes.len() - *filled;
                    let want = rem.min(budget);
                    match read_nonblocking(&mut self.stream, &mut bytes[*filled..*filled + want]) {
                        Ok(Some(0)) | Err(()) => return ReadOutcome::Closed,
                        Ok(None) => return ReadOutcome::Drained,
                        Ok(Some(n)) => {
                            *filled += n;
                            bytes_read = bytes_read.saturating_add(n);
                        }
                    }
                    if *filled < bytes.len() {
                        continue;
                    }
                    let finished_kind = *kind;
                    let finished_route_end = *route_end;
                    let finished_bytes = std::mem::take(bytes);
                    self.rx = RxState::Header {
                        buf: [0u8; HEADER_LEN],
                        filled: 0,
                    };
                    if let Some(route_slice) = finished_bytes.get(HEADER_LEN..finished_route_end)
                        && std::str::from_utf8(route_slice).is_err()
                    {
                        return ReadOutcome::Closed;
                    }
                    out.push(WirePacket {
                        bytes: finished_bytes,
                        kind: finished_kind,
                        route_end: finished_route_end,
                    });
                }
            }
        }
        ReadOutcome::BudgetHit
    }

    pub(super) fn pending_bytes(&self) -> usize {
        self.active_write
            .len()
            .saturating_sub(self.active_head)
            .saturating_add(self.queued_bytes)
    }

    pub(super) fn needs_flush(&self) -> bool {
        self.stream.wants_write() || (self.pending_bytes() > 0 && self.stream.is_ready())
    }

    pub(super) fn can_accept_stream_chunk(&self) -> bool {
        !self.closing && self.pending_bytes() < STREAM_HIGH_WATER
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
    pub(super) fn queued_packet_ptrs(&self) -> Vec<*const u8> {
        self.outbound.iter().map(Vec::as_ptr).collect()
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
        if self.stream.drive_write().is_err() {
            self.closing = true;
            return false;
        }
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
        let pending = self.pending_bytes();
        if pending == 0 {
            self.active_write.clear();
            self.active_head = 0;
            if self.active_write.capacity() > OUTBOUND_SHRINK_TARGET {
                self.active_write.shrink_to(OUTBOUND_SHRINK_TARGET);
            }
            if self.outbound.capacity() > 256 {
                self.outbound.shrink_to(64);
            }
        }
        let want_write = self.stream.should_arm_write(pending > 0);
        if !want_write && self.write_armed {
            drop(reactor.set_write(self.stream.as_raw_fd(), self.id, false));
            self.write_armed = false;
        } else if want_write && !self.write_armed {
            drop(reactor.set_write(self.stream.as_raw_fd(), self.id, true));
            self.write_armed = true;
        }
        true
    }
}

fn read_nonblocking(stream: &mut TransportStream, dst: &mut [u8]) -> Result<Option<usize>, ()> {
    loop {
        match stream.read(dst) {
            Ok(n) => return Ok(Some(n)),
            Err(err) if err.kind() == io::ErrorKind::WouldBlock => return Ok(None),
            Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
            Err(_) => return Err(()),
        }
    }
}

fn parse_header(hdr: &[u8; HEADER_LEN]) -> Result<(FrameKind, usize, usize), ProtoError> {
    let magic: [u8; 4] = hdr
        .get(0..4)
        .and_then(|s| s.try_into().ok())
        .unwrap_or([0; 4]);
    if magic != MAGIC {
        return Err(ProtoError::BadMagic(magic));
    }
    let kind = FrameKind::from_u8(hdr[4])?;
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
    Ok((kind, route_end, total))
}
