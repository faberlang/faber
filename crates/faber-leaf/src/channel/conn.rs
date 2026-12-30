//! Non-blocking priority-queued stream connection wrapper shared by client and
//! server endpoints in `faber:channel` over Unix, TCP, and TLS 1.3 / mTLS.

pub(crate) use super::transport::{
    NonBlockingConnect, TransportStream, is_unix_socket, start_nonblocking_connect,
    take_socket_error,
};
use faber_channel_wire::protocol::{
    DECODER_SHRINK_THRESHOLD, FrameDecoder, RawFrame, encode_raw_frame,
};
use faber_channel_wire::reactor::Reactor;
use std::collections::VecDeque;
use std::io::{self, Write};

/// High-water outbound byte threshold for sheddable stream chunks (1 MiB).
pub(super) const STREAM_HIGH_WATER: usize = 1024 * 1024;
/// Hard outbound ceiling beyond which a wedged peer connection is dropped (16 MiB).
pub(super) const MAX_OUTBOUND_HARD: usize = 16 * 1024 * 1024;
/// Outbound buffer capacity ceiling retained after draining (64 KiB).
pub(super) const OUTBOUND_SHRINK_TARGET: usize = DECODER_SHRINK_THRESHOLD;
/// Initial per-stream receive credit window granted to a sender (1 MiB).
pub(super) const INITIAL_STREAM_WINDOW: u32 = 1024 * 1024;
/// Consumed-byte threshold triggering a `WindowUpdate` credit grant (256 KiB).
pub(super) const WINDOW_UPDATE_THRESHOLD: u32 = 256 * 1024;

/// Non-blocking [`TransportStream`] with incremental `FCH1` decoding and strict priority framing:
/// control frames queued behind backpressured stream data always overtake unsent data frames.
pub(super) struct WireConn {
    pub token: u64,
    pub stream: TransportStream,
    pub decoder: FrameDecoder,
    active_write: Vec<u8>,
    active_head: usize,
    ctrl_queue: VecDeque<Vec<u8>>,
    ctrl_bytes: usize,
    data_queue: VecDeque<(u32, Vec<u8>)>,
    data_bytes: usize,
    write_armed: bool,
    pub closing: bool,
}

impl WireConn {
    pub(super) fn new(token: u64, stream: TransportStream) -> Self {
        Self {
            token,
            stream,
            decoder: FrameDecoder::default(),
            active_write: Vec::new(),
            active_head: 0,
            ctrl_queue: VecDeque::new(),
            ctrl_bytes: 0,
            data_queue: VecDeque::new(),
            data_bytes: 0,
            write_armed: false,
            closing: false,
        }
    }

    pub(super) fn pending_bytes(&self) -> usize {
        self.active_write
            .len()
            .saturating_sub(self.active_head)
            .saturating_add(self.ctrl_bytes)
            .saturating_add(self.data_bytes)
    }

    pub(super) fn needs_flush(&self) -> bool {
        self.stream.wants_write() || (self.pending_bytes() > 0 && self.stream.is_ready())
    }

    pub(super) fn can_accept_stream_chunk(&self) -> bool {
        !self.closing && self.pending_bytes() < STREAM_HIGH_WATER
    }

    /// Enqueue a high-priority control/RPC/terminal frame ahead of any unsent stream frames.
    pub(super) fn queue_control_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        if self.closing || self.pending_bytes() > MAX_OUTBOUND_HARD {
            self.closing = true;
            return false;
        }
        let mut encoded = Vec::with_capacity(64 + frame.route.len() + frame.payload.len());
        if encode_raw_frame(frame, &mut encoded).is_err() {
            self.closing = true;
            return false;
        }
        self.ctrl_bytes = self.ctrl_bytes.saturating_add(encoded.len());
        self.ctrl_queue.push_back(encoded);
        self.flush_nonblocking(reactor)
    }

    /// Enqueue a stream-ordered control/terminal frame (such as `Done` or a `lagged` notice)
    /// that must preserve FIFO order behind any already-queued stream `Item` frames on the
    /// same `conv_id`, while still jumping ahead of unrelated streams when none are queued.
    pub(super) fn queue_ordered_control_frame(
        &mut self,
        conv_id: u32,
        frame: &RawFrame,
        reactor: &mut Reactor,
    ) -> bool {
        if self.closing || self.pending_bytes() > MAX_OUTBOUND_HARD {
            self.closing = true;
            return false;
        }
        let mut encoded = Vec::with_capacity(64 + frame.route.len() + frame.payload.len());
        if encode_raw_frame(frame, &mut encoded).is_err() {
            self.closing = true;
            return false;
        }
        if self.data_queue.iter().any(|(cid, _)| *cid == conv_id) {
            self.data_bytes = self.data_bytes.saturating_add(encoded.len());
            self.data_queue.push_back((conv_id, encoded));
        } else {
            self.ctrl_bytes = self.ctrl_bytes.saturating_add(encoded.len());
            self.ctrl_queue.push_back(encoded);
        }
        self.flush_nonblocking(reactor)
    }

    /// Enqueue a sheddable stream item frame; returns `false` without dropping the connection
    /// when the outbound buffer is above [`STREAM_HIGH_WATER`].
    pub(super) fn queue_stream_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        if !self.can_accept_stream_chunk() {
            return false;
        }
        let mut encoded = Vec::with_capacity(64 + frame.route.len() + frame.payload.len());
        if encode_raw_frame(frame, &mut encoded).is_err() {
            self.closing = true;
            return false;
        }
        self.data_bytes = self.data_bytes.saturating_add(encoded.len());
        self.data_queue.push_back((frame.conv_id, encoded));
        self.flush_nonblocking(reactor)
    }

    fn promote_next_frame(&mut self) -> bool {
        if self.active_head < self.active_write.len() {
            return true;
        }
        self.active_write.clear();
        self.active_head = 0;
        if let Some(next) = self.ctrl_queue.pop_front() {
            self.ctrl_bytes = self.ctrl_bytes.saturating_sub(next.len());
            self.active_write = next;
            return true;
        }
        if let Some((_, next)) = self.data_queue.pop_front() {
            self.data_bytes = self.data_bytes.saturating_sub(next.len());
            self.active_write = next;
            return true;
        }
        false
    }

    /// Drain as many queued outbound bytes as the kernel accepts without blocking.
    /// Control frames always drain ahead of unsent data frames once the current in-flight
    /// frame completes.
    pub(super) fn flush_nonblocking(&mut self, reactor: &mut Reactor) -> bool {
        if self.stream.drive_write().is_err() {
            self.closing = true;
            return false;
        }
        while self.promote_next_frame() {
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
            if self.active_write.capacity() > STREAM_HIGH_WATER / 2 {
                self.active_write.shrink_to(OUTBOUND_SHRINK_TARGET);
            }
            if self.ctrl_queue.capacity() > 256 {
                self.ctrl_queue.shrink_to(64);
            }
            if self.data_queue.capacity() > 256 {
                self.data_queue.shrink_to(64);
            }
        }
        let want_write = self.stream.should_arm_write(pending > 0);
        if !want_write && self.write_armed {
            drop(reactor.set_write(self.stream.as_raw_fd(), self.token, false));
            self.write_armed = false;
        } else if want_write && !self.write_armed {
            drop(reactor.set_write(self.stream.as_raw_fd(), self.token, true));
            self.write_armed = true;
        }
        true
    }
}
