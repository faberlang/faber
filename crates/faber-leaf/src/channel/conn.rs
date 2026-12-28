//! Non-blocking buffered Unix socket connection wrapper and flow-control queue
//! shared by client and server endpoints in `faber:channel`.

use faber_channel_wire::protocol::{
    DECODER_SHRINK_THRESHOLD, FrameDecoder, RawFrame, Value, encode_raw_frame,
};
use faber_channel_wire::reactor::Reactor;
use std::collections::VecDeque;
use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::os::unix::net::UnixStream;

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

/// Non-blocking `UnixStream` paired with an incremental `FCH1` decoder and shrinking outbound buffer.
pub(super) struct WireConn {
    pub token: u64,
    pub stream: UnixStream,
    pub decoder: FrameDecoder,
    outbound: Vec<u8>,
    out_head: usize,
    write_armed: bool,
    pub closing: bool,
}

impl WireConn {
    pub(super) fn new(token: u64, stream: UnixStream) -> Self {
        Self {
            token,
            stream,
            decoder: FrameDecoder::default(),
            outbound: Vec::new(),
            out_head: 0,
            write_armed: false,
            closing: false,
        }
    }

    pub(super) fn pending_bytes(&self) -> usize {
        self.outbound.len().saturating_sub(self.out_head)
    }

    pub(super) fn can_accept_stream_chunk(&self) -> bool {
        !self.closing && self.pending_bytes() < STREAM_HIGH_WATER
    }

    /// Enqueue a high-priority control/RPC/terminal frame (up to [`MAX_OUTBOUND_HARD`]).
    pub(super) fn queue_control_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        if self.closing || self.pending_bytes() > MAX_OUTBOUND_HARD {
            self.closing = true;
            return false;
        }
        if encode_raw_frame(frame, &mut self.outbound).is_err() {
            self.closing = true;
            return false;
        }
        self.flush_nonblocking(reactor)
    }

    /// Enqueue a sheddable stream item frame; returns `false` without dropping the connection
    /// when the outbound buffer is above [`STREAM_HIGH_WATER`].
    pub(super) fn queue_stream_frame(&mut self, frame: &RawFrame, reactor: &mut Reactor) -> bool {
        if !self.can_accept_stream_chunk() {
            return false;
        }
        if encode_raw_frame(frame, &mut self.outbound).is_err() {
            self.closing = true;
            return false;
        }
        self.flush_nonblocking(reactor)
    }

    /// Drain as many queued outbound bytes as the kernel accepts without blocking.
    pub(super) fn flush_nonblocking(&mut self, reactor: &mut Reactor) -> bool {
        while self.out_head < self.outbound.len() {
            match self.stream.write(&self.outbound[self.out_head..]) {
                Ok(0) => {
                    self.closing = true;
                    return false;
                }
                Ok(n) => self.out_head += n,
                Err(err) if err.kind() == io::ErrorKind::WouldBlock => break,
                Err(err) if err.kind() == io::ErrorKind::Interrupted => {}
                Err(_) => {
                    self.closing = true;
                    return false;
                }
            }
        }
        if self.out_head == self.outbound.len() {
            self.outbound.clear();
            self.out_head = 0;
            if self.outbound.capacity() > STREAM_HIGH_WATER / 2 {
                self.outbound.shrink_to(OUTBOUND_SHRINK_TARGET);
            }
            if self.write_armed {
                drop(reactor.set_write(self.stream.as_raw_fd(), self.token, false));
                self.write_armed = false;
            }
        } else {
            if self.out_head >= OUTBOUND_SHRINK_TARGET {
                self.outbound.drain(..self.out_head);
                self.out_head = 0;
            }
            if !self.write_armed {
                drop(reactor.set_write(self.stream.as_raw_fd(), self.token, true));
                self.write_armed = true;
            }
        }
        true
    }
}

/// Event item paired with optional stream credit accounting for client `WindowUpdate` feedback.
pub(super) struct QueuedEvent {
    pub value: Value,
    pub credit_stream_id: Option<(i64, u32)>,
}

/// Condvar-backed event inbox shared between the reactor thread and callers.
#[derive(Default)]
pub(super) struct EventInbox {
    items: VecDeque<QueuedEvent>,
}

impl EventInbox {
    pub(super) fn push(&mut self, value: Value, credit_stream_id: Option<(i64, u32)>) {
        self.items.push_back(QueuedEvent {
            value,
            credit_stream_id,
        });
    }

    pub(super) fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    pub(super) fn clear(&mut self) {
        self.items.clear();
    }

    /// Pop up to `max_batch` events and return `(events, credit_grants)`.
    pub(super) fn pop_batch(&mut self, max_batch: usize) -> (Vec<Value>, Vec<(i64, u32)>) {
        let take = max_batch.max(1).min(self.items.len());
        let mut out = Vec::with_capacity(take);
        let mut credits = Vec::new();
        for _ in 0..take {
            if let Some(ev) = self.items.pop_front() {
                out.push(ev.value);
                if let Some(credit) = ev.credit_stream_id {
                    credits.push(credit);
                }
            }
        }
        if self.items.is_empty() && self.items.capacity() > 4096 {
            self.items.shrink_to(1024);
        }
        (out, credits)
    }
}
