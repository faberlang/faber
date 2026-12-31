//! Synchronous single-threaded `FCH1` Unix-socket mesh client for the resident compile worker.
//!
//! WHY: `faber_leaf::mesh` spawns a background reactor thread, which would violate the
//! `is_single_threaded() == true` invariant required before `praefixum_isolate` calls `fork()`.
//! Speaking `FCH1` directly over a blocking [`UnixStream`] keeps the process strictly
//! single-threaded while interoperating natively with a `faber-leaf::mesh` coordinator node.

#[cfg(unix)]
use super::protocol::{COORD_REGISTER_ROUTE, RegisterAck, RegisterRequest};
#[cfg(unix)]
use faber_leaf::faber_channel_wire::protocol::{
    DEFAULT_TTL, FLAG_END_STREAM, FrameDecoder, FrameKind, RawFrame, Value, decode_value,
    encode_raw_frame, encode_value_vec,
};
#[cfg(unix)]
use faber_leaf::faber_channel_wire::routing::{
    decode_dbd_summary, decode_endpoint_dbd, decode_lsa, encode_dbd_summary, encode_endpoint_dbd,
    encode_lsa,
};
#[cfg(unix)]
use faber_leaf::{Arg, Reply};
#[cfg(unix)]
use std::collections::VecDeque;
#[cfg(unix)]
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::os::unix::net::UnixStream;
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::time::{SystemTime, UNIX_EPOCH};

#[cfg(unix)]
const READ_BUF_BYTES: usize = 64 * 1024;

/// Strip an optional `unix://` scheme prefix from a Unix-domain socket address.
pub(super) fn strip_unix_scheme(raw: &str) -> &str {
    raw.strip_prefix("unix://").unwrap_or(raw)
}

/// Convert a native [`Arg`] into a wire [`Value`] losslessly.
#[cfg(unix)]
pub(super) fn arg_to_value(arg: &Arg) -> Value {
    match arg {
        Arg::Nil => Value::Nil,
        Arg::Bool(v) => Value::Bool(*v),
        Arg::Int(v) => Value::Int(*v),
        Arg::Float(v) => Value::Float(*v),
        Arg::Str(s) => Value::Str(s.clone()),
        Arg::Bytes(b) => Value::Bytes(b.clone()),
        Arg::Strs(items) => Value::List(items.iter().cloned().map(Value::Str).collect()),
        Arg::Map(rows) => Value::Map(
            rows.iter()
                .map(|(k, v)| (k.clone(), arg_to_value(v)))
                .collect(),
        ),
        Arg::List(items) => Value::List(items.iter().map(arg_to_value).collect()),
    }
}

/// Convert a wire [`Value`] into a native [`Reply`] losslessly.
#[cfg(unix)]
pub(super) fn value_to_reply(val: Value) -> Reply {
    match val {
        Value::Nil => Reply::Nil,
        Value::Bool(v) => Reply::Bool(v),
        Value::Int(v) => Reply::Int(v),
        Value::Float(v) => Reply::Float(v),
        Value::Str(s) => Reply::Str(s),
        Value::Bytes(b) => Reply::Bytes(b),
        Value::List(items) => Reply::List(items.into_iter().map(value_to_reply).collect()),
        Value::Map(rows) => Reply::Map(
            rows.into_iter()
                .map(|(k, v)| (k, value_to_reply(v)))
                .collect(),
        ),
    }
}

/// Blocking single-threaded `FCH1` peer speaking to one `faber-leaf::mesh` coordinator.
#[cfg(unix)]
pub(super) struct SyncMeshClient {
    stream: UnixStream,
    decoder: FrameDecoder,
    pending: VecDeque<RawFrame>,
    cancelled: Vec<u32>,
    read_buf: Vec<u8>,
    my_node_id: u16,
    coord_node_id: u16,
    route: String,
    incarnation: u64,
    lsa_seq: u64,
    next_conv_id: u32,
    coord_lsa_endpoints: bool,
    coord_register_ready: bool,
}

#[cfg(unix)]
impl SyncMeshClient {
    /// Connect to the coordinator's Unix-domain socket without spawning any threads.
    pub(super) fn connect(
        path: &Path,
        my_node_id: u16,
        coord_node_id: u16,
        route: String,
    ) -> Result<Self, String> {
        let stream = UnixStream::connect(path)
            .map_err(|err| format!("connect {}: {err}", path.display()))?;
        let incarnation = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(1, |d| u64::try_from(d.as_micros()).unwrap_or(1).max(1));
        let next_conv_id = if my_node_id < coord_node_id { 1 } else { 2 };
        Ok(Self {
            stream,
            decoder: FrameDecoder::default(),
            pending: VecDeque::new(),
            cancelled: Vec::new(),
            read_buf: vec![0u8; READ_BUF_BYTES],
            my_node_id,
            coord_node_id,
            route,
            incarnation,
            lsa_seq: 0,
            next_conv_id,
            coord_lsa_endpoints: false,
            coord_register_ready: false,
        })
    }

    /// Complete the `FCH1` `Hello`, `Lsa`, and `Dbd` handshake with the coordinator.
    pub(super) fn handshake(&mut self) -> Result<(), String> {
        self.send_hello()?;
        loop {
            let Some(frame) = self.read_wire_frame()? else {
                return Err("coordinator closed connection during Hello handshake".to_owned());
            };
            match frame.kind {
                FrameKind::Hello => {
                    let val = decode_value(&frame.payload)
                        .map_err(|err| format!("decode coordinator Hello: {err}"))?;
                    if val.get_str("kind") != Some("mesh") {
                        return Err("coordinator Hello missing kind=\"mesh\"".to_owned());
                    }
                    let peer_id = val
                        .get_i64("node_id")
                        .and_then(|v| u16::try_from(v).ok())
                        .ok_or_else(|| "coordinator Hello missing valid node_id".to_owned())?;
                    if peer_id != self.coord_node_id {
                        return Err(format!(
                            "coordinator node_id mismatch: expected {}, got {peer_id}",
                            self.coord_node_id
                        ));
                    }
                    self.coord_lsa_endpoints = val.get_i64("lsa_endpoints") == Some(1);
                    self.send_lsa()?;
                    // Prompt the coordinator to originate its LSA immediately rather than waiting
                    // for its link-up coalesce timer.
                    self.send_dbd()?;
                    return Ok(());
                }
                FrameKind::Ping => self.send_pong(frame.seq)?,
                FrameKind::Error => {
                    return Err(format!(
                        "coordinator error during Hello: {}",
                        decode_error_text(&frame.payload)
                    ));
                }
                _ => self.pending.push_back(frame),
            }
        }
    }

    /// Wait for the coordinator to advertise `corpus:coord/register`, then send
    /// [`RegisterRequest`] and verify [`RegisterAck::accepted`].
    pub(super) fn register(&mut self, request: &RegisterRequest) -> Result<(), String> {
        while !self.coord_register_ready {
            let Some(frame) = self.next_frame()? else {
                return Err("coordinator closed connection before advertising register".to_owned());
            };
            if frame.kind == FrameKind::Open {
                self.pending.push_back(frame);
                break;
            }
            self.handle_control_frame(&frame)?;
        }

        let conv_id = self.alloc_conv();
        let arg = request
            .encode_arg()
            .map_err(|err| format!("encode RegisterRequest: {err}"))?;
        let payload = encode_value_vec(&arg_to_value(&arg));
        let frame = RawFrame {
            kind: FrameKind::Open,
            flags: FLAG_END_STREAM,
            ttl: DEFAULT_TTL,
            hops: 0,
            conv_id,
            seq: 0,
            deadline_ms: 0,
            route: COORD_REGISTER_ROUTE.to_owned(),
            payload,
        };
        self.send_frame(&frame)?;

        let mut item_payload: Option<Vec<u8>> = None;
        loop {
            let Some(frame) = self.read_wire_frame()? else {
                return Err("coordinator closed connection while awaiting RegisterAck".to_owned());
            };
            if frame.conv_id == conv_id {
                match frame.kind {
                    FrameKind::Item => {
                        if (frame.flags & FLAG_END_STREAM) != 0 {
                            return decode_register_ack(&frame.payload);
                        }
                        item_payload = Some(frame.payload);
                    }
                    FrameKind::Done => {
                        let bytes = item_payload.unwrap_or_default();
                        return decode_register_ack(&bytes);
                    }
                    FrameKind::Error => {
                        return Err(format!(
                            "registration failed: {}",
                            decode_error_text(&frame.payload)
                        ));
                    }
                    _ => {}
                }
            } else {
                self.handle_control_or_buffer(frame)?;
            }
        }
    }

    /// Return the next frame from the stream (or buffered queue), or `Ok(None)` on clean EOF.
    pub(super) fn next_frame(&mut self) -> Result<Option<RawFrame>, String> {
        if let Some(frame) = self.pending.pop_front() {
            return Ok(Some(frame));
        }
        self.read_wire_frame()
    }

    /// Handle link-state / keepalive control frames (`Dbd`, `Lsa`, `Ping`, `Cancel`).
    pub(super) fn handle_control_frame(&mut self, frame: &RawFrame) -> Result<(), String> {
        match frame.kind {
            FrameKind::Ping => self.send_pong(frame.seq),
            FrameKind::Lsa => {
                if let Some(lsa) = decode_lsa(&frame.payload)
                    && lsa.routes.iter().any(|r| r == COORD_REGISTER_ROUTE)
                {
                    self.coord_register_ready = true;
                }
                Ok(())
            }
            FrameKind::Dbd => {
                let entries = if self.coord_lsa_endpoints {
                    decode_endpoint_dbd(&frame.payload)
                        .map(|rows| rows.into_iter().map(|(o, i, s, _)| (o, i, s)).collect())
                } else {
                    decode_dbd_summary(&frame.payload)
                };
                let coord_has_mine = entries.is_some_and(|rows| {
                    rows.iter().any(|&(origin, inc, seq)| {
                        origin == self.my_node_id && (inc, seq) >= (self.incarnation, self.lsa_seq)
                    })
                });
                if !coord_has_mine {
                    self.send_lsa()?;
                }
                Ok(())
            }
            FrameKind::Cancel => {
                self.cancelled.push(frame.conv_id);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    /// Returns `true` if `conv_id` received a `Cancel` frame prior to handling.
    pub(super) fn take_cancelled(&mut self, conv_id: u32) -> bool {
        if let Some(pos) = self.cancelled.iter().position(|&id| id == conv_id) {
            self.cancelled.swap_remove(pos);
            true
        } else {
            false
        }
    }

    /// Reply to a single-turn RPC with `Item` + `FLAG_END_STREAM`.
    pub(super) fn reply_item(
        &mut self,
        conv_id: u32,
        hops: u8,
        value: &Value,
    ) -> Result<(), String> {
        let frame = RawFrame {
            kind: FrameKind::Item,
            flags: FLAG_END_STREAM,
            ttl: DEFAULT_TTL,
            hops,
            conv_id,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(value),
        };
        self.send_frame(&frame)
    }

    /// Reply to a single-turn RPC with an `Error` frame.
    pub(super) fn reply_error(
        &mut self,
        conv_id: u32,
        hops: u8,
        message: &str,
    ) -> Result<(), String> {
        let frame = RawFrame {
            kind: FrameKind::Error,
            flags: FLAG_END_STREAM,
            ttl: DEFAULT_TTL,
            hops,
            conv_id,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload: encode_value_vec(&Value::Str(message.to_owned())),
        };
        self.send_frame(&frame)
    }

    fn handle_control_or_buffer(&mut self, frame: RawFrame) -> Result<(), String> {
        match frame.kind {
            FrameKind::Ping | FrameKind::Lsa | FrameKind::Dbd | FrameKind::Cancel => {
                self.handle_control_frame(&frame)
            }
            FrameKind::Open => {
                self.pending.push_back(frame);
                Ok(())
            }
            _ => Ok(()),
        }
    }

    fn send_hello(&mut self) -> Result<(), String> {
        let payload = encode_value_vec(&Value::Map(vec![
            ("kind".to_owned(), Value::Str("mesh".to_owned())),
            ("lsa_endpoints".to_owned(), Value::Int(1)),
            ("node_id".to_owned(), Value::Int(i64::from(self.my_node_id))),
        ]));
        let frame = RawFrame {
            kind: FrameKind::Hello,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload,
        };
        self.send_frame(&frame)
    }

    fn send_lsa(&mut self) -> Result<(), String> {
        self.lsa_seq = self.lsa_seq.saturating_add(1);
        let payload = encode_lsa(
            self.my_node_id,
            self.incarnation,
            self.lsa_seq,
            &[self.coord_node_id],
            std::slice::from_ref(&self.route),
        );
        let frame = RawFrame {
            kind: FrameKind::Lsa,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload,
        };
        self.send_frame(&frame)
    }

    fn send_dbd(&mut self) -> Result<(), String> {
        let payload = if self.coord_lsa_endpoints {
            encode_endpoint_dbd(&[(self.my_node_id, self.incarnation, self.lsa_seq, false)])
        } else {
            encode_dbd_summary(&[(self.my_node_id, self.incarnation, self.lsa_seq)])
        };
        let frame = RawFrame {
            kind: FrameKind::Dbd,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq: 0,
            deadline_ms: 0,
            route: String::new(),
            payload,
        };
        self.send_frame(&frame)
    }

    fn send_pong(&mut self, seq: u32) -> Result<(), String> {
        let frame = RawFrame {
            kind: FrameKind::Pong,
            flags: 0,
            ttl: 1,
            hops: 0,
            conv_id: 0,
            seq,
            deadline_ms: 0,
            route: String::new(),
            payload: Vec::new(),
        };
        self.send_frame(&frame)
    }

    fn send_frame(&mut self, frame: &RawFrame) -> Result<(), String> {
        let mut out = Vec::new();
        encode_raw_frame(frame, &mut out).map_err(|err| format!("encode FCH1 frame: {err}"))?;
        self.stream
            .write_all(&out)
            .map_err(|err| format!("write FCH1 frame: {err}"))?;
        self.stream
            .flush()
            .map_err(|err| format!("flush FCH1 frame: {err}"))
    }

    fn read_wire_frame(&mut self) -> Result<Option<RawFrame>, String> {
        loop {
            if let Some(frame) = self
                .decoder
                .next_frame()
                .map_err(|err| format!("decode FCH1 frame: {err}"))?
            {
                return Ok(Some(frame));
            }
            match self.stream.read(&mut self.read_buf) {
                Ok(0) => return Ok(None),
                Ok(n) => self.decoder.push(&self.read_buf[..n]),
                Err(err) if err.kind() == ErrorKind::Interrupted => {}
                Err(err) => return Err(format!("read FCH1 socket: {err}")),
            }
        }
    }

    const fn alloc_conv(&mut self) -> u32 {
        let id = self.next_conv_id;
        let next = id.wrapping_add(2);
        self.next_conv_id = if next == 0 {
            if self.my_node_id < self.coord_node_id {
                1
            } else {
                2
            }
        } else {
            next
        };
        id
    }
}

#[cfg(unix)]
fn decode_register_ack(payload: &[u8]) -> Result<(), String> {
    let val = decode_value(payload).map_err(|err| format!("decode RegisterAck: {err}"))?;
    let ack = RegisterAck::decode_reply(&value_to_reply(val))
        .map_err(|err| format!("invalid RegisterAck: {err}"))?;
    if ack.accepted {
        Ok(())
    } else {
        let reason = ack.reason.unwrap_or_else(|| "rejected".to_owned());
        Err(format!("registration rejected: {reason}"))
    }
}

#[cfg(unix)]
fn decode_error_text(payload: &[u8]) -> String {
    decode_value(payload)
        .ok()
        .and_then(|v| v.as_str().map(str::to_owned))
        .unwrap_or_else(|| "remote_error".to_owned())
}
