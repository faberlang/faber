//! Canonical `FCH1` binary wire framing and dynamic [`Value`] carrier.
//!
//! A fixed 28-byte little-endian header carries `ttl`, `hops`, `conv_id`,
//! `seq`, and `deadline_ms` alongside untouched payload bytes so intermediate
//! mesh routers splice `(in_conn, in_conv) <-> (out_conn, out_conv)` without
//! decoding payload bytes. Single-hop peer connections use the exact same wire
//! format with `ttl = 1`.

#[cfg(test)]
#[path = "protocol_test.rs"]
mod tests;

use std::fmt;

/// Wire magic identifying Faber Channel Wire v1 (`FCH1`).
pub const MAGIC: [u8; 4] = *b"FCH1";
/// Fixed little-endian frame header size in bytes.
pub const HEADER_LEN: usize = 28;
/// Hard ceiling on a single frame's payload length (16 MiB).
pub const MAX_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;
/// Hard ceiling on a single frame's UTF-8 route length (4 KiB).
pub const MAX_ROUTE_BYTES: usize = 4096;
/// Maximum nesting depth allowed when decoding [`Value`] trees.
pub const MAX_VALUE_DEPTH: usize = 64;
/// Idle buffer capacity ceiling retained by [`FrameDecoder`] after draining.
pub const DECODER_SHRINK_THRESHOLD: usize = 64 * 1024;

/// Flag piggybacking end-of-stream completion onto `Open` or `Item`.
pub const FLAG_END_STREAM: u8 = 1 << 0;
/// Default hop-limit TTL for multi-hop calls.
pub const DEFAULT_TTL: u8 = 128;

/// Wire frame discriminator carried at header byte offset 4.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum FrameKind {
    /// Connection role / peer identity handshake.
    Hello = 1,
    /// Link-State Advertisement (OSPF-lite topology + local routes).
    Lsa = 2,
    /// Link-State Database Description summary exchanged on link-up.
    Dbd = 3,
    /// Open a new conversation on `route` with an initial opener payload.
    Open = 4,
    /// Send a client-to-server payload frame on an open conversation.
    Send = 5,
    /// Deliver a server-to-client item frame on an open conversation.
    Item = 6,
    /// Normal terminal completion of a conversation.
    Done = 7,
    /// Fault terminal completion of a conversation.
    Error = 8,
    /// Explicit cancellation of an open conversation.
    Cancel = 9,
    /// Transport keepalive probe.
    Ping = 10,
    /// Transport keepalive reply.
    Pong = 11,
    /// Per-stream credit grant (`u32` little-endian byte budget) for flow control.
    WindowUpdate = 12,
}

impl FrameKind {
    /// Decode a wire byte into its [`FrameKind`].
    ///
    /// # Errors
    ///
    /// Returns [`ProtoError::InvalidFrameKind`] when `byte` is not a recognized kind.
    pub const fn from_u8(byte: u8) -> Result<Self, ProtoError> {
        match byte {
            1 => Ok(Self::Hello),
            2 => Ok(Self::Lsa),
            3 => Ok(Self::Dbd),
            4 => Ok(Self::Open),
            5 => Ok(Self::Send),
            6 => Ok(Self::Item),
            7 => Ok(Self::Done),
            8 => Ok(Self::Error),
            9 => Ok(Self::Cancel),
            10 => Ok(Self::Ping),
            11 => Ok(Self::Pong),
            12 => Ok(Self::WindowUpdate),
            other => Err(ProtoError::InvalidFrameKind(other)),
        }
    }
}

/// Decoded wire header plus untouched payload bytes for zero-copy splicing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RawFrame {
    pub kind: FrameKind,
    pub flags: u8,
    pub ttl: u8,
    pub hops: u8,
    pub conv_id: u32,
    pub seq: u32,
    pub deadline_ms: u32,
    pub route: String,
    pub payload: Vec<u8>,
}

impl RawFrame {
    /// Construct a frame carrying an encoded [`Value`] payload.
    pub fn with_value(
        kind: FrameKind,
        flags: u8,
        ttl: u8,
        conv_id: u32,
        seq: u32,
        route: impl Into<String>,
        value: &Value,
    ) -> Self {
        Self {
            kind,
            flags,
            ttl,
            hops: 0,
            conv_id,
            seq,
            deadline_ms: 0,
            route: route.into(),
            payload: encode_value_vec(value),
        }
    }

    /// Decode `self.payload` as a binary [`Value`].
    ///
    /// # Errors
    ///
    /// Returns a [`ProtoError`] when the payload bytes are malformed or truncated.
    pub fn decode_payload(&self) -> Result<Value, ProtoError> {
        decode_value(&self.payload)
    }
}

/// Dynamic binary value carrier matching `faber_leaf::{Arg, Reply}` losslessly.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    Nil,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    List(Vec<Value>),
    Map(Vec<(String, Value)>),
}

impl Value {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub const fn as_i64(&self) -> Option<i64> {
        match self {
            Self::Int(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Float(v) => Some(*v),
            _ => None,
        }
    }

    pub const fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Self::Bytes(b) => Some(b.as_slice()),
            Self::Str(s) => Some(s.as_bytes()),
            _ => None,
        }
    }

    pub fn as_list(&self) -> Option<&[Self]> {
        match self {
            Self::List(items) => Some(items.as_slice()),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Map(rows) => Some(rows.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&Self> {
        self.as_map()?
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Self::as_str)
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.get(key).and_then(Self::as_i64)
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(Self::as_f64)
    }

    pub fn get_bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Self::as_bool)
    }
}

/// Wire framing and value-decoding errors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProtoError {
    BadMagic([u8; 4]),
    InvalidFrameKind(u8),
    RouteTooLong(usize),
    PayloadTooLong(usize),
    InvalidUtf8,
    TruncatedValue,
    DepthExceeded,
    InvalidValueTag(u8),
    TrailingBytes,
    CompleteFrame,
}

impl fmt::Display for ProtoError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadMagic(magic) => write!(f, "bad channel frame magic: {magic:?}"),
            Self::InvalidFrameKind(kind) => write!(f, "invalid channel frame kind: {kind}"),
            Self::RouteTooLong(len) => write!(f, "channel route exceeds limit: {len}"),
            Self::PayloadTooLong(len) => write!(f, "channel payload exceeds limit: {len}"),
            Self::InvalidUtf8 => write!(f, "invalid UTF-8 in channel frame"),
            Self::TruncatedValue => write!(f, "truncated value payload in channel frame"),
            Self::DepthExceeded => write!(f, "value nesting depth exceeded limit"),
            Self::InvalidValueTag(tag) => write!(f, "invalid value tag in channel frame: {tag}"),
            Self::TrailingBytes => write!(f, "trailing bytes in channel value payload"),
            Self::CompleteFrame => write!(f, "saved channel frame is already complete"),
        }
    }
}

impl std::error::Error for ProtoError {}

fn push_len_u32(len: usize, out: &mut Vec<u8>) {
    let clamped = u32::try_from(len).unwrap_or(u32::MAX);
    out.extend_from_slice(&clamped.to_le_bytes());
}

/// Append the binary wire encoding of `val` onto `out`.
pub fn encode_value(val: &Value, out: &mut Vec<u8>) {
    match val {
        Value::Nil => out.push(0),
        Value::Bool(b) => {
            out.push(1);
            out.push(u8::from(*b));
        }
        Value::Int(n) => {
            out.push(2);
            out.extend_from_slice(&n.to_le_bytes());
        }
        Value::Str(s) => {
            out.push(3);
            let bytes = s.as_bytes();
            push_len_u32(bytes.len(), out);
            out.extend_from_slice(bytes);
        }
        Value::Bytes(b) => {
            out.push(4);
            push_len_u32(b.len(), out);
            out.extend_from_slice(b);
        }
        Value::List(items) => {
            out.push(5);
            push_len_u32(items.len(), out);
            for item in items {
                encode_value(item, out);
            }
        }
        Value::Map(rows) => {
            out.push(6);
            push_len_u32(rows.len(), out);
            for (k, v) in rows {
                let kb = k.as_bytes();
                push_len_u32(kb.len(), out);
                out.extend_from_slice(kb);
                encode_value(v, out);
            }
        }
        Value::Float(f) => {
            out.push(7);
            out.extend_from_slice(&f.to_bits().to_le_bytes());
        }
    }
}

/// Encode `val` into a fresh payload buffer (`Value::Nil` encodes as empty bytes).
pub fn encode_value_vec(val: &Value) -> Vec<u8> {
    if matches!(val, Value::Nil) {
        return Vec::new();
    }
    let mut out = Vec::new();
    encode_value(val, &mut out);
    out
}

fn read_bytes<'a>(slice: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ProtoError> {
    let end = pos.checked_add(len).ok_or(ProtoError::TruncatedValue)?;
    let out = slice.get(*pos..end).ok_or(ProtoError::TruncatedValue)?;
    *pos = end;
    Ok(out)
}

fn read_u32(slice: &[u8], pos: &mut usize) -> Result<u32, ProtoError> {
    let raw = read_bytes(slice, pos, 4)?;
    let arr: [u8; 4] = raw.try_into().map_err(|_| ProtoError::TruncatedValue)?;
    Ok(u32::from_le_bytes(arr))
}

fn read_u64(slice: &[u8], pos: &mut usize) -> Result<u64, ProtoError> {
    let raw = read_bytes(slice, pos, 8)?;
    let arr: [u8; 8] = raw.try_into().map_err(|_| ProtoError::TruncatedValue)?;
    Ok(u64::from_le_bytes(arr))
}

fn decode_value_at(slice: &[u8], pos: &mut usize, depth: usize) -> Result<Value, ProtoError> {
    if depth > MAX_VALUE_DEPTH {
        return Err(ProtoError::DepthExceeded);
    }
    let tag = *read_bytes(slice, pos, 1)?
        .first()
        .ok_or(ProtoError::TruncatedValue)?;
    match tag {
        0 => Ok(Value::Nil),
        1 => {
            let b = *read_bytes(slice, pos, 1)?
                .first()
                .ok_or(ProtoError::TruncatedValue)?;
            Ok(Value::Bool(b != 0))
        }
        2 => {
            let raw = read_bytes(slice, pos, 8)?;
            let arr: [u8; 8] = raw.try_into().map_err(|_| ProtoError::TruncatedValue)?;
            Ok(Value::Int(i64::from_le_bytes(arr)))
        }
        3 => {
            let len =
                usize::try_from(read_u32(slice, pos)?).map_err(|_| ProtoError::TruncatedValue)?;
            let raw = read_bytes(slice, pos, len)?;
            let text = std::str::from_utf8(raw).map_err(|_| ProtoError::InvalidUtf8)?;
            Ok(Value::Str(text.to_owned()))
        }
        4 => {
            let len =
                usize::try_from(read_u32(slice, pos)?).map_err(|_| ProtoError::TruncatedValue)?;
            let raw = read_bytes(slice, pos, len)?;
            Ok(Value::Bytes(raw.to_vec()))
        }
        5 => {
            let count =
                usize::try_from(read_u32(slice, pos)?).map_err(|_| ProtoError::TruncatedValue)?;
            let mut items = Vec::with_capacity(count.min(1024));
            for _ in 0..count {
                items.push(decode_value_at(slice, pos, depth + 1)?);
            }
            Ok(Value::List(items))
        }
        6 => {
            let count =
                usize::try_from(read_u32(slice, pos)?).map_err(|_| ProtoError::TruncatedValue)?;
            let mut rows = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                let klen = usize::try_from(read_u32(slice, pos)?)
                    .map_err(|_| ProtoError::TruncatedValue)?;
                let kraw = read_bytes(slice, pos, klen)?;
                let key = std::str::from_utf8(kraw)
                    .map_err(|_| ProtoError::InvalidUtf8)?
                    .to_owned();
                let val = decode_value_at(slice, pos, depth + 1)?;
                rows.push((key, val));
            }
            Ok(Value::Map(rows))
        }
        7 => Ok(Value::Float(f64::from_bits(read_u64(slice, pos)?))),
        other => Err(ProtoError::InvalidValueTag(other)),
    }
}

/// Decode a complete binary [`Value`] payload (empty slice decodes to [`Value::Nil`]).
///
/// # Errors
///
/// Returns a [`ProtoError`] when bytes are truncated, malformed, or contain trailing data.
pub fn decode_value(slice: &[u8]) -> Result<Value, ProtoError> {
    if slice.is_empty() {
        return Ok(Value::Nil);
    }
    let mut pos = 0;
    let val = decode_value_at(slice, &mut pos, 0)?;
    if pos != slice.len() {
        return Err(ProtoError::TrailingBytes);
    }
    Ok(val)
}

/// Encode a `WindowUpdate` credit payload (`u32` little-endian bytes granted).
pub fn encode_window_update(credit_bytes: u32) -> Vec<u8> {
    credit_bytes.to_le_bytes().to_vec()
}

/// Decode a `WindowUpdate` credit payload.
pub fn decode_window_update(bytes: &[u8]) -> Option<u32> {
    let arr: [u8; 4] = bytes.try_into().ok()?;
    Some(u32::from_le_bytes(arr))
}

/// Encode `frame` onto `out` using the canonical 28-byte `FCH1` header.
///
/// # Errors
///
/// Returns [`ProtoError::RouteTooLong`] or [`ProtoError::PayloadTooLong`] when
/// `frame.route` or `frame.payload` exceeds protocol ceilings.
pub fn encode_raw_frame(frame: &RawFrame, out: &mut Vec<u8>) -> Result<(), ProtoError> {
    let route_bytes = frame.route.as_bytes();
    if route_bytes.len() > MAX_ROUTE_BYTES {
        return Err(ProtoError::RouteTooLong(route_bytes.len()));
    }
    let route_len_u16 = u16::try_from(route_bytes.len())
        .map_err(|_| ProtoError::RouteTooLong(route_bytes.len()))?;
    if frame.payload.len() > MAX_PAYLOAD_BYTES {
        return Err(ProtoError::PayloadTooLong(frame.payload.len()));
    }
    let payload_len_u32 = u32::try_from(frame.payload.len())
        .map_err(|_| ProtoError::PayloadTooLong(frame.payload.len()))?;

    out.reserve(HEADER_LEN + route_bytes.len() + frame.payload.len());
    out.extend_from_slice(&MAGIC);
    out.push(frame.kind as u8);
    out.push(frame.flags);
    out.push(frame.ttl);
    out.push(frame.hops);
    out.extend_from_slice(&frame.conv_id.to_le_bytes());
    out.extend_from_slice(&frame.seq.to_le_bytes());
    out.extend_from_slice(&frame.deadline_ms.to_le_bytes());
    out.extend_from_slice(&route_len_u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&payload_len_u32.to_le_bytes());
    out.extend_from_slice(route_bytes);
    out.extend_from_slice(&frame.payload);
    Ok(())
}

/// Incremental stream decoder for `FCH1` frames with automatic idle buffer shrinking.
#[derive(Default)]
pub struct FrameDecoder {
    buf: Vec<u8>,
    head: usize,
}

impl FrameDecoder {
    /// Borrow the unconsumed stream tail. Copy it before discarding this decoder.
    /// Drain all complete frames first: this is frame data, not a socket attachment.
    pub fn pending_bytes(&self) -> &[u8] {
        &self.buf[self.head..]
    }

    /// Restore an empty or incomplete frame from owned-copy bytes.
    ///
    /// The route and payload limits are [`MAX_ROUTE_BYTES`] and
    /// [`MAX_PAYLOAD_BYTES`]. Lengths and available prefix fields are validated
    /// before copying; a complete frame is not a valid checkpoint.
    ///
    /// # Errors
    ///
    /// Returns a [`ProtoError`] for malformed, oversized, or complete input.
    pub fn from_partial(bytes: &[u8]) -> Result<Self, ProtoError> {
        Self::validate_partial_bytes(bytes)?;
        Ok(Self {
            buf: bytes.to_vec(),
            head: 0,
        })
    }

    pub(crate) fn validate_partial(&self) -> Result<(), ProtoError> {
        Self::validate_partial_bytes(self.pending_bytes())
    }

    fn validate_partial_bytes(bytes: &[u8]) -> Result<(), ProtoError> {
        let magic_len = bytes.len().min(MAGIC.len());
        if bytes[..magic_len] != MAGIC[..magic_len] {
            let mut magic = [0; 4];
            magic[..magic_len].copy_from_slice(&bytes[..magic_len]);
            return Err(ProtoError::BadMagic(magic));
        }
        if let Some(&kind) = bytes.get(4) {
            FrameKind::from_u8(kind)?;
        }
        let route_len = if bytes.len() >= 22 {
            let len = usize::from(u16::from_le_bytes([bytes[20], bytes[21]]));
            if len > MAX_ROUTE_BYTES {
                return Err(ProtoError::RouteTooLong(len));
            }
            len
        } else {
            0
        };
        if bytes.len() >= HEADER_LEN {
            let payload_len = usize::try_from(u32::from_le_bytes([
                bytes[24], bytes[25], bytes[26], bytes[27],
            ]))
            .map_err(|_| ProtoError::PayloadTooLong(usize::MAX))?;
            if payload_len > MAX_PAYLOAD_BYTES {
                return Err(ProtoError::PayloadTooLong(payload_len));
            }
            let route_end = HEADER_LEN + route_len;
            let route = &bytes[HEADER_LEN..bytes.len().min(route_end)];
            if let Err(err) = std::str::from_utf8(route)
                && (err.error_len().is_some() || bytes.len() >= route_end)
            {
                return Err(ProtoError::InvalidUtf8);
            }
            if bytes.len() >= route_end + payload_len {
                return Err(ProtoError::CompleteFrame);
            }
        }
        Ok(())
    }

    /// Append freshly read stream bytes into the decoder buffer.
    pub fn push(&mut self, data: &[u8]) {
        if self.head > 0 && self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
        }
        self.buf.extend_from_slice(data);
    }

    /// Return the current allocated capacity of the internal byte buffer.
    pub fn capacity(&self) -> usize {
        self.buf.capacity()
    }

    /// Decode the next complete [`RawFrame`] if all header, route, and payload bytes have arrived.
    ///
    /// # Errors
    ///
    /// Returns a [`ProtoError`] when the frame header is invalid, exceeds size ceilings,
    /// or contains non-UTF-8 route bytes.
    pub fn next_frame(&mut self) -> Result<Option<RawFrame>, ProtoError> {
        let avail = self.buf.get(self.head..).unwrap_or(&[]);
        if avail.len() < HEADER_LEN {
            return Ok(None);
        }
        let magic: [u8; 4] = avail[0..4]
            .try_into()
            .map_err(|_| ProtoError::TruncatedValue)?;
        if magic != MAGIC {
            return Err(ProtoError::BadMagic(magic));
        }
        let kind = FrameKind::from_u8(avail[4])?;
        let flags = avail[5];
        let ttl = avail[6];
        let hops = avail[7];
        let conv_id = u32::from_le_bytes(
            avail[8..12]
                .try_into()
                .map_err(|_| ProtoError::TruncatedValue)?,
        );
        let seq = u32::from_le_bytes(
            avail[12..16]
                .try_into()
                .map_err(|_| ProtoError::TruncatedValue)?,
        );
        let deadline_ms = u32::from_le_bytes(
            avail[16..20]
                .try_into()
                .map_err(|_| ProtoError::TruncatedValue)?,
        );
        let route_len = usize::from(u16::from_le_bytes(
            avail[20..22]
                .try_into()
                .map_err(|_| ProtoError::TruncatedValue)?,
        ));
        if route_len > MAX_ROUTE_BYTES {
            return Err(ProtoError::RouteTooLong(route_len));
        }
        let payload_len = usize::try_from(u32::from_le_bytes(
            avail[24..28]
                .try_into()
                .map_err(|_| ProtoError::TruncatedValue)?,
        ))
        .map_err(|_| ProtoError::PayloadTooLong(usize::MAX))?;
        if payload_len > MAX_PAYLOAD_BYTES {
            return Err(ProtoError::PayloadTooLong(payload_len));
        }
        let route_end = HEADER_LEN
            .checked_add(route_len)
            .ok_or(ProtoError::RouteTooLong(route_len))?;
        let total = route_end
            .checked_add(payload_len)
            .ok_or(ProtoError::PayloadTooLong(payload_len))?;
        if avail.len() < total {
            return Ok(None);
        }

        let route = std::str::from_utf8(&avail[HEADER_LEN..route_end])
            .map_err(|_| ProtoError::InvalidUtf8)?
            .to_owned();
        let payload = avail[route_end..total].to_vec();

        self.head += total;
        if self.head == self.buf.len() {
            self.buf.clear();
            self.head = 0;
            if self.buf.capacity() > DECODER_SHRINK_THRESHOLD {
                self.buf.shrink_to(DECODER_SHRINK_THRESHOLD);
            }
        } else if self.head >= DECODER_SHRINK_THRESHOLD {
            self.buf.drain(..self.head);
            self.head = 0;
        }

        Ok(Some(RawFrame {
            kind,
            flags,
            ttl,
            hops,
            conv_id,
            seq,
            deadline_ms,
            route,
            payload,
        }))
    }
}
