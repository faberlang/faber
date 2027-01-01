//! Stackless incremental RFC 6455 WebSocket frame codec supporting both server
//! and client roles with interleaved control frames and fragmentation.

#[path = "ws_encode.rs"]
mod encode;
#[path = "ws_handshake.rs"]
mod handshake;
#[cfg(test)]
#[path = "ws_codec_test.rs"]
mod tests;

use encode::parse_close_payload;
pub(crate) use encode::{encode_binary, encode_close, encode_pong, encode_text};
#[cfg(test)]
pub(crate) use encode::{encode_frame, encode_ping};
pub(crate) use handshake::{
    build_client_upgrade_request, serialize_server_upgrade_response,
    validate_client_upgrade_response, validate_server_upgrade_headers,
};

use std::fmt;

/// Default maximum reassembled WebSocket message size (16 MiB).
pub(crate) const DEFAULT_MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
/// Maximum RFC 6455 control frame payload length.
pub(super) const MAX_CONTROL_PAYLOAD: usize = 125;

/// Endpoint role controlling frame masking requirements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    /// Server endpoint: rejects unmasked inbound frames, sends unmasked outbound frames.
    Server,
    /// Client endpoint: rejects masked inbound frames, sends masked outbound frames.
    Client,
}

/// Errors produced by WebSocket handshake validation or frame decoding/encoding.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WsError {
    /// Invalid handshake request or response headers.
    Handshake(&'static str),
    /// Frame violated RFC 6455 wire rules.
    Protocol(&'static str),
    /// Message payload exceeded `max_message_bytes`.
    MessageTooLarge,
    /// Text message or close reason contained invalid UTF-8.
    InvalidUtf8,
    /// Outgoing close code or control payload was invalid.
    InvalidFrame(&'static str),
}

impl fmt::Display for WsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Handshake(msg) | Self::Protocol(msg) | Self::InvalidFrame(msg) => {
                f.write_str(msg)
            }
            Self::MessageTooLarge => f.write_str("WebSocket message exceeds max_message_bytes"),
            Self::InvalidUtf8 => f.write_str("WebSocket payload is not valid UTF-8"),
        }
    }
}

impl std::error::Error for WsError {}

/// Decoded RFC 6455 WebSocket message or control frame.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum WsMessage {
    /// Complete UTF-8 text message (possibly reassembled from fragments).
    Text(String),
    /// Complete binary message (possibly reassembled from fragments).
    Binary(Vec<u8>),
    /// Ping control frame payload.
    Ping(Vec<u8>),
    /// Pong control frame payload.
    Pong(Vec<u8>),
    /// Close control frame with optional status code and UTF-8 reason string.
    Close { code: Option<u16>, reason: String },
}

#[derive(Clone, Copy, Debug)]
enum FragKind {
    Text,
    Binary,
}

#[derive(Clone, Debug)]
enum DecodeState {
    Header {
        buf: [u8; 2],
        len: usize,
    },
    ExtLen {
        fin: bool,
        opcode: u8,
        masked: bool,
        buf: [u8; 8],
        need: usize,
        len: usize,
    },
    Mask {
        fin: bool,
        opcode: u8,
        payload_len: usize,
        buf: [u8; 4],
        len: usize,
    },
    Payload {
        fin: bool,
        opcode: u8,
        mask: Option<[u8; 4]>,
        payload_len: usize,
        buf: Vec<u8>,
    },
}

/// Stackless incremental RFC 6455 frame decoder.
#[derive(Clone, Debug)]
pub(crate) struct WsDecoder {
    role: Role,
    max_message_bytes: usize,
    state: DecodeState,
    frag_kind: Option<FragKind>,
    frag_buf: Vec<u8>,
}

impl WsDecoder {
    /// Create a decoder with the given role and maximum reassembled message size.
    pub(crate) const fn new(role: Role, max_message_bytes: usize) -> Self {
        Self {
            role,
            max_message_bytes,
            state: DecodeState::Header {
                buf: [0; 2],
                len: 0,
            },
            frag_kind: None,
            frag_buf: Vec::new(),
        }
    }

    /// Feed bytes from `input[*offset..]`, advancing `*offset` for every byte consumed.
    ///
    /// Returns `Ok(Some(msg))` when a complete data message or control frame is ready,
    /// or `Ok(None)` when more input bytes are needed.
    pub(crate) fn feed(
        &mut self,
        input: &[u8],
        offset: &mut usize,
    ) -> Result<Option<WsMessage>, WsError> {
        while *offset < input.len() {
            match &mut self.state {
                DecodeState::Header { buf, len } => {
                    let take = (2 - *len).min(input.len() - *offset);
                    buf[*len..*len + take].copy_from_slice(&input[*offset..*offset + take]);
                    *offset += take;
                    *len += take;
                    if *len < 2 {
                        return Ok(None);
                    }
                    let b0 = buf[0];
                    let b1 = buf[1];
                    if (b0 & 0x70) != 0 {
                        return Err(WsError::Protocol("non-zero RSV bits"));
                    }
                    let fin = (b0 & 0x80) != 0;
                    let opcode = b0 & 0x0f;
                    let masked = (b1 & 0x80) != 0;
                    let len7 = b1 & 0x7f;
                    self.validate_frame_header(fin, opcode, masked, len7)?;
                    self.state = match len7 {
                        126 => DecodeState::ExtLen {
                            fin,
                            opcode,
                            masked,
                            buf: [0; 8],
                            need: 2,
                            len: 0,
                        },
                        127 => DecodeState::ExtLen {
                            fin,
                            opcode,
                            masked,
                            buf: [0; 8],
                            need: 8,
                            len: 0,
                        },
                        _ => {
                            let payload_len = usize::from(len7);
                            self.check_payload_limit(opcode, payload_len)?;
                            Self::after_length(fin, opcode, masked, payload_len)
                        }
                    };
                }
                DecodeState::ExtLen {
                    fin,
                    opcode,
                    masked,
                    buf,
                    need,
                    len,
                } => {
                    let take = (*need - *len).min(input.len() - *offset);
                    buf[*len..*len + take].copy_from_slice(&input[*offset..*offset + take]);
                    *offset += take;
                    *len += take;
                    if *len < *need {
                        return Ok(None);
                    }
                    let raw_len = if *need == 2 {
                        let v = u16::from_be_bytes([buf[0], buf[1]]);
                        if v < 126 {
                            return Err(WsError::Protocol("non-minimal 16-bit frame length"));
                        }
                        u64::from(v)
                    } else {
                        let v = u64::from_be_bytes(*buf);
                        if (v & (1u64 << 63)) != 0 || v < 65_536 {
                            return Err(WsError::Protocol("invalid 64-bit frame length"));
                        }
                        v
                    };
                    let payload_len =
                        usize::try_from(raw_len).map_err(|_| WsError::MessageTooLarge)?;
                    let (fin, opcode, masked) = (*fin, *opcode, *masked);
                    self.check_payload_limit(opcode, payload_len)?;
                    self.state = Self::after_length(fin, opcode, masked, payload_len);
                }
                DecodeState::Mask {
                    fin,
                    opcode,
                    payload_len,
                    buf,
                    len,
                } => {
                    let take = (4 - *len).min(input.len() - *offset);
                    buf[*len..*len + take].copy_from_slice(&input[*offset..*offset + take]);
                    *offset += take;
                    *len += take;
                    if *len < 4 {
                        return Ok(None);
                    }
                    let (fin, opcode, payload_len, mask) = (*fin, *opcode, *payload_len, *buf);
                    self.state = DecodeState::Payload {
                        fin,
                        opcode,
                        mask: Some(mask),
                        payload_len,
                        buf: Vec::with_capacity(payload_len.min(8192)),
                    };
                }
                DecodeState::Payload {
                    fin,
                    opcode,
                    mask,
                    payload_len,
                    buf,
                } => {
                    let rem = payload_len.saturating_sub(buf.len());
                    let take = rem.min(input.len() - *offset);
                    let start = buf.len();
                    buf.extend_from_slice(&input[*offset..*offset + take]);
                    *offset += take;
                    if let Some(m) = mask {
                        for (i, byte) in buf[start..].iter_mut().enumerate() {
                            *byte ^= m[(start + i) & 3];
                        }
                    }
                    if buf.len() < *payload_len {
                        return Ok(None);
                    }
                    let fin = *fin;
                    let opcode = *opcode;
                    let payload = std::mem::take(buf);
                    self.state = DecodeState::Header {
                        buf: [0; 2],
                        len: 0,
                    };
                    if let Some(msg) = self.finish_frame(fin, opcode, payload)? {
                        return Ok(Some(msg));
                    }
                }
            }
            if let DecodeState::Payload {
                payload_len: 0,
                fin,
                opcode,
                ..
            } = self.state
            {
                self.state = DecodeState::Header {
                    buf: [0; 2],
                    len: 0,
                };
                if let Some(msg) = self.finish_frame(fin, opcode, Vec::new())? {
                    return Ok(Some(msg));
                }
            }
        }
        Ok(None)
    }

    fn validate_frame_header(
        &self,
        fin: bool,
        opcode: u8,
        masked: bool,
        len7: u8,
    ) -> Result<(), WsError> {
        match self.role {
            Role::Server if !masked => {
                return Err(WsError::Protocol("client frame must be masked"));
            }
            Role::Client if masked => {
                return Err(WsError::Protocol("server frame must be unmasked"));
            }
            Role::Server | Role::Client => {}
        }
        if !matches!(opcode, 0 | 1 | 2 | 8 | 9 | 10) {
            return Err(WsError::Protocol("reserved WebSocket opcode"));
        }
        if opcode >= 8 {
            if !fin {
                return Err(WsError::Protocol("fragmented control frame"));
            }
            if len7 > 125 {
                return Err(WsError::Protocol("control frame exceeds 125 bytes"));
            }
        } else if opcode == 0 {
            if self.frag_kind.is_none() {
                return Err(WsError::Protocol("unexpected continuation frame"));
            }
        } else if self.frag_kind.is_some() {
            return Err(WsError::Protocol("new data frame during fragmentation"));
        }
        Ok(())
    }

    fn check_payload_limit(&self, opcode: u8, payload_len: usize) -> Result<(), WsError> {
        if opcode >= 8 {
            if payload_len > MAX_CONTROL_PAYLOAD {
                return Err(WsError::Protocol("control frame exceeds 125 bytes"));
            }
            return Ok(());
        }
        let total = if opcode == 0 {
            self.frag_buf.len().saturating_add(payload_len)
        } else {
            payload_len
        };
        if total > self.max_message_bytes {
            return Err(WsError::MessageTooLarge);
        }
        Ok(())
    }

    fn after_length(fin: bool, opcode: u8, masked: bool, payload_len: usize) -> DecodeState {
        if masked {
            DecodeState::Mask {
                fin,
                opcode,
                payload_len,
                buf: [0; 4],
                len: 0,
            }
        } else {
            DecodeState::Payload {
                fin,
                opcode,
                mask: None,
                payload_len,
                buf: Vec::with_capacity(payload_len.min(8192)),
            }
        }
    }

    fn finish_frame(
        &mut self,
        fin: bool,
        opcode: u8,
        payload: Vec<u8>,
    ) -> Result<Option<WsMessage>, WsError> {
        match opcode {
            8 => {
                let (code, reason) = parse_close_payload(&payload)?;
                Ok(Some(WsMessage::Close { code, reason }))
            }
            9 => Ok(Some(WsMessage::Ping(payload))),
            10 => Ok(Some(WsMessage::Pong(payload))),
            1 => {
                if fin {
                    let text = String::from_utf8(payload).map_err(|_| WsError::InvalidUtf8)?;
                    Ok(Some(WsMessage::Text(text)))
                } else {
                    self.frag_kind = Some(FragKind::Text);
                    self.frag_buf = payload;
                    Ok(None)
                }
            }
            2 => {
                if fin {
                    Ok(Some(WsMessage::Binary(payload)))
                } else {
                    self.frag_kind = Some(FragKind::Binary);
                    self.frag_buf = payload;
                    Ok(None)
                }
            }
            0 => {
                self.frag_buf.extend_from_slice(&payload);
                if !fin {
                    return Ok(None);
                }
                let data = std::mem::take(&mut self.frag_buf);
                let kind = self.frag_kind.take();
                match kind {
                    Some(FragKind::Text) => {
                        let text = String::from_utf8(data).map_err(|_| WsError::InvalidUtf8)?;
                        Ok(Some(WsMessage::Text(text)))
                    }
                    Some(FragKind::Binary) => Ok(Some(WsMessage::Binary(data))),
                    None => Err(WsError::Protocol("unexpected continuation frame")),
                }
            }
            _ => Err(WsError::Protocol("reserved WebSocket opcode")),
        }
    }
}
