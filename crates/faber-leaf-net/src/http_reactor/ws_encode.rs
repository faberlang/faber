//! RFC 6455 WebSocket frame encoders and close-payload validation.

use super::{MAX_CONTROL_PAYLOAD, Role, WsError};
use crate::entropy::fill_random;

/// Encode an arbitrary RFC 6455 frame directly into `out`, masking client frames randomly.
pub(crate) fn encode_frame(
    out: &mut Vec<u8>,
    role: Role,
    opcode: u8,
    payload: &[u8],
    fin: bool,
) -> Result<(), WsError> {
    if opcode >= 8 {
        if !fin {
            return Err(WsError::InvalidFrame("control frame must have FIN set"));
        }
        if payload.len() > MAX_CONTROL_PAYLOAD {
            return Err(WsError::InvalidFrame("control frame exceeds 125 bytes"));
        }
    }
    let b0 = (if fin { 0x80 } else { 0 }) | (opcode & 0x0f);
    out.push(b0);
    let mask_bit = u8::from(role == Role::Client) << 7;
    if payload.len() < 126 {
        out.push(mask_bit | u8::try_from(payload.len()).unwrap_or(0));
    } else if let Ok(len16) = u16::try_from(payload.len()) {
        out.push(mask_bit | 0x7e);
        out.extend_from_slice(&len16.to_be_bytes());
    } else {
        out.push(mask_bit | 0x7f);
        let len64 =
            u64::try_from(payload.len()).map_err(|_| WsError::InvalidFrame("payload too large"))?;
        out.extend_from_slice(&len64.to_be_bytes());
    }
    if role == Role::Client {
        let mut mask = [0u8; 4];
        fill_random(&mut mask);
        out.extend_from_slice(&mask);
        for (i, &b) in payload.iter().enumerate() {
            out.push(b ^ mask[i & 3]);
        }
    } else {
        out.extend_from_slice(payload);
    }
    Ok(())
}

/// Encode a complete UTF-8 text frame into `out`.
pub(crate) fn encode_text(out: &mut Vec<u8>, role: Role, text: &str) -> Result<(), WsError> {
    encode_frame(out, role, 1, text.as_bytes(), true)
}

/// Encode a complete binary frame into `out`.
pub(crate) fn encode_binary(out: &mut Vec<u8>, role: Role, data: &[u8]) -> Result<(), WsError> {
    encode_frame(out, role, 2, data, true)
}

/// Encode a Ping control frame into `out`.
#[cfg(test)]
pub(crate) fn encode_ping(out: &mut Vec<u8>, role: Role, data: &[u8]) -> Result<(), WsError> {
    encode_frame(out, role, 9, data, true)
}

/// Encode a Pong control frame into `out`.
pub(crate) fn encode_pong(out: &mut Vec<u8>, role: Role, data: &[u8]) -> Result<(), WsError> {
    encode_frame(out, role, 10, data, true)
}

/// Encode a Close control frame with optional status code and UTF-8 reason into `out`.
pub(crate) fn encode_close(
    out: &mut Vec<u8>,
    role: Role,
    code: Option<u16>,
    reason: &str,
) -> Result<(), WsError> {
    let mut payload = Vec::with_capacity(reason.len() + 2);
    if let Some(c) = code {
        if !is_valid_close_code(c) {
            return Err(WsError::InvalidFrame("invalid WebSocket close code"));
        }
        payload.extend_from_slice(&c.to_be_bytes());
        payload.extend_from_slice(reason.as_bytes());
    }
    encode_frame(out, role, 8, &payload, true)
}

pub(super) fn parse_close_payload(payload: &[u8]) -> Result<(Option<u16>, String), WsError> {
    match payload.len() {
        0 => Ok((None, String::new())),
        1 => Err(WsError::Protocol("close payload length 1 is invalid")),
        _ => {
            let code = u16::from_be_bytes([payload[0], payload[1]]);
            if !is_valid_close_code(code) {
                return Err(WsError::Protocol("invalid WebSocket close code"));
            }
            let reason = std::str::from_utf8(&payload[2..])
                .map_err(|_| WsError::InvalidUtf8)?
                .to_owned();
            Ok((Some(code), reason))
        }
    }
}

const fn is_valid_close_code(code: u16) -> bool {
    matches!(code, 1000..=1003 | 1007..=1014 | 3000..=4999)
}
