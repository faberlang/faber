//! RFC 6455 HTTP/1.1 upgrade handshake builders and validators.

use super::WsError;
use crate::entropy::fill_random;

/// Validate inbound server upgrade headers and return the `Sec-WebSocket-Accept` value.
pub(crate) fn validate_server_upgrade_headers(
    headers: &[(String, String)],
) -> Result<String, WsError> {
    if !header_has_token(headers, "upgrade", "websocket") {
        return Err(WsError::Handshake("missing Upgrade: websocket"));
    }
    if !header_has_token(headers, "connection", "upgrade") {
        return Err(WsError::Handshake("missing Connection: Upgrade"));
    }
    let version = single_header(headers, "sec-websocket-version").ok_or(WsError::Handshake(
        "missing or duplicate Sec-WebSocket-Version",
    ))?;
    if version.trim() != "13" {
        return Err(WsError::Handshake("unsupported Sec-WebSocket-Version"));
    }
    let key = single_header(headers, "sec-websocket-key")
        .ok_or(WsError::Handshake("missing or duplicate Sec-WebSocket-Key"))?
        .trim();
    if !is_valid_ws_key(key) {
        return Err(WsError::Handshake("invalid Sec-WebSocket-Key"));
    }
    Ok(tungstenite::handshake::derive_accept_key(key.as_bytes()))
}

/// Serialize an `HTTP/1.1 101 Switching Protocols` upgrade response into `out`.
pub(crate) fn serialize_server_upgrade_response(
    out: &mut Vec<u8>,
    accept_key: &str,
    extra_headers: &[(&str, &str)],
) -> Result<(), WsError> {
    validate_header_value(accept_key)?;
    for &(name, value) in extra_headers {
        validate_header_name(name)?;
        validate_header_value(value)?;
    }
    out.extend_from_slice(b"HTTP/1.1 101 Switching Protocols\r\n");
    out.extend_from_slice(b"Upgrade: websocket\r\n");
    out.extend_from_slice(b"Connection: Upgrade\r\n");
    out.extend_from_slice(b"Sec-WebSocket-Accept: ");
    out.extend_from_slice(accept_key.as_bytes());
    out.extend_from_slice(b"\r\n");
    for &(name, value) in extra_headers {
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(value.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    Ok(())
}

/// Build a client WebSocket upgrade request into `out` and return the generated key.
pub(crate) fn build_client_upgrade_request(
    out: &mut Vec<u8>,
    host_header: &str,
    target: &str,
    extra_headers: &[(&str, &str)],
) -> Result<String, WsError> {
    if target.is_empty() || target.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(WsError::Handshake("invalid WebSocket request target"));
    }
    if host_header.is_empty() {
        return Err(WsError::Handshake("missing Host header"));
    }
    validate_header_value(host_header)?;
    for &(name, value) in extra_headers {
        validate_header_name(name)?;
        validate_header_value(value)?;
    }
    let mut nonce = [0u8; 16];
    fill_random(&mut nonce);
    let key = base64_encode(&nonce);
    out.extend_from_slice(b"GET ");
    out.extend_from_slice(target.as_bytes());
    out.extend_from_slice(b" HTTP/1.1\r\nHost: ");
    out.extend_from_slice(host_header.as_bytes());
    out.extend_from_slice(b"\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: ");
    out.extend_from_slice(key.as_bytes());
    out.extend_from_slice(b"\r\nSec-WebSocket-Version: 13\r\n");
    for &(name, value) in extra_headers {
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(b": ");
        out.extend_from_slice(value.as_bytes());
        out.extend_from_slice(b"\r\n");
    }
    out.extend_from_slice(b"\r\n");
    Ok(key)
}

/// Validate a server's `101 Switching Protocols` response against the client's nonce key.
pub(crate) fn validate_client_upgrade_response(
    status: u16,
    headers: &[(String, String)],
    expected_key: &str,
) -> Result<(), WsError> {
    if status != 101 {
        return Err(WsError::Handshake("WebSocket upgrade status is not 101"));
    }
    if !header_has_token(headers, "upgrade", "websocket") {
        return Err(WsError::Handshake("missing Upgrade: websocket"));
    }
    if !header_has_token(headers, "connection", "upgrade") {
        return Err(WsError::Handshake("missing Connection: Upgrade"));
    }
    let accept = single_header(headers, "sec-websocket-accept")
        .ok_or(WsError::Handshake(
            "missing or duplicate Sec-WebSocket-Accept",
        ))?
        .trim();
    let expected = tungstenite::handshake::derive_accept_key(expected_key.as_bytes());
    if accept != expected {
        return Err(WsError::Handshake("Sec-WebSocket-Accept mismatch"));
    }
    Ok(())
}

fn header_has_token(headers: &[(String, String)], name: &str, token: &str) -> bool {
    headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case(name)
            && v.split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(token))
    })
}

fn single_header<'a>(headers: &'a [(String, String)], name: &str) -> Option<&'a str> {
    let mut found = None;
    for (k, v) in headers {
        if k.eq_ignore_ascii_case(name) {
            if found.is_some() {
                return None;
            }
            found = Some(v.as_str());
        }
    }
    found
}

fn validate_header_name(name: &str) -> Result<(), WsError> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b))
    {
        return Err(WsError::Handshake("invalid WebSocket header name"));
    }
    Ok(())
}

fn validate_header_value(value: &str) -> Result<(), WsError> {
    if value.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f) {
        return Err(WsError::Handshake("invalid WebSocket header value"));
    }
    Ok(())
}

fn is_valid_ws_key(key: &str) -> bool {
    let bytes = key.as_bytes();
    if bytes.len() != 24 || bytes[22] != b'=' || bytes[23] != b'=' {
        return false;
    }
    bytes[..22]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'+' || *b == b'/')
}

fn base64_encode(data: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(data.len().div_ceil(3) * 4);
    for chunk in data.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied();
        let third = chunk.get(2).copied();
        encoded.push(char::from(ALPHABET[usize::from(first >> 2)]));
        encoded.push(char::from(
            ALPHABET[usize::from(((first & 0x03) << 4) | (second.unwrap_or(0) >> 4))],
        ));
        if let Some(second) = second {
            encoded.push(char::from(
                ALPHABET[usize::from(((second & 0x0f) << 2) | (third.unwrap_or(0) >> 6))],
            ));
        } else {
            encoded.push('=');
        }
        if let Some(third) = third {
            encoded.push(char::from(ALPHABET[usize::from(third & 0x3f)]));
        } else {
            encoded.push('=');
        }
    }
    encoded
}
