//! Request, response, and chunk serializers writing directly into caller-owned buffers.

use super::{ParseError, is_tchar};

/// Connection header behavior for [`serialize_response_head`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum ConnectionDirective {
    /// Rely on the HTTP version default (keep-alive for HTTP/1.1, close for HTTP/1.0).
    #[default]
    Default,
    /// Explicitly emit `Connection: keep-alive` when not already present (used for HTTP/1.0).
    KeepAlive,
    /// Explicitly emit `Connection: close` and strip `keep-alive` tokens from caller headers.
    Close,
}

/// Framing options for [`serialize_response_head`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResponseFraming {
    pub chunked: bool,
    pub head_request: bool,
    pub http10: bool,
    pub connection: ConnectionDirective,
}

/// Serialize an HTTP/1.1 request head into `out`, validating method, target, and headers.
pub(crate) fn serialize_request_head(
    out: &mut Vec<u8>,
    method: &str,
    target: &str,
    headers: &[(&str, &str)],
    body_len: Option<usize>,
    keep_alive: bool,
) -> Result<(), ParseError> {
    if method.is_empty() || !method.bytes().all(is_tchar) {
        return Err(ParseError::InvalidHeader("invalid HTTP request method"));
    }
    if target.is_empty() || target.bytes().any(|b| b <= 0x20 || b == 0x7f) {
        return Err(ParseError::InvalidHeader("invalid HTTP request target"));
    }
    validate_outgoing_headers(headers)?;
    out.extend_from_slice(method.as_bytes());
    out.push(b' ');
    out.extend_from_slice(target.as_bytes());
    out.extend_from_slice(b" HTTP/1.1\r\n");
    if !keep_alive && !has_str_connection_token(headers, "close") {
        out.extend_from_slice(b"Connection: close\r\n");
    }
    if let Some(len) = body_len {
        out.extend_from_slice(b"Content-Length: ");
        push_usize(out, len);
        out.extend_from_slice(b"\r\n");
    }
    for &(name, value) in headers {
        if body_len.is_some()
            && (name.eq_ignore_ascii_case("content-length")
                || name.eq_ignore_ascii_case("transfer-encoding"))
        {
            continue;
        }
        write_header_line(out, name, value);
    }
    out.extend_from_slice(b"\r\n");
    Ok(())
}

/// Serialize an HTTP/1.0 or HTTP/1.1 response head into `out`, validating status and headers.
pub(crate) fn serialize_response_head(
    out: &mut Vec<u8>,
    status: u16,
    headers: &[(&str, &str)],
    body_len: Option<usize>,
    framing: ResponseFraming,
) -> Result<(), ParseError> {
    if !(100..=599).contains(&status) {
        return Err(ParseError::InvalidStatus(status));
    }
    validate_outgoing_headers(headers)?;
    let version = if framing.http10 { "1.0" } else { "1.1" };
    out.extend_from_slice(b"HTTP/");
    out.extend_from_slice(version.as_bytes());
    out.push(b' ');
    push_usize(out, usize::from(status));
    out.push(b' ');
    out.extend_from_slice(reason_phrase(status).as_bytes());
    out.extend_from_slice(b"\r\n");
    let bodyless = (100..200).contains(&status) || status == 204 || status == 205 || status == 304;
    if status == 205 {
        out.extend_from_slice(b"Content-Length: 0\r\n");
    }
    let close = framing.connection == ConnectionDirective::Close;
    let http10_keep = framing.http10 && framing.connection == ConnectionDirective::KeepAlive;
    if close {
        out.extend_from_slice(b"Connection: close\r\n");
    }
    if http10_keep && !has_str_connection_token(headers, "keep-alive") {
        out.extend_from_slice(b"Connection: keep-alive\r\n");
    }
    if framing.chunked && !bodyless && !framing.head_request {
        out.extend_from_slice(b"transfer-encoding: chunked\r\n");
    } else if !bodyless && let Some(len) = body_len {
        out.extend_from_slice(b"Content-Length: ");
        push_usize(out, len);
        out.extend_from_slice(b"\r\n");
    }
    for &(name, value) in headers {
        if close && name.eq_ignore_ascii_case("connection") {
            let mut wrote_any = false;
            for token in value
                .split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty() && !t.eq_ignore_ascii_case("keep-alive"))
            {
                if wrote_any {
                    out.extend_from_slice(b", ");
                } else {
                    out.extend_from_slice(name.as_bytes());
                    out.extend_from_slice(b": ");
                    wrote_any = true;
                }
                out.extend_from_slice(token.as_bytes());
            }
            if wrote_any {
                out.extend_from_slice(b"\r\n");
            }
            continue;
        }
        if name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("transfer-encoding")
        {
            continue;
        }
        write_header_line(out, name, value);
    }
    out.extend_from_slice(b"\r\n");
    Ok(())
}

/// Append one RFC 9112 chunk frame to `out` (no-op when `data` is empty).
pub(crate) fn serialize_chunk(out: &mut Vec<u8>, data: &[u8]) {
    if data.is_empty() {
        return;
    }
    push_hex_usize(out, data.len());
    out.extend_from_slice(b"\r\n");
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
}

/// Append the RFC 9112 terminating zero-length chunk (`0\r\n\r\n`) to `out`.
pub(crate) fn serialize_final_chunk(out: &mut Vec<u8>) {
    out.extend_from_slice(b"0\r\n\r\n");
}

fn validate_outgoing_headers(headers: &[(&str, &str)]) -> Result<(), ParseError> {
    if headers.iter().any(|(name, value)| {
        name.is_empty()
            || !name.bytes().all(is_tchar)
            || value.bytes().any(|b| (b < 0x20 && b != b'\t') || b == 0x7f)
    }) {
        return Err(ParseError::InvalidHeader("invalid HTTP header"));
    }
    Ok(())
}

fn write_header_line(out: &mut Vec<u8>, name: &str, value: &str) {
    out.extend_from_slice(name.as_bytes());
    out.extend_from_slice(b": ");
    out.extend_from_slice(value.as_bytes());
    out.extend_from_slice(b"\r\n");
}

fn has_str_connection_token(headers: &[(&str, &str)], token: &str) -> bool {
    headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("connection")
            && value
                .split(',')
                .any(|part| part.trim().eq_ignore_ascii_case(token))
    })
}

fn push_usize(out: &mut Vec<u8>, mut val: usize) {
    let mut digits = [0u8; 20];
    let mut idx = digits.len();
    if val == 0 {
        out.push(b'0');
        return;
    }
    while val > 0 {
        idx -= 1;
        digits[idx] = b'0' + u8::try_from(val % 10).unwrap_or(0);
        val /= 10;
    }
    out.extend_from_slice(&digits[idx..]);
}

fn push_hex_usize(out: &mut Vec<u8>, mut val: usize) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut digits = [0u8; 16];
    let mut idx = digits.len();
    if val == 0 {
        out.push(b'0');
        return;
    }
    while val > 0 {
        idx -= 1;
        digits[idx] = HEX[val & 0xf];
        val >>= 4;
    }
    out.extend_from_slice(&digits[idx..]);
}

fn reason_phrase(status: u16) -> &'static str {
    match status {
        101 => "Switching Protocols",
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        205 => "Reset Content",
        301 => "Moved Permanently",
        302 => "Found",
        304 => "Not Modified",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        500 => "Internal Server Error",
        _ => "",
    }
}
