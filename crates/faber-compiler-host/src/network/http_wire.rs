//! Minimal bounded HTTP/1.1 request parser and response writer for the local
//! agent HTTP test server.

use super::validate_header_pair;
use std::io::{Read, Write};
use std::net::TcpStream;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_REQUEST_BODY_BYTES: usize = 1024 * 1024;

pub(super) struct ParsedHttpRequest {
    pub(super) method: String,
    pub(super) path: String,
    pub(super) headers: Vec<(String, String)>,
    pub(super) body: String,
}

pub(super) fn read_http_request(
    stream: &mut TcpStream,
) -> Result<ParsedHttpRequest, (u16, String)> {
    let mut buf = Vec::with_capacity(1024);
    let mut chunk = [0_u8; 4096];
    let header_end = loop {
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() >= MAX_HEADER_BYTES {
            return Err((431, "request headers too large".to_owned()));
        }
        let n = stream
            .read(&mut chunk)
            .map_err(|err| (400, format!("read error: {err}")))?;
        if n == 0 {
            return Err((400, "unexpected EOF before HTTP headers".to_owned()));
        }
        buf.extend_from_slice(&chunk[..n]);
    };

    let head_str = std::str::from_utf8(&buf[..header_end])
        .map_err(|_| (400, "invalid UTF-8 in HTTP request head".to_owned()))?;
    let mut lines = head_str.split("\r\n");
    let request_line = lines
        .next()
        .ok_or_else(|| (400, "empty HTTP request line".to_owned()))?;
    let mut parts = request_line.split_whitespace();
    let method = parts
        .next()
        .ok_or_else(|| (400, "missing HTTP method".to_owned()))?
        .to_ascii_uppercase();
    let path = parts
        .next()
        .ok_or_else(|| (400, "missing HTTP target".to_owned()))?
        .to_owned();

    let mut headers = Vec::new();
    let mut content_length: Option<usize> = None;
    let mut is_chunked = false;
    for line in lines {
        if line.is_empty() {
            continue;
        }
        let Some((name, val)) = line.split_once(':') else {
            continue;
        };
        let name = name.trim().to_owned();
        let val = val.trim().to_owned();
        if name.eq_ignore_ascii_case("content-length") {
            let parsed = val
                .parse::<usize>()
                .map_err(|_| (400, "invalid Content-Length header".to_owned()))?;
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            && val.to_ascii_lowercase().contains("chunked")
        {
            is_chunked = true;
        }
        headers.push((name, val));
    }

    let body_start = header_end + 4;
    let mut body_bytes = buf[body_start..].to_vec();
    if is_chunked {
        body_bytes = read_chunked_body(stream, body_bytes)?;
    } else if let Some(len) = content_length {
        if len > MAX_REQUEST_BODY_BYTES {
            return Err((413, "request body exceeds 1 MiB limit".to_owned()));
        }
        while body_bytes.len() < len {
            let need = (len - body_bytes.len()).min(chunk.len());
            let n = stream
                .read(&mut chunk[..need])
                .map_err(|err| (400, format!("body read error: {err}")))?;
            if n == 0 {
                break;
            }
            body_bytes.extend_from_slice(&chunk[..n]);
        }
        body_bytes.truncate(len);
    }

    Ok(ParsedHttpRequest {
        method,
        path,
        headers,
        body: String::from_utf8_lossy(&body_bytes).into_owned(),
    })
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn read_chunked_body(stream: &mut TcpStream, mut raw: Vec<u8>) -> Result<Vec<u8>, (u16, String)> {
    let mut decoded = Vec::new();
    let mut cursor = 0_usize;
    let mut tmp = [0_u8; 4096];
    loop {
        while find_crlf(&raw[cursor..]).is_none() {
            let n = stream
                .read(&mut tmp)
                .map_err(|err| (400, format!("chunked read error: {err}")))?;
            if n == 0 {
                return Err((400, "unexpected EOF in chunked body".to_owned()));
            }
            raw.extend_from_slice(&tmp[..n]);
            if raw.len() > MAX_REQUEST_BODY_BYTES + 4096 {
                return Err((413, "chunked request body exceeds 1 MiB limit".to_owned()));
            }
        }
        let line_len = find_crlf(&raw[cursor..]).unwrap_or(0);
        let size_line = std::str::from_utf8(&raw[cursor..cursor + line_len])
            .map_err(|_| (400, "invalid chunk size".to_owned()))?;
        let size_hex = size_line.split(';').next().unwrap_or("").trim();
        let size = usize::from_str_radix(size_hex, 16)
            .map_err(|_| (400, "malformed hex chunk size".to_owned()))?;
        cursor += line_len + 2;
        if size == 0 {
            return Ok(decoded);
        }
        if decoded.len().saturating_add(size) > MAX_REQUEST_BODY_BYTES {
            return Err((413, "chunked request body exceeds 1 MiB limit".to_owned()));
        }
        while raw.len() < cursor + size + 2 {
            let n = stream
                .read(&mut tmp)
                .map_err(|err| (400, format!("chunked read error: {err}")))?;
            if n == 0 {
                return Err((400, "unexpected EOF in chunk payload".to_owned()));
            }
            raw.extend_from_slice(&tmp[..n]);
        }
        decoded.extend_from_slice(&raw[cursor..cursor + size]);
        cursor += size + 2;
    }
}

fn find_crlf(slice: &[u8]) -> Option<usize> {
    slice.windows(2).position(|w| w == b"\r\n")
}

pub(super) fn write_simple_response(
    mut stream: TcpStream,
    status: u16,
    headers: &[(String, String)],
    body: &str,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        _ => "Status",
    };
    let mut head = format!("HTTP/1.1 {status} {reason}\r\n");
    for (name, val) in headers {
        if name.eq_ignore_ascii_case("content-length")
            || name.eq_ignore_ascii_case("connection")
            || name.eq_ignore_ascii_case("transfer-encoding")
        {
            continue;
        }
        if validate_header_pair(name, val).is_ok() {
            head.push_str(name);
            head.push_str(": ");
            head.push_str(val);
            head.push_str("\r\n");
        }
    }
    head.push_str("Content-Length: ");
    head.push_str(&body.len().to_string());
    head.push_str("\r\nConnection: close\r\n\r\n");
    stream.write_all(head.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body.as_bytes())?;
    }
    stream.flush()
}
