//! Incremental O(n) HTTP/1.1 head parser, strict RFC 9112 framing validation,
//! and re-exports for body decoding and serialization.

#[path = "parser_body.rs"]
mod body;
#[path = "parser_serialize.rs"]
mod serialize;
#[cfg(test)]
#[path = "parser_test.rs"]
mod tests;

pub(crate) use body::{BodyStep, HttpBodyDecoder};
pub(crate) use serialize::{
    ConnectionDirective, ResponseFraming, serialize_chunk, serialize_final_chunk,
    serialize_request_head, serialize_response_head,
};

use std::fmt;

/// Default maximum HTTP header block size (64 KiB).
pub(crate) const DEFAULT_MAX_HEADER_BYTES: usize = 64 * 1024;
/// Default maximum decoded HTTP body size (1 MiB).
pub(crate) const DEFAULT_MAX_BODY_BYTES: usize = 1024 * 1024;
/// Stack-allocated header slot count passed to `httparse`.
pub(super) const MAX_HEADERS: usize = 64;

/// Configuration bounds applied by [`HttpHeadParser`] and [`HttpBodyDecoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HttpParserConfig {
    /// Maximum byte length of the HTTP head (including trailing `\r\n\r\n`).
    pub max_header_bytes: usize,
    /// Maximum byte length of the decoded HTTP body.
    pub max_body_bytes: usize,
}

impl Default for HttpParserConfig {
    fn default() -> Self {
        Self {
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            max_body_bytes: DEFAULT_MAX_BODY_BYTES,
        }
    }
}

/// Errors produced by incremental HTTP/1.1 parsing, decoding, or serialization.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ParseError {
    /// Header section exceeded `max_header_bytes`.
    HeadersTooLarge,
    /// Decoded body exceeded `max_body_bytes`.
    BodyTooLarge,
    /// Request or trailer line endings contained bare CR or bare LF.
    InvalidLineEndings,
    /// Unsupported HTTP version or invalid framing header combination.
    InvalidFraming(&'static str),
    /// Malformed request line, status line, or header field.
    MalformedHead(&'static str),
    /// Malformed chunk size line, extension, terminator, or trailers.
    InvalidChunk(&'static str),
    /// Invalid outgoing request method, target, or header.
    InvalidHeader(&'static str),
    /// Response status code outside `100..=599`.
    InvalidStatus(u16),
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HeadersTooLarge => f.write_str("HTTP headers exceed max_header_bytes"),
            Self::BodyTooLarge => f.write_str("HTTP body exceeds max_body_bytes"),
            Self::InvalidLineEndings => f.write_str("invalid HTTP line endings (expected CRLF)"),
            Self::InvalidFraming(msg)
            | Self::MalformedHead(msg)
            | Self::InvalidChunk(msg)
            | Self::InvalidHeader(msg) => f.write_str(msg),
            Self::InvalidStatus(code) => write!(f, "invalid HTTP response status: {code}"),
        }
    }
}

impl std::error::Error for ParseError {}

/// Body framing determined from parsed HTTP headers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BodyMode {
    /// Message carries no body (e.g., GET without framing, HEAD/1xx/204/304 response).
    None,
    /// Fixed-length body delimited by `Content-Length`.
    ContentLength(u64),
    /// RFC 9112 `Transfer-Encoding: chunked` body.
    Chunked,
    /// Response body delimited by connection EOF.
    UntilEof,
}

/// Parsed HTTP/1.1 request head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedRequestHead {
    /// HTTP minor version (`0` for HTTP/1.0, `1` for HTTP/1.1).
    pub version: u8,
    /// Request method (e.g. `GET`, `POST`).
    pub method: String,
    /// Request target (origin-form path + query, etc.).
    pub target: String,
    /// Header name/value pairs in wire order preserving exact raw byte values.
    pub headers: Vec<(String, Vec<u8>)>,
    /// Determined body framing for this request.
    pub body_mode: BodyMode,
    /// Whether the connection may be kept alive after this request.
    pub keep_alive: bool,
}

/// Parsed HTTP/1.1 response head.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ParsedResponseHead {
    /// HTTP minor version (`0` for HTTP/1.0, `1` for HTTP/1.1).
    pub version: u8,
    /// Response status code (`100..=599`).
    pub status: u16,
    /// Header name/value pairs in wire order preserving exact raw byte values.
    pub headers: Vec<(String, Vec<u8>)>,
    /// Determined body framing for this response.
    pub body_mode: BodyMode,
    /// Whether the connection may be kept alive after this response.
    pub keep_alive: bool,
}

/// Incremental HTTP/1.1 head boundary scanner.
///
/// Tracks `scan_pos` monotonically so partial reads never re-scan previously inspected bytes.
#[derive(Clone, Debug)]
pub(crate) struct HttpHeadParser {
    config: HttpParserConfig,
    scan_pos: usize,
}

impl HttpHeadParser {
    /// Create a new head parser with the supplied bounds.
    pub(crate) const fn new(config: HttpParserConfig) -> Self {
        Self {
            config,
            scan_pos: 0,
        }
    }

    /// Reset the monotonic scanner offset before parsing a new message on a reused connection.
    pub(crate) const fn reset(&mut self) {
        self.scan_pos = 0;
    }

    /// Scan `buf` incrementally for the `\r\n\r\n` terminator.
    ///
    /// Returns `Ok(Some(header_end))` pointing immediately after `\r\n\r\n`,
    /// or `Ok(None)` when more bytes are required. Never re-scans already checked bytes.
    pub(crate) fn scan_head_end(&mut self, buf: &[u8]) -> Result<Option<usize>, ParseError> {
        let start = self.scan_pos.saturating_sub(3);
        let slice = &buf[start..];
        if let Some(rel) = slice.windows(4).position(|w| w == b"\r\n\r\n") {
            let end = start + rel + 4;
            if end > self.config.max_header_bytes {
                return Err(ParseError::HeadersTooLarge);
            }
            self.scan_pos = 0;
            return Ok(Some(end));
        }
        if buf.len() > self.config.max_header_bytes {
            return Err(ParseError::HeadersTooLarge);
        }
        self.scan_pos = buf.len();
        Ok(None)
    }

    /// Incrementally scan and parse an HTTP/1.1 request head.
    ///
    /// Returns `Ok(Some((head, header_end)))` on completion; bytes at `buf[header_end..]`
    /// belong to the request body or a pipelined subsequent request.
    pub(crate) fn parse_request(
        &mut self,
        buf: &[u8],
    ) -> Result<Option<(ParsedRequestHead, usize)>, ParseError> {
        let Some(end) = self.scan_head_end(buf)? else {
            return Ok(None);
        };
        let head_bytes = &buf[..end];
        if !strict_crlf(head_bytes) {
            return Err(ParseError::InvalidLineEndings);
        }
        let mut parsed_headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
        let mut req = httparse::Request::new(&mut parsed_headers);
        match req.parse(head_bytes) {
            Ok(httparse::Status::Complete(_)) => {}
            _ => return Err(ParseError::MalformedHead("malformed HTTP request")),
        }
        let Some(version @ (0 | 1)) = req.version else {
            return Err(ParseError::InvalidFraming("unsupported HTTP version"));
        };
        let method = req
            .method
            .ok_or(ParseError::MalformedHead("missing request method"))?
            .to_owned();
        let target = req
            .path
            .ok_or(ParseError::MalformedHead("missing request target"))?
            .to_owned();
        let headers = collect_raw_headers(req.headers);
        let body_mode = validate_request_framing(version, &headers, self.config.max_body_bytes)?;
        let keep_alive = method != "CONNECT"
            && !has_connection_token(&headers, "close")
            && (version == 1 || has_connection_token(&headers, "keep-alive"));
        Ok(Some((
            ParsedRequestHead {
                version,
                method,
                target,
                headers,
                body_mode,
                keep_alive,
            },
            end,
        )))
    }

    /// Incrementally scan and parse an HTTP/1.1 response head.
    ///
    /// Pass `is_head_request = true` for responses to `HEAD` requests so body framing is
    /// suppressed per RFC 9112 §6.3.
    pub(crate) fn parse_response(
        &mut self,
        buf: &[u8],
        is_head_request: bool,
    ) -> Result<Option<(ParsedResponseHead, usize)>, ParseError> {
        let Some(end) = self.scan_head_end(buf)? else {
            return Ok(None);
        };
        let head_bytes = &buf[..end];
        if !strict_crlf(head_bytes) {
            return Err(ParseError::InvalidLineEndings);
        }
        let mut parsed_headers = [httparse::EMPTY_HEADER; MAX_HEADERS];
        let mut resp = httparse::Response::new(&mut parsed_headers);
        match resp.parse(head_bytes) {
            Ok(httparse::Status::Complete(_)) => {}
            _ => return Err(ParseError::MalformedHead("malformed HTTP response")),
        }
        let Some(version @ (0 | 1)) = resp.version else {
            return Err(ParseError::InvalidFraming("unsupported HTTP version"));
        };
        let status = resp
            .code
            .filter(|c| (100..=599).contains(c))
            .ok_or(ParseError::MalformedHead("invalid HTTP status code"))?;
        let headers = collect_raw_headers(resp.headers);
        let body_mode = determine_response_body(
            version,
            status,
            is_head_request,
            &headers,
            self.config.max_body_bytes,
        )?;
        let keep_alive = !matches!(body_mode, BodyMode::UntilEof)
            && !has_connection_token(&headers, "close")
            && (version == 1 || has_connection_token(&headers, "keep-alive"));
        Ok(Some((
            ParsedResponseHead {
                version,
                status,
                headers,
                body_mode,
                keep_alive,
            },
            end,
        )))
    }
}

pub(super) fn is_tchar(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b)
}

pub(super) fn strict_crlf(bytes: &[u8]) -> bool {
    bytes.iter().enumerate().all(|(i, &b)| match b {
        b'\r' => bytes.get(i + 1) == Some(&b'\n'),
        b'\n' => i > 0 && bytes[i - 1] == b'\r',
        _ => true,
    })
}

fn collect_raw_headers(headers: &[httparse::Header<'_>]) -> Vec<(String, Vec<u8>)> {
    headers
        .iter()
        .map(|h| (h.name.to_owned(), h.value.to_vec()))
        .collect()
}

fn validate_request_framing(
    version: u8,
    headers: &[(String, Vec<u8>)],
    max_body_bytes: usize,
) -> Result<BodyMode, ParseError> {
    let mut content_length: Option<u64> = None;
    let mut has_cl = false;
    let mut has_te = false;
    for (name, val) in headers {
        if name.eq_ignore_ascii_case("content-length") {
            if has_cl {
                return Err(ParseError::InvalidFraming(
                    "duplicate Content-Length header",
                ));
            }
            has_cl = true;
            let text = std::str::from_utf8(val)
                .map_err(|_| ParseError::InvalidFraming("malformed Content-Length"))?;
            if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
                return Err(ParseError::InvalidFraming("malformed Content-Length"));
            }
            let parsed = text
                .parse::<u64>()
                .map_err(|_| ParseError::InvalidFraming("Content-Length overflow"))?;
            if usize::try_from(parsed).unwrap_or(usize::MAX) > max_body_bytes {
                return Err(ParseError::BodyTooLarge);
            }
            content_length = Some(parsed);
        } else if name.eq_ignore_ascii_case("transfer-encoding") {
            if version == 0 {
                return Err(ParseError::InvalidFraming(
                    "Transfer-Encoding forbidden in HTTP/1.0",
                ));
            }
            if has_te {
                return Err(ParseError::InvalidFraming(
                    "duplicate Transfer-Encoding header",
                ));
            }
            has_te = true;
            let text = std::str::from_utf8(val)
                .map_err(|_| ParseError::InvalidFraming("unsupported Transfer-Encoding"))?;
            if !text.trim().eq_ignore_ascii_case("chunked") {
                return Err(ParseError::InvalidFraming("unsupported Transfer-Encoding"));
            }
        }
    }
    if has_cl && has_te {
        return Err(ParseError::InvalidFraming(
            "conflicting Content-Length and Transfer-Encoding",
        ));
    }
    if has_te {
        Ok(BodyMode::Chunked)
    } else if let Some(len) = content_length {
        Ok(if len == 0 {
            BodyMode::None
        } else {
            BodyMode::ContentLength(len)
        })
    } else {
        Ok(BodyMode::None)
    }
}

fn resolve_response_transfer_codings(
    version: u8,
    headers: &[(String, Vec<u8>)],
) -> Result<Option<BodyMode>, ParseError> {
    let mut saw_chunked = false;
    for (name, val) in headers {
        if !name.eq_ignore_ascii_case("transfer-encoding") {
            continue;
        }
        if version != 1 {
            return Err(ParseError::InvalidFraming(
                "Transfer-Encoding forbidden in HTTP/1.0",
            ));
        }
        let text = std::str::from_utf8(val)
            .map_err(|_| ParseError::InvalidFraming("invalid Transfer-Encoding"))?;
        for raw_part in text.split(',') {
            let coding = raw_part.trim_matches([' ', '\t']);
            if coding.is_empty() || !coding.bytes().all(is_tchar) {
                return Err(ParseError::InvalidFraming("malformed Transfer-Encoding"));
            }
            if coding.eq_ignore_ascii_case("chunked") {
                if saw_chunked {
                    return Err(ParseError::InvalidFraming(
                        "duplicate chunked Transfer-Encoding",
                    ));
                }
                saw_chunked = true;
            } else if saw_chunked {
                return Err(ParseError::InvalidFraming(
                    "chunked Transfer-Encoding must be final",
                ));
            } else {
                return Err(ParseError::InvalidFraming("unsupported Transfer-Encoding"));
            }
        }
    }
    Ok(saw_chunked.then_some(BodyMode::Chunked))
}

fn determine_response_body(
    version: u8,
    status: u16,
    is_head_request: bool,
    headers: &[(String, Vec<u8>)],
    max_body_bytes: usize,
) -> Result<BodyMode, ParseError> {
    if is_head_request || (100..200).contains(&status) || status == 204 || status == 304 {
        return Ok(BodyMode::None);
    }
    let te_mode = resolve_response_transfer_codings(version, headers)?;
    let mut content_length: Option<u64> = None;
    for (name, val) in headers {
        if !name.eq_ignore_ascii_case("content-length") {
            continue;
        }
        let text = std::str::from_utf8(val)
            .map_err(|_| ParseError::InvalidFraming("malformed Content-Length"))?;
        let trimmed = text.trim();
        if trimmed.is_empty() || !trimmed.bytes().all(|b| b.is_ascii_digit()) {
            return Err(ParseError::InvalidFraming("malformed Content-Length"));
        }
        let parsed = trimmed
            .parse::<u64>()
            .map_err(|_| ParseError::InvalidFraming("Content-Length overflow"))?;
        if let Some(prev) = content_length
            && prev != parsed
        {
            return Err(ParseError::InvalidFraming(
                "conflicting Content-Length headers",
            ));
        }
        content_length = Some(parsed);
    }
    if let Some(mode) = te_mode {
        if content_length.is_some() {
            return Err(ParseError::InvalidFraming(
                "conflicting Content-Length and Transfer-Encoding",
            ));
        }
        return Ok(mode);
    }
    if let Some(len) = content_length {
        if usize::try_from(len).unwrap_or(usize::MAX) > max_body_bytes {
            return Err(ParseError::BodyTooLarge);
        }
        return Ok(if len == 0 {
            BodyMode::None
        } else {
            BodyMode::ContentLength(len)
        });
    }
    Ok(BodyMode::UntilEof)
}

fn has_connection_token(headers: &[(String, Vec<u8>)], token: &str) -> bool {
    headers.iter().any(|(name, value)| {
        name.eq_ignore_ascii_case("connection")
            && std::str::from_utf8(value).is_ok_and(|text| {
                text.split(',')
                    .any(|part| part.trim().eq_ignore_ascii_case(token))
            })
    })
}
