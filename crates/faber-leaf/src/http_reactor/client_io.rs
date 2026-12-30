//! Low-level non-blocking socket/TLS read-write helpers, idle keep-alive probes,
//! HTTP request serialization, and error classification for the client reactor.

#[cfg(unix)]
mod unix_io {
    use crate::error::LeafErrorKind;
    use crate::http_reactor::parser::{ParseError, serialize_request_head};
    use crate::http_reactor::slab::ByteQueue;
    use crate::http_reactor::sys::{AsyncTlsStream, IoStep};
    use crate::http_reactor::ws_codec::WsError;
    use std::io;
    use std::os::unix::io::RawFd;

    /// Maximum bytes read from a plain socket per reactor tick.
    pub(crate) const READ_CHUNK_BYTES: usize = 16 * 1024;

    /// Non-blocking read from a raw Unix socket into `out`.
    pub(crate) fn read_plain(fd: RawFd, out: &mut Vec<u8>, max_bytes: usize) -> io::Result<IoStep> {
        let mut step = IoStep::default();
        let mut scratch = [0u8; 8192];
        while step.bytes < max_bytes {
            let want = (max_bytes - step.bytes).min(scratch.len());
            // SAFETY: `scratch[..want]` is valid writable stack storage.
            let n = unsafe { libc::read(fd, scratch.as_mut_ptr().cast(), want) };
            match n.cmp(&0) {
                std::cmp::Ordering::Greater => {
                    let count = usize::try_from(n).unwrap_or(0);
                    out.extend_from_slice(&scratch[..count]);
                    step.bytes += count;
                    if count < want {
                        break;
                    }
                }
                std::cmp::Ordering::Equal => {
                    step.eof = true;
                    break;
                }
                std::cmp::Ordering::Less => {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    if err.kind() == io::ErrorKind::WouldBlock
                        || err.raw_os_error() == Some(libc::EAGAIN)
                    {
                        step.would_block = true;
                        break;
                    }
                    return Err(err);
                }
            }
        }
        Ok(step)
    }

    /// Non-blocking write from `queue` to a raw Unix socket.
    pub(crate) fn write_plain(fd: RawFd, queue: &mut ByteQueue) -> io::Result<IoStep> {
        let mut step = IoStep::default();
        while !queue.is_empty() {
            let src = queue.readable();
            // SAFETY: `src` is valid readable memory for `src.len()` bytes.
            let n = unsafe { libc::write(fd, src.as_ptr().cast(), src.len()) };
            match n.cmp(&0) {
                std::cmp::Ordering::Greater => {
                    let count = usize::try_from(n).unwrap_or(0);
                    queue.consume(count);
                    step.bytes += count;
                }
                std::cmp::Ordering::Equal => {
                    return Err(io::Error::new(
                        io::ErrorKind::WriteZero,
                        "socket closed during write",
                    ));
                }
                std::cmp::Ordering::Less => {
                    let err = io::Error::last_os_error();
                    if err.kind() == io::ErrorKind::Interrupted {
                        continue;
                    }
                    if err.kind() == io::ErrorKind::WouldBlock
                        || err.raw_os_error() == Some(libc::EAGAIN)
                    {
                        step.would_block = true;
                        break;
                    }
                    return Err(err);
                }
            }
        }
        step.want_write = !queue.is_empty();
        Ok(step)
    }

    /// Read from either TLS or plain transport into `out`.
    pub(crate) fn read_transport(
        fd: RawFd,
        tls: Option<&mut AsyncTlsStream>,
        out: &mut Vec<u8>,
        max_bytes: usize,
    ) -> io::Result<IoStep> {
        match tls {
            Some(stream) => stream.drive_read(out, max_bytes),
            None => read_plain(fd, out, max_bytes),
        }
    }

    /// Write queued plaintext through either TLS or plain transport.
    pub(crate) fn write_transport(
        fd: RawFd,
        tls: Option<&mut AsyncTlsStream>,
        queue: &mut ByteQueue,
    ) -> io::Result<IoStep> {
        match tls {
            Some(stream) => stream.drive_write(queue),
            None => write_plain(fd, queue),
        }
    }

    /// Check whether an idle pooled keep-alive socket is still clean and reusable.
    ///
    /// Returns `false` if the peer has sent EOF, reset the connection, or delivered
    /// unexpected unread bytes (such as a TLS `close_notify` alert).
    pub(crate) fn is_idle_socket_alive(fd: RawFd) -> bool {
        let mut byte = [0u8; 1];
        // SAFETY: `byte` is valid 1-byte writable stack storage.
        let n = unsafe {
            libc::recv(
                fd,
                byte.as_mut_ptr().cast(),
                1,
                libc::MSG_PEEK | libc::MSG_DONTWAIT,
            )
        };
        if n == 0 {
            return false;
        }
        if n > 0 {
            return false;
        }
        let err = io::Error::last_os_error();
        err.kind() == io::ErrorKind::WouldBlock || err.raw_os_error() == Some(libc::EAGAIN)
    }

    /// Validate caller framing headers for a chunked streaming HTTP request.
    ///
    /// Rejects `Content-Length` and incompatible, repeated, or conflicting
    /// `Transfer-Encoding` headers case-insensitively. Returns `Ok(true)` when
    /// a single valid `Transfer-Encoding: chunked` declaration is present.
    pub(crate) fn validate_streaming_request_headers(
        headers: &[(String, String)],
    ) -> Result<bool, ParseError> {
        let mut has_chunked_te = false;
        for (name, value) in headers {
            if name.eq_ignore_ascii_case("content-length") {
                return Err(ParseError::InvalidHeader(
                    "streaming request controls body framing; Content-Length is not allowed",
                ));
            }
            if name.eq_ignore_ascii_case("transfer-encoding") {
                if has_chunked_te {
                    return Err(ParseError::InvalidHeader(
                        "duplicate Transfer-Encoding header in streaming request",
                    ));
                }
                let trimmed = value.trim_matches(|c| c == ' ' || c == '\t');
                if !trimmed.eq_ignore_ascii_case("chunked") {
                    return Err(ParseError::InvalidHeader(
                        "streaming request requires Transfer-Encoding: chunked",
                    ));
                }
                has_chunked_te = true;
            }
        }
        Ok(has_chunked_te)
    }

    /// Serialize a keep-alive HTTP/1.1 request head (plus optional fixed body) into `out`.
    pub(crate) fn encode_http_request(
        out: &mut Vec<u8>,
        method: &str,
        target: &str,
        host_header: &str,
        headers: &[(String, String)],
        body: &[u8],
        streaming_req: bool,
    ) -> Result<(), ParseError> {
        let has_host = headers
            .iter()
            .any(|(name, _)| name.eq_ignore_ascii_case("host"));
        let has_te = if streaming_req {
            validate_streaming_request_headers(headers)?
        } else {
            false
        };
        let mut header_refs: Vec<(&str, &str)> = Vec::with_capacity(headers.len() + 2);
        if !has_host {
            header_refs.push(("Host", host_header));
        }
        if streaming_req && !has_te {
            header_refs.push(("Transfer-Encoding", "chunked"));
        }
        for (name, value) in headers {
            header_refs.push((name.as_str(), value.as_str()));
        }
        let body_len = if streaming_req {
            None
        } else if !body.is_empty() || matches!(method, "POST" | "PUT" | "PATCH") {
            Some(body.len())
        } else {
            None
        };
        serialize_request_head(out, method, target, &header_refs, body_len, true)?;
        if !streaming_req && !body.is_empty() {
            out.extend_from_slice(body);
        }
        Ok(())
    }

    /// Convert raw header bytes to owned `(name, value)` strings using lossy UTF-8 only on headers.
    pub(crate) fn header_bytes_to_strings(
        headers: Vec<(String, Vec<u8>)>,
    ) -> Vec<(String, String)> {
        headers
            .into_iter()
            .map(|(name, value)| (name, String::from_utf8_lossy(&value).into_owned()))
            .collect()
    }

    /// Classify a host `io::Error` into the crate's stable `LeafErrorKind` spelling.
    pub(crate) fn classify_io_error(err: &io::Error) -> &'static str {
        let kind = match err.kind() {
            io::ErrorKind::TimedOut => LeafErrorKind::TimedOut,
            io::ErrorKind::ConnectionRefused => LeafErrorKind::ConnectionRefused,
            io::ErrorKind::ConnectionReset
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::UnexpectedEof => LeafErrorKind::ConnectionReset,
            io::ErrorKind::BrokenPipe | io::ErrorKind::WriteZero => LeafErrorKind::Closed,
            io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => {
                LeafErrorKind::InvalidArgument
            }
            _ => LeafErrorKind::Io,
        };
        kind.variant_name()
    }

    /// Classify an HTTP parser error into a stable error kind string.
    pub(crate) fn classify_parse_error(err: &ParseError) -> &'static str {
        match err {
            ParseError::HeadersTooLarge
            | ParseError::BodyTooLarge
            | ParseError::InvalidHeader(_)
            | ParseError::InvalidStatus(_) => LeafErrorKind::InvalidArgument.variant_name(),
            ParseError::InvalidLineEndings
            | ParseError::InvalidFraming(_)
            | ParseError::MalformedHead(_)
            | ParseError::InvalidChunk(_) => "Protocol",
        }
    }

    /// Classify a WebSocket codec/handshake error into a stable error kind string.
    pub(crate) fn classify_ws_error(err: &WsError) -> &'static str {
        match err {
            WsError::Handshake(_) => "Handshake",
            WsError::MessageTooLarge | WsError::InvalidFrame(_) => {
                LeafErrorKind::InvalidArgument.variant_name()
            }
            WsError::Protocol(_) | WsError::InvalidUtf8 => "Protocol",
        }
    }
}

#[cfg(unix)]
pub(crate) use unix_io::{
    READ_CHUNK_BYTES, classify_io_error, classify_parse_error, classify_ws_error,
    encode_http_request, header_bytes_to_strings, is_idle_socket_alive, read_transport,
    validate_streaming_request_headers, write_transport,
};
