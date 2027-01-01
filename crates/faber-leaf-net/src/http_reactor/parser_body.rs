//! Incremental HTTP/1.1 body decoder supporting `Content-Length`, RFC 9112 chunked
//! transfer coding with extensions and trailers, and EOF-delimited responses.

use super::{BodyMode, HttpParserConfig, MAX_HEADERS, ParseError, is_tchar, strict_crlf};

/// Maximum permitted chunk-size line length including `\r\n`.
const MAX_CHUNK_LINE: usize = 64;

/// Step result yielded by [`HttpBodyDecoder::feed_body`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum BodyStep {
    /// Decoded raw body bytes (exact bytes, never lossy UTF-8).
    Chunk(Vec<u8>),
    /// Body decoding completed; bytes at `input[leftover_offset..]` belong to the next message.
    Done { leftover_offset: usize },
    /// More bytes from the transport are required to make progress.
    NeedMore,
}

#[derive(Clone, Debug)]
enum ChunkState {
    ChunkSizeLine { line_buf: Vec<u8> },
    ChunkData { remaining: usize },
    ChunkCrlf { got_cr: bool },
    Trailers { buf: Vec<u8>, scan_pos: usize },
    Done,
}

#[derive(Clone, Debug)]
enum DecoderState {
    Done,
    ContentLength { remaining: u64 },
    Chunked(ChunkState),
    UntilEof,
}

/// Exact incremental HTTP/1.1 body decoder preserving raw bytes and pipelined leftovers.
#[derive(Clone, Debug)]
pub(crate) struct HttpBodyDecoder {
    state: DecoderState,
    config: HttpParserConfig,
    decoded_bytes: usize,
}

impl HttpBodyDecoder {
    /// Construct a decoder matching the [`BodyMode`] returned by [`super::HttpHeadParser`].
    pub(crate) const fn new(mode: BodyMode, config: HttpParserConfig) -> Self {
        let state = match mode {
            BodyMode::None => DecoderState::Done,
            BodyMode::ContentLength(remaining) => DecoderState::ContentLength { remaining },
            BodyMode::Chunked => DecoderState::Chunked(ChunkState::ChunkSizeLine {
                line_buf: Vec::new(),
            }),
            BodyMode::UntilEof => DecoderState::UntilEof,
        };
        Self {
            state,
            config,
            decoded_bytes: 0,
        }
    }

    /// Feed bytes from `input[*offset..]`, advancing `*offset` by consumed bytes.
    pub(crate) fn feed_body(
        &mut self,
        input: &[u8],
        offset: &mut usize,
    ) -> Result<BodyStep, ParseError> {
        match &mut self.state {
            DecoderState::Done => Ok(BodyStep::Done {
                leftover_offset: *offset,
            }),
            DecoderState::ContentLength { remaining } => {
                if *remaining == 0 {
                    self.state = DecoderState::Done;
                    return Ok(BodyStep::Done {
                        leftover_offset: *offset,
                    });
                }
                let avail = input.len().saturating_sub(*offset);
                if avail == 0 {
                    return Ok(BodyStep::NeedMore);
                }
                let want = usize::try_from(*remaining).unwrap_or(avail).min(avail);
                let chunk = input[*offset..*offset + want].to_vec();
                *offset += want;
                *remaining -= want as u64;
                self.account_bytes(want)?;
                Ok(BodyStep::Chunk(chunk))
            }
            DecoderState::UntilEof => {
                let avail = input.len().saturating_sub(*offset);
                if avail == 0 {
                    return Ok(BodyStep::NeedMore);
                }
                let chunk = input[*offset..].to_vec();
                *offset = input.len();
                self.account_bytes(avail)?;
                Ok(BodyStep::Chunk(chunk))
            }
            DecoderState::Chunked(_) => self.step_chunked(input, offset),
        }
    }

    /// Convenience helper draining all currently available decoded bytes into `out`.
    ///
    /// Returns `Ok(Some(leftover_offset))` when body decoding finishes, or `Ok(None)` when
    /// more transport bytes are required.
    #[cfg(test)]
    pub(crate) fn push_and_collect(
        &mut self,
        input: &[u8],
        out: &mut Vec<u8>,
    ) -> Result<Option<usize>, ParseError> {
        let mut offset = 0;
        loop {
            match self.feed_body(input, &mut offset)? {
                BodyStep::Chunk(chunk) => out.extend_from_slice(&chunk),
                BodyStep::Done { leftover_offset } => return Ok(Some(leftover_offset)),
                BodyStep::NeedMore => return Ok(None),
            }
        }
    }

    fn account_bytes(&mut self, n: usize) -> Result<(), ParseError> {
        self.decoded_bytes = self.decoded_bytes.saturating_add(n);
        if self.decoded_bytes > self.config.max_body_bytes {
            return Err(ParseError::BodyTooLarge);
        }
        Ok(())
    }

    fn step_chunked(&mut self, input: &[u8], offset: &mut usize) -> Result<BodyStep, ParseError> {
        loop {
            let DecoderState::Chunked(state) = &mut self.state else {
                return Ok(BodyStep::Done {
                    leftover_offset: *offset,
                });
            };
            match state {
                ChunkState::Done => {
                    return Ok(BodyStep::Done {
                        leftover_offset: *offset,
                    });
                }
                ChunkState::ChunkSizeLine { line_buf } => {
                    if *offset >= input.len() {
                        return Ok(BodyStep::NeedMore);
                    }
                    let b = input[*offset];
                    *offset += 1;
                    line_buf.push(b);
                    if line_buf.len() > MAX_CHUNK_LINE {
                        return Err(ParseError::InvalidChunk("chunk size line too long"));
                    }
                    if b == b'\n' {
                        if !line_buf.ends_with(b"\r\n") {
                            return Err(ParseError::InvalidLineEndings);
                        }
                        let size = parse_chunk_size_line(&line_buf[..line_buf.len() - 2])?;
                        if size > self.config.max_body_bytes
                            || self.decoded_bytes.saturating_add(size) > self.config.max_body_bytes
                        {
                            return Err(ParseError::BodyTooLarge);
                        }
                        *state = if size == 0 {
                            ChunkState::Trailers {
                                buf: Vec::new(),
                                scan_pos: 0,
                            }
                        } else {
                            ChunkState::ChunkData { remaining: size }
                        };
                    }
                }
                ChunkState::ChunkData { remaining } => {
                    let avail = input.len().saturating_sub(*offset);
                    if avail == 0 {
                        return Ok(BodyStep::NeedMore);
                    }
                    let want = (*remaining).min(avail);
                    let chunk = input[*offset..*offset + want].to_vec();
                    *offset += want;
                    *remaining -= want;
                    if *remaining == 0 {
                        *state = ChunkState::ChunkCrlf { got_cr: false };
                    }
                    self.account_bytes(want)?;
                    return Ok(BodyStep::Chunk(chunk));
                }
                ChunkState::ChunkCrlf { got_cr } => {
                    if *offset >= input.len() {
                        return Ok(BodyStep::NeedMore);
                    }
                    let b = input[*offset];
                    *offset += 1;
                    if !*got_cr {
                        if b != b'\r' {
                            return Err(ParseError::InvalidChunk("missing CR after chunk data"));
                        }
                        *got_cr = true;
                    } else if b != b'\n' {
                        return Err(ParseError::InvalidChunk("missing LF after chunk data"));
                    } else {
                        *state = ChunkState::ChunkSizeLine {
                            line_buf: Vec::new(),
                        };
                    }
                }
                ChunkState::Trailers { buf, scan_pos } => {
                    if *offset >= input.len() {
                        return Ok(BodyStep::NeedMore);
                    }
                    let b = input[*offset];
                    *offset += 1;
                    buf.push(b);
                    if buf.len() > self.config.max_header_bytes {
                        return Err(ParseError::HeadersTooLarge);
                    }
                    if buf.len() == 1 && b == b'\n' {
                        return Err(ParseError::InvalidLineEndings);
                    }
                    if buf.len() == 2 && buf.as_slice() == b"\r\n" {
                        *state = ChunkState::Done;
                        return Ok(BodyStep::Done {
                            leftover_offset: *offset,
                        });
                    }
                    if buf.len() == 2 && buf[0] == b'\r' && b != b'\n' {
                        return Err(ParseError::InvalidLineEndings);
                    }
                    let start = (*scan_pos).saturating_sub(3);
                    if buf.len() >= 4 && buf[start..].windows(4).any(|w| w == b"\r\n\r\n") {
                        if !strict_crlf(buf) {
                            return Err(ParseError::InvalidLineEndings);
                        }
                        let mut parsed = [httparse::EMPTY_HEADER; MAX_HEADERS];
                        if !matches!(
                            httparse::parse_headers(buf, &mut parsed),
                            Ok(httparse::Status::Complete((used, _))) if used == buf.len()
                        ) {
                            return Err(ParseError::InvalidChunk("invalid HTTP trailers"));
                        }
                        *state = ChunkState::Done;
                        return Ok(BodyStep::Done {
                            leftover_offset: *offset,
                        });
                    }
                    *scan_pos = buf.len();
                }
            }
        }
    }
}

fn parse_chunk_size_line(line: &[u8]) -> Result<usize, ParseError> {
    let text = std::str::from_utf8(line)
        .map_err(|_| ParseError::InvalidChunk("non-UTF-8 chunk size line"))?;
    let size_part = text.split(';').next().unwrap_or("");
    if size_part.is_empty() || !size_part.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(ParseError::InvalidChunk("invalid chunk size"));
    }
    if !valid_chunk_extensions(text) {
        return Err(ParseError::InvalidChunk("invalid chunk extension"));
    }
    usize::from_str_radix(size_part, 16)
        .map_err(|_| ParseError::InvalidChunk("chunk size overflow"))
}

fn skip_ows(bytes: &[u8], pos: &mut usize) {
    while matches!(bytes.get(*pos), Some(b' ' | b'\t')) {
        *pos += 1;
    }
}

fn valid_chunk_extensions(line: &str) -> bool {
    let bytes = line.as_bytes();
    let mut pos = bytes.iter().position(|b| *b == b';').unwrap_or(bytes.len());
    while pos < bytes.len() {
        if bytes[pos] != b';' {
            return false;
        }
        pos += 1;
        skip_ows(bytes, &mut pos);
        let start = pos;
        while bytes.get(pos).is_some_and(|b| is_tchar(*b)) {
            pos += 1;
        }
        if pos == start {
            return false;
        }
        skip_ows(bytes, &mut pos);
        if bytes.get(pos) == Some(&b'=') {
            pos += 1;
            skip_ows(bytes, &mut pos);
            if bytes.get(pos) == Some(&b'"') {
                pos += 1;
                loop {
                    match bytes.get(pos).copied() {
                        Some(b'"') => {
                            pos += 1;
                            break;
                        }
                        Some(b'\\') => {
                            pos += 1;
                            match bytes.get(pos).copied() {
                                Some(b'\t' | b' ' | 0x21..=0x7e | 0x80..=0xff) => pos += 1,
                                _ => return false,
                            }
                        }
                        Some(b'\t' | b' ' | 0x21 | 0x23..=0x5b | 0x5d..=0x7e | 0x80..=0xff) => {
                            pos += 1;
                        }
                        _ => return false,
                    }
                }
            } else {
                let val_start = pos;
                while bytes.get(pos).is_some_and(|b| is_tchar(*b)) {
                    pos += 1;
                }
                if pos == val_start {
                    return false;
                }
            }
            skip_ows(bytes, &mut pos);
        }
        if pos < bytes.len() && bytes[pos] != b';' {
            return false;
        }
    }
    true
}
