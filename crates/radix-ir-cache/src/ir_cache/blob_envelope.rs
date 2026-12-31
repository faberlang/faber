//! Versioned binary storage envelope for IR cache v2 blobs.
//!
//! Layout on disk for every v2 blob (`target/faber/ir/v2/blobs/` and `v2/outputs/blobs/`):
//!
//! | Offset | Size | Field                | Value / Semantics                                        |
//! |--------|------|----------------------|----------------------------------------------------------|
//! | `0..4` | 4    | `magic`              | `b"FBRB"`                                                |
//! | `4..6` | 2    | `version`            | `1_u16` (little-endian envelope schema version)          |
//! | `6`    | 1    | `codec`              | `0` = [`BlobCodec::Raw`], `1` = [`BlobCodec::Zstd`]      |
//! | `7`    | 1    | `flags`              | `0` (reserved; non-zero values fail closed)              |
//! | `8..16`| 8    | `uncompressed_len`   | `u64` LE logical byte length (`PayloadDigest::byte_len`) |
//! |`16..24`| 8    | `stored_payload_len` | `u64` LE exact byte length of the following payload      |
//! | `24..` | N    | `payload`            | Raw canonical bytes or single-frame Zstd payload         |
//!
//! Logical identity ([`super::PayloadDigest`]) is always computed over the **canonical
//! uncompressed bytes**, keeping manifests, keys, and deduplication codec-independent.
//!
//! Readers validate on-disk file length, header fields, and declared uncompressed length against
//! explicit [`BlobEnvelopeLimits`] *before* allocating any decode buffer, bound the Zstd window
//! log, enforce single-frame strict EOF (no truncation, no trailing bytes, no concatenated frames),
//! and verify decoded length equals `uncompressed_len`.

use std::fmt;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use zstd::stream::raw::{DParameter, Decoder as RawZstdDecoder, Operation};

/// Four-byte magic prefix identifying a v2 IR cache blob envelope.
pub const ENVELOPE_MAGIC: [u8; 4] = *b"FBRB";

/// Current binary envelope schema version.
pub const ENVELOPE_SCHEMA_VERSION: u16 = 1;

/// Fixed byte length of the v2 blob envelope header.
pub const ENVELOPE_HEADER_LEN: usize = 24;

/// Reserved flags byte value; readers reject any non-zero flag value.
pub const ENVELOPE_FLAGS_NONE: u8 = 0;

/// Zstd compression level selected by Q5 benchmarks (`docs/design/ir-cache-v2-blob-compression-q5.md`).
pub const ZSTD_COMPRESSION_LEVEL: i32 = 1;

/// Minimum raw byte length before attempting Zstd compression; smaller payloads always pass through
/// as [`BlobCodec::Raw`] because a Zstd frame header alone exceeds any realistic savings.
pub const MIN_COMPRESS_INPUT_BYTES: usize = 64;

/// Maximum Zstd decode window log (`2^27` = 128 MiB) enforced on every decode.
pub const MAX_ZSTD_WINDOW_LOG: u32 = 27;

/// Default maximum on-disk envelope byte length accepted by readers (256 MiB + header).
pub const DEFAULT_MAX_STORED_BYTES: u64 = 256 * 1024 * 1024 + ENVELOPE_HEADER_LEN as u64;

/// Default maximum declared uncompressed byte length accepted by readers (256 MiB).
pub const DEFAULT_MAX_UNCOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;

const DECODE_IN_BUFFER_LEN: usize = 16 * 1024;
const DECODE_OUT_BUFFER_LEN: usize = 16 * 1024;
const MAX_DECODE_VEC_PREALLOC: usize = 16 * 1024 * 1024;

/// Storage format used by a [`super::BlobStore`] instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BlobStorageFormat {
    /// Legacy v1 format: raw canonical bytes stored directly at `blobs/<shard>/<sha>.blob`.
    #[default]
    RawV1,
    /// v2 format: versioned `FBRB` header + `Raw` or `Zstd` level 1 payload.
    EnvelopeV2,
}

/// Payload codec tag recorded at byte offset `6` of the v2 envelope header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BlobCodec {
    /// Uncompressed canonical payload passthrough.
    Raw = 0,
    /// Single-frame Zstd-compressed payload (encoded at [`ZSTD_COMPRESSION_LEVEL`]).
    Zstd = 1,
}

impl BlobCodec {
    /// Decode a raw codec byte tag from an envelope header.
    ///
    /// # Errors
    ///
    /// Returns [`BlobEnvelopeError::UnknownCodec`] if `tag` is not a recognized codec tag.
    pub const fn from_tag(tag: u8) -> Result<Self, BlobEnvelopeError> {
        match tag {
            0 => Ok(Self::Raw),
            1 => Ok(Self::Zstd),
            other => Err(BlobEnvelopeError::UnknownCodec { tag: other }),
        }
    }

    /// Numeric tag stored in byte `6` of the envelope header.
    pub const fn tag(self) -> u8 {
        self as u8
    }

    /// Stable lowercase codec name for diagnostics and `doctor` output.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Raw => "raw",
            Self::Zstd => "zstd",
        }
    }
}

/// Parsed 24-byte header of a v2 blob envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlobEnvelopeHeader {
    /// Envelope schema version (must equal [`ENVELOPE_SCHEMA_VERSION`]).
    pub version: u16,
    /// Payload codec tag ([`BlobCodec::Raw`] or [`BlobCodec::Zstd`]).
    pub codec: BlobCodec,
    /// Reserved flags byte (must equal [`ENVELOPE_FLAGS_NONE`]).
    pub flags: u8,
    /// Logical byte length of the canonical uncompressed payload.
    pub uncompressed_len: u64,
    /// Exact byte length of the stored payload following the header.
    pub stored_payload_len: u64,
}

impl BlobEnvelopeHeader {
    /// Total expected on-disk file length (`ENVELOPE_HEADER_LEN + stored_payload_len`).
    pub const fn expected_file_len(&self) -> Option<u64> {
        (ENVELOPE_HEADER_LEN as u64).checked_add(self.stored_payload_len)
    }

    /// Encode this header into its canonical 24-byte little-endian representation.
    pub fn to_bytes(self) -> [u8; ENVELOPE_HEADER_LEN] {
        let mut out = [0_u8; ENVELOPE_HEADER_LEN];
        out[0..4].copy_from_slice(&ENVELOPE_MAGIC);
        out[4..6].copy_from_slice(&self.version.to_le_bytes());
        out[6] = self.codec.tag();
        out[7] = self.flags;
        out[8..16].copy_from_slice(&self.uncompressed_len.to_le_bytes());
        out[16..24].copy_from_slice(&self.stored_payload_len.to_le_bytes());
        out
    }
}

/// Pre-allocation byte bounds enforced when reading or verifying a v2 blob envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlobEnvelopeLimits {
    /// Maximum allowed on-disk envelope byte length (header + stored payload).
    pub max_stored_bytes: u64,
    /// Maximum allowed declared uncompressed payload byte length.
    pub max_uncompressed_bytes: u64,
}

impl Default for BlobEnvelopeLimits {
    fn default() -> Self {
        Self {
            max_stored_bytes: DEFAULT_MAX_STORED_BYTES,
            max_uncompressed_bytes: DEFAULT_MAX_UNCOMPRESSED_BYTES,
        }
    }
}

/// Typed validation, bounds, framing, or codec errors from the v2 blob envelope.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlobEnvelopeError {
    /// Envelope file ended before the 24-byte header completed.
    TruncatedHeader {
        /// Bytes observed before EOF.
        actual: usize,
    },
    /// First four bytes did not match [`ENVELOPE_MAGIC`].
    BadMagic {
        /// Magic bytes read from disk.
        found: [u8; 4],
    },
    /// Envelope schema version was not [`ENVELOPE_SCHEMA_VERSION`].
    UnsupportedVersion {
        /// Schema version read from disk.
        found: u16,
    },
    /// Codec byte was not a known [`BlobCodec`] tag.
    UnknownCodec {
        /// Unknown byte tag read from disk.
        tag: u8,
    },
    /// Reserved flags byte was non-zero.
    UnsupportedFlags {
        /// Non-zero flags value read from disk.
        flags: u8,
    },
    /// On-disk envelope byte length exceeded [`BlobEnvelopeLimits::max_stored_bytes`].
    StoredLengthTooLarge {
        /// On-disk file length observed.
        actual: u64,
        /// Configured upper bound.
        max: u64,
    },
    /// Header `uncompressed_len` exceeded [`BlobEnvelopeLimits::max_uncompressed_bytes`].
    UncompressedLengthTooLarge {
        /// Declared uncompressed byte length in header.
        declared: u64,
        /// Configured upper bound.
        max: u64,
    },
    /// On-disk file length did not equal `ENVELOPE_HEADER_LEN + stored_payload_len`.
    FileLengthMismatch {
        /// Length implied by header.
        expected: u64,
        /// Actual on-disk length.
        actual: u64,
    },
    /// [`BlobCodec::Raw`] header carried `stored_payload_len != uncompressed_len`.
    RawLengthMismatch {
        /// Declared `uncompressed_len`.
        uncompressed_len: u64,
        /// Declared `stored_payload_len`.
        stored_payload_len: u64,
    },
    /// Header `uncompressed_len` did not match the caller's expected [`super::PayloadDigest::byte_len`].
    ExpectedLengthMismatch {
        /// Expected logical byte length from digest.
        expected: u64,
        /// Declared uncompressed byte length in envelope header.
        declared: u64,
    },
    /// Payload stream ended before completing the header or compressed frame.
    TruncatedPayload {
        /// Explanation of the premature EOF.
        detail: String,
    },
    /// Extra bytes were present after the declared payload or single compressed frame.
    TrailingBytes {
        /// Explanation of the trailing data.
        detail: String,
    },
    /// Decompressed byte count differed from header `uncompressed_len`.
    DecodedLengthMismatch {
        /// Declared uncompressed byte length.
        expected: u64,
        /// Observed decoded byte length.
        actual: u64,
    },
    /// Codec encoder or decoder rejected the stream.
    CodecFailure {
        /// Short operation label (`compress` or `decompress`).
        operation: &'static str,
        /// Underlying codec error text.
        detail: String,
    },
    /// Underlying filesystem or reader I/O failure.
    Io {
        /// Error description.
        detail: String,
    },
}

impl fmt::Display for BlobEnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TruncatedHeader { actual } => write!(
                f,
                "truncated v2 blob envelope header: expected {ENVELOPE_HEADER_LEN} bytes, found {actual}"
            ),
            Self::BadMagic { found } => {
                write!(f, "invalid v2 blob envelope magic bytes: {found:02x?}")
            }
            Self::UnsupportedVersion { found } => write!(
                f,
                "unsupported v2 blob envelope version {found} (expected {ENVELOPE_SCHEMA_VERSION})"
            ),
            Self::UnknownCodec { tag } => {
                write!(f, "unknown v2 blob envelope codec tag {tag}")
            }
            Self::UnsupportedFlags { flags } => {
                write!(
                    f,
                    "unsupported non-zero v2 blob envelope flags 0x{flags:02x}"
                )
            }
            Self::StoredLengthTooLarge { actual, max } => write!(
                f,
                "v2 blob envelope stored size {actual} bytes exceeds bound {max} bytes"
            ),
            Self::UncompressedLengthTooLarge { declared, max } => write!(
                f,
                "v2 blob envelope declared uncompressed size {declared} bytes exceeds bound {max} bytes"
            ),
            Self::FileLengthMismatch { expected, actual } => write!(
                f,
                "v2 blob envelope file size mismatch: header expects {expected} bytes, found {actual}"
            ),
            Self::RawLengthMismatch {
                uncompressed_len,
                stored_payload_len,
            } => write!(
                f,
                "raw v2 blob envelope length mismatch: uncompressed_len={uncompressed_len}, stored_payload_len={stored_payload_len}"
            ),
            Self::ExpectedLengthMismatch { expected, declared } => write!(
                f,
                "v2 blob envelope declared uncompressed length {declared} differs from expected {expected}"
            ),
            Self::TruncatedPayload { detail } => {
                write!(f, "truncated v2 blob envelope payload: {detail}")
            }
            Self::TrailingBytes { detail } => {
                write!(f, "trailing bytes in v2 blob envelope: {detail}")
            }
            Self::DecodedLengthMismatch { expected, actual } => write!(
                f,
                "v2 blob envelope decoded length mismatch: expected {expected} bytes, decoded {actual}"
            ),
            Self::CodecFailure { operation, detail } => {
                write!(f, "v2 blob envelope {operation} failed: {detail}")
            }
            Self::Io { detail } => write!(f, "v2 blob envelope I/O error: {detail}"),
        }
    }
}

impl std::error::Error for BlobEnvelopeError {}

/// Pre-encoded v2 blob envelope ready for atomic publication and exact byte budgeting.
#[derive(Debug, Clone)]
pub struct PreparedV2Blob {
    /// Codec chosen for storage ([`BlobCodec::Zstd`] only when strictly smaller than raw).
    pub codec: BlobCodec,
    /// Full on-disk envelope bytes (`24-byte header + payload`).
    pub bytes: Vec<u8>,
}

impl PreparedV2Blob {
    /// Exact on-disk byte length of this envelope.
    pub fn stored_len(&self) -> u64 {
        self.bytes.len() as u64
    }
}

/// Encode canonical uncompressed `raw` bytes into a versioned v2 envelope.
///
/// Automatically chooses [`BlobCodec::Raw`] whenever `raw` is smaller than
/// [`MIN_COMPRESS_INPUT_BYTES`] or Zstd level 1 does not strictly shrink the payload.
///
/// # Errors
///
/// Returns [`BlobEnvelopeError::CodecFailure`] if the Zstd encoder reports an internal error.
pub fn encode_v2_envelope(raw: &[u8]) -> Result<PreparedV2Blob, BlobEnvelopeError> {
    let uncompressed_len = raw.len() as u64;
    let chosen = if raw.len() >= MIN_COMPRESS_INPUT_BYTES {
        let compressed = zstd::bulk::compress(raw, ZSTD_COMPRESSION_LEVEL).map_err(|error| {
            BlobEnvelopeError::CodecFailure {
                operation: "compress",
                detail: error.to_string(),
            }
        })?;
        if compressed.len() < raw.len() {
            Some(compressed)
        } else {
            None
        }
    } else {
        None
    };

    let (codec, payload) = match chosen {
        Some(compressed) => (BlobCodec::Zstd, compressed),
        None => (BlobCodec::Raw, Vec::new()),
    };
    let payload_slice = if codec == BlobCodec::Zstd {
        payload.as_slice()
    } else {
        raw
    };
    let header = BlobEnvelopeHeader {
        version: ENVELOPE_SCHEMA_VERSION,
        codec,
        flags: ENVELOPE_FLAGS_NONE,
        uncompressed_len,
        stored_payload_len: payload_slice.len() as u64,
    };
    let mut bytes = Vec::with_capacity(ENVELOPE_HEADER_LEN.saturating_add(payload_slice.len()));
    bytes.extend_from_slice(&header.to_bytes());
    bytes.extend_from_slice(payload_slice);
    Ok(PreparedV2Blob { codec, bytes })
}

/// Parse and structurally validate a 24-byte v2 blob envelope header.
///
/// # Errors
///
/// Returns [`BlobEnvelopeError`] on bad magic, unsupported version, unknown codec, non-zero flags,
/// or inconsistent raw payload lengths.
pub fn decode_v2_header(
    bytes: &[u8; ENVELOPE_HEADER_LEN],
) -> Result<BlobEnvelopeHeader, BlobEnvelopeError> {
    let found_magic: [u8; 4] = [bytes[0], bytes[1], bytes[2], bytes[3]];
    if found_magic != ENVELOPE_MAGIC {
        return Err(BlobEnvelopeError::BadMagic { found: found_magic });
    }
    let version = u16::from_le_bytes([bytes[4], bytes[5]]);
    if version != ENVELOPE_SCHEMA_VERSION {
        return Err(BlobEnvelopeError::UnsupportedVersion { found: version });
    }
    let codec = BlobCodec::from_tag(bytes[6])?;
    let flags = bytes[7];
    if flags != ENVELOPE_FLAGS_NONE {
        return Err(BlobEnvelopeError::UnsupportedFlags { flags });
    }
    let uncompressed_len = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    let stored_payload_len = u64::from_le_bytes([
        bytes[16], bytes[17], bytes[18], bytes[19], bytes[20], bytes[21], bytes[22], bytes[23],
    ]);
    if codec == BlobCodec::Raw && stored_payload_len != uncompressed_len {
        return Err(BlobEnvelopeError::RawLengthMismatch {
            uncompressed_len,
            stored_payload_len,
        });
    }
    Ok(BlobEnvelopeHeader {
        version,
        codec,
        flags,
        uncompressed_len,
        stored_payload_len,
    })
}

/// Validate envelope header and file length against explicit bounds before allocating any decode
/// buffer.
///
/// # Errors
///
/// Returns [`BlobEnvelopeError`] if stored or uncompressed lengths exceed bounds or disagree.
pub fn validate_v2_header_bounds(
    header: &BlobEnvelopeHeader,
    on_disk_len: u64,
    limits: BlobEnvelopeLimits,
    expected_uncompressed_len: Option<u64>,
) -> Result<(), BlobEnvelopeError> {
    if on_disk_len > limits.max_stored_bytes {
        return Err(BlobEnvelopeError::StoredLengthTooLarge {
            actual: on_disk_len,
            max: limits.max_stored_bytes,
        });
    }
    if header.uncompressed_len > limits.max_uncompressed_bytes {
        return Err(BlobEnvelopeError::UncompressedLengthTooLarge {
            declared: header.uncompressed_len,
            max: limits.max_uncompressed_bytes,
        });
    }
    if let Some(expected) = expected_uncompressed_len
        && header.uncompressed_len != expected
    {
        return Err(BlobEnvelopeError::ExpectedLengthMismatch {
            expected,
            declared: header.uncompressed_len,
        });
    }
    let Some(expected_file_len) = header.expected_file_len() else {
        return Err(BlobEnvelopeError::StoredLengthTooLarge {
            actual: u64::MAX,
            max: limits.max_stored_bytes,
        });
    };
    if on_disk_len != expected_file_len {
        return Err(BlobEnvelopeError::FileLengthMismatch {
            expected: expected_file_len,
            actual: on_disk_len,
        });
    }
    Ok(())
}

/// Inspect the 24-byte header and file-length consistency of a v2 blob file without decompressing.
///
/// # Errors
///
/// Returns [`BlobEnvelopeError`] if the file cannot be opened, is truncated, has an invalid header,
/// or fails [`BlobEnvelopeLimits::default`] bounds validation.
pub fn inspect_v2_envelope_file(path: &Path) -> Result<BlobEnvelopeHeader, BlobEnvelopeError> {
    let mut file = File::open(path).map_err(|error| BlobEnvelopeError::Io {
        detail: error.to_string(),
    })?;
    let on_disk_len = file
        .metadata()
        .map_err(|error| BlobEnvelopeError::Io {
            detail: error.to_string(),
        })?
        .len();
    let limits = BlobEnvelopeLimits::default();
    if on_disk_len > limits.max_stored_bytes {
        return Err(BlobEnvelopeError::StoredLengthTooLarge {
            actual: on_disk_len,
            max: limits.max_stored_bytes,
        });
    }
    let header = read_header(&mut file)?;
    validate_v2_header_bounds(&header, on_disk_len, limits, None)?;
    Ok(header)
}

/// Stream-decode and strictly validate a v2 blob envelope from `reader`.
///
/// Enforces pre-allocation bounds on both `on_disk_len` and `header.uncompressed_len`, single-frame
/// Zstd decoding with bounded window log, exact decoded byte count, and strict EOF (rejecting
/// truncated streams, trailing garbage bytes, and concatenated frames).
///
/// # Errors
///
/// Returns [`BlobEnvelopeError`] if header validation, bounds checks, decompression, length checks,
/// or EOF checks fail.
pub fn stream_decode_v2_reader(
    reader: &mut impl Read,
    on_disk_len: u64,
    limits: BlobEnvelopeLimits,
    expected_uncompressed_len: Option<u64>,
    mut on_chunk: impl FnMut(&[u8]),
) -> Result<BlobEnvelopeHeader, BlobEnvelopeError> {
    if on_disk_len > limits.max_stored_bytes {
        return Err(BlobEnvelopeError::StoredLengthTooLarge {
            actual: on_disk_len,
            max: limits.max_stored_bytes,
        });
    }
    let header = read_header(reader)?;
    validate_v2_header_bounds(&header, on_disk_len, limits, expected_uncompressed_len)?;

    match header.codec {
        BlobCodec::Raw => {
            decode_raw_stream(reader, &header, &mut on_chunk)?;
        }
        BlobCodec::Zstd => {
            decode_zstd_stream(reader, &header, &mut on_chunk)?;
        }
    }
    Ok(header)
}

/// Decode and strictly validate a v2 blob envelope into an owned byte buffer.
///
/// Pre-allocates at most `min(header.uncompressed_len, MAX_DECODE_VEC_PREALLOC)` bytes, and only
/// after `on_disk_len` and `header.uncompressed_len` pass `limits` and `expected_uncompressed_len`.
///
/// # Errors
///
/// Returns [`BlobEnvelopeError`] if header validation, bounds checks, decompression, length checks,
/// or EOF checks fail.
pub fn decode_v2_to_vec(
    reader: &mut impl Read,
    on_disk_len: u64,
    limits: BlobEnvelopeLimits,
    expected_uncompressed_len: Option<u64>,
) -> Result<(BlobEnvelopeHeader, Vec<u8>), BlobEnvelopeError> {
    // Reject oversized stored lengths and bad headers before allocating the output vector.
    if on_disk_len > limits.max_stored_bytes {
        return Err(BlobEnvelopeError::StoredLengthTooLarge {
            actual: on_disk_len,
            max: limits.max_stored_bytes,
        });
    }
    let header = read_header(reader)?;
    validate_v2_header_bounds(&header, on_disk_len, limits, expected_uncompressed_len)?;

    let prealloc = usize::try_from(header.uncompressed_len)
        .unwrap_or(MAX_DECODE_VEC_PREALLOC)
        .min(MAX_DECODE_VEC_PREALLOC);
    let mut output = Vec::with_capacity(prealloc);
    match header.codec {
        BlobCodec::Raw => {
            decode_raw_stream(reader, &header, &mut |chunk| {
                output.extend_from_slice(chunk)
            })?;
        }
        BlobCodec::Zstd => {
            decode_zstd_stream(reader, &header, &mut |chunk| {
                output.extend_from_slice(chunk)
            })?;
        }
    }
    Ok((header, output))
}

fn read_header(reader: &mut impl Read) -> Result<BlobEnvelopeHeader, BlobEnvelopeError> {
    let mut header_bytes = [0_u8; ENVELOPE_HEADER_LEN];
    let mut filled = 0_usize;
    while filled < ENVELOPE_HEADER_LEN {
        match reader.read(&mut header_bytes[filled..]) {
            Ok(0) => return Err(BlobEnvelopeError::TruncatedHeader { actual: filled }),
            Ok(n) => filled += n,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => {
                return Err(BlobEnvelopeError::Io {
                    detail: error.to_string(),
                });
            }
        }
    }
    decode_v2_header(&header_bytes)
}

fn decode_raw_stream(
    reader: &mut impl Read,
    header: &BlobEnvelopeHeader,
    on_chunk: &mut impl FnMut(&[u8]),
) -> Result<(), BlobEnvelopeError> {
    let mut buf = [0_u8; DECODE_IN_BUFFER_LEN];
    let mut total = 0_u64;
    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|error| BlobEnvelopeError::Io {
                detail: error.to_string(),
            })?;
        if n == 0 {
            break;
        }
        let next_total = total.saturating_add(n as u64);
        if next_total > header.uncompressed_len {
            return Err(BlobEnvelopeError::TrailingBytes {
                detail: format!(
                    "raw payload exceeded declared length {} bytes",
                    header.uncompressed_len
                ),
            });
        }
        on_chunk(&buf[..n]);
        total = next_total;
    }
    if total != header.uncompressed_len {
        return Err(BlobEnvelopeError::TruncatedPayload {
            detail: format!(
                "raw payload ended at {total} bytes (expected {})",
                header.uncompressed_len
            ),
        });
    }
    Ok(())
}

fn decode_zstd_stream(
    reader: &mut impl Read,
    header: &BlobEnvelopeHeader,
    on_chunk: &mut impl FnMut(&[u8]),
) -> Result<(), BlobEnvelopeError> {
    let mut decoder = RawZstdDecoder::new().map_err(|error| BlobEnvelopeError::CodecFailure {
        operation: "decompress",
        detail: error.to_string(),
    })?;
    decoder
        .set_parameter(DParameter::WindowLogMax(MAX_ZSTD_WINDOW_LOG))
        .map_err(|error| BlobEnvelopeError::CodecFailure {
            operation: "decompress",
            detail: error.to_string(),
        })?;

    let mut in_buf = [0_u8; DECODE_IN_BUFFER_LEN];
    let mut out_buf = [0_u8; DECODE_OUT_BUFFER_LEN];
    let mut in_pos = 0_usize;
    let mut in_len = 0_usize;
    let mut eof = false;
    let mut raw_bytes_read = 0_u64;
    let mut decoded_total = 0_u64;

    loop {
        if in_pos == in_len && !eof {
            let n = reader
                .read(&mut in_buf)
                .map_err(|error| BlobEnvelopeError::Io {
                    detail: error.to_string(),
                })?;
            if n == 0 {
                eof = true;
            } else {
                raw_bytes_read = raw_bytes_read.saturating_add(n as u64);
                if raw_bytes_read > header.stored_payload_len {
                    return Err(BlobEnvelopeError::TrailingBytes {
                        detail: format!(
                            "compressed payload exceeded declared stored_payload_len {}",
                            header.stored_payload_len
                        ),
                    });
                }
                in_pos = 0;
                in_len = n;
            }
        }

        let input_slice = &in_buf[in_pos..in_len];
        let status = decoder
            .run_on_buffers(input_slice, &mut out_buf)
            .map_err(|error| BlobEnvelopeError::CodecFailure {
                operation: "decompress",
                detail: error.to_string(),
            })?;
        in_pos += status.bytes_read;

        if status.bytes_written > 0 {
            let next_total = decoded_total.saturating_add(status.bytes_written as u64);
            if next_total > header.uncompressed_len {
                return Err(BlobEnvelopeError::DecodedLengthMismatch {
                    expected: header.uncompressed_len,
                    actual: next_total,
                });
            }
            on_chunk(&out_buf[..status.bytes_written]);
            decoded_total = next_total;
        }

        if status.remaining == 0 {
            if in_pos < in_len {
                return Err(BlobEnvelopeError::TrailingBytes {
                    detail: format!(
                        "{} unconsumed bytes follow end of zstd frame",
                        in_len - in_pos
                    ),
                });
            }
            let mut probe = [0_u8; 1];
            let extra = reader
                .read(&mut probe)
                .map_err(|error| BlobEnvelopeError::Io {
                    detail: error.to_string(),
                })?;
            if extra != 0 {
                return Err(BlobEnvelopeError::TrailingBytes {
                    detail: "unexpected data follows end of zstd frame".to_owned(),
                });
            }
            if raw_bytes_read != header.stored_payload_len {
                return Err(BlobEnvelopeError::TruncatedPayload {
                    detail: format!(
                        "compressed payload ended at {raw_bytes_read} bytes (expected {})",
                        header.stored_payload_len
                    ),
                });
            }
            if decoded_total != header.uncompressed_len {
                return Err(BlobEnvelopeError::DecodedLengthMismatch {
                    expected: header.uncompressed_len,
                    actual: decoded_total,
                });
            }
            return Ok(());
        }

        if status.bytes_read == 0 && status.bytes_written == 0 {
            if eof {
                return Err(BlobEnvelopeError::TruncatedPayload {
                    detail: format!(
                        "zstd frame ended prematurely after {raw_bytes_read} stored bytes"
                    ),
                });
            }
            return Err(BlobEnvelopeError::CodecFailure {
                operation: "decompress",
                detail: "zstd decoder made no progress".to_owned(),
            });
        }
    }
}

#[cfg(test)]
#[path = "blob_envelope_test.rs"]
mod blob_envelope_test;
