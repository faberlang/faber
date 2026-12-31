//! Versioned binary (`FBHM` v1) plain-host MIR payload codec backed by `postcard`.
//!
//! Stores a self-contained schema-4 [`radix_mir::sexp::serde_codec::ArenaDocument`]
//! behind a fixed 16-byte header (`magic`, `format_version`, `mir_schema_version`).
//! Any legacy text S-exp payload, wrong version, wrong schema, truncated buffer, or
//! trailing garbage fails closed before entering MIR validation.

use super::HOST_MIR_WIRE_SCHEMA_VERSION;

/// Four-byte magic prefix identifying binary plain-host MIR cache payloads.
pub const HOST_MIR_BINARY_MAGIC: &[u8; 4] = b"FBHM";

/// Format version of the binary plain-host MIR payload header.
pub const HOST_MIR_BINARY_FORMAT_VERSION: u32 = 1;

const HOST_MIR_BINARY_HEADER_LEN: usize = 16;

/// Encode a validated MIR program and its context as a versioned binary `FBHM` v1 payload.
///
/// # Errors
///
/// Returns a descriptive error string when `postcard` serialization fails.
#[cfg(feature = "package-mir")]
pub fn encode_binary_host_mir_bytes(
    program: &radix_mir::MirProgram,
    context: &radix_mir::MirValidationContext<'_>,
) -> Result<Vec<u8>, String> {
    let doc = radix_mir::sexp::serde_codec::ArenaDocumentRef::capture(program, context);
    let body = postcard::to_allocvec(&doc)
        .map_err(|error| format!("encode binary host MIR payload: {error}"))?;
    let mut out = Vec::with_capacity(HOST_MIR_BINARY_HEADER_LEN + body.len());
    out.extend_from_slice(HOST_MIR_BINARY_MAGIC);
    out.extend_from_slice(&HOST_MIR_BINARY_FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&HOST_MIR_WIRE_SCHEMA_VERSION.to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

/// Decode and fully validate a versioned binary `FBHM` v1 plain-host MIR payload.
///
/// Rejects wrong magic (including legacy text S-exp documents), mismatched format or
/// MIR wire schema version, truncated payloads, trailing garbage bytes, invalid
/// arenas/metadata, out-of-range references, missing symbol tables, and invalid MIR.
///
/// # Errors
///
/// Returns a descriptive error string when any validation gate fails.
#[cfg(feature = "package-mir")]
pub fn decode_binary_host_mir_bytes(
    bytes: &[u8],
) -> Result<radix_mir::ValidatedMir<'static>, String> {
    if bytes.len() < HOST_MIR_BINARY_HEADER_LEN {
        return Err(format!(
            "binary host MIR payload too short: {} bytes (expected at least {HOST_MIR_BINARY_HEADER_LEN})",
            bytes.len()
        ));
    }
    if &bytes[..4] != HOST_MIR_BINARY_MAGIC {
        return Err("invalid binary host MIR magic header".to_owned());
    }
    let format_version = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]);
    if format_version != HOST_MIR_BINARY_FORMAT_VERSION {
        return Err(format!(
            "unsupported binary host MIR format version {format_version} (expected {HOST_MIR_BINARY_FORMAT_VERSION})"
        ));
    }
    let schema_version = u64::from_le_bytes([
        bytes[8], bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15],
    ]);
    if schema_version != HOST_MIR_WIRE_SCHEMA_VERSION {
        return Err(format!(
            "unsupported binary host MIR schema version {schema_version} (expected {HOST_MIR_WIRE_SCHEMA_VERSION})"
        ));
    }
    let (doc, rest): (radix_mir::sexp::serde_codec::ArenaDocument, &[u8]) =
        postcard::take_from_bytes(&bytes[HOST_MIR_BINARY_HEADER_LEN..])
            .map_err(|error| format!("decode binary host MIR payload: {error}"))?;
    if !rest.is_empty() {
        return Err(format!(
            "binary host MIR payload has {} trailing byte(s)",
            rest.len()
        ));
    }
    let validated = doc
        .into_validated_mir()
        .map_err(|error| format!("invalid binary schema-4 MIR: {error}"))?;
    if validated.validation().interner.as_interner().is_none() {
        return Err(
            "binary schema-4 MIR document omitted required embedded symbol table".to_owned(),
        );
    }
    Ok(validated)
}

/// Validate a binary `FBHM` v1 plain-host MIR payload without returning the decoded MIR.
///
/// # Errors
///
/// Returns a descriptive error string when decoding or validation fails.
#[cfg(feature = "package-mir")]
pub fn validate_binary_host_mir_bytes(bytes: &[u8]) -> Result<(), String> {
    decode_binary_host_mir_bytes(bytes).map(|_| ())
}

/// Decode and validate a binary `FBHM` v1 plain-host MIR payload directly into a
/// [`radix_mir_lower::lower::LoweredMirUnit`] in a single pass.
///
/// # Errors
///
/// Returns a descriptive error string when header checks, `postcard` decoding,
/// arena/metadata/MIR validation, or symbol table presence fails.
#[cfg(feature = "package-mir")]
pub fn reconstruct_binary_plain_host_mir_unit(
    bytes: &[u8],
) -> Result<radix_mir_lower::lower::LoweredMirUnit<'static>, String> {
    let validated = decode_binary_host_mir_bytes(bytes)?;
    super::host_mir::lowered_unit_from_validated(validated).ok_or_else(|| {
        "binary schema-4 MIR document omitted required embedded symbol table".to_owned()
    })
}

#[cfg(all(test, feature = "package-mir"))]
#[path = "host_mir_binary_test.rs"]
mod host_mir_binary_test;
