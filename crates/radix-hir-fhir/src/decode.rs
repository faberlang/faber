//! Positional `postcard` codec and load-time integrity boundary for one FHIR module.
//!
//! Encoding allocates bytes but does not validate, canonicalize, or stamp the supplied
//! snapshot. Decoding checks the schema version, then the derived wire-shape hash,
//! before interpreting the full payload. It rejects trailing data and runs the
//! integrity walker in `validate.rs`; errors return no partially accepted artifact.
//! The walk checks arena bounds, collected definition/node membership, presentation,
//! and selected table/graph constraints. It does not establish full semantic validity.
//!
//! These functions operate only on memory, with no source reads, diagnostics, or tool
//! execution. The returned snapshot still needs live-arena reconstruction in
//! `crate::loaded`, which can reject further structural problems.
//! The separately versioned package codecs are exposed through `crate::package` and
//! the crate-root `MessagePack` entry points.

use crate::artifact::{HirArtifact, SCHEMA_VERSION};
use crate::error::HirArtifactError;
use crate::shape::wire_shape_hash;
use crate::validate::validate_referential_integrity;

/// Serialize a module snapshot into owned positional `postcard` bytes.
///
/// Fields, vector order, and header values are written exactly as supplied. Callers
/// must set `schema_version` to [`SCHEMA_VERSION`] and `shape_hash` to
/// [`crate::wire_shape_hash()`], and keep HIR, arenas, and side tables coherent if the
/// result is intended for [`decode()`]. No validation or sorting is performed here:
/// successful serialization does not prove that the loader will accept the bytes.
/// The same field values and collection order produce the same encoding. No files are written or
/// package envelope added; persistence and package assembly belong to the caller.
///
/// # Errors
///
/// Returns the serializer's `postcard::Error` if the snapshot cannot be encoded.
/// Invalid semantic references are not serialization errors; they are checked on load.
pub fn encode(artifact: &HirArtifact) -> Result<Vec<u8>, postcard::Error> {
    postcard::to_allocvec(artifact)
}

/// Decode exactly one module snapshot and check its wire and reference integrity.
///
/// The first two positional fields are checked before full deserialization: the
/// version must match [`SCHEMA_VERSION`] exactly, and the shape hash must match
/// [`crate::wire_shape_hash()`]. Neither older nor newer schemas have a compatibility
/// decoder. Concatenated artifacts and trailing bytes are refused rather than ignored.
///
/// Success returns an owned [`HirArtifact`] whose references and presentation have
/// passed the integrity walker. Missing optional expression types and recovery expressions are
/// not rejected solely for being absent or recovered. Original eligibility facts are checked for
/// record/graph consistency, not reproved against the body. This is not a live analyzed module,
/// a new typecheck, or proof that any backend can consume the program. Source provenance strings
/// are not verified against files. Reconstruct the live arenas through the module
/// loader before compiler use; reconstruction can still return structural errors.
///
/// # Errors
///
/// Returns [`HirArtifactError::TruncatedArtifact`] for an unexpected end while
/// reading a header field or payload, [`HirArtifactError::Malformed`] for other
/// postcard errors, [`HirArtifactError::UnsupportedSchemaVersion`] for an exact-version
/// mismatch, and [`HirArtifactError::UnsupportedWireShape`] for a shape mismatch.
/// Trailing bytes produce [`HirArtifactError::MalformedSnapshot`]. The integrity walk
/// can also return [`HirArtifactError::DanglingIndex`],
/// [`HirArtifactError::MalformedSnapshot`], or [`HirArtifactError::InvalidPresentation`].
/// No partial snapshot is returned on failure. Rejection is ordered: version, shape, full payload,
/// trailing bytes, then integrity checks. A later defect is not inspected when an earlier gate
/// fails; callers should not treat a header error as evidence about the unread payload.
///
/// This function has no deliberate panic path. Resource limits for arbitrarily large
/// or deeply nested postcard input are not verified; this is not a bounded-resource
/// parser contract.
pub fn decode(bytes: &[u8]) -> Result<HirArtifact, HirArtifactError> {
    // Preserve unexpected-end as a transport/truncation failure rather than malformed data.
    // The same mapping serves the header peeks and the full-record read below.
    let to_error = |e| {
        if matches!(e, postcard::Error::DeserializeUnexpectedEnd) {
            HirArtifactError::TruncatedArtifact
        } else {
            HirArtifactError::Malformed(e)
        }
    };
    // Reject a foreign schema before interpreting its positional layout, so callers see
    // a version error rather than an unrelated field error from an incompatible record.
    let (schema_version, rest) = postcard::take_from_bytes::<u32>(bytes).map_err(to_error)?;
    if schema_version != SCHEMA_VERSION {
        return Err(HirArtifactError::UnsupportedSchemaVersion {
            found: schema_version,
            expected: SCHEMA_VERSION,
        });
    }

    // The wire-shape hash is the second header field. Comparing the derived
    // fingerprints catches reflected layout drift even when both builds claim
    // the same version; do this before decoding the rest of a positional record.
    let (shape_hash, _rest) = postcard::take_from_bytes::<u64>(rest).map_err(to_error)?;
    let expected = wire_shape_hash();
    if shape_hash != expected {
        return Err(HirArtifactError::UnsupportedWireShape {
            found: shape_hash,
            expected,
        });
    }

    // Re-read the full record, including the accepted header, through its derived
    // deserializer. Exactly one unit is allowed; leftover bytes are not an extension
    // mechanism and could otherwise hide a concatenated or corrupted payload.
    let (mut artifact, rest) = postcard::take_from_bytes::<HirArtifact>(bytes).map_err(to_error)?;
    if !rest.is_empty() {
        return Err(HirArtifactError::MalformedSnapshot {
            kind: "artifact",
            detail: format!("{} trailing byte(s) after postcard unit", rest.len()),
        });
    }

    // Serde establishes field shape, not ID validity. Supply the matching arena sizes
    // to the walker rather than reconstructing live tables first: consumers must not
    // receive unchecked numeric references as though they were usable compiler facts.
    let type_count = artifact.types.type_count();
    let interner_len = artifact.interner.len();
    validate_referential_integrity(&artifact, type_count, interner_len)?;
    // The step fact is producer data, not a proof: re-derive it from the
    // authored step so an unprovable wire claim cannot skip a runtime guard.
    crate::step_fact::normalize_range_step_facts(&mut artifact);

    Ok(artifact)
}

#[cfg(test)]
#[path = "decode_test.rs"]
mod tests;
