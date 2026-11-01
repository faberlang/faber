//! Content, artifact-packet, and backend-neutral device-program SHA-256 identities.
//!
//! These are distinct input domains, despite sharing the `sha256:` spelling. Content hashes
//! cover decoded artifact bytes; packet hashes bind metadata to a supplied content digest;
//! program hashes bind ordered source hashes to a supplied canonical device-program payload.
//! `schema/distributed_identity.rs` owns the separate logical distributed-plan digest.
//!
//! Callers supply already-decoded bytes and metadata. These helpers do not decode payloads,
//! validate versions or digest strings, check feature support, or admit an image. Packet
//! re-verification belongs to `schema/admit.rs`, using the same canonical routine as artifact
//! construction in `schema/device.rs`. Only local buffers are allocated: no I/O, diagnostics,
//! device access, or shared-state mutation occurs. Invalid metadata can still be hashed.

use crate::schema::{
    FmirArtifactReflection, FmirDeviceSymbol, FmirReflectedKernel, FmirReflectedResource,
    MaterializationStage,
};

/// Return SHA-256 of exactly `bytes` as `sha256:<64 lowercase hex digits>`.
///
/// For artifact content identity, pass decoded raw payload bytes, not a base64 string,
/// encoding tag, or transport length prefix. The helper does not enforce that distinction
/// itself. Empty input is valid and yields the ordinary SHA-256 digest of an empty byte slice.
#[must_use]
pub fn sha256_digest(bytes: &[u8]) -> String {
    format!("sha256:{}", handroll::sha256_hex(bytes))
}

/// Hash versioned artifact metadata and a supplied content digest in canonical order.
///
/// Inputs are the artifact ABI version, backend and format spellings, materialization stage,
/// target ID, required features, entrypoint-to-symbol rows, optional reflection, content
/// digest, and optional compiler-input packet digest. The digest strings are hashed literally;
/// this function neither checks their spelling nor recomputes content from artifact bytes.
/// Admission must perform those checks separately.
///
/// Features are sorted lexically; entrypoints by `(entry, symbol)`; reflected kernels by
/// `(function, entry_name)`; and each kernel's resources by `(binding, name)`. Caller slices
/// are not mutated. Duplicate rows are retained, not deduplicated. For reflection, callers
/// should provide unique kernel sort keys: ties with different resource lists do not have a
/// defined canonical relative order here.
///
/// Each tagged field is length-prefixed. Integer fields use little-endian bytes. `None`
/// reflection contributes no reflection fields, preserving reflection-less packet identity;
/// `Some` empty reflection still contributes its version. A `None` parent contributes no
/// provenance field, whereas `Some("")` contributes an explicitly empty field. Empty feature
/// and entrypoint lists contribute no rows. This is artifact admission identity, not program
/// semantic identity, and it is not evidence that the artifact can execute on a target.
#[must_use]
#[allow(clippy::too_many_arguments)] // public packet-identity API — a params struct would change the public hashing surface
pub fn packet_sha256_canonical(
    abi_version: u32,
    backend: &str,
    format: &str,
    stage: MaterializationStage,
    target_id: &str,
    required_features: &[String],
    entrypoints: &[FmirDeviceSymbol],
    reflection: Option<&FmirArtifactReflection>,
    content_sha256: &str,
    compiler_input_packet_sha256: Option<&str>,
) -> String {
    // Construction and re-verification must agree even when transport preserves a different
    // row order. Sort borrowed references so hashing never rewrites the delivered packet.
    let mut features: Vec<&str> = required_features.iter().map(String::as_str).collect();
    features.sort_unstable();
    let mut entries: Vec<&FmirDeviceSymbol> = entrypoints.iter().collect();
    entries.sort_unstable_by_key(|entry| (entry.entry.as_str(), entry.symbol.as_str()));

    let mut canonical = Vec::new();
    push_field(&mut canonical, "abi-version", &abi_version.to_le_bytes());
    push_field(&mut canonical, "backend", backend.as_bytes());
    push_field(&mut canonical, "format", format.as_bytes());
    push_field(&mut canonical, "stage", stage.spelling().as_bytes());
    push_field(&mut canonical, "target", target_id.as_bytes());
    for feature in &features {
        push_field(&mut canonical, "feature", feature.as_bytes());
    }
    for entrypoint in &entries {
        push_field(&mut canonical, "entrypoint", entrypoint.entry.as_bytes());
        push_field(&mut canonical, "symbol", entrypoint.symbol.as_bytes());
    }
    if let Some(reflection) = reflection {
        push_field(&mut canonical, "reflection-v", &reflection.v.to_le_bytes());
        let mut kernels: Vec<&FmirReflectedKernel> = reflection.kernels.iter().collect();
        kernels.sort_unstable_by_key(|kernel| (kernel.function, kernel.entry_name.as_str()));
        for kernel in &kernels {
            push_field(
                &mut canonical,
                "reflected-function-id",
                &kernel.function.to_le_bytes(),
            );
            push_field(
                &mut canonical,
                "reflected-entry",
                kernel.entry_name.as_bytes(),
            );
            let mut resources: Vec<&FmirReflectedResource> = kernel.resources.iter().collect();
            resources.sort_unstable_by_key(|resource| (resource.binding, resource.name.as_str()));
            for resource in &resources {
                push_field(
                    &mut canonical,
                    "reflected-resource",
                    resource.name.as_bytes(),
                );
                push_field(
                    &mut canonical,
                    "reflected-binding",
                    &resource.binding.to_le_bytes(),
                );
            }
        }
    }
    push_field(&mut canonical, "content-sha256", content_sha256.as_bytes());
    if let Some(parent) = compiler_input_packet_sha256 {
        push_field(&mut canonical, "parent-packet-sha256", parent.as_bytes());
    }
    sha256_digest(&canonical)
}

/// Hash artifact metadata in delivered order, without reflection or sorting.
///
/// This declared-order substrate is used by rejection fixtures to construct a packet digest
/// that canonical admission must refuse when its row order differs. Use
/// [`packet_sha256_canonical`] for packet identity. With sorted features and entrypoints and
/// no reflection, the two helpers encode the same fields.
///
/// All strings, including content and optional parent digests, are used literally without
/// validation. Empty lists contribute no rows; `None` omits the parent field, while
/// `Some("")` includes an empty one. The function allocates a local encoding buffer and does
/// not mutate the caller's slices or perform I/O.
#[doc(hidden)]
#[must_use]
#[allow(clippy::too_many_arguments)] // public packet-identity API — a params struct would change the public hashing surface
pub fn packet_sha256_in_declared_order(
    abi_version: u32,
    backend: &str,
    format: &str,
    stage: MaterializationStage,
    target_id: &str,
    required_features: &[String],
    entrypoints: &[FmirDeviceSymbol],
    content_sha256: &str,
    compiler_input_packet_sha256: Option<&str>,
) -> String {
    let mut canonical = Vec::new();
    push_field(&mut canonical, "abi-version", &abi_version.to_le_bytes());
    push_field(&mut canonical, "backend", backend.as_bytes());
    push_field(&mut canonical, "format", format.as_bytes());
    push_field(&mut canonical, "stage", stage.spelling().as_bytes());
    push_field(&mut canonical, "target", target_id.as_bytes());
    for feature in required_features {
        push_field(&mut canonical, "feature", feature.as_bytes());
    }
    for entrypoint in entrypoints {
        push_field(&mut canonical, "entrypoint", entrypoint.entry.as_bytes());
        push_field(&mut canonical, "symbol", entrypoint.symbol.as_bytes());
    }
    push_field(&mut canonical, "content-sha256", content_sha256.as_bytes());
    if let Some(parent) = compiler_input_packet_sha256 {
        push_field(&mut canonical, "parent-packet-sha256", parent.as_bytes());
    }
    sha256_digest(&canonical)
}

/// Append one tagged field with little-endian `u64` byte lengths for tag and payload.
///
/// Lengths preserve boundaries even when either string contains a tag spelling or is empty;
/// concatenation alone would make distinct field sequences ambiguous. Tags distinguish
/// metadata roles that may otherwise have identical bytes. This frames the encoding, not a
/// mathematical guarantee against SHA-256 collisions.
fn push_field(out: &mut Vec<u8>, tag: &str, bytes: &[u8]) {
    out.extend_from_slice(&(tag.len() as u64).to_le_bytes());
    out.extend_from_slice(tag.as_bytes());
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(bytes);
}

/// Hash ordered source-content hash strings followed by canonical device-program bytes.
///
/// Callers normally obtain `canonical_payload` from `canonical_program_bytes`. Supplying
/// arbitrary bytes is allowed by this API but does not establish program semantic identity.
/// Source hash strings are used verbatim, without parsing or sorting; their image order is
/// significant. An empty source list and an empty payload are both accepted.
///
/// Each source string is framed by its UTF-8 byte length as a little-endian `u64`. The final
/// payload is framed the same way, then SHA-256 is returned as
/// `sha256:<64 lowercase hex digits>`. Length framing prevents concatenation ambiguity; it
/// does not promise that a cryptographic hash cannot collide.
///
/// The normal canonical payload contains only the backend-neutral device program. Artifact
/// bytes, packet metadata, host input values, and distributed plans must remain outside it;
/// this helper cannot detect their accidental inclusion. No version or program validation,
/// file access, or device execution occurs here.
#[must_use]
pub fn device_identity_hash(source_hashes: &[&str], canonical_payload: &[u8]) -> String {
    use handroll::Sha256;
    let mut hasher = Sha256::new();
    for source_hash in source_hashes {
        let bytes = source_hash.as_bytes();
        hasher.update((bytes.len() as u64).to_le_bytes());
        hasher.update(bytes);
    }
    hasher.update((canonical_payload.len() as u64).to_le_bytes());
    hasher.update(canonical_payload);
    format!("sha256:{}", hasher.finalize_hex())
}
