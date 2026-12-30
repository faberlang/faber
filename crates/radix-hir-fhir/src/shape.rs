//! Structural fingerprint of the unit artifact's serde representation.
//!
//! A reachable type can change without a schema-version bump. This module traces `HirArtifact::Deserialize` with `serde_reflection`, serializes the
//! ordered registry, and takes a 64-bit prefix of its SHA-256 digest. Unit writers store
//! the result beside [`crate::SCHEMA_VERSION`]; the S-expression header gate compares it
//! before typed payload decoding. Package DTO/envelope shapes are not traced here.
//!
//! The description includes traced container/field names, field order, enum indices, and payload
//! types. The current nested-enum traversal can leave provisional variants and omit reachable
//! types even when tracing succeeds; in particular it omits `HirSpaceExprKind` from `HirArtifact`.
//! The hash therefore does not establish complete coverage of the artifact's wire shape.
//! Renames can change it even when postcard layout does not. This is a
//! conservative compatibility check, not a content hash, semantic-analysis proof, authentication
//! mechanism, or collision-free schema identity; custom serde behavior beyond reflection is not
//! established by it. In particular, tracing runs `Deserialize`, not `Serialize`; a custom
//! implementation whose read and write shapes differ is outside that assurance. The hash also
//! depends on the reflection model and registry encoding, not solely on postcard payload widths.
//!
//! No artifact bytes, arenas, files, or processes are consumed. Tracing failures propagate from
//! generic helpers, while [`wire_shape_hash`] caches zero on failure instead of diagnosing it.
//! Two builds using that fallback can therefore agree without having derived a shape successfully.
//! `shape_test.rs` checks traceability of the real root and sensitivity to representative changes;
//! compiler-side assembly/reconstruction remains outside this module.

use crate::artifact::HirArtifact;
use serde::de::DeserializeOwned;
use serde_reflection::{Error as ReflectionError, Registry, Samples, Tracer, TracerConfig};
use std::sync::OnceLock;

/// Maximum enum-discovery rounds before returning a tracing error. Each round replays prior
/// discoveries; this bounds attempts, not total reflected type size. With repeated replay, up to
/// `MAX_ROUNDS * (MAX_ROUNDS + 1) / 2` root tracing passes may run before nonconvergence is
/// reported.
const MAX_ROUNDS: usize = 64;

/// Structural description of `T`'s serde deserialization shape: the containers reached through
/// reflection with their fields in order and the enum variants discovered. Sequence lengths,
/// optional-value presence, actual IDs, and source strings are not schema facts and are not hashed.
///
/// `serde_reflection` completes an enum's variant list only when the enum is itself the traced root
/// (`Tracer::trace_type`); an enum met inside a struct is left incomplete and the tracer revisits
/// only variant 0 until its mark is cleared. This function attempts the same clearing for nested
/// enums without a hand-kept list of enum types: each round traces `T` again on a fresh
/// tracer after replaying the earlier rounds, reads the names of the enums that are still
/// incomplete from the registry check, and records them so the next round clears their marks after
/// the pass that flagged them.
///
/// The registry is returned when the tracer reports no missing variants, but the current replay
/// can clear nested incomplete markers prematurely; a successful registry can be incomplete. Other
/// reflection errors propagate immediately; exhausting `MAX_ROUNDS` becomes a custom tracing error.
/// The algorithm assumes `T` has a reflection-compatible serde implementation; it reads no artifact
/// values, but it does execute `T`'s deserializer against the tracer. It supplies no samples or
/// external context, so custom deserializers requiring those can return reflection errors.
fn trace_registry<T: DeserializeOwned>() -> Result<Registry, ReflectionError> {
    let samples = Samples::new();
    // `cleared[r]` holds the enum names whose incomplete mark is cleared after
    // pass `r`, exactly as `Tracer::trace_type` does for a root enum.
    let mut cleared: Vec<Vec<String>> = Vec::new();
    // `registry()` consumes the tracer. Replaying the recorded clearing schedule on a fresh
    // tracer reconstructs its progress and lets each newly discovered variant expose nested enums.
    for _ in 0..MAX_ROUNDS {
        let mut tracer = Tracer::new(TracerConfig::default());
        for names in &cleared {
            tracer.trace_type_once::<T>(&samples)?;
            for name in names {
                tracer.check_incomplete_enum(name);
            }
        }
        tracer.trace_type_once::<T>(&samples)?;
        match tracer.registry() {
            Ok(registry) => return Ok(registry),
            Err(ReflectionError::MissingVariants(names)) => cleared.push(names),
            Err(error) => return Err(error),
        }
    }
    Err(ReflectionError::Custom(format!(
        "wire shape did not converge in {MAX_ROUNDS} tracing rounds"
    )))
}

/// Hash the structural registry, interpreting the first eight digest bytes big-endian.
///
/// Does not cache, inspect a value of `T`, or include source content. Repeated calls with the same
/// reflected definitions and registry encoding produce the same `u64`; truncation permits
/// collisions. Zero is not excluded from the mathematical output range. The digest input is the
/// registry's postcard encoding, not an encoded default value of `T`; hashing a fixture instead
/// would miss unselected variants and confuse artifact content with schema compatibility.
///
/// # Errors
///
/// Returns reflection failures, including nonconvergence within `MAX_ROUNDS`, or a registry
/// postcard encoding failure rendered as `ReflectionError::Custom`. No diagnostic is emitted here.
pub(crate) fn shape_hash_of<T: DeserializeOwned>() -> Result<u64, ReflectionError> {
    let registry = trace_registry::<T>()?;
    // Ordered registry and nested maps keep hash-map iteration order out of the fingerprint. The
    // reflected definitions and the registry's postcard encoding remain inputs to compatibility.
    let description = postcard::to_allocvec(&registry)
        .map_err(|error| ReflectionError::Custom(format!("registry encoding failed: {error}")))?;
    let digest = handroll::sha256::sha256(&description);
    let mut head = [0u8; 8];
    head.copy_from_slice(&digest[..8]);
    Ok(u64::from_be_bytes(head))
}

/// Return this build's structural fingerprint for [`HirArtifact`], cached once per process.
///
/// Callers use the same value when stamping and checking unit headers. Initialization is
/// thread-safe and depends on the compiled serde definitions, not a particular artifact or its
/// source. Subsequent calls return the cached value without tracing again; no files, processes, or
/// diagnostics are used.
///
/// If tracing or registry encoding fails, returns and caches `0` rather than an error. This is an
/// implementation fallback, not a reserved hash value or a guarantee that tracing succeeded when
/// the result is compared on load. The `artifact_shape_is_traceable` test separately requires
/// successful derivation and a nonzero value for the current artifact root. The fingerprint does
/// not replace the explicit schema-version and integrity checks. No artifact value is inspected, so stamping this hash on incoherent arenas does not make
/// them valid. Changes to schema types require reviewing the explicit version even if a freshly
/// derived hash also changes; this helper does not choose or increment that version.
#[must_use]
pub fn wire_shape_hash() -> u64 {
    static HASH: OnceLock<u64> = OnceLock::new();
    *HASH.get_or_init(|| shape_hash_of::<HirArtifact>().unwrap_or(0))
}

#[cfg(test)]
#[path = "shape_test.rs"]
mod tests;
