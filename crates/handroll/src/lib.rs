//! Standard-library-only primitives shared by compiler and runtime code.
//!
//! This crate owns byte hashing, Base64, JSON value comparison, deterministic sampling, platform entropy access, UUID formatting,
//! and owned arbitrary-precision integers. It does not own HIR/MIR, semantic typechecking, artifact
//! schemas, or runtime trap policy. Callers supply ordinary bytes, seeds, or integer values; no
//! compiler arenas or side tables accompany them. Normalization and state invariants belong to the
//! individual modules, which are also re-exported here for common uses.
//!
//! `fx` is for fast in-memory lookup, whereas `sha256` produces content digests; neither chooses a
//! caller's canonical encoding. `magnus` returns arithmetic/conversion errors for callers to map to
//! diagnostics or traps, and its optional ceilings are not general allocation limits. `entropy`
//! alone performs external I/O or reads clock/process information, with platform-specific fallback
//! behavior. The crate does not emit diagnostics, write files, or launch processes. Production code
//! has no external dependencies; `manifest_is_std_only` in `lib_test.rs` checks the manifest.

/// Sampling, platform entropy, and UUID generation; see the module's security caveats.
pub mod entropy;
/// Convenience export of the UUID formatter owned by [`entropy`].
pub use entropy::uuid_v4;
/// Incremental and one-shot content hashing, plus hexadecimal encoding.
pub mod sha256;
/// Convenience exports of the digest and encoding APIs owned by the `sha256` module.
pub use sha256::{Sha256, hex, sha256, sha256_hex};
/// Exact signed integer arithmetic and explicit narrowing, text, and byte conversions.
pub mod magnus;
/// Convenience exports of the integer, error, and radix types owned by [`magnus`].
pub use magnus::{Magnus, MagnusError, Radix};
/// Shared binary rational conversion.
pub mod binary_rational;
/// Reduced fractions over arbitrary-precision integers.
pub mod rational;
/// Convenience export of the canonical fraction type.
pub use rational::Rational;
/// Strict standard-alphabet Base64 decoding and MIME-wrapped encoding.
pub mod base64;
/// Bounded BFAB v1 binary container and S-expression token-stream codec.
pub mod bfab;
/// Non-cryptographic hashing and standard collection aliases; see [`fx`] for portability limits.
pub mod fx;
/// JSON parsed into a value model that compares by meaning (exact decimals, unordered keys).
pub mod json;
/// Canonical S-expressions read with bounded depth and printed deterministically.
pub mod sexp;
/// Fixed-width multi-limb integer and raw-bits helpers (`1..=65535` bits).
pub mod wide_limbs;
/// Convenience exports of the hash state, builder, and collection aliases owned by [`fx`].
pub use fx::{FxBuildHasher, FxHashMap, FxHashSet, FxHasher};

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
