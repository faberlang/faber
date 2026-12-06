//! Portable analyzed-HIR snapshots, codecs, and load-time integrity checks.
//!
//! A unit artifact carries one module's HIR together with matching type/index arenas,
//! ordered symbols, presentation, resolver imports, and persisted semantic side tables.
//! HIR alone is not proof of completed analysis: producers must assemble coherent
//! analyzed state. The wire records in [`artifact`] are public data, not validation tokens.
//!
//! [`encode`] writes a unit as positional `postcard` without validating or updating its
//! header. [`decode()`] checks the exact schema version and derived wire-shape hash,
//! deserializes exactly one unit, and rejects integrity violations before returning
//! [`HirArtifact`]. These checks do not rerun semantic analysis, authenticate source,
//! or establish target support. IDs remain module-local, and carried provider modules
//! have their own arenas. The shape hash describes the schema, not payload content.
//! The integrity walk allows missing optional expression types and recovery expressions;
//! codec acceptance must not be substituted for the driver's successful-analysis boundary.
//!
//! Device-role contracts, original typed-body eligibility proofs, and per-target kernel
//! requirements travel separately. Load-time checks cover references and selected consistency
//! rules; neither an eligibility row nor a target report certifies runtime permission or launch
//! success.
//!
//! Package envelopes have an independent schema: [`encode_package_msgpack`] and
//! [`decode_package_msgpack`] implement the live named-field `MessagePack` format.
//! [`encode_package`] and [`decode_package`] expose the legacy postcard envelope;
//! the live decoder does not fall back to it. Package structure and errors live in
//! [`package`], separately from the unit contract.
//!
//! This crate works on in-memory data, returning structured errors rather than emitting
//! diagnostics, reading source files, launching tools, or executing programs. Snapshot
//! assembly belongs to `radix-module/src/hir/serialize.rs`; [`loaded`] reconstructs
//! neutral arenas and facts, and the module driver restores compiler-only state. Package graph assembly belongs to
//! `radix-program/src/fhir.rs`. Reconstruction can reject further structural errors;
//! downstream HIR consumers and MIR lowering still apply their own admission checks.

/// Lean reconstruction of decoded units and provider arenas.
pub mod loaded;
mod step_fact;
mod validate;

#[cfg(test)]
#[path = "words_test.rs"]
mod words_test;

#[cfg(test)]
#[path = "pages_test.rs"]
mod pages_test;

/// Unit snapshot schema and portable semantic fact records.
///
/// Construct records from one coherent analyzed module and its arenas; public fields and serde
/// deserialization do not themselves establish the integrity checks performed by [`decode()`].
pub mod artifact;
mod callable_discipline;
mod conversion_policy;
pub use callable_discipline::{CallableDisciplineKeyWire, CallableDisciplineWire};
pub use conversion_policy::conversion_policy_verdicts;
mod decode;
mod error;
mod msgpack;
/// Independently versioned package envelope, metadata, and legacy postcard codec.
///
/// The live named-field format uses [`encode_package_msgpack`] and [`decode_package_msgpack`];
/// package-envelope acceptance remains distinct from unit reconstruction and compiler admission.
pub mod package;
/// Canonical S-expression primitives for portable HIR values.
pub mod sexp;
/// Whole-artifact S-expression codec over the same integrity boundary as postcard.
pub use sexp::{decode_sexp, encode_sexp};
mod shape;

#[cfg(test)]
mod await_variant_test;
#[cfg(test)]
mod axis_sugar_variant_test;
#[cfg(test)]
mod commune_emit_test;
#[cfg(test)]
mod implied_range_test;
#[cfg(test)]
mod insere_node_test;
#[cfg(test)]
mod ordo_order_test;
#[cfg(test)]
mod ranged_int_test;

#[cfg(test)]
mod carried_reduce_test;
#[cfg(test)]
mod ranged_list_test;
#[cfg(test)]
mod shaped_compare_test;
#[cfg(test)]
mod shaped_conversion_test;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod widen_node_test;

/// Code-locale display words defined with the unit wire schema.
pub use artifact::DisplayTokensWire;
/// Unit wire records; their contracts are documented in [`artifact`].
pub use artifact::*;
/// Positional postcard unit codec and integrity-checked decoding boundary.
pub use decode::{decode, encode};
/// Structured unit decode, integrity, and reconstruction failures.
pub use error::HirArtifactError;
/// Derived serialized-shape fingerprint implemented in `shape.rs`; see [`wire_shape_hash`]
/// for its cache, reflection-failure fallback, and coverage limits.
pub use shape::wire_shape_hash;
// The MessagePack package codecs are the live `.fhirpkg` wire; the postcard
// package codec below is the legacy path.
/// Live named-field `MessagePack` package codec, implemented in `msgpack.rs`.
pub use msgpack::{MsgpackError, decode_package_msgpack, encode_package_msgpack};
/// Package metadata and legacy postcard codec, defined in [`package`].
pub use package::{
    BUNDLE_SCHEMA_VERSION, BundleManifest, BundleModule, DecodedFhirPackage,
    DecodedFhirPackageModule, FhirPackage, FhirPackageError, FhirPackageModule,
    LEGACY_PACKAGE_SCHEMA_VERSION, LibraryImportWire, LocalLinkWire, PACKAGE_SCHEMA_VERSION,
    PackageDependencyWire, PackageIdentityWire, decode_package, encode_package,
    validate_bundle_manifest,
};
