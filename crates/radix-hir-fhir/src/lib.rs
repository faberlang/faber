//! Portable analyzed-HIR snapshots, codecs, and load-time integrity checks.
//!
//! A unit artifact carries one module's HIR together with matching type/index arenas,
//! ordered symbols, presentation, resolver imports, and persisted semantic side tables.
//! HIR alone is not proof of completed analysis: producers must assemble coherent
//! analyzed state. The wire records in [`artifact`] are public data, not validation tokens.
//!
//! [`decode_sexp()`] checks the exact schema version and derived wire-shape hash,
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
//! This crate works on in-memory data, returning structured errors rather than emitting
//! diagnostics, reading source files, launching tools, or executing programs. Snapshot
//! assembly belongs to `radix-module/src/hir/serialize.rs`; [`loaded`] reconstructs
//! neutral arenas and facts, and the module driver restores compiler-only state. Package graph assembly belongs to
//! `radix-program/src/fhir.rs`. Reconstruction can reject further structural errors;
//! downstream HIR consumers and MIR lowering still apply their own admission checks.

/// External emitter package envelope validation.
pub mod emitter_package;

/// Lean reconstruction of decoded units and provider arenas.
pub mod loaded;
/// Authoritative validation boundary for HIR pass outputs and admitted semantic deltas.
pub mod pass_result;
pub use pass_result::{
    AdmittedPassDelta, PassResultError, PassResultErrorKind, PassResultInput, PassStageContext,
    ScalarIntReturnLiteralEdit, SynthesizedPrivateHelper, ValidatedPassResult,
    validate_pass_result, validate_pass_result_artifact, validate_pass_result_sexp,
};
/// Authoritative package-generation validation boundary for multi-module HIR pass outputs.
pub mod pass_package;
pub use pass_package::{
    PackagePassDelta, PassPackageCandidate, PassPackageError, PassPackageErrorKind,
    ValidatedPassPackage, ValidatedPassPackageUnit, validate_pass_package,
    validate_pass_package_artifacts, validate_pass_package_documents,
    validate_pass_package_with_loader,
};
mod step_fact;
mod validate;
/// Direct typed validation of in-memory [`HirArtifact`] snapshots matching [`decode_sexp`],
/// plus package-scoped external-definition validation.
pub use validate::{
    ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap, validate_hir_artifact,
    validate_hir_artifact_with_external_defs,
};

#[cfg(test)]
#[path = "words_test.rs"]
mod words_test;

#[cfg(test)]
#[path = "pages_test.rs"]
mod pages_test;

/// Unit snapshot schema and portable semantic fact records.
///
/// Construct records from one coherent analyzed module and its arenas; public fields and serde
/// deserialization do not themselves establish the integrity checks performed by [`decode_sexp()`].
pub mod artifact;
mod callable_discipline;
mod conversion_policy;
pub use callable_discipline::{CallableDisciplineKeyWire, CallableDisciplineWire};
pub use conversion_policy::conversion_policy_verdicts;
mod error;
/// Bundle manifest and package metadata.
pub mod package;
/// Canonical S-expression primitives for portable HIR values.
pub mod sexp;
/// Whole-artifact S-expression and experimental BFAB v1 codecs and integrity boundary.
pub use sexp::{
    CANONICAL_FORMAT_VERSION, CanonicalHirDocument, CanonicalHirHeader, FEATURE_RATIONAL_V1,
    FEATURE_TARGETED_BREAK_V1, FORMAT2_MAJOR, FORMAT2_REVISION, KernelNeutralFactsWire,
    KernelWideIntermediateWire, compute_required_feature_tags, compute_required_features,
    decode_canonical_bfab, decode_canonical_bfab_with_external_defs, decode_canonical_header_bfab,
    decode_canonical_header_sexp, decode_canonical_sexp, decode_canonical_sexp_with_external_defs,
    decode_sexp, decode_sexp_with_external_defs, decode_sexp_with_external_defs_and_kernel_facts,
    decode_sexp_with_kernel_facts, encode_bfab, encode_canonical_bfab, encode_canonical_sexp,
    encode_canonical_sexp_compact, encode_format2_sexp, encode_sexp, encode_sexp_compact,
};
mod shape;

#[cfg(test)]
mod await_variant_test;
#[cfg(test)]
mod axis_sugar_variant_test;
#[cfg(test)]
mod commune_emit_test;
#[cfg(test)]
mod discard_test;
#[cfg(test)]
mod implied_range_test;
#[cfg(test)]
mod insere_node_test;
#[cfg(test)]
mod lockstep_thread_test;
#[cfg(test)]
mod ordo_order_test;
#[cfg(test)]
mod ranged_int_test;

#[cfg(test)]
mod carried_reduce_test;
#[cfg(test)]
mod ranged_list_test;
#[cfg(test)]
mod rational_test;
#[cfg(test)]
mod sexp_migrated_test;
#[cfg(test)]
mod shaped_compare_test;
#[cfg(test)]
mod shaped_conversion_test;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod validate_artifact_test;
#[cfg(test)]
mod validate_external_defs_test;
#[cfg(test)]
mod validate_query_presentation_test;
#[cfg(test)]
mod widen_node_test;

/// Code-locale display words defined with the unit wire schema.
pub use artifact::DisplayTokensWire;
/// Unit wire records; their contracts are documented in [`artifact`].
pub use artifact::*;
/// Structured unit decode, integrity, and reconstruction failures.
pub use error::HirArtifactError;
/// Package metadata, defined in [`package`].
pub use package::{
    BUNDLE_SCHEMA_VERSION, BundleManifest, BundleModule, FhirPackageError, LibraryImportWire,
    LocalLinkWire, PackageDependencyWire, PackageIdentityWire, validate_bundle_manifest,
};
/// Derived serialized-shape fingerprint implemented in `shape.rs`; see [`wire_shape_hash`]
/// for its cache, reflection-failure fallback, and coverage limits.
pub use shape::wire_shape_hash;
