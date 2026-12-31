//! Typed service boundary between compiler phases and product command adapters.
//!
//! This module assembles the public service API; it does not impose one common pipeline on all
//! operations. The driver owns analyzed-module construction and target dispatch, while each
//! service below chooses the minimum phases needed for its result.
//!
//! Requests carry user intent; check/inspection/verification operations return
//! owned results, diagnostics, or rendered payloads. Product code in `faber`
//! owns terminal rendering, exit status, artifact writing, and build/run policy.
//! Emission helpers here only name paths and extract output; target tables
//! distinguish command capabilities from target identity and feature availability.
//!
//! These APIs have different proof boundaries: checking emits no code, raw HIR
//! inspection stops before typechecking, and MIR inspection analyzes then lowers
//! and validates. Callers must honor each result's success/error contract rather
//! than infer acceptance from a payload's presence. Keep source names/locale
//! configuration coherent so file-backed services can discover the right import
//! contract. Services may read locale/import files; verification may invoke a
//! configured external checker. They return those outcomes without printing or
//! exiting. Individual owners document effects, recovery, and optional values.
//!
//! MIR documents and reflection serialization are exposed only with `mir-core`; a compiled reflection
//! service still needs a supported GPU output variant with attached metadata. Neither a service's
//! presence nor a target's discovery row establishes an executable product route.

#[cfg(all(test, feature = "mir-metal"))]
pub(crate) use radix_module::MetalTextOutput;
#[cfg(feature = "device")]
pub(crate) use radix_module::air;
#[cfg(feature = "mir-core")]
pub(crate) use radix_module::mir;
#[cfg(test)]
pub(crate) use radix_module::test_support;
pub(crate) use radix_module::{
    Diagnostic, Output, builtins, cli, codegen, diagnostics, driver, hir, lexer, locale, parser,
    program, semantic, syntax,
};

#[cfg(feature = "device")]
mod air_inspect;
/// Validated prepared AIR documents, with an unavailable fallback.
pub mod air_validation;
#[doc(hidden)]
pub mod ast_json;
mod check;
mod commands;
mod emit;
#[cfg(test)]
mod go_capabilities_test;
mod inspect;
/// Internal formatting fragments shared by inspection routes.
pub(crate) mod json;
mod migrate;
#[cfg(feature = "device")]
mod portable_air;
#[cfg(feature = "hir-fhir")]
mod portable_hir;
#[cfg(feature = "lir")]
mod portable_lir;
#[cfg(feature = "mir-core")]
mod reflection;
mod targets;

/// Analyzed, validated AIR primal graphs and synthesized backward companions; no execution.
#[cfg(feature = "device")]
pub use air_inspect::{air_output_for_source, air_output_for_source_with_config};
/// Semantic check policy and locale-advisory normalization from `check`.
pub use check::{
    CheckDiagnosticsResult, CheckedDocumentInspection, CheckedTestSectionInspection,
    check_diagnostics_for_source, check_diagnostics_for_source_with_backend,
    check_diagnostics_for_source_with_config, check_diagnostics_for_source_with_locale_pack,
    check_diagnostics_for_source_without_discovery, inspect_diagnostics_for_source_with_config,
    inspect_diagnostics_for_source_without_discovery, normalize_locale002_notes,
    source_declares_locale,
};
/// Parser-independent command intent carriers owned by `commands`.
pub use commands::{
    BuildCommand, CheckCommand, DiagnosticMode, EmitCommand, single_unit_fhir_retired,
};
/// Pure artifact path naming and text extraction from `emit`.
pub use emit::{build_output_path, output_code};
/// Phase summary payloads and source inspection entry points owned by `inspect`.
pub use inspect::{
    SourceInspection, cli_ir_inspection_for_source, cli_ir_inspection_for_source_with_config,
    full_parse_inspection_for_source_with_config, hir_inspection_for_source,
    hir_inspection_for_source_with_config, hir_inspection_json, lex_inspection_for_source,
    lex_inspection_for_source_with_config, parse_inspection_for_source,
    parse_inspection_for_source_with_config,
};
/// Analyzed, validated MIR documents from `inspect`; no execution is requested.
#[cfg(feature = "mir-core")]
pub use inspect::{
    mir_output_for_source, mir_output_for_source_with_arena, mir_output_for_source_with_config,
};
/// Unified two-tier migration runner (`TextEdit` + HIR normalizers) from `migrate`.
pub use migrate::{
    MigrateOptions, MigrateResult, MigrationEntry, MigrationPassFn, MigrationSectionContext,
    MigrationSelection, MigrationTier, REGISTERED_MIGRATIONS, lookup_migration, migrate_source,
    migrations_for_edition, registered_migrations, splice_text_edits,
};
/// Schema-1 AIR document emission and stamped `--cache` refresh; no execution.
#[cfg(feature = "device")]
pub use portable_air::{
    AIR_TRANSFORM_SEQUENCE, PortableAirOutput, PortableAirProfile, StandaloneAirEmission,
    emit_portable_air_document, emit_portable_air_document_with_evidence,
    emit_standalone_air_document, emit_standalone_air_document_with_evidence,
    emit_standalone_air_library_document, emit_standalone_air_library_document_with_evidence,
    portable_air_freshness_stamp, portable_air_freshness_stamp_for_profile,
    refresh_portable_air_cache, take_air_section_cache_hits,
};
/// Portable S-expression HIR document emission, explicit cache refresh,
/// independent read-only verification, and source-mode debug payload services.
#[cfg(feature = "hir-fhir")]
pub use portable_hir::{
    PortableHirOutput, PortableHirVerifyFailure, PreparedPortableHirArtifact,
    PreparedPortableHirBfabDocument, PreparedPortableHirPackageDocument,
    PreparedPortableHirPackageWithWireDigests, adapt_decoded_hir_host_floats,
    adapt_portable_hir_document_host_floats, debug_portable_hir_payload,
    emit_executable_canonical_hir_document, emit_executable_format2_hir_document,
    emit_executable_hir_document, emit_portable_hir_document,
    emit_portable_hir_document_with_host_float_widen, encode_canonical_hir_package_document,
    encode_portable_hir_document, encode_portable_hir_package_document,
    encode_portable_hir_package_document_compact,
    encode_portable_hir_package_document_with_omitted_providers,
    encode_portable_hir_package_document_with_omitted_providers_compact,
    prepare_canonical_hir_package_bfab, prepare_canonical_hir_package_document,
    prepare_executable_hir_artifact, prepare_portable_hir_package_artifact,
    prepare_portable_hir_package_artifact_with_content_hash,
    prepare_portable_hir_package_artifact_with_omitted_providers,
    prepare_portable_hir_package_bfab, prepare_portable_hir_package_document,
    prepare_portable_hir_package_document_compact,
    prepare_portable_hir_package_document_with_omitted_providers,
    prepare_portable_hir_package_document_with_omitted_providers_compact,
    prepare_portable_hir_package_document_with_wire_digests, refresh_portable_hir_cache,
    try_emit_executable_canonical_hir_document, try_emit_executable_format2_hir_document,
    try_emit_executable_hir_document, try_prepare_executable_hir_artifact,
    validate_analyzed_for_portable_hir, verify_portable_hir_cache,
};
/// Schema-1 LIR document emission and stamped `--cache` refresh. Available with `lir`.
#[cfg(feature = "lir")]
pub use portable_lir::{
    PORTABLE_LIR_LAYOUT_VERSION, PortableLirError, PortableLirOutput, PortableLirProfile,
    PortableLirProgramOutput, emit_portable_lir_document,
    emit_portable_lir_document_with_diagnostics, emit_portable_lir_document_with_format,
    emit_portable_lir_program_with_diagnostics, emit_wasm32_lir_program_with_diagnostics,
    lower_validated_mir_to_lir_document, lower_validated_mir_to_lir_document_with_format,
    lower_validated_mir_to_lir_document_with_options,
    lower_validated_mir_to_lir_program_with_options, lower_wasm32_lir_program_with_options,
    portable_lir_freshness_stamp, portable_lir_freshness_stamp_for_profile,
    refresh_portable_lir_cache, take_lir_section_cache_hits,
};
/// Optional GPU reflection JSON projection; requires `mir-core` and an enabled Metal/WGSL output.
/// Unsupported outputs return no payload rather than producing an empty reflection object.
#[cfg(feature = "mir-core")]
pub use reflection::output_reflection_json;
/// Discovery metadata and product-specific command capabilities owned by `targets`.
pub use targets::{
    TargetCapabilities, TargetCommandSurface, discoverable_targets, target_capabilities,
    target_capabilities_for_surface, target_extension, target_leaves, target_leaves_label,
    target_name,
};

#[cfg(test)]
#[path = "check_backend_test.rs"]
mod check_backend_test;

#[cfg(test)]
#[path = "services_test.rs"]
mod tests;

#[cfg(test)]
#[path = "route_check_test.rs"]
mod route_check_test;

#[cfg(test)]
mod module_service_tests;
