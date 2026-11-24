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
//! MIR dumps and reflection serialization are exposed only with `mir-core`; a compiled reflection
//! service still needs a supported GPU output variant with attached metadata. Neither a service's
//! presence nor a target's discovery row establishes an executable product route.

mod check;
mod commands;
mod emit;
mod fac_batch_codemod;
mod field_modifier_codemod;
mod inspect;
/// Internal formatting fragments shared by inspection routes.
pub(crate) mod json;
mod range_word_codemod;
#[cfg(feature = "mir-core")]
mod reflection;
mod targets;
mod verify;

/// Semantic check policy and locale-advisory normalization from `check`.
pub use check::{
    CheckDiagnosticsResult, check_diagnostics_for_source, check_diagnostics_for_source_with_backend,
    check_diagnostics_for_source_with_config, check_diagnostics_for_source_with_locale_pack, normalize_locale002_notes,
    source_declares_locale,
};
/// Parser-independent command intent carriers owned by `commands`.
pub use commands::{BuildCommand, CheckCommand, DiagnosticMode, EmitCommand, VerifyCommand};
/// Pure artifact path naming and text extraction from `emit`.
pub use emit::{build_output_path, output_code};
/// Byte-preserving migration of legacy fac modifiers from `fac_batch_codemod`.
pub use fac_batch_codemod::{FacBatchCodemod, rewrite_fac_batch_modifiers};
/// Byte-preserving class-field modifier migration from `field_modifier_codemod`.
pub use field_modifier_codemod::{FieldModifierCodemod, insert_field_modifiers};
/// Phase summary payloads and source inspection entry points owned by `inspect`.
pub use inspect::{
    SourceInspection, cli_ir_inspection_for_source, cli_ir_inspection_for_source_with_config,
    hir_inspection_for_source, hir_inspection_for_source_with_config, hir_inspection_json, lex_inspection_for_source,
    lex_inspection_for_source_with_config, parse_inspection_for_source, parse_inspection_for_source_with_config,
};
/// Fully analyzed, validated MIR dumps from `inspect`; no execution is requested.
#[cfg(feature = "mir-core")]
pub use inspect::{mir_output_for_source, mir_output_for_source_with_config};
/// Byte-preserving zero-start loop-head rewrite from `range_word_codemod`.
pub use range_word_codemod::{RangeWordCodemod, rewrite_zero_start_range_heads};
/// Optional GPU reflection JSON projection; requires `mir-core` and an enabled Metal/WGSL output.
/// Unsupported outputs return no payload rather than producing an empty reflection object.
#[cfg(feature = "mir-core")]
pub use reflection::output_reflection_json;
/// Discovery metadata and product-specific command capabilities owned by `targets`.
pub use targets::{
    TargetCapabilities, TargetCommandSurface, discoverable_targets, target_capabilities,
    target_capabilities_for_surface, target_extension, target_leaves, target_leaves_label, target_name,
};
/// Source aspect-verification results and checker integration owned by `verify`.
pub use verify::{VerifySourceResult, verify_source, verify_source_with_config};

#[cfg(test)]
#[path = "check_backend_test.rs"]
mod check_backend_test;

#[cfg(test)]
#[path = "services_test.rs"]
mod tests;
