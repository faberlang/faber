//! Shared CLI argument surface, package-local v2 IR cache orchestration, and
//! portable/external emitter drivers for `faber`.
//!
//! `faber-ir-driver` sits cleanly below `faber-cli-core` without pulling in LSP,
//! MCP, embedded explain indexes, corpus orchestration, or device runtimes.

extern crate self as faber_cli;

/// Shared CLI argument records used by `faber`, `faber-ir-driver`, and device runtimes.
#[doc(hidden)]
pub mod cli_surface;

/// Internal alias keeping `crate::cli::*` paths source-compatible inside this crate.
pub(crate) mod cli {
    pub use crate::cli_surface::*;
}

pub(crate) use faber_package::{
    cli_reentry_command, emitter_protocol, exit_status, library, package, postprocess,
    target_catalog,
};

#[doc(hidden)]
pub mod cache;
pub(crate) mod cache_doctor;
#[cfg(feature = "hir-fhir")]
#[doc(hidden)]
pub mod check_ir_cache;
#[doc(hidden)]
pub mod emit;
#[doc(hidden)]
pub mod emit_air;
#[doc(hidden)]
pub mod emit_hir;
#[cfg(test)]
#[path = "emit_kir_test.rs"]
mod emit_kir_test;
#[doc(hidden)]
pub mod emit_lir;
pub(crate) mod emitter_files;
#[cfg(any(feature = "hir-fhir", feature = "run"))]
#[doc(hidden)]
pub mod emitter_package;
#[doc(hidden)]
pub mod emitter_plugin;
#[doc(hidden)]
pub mod experimental_bfab;
#[doc(hidden)]
pub mod helpers;
#[cfg(all(feature = "mir-clif", feature = "hir-fhir"))]
#[doc(hidden)]
pub mod ir_cache_clif;
#[cfg(feature = "hir-fhir")]
pub(crate) mod ir_cache_comptime;
#[doc(hidden)]
pub mod ir_cache_driver;
pub(crate) mod ir_cache_llvm_fragments;
#[cfg(test)]
#[path = "ir_cache_llvm_fragments_test.rs"]
mod ir_cache_llvm_fragments_test;
#[cfg(feature = "hir-fhir")]
pub(crate) mod ir_cache_output;
#[cfg(all(test, feature = "hir-fhir"))]
#[path = "ir_cache_output_test.rs"]
mod ir_cache_output_test;
pub(crate) mod ir_cache_transport;
#[cfg(test)]
#[path = "ir_cache_transport_test.rs"]
mod ir_cache_transport_test;
#[cfg(feature = "hir-fhir")]
pub(crate) mod ir_cache_wasm_fragments;
#[cfg(all(test, feature = "hir-fhir"))]
#[path = "ir_cache_wasm_fragments_test.rs"]
mod ir_cache_wasm_fragments_test;
#[doc(hidden)]
pub mod ir_export;
#[doc(hidden)]
pub mod linked_pass;
#[cfg(feature = "hir-fhir")]
pub(crate) mod pass_cache;
#[cfg(all(test, feature = "hir-fhir"))]
#[path = "pass_cache_test.rs"]
mod pass_cache_test;
#[doc(hidden)]
pub mod pass_emit;
#[doc(hidden)]
pub mod pass_package_transport;
#[doc(hidden)]
pub mod pass_pipeline;
#[doc(hidden)]
pub mod pass_plan;
#[doc(hidden)]
pub mod pass_process;
#[doc(hidden)]
pub mod phase_counts;
#[doc(hidden)]
pub mod source;
#[cfg(all(feature = "run", feature = "hir-fhir"))]
#[doc(hidden)]
pub mod test_ir_cache;

pub use helpers::{
    configure_embedded_library_fallback_if_needed, diagnostic_mode,
    exit_runner_feature_unavailable, print_inspection, single_file_locale_config,
    single_file_locale_config_and_pack,
};
pub use source::read_source;
