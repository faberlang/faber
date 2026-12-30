//! Standalone TypeScript HIR emitter and Node builder plugin for Faber.
//!
//! Consumes canonical `+++ sexp hir` documents and `EmitterPackage` v1
//! transports via `radix-hir-fhir` and emits TypeScript source or self-contained
//! Node ESM executables backed by the embedded `@faber/runtime` TypeScript
//! runtime modules.

mod ad_serve;
mod block_transfer;
mod host_worker_count;
mod vector_width;

pub use expr::module_has_lane_launch;
pub use host_worker_count::{with_host_worker_count, with_host_worker_count_for};

pub mod cli;
mod conversion_route;
pub mod decl;
pub mod document;
mod error_conversion;
pub mod expr;
pub mod failable;
pub mod format_value;
mod littera_conversion;
pub mod module;
pub mod needs;
pub mod node_artifact;
pub mod package;
pub mod package_merge;
pub mod protocol;
mod show;
mod size_binding;
pub mod stmt;
mod text_literal;
mod trap;
pub mod types;

/// TypeScript backend output.
pub struct TypeScriptOutput {
    /// Complete generated TypeScript source.
    pub code: String,
}

pub use radix_hir::FailableFacts;

pub use module::{ExternalSizeParam, TsCodegen};
pub use package_merge::{PackageMergeError, merge_package_modules};
pub use size_binding::unbound_size_param_descriptors;

#[cfg(test)]
#[path = "at_read_test.rs"]
mod at_read_test;
#[cfg(test)]
#[path = "block_control_flow_emit_test.rs"]
mod block_control_flow_emit_test;
#[cfg(test)]
#[path = "bounded_list_conversion_emit_test.rs"]
mod bounded_list_conversion_emit_test;
#[cfg(test)]
#[path = "console_alias_test.rs"]
mod console_alias_test;
#[cfg(test)]
mod conversion_assign_radix_test;
#[cfg(test)]
#[path = "enum_exports_test.rs"]
mod enum_exports_test;
#[cfg(test)]
#[path = "genus_equality_emit_test.rs"]
mod genus_equality_emit_test;
#[cfg(test)]
mod nil_equality_emit_test;
#[cfg(test)]
#[path = "no_entry_guard_test.rs"]
mod no_entry_guard_test;
#[cfg(test)]
#[path = "not_yet_issue_test.rs"]
mod not_yet_issue_test;
#[cfg(test)]
#[path = "numeric_list_conversion_emit_test.rs"]
mod numeric_list_conversion_emit_test;
#[cfg(test)]
#[path = "target_import_coercion_test.rs"]
mod target_import_coercion_test;
#[cfg(test)]
#[path = "target_import_condition_test.rs"]
mod target_import_condition_test;
#[cfg(test)]
#[path = "target_import_test.rs"]
mod target_import_test;
#[cfg(test)]
#[path = "target_import_transfer_test.rs"]
mod target_import_transfer_test;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;
