//! Standalone Rust HIR external emitter plugin and library for Faber over `+++ sexp hir`.
//!
//! Consumes canonical `+++ sexp hir` documents (decoded via `radix-hir-fhir`) and
//! lowers analyzed Faber HIR to Rust source without depending on `radix-semantic`,
//! `radix-module`, or any private `radix` crate.

pub mod ad_serve;
#[cfg(test)]
#[path = "ad_serve_test.rs"]
mod ad_serve_test;
#[cfg(test)]
#[path = "builtin_fault_display_test.rs"]
mod builtin_fault_display_test;
#[cfg(test)]
#[path = "byte_slice_view_emit_test.rs"]
mod byte_slice_view_emit_test;
#[cfg(test)]
#[path = "narrowed_from_valor_test.rs"]
mod narrowed_from_valor_test;
#[cfg(test)]
#[path = "not_yet_issue_test.rs"]
mod not_yet_issue_test;
#[cfg(test)]
#[path = "projected_alias_conflict_test.rs"]
mod projected_alias_conflict_test;
#[cfg(test)]
#[path = "return_thread_emit_test.rs"]
mod return_thread_emit_test;
#[cfg(test)]
#[path = "space_admission_test.rs"]
mod space_admission_test;
#[cfg(test)]
#[path = "target_import_test.rs"]
mod target_import_test;
#[cfg(test)]
#[path = "union_member_disambiguation_test.rs"]
mod union_member_disambiguation_test;
#[cfg(test)]
#[path = "wasm_codegen_fixes_test.rs"]
mod wasm_codegen_fixes_test;

pub mod carried_defaults;
pub mod carried_nominals;
pub mod codegen_helpers;
#[cfg(test)]
#[path = "codegen_helpers_test.rs"]
mod codegen_helpers_test;
pub mod decl;
mod display_tokens;
mod embedded_norma;
mod embedded_runtime;
mod error_delivery;
pub mod expr;
pub mod figura;
mod float_cell;
pub mod format_type;
pub mod format_value;
pub mod frame_shim;
mod generic_bounds;
pub mod heritage;
mod ident;
pub mod import_params;
pub mod instans_precision_sem;
pub mod intrinsics;
pub mod list_tensor_conversion;
pub mod live_tuus_cursor;
pub mod matrix_shape;
pub mod method_calls;
pub mod module;
pub mod needs;
pub mod ordering;
mod package_collection_plan;
mod param_borrow;
mod policy_plan;
pub mod prelude;
mod record_display;
pub mod recursive_fields;
pub mod representation_plan;
#[cfg(test)]
#[path = "representation_plan_test.rs"]
mod representation_plan_test;
mod return_shape;
pub mod runtime_contract_sparsa;
pub mod runtime_contract_tensor;
mod runtime_spelling;
mod scratch;
#[cfg(test)]
#[path = "scratch_test.rs"]
mod scratch_test;
pub mod shape_boundary;
mod show;
pub mod stmt;
pub mod tensor_bracket;
pub mod tensor_type_directed_policy;
pub mod type_shape;
pub mod types;
pub mod vector_width;

mod class_state;

// Rust CLI emission stays in the leaf (uses radix_codegen_shared::cli_ir types).
pub mod cli;

// Standalone `+++ sexp hir` document boundary, `LoadedUnit` adapter, package assembly, builder, and plugin protocol.
pub mod build;
pub mod document;
pub mod loaded_adapter;
pub mod package;
pub mod protocol;

pub use build::{
    BuildError, BuildKind, BuildOptions, BuiltArtifact, build_rust_document,
    build_rust_document_with_options, build_rust_package_dir, build_rust_package_dir_with_options,
    resolve_faber_runtime_path,
};

pub use document::{
    DocumentError, EmitError, decode_hir_document, emit_rust_document,
    emit_rust_document_with_options, select_hir_section,
};
pub use import_params::generate_def_table;
pub use loaded_adapter::{EmitOptions, emit_loaded_unit};
pub use module::*;
pub use package::{
    ModuleNode, assemble_crate, emit_emitter_package, emit_rust_package_dir,
    emit_rust_package_dir_with_options,
};

use handroll::FxHashSet;
use radix_hir::DefId;

/// Rust backend output.
#[derive(Debug, Clone)]
pub struct RustOutput {
    /// Complete generated Rust source.
    pub code: String,
}

/// GPU kernel builtin variables available to generated Rust code.
///
/// Leaf-local mirror of monolith `GpuBuiltin`. Parent maps at the
/// `set_gpu_builtins` boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBuiltin {
    GlobalInvocationX,
    GlobalInvocationY,
    GlobalInvocationZ,
    GlobalInvocationId,
    WorkgroupIdX,
    WorkgroupIdY,
    WorkgroupIdZ,
    WorkgroupId,
    LocalInvocationIdX,
    LocalInvocationIdY,
    LocalInvocationIdZ,
    LocalInvocationId,
    WorkgroupSizeX,
    WorkgroupSizeY,
    WorkgroupSizeZ,
}

impl GpuBuiltin {
    /// Stable target identifier spelling (matches MIR `MirKernelBuiltin`).
    #[must_use]
    pub fn spelling(self) -> &'static str {
        match self {
            Self::GlobalInvocationX => "global_invocation_x",
            Self::GlobalInvocationY => "global_invocation_y",
            Self::GlobalInvocationZ => "global_invocation_z",
            Self::GlobalInvocationId => "global_invocation_id",
            Self::WorkgroupIdX => "workgroup_id_x",
            Self::WorkgroupIdY => "workgroup_id_y",
            Self::WorkgroupIdZ => "workgroup_id_z",
            Self::WorkgroupId => "workgroup_id",
            Self::LocalInvocationIdX => "local_invocation_id_x",
            Self::LocalInvocationIdY => "local_invocation_id_y",
            Self::LocalInvocationIdZ => "local_invocation_id_z",
            Self::LocalInvocationId => "local_invocation_id",
            Self::WorkgroupSizeX => "workgroup_size_x",
            Self::WorkgroupSizeY => "workgroup_size_y",
            Self::WorkgroupSizeZ => "workgroup_size_z",
        }
    }
}

/// Failable and async function facts for Rust emission.
#[derive(Default, Clone)]
pub struct RustFailableFacts {
    pub failable: FxHashSet<DefId>,
    pub async_defs: FxHashSet<DefId>,
}

#[cfg(test)]
#[path = "non_native_int_emit_test.rs"]
mod non_native_int_emit_test;

pub mod in_process;
/// Static in-process emitter plugin handle for registration in Faber binaries.
pub static PLUGIN: in_process::Emitter = in_process::Emitter;

/// Materialize the bundled generated Norma source crate under `cache_dir`, if available.
pub fn embedded_norma_crate_dir(cache_dir: &std::path::Path) -> Option<std::path::PathBuf> {
    embedded_norma::norma_crate_dir(cache_dir).ok().flatten()
}
/// Internal Stage-1 package emitter for the generated Norma dependency.
#[doc(hidden)]
pub static STAGE1_EXTERNAL_NORMA_PLUGIN: in_process::Stage1ExternalNormaEmitter =
    in_process::Stage1ExternalNormaEmitter;

/// Build-matched inputs for Stage 1's generation protocol.
#[doc(hidden)]
pub const NORMA_INPUTS: &str = env!("FABER_NORMA_INPUTS");

/// Stage 1 can regenerate a stale local artifact, but Stage 2 must not use it.
#[doc(hidden)]
pub const STALE_NORMA: bool = option_env!("FABER_STALE_NORMA").is_some();

#[cfg(test)]
mod generic_valor_closure_test;

#[cfg(test)]
mod function_space_admission_test;

#[cfg(test)]
mod loop_owned_arg_test;

#[cfg(test)]
mod pascal_stage2_test;

#[cfg(test)]
mod rebound_alias_param_test;

#[cfg(test)]
mod size_param_index_test;
