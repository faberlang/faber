//! Feature-gated C source emission and package-call metadata from `radix-hir-c`.
//!
//! The leaf owns C syntax, naming, subset rejection, and runtime-header selection;
//! this facade adds no validation or execution. Parent `crate::codegen` dispatch
//! supplies coherent analyzed HIR, types, interner, and display tokens, then wraps
//! the leaf's `COutput::code` in the distinct module-level output carrier. Unsupported
//! forms return `CodegenError` without partial source; emission does not invoke C tools.
//!
//! Package assembly in `radix-program` also uses these exports. Imported signatures
//! must use the importer's type arena, and C export names must agree across files.
//! A package discovery pass can return provisional source: if any module allocates,
//! all modules must be emitted again with the hidden arena parameter enabled.
//! `CCodegen::generate_package_unit` owns that contract; this module does not link
//! translation units or supply the `runtime/c/faber.h` header to a host compiler.

/// C emitter and owned source results, plus package import/export support.
///
/// Contracts are defined by `radix_hir_c`: in particular, `CPackageUnit::allocates`
/// controls package-wide re-emission, while ordinary `Codegen::generate` performs
/// arena discovery for one module. Availability here requires feature `hir-c` and
/// does not by itself establish a product build or run route.
pub use radix_hir_c::{
    CCodegen, CImportedFunction, CImportedParam, COutput, CPackageUnit, namespace_function_uses, sanitize_export_name,
    with_host_worker_count,
};
