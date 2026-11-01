//! C source backend: façade re-export of the `radix-hir-c` leaf.
//!
//! The leaf owns every C emission decision — expression, statement, type,
//! and naming policy plus the header-only runtime — and fails closed on
//! HIR it cannot map. This module only re-exports the leaf's public surface
//! under the historical `crate::codegen::c` path behind feature `hir-c`;
//! target dispatch and the shared rejection gates live in
//! [`crate::codegen`], and package-level C assembly in `radix-program`
//! consumes these names.

pub use radix_hir_c::{
    CCodegen, CImportedFunction, CImportedParam, COutput, CPackageUnit, namespace_function_uses, sanitize_export_name,
};
