//! Test host for generic specialization after package identity and arena merging.
//!
//! The API in `radix_mir_lower::lower::package_instantiate` consumes merged function,
//! definition, type/shape, and symbol identities plus retained templates and device/policy facts.
//! It can mutate the program and arenas before returning `MirError`s; callers must discard
//! error-bearing output and rebuild validation after success. This test-only adapter adds no
//! remapping or validation: its re-exports supply the companion tests' scope. Package linking
//! and final validation are coordinated by the `mir` module in `radix-program`.
//!
//! An empty template map bypasses specialization and composition rather than certifying the
//! existing program. Retained templates, generic declaration order, and imported device routes
//! are companion facts, not recoverable from source IDs alone. Successful instance records also
//! leave unrelated signatures and runtime shape obligations to their own checks; no helper here
//! executes the program or writes an artifact.

/// Forward the implementation surface owned by `radix_mir_lower::lower::package_instantiate`.
pub use radix_mir_lower::lower::package_instantiate::*;

// Companion tests share the parent construction scope and imported type helpers.
/// Parent test scope; these names do not introduce another lowering context.
pub use super::*;
/// Shared type/shape substitution helpers owned by `radix_mir::generic`.
pub use radix_mir::generic::{
    MirShapeBindings, bind_generic_type_witness_with_shapes, canonical_index, function_contains_shape_size,
    instantiate_existing_generic_type, instantiate_generic_type_with_shapes, substitute_shape_size_constants,
    substitute_tensor_from_flat_shape_size_constants,
};
/// Exported callable/device contracts used to model package imports in tests.
pub use radix_semantic::file_interface::{
    FileExportKind, FileInterface, InterfaceDeviceContract, InterfaceDeviceRole, InterfaceDeviceVisibility,
};
/// Standard map used to assemble package metadata fixtures.
pub use std::collections::HashMap;

#[cfg(test)]
#[path = "package_instantiate_test.rs"]
mod tests;
