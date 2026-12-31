//! MIR-to-Cranelift host capability classification, function lowering, and object/JIT emission
//! for `radix-mir-clif`.

/// Runtime import signatures, tagged payload conventions and entry symbol names.
pub use radix_mir_clif_abi::abi;
/// Structural target-support checks, separate from MIR validation and code emission.
pub mod capability;
/// Object and in-process JIT emission entry points and their owned carriers.
pub mod emit;
#[doc(hidden)]
pub mod lower;

pub use emit::{
    ClifError, ClifLibraryObject, ClifObject, NO_VALUE_SHAPE, emit_jit, emit_jit_function,
    emit_jit_functions, emit_jit_value, emit_jit_with_device, emit_library_object, emit_object,
    emit_object_with_cli_help, emit_object_with_device, emit_program, emit_program_with_cli_help,
    emit_program_with_device, install_norma_symbols,
};
pub use lower::{ClifBinding, JitBundle, JitProgram, StructMeta};

#[cfg(test)]
#[path = "arena_lower_test.rs"]
mod arena_lower_test;
#[cfg(test)]
#[path = "axis_concat_test.rs"]
mod axis_concat_test;
#[cfg(test)]
mod capability_test;
#[cfg(test)]
#[path = "permute_test.rs"]
mod permute_test;
#[cfg(test)]
#[path = "shape_projection_test.rs"]
mod shape_projection_test;
