//! Backend-neutral algorithm recipes between MIR kernel classification and launch planning.
//!
//! The ABI in [`radix_mir::abi`] owns resource bindings, workgroup sizes, and dispatch contracts;
//! this module adds algorithm facts such as operand tiles, barrier schedules, reduction
//! projections, padding, and literal versus launch-bound extents. Target syntax and device
//! execution live outside this module. A representable recipe is not proof of target support.
//!
//! MIR-derived recipes require coherent facts from one function, its kernel signature, and
//! the matching [`radix_mir::MirValidationContext`]. The returned recipe owns its payload, but
//! is not self-contained: consumers still need that MIR and signature for resource identities,
//! operand data flow, and launch-bound shapes. Local IDs stay function-local and type IDs stay
//! tied to their originating arena; cloning a recipe does not remap either namespace.
//!
//! `plan.rs` owns the data model. `build.rs` resolves recipes and dispatches static checks to
//! `validate.rs`. Constructors do not implicitly call [`CollectionKernelPlan::validate`], and
//! validation checks only retained structural facts, not arbitrary MIR bodies or runtime extents.
//! `packed.rs` owns layout admission and reference arithmetic; `packed_dequant.rs` supplies
//! additional packed decoding formulas. Admission, static validation, and implemented decoding
//! coverage are distinct checks.
//!
//! These operations allocate ordinary in-memory results without file I/O, processes, device
//! launches, or diagnostic emission. Failed resolution returns `None` or typed errors, with
//! arithmetic and indexing preconditions documented on the helpers that assume them. A refused
//! recipe must not be reinterpreted as elementwise work.
//!
//! Start at [`crate::device_program_plans`] for whole-function and subchain classification,
//! or [`crate::kernel_decomposition`] for splitting bodies that cannot use one recipe.
//! Downstream, `device_program_plans/launch.rs` describes launch stages and
//! `device_program/launch_geometry.rs` binds concrete call-site shapes.

mod build;
mod indexed;
mod packed;
mod packed_dequant;
mod permute;
mod plan;
mod row_call;
mod validate;

/// Recipe construction and static-check entry points from `build.rs`.
///
/// Includes output-tuple extent checks and operand-fact readers; construction alone is not
/// validation. Recipe payload definitions are re-exported separately from `plan.rs`.
pub use build::*;
#[doc(hidden)]
pub use indexed::IndexedCall;
pub use indexed::{IndexedMode, IndexedPlan, ScatterPolicy};
/// Packed-layout admission and reference arithmetic from `packed.rs`.
pub use packed::*;
/// Additional packed block decoders and arithmetic probes from `packed_dequant.rs`.
pub use packed_dequant::*;
#[doc(hidden)]
pub use permute::permute_chain_link;
pub(crate) use permute::{
    permute_forward_value_is_read, permute_input_origin, permute_result_reaches_local,
    permute_slot_read_count,
};
/// Backend-neutral recipe types, constants, and shape classes from `plan.rs`.
pub use plan::*;
/// ABI recipe-shape readers shared with the plan builders; owned by
/// [`radix_mir::abi::recipe_shape`].
pub use radix_mir::abi::recipe_shape::{
    ComputePrecision, PlanEpsilon, const_non_negative, layer_norm_const_facts,
    transformer_operand_dims, transformer_operand_dims_typed, transformer_recipe_shape,
    transformer_recipe_shape_typed, transformer_statement_args,
};
/// The named operands of a row-operation call, from `row_call.rs`.
pub use row_call::RowCall;
/// Static recipe validation errors from `validate.rs`.
pub use validate::*;

#[cfg(test)]
#[path = "exhaustiveness_test.rs"]
mod exhaustiveness_test;
#[cfg(test)]
#[path = "kernel_plan_test.rs"]
mod tests;
