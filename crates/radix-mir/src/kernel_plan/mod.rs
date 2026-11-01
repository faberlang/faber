//! Backend-neutral algorithm recipes for MIR compute kernels.
//!
//! The ABI in [`crate::abi`] owns resource bindings, workgroup sizes, and dispatch contracts;
//! this module adds algorithm facts such as operand tiles, barrier schedules, reduction
//! projections, padding, and literal versus launch-bound extents. Target syntax and device
//! execution live outside this module. A representable recipe is not proof of target support.
//!
//! `plan.rs` owns the data model. `build.rs` resolves recipes from coherent MIR, kernel
//! signatures, and the matching [`crate::MirValidationContext`]; `validate.rs` checks the
//! static facts retained in a plan. Constructors do not implicitly call
//! [`CollectionKernelPlan::validate`], and runtime extents still require launch-time checks.
//! Local and type identities must retain their originating function and type arena.
//!
//! `packed.rs` owns layout admission and reference arithmetic; `packed_dequant.rs` supplies
//! additional packed decoding formulas. Admission, static validation, and implemented decoding
//! coverage are distinct checks. These operations allocate ordinary in-memory results without
//! file I/O, processes, device launches, or diagnostic emission. Resolution failures return
//! `None` or typed errors; callers must not reinterpret a refused recipe as elementwise work.
//!
//! Continue at [`crate::device_program_plans`] for whole-function and subchain classification,
//! or [`crate::kernel_decomposition`] for splitting bodies that cannot use one recipe.

mod build;
mod packed;
mod packed_dequant;
mod plan;
mod validate;

/// Recipe construction, shape resolution, and multi-output launch facts from `build.rs`.
pub use build::*;
/// Packed-layout admission and reference arithmetic from `packed.rs`.
pub use packed::*;
/// Additional packed block decoders and arithmetic probes from `packed_dequant.rs`.
pub use packed_dequant::*;
/// Backend-neutral recipe types, constants, and shape classes from `plan.rs`.
pub use plan::*;
/// Static recipe validation errors from `validate.rs`.
pub use validate::*;

#[cfg(test)]
#[path = "exhaustiveness_test.rs"]
mod exhaustiveness_test;
#[cfg(test)]
#[path = "kernel_plan_test.rs"]
mod tests;
