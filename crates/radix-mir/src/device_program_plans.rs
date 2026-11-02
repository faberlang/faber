//! Typed device-program plan mapping, carried-fact agreement, and launch
//! descriptors.
//!
//! This module is the fail-closed `MirCollectionOp` →
//! [`crate::kernel_plan::CollectionKernelPlan`] bridge, and the projection
//! from a built [`crate::device_program::DeviceProgram`] to the typed facts
//! hosts launch with:
//!
//! - `mapping.rs`: map a collection intrinsic plus the resolved dispatch
//!   contract onto the closed recipe set, and scan a whole kernel function
//!   for the single plan it carries.
//! - `recipes.rs`: classify collection ops — recipe op, pointwise transform
//!   covered by the generic elementwise body, or unplannable.
//! - `subchain_resolution.rs` / `subchain_signatures.rs`: re-derive the plan
//!   and build the kernel signature for a (possibly decomposed) subchain
//!   from the same typed facts a whole-function kernel uses.
//! - `carried_facts.rs`: cross-check a carried program's plans and resource
//!   lists against the plan and signature re-derived from the kernel
//!   function's typed facts.
//! - `launch.rs`: derive backend-neutral launch descriptors, the recipe
//!   family tag, and the additive executor-plan sections (library
//!   selections, runtime allocation/view bindings, speculative-verification
//!   records).
//!
//! Boundary: input is validated MIR — a `MirFunction`, its
//! `MirKernelSignature`, and `MirCollectionOp` calls — plus the resolved
//! `CollectionOpContract` from `crate::abi`; output is typed plans,
//! signatures, descriptors, and error values. Nothing here reads or emits
//! text, touches files, or launches tools; every decision comes from typed
//! facts, never from emitted source.
//!
//! Failure policy: an op with no recipe is a typed [`PlanMappingError`],
//! never a silent `CollectionKernelPlan::Elementwise` floor — elementwise is
//! decided by the function-level scan over the body's complete op set, not
//! by falling back. Mixed-recipe bodies are split before planning by
//! [`crate::kernel_decomposition::decompose_kernel_function`]; they are not
//! merged here.

use crate::abi::MirAbiError;
use std::fmt;

// The leaf modules are private and re-exported flat: consumers reach every
// item through `crate::device_program_plans` without knowing which file owns
// it (the header maps ownership to files).
mod carried_facts;
mod launch;
mod mapping;
mod recipes;
mod subchain_resolution;
mod subchain_signatures;

pub use self::carried_facts::*;
pub use self::launch::*;
pub use self::mapping::*;
pub use self::recipes::*;
pub use self::subchain_resolution::*;
pub use self::subchain_signatures::*;

/// A typed plan-mapping failure (contract resolution, operand shapes, or a
/// recipe mismatch). Carries a stable message; the emitters map it onto their
/// own fail-closed diagnostics.
///
/// The message is a compiler-facing detail string, not a localized
/// diagnostic: callers wrap it in the error surface their consumer sees.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlanMappingError {
    /// Human-readable failure detail (compiler-facing, not localized).
    pub message: String,
}

impl PlanMappingError {
    /// Wrap a detail message as a plan-mapping failure.
    pub(crate) fn mapping(shape: impl Into<String>) -> Self {
        Self {
            message: shape.into(),
        }
    }
}

impl fmt::Display for PlanMappingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for PlanMappingError {}

/// An ABI contract failure is already a plan-mapping failure: both surfaces
/// are fail-closed string-detail errors, so the detail is carried verbatim.
impl From<MirAbiError> for PlanMappingError {
    fn from(error: MirAbiError) -> Self {
        Self::mapping(error.message)
    }
}

#[cfg(test)]
#[path = "device_program_plans_test.rs"]
pub(crate) mod tests;
