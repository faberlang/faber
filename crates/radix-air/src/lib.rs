//! AIR is the Autograd IR — a pure-functional value graph between HIR and MIR.
//!
//! Package `radix-air` owns:
//! - Reverse-mode AD transforms (`reverse_ad`, `reverse_ad_callgraph`)
//! - Fusion transforms (fusion)
//! - The pure AIR value graph and its validation model
//!
//! The radix-mir-free AIR AST (`nodes`) and the independent reference
//! (`independent_reference`) live in the leaf crate `radix-air-nodes`
//! (defect-audit P0-1: independence from the production bridge is a compile
//! error there, enforced by the dependency graph). This crate re-exports both
//! modules for path stability, so `crate::nodes` / `crate::independent_reference`
//! consumers and the star surface below do not churn.
//!
//! The test-side device-path oracle and the actual-program equivalence gate
//! (`device_program_oracle`, `origin_preservation`) live in `radix-air-oracle`
//! (defect-audit P0-1 / design note): that crate depends on `radix-air-nodes` +
//! `radix-mir` + `radix-types` but **not** on this crate, so the oracle cannot
//! re-enter the AIR→MIR bridge — a structural bar, replacing the retired
//! substring guard. This crate pulls it in as a dev-dependency only;
//! production builds no longer compile it.
//!
//! It does **not** own HIR→AIR lowering. That stays in package `radix-module`
//! because it depends on the semantic surface. The AIR→MIR bridge and its
//! proof suite live in `radix-air-bridge`, above this crate; this crate keeps
//! the pure value graph and the AD transforms.
//!
//! Package `radix-module` re-exports this crate as `radix_module::air` for path stability.

pub mod companion_relation;
pub mod dump;
pub mod fusion;
pub mod generated_differentiable_eligibility;
pub mod names;
pub mod reverse_ad;
pub mod reverse_ad_callgraph;
pub mod validate;

pub use radix_air_nodes::{independent_reference, nodes, sexp};

pub use companion_relation::{
    AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY, AirCompanionBoundaryChannelError,
    AirCompanionBoundaryChannelFailureKind, AirCompanionBoundaryPosture,
    AirCompanionDerivativeKind, AirCompanionErrorChannel, AirCompanionErrorResultSlot,
    AirCompanionFailedLaneIdentity, AirCompanionOracleRef, AirCompanionRelation,
    AirCompanionRelationError, AirCompanionRelationFailureKind, AirCompanionRelationFailureRow,
    AirCompanionRelationNonClaim, AirCompanionRelationNonClaimKind, AirCompanionSelectedInput,
    AirCompanionSelectedOutput, air_companion_relation_failure_rows,
    air_companion_relation_non_claims, validate_boundary_error_channel,
    validate_companion_relation,
};
pub use dump::{AirInspectionDump, dump_inspection, dump_program};
pub use generated_differentiable_eligibility::{
    AirGeneratedDifferentiableEligibilityFacet, AirGeneratedDifferentiableEligibilityRow,
    AirGeneratedDifferentiableEligibilityStatus, AirGeneratedDifferentiableNonClaim,
    AirGeneratedDifferentiableNonClaimKind, AirGeneratedDifferentiableOwner,
    AirGeneratedDifferentiableOwnerRow, air_generated_differentiable_allowed_tensor_methods,
    air_generated_differentiable_allowed_tensor_ops, air_generated_differentiable_eligibility_rows,
    air_generated_differentiable_non_claims, air_generated_differentiable_owner_rows,
};

pub use names::{AIR_BACKWARD_SYMBOL_PATTERN, AirNameAllocator, AirNames, backward_symbol};
pub use nodes::*;

pub use validate::{AirValidationError, validate_program};

#[cfg(test)]
mod test_support;

#[cfg(test)]
#[path = "independent_reference_test.rs"]
mod independent_reference_test;

#[cfg(test)]
#[path = "reverse_ad_callgraph_test.rs"]
mod reverse_ad_callgraph_test;

#[cfg(test)]
#[path = "reverse_ad_selected_test.rs"]
mod reverse_ad_selected_test;

#[cfg(test)]
#[path = "reverse_ad_saved_test.rs"]
mod reverse_ad_saved_test;
