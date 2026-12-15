//! AIR→MIR re-lowering and the proofs that check its output.
//!
//! Package `radix-air-bridge` owns the bridge from the pure AIR model in
//! `radix-air` to MIR, plus the proofs that validate its output. It also owns
//! its own proof tests, which share this crate's single `radix_air` instance.
//! This crate sits above `radix-air`; `radix-air` cannot depend on this crate
//! without reversing that dependency direction.

pub mod air_to_mir_backward_proof;
pub mod gradient_check_admission;
pub mod mir_backward_result_contract;
mod to_mir;
pub mod to_mir_bridge;

#[cfg(test)]
mod not_yet_issue_test;

#[cfg(test)]
mod test_support;

#[cfg(test)]
mod reverse_ad_test_support;

#[cfg(test)]
pub mod same_shape_derivative_oracle;
#[cfg(test)]
pub mod same_shape_transform_proof;

#[cfg(test)]
pub use same_shape_derivative_oracle::{
    AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP, AIR_SAME_SHAPE_FINITE_DIFFERENCE_TOLERANCE,
    AirSameShapeDerivativeFailureKind, AirSameShapeDerivativeFailureRow,
    AirSameShapeDerivativeInput, AirSameShapeDerivativeNonClaim,
    AirSameShapeDerivativeNonClaimKind, air_same_shape_derivative_failure_rows,
    air_same_shape_derivative_non_claims, exact_input_gradient, exact_output, weighted_output_sum,
};
#[cfg(test)]
pub use same_shape_transform_proof::{
    AirSameShapeTransformError, AirSameShapeTransformFailureKind, AirSameShapeTransformFailureRow,
    AirSameShapeTransformNonClaim, AirSameShapeTransformNonClaimKind, AirSameShapeTransformSymbols,
    air_same_shape_transform_failure_rows, air_same_shape_transform_non_claims,
    prove_matmul_companion, prove_reduction_companion, prove_same_shape_elementwise_companion,
    prove_shaper_companion, prove_symbolic_reduction_companion,
    prove_symbolic_same_shape_elementwise_companion,
};

#[cfg(test)]
#[path = "companion_relation_test.rs"]
mod companion_relation_test;
#[cfg(test)]
#[path = "fusion_test.rs"]
mod fusion_test;
#[cfg(test)]
#[path = "origin_preservation_test.rs"]
mod origin_preservation_test;
#[cfg(test)]
#[path = "reverse_ad_bugfix_test.rs"]
mod reverse_ad_bugfix_test;
#[cfg(test)]
#[path = "reverse_ad_control_test.rs"]
mod reverse_ad_control_test;
#[cfg(test)]
#[path = "reverse_ad_detach_test.rs"]
mod reverse_ad_detach_test;
#[cfg(test)]
#[path = "reverse_ad_edge_test.rs"]
mod reverse_ad_edge_test;
#[cfg(test)]
#[path = "reverse_ad_map_lookup_test.rs"]
mod reverse_ad_map_lookup_test;
#[cfg(test)]
#[path = "reverse_ad_mask_test.rs"]
mod reverse_ad_mask_test;
#[cfg(test)]
#[path = "reverse_ad_ops_test.rs"]
mod reverse_ad_ops_test;
#[cfg(test)]
#[path = "reverse_ad_rejection_test.rs"]
mod reverse_ad_rejection_test;
#[cfg(test)]
#[path = "reverse_ad_round_test.rs"]
mod reverse_ad_round_test;
#[cfg(test)]
#[path = "reverse_ad_select_test.rs"]
mod reverse_ad_select_test;

#[cfg(test)]
#[path = "reverse_ad_shape_test.rs"]
mod reverse_ad_shape_test;
#[cfg(test)]
#[path = "reverse_ad_test.rs"]
mod reverse_ad_test;
#[cfg(test)]
#[path = "to_mir_attention_test.rs"]
mod to_mir_attention_test;
#[cfg(test)]
#[path = "to_mir_indexed_test.rs"]
mod to_mir_indexed_test;
#[cfg(test)]
#[path = "to_mir_record_test.rs"]
mod to_mir_record_test;
#[cfg(test)]
#[path = "to_mir_tensor_constant_test.rs"]
mod to_mir_tensor_constant_test;

pub use air_to_mir_backward_proof::{
    AirToMirBackwardValidationError, AirToMirBackwardValidationFailureKind,
    AirToMirBackwardValidationFailureRow, AirToMirBackwardValidationNonClaim,
    AirToMirBackwardValidationNonClaimKind, AirToMirBackwardValidationProof,
    air_to_mir_backward_validation_failure_rows, air_to_mir_backward_validation_non_claims,
    validate_generated_backward_to_mir, validate_generated_backward_to_mir_from_function,
    validate_generated_backward_to_mir_from_function_with_saves,
};
pub use gradient_check_admission::AirSameShapeTransformProof;
pub use gradient_check_admission::{
    AIR_GRADIENT_CHECK_ADMISSION_BOUNDARY, AIR_GRADIENT_CHECK_MATMUL_ADMISSION_BOUNDARY,
    AIR_GRADIENT_CHECK_MATMUL_ORACLE_CASE_FAMILY, AIR_GRADIENT_CHECK_ORACLE_CASE_FAMILY,
    AIR_GRADIENT_CHECK_ORACLE_PACKET, AIR_GRADIENT_CHECK_REDUCTION_ADMISSION_BOUNDARY,
    AIR_GRADIENT_CHECK_REDUCTION_ORACLE_CASE_FAMILY,
    AIR_GRADIENT_CHECK_REVERSE_AD_ADMISSION_BOUNDARY,
    AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY,
    AIR_GRADIENT_CHECK_SYMBOLIC_ADMISSION_BOUNDARY,
    AIR_GRADIENT_CHECK_SYMBOLIC_ELEMENTWISE_ORACLE_CASE_FAMILY,
    AIR_GRADIENT_CHECK_SYMBOLIC_REDUCTION_ORACLE_CASE_FAMILY, AirGradientCheckAdmissionError,
    AirGradientCheckAdmissionFailureKind, AirGradientCheckAdmissionFailureRow,
    AirGradientCheckAdmissionInputs, AirGradientCheckAdmissionNonClaim,
    AirGradientCheckAdmissionNonClaimKind, AirGradientCheckAdmissionProof,
    AirGradientCheckEligibilityWitness, admit_generated_gradient_check,
    air_gradient_check_admission_failure_rows, air_gradient_check_admission_non_claims,
    air_gradient_check_eligibility_witness,
};
pub use gradient_check_admission::{
    AIR_SAME_SHAPE_DERIVATIVE_ORACLE_CASES, AIR_SAME_SHAPE_DERIVATIVE_ORACLE_PACKET,
    AIR_SAME_SHAPE_DERIVATIVE_SYMBOLIC_CASES, AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY,
    AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY, AirSameShapeDerivativeOracleCase,
    AirSameShapeDerivativeOracleOp, AirSameShapeDerivativeReference,
    AirSameShapeDerivativeSymbolicCase, AirSameShapeSymbolicShape,
    air_same_shape_derivative_oracle_cases, air_same_shape_derivative_symbolic_cases,
};
pub use mir_backward_result_contract::{
    AirMirBackwardResultAbiKind, AirMirBackwardResultContract, AirMirBackwardResultContractError,
    AirMirBackwardResultContractFailureKind, AirMirBackwardResultContractFailureRow,
    AirMirBackwardResultContractProof, AirMirBackwardResultErrorSlot, AirMirBackwardResultField,
    AirMirBackwardResultFieldRole, air_mir_backward_result_contract_failure_rows,
    validate_mir_backward_result_contract, validate_record_gradient_slot,
};

pub use to_mir::to_mir_program;
pub use to_mir_bridge::{AirToMirContext, AirToMirError};

#[cfg(test)]
mod axis_concat_test;
#[cfg(test)]
mod reverse_ad_permute_test;
#[cfg(test)]
mod scaled_contraction_test;

#[cfg(test)]
mod logsumexp_test;

#[cfg(test)]
#[path = "routed_contraction_test.rs"]
mod routed_contraction_test;
