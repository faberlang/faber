//! Differentiable eligibility ledger: facets, acceptance prerequisites, rejection rules, owner boundaries.
//!
//! Contract: eligibility is fail-closed for impure, opaque, or target-leaking shapes.

use super::*;
use crate::AirTensorOp;
use radix_mir::{
    InferenceNonClaimKind, Rank2ReductionReadinessStatus, TensorOperationFloorFamily,
    TensorOperationFloorStatus, TensorOperationFloorTarget, TensorPlacementFacet,
    TensorPlacementStatus, inference_non_claims, rank2_reduction_readiness_rows,
    tensor_operation_floor_rows, tensor_placement_policy_rows,
};

#[test]
fn generated_differentiable_eligibility_ledger_covers_required_facets() {
    let rows = air_generated_differentiable_eligibility_rows();

    for facet in [
        AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        AirGeneratedDifferentiableEligibilityFacet::RejectionReason,
        AirGeneratedDifferentiableEligibilityFacet::PurityConstraint,
        AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite,
        AirGeneratedDifferentiableEligibilityFacet::OwnerBoundary,
        AirGeneratedDifferentiableEligibilityFacet::ExplicitNonClaim,
    ] {
        assert!(
            rows.iter().any(|row| row.facet == facet),
            "missing generated differentiable eligibility facet {}",
            facet.label()
        );
    }
}

#[test]
fn accepted_source_shape_rows_cover_contract_prerequisites() {
    for subject in [
        "air_lane_metadata",
        "shared_type_table_facts",
        "air_to_air_calls_only",
        "allowed_tensor_intrinsics",
        "selected_derivative_boundary",
    ] {
        let row = row_for_subject(subject);
        assert_eq!(
            row.facet,
            AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape
        );
        assert_eq!(
            row.status,
            AirGeneratedDifferentiableEligibilityStatus::Required
        );
        assert!(!row.evidence.is_empty());
    }
}

#[test]
fn rejection_rows_are_fail_closed_for_impure_or_opaque_shapes() {
    for subject in [
        "mutation_and_places",
        "control_and_recovery_effects",
        "host_runtime_and_opaque_calls",
    ] {
        let row = row_for_subject(subject);
        assert_eq!(
            row.facet,
            AirGeneratedDifferentiableEligibilityFacet::RejectionReason
        );
        assert_eq!(
            row.status,
            AirGeneratedDifferentiableEligibilityStatus::FailClosed
        );
    }

    let target_leakage = row_for_subject("target_leakage");
    assert_eq!(
        target_leakage.facet,
        AirGeneratedDifferentiableEligibilityFacet::PurityConstraint
    );
    assert_eq!(
        target_leakage.status,
        AirGeneratedDifferentiableEligibilityStatus::FailClosed
    );
}

#[test]
fn allowed_tensor_ops_match_air_v1_method_vocabulary_and_mir_floor() {
    let expected_ops = [
        AirTensorOp::Add,
        AirTensorOp::Sub,
        AirTensorOp::Mul,
        AirTensorOp::Div,
        AirTensorOp::Neg,
        AirTensorOp::Exp,
        AirTensorOp::Log,
        AirTensorOp::Relu,
        AirTensorOp::Sqrt,
        AirTensorOp::Gelu,
        AirTensorOp::Tanh,
        AirTensorOp::LayerNorm {
            axis: 0,
            epsilon_bits: 1e-5_f64.to_bits(),
            has_gamma: false,
            has_beta: false,
        },
        AirTensorOp::SumAxis { axis: 0 },
        AirTensorOp::Sum,
        AirTensorOp::Mean,
        AirTensorOp::MatMul,
        AirTensorOp::Transpose,
        AirTensorOp::Reshape,
        AirTensorOp::Expand,
        AirTensorOp::Softmax,
        AirTensorOp::CrossEntropy,
    ];
    assert_eq!(
        air_generated_differentiable_allowed_tensor_ops(),
        &expected_ops
    );

    let expected_methods = [
        "addita",
        "subtracta",
        "multiplicata",
        "divisa",
        "nega",
        "exp",
        "ln",
        "relu",
        "sqrt",
        "gelu",
        "tanh",
        "layer_norm",
        "summa_axis",
        "summa",
        "mean",
        "matmul",
        "transpose",
        "reshape",
        "expande",
        "softmax",
        "cross_entropy",
    ];
    assert_eq!(
        air_generated_differentiable_allowed_tensor_methods(),
        &expected_methods
    );

    for (op, method) in expected_ops.into_iter().zip(expected_methods) {
        assert_eq!(op.method_name(), method);
        assert_eq!(AirTensorOp::from_method_name(method), Some(op));
    }

    for family in [
        TensorOperationFloorFamily::ElementwiseArithmetic,
        TensorOperationFloorFamily::Reductions,
        TensorOperationFloorFamily::Rank2MatMul,
    ] {
        assert!(tensor_operation_floor_rows().iter().any(|row| {
            row.family == family
                && row.target == TensorOperationFloorTarget::MirStepper
                && row.status == TensorOperationFloorStatus::MirExecutable
        }));
    }
}

#[test]
fn oracle_rows_require_independent_shape_and_failure_evidence() {
    let oracle = row_for_subject("independent_oracle_packet");
    assert_eq!(
        oracle.facet,
        AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite
    );
    assert_eq!(
        oracle.status,
        AirGeneratedDifferentiableEligibilityStatus::Required
    );
    assert!(oracle.requirement.contains("independent"));

    let shape_failure = row_for_subject("oracle_shape_and_failure");
    assert_eq!(
        shape_failure.facet,
        AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite
    );
    assert!(shape_failure.requirement.contains("shape"));
    assert!(shape_failure.requirement.contains("failable"));
}

#[test]
fn owner_rows_cover_radix_and_external_boundaries() {
    for owner in [
        AirGeneratedDifferentiableOwner::RadixAirSemantic,
        AirGeneratedDifferentiableOwner::RadixMirTarget,
        AirGeneratedDifferentiableOwner::FaberRuntime,
        AirGeneratedDifferentiableOwner::Examples,
        AirGeneratedDifferentiableOwner::FaberCli,
        AirGeneratedDifferentiableOwner::HostProvider,
    ] {
        let row = air_generated_differentiable_owner_rows()
            .iter()
            .find(|row| row.owner == owner)
            .unwrap_or_else(|| panic!("missing owner boundary row for {}", owner.label()));
        assert!(!row.owns.is_empty());
        assert!(!row.non_owner.is_empty());
    }
}

#[test]
fn non_claims_include_runtime_device_training_and_air_backend_boundaries() {
    let non_claims = air_generated_differentiable_non_claims();

    for claim in [
        AirGeneratedDifferentiableNonClaimKind::GeneratedDerivativeImplementation,
        AirGeneratedDifferentiableNonClaimKind::AirAutodiffTransform,
        AirGeneratedDifferentiableNonClaimKind::PytorchAutogradParity,
        AirGeneratedDifferentiableNonClaimKind::ExecutableTrainingLoop,
        AirGeneratedDifferentiableNonClaimKind::RuntimeInferenceSession,
        AirGeneratedDifferentiableNonClaimKind::GpuLaunchRuntime,
        AirGeneratedDifferentiableNonClaimKind::TargetAir,
        AirGeneratedDifferentiableNonClaimKind::AirLocalSemantics,
    ] {
        assert!(
            non_claims.iter().any(|row| row.claim == claim),
            "missing generated differentiable non-claim {}",
            claim.label()
        );
    }

    assert!(
        inference_non_claims()
            .iter()
            .any(|row| row.claim == InferenceNonClaimKind::InferenceSessionRunner)
    );
    assert!(
        inference_non_claims()
            .iter()
            .any(|row| row.claim == InferenceNonClaimKind::GpuLaunchRuntime)
    );
}

#[test]
fn target_leakage_row_matches_placement_and_native_readiness_blockers() {
    let row = row_for_subject("target_leakage");
    assert!(row.requirement.contains("copy-in"));
    assert!(row.requirement.contains("launch"));

    for facet in [
        TensorPlacementFacet::CopyIn,
        TensorPlacementFacet::Readback,
        TensorPlacementFacet::Sync,
    ] {
        assert!(tensor_placement_policy_rows().iter().any(|placement_row| {
            placement_row.facet == facet
                && placement_row.status == TensorPlacementStatus::ReservedExplicitOperation
        }));
    }

    for family in [
        TensorOperationFloorFamily::Reductions,
        TensorOperationFloorFamily::Rank2MatMul,
    ] {
        assert!(
            rank2_reduction_readiness_rows()
                .iter()
                .any(|readiness_row| {
                    readiness_row.family == family
                        && readiness_row.status
                            == Rank2ReductionReadinessStatus::HostProviderBlocked
                })
        );
    }
}

// ---------------------------------------------------------------------------
// ARC-1 (`air-reducta-cumulata`): ignored admit fixtures for the post-goal
// companion state. ARC-5 (`cumulata` companion) and ARC-6 (`reducta` companion,
// ordered pair — scan's adjoint first, reduce's adjoint consuming it)
// un-ignore them when the higher-order companion eligibility rows land.
// ---------------------------------------------------------------------------

#[test]
fn eligibility_ledger_covers_cumulata_scan_companion() {
    let rows = air_generated_differentiable_eligibility_rows();

    assert!(
        rows.iter()
            .any(|row| row.requirement.contains("cumulata") && row.requirement.contains("scan")),
        "expected a cumulata scan companion eligibility row; got {:?}",
        rows.iter().map(|row| row.subject).collect::<Vec<_>>()
    );
}

#[test]
fn eligibility_ledger_covers_reducta_companion_ordered_pair() {
    let rows = air_generated_differentiable_eligibility_rows();

    let subjects: Vec<&str> = rows.iter().map(|row| row.subject).collect();
    let cumulata = subjects
        .iter()
        .position(|subject| subject.contains("cumulata"))
        .expect("cumulata companion eligibility row");
    let reducta = subjects
        .iter()
        .position(|subject| subject.contains("reducta"))
        .expect("reducta companion eligibility row (ordered pair: scan adjoint first)");

    assert!(
        cumulata < reducta,
        "companion pair must be ordered: cumulata scan adjoint before reducta reduce adjoint"
    );
}

fn row_for_subject(subject: &str) -> &'static AirGeneratedDifferentiableEligibilityRow {
    air_generated_differentiable_eligibility_rows()
        .iter()
        .find(|row| row.subject == subject)
        .unwrap_or_else(|| panic!("missing generated differentiable eligibility row for {subject}"))
}
