//! Oracle case coverage, buffer shape consistency, and exact output/gradient matching.
//!
//! Contract: every same-shape elementwise derivative op has a consistent oracle case.

use crate::same_shape_derivative_oracle::{
    AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP, AIR_SAME_SHAPE_FINITE_DIFFERENCE_TOLERANCE,
    AirSameShapeDerivativeFailureKind, AirSameShapeDerivativeInput,
    AirSameShapeDerivativeNonClaimKind, AirSameShapeDerivativeOracleCase,
    AirSameShapeDerivativeOracleOp, AirSameShapeDerivativeReference, AirSameShapeSymbolicShape,
    air_same_shape_derivative_failure_rows, air_same_shape_derivative_non_claims,
    exact_input_gradient, exact_output, weighted_output_sum,
};
use crate::{air_same_shape_derivative_oracle_cases, air_same_shape_derivative_symbolic_cases};
use radix_air::{
    AirGeneratedDifferentiableEligibilityFacet, AirTensorOp,
    air_generated_differentiable_allowed_tensor_ops, air_generated_differentiable_eligibility_rows,
};

#[test]
fn same_shape_oracle_cases_cover_first_elementwise_family() {
    for op in [
        AirSameShapeDerivativeOracleOp::Add,
        AirSameShapeDerivativeOracleOp::Sub,
        AirSameShapeDerivativeOracleOp::Mul,
        AirSameShapeDerivativeOracleOp::Div,
        AirSameShapeDerivativeOracleOp::Neg,
    ] {
        assert!(
            air_same_shape_derivative_oracle_cases()
                .iter()
                .any(|case| case.op == op),
            "missing same-shape derivative oracle case for {}",
            op.label()
        );
        assert!(air_generated_differentiable_allowed_tensor_ops().contains(&op.tensor_op()));
    }

    assert!(
        air_same_shape_derivative_oracle_cases()
            .iter()
            .any(|case| matches!(case.op.tensor_op(), AirTensorOp::MatMul))
    );
}

#[test]
fn oracle_cases_have_consistent_same_shape_buffers() {
    for case in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        matches!(
            c.op,
            AirSameShapeDerivativeOracleOp::Add
                | AirSameShapeDerivativeOracleOp::Sub
                | AirSameShapeDerivativeOracleOp::Mul
                | AirSameShapeDerivativeOracleOp::Div
                | AirSameShapeDerivativeOracleOp::Neg
        )
    }) {
        let expected_len: usize = case.shape.iter().product();
        assert_eq!(case.lhs.len(), expected_len, "{} lhs length", case.name);
        assert_eq!(case.rhs.len(), expected_len, "{} rhs length", case.name);
        assert_eq!(
            case.upstream_grad.len(),
            expected_len,
            "{} upstream length",
            case.name
        );
        assert_eq!(
            case.expected_output.len(),
            expected_len,
            "{} output length",
            case.name
        );
        assert_eq!(
            case.expected_lhs_grad.len(),
            expected_len,
            "{} lhs gradient length",
            case.name
        );
        assert_eq!(
            case.expected_rhs_grad.len(),
            expected_len,
            "{} rhs gradient length",
            case.name
        );
    }
}

#[test]
fn exact_outputs_match_oracle_rows() {
    for case in air_same_shape_derivative_oracle_cases() {
        assert_eq!(
            exact_output(case),
            case.expected_output,
            "{} output",
            case.name
        );
    }
}

#[test]
fn exact_input_gradients_match_oracle_rows() {
    for case in air_same_shape_derivative_oracle_cases() {
        assert_eq!(
            exact_input_gradient(case, AirSameShapeDerivativeInput::Lhs),
            case.expected_lhs_grad,
            "{} lhs gradient",
            case.name
        );
        assert_eq!(
            exact_input_gradient(case, AirSameShapeDerivativeInput::Rhs),
            case.expected_rhs_grad,
            "{} rhs gradient",
            case.name
        );
    }
}

#[test]
fn weighted_matmul_output_uses_supplied_operands() {
    let case = air_same_shape_derivative_oracle_cases()
        .iter()
        .find(|case| case.op == AirSameShapeDerivativeOracleOp::MatMul)
        .expect("matmul oracle case");
    let baseline = weighted_output_sum(case, case.lhs, case.rhs);
    let mut lhs = case.lhs.to_vec();
    lhs[0] += 0.1;
    let changed = weighted_output_sum(case, &lhs, case.rhs);

    // The first lhs value contributes against the first rhs row; all upstream
    // weights are one in this case, so its directional derivative is 7 + 9.
    assert!((changed - baseline - 1.6).abs() < 1.0e-12);
}

#[test]
fn finite_difference_reference_matches_exact_gradients() {
    for case in air_same_shape_derivative_oracle_cases().iter().filter(|c| {
        !matches!(c.op, AirSameShapeDerivativeOracleOp::MatMul)
                // F-030: skip ReLU-at-zero cases where the subgradient
                // convention (0 at x=0) differs from the finite-difference
                // central average (0.5 at the kink).
                && !c.name.contains("relu_zero")
    }) {
        let tolerance = match case.reference {
            AirSameShapeDerivativeReference::FiniteDifferenceCheck => {
                AIR_SAME_SHAPE_FINITE_DIFFERENCE_TOLERANCE * 5.0
            }
            AirSameShapeDerivativeReference::ExactElementwise => {
                AIR_SAME_SHAPE_FINITE_DIFFERENCE_TOLERANCE
            }
        };
        for input in [
            AirSameShapeDerivativeInput::Lhs,
            AirSameShapeDerivativeInput::Rhs,
        ] {
            let expected = exact_input_gradient(case, input);
            for (index, expected_value) in expected.iter().copied().enumerate() {
                let observed = finite_difference(case, input, index);
                let delta = (observed - expected_value).abs();
                assert!(
                    delta <= tolerance,
                    "{} {}[{index}] finite difference {observed} != exact {expected_value} (delta {delta})",
                    case.name,
                    input.label()
                );
            }
        }
    }
}

#[test]
fn failure_rows_cover_required_rejection_cases() {
    for kind in [
        AirSameShapeDerivativeFailureKind::ShapeMismatch,
        AirSameShapeDerivativeFailureKind::MissingOracle,
        AirSameShapeDerivativeFailureKind::UnsupportedTensorOp,
        AirSameShapeDerivativeFailureKind::ImpureSource,
        AirSameShapeDerivativeFailureKind::TargetOrRuntimeLeakage,
    ] {
        let row = air_same_shape_derivative_failure_rows()
            .iter()
            .find(|row| row.kind == kind)
            .unwrap_or_else(|| {
                panic!(
                    "missing same-shape derivative failure row for {}",
                    kind.label()
                )
            });
        assert!(!row.requirement.is_empty());
        assert!(!row.evidence.is_empty());
    }
}

#[test]
fn oracle_packet_is_tied_to_eligibility_oracle_prerequisite() {
    assert!(
        air_generated_differentiable_eligibility_rows()
            .iter()
            .any(|row| {
                row.facet
                    == AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite
                    && row.subject == "independent_oracle_packet"
            })
    );
    assert!(
        air_same_shape_derivative_failure_rows()
            .iter()
            .any(
                |row| row.kind == AirSameShapeDerivativeFailureKind::MissingOracle
                    && row.evidence.contains("independent_oracle_packet")
            )
    );
}

#[test]
fn non_claims_exclude_transform_runtime_device_and_training_scope() {
    for claim in [
        AirSameShapeDerivativeNonClaimKind::AirTransformImplementation,
        AirSameShapeDerivativeNonClaimKind::BroadcastingOrDynamicShape,
        AirSameShapeDerivativeNonClaimKind::RuntimeAutograd,
        AirSameShapeDerivativeNonClaimKind::DeviceExecution,
        AirSameShapeDerivativeNonClaimKind::PytorchParity,
        AirSameShapeDerivativeNonClaimKind::TrainingLoop,
    ] {
        assert!(
            air_same_shape_derivative_non_claims()
                .iter()
                .any(|row| row.claim == claim),
            "missing same-shape derivative non-claim {}",
            claim.label()
        );
    }
}

// ── Symbolic shape family (unit-3C) ──────────────────────────────────

#[test]
fn symbolic_cases_declare_shape_descriptors_with_concrete_numeric_twins() {
    let cases = air_same_shape_derivative_symbolic_cases();
    assert!(!cases.is_empty(), "symbolic family must be non-empty");
    for case in cases {
        assert!(
            !case.name.is_empty(),
            "symbolic case name must be non-empty"
        );
        // Numeric evidence stays concrete: the twin is one of the existing
        // literal oracle cases (same op, same buffers).
        let twin = air_same_shape_derivative_oracle_cases()
            .iter()
            .find(|c| c.op == case.numeric_twin.op)
            .unwrap_or_else(|| panic!("{} twin has no concrete oracle case", case.name));
        assert_eq!(
            case.numeric_twin,
            *twin,
            "{} numeric twin must equal the concrete oracle case for {}",
            case.name,
            case.op().label()
        );
        // The shape descriptor's rank matches the twin's declared shape rank.
        assert_eq!(
            case.shape.rank(),
            case.numeric_twin.shape.len(),
            "{} descriptor rank vs twin shape rank",
            case.name
        );
        assert_eq!(
            case.reference(),
            twin.reference,
            "{} reference must match its numeric twin",
            case.name
        );
    }
}

#[test]
fn symbolic_elementwise_cases_cover_the_same_op_family() {
    let cases = air_same_shape_derivative_symbolic_cases();
    for op in [
        AirSameShapeDerivativeOracleOp::Add,
        AirSameShapeDerivativeOracleOp::Sub,
        AirSameShapeDerivativeOracleOp::Mul,
        AirSameShapeDerivativeOracleOp::Div,
        AirSameShapeDerivativeOracleOp::Neg,
        AirSameShapeDerivativeOracleOp::Exp,
        AirSameShapeDerivativeOracleOp::Log,
        AirSameShapeDerivativeOracleOp::Relu,
        AirSameShapeDerivativeOracleOp::Sqrt,
    ] {
        assert!(
            cases
                .iter()
                .any(|case| { case.op() == op && case.shape == AirSameShapeSymbolicShape::Rank2 }),
            "missing symbolic rank-2 oracle case for {}",
            op.label()
        );
    }
}

#[test]
fn symbolic_reduction_cases_declare_rank2_with_reduction_axes() {
    for op in [
        AirSameShapeDerivativeOracleOp::Sum,
        AirSameShapeDerivativeOracleOp::Mean,
    ] {
        let case = air_same_shape_derivative_symbolic_cases()
            .iter()
            .find(|case| case.op() == op)
            .unwrap_or_else(|| panic!("missing symbolic reduction case for {op:?}"));
        assert_eq!(case.shape, AirSameShapeSymbolicShape::Rank2);
        assert!(
            case.numeric_twin.reduction_axes.is_some(),
            "{} reduction twin must carry reduction axes",
            case.name
        );
    }
}

fn finite_difference(
    case: &AirSameShapeDerivativeOracleCase,
    input: AirSameShapeDerivativeInput,
    index: usize,
) -> f64 {
    let mut lhs_plus = case.lhs.to_vec();
    let mut lhs_minus = case.lhs.to_vec();
    let mut rhs_plus = case.rhs.to_vec();
    let mut rhs_minus = case.rhs.to_vec();

    match input {
        AirSameShapeDerivativeInput::Lhs => {
            lhs_plus[index] += AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP;
            lhs_minus[index] -= AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP;
        }
        AirSameShapeDerivativeInput::Rhs => {
            rhs_plus[index] += AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP;
            rhs_minus[index] -= AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP;
        }
    }

    let plus = weighted_output_sum(case, &lhs_plus, &rhs_plus);
    let minus = weighted_output_sum(case, &lhs_minus, &rhs_minus);
    (plus - minus) / (2.0 * AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP)
}
