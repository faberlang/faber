//! Compiler-owned admission gate for generated-gradient evidence.
//!
//! This module composes existing AIR proof packets into the smallest
//! gradient-check boundary Radix can claim today. It admits only the
//! same-shape elementwise generated backward family and remains a compiler
//! proof: no backend emission, runtime execution, device movement, `PyTorch`
//! parity, session, optimizer, or training claim is made here.

use crate::{
    AirMirBackwardResultAbiKind, AirMirBackwardResultContractProof, AirToMirBackwardValidationProof,
};
use radix_air::{
    AirCompanionRelation, AirFunction, AirGeneratedDifferentiableEligibilityFacet,
    AirGeneratedDifferentiableEligibilityRow, AirGeneratedDifferentiableEligibilityStatus,
    AirTensorOp, AirValueId, air_generated_differentiable_eligibility_rows,
};
use radix_hir::DefId;

#[derive(Debug, Clone, PartialEq)]
pub struct AirSameShapeTransformProof {
    pub relation: AirCompanionRelation,
    pub oracle_case: &'static str,
    pub function: AirFunction,
    pub output_value: AirValueId,
    pub lhs_gradient_value: AirValueId,
    pub rhs_gradient_value: AirValueId,
    pub result_value: AirValueId,
    pub expected_output: Vec<f64>,
    pub expected_lhs_gradient: Vec<f64>,
    pub expected_rhs_gradient: Vec<f64>,
}

// Production registry for same-shape derivative oracle cases.
//
// The admission gate consumes only the named case facts and accessors.
// Numeric helpers and failure/non-claim evidence remain in the test-only
// oracle module.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeDerivativeOracleOp {
    Add,
    Sub,
    Mul,
    Div,
    Neg,
    Exp,
    Log,
    Relu,
    Sqrt,
    Sum,
    Mean,
    MatMul,
    Transpose,
    Reshape,
}

impl AirSameShapeDerivativeOracleOp {
    #[must_use]
    pub fn tensor_op(self) -> AirTensorOp {
        match self {
            Self::Add => AirTensorOp::Add,
            Self::Sub => AirTensorOp::Sub,
            Self::Mul => AirTensorOp::Mul,
            Self::Div => AirTensorOp::Div,
            Self::Neg => AirTensorOp::Neg,
            Self::Exp => AirTensorOp::Exp,
            Self::Log => AirTensorOp::Log,
            Self::Relu => AirTensorOp::Relu,
            Self::Sqrt => AirTensorOp::Sqrt,
            Self::Sum => AirTensorOp::Sum,
            Self::Mean => AirTensorOp::Mean,
            Self::MatMul => AirTensorOp::MatMul,
            Self::Transpose => AirTensorOp::Transpose,
            Self::Reshape => AirTensorOp::Reshape,
        }
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Add => "addita",
            Self::Sub => "subtracta",
            Self::Mul => "multiplicata",
            Self::Div => "divisa",
            Self::Neg => "nega",
            Self::Exp => "exp",
            Self::Log => "ln",
            Self::Relu => "relu",
            Self::Sqrt => "sqrt",
            Self::Sum => "summa",
            Self::Mean => "mean",
            Self::MatMul => "matmul",
            Self::Transpose => "transpose",
            Self::Reshape => "reshape",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirSameShapeDerivativeOracleCase {
    pub name: &'static str,
    pub op: AirSameShapeDerivativeOracleOp,
    pub shape: &'static [usize],
    /// For reduction ops: the axes being reduced over.  `None` for
    /// same-shape elementwise cases.
    pub reduction_axes: Option<&'static [usize]>,
    /// For shaper ops: the output shape when different from the input shape.
    /// `None` for same-shape elementwise, reductions, and matmul.
    pub output_shape: Option<&'static [usize]>,
    pub lhs: &'static [f64],
    pub rhs: &'static [f64],
    pub upstream_grad: &'static [f64],
    pub expected_output: &'static [f64],
    pub expected_lhs_grad: &'static [f64],
    pub expected_rhs_grad: &'static [f64],
    pub reference: AirSameShapeDerivativeReference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeDerivativeReference {
    ExactElementwise,
    FiniteDifferenceCheck,
}

impl AirSameShapeDerivativeReference {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ExactElementwise => "exact elementwise",
            Self::FiniteDifferenceCheck => "finite-difference check",
        }
    }
}

/// Symbolic shape descriptor for the proof-suite's shape equations.
///
/// Describes the `IndexExpr` term structure of a companion type without
/// naming concrete extents: the proof modules instantiate it against a
/// `TypeTable` and verify the relation's boundary types carry the described
/// `Param` dims. Numeric oracle evidence stays concrete (independent exact/FD
/// buffers) — only the shape *equations* generalize (unit-3C).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeSymbolicShape {
    /// Whole-shape param: `tensor<f32, N>` (one `IndexExpr::Param` shape id).
    Whole,
    /// Rank-1 param tuple: `tensor<f32, [N]>`.
    Rank1,
    /// Rank-2 param tuple of two distinct params: `tensor<f32, [R, C]>`.
    Rank2,
}

impl AirSameShapeSymbolicShape {
    #[must_use]
    pub fn rank(self) -> usize {
        match self {
            Self::Whole | Self::Rank1 => 1,
            Self::Rank2 => 2,
        }
    }

    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Whole => "whole-shape param",
            Self::Rank1 => "rank-1 param tuple",
            Self::Rank2 => "rank-2 param tuple",
        }
    }
}

pub const AIR_SAME_SHAPE_DERIVATIVE_ORACLE_PACKET: &str = "air-same-shape-derivative-oracle";
pub const AIR_SAME_SHAPE_SYMBOLIC_ELEMENTWISE_CASE_FAMILY: &str = "symbolic_shape_elementwise";
pub const AIR_SAME_SHAPE_SYMBOLIC_REDUCTION_CASE_FAMILY: &str = "symbolic_reduction";

/// A symbolic-shape oracle case.
///
/// Carries the symbolic shape descriptor (the shape *equation*) plus a
/// concrete numeric twin — the same independent exact/FD buffers the concrete
/// family uses. The proof suite consumes the twin for oracle expectations and
/// the descriptor for the shape equation; neither side is weakened.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AirSameShapeDerivativeSymbolicCase {
    pub name: &'static str,
    pub shape: AirSameShapeSymbolicShape,
    pub numeric_twin: AirSameShapeDerivativeOracleCase,
}

impl AirSameShapeDerivativeSymbolicCase {
    #[must_use]
    pub fn op(self) -> AirSameShapeDerivativeOracleOp {
        self.numeric_twin.op
    }

    #[must_use]
    pub fn reference(self) -> AirSameShapeDerivativeReference {
        self.numeric_twin.reference
    }
}

const SHAPE_2X2: &[usize] = &[2, 2];
const ADD_LHS: &[f64] = &[1.0, -2.0, 3.5, 0.25];
const ADD_RHS: &[f64] = &[0.5, 4.0, -1.5, 2.75];
const ADD_UPSTREAM: &[f64] = &[1.0, 0.5, -2.0, 3.0];
const ADD_OUTPUT: &[f64] = &[1.5, 2.0, 2.0, 3.0];
const ADD_LHS_GRAD: &[f64] = &[1.0, 0.5, -2.0, 3.0];
const ADD_RHS_GRAD: &[f64] = &[1.0, 0.5, -2.0, 3.0];

const SUB_LHS: &[f64] = &[1.0, -2.0, 3.5, 0.25];
const SUB_RHS: &[f64] = &[0.5, 4.0, -1.5, 2.75];
const SUB_UPSTREAM: &[f64] = &[1.0, 0.5, -2.0, 3.0];
const SUB_OUTPUT: &[f64] = &[0.5, -6.0, 5.0, -2.5];
const SUB_LHS_GRAD: &[f64] = &[1.0, 0.5, -2.0, 3.0];
const SUB_RHS_GRAD: &[f64] = &[-1.0, -0.5, 2.0, -3.0];

const MUL_LHS: &[f64] = &[1.0, -2.0, 3.5, 0.25];
const MUL_RHS: &[f64] = &[0.5, 4.0, -1.5, 2.75];
const MUL_UPSTREAM: &[f64] = &[1.0, 0.5, -2.0, 3.0];
const MUL_OUTPUT: &[f64] = &[0.5, -8.0, -5.25, 0.6875];
const MUL_LHS_GRAD: &[f64] = &[0.5, 2.0, 3.0, 8.25];
const MUL_RHS_GRAD: &[f64] = &[1.0, -1.0, -7.0, 0.75];

const DIV_LHS: &[f64] = &[1.0, -2.0, 3.5, 0.25];
const DIV_RHS: &[f64] = &[0.5, 4.0, -1.5, 2.75];
const DIV_UPSTREAM: &[f64] = &[1.0, 0.5, -2.0, 3.0];
const DIV_OUTPUT: &[f64] = &[
    2.0,
    -0.5,
    -2.333_333_333_333_333_5,
    0.090_909_090_909_090_91,
];
const DIV_LHS_GRAD: &[f64] = &[2.0, 0.125, 1.333_333_333_333_333_3, 1.090_909_090_909_090_8];
const DIV_RHS_GRAD: &[f64] = &[
    -4.0,
    0.0625,
    3.111_111_111_111_111,
    -0.099_173_553_719_008_27,
];

const NEG_LHS: &[f64] = &[1.0, -2.0, 3.5, 0.25];
const NEG_RHS: &[f64] = &[0.0, 0.0, 0.0, 0.0];
const NEG_UPSTREAM: &[f64] = &[1.0, 0.5, -2.0, 3.0];
const NEG_OUTPUT: &[f64] = &[-1.0, 2.0, -3.5, -0.25];
const NEG_LHS_GRAD: &[f64] = &[-1.0, -0.5, 2.0, -3.0];
const NEG_RHS_GRAD: &[f64] = &[0.0, 0.0, 0.0, 0.0];

const EXP_LHS: &[f64] = &[-1.0, 0.0, 1.0, 2.0];
const EXP_RHS: &[f64] = &[0.0, 0.0, 0.0, 0.0];
const EXP_UPSTREAM: &[f64] = &[1.0, 1.0, 1.0, 1.0];
// e^-1, e^0, e^1, e^2 — bit-identical to `f64::exp` results used by exact_output.
const EXP_OUTPUT: &[f64] = &[
    0.367_879_441_171_442_33,
    1.0,
    std::f64::consts::E,
    7.389_056_098_930_65,
];
const EXP_LHS_GRAD: &[f64] = &[
    0.367_879_441_171_442_33,
    1.0,
    std::f64::consts::E,
    7.389_056_098_930_65,
];
const EXP_RHS_GRAD: &[f64] = &[0.0, 0.0, 0.0, 0.0];

const LOG_LHS: &[f64] = &[0.25, 1.0, 4.0, 16.0];
const LOG_RHS: &[f64] = &[0.0, 0.0, 0.0, 0.0];
const LOG_UPSTREAM: &[f64] = &[1.0, 1.0, 1.0, 1.0];
const LOG_OUTPUT: &[f64] = &[
    -1.386_294_361_119_890_6,
    0.0,
    1.386_294_361_119_890_6,
    2.772_588_722_239_781,
];
const LOG_LHS_GRAD: &[f64] = &[4.0, 1.0, 0.25, 0.0625];
const LOG_RHS_GRAD: &[f64] = &[0.0, 0.0, 0.0, 0.0];

const RELU_LHS: &[f64] = &[1.0, -2.0, 3.0, -0.5];
const RELU_RHS: &[f64] = &[0.0, 0.0, 0.0, 0.0];
const RELU_UPSTREAM: &[f64] = &[1.0, 1.0, 1.0, 1.0];
const RELU_OUTPUT: &[f64] = &[1.0, 0.0, 3.0, 0.0];
const RELU_LHS_GRAD: &[f64] = &[1.0, 0.0, 1.0, 0.0];
const RELU_RHS_GRAD: &[f64] = &[0.0, 0.0, 0.0, 0.0];

// ReLU with zero input — exercises the subgradient convention (0 at x=0).
// Before F-030 the VJP Div(replayed_output, arg) produced NaN at x=0.
const RELU_ZERO_LHS: &[f64] = &[1.0, 0.0, -1.0, 0.0, 2.0, -3.0, 0.0];
const RELU_ZERO_RHS: &[f64] = &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const RELU_ZERO_UPSTREAM: &[f64] = &[1.0, 1.0, 1.0, 2.0, 0.5, 1.0, 3.0];
const RELU_ZERO_OUTPUT: &[f64] = &[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0];
// Subgradient at x=0 is 0: upstream * 0 = 0.
const RELU_ZERO_LHS_GRAD: &[f64] = &[1.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0];
const RELU_ZERO_RHS_GRAD: &[f64] = &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

const SQRT_LHS: &[f64] = &[1.0, 4.0, 0.25, 9.0];
const SQRT_RHS: &[f64] = &[0.0, 0.0, 0.0, 0.0];
const SQRT_UPSTREAM: &[f64] = &[1.0, 1.0, 1.0, 1.0];
const SQRT_OUTPUT: &[f64] = &[1.0, 2.0, 0.5, 3.0];
const SQRT_LHS_GRAD: &[f64] = &[0.5, 0.25, 1.0, 1.0 / 6.0];
const SQRT_RHS_GRAD: &[f64] = &[0.0, 0.0, 0.0, 0.0];

const REDUCTION_AXES_ALL: &[usize] = &[0, 1];

const SUM_LHS: &[f64] = &[1.0, -2.0, 3.5, 0.25];
const SUM_UPSTREAM: &[f64] = &[1.0];
const SUM_OUTPUT: &[f64] = &[2.75];
const SUM_LHS_GRAD: &[f64] = &[1.0, 1.0, 1.0, 1.0];

const MEAN_LHS: &[f64] = &[1.0, -2.0, 3.5, 0.25];
const MEAN_UPSTREAM: &[f64] = &[1.0];
const MEAN_OUTPUT: &[f64] = &[0.6875];
const MEAN_LHS_GRAD: &[f64] = &[0.25, 0.25, 0.25, 0.25];

// matmul_2x3_x_3x2: A(2×3) @ B(3×2) = C(2×2), upstream(2×2)
// lhs_grad = upstream @ B^T (2×3), rhs_grad = A^T @ upstream (3×2)
// Column-major layout.
const MATMUL_LHS_2X3: &[f64] = &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
const MATMUL_RHS_3X2: &[f64] = &[7.0, 9.0, 11.0, 8.0, 10.0, 12.0];
const MATMUL_UPSTREAM: &[f64] = &[1.0, 1.0, 1.0, 1.0];
const MATMUL_OUTPUT: &[f64] = &[58.0, 139.0, 64.0, 154.0];
const MATMUL_LHS_GRAD: &[f64] = &[15.0, 15.0, 19.0, 19.0, 23.0, 23.0];
const MATMUL_RHS_GRAD: &[f64] = &[5.0, 7.0, 9.0, 5.0, 7.0, 9.0];

// transpose_2x3_to_3x2: lhs(2×3), upstream(3×2)
// lhs_grad = transpose(upstream): upstream[3,2] → reshape[2,3]
// Row-major layout.
const TRANSPOSE_LHS: &[f64] = &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const TRANSPOSE_UPSTREAM: &[f64] = &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const TRANSPOSE_OUTPUT: &[f64] = &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0];
const TRANSPOSE_LHS_GRAD: &[f64] = &[1.0, 3.0, 5.0, 2.0, 4.0, 6.0];

// forma_2x3_to_3x2: lhs(2×3), reshape to (3×2), upstream(3×2)
// lhs_grad = reshape(upstream, [2,3]) — identity in flat row-major layout.
const FORMA_LHS: &[f64] = &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const FORMA_UPSTREAM: &[f64] = &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0];
const FORMA_OUTPUT: &[f64] = &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
const FORMA_LHS_GRAD: &[f64] = &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0];

pub const AIR_SAME_SHAPE_DERIVATIVE_ORACLE_CASES: &[AirSameShapeDerivativeOracleCase] = &[
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_addita_2x2",
        op: AirSameShapeDerivativeOracleOp::Add,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: ADD_LHS,
        rhs: ADD_RHS,
        upstream_grad: ADD_UPSTREAM,
        expected_output: ADD_OUTPUT,
        expected_lhs_grad: ADD_LHS_GRAD,
        expected_rhs_grad: ADD_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::ExactElementwise,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_subtrahe_2x2",
        op: AirSameShapeDerivativeOracleOp::Sub,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: SUB_LHS,
        rhs: SUB_RHS,
        upstream_grad: SUB_UPSTREAM,
        expected_output: SUB_OUTPUT,
        expected_lhs_grad: SUB_LHS_GRAD,
        expected_rhs_grad: SUB_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::ExactElementwise,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_multiplica_2x2",
        op: AirSameShapeDerivativeOracleOp::Mul,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: MUL_LHS,
        rhs: MUL_RHS,
        upstream_grad: MUL_UPSTREAM,
        expected_output: MUL_OUTPUT,
        expected_lhs_grad: MUL_LHS_GRAD,
        expected_rhs_grad: MUL_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_divisio_2x2",
        op: AirSameShapeDerivativeOracleOp::Div,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: DIV_LHS,
        rhs: DIV_RHS,
        upstream_grad: DIV_UPSTREAM,
        expected_output: DIV_OUTPUT,
        expected_lhs_grad: DIV_LHS_GRAD,
        expected_rhs_grad: DIV_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_nega_2x2",
        op: AirSameShapeDerivativeOracleOp::Neg,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: NEG_LHS,
        rhs: NEG_RHS,
        upstream_grad: NEG_UPSTREAM,
        expected_output: NEG_OUTPUT,
        expected_lhs_grad: NEG_LHS_GRAD,
        expected_rhs_grad: NEG_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_exp_2x2",
        op: AirSameShapeDerivativeOracleOp::Exp,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: EXP_LHS,
        rhs: EXP_RHS,
        upstream_grad: EXP_UPSTREAM,
        expected_output: EXP_OUTPUT,
        expected_lhs_grad: EXP_LHS_GRAD,
        expected_rhs_grad: EXP_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_ln_2x2",
        op: AirSameShapeDerivativeOracleOp::Log,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: LOG_LHS,
        rhs: LOG_RHS,
        upstream_grad: LOG_UPSTREAM,
        expected_output: LOG_OUTPUT,
        expected_lhs_grad: LOG_LHS_GRAD,
        expected_rhs_grad: LOG_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_activatio_relu_2x2",
        op: AirSameShapeDerivativeOracleOp::Relu,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: RELU_LHS,
        rhs: RELU_RHS,
        upstream_grad: RELU_UPSTREAM,
        expected_output: RELU_OUTPUT,
        expected_lhs_grad: RELU_LHS_GRAD,
        expected_rhs_grad: RELU_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_activatio_relu_zero",
        op: AirSameShapeDerivativeOracleOp::Relu,
        shape: &[7],
        reduction_axes: None,
        output_shape: None,
        lhs: RELU_ZERO_LHS,
        rhs: RELU_ZERO_RHS,
        upstream_grad: RELU_ZERO_UPSTREAM,
        expected_output: RELU_ZERO_OUTPUT,
        expected_lhs_grad: RELU_ZERO_LHS_GRAD,
        expected_rhs_grad: RELU_ZERO_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "same_shape_sqrt_2x2",
        op: AirSameShapeDerivativeOracleOp::Sqrt,
        shape: SHAPE_2X2,
        reduction_axes: None,
        output_shape: None,
        lhs: SQRT_LHS,
        rhs: SQRT_RHS,
        upstream_grad: SQRT_UPSTREAM,
        expected_output: SQRT_OUTPUT,
        expected_lhs_grad: SQRT_LHS_GRAD,
        expected_rhs_grad: SQRT_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "reduction_summa_2x2",
        op: AirSameShapeDerivativeOracleOp::Sum,
        shape: SHAPE_2X2,
        reduction_axes: Some(REDUCTION_AXES_ALL),
        output_shape: None,
        lhs: SUM_LHS,
        rhs: &[],
        upstream_grad: SUM_UPSTREAM,
        expected_output: SUM_OUTPUT,
        expected_lhs_grad: SUM_LHS_GRAD,
        expected_rhs_grad: &[],
        reference: AirSameShapeDerivativeReference::ExactElementwise,
    },
    AirSameShapeDerivativeOracleCase {
        name: "reduction_media_2x2",
        op: AirSameShapeDerivativeOracleOp::Mean,
        shape: SHAPE_2X2,
        reduction_axes: Some(REDUCTION_AXES_ALL),
        output_shape: None,
        lhs: MEAN_LHS,
        rhs: &[],
        upstream_grad: MEAN_UPSTREAM,
        expected_output: MEAN_OUTPUT,
        expected_lhs_grad: MEAN_LHS_GRAD,
        expected_rhs_grad: &[],
        reference: AirSameShapeDerivativeReference::ExactElementwise,
    },
    AirSameShapeDerivativeOracleCase {
        name: "matmul_2x3_x_3x2",
        op: AirSameShapeDerivativeOracleOp::MatMul,
        shape: &[2, 3],
        reduction_axes: None,
        output_shape: None,
        lhs: MATMUL_LHS_2X3,
        rhs: MATMUL_RHS_3X2,
        upstream_grad: MATMUL_UPSTREAM,
        expected_output: MATMUL_OUTPUT,
        expected_lhs_grad: MATMUL_LHS_GRAD,
        expected_rhs_grad: MATMUL_RHS_GRAD,
        reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
    },
    AirSameShapeDerivativeOracleCase {
        name: "transpose_2x3_to_3x2",
        op: AirSameShapeDerivativeOracleOp::Transpose,
        shape: &[2, 3],
        reduction_axes: None,
        output_shape: Some(&[3, 2]),
        lhs: TRANSPOSE_LHS,
        rhs: &[],
        upstream_grad: TRANSPOSE_UPSTREAM,
        expected_output: TRANSPOSE_OUTPUT,
        expected_lhs_grad: TRANSPOSE_LHS_GRAD,
        expected_rhs_grad: &[],
        reference: AirSameShapeDerivativeReference::ExactElementwise,
    },
    AirSameShapeDerivativeOracleCase {
        name: "forma_2x3_to_3x2",
        op: AirSameShapeDerivativeOracleOp::Reshape,
        shape: &[2, 3],
        reduction_axes: None,
        output_shape: Some(&[3, 2]),
        lhs: FORMA_LHS,
        rhs: &[],
        upstream_grad: FORMA_UPSTREAM,
        expected_output: FORMA_OUTPUT,
        expected_lhs_grad: FORMA_LHS_GRAD,
        expected_rhs_grad: &[],
        reference: AirSameShapeDerivativeReference::ExactElementwise,
    },
];

pub const AIR_SAME_SHAPE_DERIVATIVE_SYMBOLIC_CASES: &[AirSameShapeDerivativeSymbolicCase] = &[
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_addita_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_addita_2x2",
            op: AirSameShapeDerivativeOracleOp::Add,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: ADD_LHS,
            rhs: ADD_RHS,
            upstream_grad: ADD_UPSTREAM,
            expected_output: ADD_OUTPUT,
            expected_lhs_grad: ADD_LHS_GRAD,
            expected_rhs_grad: ADD_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::ExactElementwise,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_subtrahe_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_subtrahe_2x2",
            op: AirSameShapeDerivativeOracleOp::Sub,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: SUB_LHS,
            rhs: SUB_RHS,
            upstream_grad: SUB_UPSTREAM,
            expected_output: SUB_OUTPUT,
            expected_lhs_grad: SUB_LHS_GRAD,
            expected_rhs_grad: SUB_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::ExactElementwise,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_multiplica_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_multiplica_2x2",
            op: AirSameShapeDerivativeOracleOp::Mul,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: MUL_LHS,
            rhs: MUL_RHS,
            upstream_grad: MUL_UPSTREAM,
            expected_output: MUL_OUTPUT,
            expected_lhs_grad: MUL_LHS_GRAD,
            expected_rhs_grad: MUL_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_divisio_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_divisio_2x2",
            op: AirSameShapeDerivativeOracleOp::Div,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: DIV_LHS,
            rhs: DIV_RHS,
            upstream_grad: DIV_UPSTREAM,
            expected_output: DIV_OUTPUT,
            expected_lhs_grad: DIV_LHS_GRAD,
            expected_rhs_grad: DIV_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_nega_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_nega_2x2",
            op: AirSameShapeDerivativeOracleOp::Neg,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: NEG_LHS,
            rhs: NEG_RHS,
            upstream_grad: NEG_UPSTREAM,
            expected_output: NEG_OUTPUT,
            expected_lhs_grad: NEG_LHS_GRAD,
            expected_rhs_grad: NEG_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_exp_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_exp_2x2",
            op: AirSameShapeDerivativeOracleOp::Exp,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: EXP_LHS,
            rhs: EXP_RHS,
            upstream_grad: EXP_UPSTREAM,
            expected_output: EXP_OUTPUT,
            expected_lhs_grad: EXP_LHS_GRAD,
            expected_rhs_grad: EXP_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_ln_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_ln_2x2",
            op: AirSameShapeDerivativeOracleOp::Log,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: LOG_LHS,
            rhs: LOG_RHS,
            upstream_grad: LOG_UPSTREAM,
            expected_output: LOG_OUTPUT,
            expected_lhs_grad: LOG_LHS_GRAD,
            expected_rhs_grad: LOG_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_activatio_relu_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_activatio_relu_2x2",
            op: AirSameShapeDerivativeOracleOp::Relu,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: RELU_LHS,
            rhs: RELU_RHS,
            upstream_grad: RELU_UPSTREAM,
            expected_output: RELU_OUTPUT,
            expected_lhs_grad: RELU_LHS_GRAD,
            expected_rhs_grad: RELU_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_same_shape_sqrt_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "same_shape_sqrt_2x2",
            op: AirSameShapeDerivativeOracleOp::Sqrt,
            shape: SHAPE_2X2,
            reduction_axes: None,
            output_shape: None,
            lhs: SQRT_LHS,
            rhs: SQRT_RHS,
            upstream_grad: SQRT_UPSTREAM,
            expected_output: SQRT_OUTPUT,
            expected_lhs_grad: SQRT_LHS_GRAD,
            expected_rhs_grad: SQRT_RHS_GRAD,
            reference: AirSameShapeDerivativeReference::FiniteDifferenceCheck,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_reduction_summa_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "reduction_summa_2x2",
            op: AirSameShapeDerivativeOracleOp::Sum,
            shape: SHAPE_2X2,
            reduction_axes: Some(REDUCTION_AXES_ALL),
            output_shape: None,
            lhs: SUM_LHS,
            rhs: &[],
            upstream_grad: SUM_UPSTREAM,
            expected_output: SUM_OUTPUT,
            expected_lhs_grad: SUM_LHS_GRAD,
            expected_rhs_grad: &[],
            reference: AirSameShapeDerivativeReference::ExactElementwise,
        },
    },
    AirSameShapeDerivativeSymbolicCase {
        name: "symbolic_reduction_media_rc",
        shape: AirSameShapeSymbolicShape::Rank2,
        numeric_twin: AirSameShapeDerivativeOracleCase {
            name: "reduction_media_2x2",
            op: AirSameShapeDerivativeOracleOp::Mean,
            shape: SHAPE_2X2,
            reduction_axes: Some(REDUCTION_AXES_ALL),
            output_shape: None,
            lhs: MEAN_LHS,
            rhs: &[],
            upstream_grad: MEAN_UPSTREAM,
            expected_output: MEAN_OUTPUT,
            expected_lhs_grad: MEAN_LHS_GRAD,
            expected_rhs_grad: &[],
            reference: AirSameShapeDerivativeReference::ExactElementwise,
        },
    },
];

#[must_use]
pub fn air_same_shape_derivative_oracle_cases() -> &'static [AirSameShapeDerivativeOracleCase] {
    AIR_SAME_SHAPE_DERIVATIVE_ORACLE_CASES
}

#[must_use]
pub fn air_same_shape_derivative_symbolic_cases() -> &'static [AirSameShapeDerivativeSymbolicCase] {
    AIR_SAME_SHAPE_DERIVATIVE_SYMBOLIC_CASES
}

pub const AIR_GRADIENT_CHECK_ADMISSION_BOUNDARY: &str = "same-shape-elementwise-gradient-check-v0";
pub const AIR_GRADIENT_CHECK_REDUCTION_ADMISSION_BOUNDARY: &str = "reduction-gradient-check-v0";
pub const AIR_GRADIENT_CHECK_MATMUL_ADMISSION_BOUNDARY: &str = "matmul-gradient-check-v0";
pub const AIR_GRADIENT_CHECK_REVERSE_AD_ADMISSION_BOUNDARY: &str = "reverse-ad-gradient-check-v0";
pub const AIR_GRADIENT_CHECK_SYMBOLIC_ADMISSION_BOUNDARY: &str = "symbolic-gradient-check-v0";
pub const AIR_GRADIENT_CHECK_ORACLE_PACKET: &str = "air-same-shape-derivative-oracle";
pub const AIR_GRADIENT_CHECK_ORACLE_CASE_FAMILY: &str = "same_shape_elementwise";
pub const AIR_GRADIENT_CHECK_REDUCTION_ORACLE_CASE_FAMILY: &str = "reduction";
pub const AIR_GRADIENT_CHECK_MATMUL_ORACLE_CASE_FAMILY: &str = "matmul";
pub const AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY: &str = "reverse_ad";
pub const AIR_GRADIENT_CHECK_SYMBOLIC_ELEMENTWISE_ORACLE_CASE_FAMILY: &str =
    "symbolic_shape_elementwise";
pub const AIR_GRADIENT_CHECK_SYMBOLIC_REDUCTION_ORACLE_CASE_FAMILY: &str = "symbolic_reduction";

#[derive(Debug, Clone, Copy)]
pub struct AirGradientCheckAdmissionInputs<'a> {
    pub generated_differentiable_eligibility: Option<&'a AirGradientCheckEligibilityWitness>,
    pub transform: Option<&'a AirSameShapeTransformProof>,
    pub mir_validation: Option<&'a AirToMirBackwardValidationProof>,
    pub result_contract: Option<&'a AirMirBackwardResultContractProof>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirGradientCheckEligibilityWitness {
    required: usize,
    fail_closed: usize,
    non_claim: usize,
}

impl AirGradientCheckEligibilityWitness {
    fn satisfies_contract(self) -> bool {
        self.required == AIR_GRADIENT_CHECK_REQUIRED_ELIGIBILITY_SUBJECTS.len()
            && self.fail_closed == AIR_GRADIENT_CHECK_FAIL_CLOSED_ELIGIBILITY_SUBJECTS.len()
            && self.non_claim == AIR_GRADIENT_CHECK_NON_CLAIM_ELIGIBILITY_SUBJECTS.len()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirGradientCheckAdmissionProof {
    pub boundary: &'static str,
    pub primal: DefId,
    pub companion: DefId,
    pub selected_input_count: usize,
    pub selected_output_count: usize,
    pub oracle_packet: &'static str,
    pub oracle_case_family: &'static str,
    pub oracle_case: &'static str,
    pub result_abi: AirMirBackwardResultAbiKind,
    pub tuple_field_count: usize,
    pub mir_statement_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirGradientCheckAdmissionFailureKind {
    MissingEligibilityEvidence,
    MissingTransformProof,
    MissingAirToMirValidationProof,
    MissingResultContractProof,
    InvalidCompanionRelation,
    MissingIndependentOracle,
    RelationProvenanceMismatch,
    ResultContractMismatch,
}

impl AirGradientCheckAdmissionFailureKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::MissingEligibilityEvidence => "missing eligibility evidence",
            Self::MissingTransformProof => "missing transform proof",
            Self::MissingAirToMirValidationProof => "missing AIR-to-MIR validation proof",
            Self::MissingResultContractProof => "missing result-contract proof",
            Self::InvalidCompanionRelation => "invalid companion relation",
            Self::MissingIndependentOracle => "missing independent oracle",
            Self::RelationProvenanceMismatch => "relation provenance mismatch",
            Self::ResultContractMismatch => "result contract mismatch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirGradientCheckAdmissionFailureRow {
    pub kind: AirGradientCheckAdmissionFailureKind,
    pub requirement: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirGradientCheckAdmissionNonClaimKind {
    BroadAutodiffTransform,
    SourcePipelineIntegration,
    BackendEmission,
    RuntimeAutograd,
    DeviceExecution,
    PytorchParity,
    TrainingLoop,
}

impl AirGradientCheckAdmissionNonClaimKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::BroadAutodiffTransform => "broad autodiff transform",
            Self::SourcePipelineIntegration => "source pipeline integration",
            Self::BackendEmission => "backend emission",
            Self::RuntimeAutograd => "runtime autograd",
            Self::DeviceExecution => "device execution",
            Self::PytorchParity => "PyTorch parity",
            Self::TrainingLoop => "training loop",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirGradientCheckAdmissionNonClaim {
    pub claim: AirGradientCheckAdmissionNonClaimKind,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirGradientCheckAdmissionError {
    pub kind: AirGradientCheckAdmissionFailureKind,
    pub detail: String,
}

pub const AIR_GRADIENT_CHECK_ADMISSION_FAILURE_ROWS: &[AirGradientCheckAdmissionFailureRow] = &[
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
        requirement: "A generated-gradient admission row must start from the generated differentiable eligibility gate, not from a backend/runtime result.",
        evidence: "crates/radix/src/air/generated_differentiable_eligibility.rs::AIR_GENERATED_DIFFERENTIABLE_ELIGIBILITY_ROWS",
    },
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::MissingTransformProof,
        requirement: "The gate consumes a same-shape transform proof for a generated companion body.",
        evidence: "crates/radix/src/air/same_shape_transform_proof.rs::AirSameShapeTransformProof",
    },
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::MissingAirToMirValidationProof,
        requirement: "The generated companion must re-lower through AIR-to-MIR and pass MIR structural validation.",
        evidence: "crates/radix/src/air/air_to_mir_backward_proof.rs::AirToMirBackwardValidationProof",
    },
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::MissingResultContractProof,
        requirement: "The lowered generated backward MIR must expose the ordered-gradient-tuple-v0 result contract.",
        evidence: "crates/radix/src/air/mir_backward_result_contract.rs::AirMirBackwardResultContractProof",
    },
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::InvalidCompanionRelation,
        requirement: "The primal and companion DefIds must be distinct and the relation must select exactly two inputs and one output for the first same-shape family.",
        evidence: "crates/radix/src/air/companion_relation.rs::validate_companion_relation",
    },
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::MissingIndependentOracle,
        requirement: "The admitted case must name an independent oracle case owned by the AIR same-shape derivative packet.",
        evidence: "crates/radix/src/air/same_shape_derivative_oracle.rs::AIR_SAME_SHAPE_DERIVATIVE_ORACLE_CASES",
    },
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::RelationProvenanceMismatch,
        requirement: "Transform, AIR-to-MIR validation, and result contract evidence must bind the same companion relation and oracle case.",
        evidence: "design topic: air-gradient-check-admission::Relation And Provenance Checks",
    },
    AirGradientCheckAdmissionFailureRow {
        kind: AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
        requirement: "The admitted generated-gradient evidence must return exactly the two selected input gradients in ordered-gradient-tuple-v0 order.",
        evidence: "design topic: mir-generated-backward-result-contract::Result ABI Boundary",
    },
];

pub(crate) const AIR_GRADIENT_CHECK_REQUIRED_ELIGIBILITY_SUBJECTS: &[(
    &str,
    AirGeneratedDifferentiableEligibilityFacet,
)] = &[
    (
        "air_lane_metadata",
        AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
    ),
    (
        "shared_type_table_facts",
        AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
    ),
    (
        "air_to_air_calls_only",
        AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
    ),
    (
        "allowed_tensor_intrinsics",
        AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
    ),
    (
        "selected_derivative_boundary",
        AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
    ),
    (
        "independent_oracle_packet",
        AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite,
    ),
    (
        "oracle_shape_and_failure",
        AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite,
    ),
    (
        "pure_air_let_graph",
        AirGeneratedDifferentiableEligibilityFacet::PurityConstraint,
    ),
];

pub(crate) const AIR_GRADIENT_CHECK_FAIL_CLOSED_ELIGIBILITY_SUBJECTS: &[(
    &str,
    AirGeneratedDifferentiableEligibilityFacet,
)] = &[
    (
        "mutation_and_places",
        AirGeneratedDifferentiableEligibilityFacet::RejectionReason,
    ),
    (
        "control_and_recovery_effects",
        AirGeneratedDifferentiableEligibilityFacet::RejectionReason,
    ),
    (
        "host_runtime_and_opaque_calls",
        AirGeneratedDifferentiableEligibilityFacet::RejectionReason,
    ),
    (
        "target_leakage",
        AirGeneratedDifferentiableEligibilityFacet::PurityConstraint,
    ),
];

pub(crate) const AIR_GRADIENT_CHECK_NON_CLAIM_ELIGIBILITY_SUBJECTS: &[(
    &str,
    AirGeneratedDifferentiableEligibilityFacet,
)] = &[(
    "no_execution_or_parity_claim",
    AirGeneratedDifferentiableEligibilityFacet::ExplicitNonClaim,
)];

pub const AIR_GRADIENT_CHECK_ADMISSION_NON_CLAIMS: &[AirGradientCheckAdmissionNonClaim] = &[
    AirGradientCheckAdmissionNonClaim {
        claim: AirGradientCheckAdmissionNonClaimKind::BroadAutodiffTransform,
        evidence: "design topic: air-gradient-check-admission::Explicit Non-Claims",
    },
    AirGradientCheckAdmissionNonClaim {
        claim: AirGradientCheckAdmissionNonClaimKind::SourcePipelineIntegration,
        evidence: "design topic: air-gradient-check-admission::Explicit Non-Claims",
    },
    AirGradientCheckAdmissionNonClaim {
        claim: AirGradientCheckAdmissionNonClaimKind::BackendEmission,
        evidence: "design topic: air-gradient-check-admission::Explicit Non-Claims",
    },
    AirGradientCheckAdmissionNonClaim {
        claim: AirGradientCheckAdmissionNonClaimKind::RuntimeAutograd,
        evidence: "design topic: air-gradient-check-admission::Explicit Non-Claims",
    },
    AirGradientCheckAdmissionNonClaim {
        claim: AirGradientCheckAdmissionNonClaimKind::DeviceExecution,
        evidence: "design topic: air-gradient-check-admission::Explicit Non-Claims",
    },
    AirGradientCheckAdmissionNonClaim {
        claim: AirGradientCheckAdmissionNonClaimKind::PytorchParity,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 6",
    },
    AirGradientCheckAdmissionNonClaim {
        claim: AirGradientCheckAdmissionNonClaimKind::TrainingLoop,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 7",
    },
];

#[must_use]
pub fn air_gradient_check_admission_failure_rows() -> &'static [AirGradientCheckAdmissionFailureRow]
{
    AIR_GRADIENT_CHECK_ADMISSION_FAILURE_ROWS
}

#[must_use]
pub fn air_gradient_check_admission_non_claims() -> &'static [AirGradientCheckAdmissionNonClaim] {
    AIR_GRADIENT_CHECK_ADMISSION_NON_CLAIMS
}

/// Build an eligibility witness for the gradient-check admission boundary.
///
/// # Errors
///
/// Returns [`AirGradientCheckAdmissionError`] values when required eligibility
/// rows are missing, fail-closed subjects are unmet, or non-claim subjects are
/// incomplete.
pub fn air_gradient_check_eligibility_witness()
-> Result<AirGradientCheckEligibilityWitness, Vec<AirGradientCheckAdmissionError>> {
    build_air_gradient_check_eligibility_witness(air_generated_differentiable_eligibility_rows())
}

/// Admit a generated-gradient proof through the gradient-check gate.
///
/// # Errors
///
/// Returns [`AirGradientCheckAdmissionError`] values describing every
/// admission requirement that was not met: missing eligibility evidence,
/// missing transform/validation/result-contract proofs, invalid companion
/// relation shape, provenance mismatch, or result contract mismatch.
pub fn admit_generated_gradient_check(
    inputs: AirGradientCheckAdmissionInputs<'_>,
) -> Result<AirGradientCheckAdmissionProof, Vec<AirGradientCheckAdmissionError>> {
    let mut errors = Vec::new();
    match inputs.generated_differentiable_eligibility {
        Some(witness) if witness.satisfies_contract() => {}
        Some(witness) => errors.push(error(
            AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
            format!(
                "generated differentiable eligibility witness is incomplete: required {}, fail-closed {}, non-claim {}",
                witness.required, witness.fail_closed, witness.non_claim
            ),
        )),
        None => errors.push(error(
            AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
            "generated differentiable eligibility witness was not supplied",
        )),
    }

    let Some(transform) = inputs.transform else {
        errors.push(error(
            AirGradientCheckAdmissionFailureKind::MissingTransformProof,
            "missing same-shape transform proof",
        ));
        return Err(errors);
    };
    let Some(mir_validation) = inputs.mir_validation else {
        errors.push(error(
            AirGradientCheckAdmissionFailureKind::MissingAirToMirValidationProof,
            "missing AIR-to-MIR backward validation proof",
        ));
        return Err(errors);
    };
    let Some(result_contract) = inputs.result_contract else {
        errors.push(error(
            AirGradientCheckAdmissionFailureKind::MissingResultContractProof,
            "missing MIR backward result-contract proof",
        ));
        return Err(errors);
    };

    validate_relation_shape(transform, &mut errors);
    validate_oracle_ownership(transform, &mut errors);
    validate_provenance(transform, mir_validation, result_contract, &mut errors);
    validate_result_contract(transform, result_contract, &mut errors);

    if !errors.is_empty() {
        return Err(errors);
    }

    let boundary = if transform.relation.oracle.case_family
        == AIR_GRADIENT_CHECK_SYMBOLIC_ELEMENTWISE_ORACLE_CASE_FAMILY
        || transform.relation.oracle.case_family
            == AIR_GRADIENT_CHECK_SYMBOLIC_REDUCTION_ORACLE_CASE_FAMILY
    {
        AIR_GRADIENT_CHECK_SYMBOLIC_ADMISSION_BOUNDARY
    } else if transform.relation.oracle.case_family
        == AIR_GRADIENT_CHECK_REDUCTION_ORACLE_CASE_FAMILY
    {
        AIR_GRADIENT_CHECK_REDUCTION_ADMISSION_BOUNDARY
    } else if transform.relation.oracle.case_family == AIR_GRADIENT_CHECK_MATMUL_ORACLE_CASE_FAMILY
    {
        AIR_GRADIENT_CHECK_MATMUL_ADMISSION_BOUNDARY
    } else if transform.relation.oracle.case_family
        == AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY
    {
        AIR_GRADIENT_CHECK_REVERSE_AD_ADMISSION_BOUNDARY
    } else {
        AIR_GRADIENT_CHECK_ADMISSION_BOUNDARY
    };

    Ok(AirGradientCheckAdmissionProof {
        boundary,
        primal: transform.relation.primal,
        companion: transform.relation.companion,
        selected_input_count: transform.relation.selected_inputs.len(),
        selected_output_count: transform.relation.selected_outputs.len(),
        oracle_packet: transform.relation.oracle.packet,
        oracle_case_family: transform.relation.oracle.case_family,
        oracle_case: transform.oracle_case,
        result_abi: result_contract.contract.abi,
        tuple_field_count: result_contract.tuple_field_count,
        mir_statement_count: mir_validation.mir_statement_count,
    })
}

fn validate_relation_shape(
    transform: &AirSameShapeTransformProof,
    errors: &mut Vec<AirGradientCheckAdmissionError>,
) {
    if transform.relation.primal == transform.relation.companion
        || transform.relation.selected_inputs.is_empty()
        || transform.relation.selected_outputs.len() != 1
    {
        errors.push(error(
            AirGradientCheckAdmissionFailureKind::InvalidCompanionRelation,
            format!(
                "relation primal {:?}, companion {:?}, selected inputs {}, selected outputs {}",
                transform.relation.primal,
                transform.relation.companion,
                transform.relation.selected_inputs.len(),
                transform.relation.selected_outputs.len()
            ),
        ));
    }
}

fn validate_oracle_ownership(
    transform: &AirSameShapeTransformProof,
    errors: &mut Vec<AirGradientCheckAdmissionError>,
) {
    let family_ok = transform.relation.oracle.case_family == AIR_GRADIENT_CHECK_ORACLE_CASE_FAMILY
        || transform.relation.oracle.case_family == AIR_GRADIENT_CHECK_REDUCTION_ORACLE_CASE_FAMILY
        || transform.relation.oracle.case_family == AIR_GRADIENT_CHECK_MATMUL_ORACLE_CASE_FAMILY
        || transform.relation.oracle.case_family
            == AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY
        || transform.relation.oracle.case_family
            == AIR_GRADIENT_CHECK_SYMBOLIC_ELEMENTWISE_ORACLE_CASE_FAMILY
        || transform.relation.oracle.case_family
            == AIR_GRADIENT_CHECK_SYMBOLIC_REDUCTION_ORACLE_CASE_FAMILY;
    let owns_case = if transform.relation.oracle.case_family
        == AIR_GRADIENT_CHECK_REVERSE_AD_ORACLE_CASE_FAMILY
    {
        true
    } else if transform.relation.oracle.case_family
        == AIR_GRADIENT_CHECK_SYMBOLIC_ELEMENTWISE_ORACLE_CASE_FAMILY
        || transform.relation.oracle.case_family
            == AIR_GRADIENT_CHECK_SYMBOLIC_REDUCTION_ORACLE_CASE_FAMILY
    {
        air_same_shape_derivative_symbolic_cases()
            .iter()
            .any(|case| case.name == transform.oracle_case)
    } else {
        air_same_shape_derivative_oracle_cases()
            .iter()
            .any(|case| case.name == transform.oracle_case)
    };
    if transform.relation.oracle.packet != AIR_GRADIENT_CHECK_ORACLE_PACKET
        || !family_ok
        || !owns_case
    {
        errors.push(error(
            AirGradientCheckAdmissionFailureKind::MissingIndependentOracle,
            format!(
                "oracle {}/{}/{} is not admitted",
                transform.relation.oracle.packet,
                transform.relation.oracle.case_family,
                transform.oracle_case
            ),
        ));
    }
}

fn validate_provenance(
    transform: &AirSameShapeTransformProof,
    mir_validation: &AirToMirBackwardValidationProof,
    result_contract: &AirMirBackwardResultContractProof,
    errors: &mut Vec<AirGradientCheckAdmissionError>,
) {
    if mir_validation.relation_companion != transform.relation.companion
        || mir_validation.relation_oracle_packet != transform.relation.oracle.packet
        || mir_validation.relation_oracle_case_family != transform.relation.oracle.case_family
        || mir_validation.relation_oracle_case != transform.oracle_case
        || mir_validation.oracle_case != transform.oracle_case
        || result_contract.oracle_case != transform.oracle_case
    {
        errors.push(error(
            AirGradientCheckAdmissionFailureKind::RelationProvenanceMismatch,
            format!(
                "provenance mismatch: transform companion {:?} oracle {}/{}/{}, MIR companion {:?} relation oracle {}/{}/{}, MIR validation oracle {}, result oracle {}",
                transform.relation.companion,
                transform.relation.oracle.packet,
                transform.relation.oracle.case_family,
                transform.oracle_case,
                mir_validation.relation_companion,
                mir_validation.relation_oracle_packet,
                mir_validation.relation_oracle_case_family,
                mir_validation.relation_oracle_case,
                mir_validation.oracle_case,
                result_contract.oracle_case
            ),
        ));
    }
}

fn validate_result_contract(
    transform: &AirSameShapeTransformProof,
    result_contract: &AirMirBackwardResultContractProof,
    errors: &mut Vec<AirGradientCheckAdmissionError>,
) {
    let expected_field_count = transform.relation.selected_inputs.len();
    let expected_abi = if transform_has_record_gradient_slot(&transform.function) {
        AirMirBackwardResultAbiKind::RecordGradientSlotsV1
    } else {
        AirMirBackwardResultAbiKind::OrderedGradientTupleV0
    };
    if result_contract.contract.abi != expected_abi
        || result_contract.tuple_field_count != expected_field_count
        || !result_contract.returned_result
        || result_contract.contract.fields.len() != expected_field_count
    {
        errors.push(error(
            AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
            format!(
                "result contract is not an ordered gradient result: abi {}, tuple fields {}, returned result {}, result fields {}, selected inputs {}",
                result_contract.contract.abi.label(),
                result_contract.tuple_field_count,
                result_contract.returned_result,
                result_contract.contract.fields.len(),
                transform.relation.selected_inputs.len()
            ),
        ));
        return;
    }

    for (index, field) in result_contract.contract.fields.iter().enumerate() {
        let selected = transform.relation.selected_inputs[index];
        if field.field_index != index
            || field.source != selected.source
            || field.input_position != selected.position
            || field.gradient_ty != selected.gradient_ty
        {
            errors.push(error(
                AirGradientCheckAdmissionFailureKind::ResultContractMismatch,
                format!(
                    "field {} does not match selected input source {:?} position {} gradient type {:?}",
                    index, selected.source, selected.position, selected.gradient_ty
                ),
            ));
        }
    }
}

fn transform_has_record_gradient_slot(function: &AirFunction) -> bool {
    let Some(result_id) = function.body.result else {
        return false;
    };
    let by_value: std::collections::HashMap<AirValueId, &radix_air::AirExpr> = function
        .body
        .bindings
        .iter()
        .map(|binding| (binding.value, &binding.expr))
        .collect();
    let peel_copy = |mut value: AirValueId| -> Option<&radix_air::AirExpr> {
        for _ in 0..=function.body.bindings.len() {
            let expr = by_value.get(&value).copied()?;
            match expr {
                radix_air::AirExpr::Copy(source) => value = *source,
                _ => return Some(expr),
            }
        }
        None
    };
    let Some(radix_air::AirExpr::Tuple(elems)) = peel_copy(result_id) else {
        return false;
    };
    elems.iter().any(|&elem| {
        matches!(
            peel_copy(elem),
            Some(radix_air::AirExpr::Record { .. } | radix_air::AirExpr::Struct { .. })
        )
    })
}

pub(crate) fn build_air_gradient_check_eligibility_witness(
    rows: &[AirGeneratedDifferentiableEligibilityRow],
) -> Result<AirGradientCheckEligibilityWitness, Vec<AirGradientCheckAdmissionError>> {
    let mut errors = Vec::new();
    validate_unique_eligibility_rows(rows, &mut errors);
    let required_subject_count = count_matching_eligibility_rows(
        rows,
        AIR_GRADIENT_CHECK_REQUIRED_ELIGIBILITY_SUBJECTS,
        AirGeneratedDifferentiableEligibilityStatus::Required,
        &mut errors,
    );
    let fail_closed_subject_count = count_matching_eligibility_rows(
        rows,
        AIR_GRADIENT_CHECK_FAIL_CLOSED_ELIGIBILITY_SUBJECTS,
        AirGeneratedDifferentiableEligibilityStatus::FailClosed,
        &mut errors,
    );
    let non_claim_subject_count = count_matching_eligibility_rows(
        rows,
        AIR_GRADIENT_CHECK_NON_CLAIM_ELIGIBILITY_SUBJECTS,
        AirGeneratedDifferentiableEligibilityStatus::NonClaim,
        &mut errors,
    );

    if errors.is_empty() {
        Ok(AirGradientCheckEligibilityWitness {
            required: required_subject_count,
            fail_closed: fail_closed_subject_count,
            non_claim: non_claim_subject_count,
        })
    } else {
        Err(errors)
    }
}

fn validate_unique_eligibility_rows(
    rows: &[AirGeneratedDifferentiableEligibilityRow],
    errors: &mut Vec<AirGradientCheckAdmissionError>,
) {
    for (index, row) in rows.iter().enumerate() {
        if let Some((duplicate_index, duplicate)) = rows
            .iter()
            .enumerate()
            .skip(index + 1)
            .find(|(_, duplicate)| duplicate.subject == row.subject && duplicate.facet == row.facet)
        {
            errors.push(error(
                AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
                format!(
                    "duplicate eligibility row {} with facet {} at indexes {} and {}; statuses {} and {}; evidence {:?} vs {:?}",
                    row.subject,
                    row.facet.label(),
                    index,
                    duplicate_index,
                    row.status.label(),
                    duplicate.status.label(),
                    row.evidence,
                    duplicate.evidence
                ),
            ));
        }
    }
}

fn count_matching_eligibility_rows(
    rows: &[AirGeneratedDifferentiableEligibilityRow],
    subjects: &[(&'static str, AirGeneratedDifferentiableEligibilityFacet)],
    status: AirGeneratedDifferentiableEligibilityStatus,
    errors: &mut Vec<AirGradientCheckAdmissionError>,
) -> usize {
    let mut count = 0;
    for (subject, facet) in subjects {
        match rows
            .iter()
            .find(|row| row.subject == *subject && row.facet == *facet && row.status == status)
        {
            Some(row) if !row.requirement.is_empty() && !row.evidence.is_empty() => count += 1,
            Some(_) => errors.push(error(
                AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
                format!("eligibility row {subject} has empty requirement or evidence"),
            )),
            None => errors.push(error(
                AirGradientCheckAdmissionFailureKind::MissingEligibilityEvidence,
                format!(
                    "missing eligibility row {subject} with facet {} and status {}",
                    facet.label(),
                    status.label()
                ),
            )),
        }
    }
    count
}

fn error(
    kind: AirGradientCheckAdmissionFailureKind,
    detail: impl Into<String>,
) -> AirGradientCheckAdmissionError {
    AirGradientCheckAdmissionError {
        kind,
        detail: detail.into(),
    }
}

#[cfg(test)]
#[path = "gradient_check_admission_test.rs"]
mod tests;
