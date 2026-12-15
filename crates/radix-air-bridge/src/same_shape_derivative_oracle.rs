//! Test-only same-shape derivative oracle helpers and evidence.

use crate::{
    AirSameShapeDerivativeOracleCase, AirSameShapeDerivativeOracleOp,
    AirSameShapeDerivativeReference, AirSameShapeSymbolicShape,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeDerivativeInput {
    Lhs,
    Rhs,
}

impl AirSameShapeDerivativeInput {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Lhs => "lhs",
            Self::Rhs => "rhs",
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeDerivativeFailureKind {
    ShapeMismatch,
    MissingOracle,
    UnsupportedTensorOp,
    ImpureSource,
    TargetOrRuntimeLeakage,
}

impl AirSameShapeDerivativeFailureKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ShapeMismatch => "shape mismatch",
            Self::MissingOracle => "missing oracle",
            Self::UnsupportedTensorOp => "unsupported tensor op",
            Self::ImpureSource => "impure source",
            Self::TargetOrRuntimeLeakage => "target/runtime leakage",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirSameShapeDerivativeFailureRow {
    pub kind: AirSameShapeDerivativeFailureKind,
    pub requirement: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirSameShapeDerivativeNonClaimKind {
    AirTransformImplementation,
    MatmulOracle,
    BroadcastingOrDynamicShape,
    RuntimeAutograd,
    DeviceExecution,
    PytorchParity,
    TrainingLoop,
}

impl AirSameShapeDerivativeNonClaimKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::AirTransformImplementation => "AIR transform implemented",
            Self::MatmulOracle => "matmul oracle",
            Self::BroadcastingOrDynamicShape => "broadcasting or dynamic shape",
            Self::RuntimeAutograd => "runtime autograd",
            Self::DeviceExecution => "device execution",
            Self::PytorchParity => "PyTorch parity",
            Self::TrainingLoop => "training loop",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirSameShapeDerivativeNonClaim {
    pub claim: AirSameShapeDerivativeNonClaimKind,
    pub evidence: &'static str,
}

pub const AIR_SAME_SHAPE_FINITE_DIFFERENCE_STEP: f64 = 1.0e-4;
pub const AIR_SAME_SHAPE_FINITE_DIFFERENCE_TOLERANCE: f64 = 1.0e-7;

pub const AIR_SAME_SHAPE_DERIVATIVE_FAILURE_ROWS: &[AirSameShapeDerivativeFailureRow] = &[
    AirSameShapeDerivativeFailureRow {
        kind: AirSameShapeDerivativeFailureKind::ShapeMismatch,
        requirement: "Operands, output, upstream gradient, and expected input gradients must share the same static tensor shape.",
        evidence: "design topic: air-same-shape-derivative-oracle::Failure Cases",
    },
    AirSameShapeDerivativeFailureRow {
        kind: AirSameShapeDerivativeFailureKind::MissingOracle,
        requirement: "A selected generated differentiable function has no capability claim until an independent oracle packet exists.",
        evidence: "crates/radix/src/air/generated_differentiable_eligibility.rs::independent_oracle_packet",
    },
    AirSameShapeDerivativeFailureRow {
        kind: AirSameShapeDerivativeFailureKind::UnsupportedTensorOp,
        requirement: "This packet covers same-shape addita/subtracta/multiplicata/divisa/nega, total reduction summa/media, and rank-2 matmul; broadcasting and dynamic shape stay out of scope.",
        evidence: "design topic: air-same-shape-derivative-oracle::Explicit Non-Claims",
    },
    AirSameShapeDerivativeFailureRow {
        kind: AirSameShapeDerivativeFailureKind::ImpureSource,
        requirement: "The source function must still pass AIR eligibility and purity gates before this oracle can be used.",
        evidence: "crates/radix/src/air/generated_differentiable_eligibility.rs::AIR_GENERATED_DIFFERENTIABLE_ELIGIBILITY_ROWS",
    },
    AirSameShapeDerivativeFailureRow {
        kind: AirSameShapeDerivativeFailureKind::TargetOrRuntimeLeakage,
        requirement: "Oracle comparison must not require MIR lowering, target execution, device movement, runtime sessions, or provider lifecycle behavior.",
        evidence: "design topic: air-generated-differentiable-contract::Explicit Non-Claims",
    },
];

pub const AIR_SAME_SHAPE_DERIVATIVE_NON_CLAIMS: &[AirSameShapeDerivativeNonClaim] = &[
    AirSameShapeDerivativeNonClaim {
        claim: AirSameShapeDerivativeNonClaimKind::AirTransformImplementation,
        evidence: "design topic: air-same-shape-derivative-oracle::Explicit Non-Claims",
    },
    AirSameShapeDerivativeNonClaim {
        claim: AirSameShapeDerivativeNonClaimKind::BroadcastingOrDynamicShape,
        evidence: "design topic: air-same-shape-derivative-oracle::Explicit Non-Claims",
    },
    AirSameShapeDerivativeNonClaim {
        claim: AirSameShapeDerivativeNonClaimKind::RuntimeAutograd,
        evidence: "design topic: air-same-shape-derivative-oracle::Explicit Non-Claims",
    },
    AirSameShapeDerivativeNonClaim {
        claim: AirSameShapeDerivativeNonClaimKind::DeviceExecution,
        evidence: "design topic: air-same-shape-derivative-oracle::Explicit Non-Claims",
    },
    AirSameShapeDerivativeNonClaim {
        claim: AirSameShapeDerivativeNonClaimKind::PytorchParity,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 6",
    },
    AirSameShapeDerivativeNonClaim {
        claim: AirSameShapeDerivativeNonClaimKind::TrainingLoop,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 7",
    },
];

#[must_use]
pub fn air_same_shape_derivative_failure_rows() -> &'static [AirSameShapeDerivativeFailureRow] {
    AIR_SAME_SHAPE_DERIVATIVE_FAILURE_ROWS
}

#[must_use]
pub fn air_same_shape_derivative_non_claims() -> &'static [AirSameShapeDerivativeNonClaim] {
    AIR_SAME_SHAPE_DERIVATIVE_NON_CLAIMS
}

#[must_use]
pub fn exact_output(case: &AirSameShapeDerivativeOracleCase) -> Vec<f64> {
    match case.op {
        AirSameShapeDerivativeOracleOp::Sum => {
            let sum: f64 = case.lhs.iter().sum();
            vec![sum]
        }
        AirSameShapeDerivativeOracleOp::Mean => {
            let sum: f64 = case.lhs.iter().sum();
            // Semantic: element count as the f64 Mean divisor; oracle tensors
            // are small test arrays, far below 2^53.
            #[expect(clippy::cast_precision_loss)]
            let n = case.lhs.len() as f64;
            vec![sum / n]
        }
        AirSameShapeDerivativeOracleOp::MatMul => case.expected_output.to_vec(),
        AirSameShapeDerivativeOracleOp::Transpose | AirSameShapeDerivativeOracleOp::Reshape => {
            case.expected_output.to_vec()
        }
        // Elementwise ops only — special ops are handled above.
        AirSameShapeDerivativeOracleOp::Add
        | AirSameShapeDerivativeOracleOp::Sub
        | AirSameShapeDerivativeOracleOp::Mul
        | AirSameShapeDerivativeOracleOp::Div
        | AirSameShapeDerivativeOracleOp::Neg
        | AirSameShapeDerivativeOracleOp::Exp
        | AirSameShapeDerivativeOracleOp::Log
        | AirSameShapeDerivativeOracleOp::Relu
        | AirSameShapeDerivativeOracleOp::Sqrt => case
            .lhs
            .iter()
            .zip(case.rhs)
            .map(|(lhs, rhs)| match case.op {
                AirSameShapeDerivativeOracleOp::Add => lhs + rhs,
                AirSameShapeDerivativeOracleOp::Sub => lhs - rhs,
                AirSameShapeDerivativeOracleOp::Mul => lhs * rhs,
                AirSameShapeDerivativeOracleOp::Div => lhs / rhs,
                AirSameShapeDerivativeOracleOp::Neg => -lhs,
                AirSameShapeDerivativeOracleOp::Exp => lhs.exp(),
                AirSameShapeDerivativeOracleOp::Log => lhs.ln(),
                AirSameShapeDerivativeOracleOp::Relu => lhs.max(0.0),
                AirSameShapeDerivativeOracleOp::Sqrt => lhs.sqrt(),
                // Outer arm already restricted to elementwise ops.
                _ => 0.0,
            })
            .collect(),
    }
}

#[must_use]
pub fn exact_input_gradient(
    case: &AirSameShapeDerivativeOracleCase,
    input: AirSameShapeDerivativeInput,
) -> Vec<f64> {
    match (case.op, input) {
        (AirSameShapeDerivativeOracleOp::Sum, AirSameShapeDerivativeInput::Lhs) => {
            let upstream = case.upstream_grad.first().copied().unwrap_or(0.0);
            vec![upstream; case.lhs.len()]
        }
        (AirSameShapeDerivativeOracleOp::Sum, AirSameShapeDerivativeInput::Rhs) => vec![],
        (AirSameShapeDerivativeOracleOp::Mean, AirSameShapeDerivativeInput::Lhs) => {
            let upstream = case.upstream_grad.first().copied().unwrap_or(0.0);
            // Semantic: element count as the f64 Mean divisor; oracle tensors
            // are small test arrays, far below 2^53.
            #[expect(clippy::cast_precision_loss)]
            let n = case.lhs.len() as f64;
            vec![upstream / n; case.lhs.len()]
        }
        (AirSameShapeDerivativeOracleOp::Mean, AirSameShapeDerivativeInput::Rhs) => vec![],
        (AirSameShapeDerivativeOracleOp::MatMul, AirSameShapeDerivativeInput::Lhs) => {
            case.expected_lhs_grad.to_vec()
        }
        (AirSameShapeDerivativeOracleOp::MatMul, AirSameShapeDerivativeInput::Rhs) => {
            case.expected_rhs_grad.to_vec()
        }
        (AirSameShapeDerivativeOracleOp::Transpose, AirSameShapeDerivativeInput::Lhs) => {
            // Transpose of upstream gradient: upstream[C×R] → transpose → [R×C]
            let (r, c) = (case.shape[0], case.shape[1]);
            let mut grad = Vec::with_capacity(r * c);
            for i in 0..(r * c) {
                let row = i / c;
                let col = i % c;
                let up_idx = col * r + row;
                grad.push(case.upstream_grad[up_idx]);
            }
            grad
        }
        (AirSameShapeDerivativeOracleOp::Transpose, AirSameShapeDerivativeInput::Rhs) => vec![],
        (AirSameShapeDerivativeOracleOp::Reshape, AirSameShapeDerivativeInput::Lhs) => {
            // Reshape upstream back to input shape — identity in flat row-major.
            case.upstream_grad.to_vec()
        }
        (AirSameShapeDerivativeOracleOp::Reshape, AirSameShapeDerivativeInput::Rhs) => vec![],
        // Elementwise ops only — special ops are handled above.
        (
            AirSameShapeDerivativeOracleOp::Add
            | AirSameShapeDerivativeOracleOp::Sub
            | AirSameShapeDerivativeOracleOp::Mul
            | AirSameShapeDerivativeOracleOp::Div
            | AirSameShapeDerivativeOracleOp::Neg
            | AirSameShapeDerivativeOracleOp::Exp
            | AirSameShapeDerivativeOracleOp::Log
            | AirSameShapeDerivativeOracleOp::Relu
            | AirSameShapeDerivativeOracleOp::Sqrt,
            _,
        ) => case
            .lhs
            .iter()
            .zip(case.rhs)
            .zip(case.upstream_grad)
            .map(|((lhs, rhs), upstream)| match (case.op, input) {
                (AirSameShapeDerivativeOracleOp::Add, _) => *upstream,
                (AirSameShapeDerivativeOracleOp::Sub, AirSameShapeDerivativeInput::Lhs) => {
                    *upstream
                }
                (AirSameShapeDerivativeOracleOp::Sub, AirSameShapeDerivativeInput::Rhs) => {
                    -*upstream
                }
                (AirSameShapeDerivativeOracleOp::Mul, AirSameShapeDerivativeInput::Lhs) => {
                    upstream * rhs
                }
                (AirSameShapeDerivativeOracleOp::Mul, AirSameShapeDerivativeInput::Rhs) => {
                    upstream * lhs
                }
                (AirSameShapeDerivativeOracleOp::Div, AirSameShapeDerivativeInput::Lhs) => {
                    upstream / rhs
                }
                (AirSameShapeDerivativeOracleOp::Div, AirSameShapeDerivativeInput::Rhs) => {
                    -upstream * lhs / (rhs * rhs)
                }
                (AirSameShapeDerivativeOracleOp::Neg, AirSameShapeDerivativeInput::Lhs) => {
                    -*upstream
                }
                (AirSameShapeDerivativeOracleOp::Neg, AirSameShapeDerivativeInput::Rhs) => 0.0,
                (AirSameShapeDerivativeOracleOp::Exp, AirSameShapeDerivativeInput::Lhs) => {
                    upstream * lhs.exp()
                }
                (AirSameShapeDerivativeOracleOp::Exp, AirSameShapeDerivativeInput::Rhs) => 0.0,
                (AirSameShapeDerivativeOracleOp::Log, AirSameShapeDerivativeInput::Lhs) => {
                    upstream / lhs
                }
                (AirSameShapeDerivativeOracleOp::Log, AirSameShapeDerivativeInput::Rhs) => 0.0,
                (AirSameShapeDerivativeOracleOp::Relu, AirSameShapeDerivativeInput::Lhs)
                    if *lhs > 0.0 =>
                {
                    *upstream
                }
                // x ≼ 0: subgradient = 0 (F-030 convention); also covers x=0
                // where the runtime VJP uses epsilon-stabilized division.
                (AirSameShapeDerivativeOracleOp::Relu, AirSameShapeDerivativeInput::Rhs) => 0.0,
                (AirSameShapeDerivativeOracleOp::Sqrt, AirSameShapeDerivativeInput::Lhs) => {
                    upstream * (0.5 / lhs.sqrt())
                }
                (AirSameShapeDerivativeOracleOp::Sqrt, AirSameShapeDerivativeInput::Rhs) => 0.0,
                // Outer arm already restricted to elementwise ops.
                _ => 0.0,
            })
            .collect(),
    }
}

#[must_use]
pub fn weighted_output_sum(
    case: &AirSameShapeDerivativeOracleCase,
    lhs: &[f64],
    rhs: &[f64],
) -> f64 {
    let upstream = case.upstream_grad.first().copied().unwrap_or(0.0);
    match case.op {
        AirSameShapeDerivativeOracleOp::Sum => {
            let sum: f64 = lhs.iter().sum();
            sum * upstream
        }
        AirSameShapeDerivativeOracleOp::Mean => {
            let sum: f64 = lhs.iter().sum();
            // Semantic: element count as the f64 Mean divisor; oracle tensors
            // are small test arrays, far below 2^53.
            #[expect(clippy::cast_precision_loss)]
            let n = lhs.len() as f64;
            (sum / n) * upstream
        }
        AirSameShapeDerivativeOracleOp::MatMul => {
            let (rows, inner) = (case.shape[0], case.shape[1]);
            let cols = rhs.len() / inner;
            let mut output = vec![0.0; rows * cols];
            for row in 0..rows {
                for col in 0..cols {
                    for k in 0..inner {
                        output[row * cols + col] += lhs[row * inner + k] * rhs[k * cols + col];
                    }
                }
            }
            output
                .iter()
                .zip(case.upstream_grad)
                .map(|(o, u)| o * u)
                .sum()
        }
        AirSameShapeDerivativeOracleOp::Transpose => {
            // Transpose lhs (R×C → C×R) and dot with upstream.
            let (r, c) = (case.shape[0], case.shape[1]);
            let mut output = vec![0.0; r * c];
            for (i, &val) in lhs.iter().enumerate() {
                let row = i / c;
                let col = i % c;
                let out_idx = col * r + row;
                output[out_idx] = val;
            }
            output
                .iter()
                .zip(case.upstream_grad)
                .map(|(o, u)| o * u)
                .sum()
        }
        AirSameShapeDerivativeOracleOp::Reshape => {
            // Reshape preserves element order — dot is identity.
            lhs.iter().zip(case.upstream_grad).map(|(l, u)| l * u).sum()
        }
        // Elementwise ops only — special ops are handled above.
        AirSameShapeDerivativeOracleOp::Add
        | AirSameShapeDerivativeOracleOp::Sub
        | AirSameShapeDerivativeOracleOp::Mul
        | AirSameShapeDerivativeOracleOp::Div
        | AirSameShapeDerivativeOracleOp::Neg
        | AirSameShapeDerivativeOracleOp::Exp
        | AirSameShapeDerivativeOracleOp::Log
        | AirSameShapeDerivativeOracleOp::Relu
        | AirSameShapeDerivativeOracleOp::Sqrt => lhs
            .iter()
            .zip(rhs)
            .zip(case.upstream_grad)
            .map(|((lhs, rhs), upstream)| {
                let output = match case.op {
                    AirSameShapeDerivativeOracleOp::Add => lhs + rhs,
                    AirSameShapeDerivativeOracleOp::Sub => lhs - rhs,
                    AirSameShapeDerivativeOracleOp::Mul => lhs * rhs,
                    AirSameShapeDerivativeOracleOp::Div => lhs / rhs,
                    AirSameShapeDerivativeOracleOp::Neg => -lhs,
                    AirSameShapeDerivativeOracleOp::Exp => lhs.exp(),
                    AirSameShapeDerivativeOracleOp::Log => lhs.ln(),
                    AirSameShapeDerivativeOracleOp::Relu => lhs.max(0.0),
                    AirSameShapeDerivativeOracleOp::Sqrt => lhs.sqrt(),
                    // Outer arm already restricted to elementwise ops.
                    _ => 0.0,
                };
                output * upstream
            })
            .sum(),
    }
}

#[cfg(test)]
#[path = "same_shape_derivative_oracle_test.rs"]
mod tests;
