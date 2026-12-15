//! Code-owned eligibility ledger for generated differentiable AIR functions.
//!
//! These rows are a checkable contract boundary, not an AIR transform. They
//! pin the prerequisites and non-claims that must hold before Radix can claim a
//! generated derivative companion is eligible for AIR.

use super::{
    AirTensorOp, TENSOR_ACTIVATIO_RELU, TENSOR_ACTIVATIO_SOFTMAX, TENSOR_ADDITA,
    TENSOR_CRUX_ENTROPIA, TENSOR_DIVISIO, TENSOR_EXPAND, TENSOR_EXPONENTIA, TENSOR_FORMA,
    TENSOR_GELU, TENSOR_LAMINATIO, TENSOR_LOGARITHMUS, TENSOR_MATMUL, TENSOR_MEDIA,
    TENSOR_MULTIPLICA, TENSOR_NEGA, TENSOR_RADIX, TENSOR_SUBTRAHE, TENSOR_SUMMA, TENSOR_SUMMA_AXIS,
    TENSOR_TANGENS_HYPERBOLICUS, TENSOR_TRANSPONE,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirGeneratedDifferentiableEligibilityRow {
    pub facet: AirGeneratedDifferentiableEligibilityFacet,
    pub status: AirGeneratedDifferentiableEligibilityStatus,
    pub subject: &'static str,
    pub requirement: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirGeneratedDifferentiableEligibilityFacet {
    AcceptedSourceShape,
    RejectionReason,
    PurityConstraint,
    DerivativeOraclePrerequisite,
    OwnerBoundary,
    ExplicitNonClaim,
}

impl AirGeneratedDifferentiableEligibilityFacet {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::AcceptedSourceShape => "accepted source shape",
            Self::RejectionReason => "rejection reason",
            Self::PurityConstraint => "purity constraint",
            Self::DerivativeOraclePrerequisite => "derivative oracle prerequisite",
            Self::OwnerBoundary => "owner boundary",
            Self::ExplicitNonClaim => "explicit non-claim",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirGeneratedDifferentiableEligibilityStatus {
    Required,
    FailClosed,
    ExternalOwner,
    NonClaim,
}

impl AirGeneratedDifferentiableEligibilityStatus {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Required => "required",
            Self::FailClosed => "fail-closed",
            Self::ExternalOwner => "external owner",
            Self::NonClaim => "non-claim",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirGeneratedDifferentiableOwner {
    RadixAirSemantic,
    RadixMirTarget,
    FaberRuntime,
    Examples,
    FaberCli,
    HostProvider,
}

impl AirGeneratedDifferentiableOwner {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::RadixAirSemantic => "radix AIR/semantic",
            Self::RadixMirTarget => "radix MIR/target",
            Self::FaberRuntime => "faber",
            Self::Examples => "examples",
            Self::FaberCli => "faber CLI",
            Self::HostProvider => "host/provider",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirGeneratedDifferentiableOwnerRow {
    pub owner: AirGeneratedDifferentiableOwner,
    pub owns: &'static str,
    pub non_owner: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirGeneratedDifferentiableNonClaimKind {
    GeneratedDerivativeImplementation,
    AirAutodiffTransform,
    PytorchAutogradParity,
    ExecutableTrainingLoop,
    RuntimeInferenceSession,
    GpuLaunchRuntime,
    TargetAir,
    AirLocalSemantics,
}

impl AirGeneratedDifferentiableNonClaimKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::GeneratedDerivativeImplementation => "generated derivative implemented",
            Self::AirAutodiffTransform => "AIR autodiff transform",
            Self::PytorchAutogradParity => "PyTorch autograd parity",
            Self::ExecutableTrainingLoop => "executable training loop",
            Self::RuntimeInferenceSession => "runtime inference session",
            Self::GpuLaunchRuntime => "GPU launch/runtime",
            Self::TargetAir => "Target::Air",
            Self::AirLocalSemantics => "AIR-local semantics",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirGeneratedDifferentiableNonClaim {
    pub claim: AirGeneratedDifferentiableNonClaimKind,
    pub evidence: &'static str,
}

pub const AIR_GENERATED_DIFFERENTIABLE_ALLOWED_TENSOR_OPS: &[AirTensorOp] = &[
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

pub const AIR_GENERATED_DIFFERENTIABLE_ALLOWED_TENSOR_METHODS: &[&str] = &[
    TENSOR_ADDITA,
    TENSOR_SUBTRAHE,
    TENSOR_MULTIPLICA,
    TENSOR_DIVISIO,
    TENSOR_NEGA,
    TENSOR_EXPONENTIA,
    TENSOR_LOGARITHMUS,
    TENSOR_ACTIVATIO_RELU,
    TENSOR_RADIX,
    TENSOR_GELU,
    TENSOR_TANGENS_HYPERBOLICUS,
    TENSOR_LAMINATIO,
    TENSOR_SUMMA_AXIS,
    TENSOR_SUMMA,
    TENSOR_MEDIA,
    TENSOR_MATMUL,
    TENSOR_TRANSPONE,
    TENSOR_FORMA,
    TENSOR_EXPAND,
    TENSOR_ACTIVATIO_SOFTMAX,
    TENSOR_CRUX_ENTROPIA,
];

pub const AIR_GENERATED_DIFFERENTIABLE_ELIGIBILITY_ROWS:
    &[AirGeneratedDifferentiableEligibilityRow] = &[
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "air_lane_metadata",
        requirement: "The primal or generated companion is keyed to resolved `@ radix lane \"air\"` metadata before the AIR fork.",
        evidence: "design topic: air-generated-differentiable-contract::Accepted Source Shape",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "shared_type_table_facts",
        requirement: "Parameters, returns, tensor shapes, broadcasting, conversio, and failable facts come from typed HIR and TypeTable.",
        evidence: "docs/design/air-dialect.md::Invariant 2",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "air_to_air_calls_only",
        requirement: "Calls inside the differentiable region target accepted AIR-lane functions, not opaque ordinary functions.",
        evidence: "crates/radix/src/semantic/passes/air_purity.rs::check_call",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "allowed_tensor_intrinsics",
        requirement: "Generated tensor method calls stay within the closed AIR v1 tensor intrinsic family.",
        evidence: "crates/radix/src/air/generated_differentiable_eligibility.rs::AIR_GENERATED_DIFFERENTIABLE_ALLOWED_TENSOR_OPS",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "selected_derivative_boundary",
        requirement: "Selected differentiable inputs and outputs are declared before generation; names or target routes must not imply them.",
        evidence: "design topic: air-generated-differentiable-contract::Generated Companion Shape",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "cumulata_scan_companion",
        requirement: "The cumulata serial-combine scan admits a rank-1 literal-extent tensor with a scalar init and an in-program AIR-lane combine (named or ARC-4 lifted); the scan adjoint is itself a scan-shaped serial unroll and evaluation order across elements is unspecified.",
        evidence: "crates/radix-air/src/reverse_ad/vjp.rs::emit_cumulata_vjp",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::AcceptedSourceShape,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "reducta_reduce_companion",
        requirement: "The reducta reduce adjoint consumes the cumulata scan adjoint (ordered pair — scan first, reduce second): the fold result reads the scan's last element and the reduce upstream seeds the scan VJP one-hot at that position, so each input gradient comes from the before/after partial combines of the serial scan.",
        evidence: "crates/radix-air/src/reverse_ad/vjp.rs::emit_reducta_scan_upstream over emit_cumulata_vjp",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "independent_oracle_packet",
        requirement: "The selected function has an independent exact or finite-difference oracle before any generated derivative capability claim.",
        evidence: "design topic: air-generated-differentiable-contract::Derivative Oracle Shape",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::DerivativeOraclePrerequisite,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "oracle_shape_and_failure",
        requirement: "The oracle records selected inputs, selected outputs, dtype, shape, tolerance or exactness, and declared failable outcomes.",
        evidence: "design topic: air-generated-differentiable-contract::Derivative Oracle Shape",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::RejectionReason,
        status: AirGeneratedDifferentiableEligibilityStatus::FailClosed,
        subject: "mutation_and_places",
        requirement: "Mutable locals, assignment, deferred initialization, inc/dec, references, dereferences, and hidden state updates reject.",
        evidence: "design topic: air-eligibility-purity-slice::Purity Constraints",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::RejectionReason,
        status: AirGeneratedDifferentiableEligibilityStatus::FailClosed,
        subject: "control_and_recovery_effects",
        requirement: "Loops, loop control, handlers, legacy try/catch/finally, panic, throw, assertions, runtime checks, and conversions reject.",
        evidence: "crates/radix/src/semantic/passes/air_purity.rs",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::RejectionReason,
        status: AirGeneratedDifferentiableEligibilityStatus::FailClosed,
        subject: "host_runtime_and_opaque_calls",
        requirement: "I/O, diagnostics, runtime-provided bindings, CLI mounts, async/generator, plain kernels/device functions without @ radix backward, closures, named/spread args, and non-AIR calls reject (SEM059 admits backward-annotated device kernels to the AIR lane).",
        evidence: "crates/radix/src/semantic/passes/air_purity.rs",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::PurityConstraint,
        status: AirGeneratedDifferentiableEligibilityStatus::Required,
        subject: "pure_air_let_graph",
        requirement: "The generated companion must be representable as AIR let-bindings with no places, mutation, or CFG.",
        evidence: "design topic: air-representation",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::PurityConstraint,
        status: AirGeneratedDifferentiableEligibilityStatus::FailClosed,
        subject: "target_leakage",
        requirement: "Generated AIR must not encode placement, copy-in, readback, sync, launch, package, or session lifecycle behavior.",
        evidence: "design topic: air-generated-differentiable-contract::Generated Companion Shape",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::OwnerBoundary,
        status: AirGeneratedDifferentiableEligibilityStatus::ExternalOwner,
        subject: "runtime_and_session_boundaries",
        requirement: "Runtime tensor/autograd carriers, product sessions, examples oracles, and host providers remain outside Radix AIR generation.",
        evidence: "design topic: air-generated-differentiable-contract::Owner Boundaries",
    },
    AirGeneratedDifferentiableEligibilityRow {
        facet: AirGeneratedDifferentiableEligibilityFacet::ExplicitNonClaim,
        status: AirGeneratedDifferentiableEligibilityStatus::NonClaim,
        subject: "no_execution_or_parity_claim",
        requirement: "The eligibility ledger does not claim generated derivatives, PyTorch parity, training, runtime sessions, GPU launch, or Target::Air.",
        evidence: "design topic: air-generated-differentiable-contract::Explicit Non-Claims",
    },
];

pub const AIR_GENERATED_DIFFERENTIABLE_OWNER_ROWS: &[AirGeneratedDifferentiableOwnerRow] = &[
    AirGeneratedDifferentiableOwnerRow {
        owner: AirGeneratedDifferentiableOwner::RadixAirSemantic,
        owns: "lane metadata, typed HIR eligibility, purity gate, AIR representation contract, generated companion relation",
        non_owner: "runtime tensor carriers, session UX, provider lifecycle",
        evidence: "design topic: air-generated-differentiable-contract::Owner Boundaries",
    },
    AirGeneratedDifferentiableOwnerRow {
        owner: AirGeneratedDifferentiableOwner::RadixMirTarget,
        owns: "MIR validation, operation floors, target capability gates, fail-closed target admission",
        non_owner: "Target::Air, direct AIR backend emission, hidden device movement",
        evidence: "design topic: air-generated-differentiable-contract::Owner Boundaries",
    },
    AirGeneratedDifferentiableOwnerRow {
        owner: AirGeneratedDifferentiableOwner::FaberRuntime,
        owns: "runtime tensor/autograd reference behavior and future runtime graph substrate",
        non_owner: "compiler lane eligibility or AIR lowering policy",
        evidence: "design topic: air-generated-differentiable-contract::Owner Boundaries",
    },
    AirGeneratedDifferentiableOwnerRow {
        owner: AirGeneratedDifferentiableOwner::Examples,
        owns: "oracle fixtures, workload references, AI/GPU acceptance sidecars",
        non_owner: "runtime authority or public capability claims",
        evidence: "design topic: air-generated-differentiable-contract::Owner Boundaries",
    },
    AirGeneratedDifferentiableOwnerRow {
        owner: AirGeneratedDifferentiableOwner::FaberCli,
        owns: "product/session admission and user-facing command contracts",
        non_owner: "compiler-owned derivative generation or tensor kernel correctness",
        evidence: "design topic: air-generated-differentiable-contract::Owner Boundaries",
    },
    AirGeneratedDifferentiableOwnerRow {
        owner: AirGeneratedDifferentiableOwner::HostProvider,
        owns: "device launch, copy/readback/sync, lifecycle, real provider execution",
        non_owner: "source language semantics or AIR purity expansion",
        evidence: "design topic: air-generated-differentiable-contract::Owner Boundaries",
    },
];

pub const AIR_GENERATED_DIFFERENTIABLE_NON_CLAIMS: &[AirGeneratedDifferentiableNonClaim] = &[
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::GeneratedDerivativeImplementation,
        evidence: "design topic: air-generated-differentiable-contract::Explicit Non-Claims",
    },
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::AirAutodiffTransform,
        evidence: "design topic: air-generated-differentiable-contract::Explicit Non-Claims",
    },
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::PytorchAutogradParity,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 6",
    },
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::ExecutableTrainingLoop,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 7",
    },
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::RuntimeInferenceSession,
        evidence: "crates/radix/src/mir/inference_blocker_matrix.rs::INFERENCE_NON_CLAIMS",
    },
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::GpuLaunchRuntime,
        evidence: "crates/radix/src/mir/inference_blocker_matrix.rs::INFERENCE_NON_CLAIMS",
    },
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::TargetAir,
        evidence: "docs/design/air-dialect.md::Invariant 1",
    },
    AirGeneratedDifferentiableNonClaim {
        claim: AirGeneratedDifferentiableNonClaimKind::AirLocalSemantics,
        evidence: "docs/design/air-dialect.md::Invariant 2",
    },
];

#[must_use]
pub fn air_generated_differentiable_allowed_tensor_ops() -> &'static [AirTensorOp] {
    AIR_GENERATED_DIFFERENTIABLE_ALLOWED_TENSOR_OPS
}

#[must_use]
pub fn air_generated_differentiable_allowed_tensor_methods() -> &'static [&'static str] {
    AIR_GENERATED_DIFFERENTIABLE_ALLOWED_TENSOR_METHODS
}

#[must_use]
pub fn air_generated_differentiable_eligibility_rows()
-> &'static [AirGeneratedDifferentiableEligibilityRow] {
    AIR_GENERATED_DIFFERENTIABLE_ELIGIBILITY_ROWS
}

#[must_use]
pub fn air_generated_differentiable_owner_rows() -> &'static [AirGeneratedDifferentiableOwnerRow] {
    AIR_GENERATED_DIFFERENTIABLE_OWNER_ROWS
}

#[must_use]
pub fn air_generated_differentiable_non_claims() -> &'static [AirGeneratedDifferentiableNonClaim] {
    AIR_GENERATED_DIFFERENTIABLE_NON_CLAIMS
}

#[cfg(test)]
#[path = "generated_differentiable_eligibility_test.rs"]
mod tests;
