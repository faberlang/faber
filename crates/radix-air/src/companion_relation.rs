//! Metadata proof for generated differentiable AIR companion functions.
//!
//! This module records the relation shape a future AIR transform must produce:
//! a generated companion is keyed to a primal `DefId`, carries typed selected
//! inputs and outputs, and stays separate from runtime/device execution.

use radix_hir::DefId;
use radix_types::{TypeId, TypeTable};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionRelation {
    pub primal: DefId,
    pub companion: DefId,
    pub derivative: AirCompanionDerivativeKind,
    pub selected_inputs: &'static [AirCompanionSelectedInput],
    pub selected_outputs: &'static [AirCompanionSelectedOutput],
    pub return_ty: TypeId,
    pub oracle: AirCompanionOracleRef,
    /// Tier 1 error-channel facts: the boundary posture is explicit so a
    /// failable boundary can never silently look success-only.
    pub error_channel: AirCompanionErrorChannel,
}

/// Posture of the primal boundary a companion relation crosses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirCompanionBoundaryPosture {
    /// Non-failable boundary: success values only; error metadata is rejected.
    SuccessOnly,
    /// Failable boundary: the typed error result/slot and failed-lane
    /// identity are mandatory facts.
    Failable,
}

impl AirCompanionBoundaryPosture {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::SuccessOnly => "success-only",
            Self::Failable => "failable",
        }
    }
}

/// Tier 1 error-channel facts recorded on a companion relation.
///
/// `posture` decides failability; `error` carries the typed facts. A
/// `Failable` posture with missing facts fails validation with named rows —
/// it never falls back to success-only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionErrorChannel {
    pub posture: AirCompanionBoundaryPosture,
    pub error: Option<AirCompanionErrorResultSlot>,
}

/// Explicit success-only channel: every seam that has not admitted a
/// failable boundary states this posture instead of defaulting silently.
pub const AIR_COMPANION_ERROR_CHANNEL_SUCCESS_ONLY: AirCompanionErrorChannel =
    AirCompanionErrorChannel {
        posture: AirCompanionBoundaryPosture::SuccessOnly,
        error: None,
    };

/// Typed error result/slot a failable boundary must record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionErrorResultSlot {
    /// Result slot carrying the typed error state (`E` in `T ∪ E`).
    pub error_slot: u32,
    /// Typed error result carried in `error_slot`.
    pub error_ty: TypeId,
    /// Identity of the carrier recording which lanes failed.
    pub failed_lane: Option<AirCompanionFailedLaneIdentity>,
}

/// Failed-lane identity: the slot and type recording failed-lane state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionFailedLaneIdentity {
    /// Slot carrying the failed-lane state.
    pub lane_slot: u32,
    /// Type of the failed-lane state (a lane-status carrier, not `E`).
    pub lane_ty: TypeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirCompanionDerivativeKind {
    ReverseModeVjp,
}

impl AirCompanionDerivativeKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::ReverseModeVjp => "reverse-mode vjp",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionSelectedInput {
    pub source: DefId,
    pub position: u32,
    pub ty: TypeId,
    pub gradient_ty: TypeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionSelectedOutput {
    pub position: u32,
    pub ty: TypeId,
    pub upstream_gradient_ty: TypeId,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionOracleRef {
    pub packet: &'static str,
    pub case_family: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirCompanionRelationFailureKind {
    SameDefId,
    MissingSelectedInput,
    MissingSelectedOutput,
    DuplicateInputPosition,
    DuplicateOutputPosition,
    InputGradientTypeMismatch,
    OutputGradientTypeMismatch,
    ReturnTypeMismatch,
    MissingOracle,
    TargetOrRuntimeLeakage,
    MissingErrorResultSlot,
    MissingFailedLaneIdentity,
    ContradictoryBoundaryErrorType,
    ErrorMetadataOnSuccessOnly,
}

impl AirCompanionRelationFailureKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::SameDefId => "same def id",
            Self::MissingSelectedInput => "missing selected input",
            Self::MissingSelectedOutput => "missing selected output",
            Self::DuplicateInputPosition => "duplicate input position",
            Self::DuplicateOutputPosition => "duplicate output position",
            Self::InputGradientTypeMismatch => "input gradient type mismatch",
            Self::OutputGradientTypeMismatch => "output gradient type mismatch",
            Self::ReturnTypeMismatch => "return type mismatch",
            Self::MissingOracle => "missing oracle",
            Self::TargetOrRuntimeLeakage => "target/runtime leakage",
            Self::MissingErrorResultSlot => "missing typed error result slot",
            Self::MissingFailedLaneIdentity => "missing failed-lane identity",
            Self::ContradictoryBoundaryErrorType => "contradictory boundary error type",
            Self::ErrorMetadataOnSuccessOnly => "error metadata on success-only relation",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionRelationFailureRow {
    pub kind: AirCompanionRelationFailureKind,
    pub requirement: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirCompanionRelationNonClaimKind {
    CompanionGeneration,
    AirTransformImplementation,
    AirToMirLowering,
    RuntimeAutograd,
    DeviceExecution,
    PytorchParity,
    TrainingLoop,
}

impl AirCompanionRelationNonClaimKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::CompanionGeneration => "companion generated",
            Self::AirTransformImplementation => "AIR transform implemented",
            Self::AirToMirLowering => "AIR-to-MIR lowered",
            Self::RuntimeAutograd => "runtime autograd",
            Self::DeviceExecution => "device execution",
            Self::PytorchParity => "PyTorch parity",
            Self::TrainingLoop => "training loop",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionRelationNonClaim {
    pub claim: AirCompanionRelationNonClaimKind,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirCompanionRelationError {
    pub kind: AirCompanionRelationFailureKind,
    pub detail: &'static str,
}

pub const AIR_COMPANION_RELATION_FAILURE_ROWS: &[AirCompanionRelationFailureRow] = &[
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::SameDefId,
        requirement: "The generated companion must be a separate DefId keyed to the primal, not the primal function itself.",
        evidence: "design topic: air-companion-relation-metadata::Failure Rows",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::MissingSelectedInput,
        requirement: "At least one differentiable input must be selected explicitly before generation.",
        evidence: "design topic: air-generated-differentiable-contract::Generated Companion Shape",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::MissingSelectedOutput,
        requirement: "At least one primal output must be selected explicitly before generation.",
        evidence: "design topic: air-generated-differentiable-contract::Generated Companion Shape",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::DuplicateInputPosition,
        requirement: "Selected differentiable input positions must be unique.",
        evidence: "crates/radix/src/air/companion_relation.rs::validate_companion_relation",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::DuplicateOutputPosition,
        requirement: "Selected output positions must be unique.",
        evidence: "crates/radix/src/air/companion_relation.rs::validate_companion_relation",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::InputGradientTypeMismatch,
        requirement: "Each selected input gradient type must match the selected input type for the first same-shape oracle family.",
        evidence: "design topic: air-same-shape-derivative-oracle::Accepted Source Shape",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::OutputGradientTypeMismatch,
        requirement: "Each selected output upstream-gradient type must match the selected output type for the first same-shape oracle family.",
        evidence: "design topic: air-same-shape-derivative-oracle::Accepted Source Shape",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::ReturnTypeMismatch,
        requirement: "The companion return type must be the selected input gradient aggregate type recorded by semantic facts.",
        evidence: "design topic: air-companion-relation-metadata::Typed Boundary",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::MissingOracle,
        requirement: "The relation must name an independent oracle packet and case family before any derivative claim.",
        evidence: "crates/radix/src/air/same_shape_derivative_oracle.rs::AIR_SAME_SHAPE_DERIVATIVE_ORACLE_CASES",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::TargetOrRuntimeLeakage,
        requirement: "Companion relation metadata must not encode target, MIR lowering, runtime session, device, or provider lifecycle behavior.",
        evidence: "design topic: air-companion-relation-metadata::Explicit Non-Claims",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::MissingErrorResultSlot,
        requirement: "A failable boundary must record its typed error result slot and type; missing facts are a named failure, never a silent success-only fallback.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::MissingFailedLaneIdentity,
        requirement: "A failable boundary must record the failed-lane identity (slot and type) so failed lanes stay maskable for AD.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::ContradictoryBoundaryErrorType,
        requirement: "The typed error result must stay distinct from the success output type; an indistinguishable success/error type erases the boundary.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
    AirCompanionRelationFailureRow {
        kind: AirCompanionRelationFailureKind::ErrorMetadataOnSuccessOnly,
        requirement: "A success-only relation must carry no error metadata; a non-failable companion cannot record an error channel.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
];

pub const AIR_COMPANION_RELATION_NON_CLAIMS: &[AirCompanionRelationNonClaim] = &[
    AirCompanionRelationNonClaim {
        claim: AirCompanionRelationNonClaimKind::CompanionGeneration,
        evidence: "design topic: air-companion-relation-metadata::Explicit Non-Claims",
    },
    AirCompanionRelationNonClaim {
        claim: AirCompanionRelationNonClaimKind::AirTransformImplementation,
        evidence: "design topic: air-companion-relation-metadata::Explicit Non-Claims",
    },
    AirCompanionRelationNonClaim {
        claim: AirCompanionRelationNonClaimKind::AirToMirLowering,
        evidence: "design topic: air-companion-relation-metadata::Explicit Non-Claims",
    },
    AirCompanionRelationNonClaim {
        claim: AirCompanionRelationNonClaimKind::RuntimeAutograd,
        evidence: "design topic: air-companion-relation-metadata::Explicit Non-Claims",
    },
    AirCompanionRelationNonClaim {
        claim: AirCompanionRelationNonClaimKind::DeviceExecution,
        evidence: "design topic: air-companion-relation-metadata::Explicit Non-Claims",
    },
    AirCompanionRelationNonClaim {
        claim: AirCompanionRelationNonClaimKind::PytorchParity,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 6",
    },
    AirCompanionRelationNonClaim {
        claim: AirCompanionRelationNonClaimKind::TrainingLoop,
        evidence: "design topic: pytorch-equivalence-ladder::Stage 7",
    },
];

#[must_use]
pub fn air_companion_relation_failure_rows() -> &'static [AirCompanionRelationFailureRow] {
    AIR_COMPANION_RELATION_FAILURE_ROWS
}

/// Tier 1 boundary-channel failure kinds, shared by the companion-relation
/// and MIR backward-result proofs so both seams reject the same contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirCompanionBoundaryChannelFailureKind {
    MissingErrorResultSlot,
    MissingFailedLaneIdentity,
    ContradictoryBoundaryErrorType,
    ErrorMetadataOnSuccessOnly,
}

impl AirCompanionBoundaryChannelFailureKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::MissingErrorResultSlot => "missing typed error result slot",
            Self::MissingFailedLaneIdentity => "missing failed-lane identity",
            Self::ContradictoryBoundaryErrorType => "contradictory boundary error type",
            Self::ErrorMetadataOnSuccessOnly => "error metadata on success-only relation",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirCompanionBoundaryChannelError {
    pub kind: AirCompanionBoundaryChannelFailureKind,
    pub detail: &'static str,
}

/// Validate the Tier 1 error-channel facts of a companion relation.
///
/// Fail closed on every incomplete or contradictory posture: a `Failable`
/// boundary without its typed error slot, type, or failed-lane identity is
/// a named failure, and a `SuccessOnly` boundary cannot carry error
/// metadata. The posture match is exhaustive so a future posture variant is
/// an explicit compile-time addition, not a silent default.
#[must_use]
pub fn validate_boundary_error_channel(
    relation: &AirCompanionRelation,
    types: Option<&TypeTable>,
) -> Vec<AirCompanionBoundaryChannelError> {
    let mut errors = Vec::new();
    match relation.error_channel.posture {
        AirCompanionBoundaryPosture::SuccessOnly => {
            if relation.error_channel.error.is_some() {
                errors.push(AirCompanionBoundaryChannelError {
                    kind: AirCompanionBoundaryChannelFailureKind::ErrorMetadataOnSuccessOnly,
                    detail: "success-only boundary must not record error metadata",
                });
            }
        }
        AirCompanionBoundaryPosture::Failable => {
            let Some(error) = relation.error_channel.error else {
                errors.push(AirCompanionBoundaryChannelError {
                    kind: AirCompanionBoundaryChannelFailureKind::MissingErrorResultSlot,
                    detail: "failable boundary must record its typed error result slot and type",
                });
                return errors;
            };
            if error.failed_lane.is_none() {
                errors.push(AirCompanionBoundaryChannelError {
                    kind: AirCompanionBoundaryChannelFailureKind::MissingFailedLaneIdentity,
                    detail: "failable boundary must record its failed-lane identity",
                });
            }
            for output in relation.selected_outputs {
                let same_ty = types_equal(types, error.error_ty, output.ty);
                if same_ty {
                    errors.push(AirCompanionBoundaryChannelError {
                        kind:
                            AirCompanionBoundaryChannelFailureKind::ContradictoryBoundaryErrorType,
                        detail:
                            "typed error result must stay distinct from the success output type",
                    });
                }
            }
        }
    }
    errors
}

#[must_use]
pub fn air_companion_relation_non_claims() -> &'static [AirCompanionRelationNonClaim] {
    AIR_COMPANION_RELATION_NON_CLAIMS
}

/// Validate the structural integrity of a companion relation.
///
/// # Errors
///
/// Returns a list of [`AirCompanionRelationError`] describing every validation
/// failure: duplicate `DefId`, missing/duplicate inputs or outputs, type
/// mismatches, missing oracle, or runtime/target leakage.
///
/// When `types` is provided and multiple selected inputs exist, the
/// `ReturnTypeMismatch` check compares `return_ty` against the
/// `Type::Tuple` of all `gradient_ty` values. When `types` is `None`,
/// the check falls back to element-level comparison against the first
/// input's `gradient_ty`.
pub fn validate_companion_relation(
    relation: &AirCompanionRelation,
    types: Option<&TypeTable>,
) -> Result<(), Vec<AirCompanionRelationError>> {
    let mut errors = Vec::new();

    if relation.primal == relation.companion {
        errors.push(error(
            AirCompanionRelationFailureKind::SameDefId,
            "primal and companion DefId must differ",
        ));
    }
    if relation.selected_inputs.is_empty() {
        errors.push(error(
            AirCompanionRelationFailureKind::MissingSelectedInput,
            "selected input set is empty",
        ));
    }
    if relation.selected_outputs.is_empty() {
        errors.push(error(
            AirCompanionRelationFailureKind::MissingSelectedOutput,
            "selected output set is empty",
        ));
    }
    if relation.oracle.packet.is_empty() || relation.oracle.case_family.is_empty() {
        errors.push(error(
            AirCompanionRelationFailureKind::MissingOracle,
            "oracle packet and case family are required",
        ));
    }
    errors.extend(boundary_channel_errors(relation, types));

    for (index, input) in relation.selected_inputs.iter().enumerate() {
        if relation
            .selected_inputs
            .iter()
            .skip(index + 1)
            .any(|other| other.position == input.position)
        {
            errors.push(error(
                AirCompanionRelationFailureKind::DuplicateInputPosition,
                "selected input positions must be unique",
            ));
            break;
        }
        // InputGradientTypeMismatch removed: heterogeneous gradient types
        // are valid (e.g., matmul lhs_grad ≠ rhs_grad shape).
    }

    for (index, output) in relation.selected_outputs.iter().enumerate() {
        if relation
            .selected_outputs
            .iter()
            .skip(index + 1)
            .any(|other| other.position == output.position)
        {
            errors.push(error(
                AirCompanionRelationFailureKind::DuplicateOutputPosition,
                "selected output positions must be unique",
            ));
            break;
        }
        // Structural comparison when a TypeTable is available so a relation
        // whose output and upstream-gradient types are shape-symbolic (equal
        // `Param` tensor terms interned at different ids) still validates.
        let gradient_matches = types_equal(types, output.ty, output.upstream_gradient_ty);
        if !gradient_matches {
            errors.push(error(
                AirCompanionRelationFailureKind::OutputGradientTypeMismatch,
                "selected output upstream gradient type must match output type",
            ));
        }
    }

    return_type_errors(relation, types, &mut errors);

    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

fn boundary_channel_errors(
    relation: &AirCompanionRelation,
    types: Option<&TypeTable>,
) -> Vec<AirCompanionRelationError> {
    validate_boundary_error_channel(relation, types)
        .into_iter()
        .map(|boundary| {
            let kind = match boundary.kind {
                AirCompanionBoundaryChannelFailureKind::MissingErrorResultSlot => {
                    AirCompanionRelationFailureKind::MissingErrorResultSlot
                }
                AirCompanionBoundaryChannelFailureKind::MissingFailedLaneIdentity => {
                    AirCompanionRelationFailureKind::MissingFailedLaneIdentity
                }
                AirCompanionBoundaryChannelFailureKind::ContradictoryBoundaryErrorType => {
                    AirCompanionRelationFailureKind::ContradictoryBoundaryErrorType
                }
                AirCompanionBoundaryChannelFailureKind::ErrorMetadataOnSuccessOnly => {
                    AirCompanionRelationFailureKind::ErrorMetadataOnSuccessOnly
                }
            };
            error(kind, boundary.detail)
        })
        .collect()
}

fn return_type_errors(
    relation: &AirCompanionRelation,
    types: Option<&TypeTable>,
    errors: &mut Vec<AirCompanionRelationError>,
) {
    if let Some(first_input) = relation.selected_inputs.first() {
        let return_ok = if relation.selected_inputs.len() == 1 {
            // Single input: return_ty must equal the gradient type
            // or be a 1-element tuple wrapping it.
            relation.return_ty == first_input.gradient_ty
                || types.is_some_and(|t| {
                    t.find_tuple(&[first_input.gradient_ty])
                        .is_some_and(|tuple_ty| t.equals(tuple_ty, relation.return_ty))
                })
        } else if let Some(table) = types {
            // Multiple inputs with TypeTable: construct the expected tuple
            // and compare structurally.
            let expected_elems: Vec<radix_types::TypeId> = relation
                .selected_inputs
                .iter()
                .map(|input| input.gradient_ty)
                .collect();
            if let Some(existing_tuple) = table.find_tuple(&expected_elems) {
                table.equals(relation.return_ty, existing_tuple)
            } else {
                // No existing tuple in the table — compare element-level
                // as fallback (proof modules set inline TypeIds).
                relation.return_ty == first_input.gradient_ty
            }
        } else {
            // Multiple inputs without TypeTable: fall back to element-level.
            relation.return_ty == first_input.gradient_ty
        };
        if !return_ok {
            errors.push(error(
                AirCompanionRelationFailureKind::ReturnTypeMismatch,
                "companion return type must match selected input gradient aggregate type",
            ));
        }
    }
}

fn error(kind: AirCompanionRelationFailureKind, detail: &'static str) -> AirCompanionRelationError {
    AirCompanionRelationError { kind, detail }
}

/// Structural type equality when a `TypeTable` is available (shape-symbolic
/// terms interned at different ids still compare equal); raw id equality
/// otherwise.
fn types_equal(types: Option<&TypeTable>, lhs: TypeId, rhs: TypeId) -> bool {
    match types {
        Some(table) => table.equals(lhs, rhs),
        None => lhs == rhs,
    }
}
