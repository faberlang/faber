//! Result-contract proof for generated backward MIR companions.
//!
//! This proof names the first derivative-result ABI boundary for the bounded
//! same-shape generated backward packet. It checks the MIR that already passed
//! AIR-to-MIR validation and proves the visible result aggregate has the
//! ordered input-gradient fields expected by the companion relation. It does not
//! wire source transforms, a general tuple type system, backend emission, runtime
//! autograd, device execution, or `PyTorch` parity.

use crate::AirToMirBackwardValidationProof;
use handroll::FxHashMap;
use radix_air::{
    AirCompanionBoundaryChannelFailureKind, AirCompanionBoundaryPosture, AirCompanionErrorChannel,
    AirCompanionRelation,
};
use radix_hir::DefId;
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirFunction, MirOperand,
    MirPlace, MirPlaceBase, MirStatementKind, MirTerminatorKind, MirType,
};
use radix_types::record_projection::{RecordLeafSchema, RecordProjection};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirMirBackwardResultAbiKind {
    /// Tensor-only results: one ordered tuple of input-gradient fields.
    OrderedGradientTupleV0,
    /// Record-shaped results: one slot per primal parameter, checked against the
    /// record plan built by `RecordLeafSchema::gradient_type`.
    RecordGradientSlotsV1,
    Unsupported,
}

impl AirMirBackwardResultAbiKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::OrderedGradientTupleV0 => "ordered-gradient-tuple-v0",
            Self::RecordGradientSlotsV1 => "record-gradient-slots-v1",
            Self::Unsupported => "unsupported",
        }
    }
}

/// Check a record-shaped gradient result slot against the planned gradient record.
///
/// The slot must be exactly the record [`RecordLeafSchema::gradient_type`] builds for
/// `selection`: selected floating tensor leaves keep their tensor types, unselected
/// floating tensor leaves are `nihil`, and every other leaf forwards its original type.
/// Tensor-only results keep [`AirMirBackwardResultAbiKind::OrderedGradientTupleV0`]; this
/// check never relabels them.
///
/// # Errors
/// Reports [`AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType`]
/// when the slot is not the planned record, and carries the same kind with the projection
/// refusal when the selection cannot be projected.
pub fn validate_record_gradient_slot(
    schema: &RecordLeafSchema,
    selection: &RecordProjection,
    slot_ty: TypeId,
    types: &mut TypeTable,
) -> Result<AirMirBackwardResultAbiKind, AirMirBackwardResultContractError> {
    let expected = schema.gradient_type(selection, types).map_err(|refusal| {
        error(
            AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType,
            format!("record gradient slot selection cannot be projected: {refusal:?}"),
        )
    })?;
    if types.equals(expected, slot_ty) {
        Ok(AirMirBackwardResultAbiKind::RecordGradientSlotsV1)
    } else {
        Err(error(
            AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType,
            format!("record gradient slot {slot_ty:?} does not match planned record {expected:?}"),
        ))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirMirBackwardResultFieldRole {
    SelectedInputGradient(u32),
}

impl AirMirBackwardResultFieldRole {
    #[must_use]
    pub fn label(self) -> String {
        match self {
            Self::SelectedInputGradient(pos) => format!("selected-input-{pos}-gradient"),
        }
    }

    fn for_index(index: usize) -> Self {
        // `index` is a tuple field position bounded by `expected_field_count`
        // (the selected-input arity); `SelectedInputGradient` is a u32-by-design id.
        #[expect(clippy::cast_possible_truncation)]
        let role = Self::SelectedInputGradient(index as u32);
        role
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirMirBackwardResultField {
    pub role: AirMirBackwardResultFieldRole,
    pub field_index: usize,
    pub source: DefId,
    pub input_position: u32,
    pub gradient_ty: TypeId,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirMirBackwardResultContract {
    pub abi: AirMirBackwardResultAbiKind,
    /// Tier 1 boundary posture carried from the companion relation.
    pub boundary: AirCompanionBoundaryPosture,
    /// Typed error slot recorded for a failable boundary; `None` for a
    /// success-only boundary.
    pub error: Option<AirMirBackwardResultErrorSlot>,
    pub aggregate_ty: TypeId,
    pub return_ty: TypeId,
    pub fields: Vec<AirMirBackwardResultField>,
}

/// Typed error slot mirrored from the companion relation into the result
/// contract: the result boundary records the same error slot, error type,
/// and failed-lane identity the relation declared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirMirBackwardResultErrorSlot {
    pub error_slot: u32,
    pub error_ty: TypeId,
    pub failed_lane: radix_air::AirCompanionFailedLaneIdentity,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirMirBackwardResultContractProof {
    pub oracle_case: &'static str,
    pub contract: AirMirBackwardResultContract,
    pub tuple_field_count: usize,
    pub returned_result: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AirMirBackwardResultContractFailureKind {
    MissingValidationProof,
    MissingResultAggregate,
    AmbiguousResultAggregateShape,
    MissingDerivativeResultField,
    WrongDerivativeResultFieldType,
    WrongDerivativeResultFieldIdentity,
    ValidationProofMismatch,
    MissingResultReturn,
    TargetOrRuntimeLeakage,
    MissingBoundaryErrorResultSlot,
    MissingBoundaryFailedLane,
    BoundaryErrorMetadataOnSuccessOnly,
    ContradictoryBoundaryErrorType,
}

impl AirMirBackwardResultContractFailureKind {
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::MissingValidationProof => "missing validation proof",
            Self::MissingResultAggregate => "missing result aggregate",
            Self::AmbiguousResultAggregateShape => "ambiguous result aggregate shape",
            Self::MissingDerivativeResultField => "missing derivative result field",
            Self::WrongDerivativeResultFieldType => "wrong derivative result field type",
            Self::WrongDerivativeResultFieldIdentity => "wrong derivative result field identity",
            Self::ValidationProofMismatch => "validation proof mismatch",
            Self::MissingResultReturn => "missing result return",
            Self::TargetOrRuntimeLeakage => "target/runtime leakage",
            Self::MissingBoundaryErrorResultSlot => "missing boundary error result slot",
            Self::MissingBoundaryFailedLane => "missing boundary failed-lane identity",
            Self::BoundaryErrorMetadataOnSuccessOnly => {
                "boundary error metadata on success-only relation"
            }
            Self::ContradictoryBoundaryErrorType => "contradictory boundary error type",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AirMirBackwardResultContractFailureRow {
    pub kind: AirMirBackwardResultContractFailureKind,
    pub requirement: &'static str,
    pub evidence: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AirMirBackwardResultContractError {
    pub kind: AirMirBackwardResultContractFailureKind,
    pub detail: String,
}

pub const AIR_MIR_BACKWARD_RESULT_CONTRACT_FAILURE_ROWS:
    &[AirMirBackwardResultContractFailureRow] = &[
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::MissingValidationProof,
        requirement: "The result-contract proof must consume a generated backward MIR validation proof instead of inferring MIR from source names.",
        evidence: "crates/radix/src/air/air_to_mir_backward_proof.rs::AirToMirBackwardValidationProof",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::MissingResultAggregate,
        requirement: "The generated backward MIR must expose one tuple aggregate for the derivative result boundary.",
        evidence: "crates/radix/src/air/mir_backward_result_contract.rs::validate_mir_backward_result_contract",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::AmbiguousResultAggregateShape,
        requirement: "The result boundary ABI is ordered-gradient-tuple-v0: exactly two ordered operand fields and no spread, named, or keyed fields.",
        evidence: "design topic: mir-generated-backward-result-contract::Result ABI Boundary",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::MissingDerivativeResultField,
        requirement: "Both derivative result fields must be present: field 0 for the selected lhs/input-0 gradient and field 1 for the selected rhs/input-1 gradient.",
        evidence: "design topic: mir-generated-backward-result-contract::Result ABI Boundary",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType,
        requirement: "Each derivative result field operand must have the selected input gradient type recorded by companion relation metadata.",
        evidence: "crates/radix/src/air/companion_relation.rs::AirCompanionSelectedInput",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldIdentity,
        requirement: "Each derivative result field operand must be the exact MIR local lowered from the AIR lhs/rhs gradient value, not merely any same-typed operand.",
        evidence: "crates/radix/src/air/same_shape_transform_proof.rs::AirSameShapeTransformProof",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::ValidationProofMismatch,
        requirement: "The result-contract proof must bind one AIR-to-MIR validation proof to the same companion relation and same-shape oracle family it is validating.",
        evidence: "crates/radix/src/air/air_to_mir_backward_proof.rs::AirToMirBackwardValidationProof",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::MissingResultReturn,
        requirement: "The generated backward MIR function must return the same storage slot constructed for the derivative result aggregate.",
        evidence: "crates/radix/src/air/mir_backward_result_contract.rs::validate_mir_backward_result_contract",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::TargetOrRuntimeLeakage,
        requirement: "The result-contract proof must not execute MIR, emit backend targets, run runtime autograd, move tensors to devices, or claim training parity.",
        evidence: "design topic: mir-generated-backward-result-contract::Explicit Non-Claims",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::MissingBoundaryErrorResultSlot,
        requirement: "A failable boundary relation must record its typed error result slot and type before its result contract can validate.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::MissingBoundaryFailedLane,
        requirement: "A failable boundary relation must record its failed-lane identity so the result contract carries maskable failed-lane state.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::BoundaryErrorMetadataOnSuccessOnly,
        requirement: "A success-only relation must carry no error metadata; its result contract is the ordered gradient tuple alone.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
    AirMirBackwardResultContractFailureRow {
        kind: AirMirBackwardResultContractFailureKind::ContradictoryBoundaryErrorType,
        requirement: "The recorded boundary error type must stay distinct from the success output type.",
        evidence: "design topic: air-tier-1-channel::Companion and gradient seam",
    },
];

#[must_use]
pub fn air_mir_backward_result_contract_failure_rows()
-> &'static [AirMirBackwardResultContractFailureRow] {
    AIR_MIR_BACKWARD_RESULT_CONTRACT_FAILURE_ROWS
}

/// Validate the result-contract for a generated backward MIR companion.
///
/// # Errors
///
/// Returns [`AirMirBackwardResultContractError`] values for missing or
/// ambiguous result aggregates, wrong derivative field types or identities,
/// missing result returns, validation-proof mismatches, or target/runtime
/// leakage.
pub fn validate_mir_backward_result_contract(
    proof: &AirToMirBackwardValidationProof,
    relation: &AirCompanionRelation,
    types: &TypeTable,
) -> Result<AirMirBackwardResultContractProof, Vec<AirMirBackwardResultContractError>> {
    let mut errors = Vec::new();
    // Tier 1 boundary-channel checks: reject missing or contradictory error
    // metadata with named rows before any result-shape validation runs. The
    // kind mapping is exhaustive so a future boundary failure kind is an
    // explicit compile-time addition here.
    for boundary in radix_air::validate_boundary_error_channel(relation, Some(types)) {
        errors.push(error(
            match boundary.kind {
                AirCompanionBoundaryChannelFailureKind::MissingErrorResultSlot => {
                    AirMirBackwardResultContractFailureKind::MissingBoundaryErrorResultSlot
                }
                AirCompanionBoundaryChannelFailureKind::MissingFailedLaneIdentity => {
                    AirMirBackwardResultContractFailureKind::MissingBoundaryFailedLane
                }
                AirCompanionBoundaryChannelFailureKind::ContradictoryBoundaryErrorType => {
                    AirMirBackwardResultContractFailureKind::ContradictoryBoundaryErrorType
                }
                AirCompanionBoundaryChannelFailureKind::ErrorMetadataOnSuccessOnly => {
                    AirMirBackwardResultContractFailureKind::BoundaryErrorMetadataOnSuccessOnly
                }
            },
            boundary.detail,
        ));
    }
    let expected_field_count = validate_contract_identity(proof, relation, &mut errors);
    if !errors.is_empty() {
        return Err(errors);
    }

    let function = &proof.mir.functions[0];
    if function.source != Some(relation.companion) {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::ValidationProofMismatch,
            format!(
                "MIR function source {:?} does not match relation companion {:?}",
                function.source, relation.companion
            ),
        ));
    }
    let Some(tuple) = result_tuple(function, &mut errors) else {
        return Err(errors);
    };

    let fields = inspect_result_fields(
        tuple.aggregate,
        function,
        proof,
        relation,
        types,
        expected_field_count,
        &mut errors,
    );

    if !returns_place(function, tuple.destination) {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::MissingResultReturn,
            "generated backward MIR does not return the derivative result aggregate destination",
        ));
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    // Carry the boundary error shape into the contract fail-closed: the
    // posture/metadata match is exhaustive, so an inconsistent channel is a
    // named error here rather than a silently defaulted success shape.
    let error = resolve_boundary_error(relation, errors)?;

    Ok(AirMirBackwardResultContractProof {
        oracle_case: proof.oracle_case,
        contract: AirMirBackwardResultContract {
            abi: result_abi(relation, types),
            boundary: relation.error_channel.posture,
            error,
            aggregate_ty: tuple.aggregate.ty.semantic_id(),
            return_ty: function.return_ty.semantic_id(),
            fields,
        },
        tuple_field_count: expected_field_count,
        returned_result: true,
    })
}

/// The result ABI label a validated contract carries.
///
/// A selected input whose planned gradient slot is a record (after peeling an alias or one
/// access marker) makes the result record-shaped, so the contract is labelled
/// [`AirMirBackwardResultAbiKind::RecordGradientSlotsV1`]; every tensor-only result keeps
/// [`AirMirBackwardResultAbiKind::OrderedGradientTupleV0`]. The per-field check already compares
/// each slot against the relation's planned `gradient_ty`.
pub(crate) fn result_abi(
    relation: &AirCompanionRelation,
    types: &TypeTable,
) -> AirMirBackwardResultAbiKind {
    let has_record_slot = relation.selected_inputs.iter().any(|input| {
        let (_, payload) = types.peel_access_marker(input.gradient_ty);
        matches!(types.get(payload), Type::Record(_))
    });
    if has_record_slot {
        AirMirBackwardResultAbiKind::RecordGradientSlotsV1
    } else {
        AirMirBackwardResultAbiKind::OrderedGradientTupleV0
    }
}

fn validate_contract_identity(
    proof: &AirToMirBackwardValidationProof,
    relation: &AirCompanionRelation,
    errors: &mut Vec<AirMirBackwardResultContractError>,
) -> usize {
    if proof.companion_function_count != 1 || proof.mir.functions.len() != 1 {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::MissingValidationProof,
            "result-contract proof expects one generated backward MIR function",
        ));
    }
    if relation.selected_inputs.is_empty() {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::MissingDerivativeResultField,
            "ordered-gradient-tuple-v0 requires at least one selected differentiable input",
        ));
    }
    let expected_field_count = relation.selected_inputs.len();
    if proof.relation_companion != relation.companion {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::ValidationProofMismatch,
            format!(
                "validation proof companion {:?} does not match relation companion {:?}",
                proof.relation_companion, relation.companion
            ),
        ));
    }
    if proof.relation_oracle_packet != relation.oracle.packet
        || proof.relation_oracle_case_family != relation.oracle.case_family
        || proof.relation_oracle_case != proof.oracle_case
    {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::ValidationProofMismatch,
            format!(
                "validation proof oracle {}/{}/{} does not match relation oracle {}/{} and case {}",
                proof.relation_oracle_packet,
                proof.relation_oracle_case_family,
                proof.relation_oracle_case,
                relation.oracle.packet,
                relation.oracle.case_family,
                proof.oracle_case
            ),
        ));
    }
    expected_field_count
}

fn inspect_result_fields(
    aggregate: &MirAggregate,
    function: &MirFunction,
    proof: &AirToMirBackwardValidationProof,
    relation: &AirCompanionRelation,
    types: &TypeTable,
    expected_field_count: usize,
    errors: &mut Vec<AirMirBackwardResultContractError>,
) -> Vec<AirMirBackwardResultField> {
    let mut fields = Vec::new();
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            if items.len() != expected_field_count || aggregate.fields.has_spread() {
                errors.push(error(
                    AirMirBackwardResultContractFailureKind::AmbiguousResultAggregateShape,
                    format!(
                        "ordered-gradient-tuple-v0 requires exactly {expected_field_count} non-spread ordered field(s)"
                    ),
                ));
            }
            let tys = operand_types(function);
            for index in 0..expected_field_count {
                let Some(MirAggregateItem::Operand(operand)) = items.get(index) else {
                    errors.push(error(
                        AirMirBackwardResultContractFailureKind::MissingDerivativeResultField,
                        format!("missing non-spread derivative result field {index}"),
                    ));
                    continue;
                };
                let input = relation.selected_inputs[index];
                match operand_ty(operand, &tys, types) {
                    Some(actual) if types.equals(actual.semantic_id(), input.gradient_ty) => {}
                    Some(actual) => errors.push(error(
                        AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType,
                        format!(
                            "field {} ({}) has type {:?}, expected selected input {} gradient type {:?}",
                            index,
                            AirMirBackwardResultFieldRole::for_index(index).label(),
                            actual.semantic_id(),
                            input.position,
                            input.gradient_ty
                        ),
                    )),
                    None => errors.push(error(
                        AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldType,
                        format!("field {index} operand type is not visible in generated MIR facts"),
                    )),
                }
                if !operand_matches_expected_gradient(operand, proof, index) {
                    errors.push(error(
                        AirMirBackwardResultContractFailureKind::WrongDerivativeResultFieldIdentity,
                        format!(
                            "field {} ({}) does not reference expected {:?} gradient local",
                            index,
                            AirMirBackwardResultFieldRole::for_index(index).label(),
                            expected_gradient_local(proof, index)
                        ),
                    ));
                }
                fields.push(AirMirBackwardResultField {
                    role: AirMirBackwardResultFieldRole::for_index(index),
                    field_index: index,
                    source: input.source,
                    input_position: input.position,
                    gradient_ty: input.gradient_ty,
                });
            }
        }
        MirAggregateFields::Named(_) | MirAggregateFields::Keyed(_) => errors.push(error(
            AirMirBackwardResultContractFailureKind::AmbiguousResultAggregateShape,
            "ordered-gradient-tuple-v0 does not admit named or keyed result fields",
        )),
    }
    fields
}

fn resolve_boundary_error(
    relation: &AirCompanionRelation,
    mut errors: Vec<AirMirBackwardResultContractError>,
) -> Result<Option<AirMirBackwardResultErrorSlot>, Vec<AirMirBackwardResultContractError>> {
    match relation.error_channel {
        AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::SuccessOnly,
            error: None,
        } => Ok(None),
        AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::SuccessOnly,
            error: Some(_),
        } => {
            errors.push(error(
                AirMirBackwardResultContractFailureKind::BoundaryErrorMetadataOnSuccessOnly,
                "success-only boundary must not record error metadata",
            ));
            Err(errors)
        }
        AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::Failable,
            error: None,
        } => {
            errors.push(error(
                AirMirBackwardResultContractFailureKind::MissingBoundaryErrorResultSlot,
                "failable boundary must record its typed error result slot and type",
            ));
            Err(errors)
        }
        AirCompanionErrorChannel {
            posture: AirCompanionBoundaryPosture::Failable,
            error: Some(slot),
        } => {
            if let Some(failed_lane) = slot.failed_lane {
                Ok(Some(AirMirBackwardResultErrorSlot {
                    error_slot: slot.error_slot,
                    error_ty: slot.error_ty,
                    failed_lane,
                }))
            } else {
                errors.push(error(
                    AirMirBackwardResultContractFailureKind::MissingBoundaryFailedLane,
                    "failable boundary must record its failed-lane identity",
                ));
                Err(errors)
            }
        }
    }
}

fn expected_gradient_local(
    proof: &AirToMirBackwardValidationProof,
    index: usize,
) -> radix_mir_core::MirLocalId {
    proof
        .gradient_locals
        .get(index)
        .copied()
        .unwrap_or(radix_mir_core::MirLocalId(u32::MAX))
}

fn operand_matches_expected_gradient(
    operand: &MirOperand,
    proof: &AirToMirBackwardValidationProof,
    index: usize,
) -> bool {
    matches!(
        operand,
        MirOperand::Place(place)
            if place.projections.is_empty()
                && matches!(place.base, MirPlaceBase::Local(local) if local == expected_gradient_local(proof, index))
    )
}

struct ResultTuple<'a> {
    destination: &'a MirPlace,
    aggregate: &'a MirAggregate,
}

fn result_tuple<'a>(
    function: &'a MirFunction,
    errors: &mut Vec<AirMirBackwardResultContractError>,
) -> Option<ResultTuple<'a>> {
    let mut tuples = function.blocks.iter().flat_map(|block| {
        block
            .statements
            .iter()
            .filter_map(|statement| match &statement.kind {
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } if aggregate.kind == MirAggregateKind::Tuple => Some(ResultTuple {
                    destination,
                    aggregate,
                }),
                _ => None,
            })
    });

    let first = tuples.next();
    if first.is_none() {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::MissingResultAggregate,
            "generated backward MIR has no tuple aggregate for derivative result",
        ));
    }
    if tuples.next().is_some() {
        errors.push(error(
            AirMirBackwardResultContractFailureKind::AmbiguousResultAggregateShape,
            "generated backward MIR has more than one tuple aggregate result candidate",
        ));
    }
    first
}

fn operand_types(function: &MirFunction) -> OperandTypes {
    let mut locals = FxHashMap::default();
    let mut temps = FxHashMap::default();
    let mut values = FxHashMap::default();
    for local in &function.locals {
        locals.insert(local.id, local.ty);
    }
    for temp in &function.temps {
        temps.insert(temp.id, temp.ty);
    }
    for block in &function.blocks {
        for statement in &block.statements {
            if let MirStatementKind::Assign { value, .. } = &statement.kind {
                values.insert(value.id, value.ty);
            }
        }
    }
    OperandTypes {
        locals,
        temps,
        values,
    }
}

struct OperandTypes {
    locals: FxHashMap<radix_mir_core::MirLocalId, MirType>,
    temps: FxHashMap<radix_mir_core::MirTempId, MirType>,
    values: FxHashMap<radix_mir_core::MirValueId, MirType>,
}

fn operand_ty(operand: &MirOperand, tys: &OperandTypes, types: &TypeTable) -> Option<MirType> {
    match operand {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            MirPlaceBase::Local(local) => tys.locals.get(&local).copied(),
            MirPlaceBase::Temp(temp) => tys.temps.get(&temp).copied(),
        },
        MirOperand::Temp(temp) => tys.temps.get(temp).copied(),
        MirOperand::Value(value) => tys.values.get(value).copied(),
        MirOperand::Constant(constant) => Some(MirType::semantic(match constant {
            radix_mir_core::MirConstant::Int(_) => types.primitive(Primitive::Int),
            radix_mir_core::MirConstant::UInt(_) => types
                .find_sized_numeric(Primitive::Int, NumericWidth::U64)
                .unwrap_or_else(|| types.primitive(Primitive::Int)),
            radix_mir_core::MirConstant::Bool(_) => types.primitive(Primitive::Bool),
            radix_mir_core::MirConstant::Nil => types.primitive(Primitive::None),
            radix_mir_core::MirConstant::Unit => types.primitive(Primitive::Void),
            radix_mir_core::MirConstant::String(_) => types.primitive(Primitive::String),
            radix_mir_core::MirConstant::Ascii(_) => types.primitive(Primitive::Ascii),
            radix_mir_core::MirConstant::Bytes(_) => types.primitive(Primitive::Bytes),
            radix_mir_core::MirConstant::Regex { .. } => types.primitive(Primitive::Regex),
            // A shape-size scalar is a float-sized compile-time value.
            radix_mir_core::MirConstant::Float(_)
            | radix_mir_core::MirConstant::ShapeSize { .. } => types.primitive(Primitive::Float),
            // `Function` values and host-only `inf` (ruling 39) are never
            // differentiable operands.
            radix_mir_core::MirConstant::Function(_)
            | radix_mir_core::MirConstant::Magnus(_)
            | radix_mir_core::MirConstant::Decimal { .. }
            | radix_mir_core::MirConstant::Rational { .. } => return None,
        })),
        MirOperand::Place(_) => None,
    }
}

fn returns_place(function: &MirFunction, destination: &MirPlace) -> bool {
    let mut returns = function.blocks.iter().filter_map(|block| {
        if let MirTerminatorKind::Return(value) = &block.terminator.kind {
            Some(value)
        } else {
            None
        }
    });
    matches!(returns.next(), Some(Some(MirOperand::Place(place))) if place == destination)
        && returns
            .all(|value| matches!(value, Some(MirOperand::Place(place)) if place == destination))
}

fn error(
    kind: AirMirBackwardResultContractFailureKind,
    detail: impl Into<String>,
) -> AirMirBackwardResultContractError {
    AirMirBackwardResultContractError {
        kind,
        detail: detail.into(),
    }
}

#[cfg(test)]
#[path = "mir_backward_result_contract_test.rs"]
mod tests;
