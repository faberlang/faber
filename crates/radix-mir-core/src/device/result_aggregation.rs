//! Structural result-aggregation recognition for the device-safety gate.
//!
//! These helpers name the function-local tuple storage a device kernel may use as its own or
//! retained multi-output result aggregation. They inspect declarations, reads, writes, and the
//! return posture of one MIR function; they do not prove general tuple computation is supported,
//! do not rewrite the body, and perform no I/O or diagnostic emission. The slot sets belong to one
//! function snapshot and must be recomputed after its declarations, reads, or return posture
//! change. Consumers: the device-safety classifier in [`crate::device::safe`].

use crate::{
    MirAggregateKind, MirFunction, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirStatement,
    MirStatementKind, MirTempId, MirTerminatorKind, MirType,
};
use handroll::FxHashSet;
use radix_types::{Type, TypeTable};

/// Function-local tuple storage admitted as structural result aggregation by device safety.
///
/// Sets name local/temp bases, not tuple values or field indices. Empty sets mean no recognized
/// aggregation storage; recognition is structural and does not prove general tuple computation is
/// supported on a device. Slot sets belong to one function snapshot and must be recomputed after
/// its declarations, reads, or return posture change; the public fields carry no freshness token.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ResultAggregationSlots {
    /// Non-empty-tuple local bases recognized as own or retained result aggregation.
    pub locals: FxHashSet<MirLocalId>,
    /// Non-empty-tuple temp bases recognized as own or retained result aggregation.
    pub temps: FxHashSet<MirTempId>,
}

impl ResultAggregationSlots {
    /// Whether this local/temp base is in the recognized sets; projections are not examined.
    #[must_use]
    pub fn contains(&self, base: &MirPlaceBase) -> bool {
        match base {
            MirPlaceBase::Local(local) => self.locals.contains(local),
            MirPlaceBase::Temp(temp) => self.temps.contains(temp),
        }
    }
}

/// Recognize result-aggregation tuple storage for the per-function device-safety gate.
///
/// Uses `types` from the same function snapshot. If the return type is a non-empty tuple, the
/// first block's return operand can identify the function's own tuple local/temp. Missing slot
/// types fall back to the declared return type for this check.
///
/// Also admits retained non-empty-tuple declarations when the function returns a non-empty tuple
/// or any block returns nothing: non-parameter locals must be unread, temps must not be directly
/// read, and each slot must either have a tuple-construction destination or no recorded write.
/// This is a structural heuristic, not provenance stored by the decomposition or a proof that a
/// slot was written only by tuple construction. Live unrelated tuples are not admitted by this
/// retained-slot rule. The input function and type table are not changed.
///
/// # Panics
///
/// Panics when a non-empty-tuple-returning function has no blocks, since own-result recognition
/// indexes the first block. Semantic type IDs must be valid in `types`.
#[must_use]
pub fn multi_output_result_aggregation_slots(
    function: &MirFunction,
    types: &TypeTable,
) -> ResultAggregationSlots {
    let mut slots = ResultAggregationSlots::default();

    // Returning a tuple names its aggregation storage directly; keep this separate from the
    // unread retained declarations that survive cloning a source function's full slot tables.
    if is_non_empty_tuple_type(types, function.return_ty)
        && let MirTerminatorKind::Return(Some(operand)) = &function.blocks[0].terminator.kind
    {
        match operand {
            MirOperand::Place(place) => match place.base {
                MirPlaceBase::Local(local)
                    if is_non_empty_tuple_type(
                        types,
                        crate::local_ty::local_ty(function, local).unwrap_or(function.return_ty),
                    ) =>
                {
                    slots.locals.insert(local);
                }
                MirPlaceBase::Temp(temp)
                    if is_non_empty_tuple_type(
                        types,
                        function
                            .temps
                            .iter()
                            .find(|entry| entry.id == temp)
                            .map_or(function.return_ty, |entry| entry.ty),
                    ) =>
                {
                    slots.temps.insert(temp);
                }
                _ => {}
            },
            MirOperand::Temp(temp)
                if is_non_empty_tuple_type(
                    types,
                    function
                        .temps
                        .iter()
                        .find(|entry| entry.id == *temp)
                        .map_or(function.return_ty, |entry| entry.ty),
                ) =>
            {
                slots.temps.insert(*temp);
            }
            _ => {}
        }
    }

    // Retained declarations need a separate rule because cloning source slot tables keeps
    // the original aggregation even when this fragment returns a new output-set tuple.
    collect_kept_result_aggregation_slots(function, types, &mut slots);

    slots
}

/// Admit unread tuple declarations retained when a synthetic clones all source slots.
///
/// The function's return posture enables this heuristic. A tuple `Construct` destination is
/// sufficient even if other writes exist; write sets are not partitioned by statement kind. Local
/// reads use the shared read analysis, while temp reads use its direct-read predicate.
fn collect_kept_result_aggregation_slots(
    function: &MirFunction,
    types: &TypeTable,
    slots: &mut ResultAggregationSlots,
) {
    let read = crate::read_analysis::function_read_locals(function);
    let returns_tuple_or_nothing = is_non_empty_tuple_type(types, function.return_ty)
        || function
            .blocks
            .iter()
            .any(|block| matches!(block.terminator.kind, MirTerminatorKind::Return(None)));
    if returns_tuple_or_nothing {
        let mut written: FxHashSet<MirLocalId> = FxHashSet::default();
        let mut tuple_construct_destinations: FxHashSet<MirLocalId> = FxHashSet::default();
        // The kept source result-tuple temp — the temp
        // analog of the kept result-tuple local. A reverse-AD companion
        // whose result aggregation lowers into a temp keeps that temp in
        // every subchain synthetic; the synthetic's own return is a FRESH
        // tuple temp, so the kept source tuple temp is admitted under the
        // identical structural conditions.
        let mut written_temps: FxHashSet<MirTempId> = FxHashSet::default();
        let mut tuple_construct_temp_destinations: FxHashSet<MirTempId> = FxHashSet::default();
        for block in &function.blocks {
            for statement in &block.statements {
                if let MirStatementKind::Construct {
                    destination,
                    aggregate,
                } = &statement.kind
                    && aggregate.kind == MirAggregateKind::Tuple
                {
                    if let Some(local) = crate::read_analysis::place_local_base(destination) {
                        tuple_construct_destinations.insert(local);
                    } else if let MirPlaceBase::Temp(temp) = destination.base {
                        tuple_construct_temp_destinations.insert(temp);
                    }
                }
                if let Some(local) = crate::read_analysis::statement_destination(statement) {
                    written.insert(local);
                }
                if let Some(temp) = statement_destination_temp(statement) {
                    written_temps.insert(temp);
                }
            }
        }
        for local in &function.locals {
            if !is_non_empty_tuple_type(types, local.ty)
                || function.params.iter().any(|param| param.local == local.id)
                || read.contains(&local.id)
            {
                continue;
            }
            if tuple_construct_destinations.contains(&local.id) || !written.contains(&local.id) {
                slots.locals.insert(local.id);
            }
        }
        for temp in &function.temps {
            if !is_non_empty_tuple_type(types, temp.ty)
                || crate::read_analysis::temp_directly_read(function, temp.id)
            {
                continue;
            }
            // Mirror the local heuristic: an unread tuple-construction destination or an
            // unwritten tuple declaration can be retained source aggregation. The sets record
            // presence, not exclusivity of tuple writes; this is not a general provenance proof.
            if tuple_construct_temp_destinations.contains(&temp.id)
                || !written_temps.contains(&temp.id)
            {
                slots.temps.insert(temp.id);
            }
        }
    }
}

/// Whether this exact semantic type is a tuple with at least one field; aliases are not
/// unwrapped.
fn is_non_empty_tuple_type(types: &TypeTable, ty: MirType) -> bool {
    matches!(
        types.get(ty.semantic_id()),
        Type::Tuple(elements) if !elements.is_empty()
    )
}

/// Find a statement destination's temp base, including projected destinations.
///
/// Calls without a destination and local-based destinations return `None`. Complements the shared
/// local-destination scan for retained result-aggregation recognition.
fn statement_destination_temp(statement: &MirStatement) -> Option<MirTempId> {
    let destination: Option<&MirPlace> = match &statement.kind {
        MirStatementKind::Assign { place, .. }
        | MirStatementKind::Construct {
            destination: place, ..
        } => Some(place),
        MirStatementKind::RuntimeCall { destination, .. }
        | MirStatementKind::Call { destination, .. } => destination.as_ref(),
    };
    destination.and_then(|place| match place.base {
        MirPlaceBase::Temp(temp) => Some(temp),
        MirPlaceBase::Local(_) => None,
    })
}
