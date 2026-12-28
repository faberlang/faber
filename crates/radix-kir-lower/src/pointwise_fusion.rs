//! Device-planning decision for a single-use pointwise producer read by a pointwise
//! consumer on a companion's result path.
//!
//! The decision is taken on the original MIR of the function, before stage grouping, and is
//! carried by statement position. A materialized candidate opens a group boundary at its
//! consumer, so the producer is emitted, publishes its buffer, and the consumer reads that
//! buffer. A folded candidate keeps the grouping the splitter already gives a pointwise pair:
//! one stage computing both, with no producer dispatch, binding, or allocation.
//!
//! The census runs over the whole body, not over a folded or synthetic one. A pair is a
//! candidate only when the function is one straight-line block, both statements compute
//! pointwise arithmetic into an unprojected local, the producer's result has exactly one
//! reading occurrence (the consumer), the producer is the result's only definition, none of
//! the consumer's other operands is written between the two, and nothing between them writes
//! the producer's result or anything the consumer reads. A shared or returned producer, a
//! redefinition, an intervening write, or a tuple/aggregate return that may carry the result
//! is not a candidate and keeps materialized execution.

use std::collections::BTreeSet;

use radix_mir::collection_ops::statement_collection_op;
use radix_mir::collection_recipe_ops::is_elementwise_collection_op;
use radix_mir::read_analysis::{
    statement_destination, statement_destination_place, statement_read_locals,
};
use radix_mir::{
    MirFunction, MirLocalId, MirOperand, MirPlaceBase, MirStatement, MirStatementKind,
    MirTerminatorKind, MirType, MirValidationContext, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, Type};

/// Whether a proved pointwise pair shares the consumer's stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PointwiseFusionPolicy {
    /// A pair whose proof holds is computed in the consumer's stage.
    #[default]
    Optimized,
    /// Test control: every candidate keeps a producer-only stage and its buffer.
    ForceMaterialized,
}

/// One producer/consumer pair found on the original MIR, by statement index in its block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PointwiseFusionCandidate {
    pub producer: usize,
    pub consumer: usize,
    /// Whether the pair shares the consumer's stage under the active policy.
    pub fold: bool,
}

/// The pointwise decision for one function body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PointwiseFusionDecision {
    pub candidates: Vec<PointwiseFusionCandidate>,
}

impl PointwiseFusionDecision {
    /// The statement indices that must open a new group: the consumer of every candidate
    /// that does not fold.
    pub fn forced_boundaries(&self) -> BTreeSet<usize> {
        self.candidates
            .iter()
            .filter(|candidate| !candidate.fold)
            .map(|candidate| candidate.consumer)
            .collect()
    }
}

/// Analyze `function` (one straight-line block) under `policy`.
pub fn analyze_pointwise_fusion(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    policy: PointwiseFusionPolicy,
) -> PointwiseFusionDecision {
    let [block] = function.blocks.as_slice() else {
        return PointwiseFusionDecision::default();
    };
    let statements = &block.statements;
    let terminator = &block.terminator.kind;
    let mut candidates = Vec::new();
    for producer in 0..statements.len() {
        let Some(produced) = any_pointwise_destination(&statements[producer]) else {
            continue;
        };
        let reads_after = occurrences_after(statements, terminator, producer, produced);
        if reads_after.first_reader.is_none() {
            continue;
        }
        for consumer in (producer + 1)..statements.len() {
            if !statement_read_locals(&statements[consumer]).contains(&produced)
                || any_pointwise_destination(&statements[consumer]).is_none()
            {
                continue;
            }
            let consumer_reads = statement_read_locals(&statements[consumer]);
            let no_redef_or_intervening_effect = !(0..statements.len()).any(|at| {
                at != producer && {
                    let destination = statement_destination(&statements[at]);
                    destination == Some(produced)
                        || (producer < at
                            && at < consumer
                            && (destination
                                .is_some_and(|written| consumer_reads.contains(&written))
                                || any_pointwise_destination(&statements[at]).is_none()))
                }
            });
            let proved = reads_after.total == 1
                && !reads_after.other_terminator
                && reads_after.first_reader == Some(consumer)
                && is_supported_f32_pointwise_op(&statements[producer])
                && is_supported_f32_pointwise_op(&statements[consumer])
                && same_static_f32_layout(
                    function,
                    validation,
                    &statements[producer],
                    &statements[consumer],
                )
                && no_redef_or_intervening_effect;
            candidates.push(PointwiseFusionCandidate {
                producer,
                consumer,
                fold: proved && policy == PointwiseFusionPolicy::Optimized,
            });
        }
    }
    PointwiseFusionDecision { candidates }
}

/// The unprojected local any pointwise computation writes, when the statement is one.
fn any_pointwise_destination(statement: &MirStatement) -> Option<MirLocalId> {
    let pointwise = match &statement.kind {
        MirStatementKind::RuntimeCall { .. } => {
            statement_collection_op(statement).is_some_and(|op| {
                is_elementwise_collection_op(op)
                    || crate::device_program_plans::is_pointwise_scalar_math(op)
            })
        }
        MirStatementKind::Assign { place, value } => {
            place.projections.is_empty()
                && matches!(
                    value.kind,
                    MirValueKind::Binary { .. } | MirValueKind::Unary { .. }
                )
        }
        _ => false,
    };
    if !pointwise {
        return None;
    }
    let place = statement_destination_place(statement)?;
    match place.base {
        MirPlaceBase::Local(local) if place.projections.is_empty() => Some(local),
        _ => None,
    }
}

fn is_supported_f32_pointwise_op(statement: &MirStatement) -> bool {
    match &statement.kind {
        MirStatementKind::RuntimeCall { .. } => {
            statement_collection_op(statement).is_some_and(|op| {
                is_elementwise_collection_op(op)
                    || crate::device_program_plans::is_pointwise_scalar_math(op)
            })
        }
        MirStatementKind::Assign { value, .. } => match value.kind {
            MirValueKind::Unary { op, .. } => {
                crate::device_program_plans::is_admitted_tensor_unary(op)
            }
            _ => false,
        },
        _ => false,
    }
}

fn same_static_f32_layout(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    producer: &MirStatement,
    consumer: &MirStatement,
) -> bool {
    let mut expected: Option<(Vec<u64>, _)> = None;
    for statement in [producer, consumer] {
        let Some(dest) = statement_destination_place(statement) else {
            return false;
        };
        if !dest.projections.is_empty() {
            return false;
        }
        let MirPlaceBase::Local(dest_local) = dest.base else {
            return false;
        };
        let mut locals = vec![dest_local];
        locals.extend(statement_read_locals(statement));
        for local in locals {
            let Some(local_decl) = function.locals.get(local.0 as usize) else {
                return false;
            };
            let Some(shape_and_layout) = static_f32_shape_and_layout(local_decl.ty, validation)
            else {
                return false;
            };
            match &expected {
                None => expected = Some(shape_and_layout),
                Some(prev) if prev != &shape_and_layout => return false,
                Some(_) => {}
            }
        }
    }
    expected.is_some()
}

fn static_f32_shape_and_layout(
    ty: MirType,
    validation: &MirValidationContext<'_>,
) -> Option<(Vec<u64>, radix_mir::MirLayoutKind)> {
    let Type::Tensor(element, _) = validation.types.get(ty.semantic_id()) else {
        return None;
    };
    if !matches!(
        validation.types.get(*element),
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32)
    ) {
        return None;
    }
    let dims = radix_mir::tensor_type::tensor_dims(ty, validation).ok()?;
    let static_dims: Option<Vec<u64>> = dims
        .into_iter()
        .map(|dim| match dim {
            radix_mir::tensor_type::Dim::Literal(n) => Some(n),
            _ => None,
        })
        .collect();
    let static_dims = static_dims?;
    let layout = validation.layouts.layout_for_type(ty).ok()?.kind;
    if let radix_mir::MirLayoutKind::DeviceView(view) = &layout
        && (!view.contiguous || !view.row_major || view.offset_elements != 0)
    {
        return None;
    }
    Some((static_dims, layout))
}

/// Where a local is read after `after`.
struct ReadsAfter {
    total: usize,
    first_reader: Option<usize>,
    /// The terminator returns something other than a plain place, so it may carry the local.
    other_terminator: bool,
}

fn occurrences_after(
    statements: &[MirStatement],
    terminator: &MirTerminatorKind,
    after: usize,
    local: MirLocalId,
) -> ReadsAfter {
    let mut result = ReadsAfter {
        total: 0,
        first_reader: None,
        other_terminator: false,
    };
    for (at, statement) in statements.iter().enumerate().skip(after + 1) {
        let count = statement_read_locals(statement)
            .iter()
            .filter(|read| **read == local)
            .count();
        if count > 0 && result.first_reader.is_none() {
            result.first_reader = Some(at);
        }
        result.total += count;
    }
    match terminator {
        MirTerminatorKind::Return(Some(MirOperand::Place(place))) => {
            if place.base == MirPlaceBase::Local(local) {
                result.total += 1;
            }
        }
        MirTerminatorKind::Return(Some(_)) => result.other_terminator = true,
        _ => {}
    }
    result
}
