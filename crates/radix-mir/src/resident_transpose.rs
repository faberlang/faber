//! Recognize a rank-2 transpose that a matrix product reads in place.
//!
//! `y ⇇ x · w.transpose()` and `let _ wt ← w.transpose()` then `y ⇇ x · wt` both name the
//! transposed view of a kernel parameter as the right operand of one product. Neither needs the
//! view as storage: the product can read the parameter's physical `[N, K]` buffer out-major. This
//! module decides when that holds, so the plan mapping, the ABI and the emitters agree on one
//! kernel with one matmul recipe instead of a transpose launch into a temporary followed by the
//! product.
//!
//! A transpose is resident when all of these hold:
//! - it is a `TensorTranspose` call of exactly one unprojected kernel parameter, which no
//!   statement writes, and its rank-2 result lands in an unprojected temp;
//! - that temp is read either directly, or only through one bare `Local <- Temp` forward into a
//!   non-parameter local that nothing else writes (the `let` form);
//! - the view (the temp, or that local) is read exactly once in the whole function, as the
//!   right operand of a `TensorMatMul` whose left operand is rank 2, and never by a terminator.
//!
//! Anything else (a batched view, a view read twice or by an elementwise op, a transposed left
//! operand, a computed source) is not resident and keeps its own transpose recipe. The queries
//! read MIR only; they do not change it, diagnose, or consult a target.

use crate::read_analysis::{statement_read_slots, terminator_read_slots};
use crate::{
    MirCollectionOp, MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlaceBase,
    MirRuntimeCall, MirStatement, MirStatementKind, MirTempId, MirValidationContext, MirValueKind,
};

/// One resident transpose: the parameter it reads and the slots that carry the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentTranspose {
    /// The kernel parameter whose physical buffer the product reads out-major.
    pub source: MirLocalId,
    /// The transpose call's result temp.
    pub temp: MirTempId,
    /// The `let`-bound local the temp is forwarded into, when the source binds the view.
    pub local: Option<MirLocalId>,
}

impl ResidentTranspose {
    /// The slot the product reads: the forwarded local, else the temp.
    #[must_use]
    pub fn view_slot(&self) -> MirPlaceBase {
        match self.local {
            Some(local) => MirPlaceBase::Local(local),
            None => MirPlaceBase::Temp(self.temp),
        }
    }

    /// Whether `operand` names this view as a whole (no projection).
    #[must_use]
    pub fn is_view_operand(&self, operand: &MirOperand) -> bool {
        operand_slot(operand) == Some(self.view_slot())
    }

    /// Whether `statement` is this view's transpose call or its forwarding copy: both emit
    /// nothing once the product reads the parameter in place.
    #[must_use]
    pub fn is_view_statement(&self, statement: &MirStatement) -> bool {
        match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                        ..
                    },
            } => destination.projections.is_empty() && destination.base == MirPlaceBase::Temp(self.temp),
            MirStatementKind::Assign { place, value } => {
                self.local.is_some_and(|local| {
                    place.projections.is_empty()
                        && place.base == MirPlaceBase::Local(local)
                        && matches!(&value.kind, MirValueKind::Operand(MirOperand::Temp(t)) if *t == self.temp)
                })
            }
            _ => false,
        }
    }
}

/// Every resident transpose of `function`, in statement order.
#[must_use]
pub fn resident_transposes(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
) -> Vec<ResidentTranspose> {
    resident_transposes_by(function, |operand| is_rank2(function, operand, validation))
}

/// The structural part of [`resident_transposes`], without the rank-2 type checks. Planning
/// helpers that hold no type arenas use it on a decomposition slice, where a transpose call that
/// shares a slice with its product was admitted by the full test.
pub(crate) fn structural_resident_transposes(function: &MirFunction) -> Vec<ResidentTranspose> {
    resident_transposes_by(function, |_| true)
}

fn resident_transposes_by(
    function: &MirFunction,
    rank2: impl Fn(&MirOperand) -> bool,
) -> Vec<ResidentTranspose> {
    let statements = || function.blocks.iter().flat_map(|block| &block.statements);
    statements()
        .filter_map(|statement| resident_candidate(function, statement))
        .filter(|resident| rank2(&MirOperand::Temp(resident.temp)))
        .filter(|resident| {
            let slot = resident.view_slot();
            let mut product_reads = 0usize;
            for statement in statements() {
                let reads = statement_read_slots(statement)
                    .into_iter()
                    .filter(|read| *read == slot)
                    .count();
                if reads == 0 || resident.is_view_statement(statement) {
                    continue;
                }
                let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                    return false;
                };
                let [left, right] = call.args.as_slice() else {
                    return false;
                };
                if call.intrinsic != MirIntrinsic::Collection(MirCollectionOp::TensorMatMul)
                    || reads != 1
                    || !resident.is_view_operand(right)
                    || !rank2(left)
                {
                    return false;
                }
                product_reads += 1;
            }
            let terminator_reads = function
                .blocks
                .iter()
                .any(|block| terminator_read_slots(&block.terminator.kind).contains(&slot));
            product_reads == 1 && !terminator_reads
        })
        .collect()
}

/// The resident transpose whose view `operand` names, if any.
#[must_use]
pub fn resident_transpose_for_operand(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    operand: &MirOperand,
) -> Option<ResidentTranspose> {
    resident_transposes(function, validation)
        .into_iter()
        .find(|resident| resident.is_view_operand(operand))
}

/// Whether `statement` is a resident transpose call or its forwarding copy.
#[must_use]
pub fn is_resident_transpose_statement(
    function: &MirFunction,
    validation: &MirValidationContext<'_>,
    statement: &MirStatement,
) -> bool {
    resident_transposes(function, validation)
        .iter()
        .any(|resident| resident.is_view_statement(statement))
}

/// The structural part of the test for one transpose call: a parameter source nothing writes,
/// an unprojected temp result, and at most one forward into a local nothing else writes.
fn resident_candidate(
    function: &MirFunction,
    statement: &MirStatement,
) -> Option<ResidentTranspose> {
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call:
            MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorTranspose),
                args,
                ..
            },
    } = &statement.kind
    else {
        return None;
    };
    let MirPlaceBase::Temp(temp) = destination.base else {
        return None;
    };
    if !destination.projections.is_empty() {
        return None;
    }
    let [MirOperand::Place(source_place)] = args.as_slice() else {
        return None;
    };
    let MirPlaceBase::Local(source) = source_place.base else {
        return None;
    };
    if !source_place.projections.is_empty()
        || !is_param(function, source)
        || writes_local(function, source, None)
    {
        return None;
    }
    let local = if crate::read_analysis::temp_directly_read(function, temp) {
        None
    } else {
        let local = crate::read_analysis::temp_forward_local(function, temp)?;
        if is_param(function, local) {
            return None;
        }
        Some(local)
    };
    let resident = ResidentTranspose {
        source,
        temp,
        local,
    };
    if let Some(local) = local
        && writes_local(function, local, Some(&resident))
    {
        return None;
    }
    Some(resident)
}

fn is_param(function: &MirFunction, local: MirLocalId) -> bool {
    function.params.iter().any(|param| param.local == local)
}

/// Whether any statement other than `resident`'s own forward writes `local`.
fn writes_local(
    function: &MirFunction,
    local: MirLocalId,
    resident: Option<&ResidentTranspose>,
) -> bool {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| !resident.is_some_and(|resident| resident.is_view_statement(statement)))
        .any(|statement| {
            crate::read_analysis::statement_destination_place(statement)
                .is_some_and(|place| place.base == MirPlaceBase::Local(local))
        })
        || function.blocks.iter().any(|block| {
            matches!(
                &block.terminator.kind,
                crate::MirTerminatorKind::TryCall { destination: Some(place), .. }
                    if place.base == MirPlaceBase::Local(local)
            )
        })
}

fn is_rank2(
    function: &MirFunction,
    operand: &MirOperand,
    validation: &MirValidationContext<'_>,
) -> bool {
    crate::local_ty::operand_ty(function, operand)
        .and_then(|ty| crate::tensor_type::tensor_dims(ty, validation).ok())
        .is_some_and(|dims| dims.len() == 2)
}

fn operand_slot(operand: &MirOperand) -> Option<MirPlaceBase> {
    match operand {
        MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
        MirOperand::Place(place) if place.projections.is_empty() => Some(place.base.clone()),
        _ => None,
    }
}
