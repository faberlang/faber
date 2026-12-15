//! Census of tensor reshape views that can remain resident.
//!
//! A candidate reads an unprojected, unwritten parameter into an unprojected temp,
//! optionally forwarded once into an unwritten non-parameter local. The view must have
//! whole-tensor reads in runtime calls and no terminator reads. The legacy census
//! requires one read; the static census permits multiple independent reads. A two-operand
//! shape is considered only when it is a literal integer array matching the result shape and
//! is synthesized at the reshape call itself, which is how static `formata`/`view` builds its
//! target; a user-written literal list for runtime `forma`/`reshape` keeps its own span and is
//! refused. This is only a structural prefilter: it does not verify result dimensions,
//! dominance, aliasing, or the read-analysis coverage of arbitrary MIR. Callers must prove
//! those separately before admitting or lowering a view on any target.

use crate::read_analysis::{statement_read_slots, terminator_read_slots};
use crate::{
    MirAggregateFields, MirAggregateItem, MirAggregateKind, MirCollectionOp, MirConstant,
    MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlaceBase, MirRuntimeCall, MirStatement,
    MirStatementKind, MirTempId, MirValueKind,
};

/// One resident reshape: the parameter it reads and the slots that carry the view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidentView {
    /// The kernel parameter whose physical buffer the consumer reads in place.
    pub source: MirLocalId,
    /// The reshape call's result temp.
    pub temp: MirTempId,
    /// The `let`-bound local the temp is forwarded into, when the source binds the view.
    pub local: Option<MirLocalId>,
}

impl ResidentView {
    /// The slot the consumer reads: the forwarded local, else the temp.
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

    /// Whether `statement` is this view's reshape call or its forwarding copy: both emit
    /// nothing once the consumer reads the parameter in place.
    #[must_use]
    pub fn is_view_statement(&self, statement: &MirStatement) -> bool {
        match &statement.kind {
            MirStatementKind::RuntimeCall {
                destination: Some(destination),
                call:
                    MirRuntimeCall {
                        intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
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

/// Structural candidates for single-operand resident reshape views, in statement order.
#[must_use]
pub fn resident_views(function: &MirFunction) -> Vec<ResidentView> {
    resident_candidates(function, false)
}

/// Structural candidates including two-operand views whose shape operand is a literal
/// integer array synthesized at the call. The shape is only checked structurally here;
/// [`static_resident_views`] proves that it matches the result type and that the element
/// counts agree. A literal runtime shape is not this provenance.
fn resident_candidates(function: &MirFunction, allow_static_shape: bool) -> Vec<ResidentView> {
    let statements = || function.blocks.iter().flat_map(|block| &block.statements);
    statements()
        .filter_map(|statement| resident_candidate(function, statement, allow_static_shape))
        .filter(|resident| {
            let slot = resident.view_slot();
            let mut uses = 0usize;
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
                let whole_reads = call
                    .args
                    .iter()
                    .filter(|arg| resident.is_view_operand(arg))
                    .count();
                if reads != whole_reads || (!allow_static_shape && reads != 1) {
                    return false;
                }
                uses += 1;
            }
            (uses == 1 || (allow_static_shape && uses > 1))
                && !function
                    .blocks
                    .iter()
                    .any(|block| terminator_read_slots(&block.terminator.kind).contains(&slot))
        })
        .collect()
}

/// Prove equal element counts using literal factors and identical symbolic axes.
///
/// This conservative helper does not itself admit a view. Arithmetic expressions,
/// inference holes, and products that overflow are not proofs.
#[must_use]
pub fn symbolic_shape_counts_equal(
    left: radix_types::IndexId,
    right: radix_types::IndexId,
    types: &radix_types::TypeTable,
) -> bool {
    fn factors(
        shape: radix_types::IndexId,
        types: &radix_types::TypeTable,
    ) -> Option<(u64, Vec<radix_types::IndexExpr>)> {
        use radix_types::IndexExpr;
        let axes = match types.get_index(shape) {
            IndexExpr::Tuple(axes) => axes.clone(),
            _ => vec![shape],
        };
        let mut product = 1u64;
        let mut symbols = Vec::new();
        for axis in axes {
            match types.get_index(axis) {
                IndexExpr::Literal(n) => {
                    // Tensor dimensions must also fit the signed runtime shape representation.
                    i64::try_from(*n).ok()?;
                    product = product.checked_mul(*n)?;
                }
                term @ (IndexExpr::Param(_) | IndexExpr::Runtime(_)) => symbols.push(term.clone()),
                _ => return None,
            }
        }
        Some((product, symbols))
    }
    let (Some((a, mut left)), Some((b, right))) = (factors(left, types), factors(right, types))
    else {
        return false;
    };
    if a != b || left.len() != right.len() {
        return false;
    }
    for symbol in right {
        let Some(index) = left.iter().position(|item| *item == symbol) else {
            return false;
        };
        left.swap_remove(index);
    }
    true
}

/// Structural views whose source and result have the same element type and a
/// provably equal, representable element count, including identical symbolic factors.
/// This is still not an admission proof: dominance, aliasing, layout and consumer support remain
/// the caller's responsibility.
#[must_use]
pub fn static_resident_views(
    function: &MirFunction,
    validation: &crate::MirValidationContext<'_>,
) -> Vec<ResidentView> {
    resident_candidates(function, true)
        .into_iter()
        .filter(|view| {
            let Some(source) = function
                .params
                .iter()
                .find(|param| param.local == view.source)
            else {
                return false;
            };
            let Some(result) = function
                .blocks
                .iter()
                .flat_map(|block| &block.statements)
                .find_map(|statement| {
                    if !view.is_view_statement(statement) {
                        return None;
                    }
                    match &statement.kind {
                        MirStatementKind::RuntimeCall { call, .. } => Some(call.return_ty),
                        _ => None,
                    }
                })
            else {
                return false;
            };
            let radix_types::Type::Tensor(source_element, source_shape) =
                validation.types.get(source.ty.semantic_id())
            else {
                return false;
            };
            let radix_types::Type::Tensor(result_element, result_shape) =
                validation.types.get(result.semantic_id())
            else {
                return false;
            };
            if source_element != result_element {
                return false;
            }
            if let Some(shape_dims) = view_shape_operand_dims(function, view)
                && crate::figura::i64s_from_literal_index(
                    *result_shape,
                    validation.types.as_table(),
                )
                .as_deref()
                    != Some(shape_dims.as_slice())
            {
                return false;
            }
            let count = |shape| {
                crate::figura::i64s_from_literal_index(shape, validation.types.as_table())?
                    .into_iter()
                    .try_fold(1u64, |count, dim| {
                        count.checked_mul(u64::try_from(dim).ok()?)
                    })
            };
            match (count(*source_shape), count(*result_shape)) {
                (Some(a), Some(b)) => a == b,
                _ => symbolic_shape_counts_equal(
                    *source_shape,
                    *result_shape,
                    validation.types.as_table(),
                ),
            }
        })
        .collect()
}

/// The structural part of the test for one reshape call: a parameter source nothing writes,
/// an unprojected temp result, and at most one forward into a local nothing else writes.
fn resident_candidate(
    function: &MirFunction,
    statement: &MirStatement,
    allow_static_shape: bool,
) -> Option<ResidentView> {
    let MirStatementKind::RuntimeCall {
        destination: Some(destination),
        call:
            MirRuntimeCall {
                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorReshape),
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
    let source_place = match args.as_slice() {
        [MirOperand::Place(source_place)] => source_place,
        [MirOperand::Place(source_place), shape]
            if allow_static_shape
                && static_shape_operand_dims(function, shape, statement.span).is_some() =>
        {
            source_place
        }
        _ => return None,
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
    // Refuse another definition of the temp, including a projected write.
    let writes = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            crate::read_analysis::statement_destination_place(statement)
                .is_some_and(|place| place.base == MirPlaceBase::Temp(temp))
        })
        .count();
    if writes != 1 || function.blocks.iter().any(|block| {
        matches!(&block.terminator.kind, crate::MirTerminatorKind::TryCall { destination, error_place, .. }
            if destination.as_ref().is_some_and(|place| place.base == MirPlaceBase::Temp(temp))
                || error_place.base == MirPlaceBase::Temp(temp))
    }) {
        return None;
    }
    let local = if crate::read_analysis::temp_directly_read(function, temp) {
        // A direct read plus a forward is an escape, not a single-use view.
        if function
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|statement| {
                matches!(&statement.kind, MirStatementKind::Assign { value, .. }
                if matches!(&value.kind, MirValueKind::Operand(MirOperand::Temp(t)) if *t == temp))
            })
        {
            return None;
        }
        None
    } else {
        let local = crate::read_analysis::temp_forward_local(function, temp)?;
        if is_param(function, local) {
            return None;
        }
        Some(local)
    };
    let resident = ResidentView {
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

/// Dimensions of a literal integer shape operand, if `operand` names a slot whose only
/// write is an integer-constant array. A runtime list or a rewritten binding is not static.
/// The definition must carry the reshape call's span: static `formata`/`view` synthesizes
/// its shape array at the call, while a runtime `forma`/`reshape` shape is a user expression
/// with its own span even when that expression is a literal list.
fn static_shape_operand_dims(
    function: &MirFunction,
    operand: &MirOperand,
    reshape_span: radix_lexer::Span,
) -> Option<Vec<i64>> {
    let base = operand_slot(operand)?;
    // This prefilter is also used to record shape facts. Limit it to straight-line
    // temporaries and forms whose reads/writes the census can account for.
    if !matches!(base, MirPlaceBase::Temp(_))
        || function.blocks.len() != 1
        || function.blocks.iter().any(|block| {
            matches!(
                block.terminator.kind,
                crate::MirTerminatorKind::TryCall { .. }
            ) || block
                .statements
                .iter()
                .any(|statement| match &statement.kind {
                    MirStatementKind::Call { .. } => true,
                    MirStatementKind::Assign { value, .. } => {
                        !matches!(value.kind, MirValueKind::Operand(_))
                    }
                    MirStatementKind::RuntimeCall { call, .. } => {
                        matches!(call.intrinsic, MirIntrinsic::Convert(_))
                            || (call.intrinsic
                                == MirIntrinsic::Collection(MirCollectionOp::TensorFill)
                                && call
                                    .args
                                    .iter()
                                    .any(|arg| operand_slot(arg).as_ref() == Some(&base)))
                    }
                    MirStatementKind::Construct { .. } => false,
                })
        })
    {
        return None;
    }
    // A shape array can be aliased or mutated by another use without writing its slot.
    // Require the reshape to be its only reader, including across terminators.
    let reads = function
        .blocks
        .iter()
        .map(|block| {
            block
                .statements
                .iter()
                .flat_map(statement_read_slots)
                .filter(|slot| *slot == base)
                .count()
                + terminator_read_slots(&block.terminator.kind)
                    .into_iter()
                    .filter(|slot| *slot == base)
                    .count()
        })
        .sum::<usize>();
    if reads != 1 {
        return None;
    }
    let mut writes = function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|statement| {
            crate::read_analysis::statement_destination_place(statement)
                .is_some_and(|place| place.base == base)
        });
    let statement = writes.next()?;
    if writes.next().is_some() || statement.span != reshape_span {
        return None;
    }
    let statements = &function.blocks[0].statements;
    let definition = statements.iter().position(|s| std::ptr::eq(s, statement))?;
    let use_index = statements
        .iter()
        .position(|s| statement_read_slots(s).contains(&base))?;
    if definition >= use_index {
        return None;
    }
    let MirStatementKind::Construct {
        destination,
        aggregate,
    } = &statement.kind
    else {
        return None;
    };
    if !destination.projections.is_empty()
        || destination.base != base
        || aggregate.kind != MirAggregateKind::Array
    {
        return None;
    }
    let MirAggregateFields::Ordered(items) = &aggregate.fields else {
        return None;
    };
    items
        .iter()
        .map(|item| match item {
            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(value))) => {
                Some(*value)
            }
            _ => None,
        })
        .collect()
}

/// The literal shape operand carried by a two-operand view, when its reshape call has one.
fn view_shape_operand_dims(function: &MirFunction, view: &ResidentView) -> Option<Vec<i64>> {
    function
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .find_map(|statement| {
            if !view.is_view_statement(statement) {
                return None;
            }
            let MirStatementKind::RuntimeCall { call, .. } = &statement.kind else {
                return None;
            };
            match call.intrinsic {
                MirIntrinsic::Collection(MirCollectionOp::TensorReshape) => call
                    .args
                    .get(1)
                    .and_then(|shape| static_shape_operand_dims(function, shape, statement.span)),
                _ => None,
            }
        })
}

fn is_param(function: &MirFunction, local: MirLocalId) -> bool {
    function.params.iter().any(|param| param.local == local)
}

/// Whether any statement other than `resident`'s own forward writes `local`.
fn writes_local(
    function: &MirFunction,
    local: MirLocalId,
    resident: Option<&ResidentView>,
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
                crate::MirTerminatorKind::TryCall { destination, error_place, .. }
                    if destination.as_ref().is_some_and(|place| place.base == MirPlaceBase::Local(local))
                        || error_place.base == MirPlaceBase::Local(local)
            )
        })
}

fn operand_slot(operand: &MirOperand) -> Option<MirPlaceBase> {
    match operand {
        MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
        MirOperand::Place(place) if place.projections.is_empty() => Some(place.base.clone()),
        _ => None,
    }
}
