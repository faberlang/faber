//! Storage-read queries used by device planning, decomposition, and shape folding.
//!
//! Inputs are borrowed MIR nodes; local/temp IDs are interpreted only within the owning
//! function. Queries return sets, traversal-ordered vectors (duplicates retained), borrowed
//! destinations, or predicates. They do not change MIR, consult type/alias tables, diagnose
//! unsupported forms, or perform I/O. Function scans include all stored blocks, not just
//! reachable ones, and are not liveness, reaching-definition, or dominance analyses.
//!
//! A source place reads its base and the operands in `Index` and `ProvenIndex` projections.
//! A destination reads only those index operands, not its written base. Constant-offset field,
//! lane, cell, and capture projections add no reads. `MirOperand::Value` is a leaf: a whole-body
//! scan sees its inputs at the defining assignment, but a single-node query does not chase it.
//!
//! Two policies coexist. Local/slot collection walks explicit arguments, aggregates, option
//! bases/fallbacks, and closure-value environments. It skips `TensorFill`'s shape-only receiver,
//! call-target operands, optional-chain links, and conversion recovery/default operands. These
//! omissions mean it is not an exhaustive read set for arbitrary MIR. The direct-temp predicate
//! also visits callees and optional-chain links and keeps every runtime argument, including a
//! fill receiver; it still omits conversion recovery/default operands. Consumers must restrict
//! their accepted MIR shapes rather than assume these policies are interchangeable.
//!
//! Whole-function local reads feed dead-artifact filtering in `static_shape_fold` and
//! `kernel_decomposition`; slot reads also serve expansion-witness folding and elementwise
//! planning. Temp tracing recognizes only bare `Local <- Temp` assignments and cannot establish
//! copy ordering or uniqueness of the temp's definition. General structural traversal lives in
//! `visit`; row-mapping result-use restrictions live separately in `result_use`.

use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirCallee, MirCollectionOp, MirFunction,
    MirIntrinsic, MirLocalId, MirOperand, MirOptionChainLink, MirOptionOp, MirPlace, MirPlaceBase,
    MirProjection, MirRuntimeCall, MirStatement, MirStatementKind, MirTempId, MirTerminatorKind,
    MirValue, MirValueKind,
};
use handroll::FxHashSet;

/// Deduplicated local reads from all stored statements and terminators, under this module's
/// local-collection policy. Unreachable blocks count; destination indexes read locals, but the
/// destination base is a write. Empty means no covered local read, not necessarily no effect.
pub fn function_read_locals(function: &MirFunction) -> FxHashSet<MirLocalId> {
    let mut read = FxHashSet::default();
    for block in &function.blocks {
        for statement in &block.statements {
            read.extend(statement_read_locals(statement));
        }
        read.extend(terminator_read_locals(&block.terminator.kind));
    }
    read
}

/// The locals a statement reads: operand and value reads, plus the locals
/// named by the statement destination's `Index`/`ProvenIndex` operands. The destination base
/// is a write. Results retain duplicates; coverage follows the module's local-collection policy.
pub fn statement_read_locals(statement: &MirStatement) -> Vec<MirLocalId> {
    let mut read = Vec::new();
    match &statement.kind {
        MirStatementKind::Assign { place, value } => {
            push_place_index_locals(place, &mut read);
            value_read_locals(value, &mut read);
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(place) = destination {
                push_place_index_locals(place, &mut read);
            }
            push_operand_list_locals(live_call_args(call), &mut read);
        }
        MirStatementKind::Call {
            destination, args, ..
        } => {
            if let Some(place) = destination {
                push_place_index_locals(place, &mut read);
            }
            push_operand_list_locals(args, &mut read);
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            push_place_index_locals(destination, &mut read);
            aggregate_read_locals(aggregate, &mut read);
        }
    }
    read
}

/// Covered locals read by a terminator, including `Index`/`ProvenIndex` operands of both
/// `TryCall` destinations. Call-target operands are not collected; duplicates are retained.
pub fn terminator_read_locals(terminator: &MirTerminatorKind) -> Vec<MirLocalId> {
    let mut read = Vec::new();
    match terminator {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            push_operand_locals(operand, &mut read);
        }
        MirTerminatorKind::Branch { condition, .. }
        | MirTerminatorKind::Switch {
            value: condition, ..
        } => {
            push_operand_locals(condition, &mut read);
        }
        MirTerminatorKind::TryCall {
            destination,
            args,
            error_place,
            ..
        } => {
            if let Some(place) = destination {
                push_place_index_locals(place, &mut read);
            }
            push_place_index_locals(error_place, &mut read);
            push_operand_list_locals(args, &mut read);
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
    read
}

/// Whether a statement reads the given local in any operand or value
/// position, including destination indexes but excluding the destination base. Uses the
/// local-collection policy, so call targets and optional-chain links are not inspected.
pub fn statement_reads_local(statement: &MirStatement, local: MirLocalId) -> bool {
    statement_read_locals(statement).contains(&local)
}

/// Whether a terminator reads the given local.
pub fn terminator_reads_local(terminator: &MirTerminatorKind, local: MirLocalId) -> bool {
    terminator_read_locals(terminator).contains(&local)
}

/// Keep nonlocal destinations and parameter writes live; otherwise query the base local's
/// whole-function read set. Projections do not distinguish disjoint storage regions. Returning
/// true for a temp or parameter is deliberately conservative: an output-buffer parameter may
/// carry an externally visible write even if this function never reads it.
pub fn place_is_read(function: &MirFunction, place: &MirPlace) -> bool {
    let MirPlaceBase::Local(local) = place.base else {
        return true;
    };
    if function.params.iter().any(|param| param.local == local) {
        return true;
    }
    function_read_locals(function).contains(&local)
}

/// Base local of a place operand, even when projected; `None` for every non-place operand or
/// a temp-based place. This names one base, not locals read by its index projections.
pub fn operand_local(operand: &MirOperand) -> Option<MirLocalId> {
    let MirOperand::Place(place) = operand else {
        return None;
    };
    match place.base {
        MirPlaceBase::Local(local) => Some(local),
        MirPlaceBase::Temp(_) => None,
    }
}

/// Base local of a statement's destination, including projected destinations.
/// `None` means no destination or a temp-based one; it does not mean the statement has no
/// effects. Callers needing whole-slot writes must reject projections separately.
pub fn statement_destination(statement: &MirStatement) -> Option<MirLocalId> {
    statement_destination_place(statement).and_then(place_local_base)
}

/// Borrow a statement's destination without filtering projections or local/temp bases.
/// `None` means a call discards its result. This does not enumerate in-place argument effects,
/// and projection barriers remain the caller's responsibility.
pub fn statement_destination_place(statement: &MirStatement) -> Option<&MirPlace> {
    match &statement.kind {
        MirStatementKind::Assign { place, .. }
        | MirStatementKind::Construct {
            destination: place, ..
        } => Some(place),
        MirStatementKind::RuntimeCall { destination, .. }
        | MirStatementKind::Call { destination, .. } => destination.as_ref(),
    }
}

/// Clone the base of an unprojected place; `None` for a field, element, or other projection.
/// Whole-slot enumeration uses this stricter test rather than conflating a cell with its base.
pub fn place_slot_base(place: &MirPlace) -> Option<MirPlaceBase> {
    if !place.projections.is_empty() {
        return None;
    }
    Some(place.base.clone())
}

/// The base slot an operand reads, when it reads one — a bare temp or a
/// place base, projected or not (the base is read either way, matching
/// `operand_local`).
pub fn operand_slot(operand: &MirOperand) -> Option<MirPlaceBase> {
    match operand {
        MirOperand::Temp(temp) => Some(MirPlaceBase::Temp(*temp)),
        MirOperand::Place(place) => Some(place.base.clone()),
        _ => None,
    }
}

/// The base slots a statement reads, locals and temps: operand and value
/// reads, plus destination `Index`/`ProvenIndex` operands. The destination base remains a write.
/// Slot-level mirror of `statement_read_locals`, with the same exclusion
/// policy: the `TensorFill` shape-receiver first operand is not a live value
/// read.
pub fn statement_read_slots(statement: &MirStatement) -> Vec<MirPlaceBase> {
    let mut read = Vec::new();
    match &statement.kind {
        MirStatementKind::Assign { place, value } => {
            push_place_index_slots(place, &mut read);
            value_read_slots(value, &mut read);
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(place) = destination {
                push_place_index_slots(place, &mut read);
            }
            push_operand_list_slots(live_call_args(call), &mut read);
        }
        MirStatementKind::Call {
            destination, args, ..
        } => {
            if let Some(place) = destination {
                push_place_index_slots(place, &mut read);
            }
            push_operand_list_slots(args, &mut read);
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            push_place_index_slots(destination, &mut read);
            aggregate_read_slots(aggregate, &mut read);
        }
    }
    read
}

/// The base slots a terminator reads (locals and temps), including the
/// `Index`/`ProvenIndex` operands of a `TryCall` destination and error place.
pub fn terminator_read_slots(terminator: &MirTerminatorKind) -> Vec<MirPlaceBase> {
    let mut read = Vec::new();
    match terminator {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            push_operand_slots(operand, &mut read);
        }
        MirTerminatorKind::Branch { condition, .. }
        | MirTerminatorKind::Switch {
            value: condition, ..
        } => {
            push_operand_slots(condition, &mut read);
        }
        MirTerminatorKind::TryCall {
            destination,
            args,
            error_place,
            ..
        } => {
            if let Some(place) = destination {
                push_place_index_slots(place, &mut read);
            }
            push_place_index_slots(error_place, &mut read);
            push_operand_list_slots(args, &mut read);
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => {}
    }
    read
}

/// Base local of a place, ignoring projections; `None` for a temp base.
/// This does not establish that the place denotes the entire local's value.
pub fn place_local_base(place: &MirPlace) -> Option<MirLocalId> {
    match place.base {
        MirPlaceBase::Local(local) => Some(local),
        MirPlaceBase::Temp(_) => None,
    }
}

/// Base local of a normal or alternate-exit return operand, including projected places.
/// `None` for other terminators, absent normal returns, and nonlocal operands. The decomposition
/// caller must enforce any stronger whole-local output restriction.
pub fn terminator_return_local(terminator: &MirTerminatorKind) -> Option<MirLocalId> {
    match terminator {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            operand_local(operand)
        }
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Collection helpers (private to the module)
// ---------------------------------------------------------------------------

/// The call arguments that carry live value reads. `TensorFill`'s first
/// operand is a shape receiver only: the device emitters derive the output
/// extent from the destination type and consume only the scalar fill
/// operand, so a folded vacua seed used solely in this position is not a
/// live value. Every read walker (locals and slots) shares this exclusion.
fn live_call_args(call: &MirRuntimeCall) -> &[MirOperand] {
    if matches!(
        call.intrinsic,
        MirIntrinsic::Collection(MirCollectionOp::TensorFill)
    ) {
        call.args.get(1..).unwrap_or_default()
    } else {
        &call.args
    }
}

/// Collect the locals an operand reads into `out`: the base local of a place
/// operand, then locals read by its `Index`/`ProvenIndex` projections
/// (recursing through nested place operands). Temp, value, and constant
/// operands read no local. Unlike `operand_local`, which only names a base, this is the
/// recursive read-set walk. Entries are appended without deduplication.
fn push_operand_locals(operand: &MirOperand, out: &mut Vec<MirLocalId>) {
    out.extend(operand_local(operand));
    if let MirOperand::Place(place) = operand {
        push_place_index_locals(place, out);
    }
}

/// Collect the locals read by the operands of an argument list into `out`.
fn push_operand_list_locals(operands: &[MirOperand], out: &mut Vec<MirLocalId>) {
    for operand in operands {
        push_operand_locals(operand, out);
    }
}

/// Collect the locals read by a place's index projections into `out`. The
/// place's own base is NOT pushed: as a destination it is a write, and as an
/// operand `push_operand_locals` already pushed it. Field, variant field,
/// closure capture, shared-cell, lane, and matrix-cell projections address
/// storage and read nothing.
fn push_place_index_locals(place: &MirPlace, out: &mut Vec<MirLocalId>) {
    for projection in &place.projections {
        match projection {
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                push_operand_locals(operand, out);
            }
            MirProjection::Field(_)
            | MirProjection::VariantField { .. }
            | MirProjection::ClosureCapture { .. }
            | MirProjection::SharedCell
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::ComplexPart(_) => {}
        }
    }
}

/// Collect the base slots an operand reads into `out` (slot-level mirror of
/// `push_operand_locals`): a bare temp or a place base, then the slots read
/// by every `Index`/`ProvenIndex` projection of that place. Value and constant operands read
/// no slot.
fn push_operand_slots(operand: &MirOperand, out: &mut Vec<MirPlaceBase>) {
    out.extend(operand_slot(operand));
    if let MirOperand::Place(place) = operand {
        push_place_index_slots(place, out);
    }
}

/// Collect the base slots read by the operands of an argument list into
/// `out`.
fn push_operand_list_slots(operands: &[MirOperand], out: &mut Vec<MirPlaceBase>) {
    for operand in operands {
        push_operand_slots(operand, out);
    }
}

/// Collect the base slots read by a place's index projections into `out`
/// (slot-level mirror of `push_place_index_locals`). The place's own base is
/// NOT pushed: as a destination it is a write, and as an operand
/// `push_operand_slots` already pushed it.
fn push_place_index_slots(place: &MirPlace, out: &mut Vec<MirPlaceBase>) {
    for projection in &place.projections {
        match projection {
            MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
                push_operand_slots(operand, out);
            }
            MirProjection::Field(_)
            | MirProjection::VariantField { .. }
            | MirProjection::ClosureCapture { .. }
            | MirProjection::SharedCell
            | MirProjection::VectorLane(_)
            | MirProjection::MatrixCell { .. }
            | MirProjection::ComplexPart(_) => {}
        }
    }
}

/// Append covered inputs of a value, leaving value-ID expansion to the whole-body scan.
/// Closure values contribute their environment; option-chain links are not visited here.
fn value_read_locals(value: &MirValue, out: &mut Vec<MirLocalId>) {
    match &value.kind {
        MirValueKind::Operand(operand)
        | MirValueKind::Unary { operand, .. }
        | MirValueKind::TensorExtent {
            tensor: operand, ..
        } => {
            push_operand_locals(operand, out);
        }
        MirValueKind::Binary { lhs, rhs, .. } => {
            push_operand_locals(lhs, out);
            push_operand_locals(rhs, out);
        }
        MirValueKind::Option(op) => option_read_locals(op, out),
        MirValueKind::Closure(closure) => push_operand_locals(&closure.environment, out),
    }
}

/// Collect the base slots a value reads into `out` (slot-level mirror of
/// `value_read_locals`).
fn value_read_slots(value: &MirValue, out: &mut Vec<MirPlaceBase>) {
    match &value.kind {
        MirValueKind::Operand(operand)
        | MirValueKind::Unary { operand, .. }
        | MirValueKind::TensorExtent {
            tensor: operand, ..
        } => {
            push_operand_slots(operand, out);
        }
        MirValueKind::Binary { lhs, rhs, .. } => {
            push_operand_slots(lhs, out);
            push_operand_slots(rhs, out);
        }
        MirValueKind::Option(op) => option_read_slots(op, out),
        MirValueKind::Closure(closure) => push_operand_slots(&closure.environment, out),
    }
}

/// Append an option operation's base/value/fallback reads; `Chain` inspects only its base.
/// Link indexes, callees, and arguments are outside the local/slot collection policy.
fn option_read_locals(op: &MirOptionOp, out: &mut Vec<MirLocalId>) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand) => push_operand_locals(operand, out),
        MirOptionOp::Unwrap { value, .. } => push_operand_locals(value, out),
        MirOptionOp::Coalesce { value, fallback } => {
            push_operand_locals(value, out);
            push_operand_locals(fallback, out);
        }
        MirOptionOp::Chain { base, .. } => push_operand_locals(base, out),
        MirOptionOp::None => {}
    }
}

/// Collect the base slots an option operation reads into `out`
/// (slot-level mirror of `option_read_locals`).
fn option_read_slots(op: &MirOptionOp, out: &mut Vec<MirPlaceBase>) {
    match op {
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand) => push_operand_slots(operand, out),
        MirOptionOp::Unwrap { value, .. } => push_operand_slots(value, out),
        MirOptionOp::Coalesce { value, fallback } => {
            push_operand_slots(value, out);
            push_operand_slots(fallback, out);
        }
        MirOptionOp::Chain { base, .. } => push_operand_slots(base, out),
        MirOptionOp::None => {}
    }
}

/// Collect the locals an aggregate construct reads into `out` (its field
/// operands; the destination is a write).
fn aggregate_read_locals(aggregate: &MirAggregate, out: &mut Vec<MirLocalId>) {
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                let (MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand)) = item;
                push_operand_locals(operand, out);
            }
        }
        MirAggregateFields::Named(fields) => {
            for field in fields {
                push_operand_locals(&field.value, out);
            }
        }
        MirAggregateFields::Keyed(fields) => {
            for field in fields {
                push_operand_locals(&field.key, out);
                push_operand_locals(&field.value, out);
            }
        }
    }
}

/// Collect the base slots an aggregate construct reads into `out`
/// (slot-level mirror of `aggregate_read_locals`).
fn aggregate_read_slots(aggregate: &MirAggregate, out: &mut Vec<MirPlaceBase>) {
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => {
            for item in items {
                let (MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand)) = item;
                push_operand_slots(operand, out);
            }
        }
        MirAggregateFields::Named(fields) => {
            for field in fields {
                push_operand_slots(&field.value, out);
            }
        }
        MirAggregateFields::Keyed(fields) => {
            for field in fields {
                push_operand_slots(&field.key, out);
                push_operand_slots(&field.value, out);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Temp liveness (the dead fold-artifact forward trace)
// ---------------------------------------------------------------------------

/// Whether a statement is the lowered pure forward copy `Local(l) ←
/// Temp(t)` of the given temp — the only reader `temp_forward_local`
/// traces.
pub fn is_pure_temp_forward(statement: &MirStatement, temp: MirTempId) -> bool {
    let MirStatementKind::Assign { place, value } = &statement.kind else {
        return false;
    };
    if !matches!(place.base, MirPlaceBase::Local(_)) || !place.projections.is_empty() {
        return false;
    }
    matches!(&value.kind, MirValueKind::Operand(MirOperand::Temp(t)) if *t == temp)
}

/// Find the target local of exactly one bare `Local <- Temp` assignment in the whole function.
/// `None` means zero or multiple matching assignments, even if multiple copies target the same
/// local. Other reads and writes do not affect this result, and adjacency/order is not checked.
pub fn temp_forward_local(function: &MirFunction, temp: MirTempId) -> Option<MirLocalId> {
    let mut found: Option<MirLocalId> = None;
    for block in &function.blocks {
        for statement in &block.statements {
            let MirStatementKind::Assign { place, value } = &statement.kind else {
                continue;
            };
            let MirPlaceBase::Local(local) = place.base else {
                continue;
            };
            if !place.projections.is_empty() {
                continue;
            }
            let MirValueKind::Operand(MirOperand::Temp(forwarded)) = &value.kind else {
                continue;
            };
            if *forwarded != temp {
                continue;
            }
            if found.is_some() {
                return None;
            }
            found = Some(local);
        }
    }
    found
}

/// Whether a stored statement or terminator directly reads `temp` outside a pure forward copy.
/// All matching `Local <- Temp` copies are skipped, independently of whether exactly one exists;
/// callers tracing the copied value must check `temp_forward_local` separately. Unlike local/slot
/// collectors, this predicate counts callees, optional-chain links, and fill receivers, but not
/// operands embedded in conversion recovery/default metadata.
pub fn temp_directly_read(function: &MirFunction, temp: MirTempId) -> bool {
    for block in &function.blocks {
        for statement in &block.statements {
            if is_pure_temp_forward(statement, temp) {
                continue;
            }
            if statement_reads_temp(statement, temp) {
                return true;
            }
        }
        if terminator_reads_temp(&block.terminator.kind, temp) {
            return true;
        }
    }
    false
}

/// Whether a statement reads the given temp in any operand or value position,
/// or through an index operand of its destination place (the destination's
/// base slot is a write, never a read).
fn statement_reads_temp(statement: &MirStatement, temp: MirTempId) -> bool {
    match &statement.kind {
        MirStatementKind::Assign { place, value } => {
            place_index_reads_temp(place, temp) || value_reads_temp(value, temp)
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            destination
                .as_ref()
                .is_some_and(|place| place_index_reads_temp(place, temp))
                || callee_reads_temp(callee, temp)
                || operand_list_reads_temp(args, temp)
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            destination
                .as_ref()
                .is_some_and(|place| place_index_reads_temp(place, temp))
                || operand_list_reads_temp(&call.args, temp)
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => place_index_reads_temp(destination, temp) || aggregate_reads_temp(aggregate, temp),
    }
}

/// Whether an aggregate construct reads the given temp (its field operands;
/// the destination is a write). Every field shape counts, including ordered
/// spreads and keyed keys.
fn aggregate_reads_temp(aggregate: &MirAggregate, temp: MirTempId) -> bool {
    match &aggregate.fields {
        MirAggregateFields::Ordered(items) => items
            .iter()
            .any(|item| aggregate_item_reads_temp(item, temp)),
        MirAggregateFields::Named(fields) => fields
            .iter()
            .any(|field| operand_reads_temp(&field.value, temp)),
        MirAggregateFields::Keyed(fields) => fields.iter().any(|field| {
            operand_reads_temp(&field.key, temp) || operand_reads_temp(&field.value, temp)
        }),
    }
}

/// Whether one ordered aggregate item reads the given temp.
fn aggregate_item_reads_temp(item: &MirAggregateItem, temp: MirTempId) -> bool {
    match item {
        MirAggregateItem::Operand(operand) | MirAggregateItem::Spread(operand) => {
            operand_reads_temp(operand, temp)
        }
    }
}

/// Whether a value reads the given temp, over every value shape (plain and
/// unary/binary operands, tensor extents, option operations, and closure
/// environments).
fn value_reads_temp(value: &MirValue, temp: MirTempId) -> bool {
    match &value.kind {
        MirValueKind::Operand(operand) | MirValueKind::Unary { operand, .. } => {
            operand_reads_temp(operand, temp)
        }
        MirValueKind::Closure(closure) => operand_reads_temp(&closure.environment, temp),
        MirValueKind::Binary { lhs, rhs, .. } => {
            operand_reads_temp(lhs, temp) || operand_reads_temp(rhs, temp)
        }
        MirValueKind::Option(op) => option_reads_temp(op, temp),
        MirValueKind::TensorExtent { tensor, .. } => operand_reads_temp(tensor, temp),
    }
}

/// Whether an option operation reads the given temp, including the operands
/// carried by an optional-chain link.
fn option_reads_temp(op: &MirOptionOp, temp: MirTempId) -> bool {
    match op {
        MirOptionOp::None => false,
        MirOptionOp::Some(operand)
        | MirOptionOp::IsNil(operand)
        | MirOptionOp::IsNotNil(operand) => operand_reads_temp(operand, temp),
        MirOptionOp::Unwrap { value, .. } => operand_reads_temp(value, temp),
        MirOptionOp::Coalesce { value, fallback } => {
            operand_reads_temp(value, temp) || operand_reads_temp(fallback, temp)
        }
        MirOptionOp::Chain { base, link } => {
            operand_reads_temp(base, temp) || option_chain_link_reads_temp(link, temp)
        }
    }
}

/// Whether an optional-chain link reads the given temp — an index operand or
/// a link call's callee/arguments.
fn option_chain_link_reads_temp(link: &MirOptionChainLink, temp: MirTempId) -> bool {
    match link {
        MirOptionChainLink::Field(_) | MirOptionChainLink::VariantField { .. } => false,
        MirOptionChainLink::Index(index) => operand_reads_temp(index, temp),
        MirOptionChainLink::Call { callee, args } => {
            callee_reads_temp(callee, temp) || operand_list_reads_temp(args, temp)
        }
    }
}

/// Whether a terminator reads the given temp, including index operands of a
/// `TryCall` destination and error place.
fn terminator_reads_temp(terminator: &MirTerminatorKind, temp: MirTempId) -> bool {
    match terminator {
        MirTerminatorKind::Return(Some(operand)) | MirTerminatorKind::ReturnError(operand) => {
            operand_reads_temp(operand, temp)
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            destination
                .as_ref()
                .is_some_and(|place| place_index_reads_temp(place, temp))
                || place_index_reads_temp(error_place, temp)
                || callee_reads_temp(callee, temp)
                || operand_list_reads_temp(args, temp)
        }
        MirTerminatorKind::Return(None)
        | MirTerminatorKind::ReturnThread
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => false,
        MirTerminatorKind::Branch { condition, .. } => operand_reads_temp(condition, temp),
        MirTerminatorKind::Switch { value, .. } => operand_reads_temp(value, temp),
    }
}

/// Whether a call target reads the given temp: a closure carries its
/// environment operand and a first-class callee is itself an operand.
/// Symbolic function/definition callees read nothing.
fn callee_reads_temp(callee: &MirCallee, temp: MirTempId) -> bool {
    match callee {
        MirCallee::Function(_) | MirCallee::Definition { .. } => false,
        MirCallee::Closure(closure) => operand_reads_temp(&closure.environment, temp),
        MirCallee::Value(operand) => operand_reads_temp(operand, temp),
    }
}

/// Whether any operand in a call/projection argument list reads the given
/// temp.
fn operand_list_reads_temp(operands: &[MirOperand], temp: MirTempId) -> bool {
    operands
        .iter()
        .any(|operand| operand_reads_temp(operand, temp))
}

/// Whether a place's index projections read the given temp. Field, variant
/// field, closure capture, shared-cell, lane, and matrix-cell projections
/// address storage and add no reads; both `Index` and `ProvenIndex` carry live operands.
/// Nested places recurse through `operand_reads_temp`.
fn place_index_reads_temp(place: &MirPlace, temp: MirTempId) -> bool {
    place.projections.iter().any(|projection| match projection {
        MirProjection::Index(operand) | MirProjection::ProvenIndex(operand) => {
            operand_reads_temp(operand, temp)
        }
        MirProjection::Field(_)
        | MirProjection::VariantField { .. }
        | MirProjection::ClosureCapture { .. }
        | MirProjection::SharedCell
        | MirProjection::VectorLane(_)
        | MirProjection::MatrixCell { .. }
        | MirProjection::ComplexPart(_) => false,
    })
}

/// Whether an operand reads the given temp: a bare temp, a place whose base
/// is the temp, or a place whose index projections read it. A value id was
/// already scanned at its defining statement; a constant reads nothing.
fn operand_reads_temp(operand: &MirOperand, temp: MirTempId) -> bool {
    match operand {
        MirOperand::Temp(t) => *t == temp,
        MirOperand::Place(place) => {
            matches!(place.base, MirPlaceBase::Temp(t) if t == temp)
                || place_index_reads_temp(place, temp)
        }
        MirOperand::Value(_) | MirOperand::Constant(_) => false,
    }
}

#[cfg(test)]
#[path = "read_analysis_test.rs"]
mod tests;
