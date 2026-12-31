//! Eligibility analysis for scalar replacement of nonescaping local two-integer records.
//!
//! WHY: Issue #234 measured that constructing and immediately summing a fresh two-integer
//! record (`Pair { a, b }; p.a + p.b`) allocates a heap record on every iteration. This
//! private analysis proves when a straight-line constructor and its uses can be lowered as
//! two scalar values without changing observable behavior, evaluation order, or traps.
//! Code generation consumes [`find_eligible_pairs`] via [`ScalarPairPlan`] in `lower.rs`.
//!
//! EDGE: `StructMeta::order` defines the evaluation order performed by `named_aggregate`.
//! [`EligiblePair::fields`] is returned in that schema order, and [`ScalarPairPlan`] snapshots
//! both field operands at [`EligiblePair::construct_stmt_idx`] rather than lazily re-reading them
//! at field-read sites (which would break fallible initializers or later mutations of source
//! locals).

use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_mir_core::visit::{MirVisitor, terminator_successors, walk_operand, walk_place};
use radix_mir_core::{
    MirAggregateFields, MirAggregateKind, MirBlock, MirBlockId, MirCallee, MirFunction,
    MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirPlaceBase, MirStatement, MirStatementKind,
    MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValueId, MirValueKind,
};
use radix_types::{NumericWidth, Primitive, Type, TypeTable};

use super::{StructMeta, resolve};

/// Function-scoped storage slot identity (`Eq + Hash + Copy` mirror of `MirPlaceBase`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum SlotId {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl SlotId {
    fn from_base(base: &MirPlaceBase) -> Self {
        match base {
            MirPlaceBase::Local(id) => Self::Local(*id),
            MirPlaceBase::Temp(id) => Self::Temp(*id),
        }
    }

    fn is_temp(self) -> bool {
        matches!(self, Self::Temp(_))
    }
}

/// Why a `Construct` statement is ineligible for scalar replacement of a local
/// two-integer record.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairRejectReason {
    /// Function is async or a generator (frames may suspend or retain locals).
    AsyncOrGeneratorFunction,
    /// Function declares an alternate-exit error type.
    FailableFunction,
    /// Statement is not a `Construct`, or aggregate is not a nominal `Struct` with `Named` fields.
    NotNamedStruct,
    /// Struct metadata or slot types are missing, applied/generic, or mismatched.
    UnsupportedSchema,
    /// Record does not have exactly two declared fields.
    NotTwoFields,
    /// A field is not a supported non-wide scalar integer.
    NonIntegerField,
    /// Constructor omits a declared field, duplicates a field, or supplies an unknown field.
    IncompleteOrDuplicateFields,
    /// Constructor destination is projected rather than a whole slot.
    InvalidDestination,
    /// A tracked slot is a function parameter or is written more than once.
    ReassignedOrParameterSlot,
    /// Construct block is not a straight-line entry block ending in `Return` with no predecessors.
    NonStraightLineCfg,
    /// A recovery-capable conversion or control/fault boundary appears in the live window.
    RecoveryAmbiguity,
    /// Record is copied into another binding/aggregate/field, or an alias escapes.
    Aliasing,
    /// Record is compared, type-checked, duplicated, or used in an option op.
    IdentityObservation,
    /// Record or one of its fields is written after construction.
    Mutation,
    /// Record is passed as an argument or callee of a call or runtime call.
    CallWithRecord,
    /// Record is returned from the function (normal or error exit).
    ReturnOfRecord,
    /// Record is captured by a closure environment, closure value, or host lane launch.
    ClosureCapture,
    /// Record is formatted, displayed, viewed as text bytes, or converted.
    DisplayOrConversion,
    /// Record is referenced in another block or in an unhandled statement, terminator, value, or projection.
    UnknownUse,
}

/// One proven integer field slot of an eligible pair record.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EligiblePairField {
    /// Zero-based position in `StructMeta::order`.
    pub(crate) slot_index: usize,
    /// Interned declared field name.
    pub(crate) name: Symbol,
    /// Field MIR/semantic type (proven non-wide scalar integer).
    pub(crate) ty: MirType,
    /// Operand evaluated at `construct_stmt_idx` in `StructMeta::order` order.
    pub(crate) operand: MirOperand,
}

/// One proven direct read of a field from [`EligiblePair::carrier`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PairFieldRead {
    /// Statement index in `block.statements`, or `None` for the `Return` terminator.
    pub(crate) stmt_idx: Option<usize>,
    /// Slot index (`0` or `1`) in [`EligiblePair::fields`].
    pub(crate) slot_index: usize,
    /// Interned field symbol read at this site.
    pub(crate) field: Symbol,
}

/// Proof that one `Construct` statement produces a nonescaping local two-integer record
/// whose only observations are direct reads of its two declared integer fields.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EligiblePair {
    /// Straight-line entry block holding construction and every use.
    pub(crate) block: MirBlockId,
    /// Index of the `Construct` statement in `block.statements`.
    pub(crate) construct_stmt_idx: usize,
    /// Nominal struct `DefId` matching both `MirAggregateKind::Struct` and `aggregate.ty`.
    pub(crate) struct_def: DefId,
    /// Concrete record type.
    pub(crate) record_ty: MirType,
    /// Destination slot of the `Construct` statement.
    pub(crate) construct_dest: SlotId,
    /// Ordered single-use temporary move statement indices strictly before `carrier`.
    pub(crate) move_stmts: Vec<usize>,
    /// Final single-definition slot on which every direct field read occurs.
    pub(crate) carrier: SlotId,
    /// Field operands in `StructMeta::order` evaluation order (matching `named_aggregate`).
    pub(crate) fields: [EligiblePairField; 2],
    /// Every direct field read of `carrier`.
    pub(crate) field_reads: Vec<PairFieldRead>,
    /// Last statement index reading a field, or `None` if reads only occur in `Return`.
    pub(crate) last_use_stmt_idx: Option<usize>,
    /// Whether the `Return` terminator reads a field of `carrier` directly.
    pub(crate) read_in_return: bool,
    /// Whether the supplied `Named` field list matched `StructMeta::order`.
    pub(crate) source_order_matches_schema: bool,
}

/// Per-function lowering plan for eligible nonescaping local two-integer records.
#[derive(Default)]
pub(crate) struct ScalarPairPlan {
    /// Eligible constructions keyed by `construct_stmt_idx` in block 0.
    constructs: FxHashMap<usize, EligiblePair>,
    /// Single-use compiler `Temp` move statements eliminated by scalar forwarding.
    move_stmts: FxHashSet<usize>,
    /// Carrier slots whose direct field reads are forwarded from snapshotted SSA values.
    carriers: FxHashSet<SlotId>,
}

impl ScalarPairPlan {
    /// Build a disjoint lowering plan for all eligible pairs in `function`.
    pub(crate) fn for_function(
        function: &MirFunction,
        types: &TypeTable,
        structs: &StructMeta,
    ) -> Self {
        let mut plan = Self::default();
        for pair in find_eligible_pairs(function, types, structs) {
            if plan.carriers.contains(&pair.carrier)
                || plan.constructs.contains_key(&pair.construct_stmt_idx)
                || plan.move_stmts.contains(&pair.construct_stmt_idx)
                || pair
                    .move_stmts
                    .iter()
                    .any(|idx| plan.constructs.contains_key(idx) || plan.move_stmts.contains(idx))
            {
                continue;
            }
            plan.carriers.insert(pair.carrier);
            plan.move_stmts.extend(pair.move_stmts.iter().copied());
            plan.constructs.insert(pair.construct_stmt_idx, pair);
        }
        plan
    }

    /// Return the eligible pair whose `Construct` sits at `stmt_idx` in block 0.
    pub(crate) fn construct_at(&self, stmt_idx: usize) -> Option<&EligiblePair> {
        self.constructs.get(&stmt_idx)
    }

    /// Whether `stmt_idx` in block 0 is a single-use temp move eliminated by this plan.
    pub(crate) fn is_move_stmt(&self, stmt_idx: usize) -> bool {
        self.move_stmts.contains(&stmt_idx)
    }
}

/// Return all eligible local two-integer record constructions in `function`.
pub(crate) fn find_eligible_pairs(
    function: &MirFunction,
    types: &TypeTable,
    structs: &StructMeta,
) -> Vec<EligiblePair> {
    let mut eligible = Vec::new();
    let Some(entry) = function.blocks.first() else {
        return eligible;
    };
    for (stmt_idx, stmt) in entry.statements.iter().enumerate() {
        if matches!(stmt.kind, MirStatementKind::Construct { .. })
            && let Ok(pair) = analyze_construct(function, types, structs, 0, stmt_idx)
        {
            eligible.push(pair);
        }
    }
    eligible
}

/// Analyze one `Construct` statement inside `function` for eligibility as a
/// nonescaping local two-integer record.
pub(crate) fn analyze_construct(
    function: &MirFunction,
    types: &TypeTable,
    structs: &StructMeta,
    block_idx: usize,
    construct_stmt_idx: usize,
) -> Result<EligiblePair, PairRejectReason> {
    if function.is_async || function.is_generator {
        return Err(PairRejectReason::AsyncOrGeneratorFunction);
    }
    if function.error_ty.is_some() {
        return Err(PairRejectReason::FailableFunction);
    }
    let Some(block) = function.blocks.get(block_idx) else {
        return Err(PairRejectReason::NonStraightLineCfg);
    };
    let Some(stmt) = block.statements.get(construct_stmt_idx) else {
        return Err(PairRejectReason::NotNamedStruct);
    };
    let MirStatementKind::Construct {
        destination,
        aggregate,
    } = &stmt.kind
    else {
        return Err(PairRejectReason::NotNamedStruct);
    };
    let (struct_def, fields, source_order_matches_schema) =
        validate_aggregate_schema(types, structs, aggregate)?;
    if !destination.projections.is_empty() {
        return Err(PairRejectReason::InvalidDestination);
    }
    check_straight_line_entry_cfg(function, block_idx, block)?;

    let construct_dest = SlotId::from_base(&destination.base);
    let params: FxHashSet<MirLocalId> = function.params.iter().map(|p| p.local).collect();
    let slot_types = collect_slot_types(function);
    let fn_stats = FunctionSlotStats::collect(function, block_idx);

    validate_single_def_slot(
        construct_dest,
        struct_def,
        types,
        &params,
        &slot_types,
        &fn_stats,
    )?;
    if aggregate_mentions_slot(aggregate, construct_dest) {
        return Err(PairRejectReason::UnknownUse);
    }

    let field_syms = [fields[0].name, fields[1].name];
    let chain_ctx = ChainCtx {
        block,
        struct_def,
        types,
        params: &params,
        slot_types: &slot_types,
        fn_stats: &fn_stats,
    };
    let chain = follow_temp_move_chain(&chain_ctx, construct_stmt_idx, construct_dest)?;
    check_move_values_unused(block, &chain.move_value_defs)?;

    let (field_reads, last_use_stmt_idx, read_in_return) =
        validate_carrier_uses(block, chain.carrier, chain.carrier_def_idx, field_syms)?;
    if field_reads.is_empty() {
        return Err(PairRejectReason::UnknownUse);
    }

    let end_stmt_idx = if read_in_return {
        block.statements.len().saturating_sub(1)
    } else {
        last_use_stmt_idx.unwrap_or(construct_stmt_idx)
    };
    check_no_recovery_ambiguity(block, construct_stmt_idx, end_stmt_idx)?;

    Ok(EligiblePair {
        block: block.id,
        construct_stmt_idx,
        struct_def,
        record_ty: aggregate.ty,
        construct_dest,
        move_stmts: chain.move_stmts,
        carrier: chain.carrier,
        fields,
        field_reads,
        last_use_stmt_idx,
        read_in_return,
        source_order_matches_schema,
    })
}

/// Only fixed-width non-wide trapping integers and bare `int`/`signed` qualify as
/// scalar slots. Wide integers, `inf`, `u64` bit-pattern slots, decimals, floats,
/// optionals, and non-scalar types are excluded.
fn is_supported_int_field(types: &TypeTable, ty: MirType) -> bool {
    matches!(
        resolve(types, ty.semantic_id()),
        Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(
                Primitive::Int,
                NumericWidth::I8
                    | NumericWidth::I16
                    | NumericWidth::I32
                    | NumericWidth::I64
                    | NumericWidth::U8
                    | NumericWidth::U16
                    | NumericWidth::U32,
            )
    )
}

fn validate_aggregate_schema(
    types: &TypeTable,
    structs: &StructMeta,
    aggregate: &radix_mir_core::MirAggregate,
) -> Result<(DefId, [EligiblePairField; 2], bool), PairRejectReason> {
    let MirAggregateKind::Struct(def) = aggregate.kind else {
        return Err(PairRejectReason::NotNamedStruct);
    };
    let MirAggregateFields::Named(supplied) = &aggregate.fields else {
        return Err(PairRejectReason::NotNamedStruct);
    };
    match resolve(types, aggregate.ty.semantic_id()) {
        Type::Struct(ty_def) if *ty_def == def => {}
        _ => return Err(PairRejectReason::UnsupportedSchema),
    }
    let Some(order) = structs.order.get(&def) else {
        return Err(PairRejectReason::UnsupportedSchema);
    };
    let Some(schema_fields) = structs.fields.get(&def) else {
        return Err(PairRejectReason::UnsupportedSchema);
    };
    if order.len() != 2 {
        return Err(PairRejectReason::NotTwoFields);
    }
    if order[0] == order[1] || schema_fields.len() != 2 {
        return Err(PairRejectReason::UnsupportedSchema);
    }
    let Some(&f0_ty) = schema_fields.get(&order[0]) else {
        return Err(PairRejectReason::UnsupportedSchema);
    };
    let Some(&f1_ty) = schema_fields.get(&order[1]) else {
        return Err(PairRejectReason::UnsupportedSchema);
    };
    if !is_supported_int_field(types, f0_ty) || !is_supported_int_field(types, f1_ty) {
        return Err(PairRejectReason::NonIntegerField);
    }
    if supplied.len() != 2 {
        return Err(PairRejectReason::IncompleteOrDuplicateFields);
    }
    let f0_op = find_unique_named_operand(supplied, order[0])
        .ok_or(PairRejectReason::IncompleteOrDuplicateFields)?;
    let f1_op = find_unique_named_operand(supplied, order[1])
        .ok_or(PairRejectReason::IncompleteOrDuplicateFields)?;
    let source_order_matches_schema = supplied[0].name == order[0] && supplied[1].name == order[1];
    Ok((
        def,
        [
            EligiblePairField {
                slot_index: 0,
                name: order[0],
                ty: f0_ty,
                operand: f0_op.clone(),
            },
            EligiblePairField {
                slot_index: 1,
                name: order[1],
                ty: f1_ty,
                operand: f1_op.clone(),
            },
        ],
        source_order_matches_schema,
    ))
}

fn find_unique_named_operand(
    supplied: &[radix_mir_core::MirNamedOperand],
    name: Symbol,
) -> Option<&MirOperand> {
    let mut found = supplied.iter().filter(|item| item.name == name);
    let first = found.next()?;
    found.next().is_none().then_some(&first.value)
}

fn check_straight_line_entry_cfg(
    function: &MirFunction,
    block_idx: usize,
    block: &MirBlock,
) -> Result<(), PairRejectReason> {
    if block_idx != 0 {
        return Err(PairRejectReason::NonStraightLineCfg);
    }
    if !matches!(block.terminator.kind, MirTerminatorKind::Return(_)) {
        return Err(PairRejectReason::NonStraightLineCfg);
    }
    for other in &function.blocks {
        if terminator_successors(&other.terminator.kind).contains(&block.id) {
            return Err(PairRejectReason::NonStraightLineCfg);
        }
    }
    Ok(())
}

fn collect_slot_types(function: &MirFunction) -> FxHashMap<SlotId, MirType> {
    let mut types = FxHashMap::default();
    for param in &function.params {
        types.insert(SlotId::Local(param.local), param.ty);
    }
    for local in &function.locals {
        types.insert(SlotId::Local(local.id), local.ty);
    }
    for temp in &function.temps {
        types.insert(SlotId::Temp(temp.id), temp.ty);
    }
    types
}

#[derive(Default)]
struct FunctionSlotStats {
    writes: FxHashMap<SlotId, usize>,
    projected_writes: FxHashSet<SlotId>,
    other_block_mentions: FxHashSet<SlotId>,
}

impl FunctionSlotStats {
    fn collect(function: &MirFunction, target_block_idx: usize) -> Self {
        let mut stats = Self::default();
        for (idx, block) in function.blocks.iter().enumerate() {
            for stmt in &block.statements {
                stats.record_stmt_write(stmt);
                if idx != target_block_idx {
                    let mut visitor = OtherBlockCollector {
                        mentions: &mut stats.other_block_mentions,
                    };
                    visitor.visit_stmt(stmt);
                }
            }
            if let MirTerminatorKind::TryCall {
                destination,
                error_place,
                ..
            } = &block.terminator.kind
            {
                if let Some(dest) = destination {
                    stats.record_write(dest);
                }
                stats.record_write(error_place);
            }
            if idx != target_block_idx {
                let mut visitor = OtherBlockCollector {
                    mentions: &mut stats.other_block_mentions,
                };
                visitor.visit_terminator(&block.terminator);
            }
        }
        stats
    }

    fn record_stmt_write(&mut self, stmt: &MirStatement) {
        let dest = match &stmt.kind {
            MirStatementKind::Assign { place, .. }
            | MirStatementKind::Construct {
                destination: place, ..
            } => Some(place),
            MirStatementKind::Call { destination, .. }
            | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
        };
        if let Some(place) = dest {
            self.record_write(place);
        }
    }

    fn record_write(&mut self, place: &MirPlace) {
        let slot = SlotId::from_base(&place.base);
        if place.projections.is_empty() {
            *self.writes.entry(slot).or_insert(0) += 1;
        } else {
            self.projected_writes.insert(slot);
        }
    }
}

struct OtherBlockCollector<'a> {
    mentions: &'a mut FxHashSet<SlotId>,
}

impl MirVisitor for OtherBlockCollector<'_> {
    fn visit_place(&mut self, place: &MirPlace) {
        self.mentions.insert(SlotId::from_base(&place.base));
        walk_place(self, place);
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(id) = operand {
            self.mentions.insert(SlotId::Temp(*id));
        }
        walk_operand(self, operand);
    }
}

fn validate_single_def_slot(
    slot: SlotId,
    struct_def: DefId,
    types: &TypeTable,
    params: &FxHashSet<MirLocalId>,
    slot_types: &FxHashMap<SlotId, MirType>,
    stats: &FunctionSlotStats,
) -> Result<(), PairRejectReason> {
    if let SlotId::Local(id) = slot
        && params.contains(&id)
    {
        return Err(PairRejectReason::ReassignedOrParameterSlot);
    }
    let Some(&slot_ty) = slot_types.get(&slot) else {
        return Err(PairRejectReason::UnsupportedSchema);
    };
    match resolve(types, slot_ty.semantic_id()) {
        Type::Struct(def) if *def == struct_def => {}
        _ => return Err(PairRejectReason::UnsupportedSchema),
    }
    if stats.projected_writes.contains(&slot) {
        return Err(PairRejectReason::Mutation);
    }
    if stats.writes.get(&slot).copied().unwrap_or(0) != 1 {
        return Err(PairRejectReason::ReassignedOrParameterSlot);
    }
    if stats.other_block_mentions.contains(&slot) {
        return Err(PairRejectReason::UnknownUse);
    }
    Ok(())
}

struct SlotMentionCheck {
    target: SlotId,
    count: usize,
}

impl MirVisitor for SlotMentionCheck {
    fn visit_place(&mut self, place: &MirPlace) {
        if SlotId::from_base(&place.base) == self.target {
            self.count += 1;
        }
        walk_place(self, place);
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Temp(id) = operand
            && SlotId::Temp(*id) == self.target
        {
            self.count += 1;
        }
        walk_operand(self, operand);
    }
}

fn stmt_mention_count(stmt: &MirStatement, target: SlotId) -> usize {
    let mut check = SlotMentionCheck { target, count: 0 };
    check.visit_stmt(stmt);
    check.count
}

fn term_mention_count(term: &MirTerminator, target: SlotId) -> usize {
    let mut check = SlotMentionCheck { target, count: 0 };
    check.visit_terminator(term);
    check.count
}

fn aggregate_mentions_slot(aggregate: &radix_mir_core::MirAggregate, target: SlotId) -> bool {
    let mut check = SlotMentionCheck { target, count: 0 };
    check.visit_aggregate(aggregate);
    check.count != 0
}

fn unprojected_operand_slot(operand: &MirOperand) -> Option<SlotId> {
    match operand {
        MirOperand::Temp(id) => Some(SlotId::Temp(*id)),
        MirOperand::Place(place) if place.projections.is_empty() => {
            Some(SlotId::from_base(&place.base))
        }
        MirOperand::Place(_) | MirOperand::Value(_) | MirOperand::Constant(_) => None,
    }
}

struct MoveChain {
    carrier: SlotId,
    carrier_def_idx: usize,
    move_stmts: Vec<usize>,
    move_value_defs: Vec<(usize, MirValueId)>,
}

struct ChainCtx<'a> {
    block: &'a MirBlock,
    struct_def: DefId,
    types: &'a TypeTable,
    params: &'a FxHashSet<MirLocalId>,
    slot_types: &'a FxHashMap<SlotId, MirType>,
    fn_stats: &'a FunctionSlotStats,
}

/// Follow single-use compiler `Temp` moves from `construct_dest` to the canonical carrier.
/// Stops at the first `Local` (never following user-level `Local -> Local` or `Local -> Temp`
/// copies, which are rejected as aliasing or with the copy's specific escaping reason).
fn follow_temp_move_chain(
    ctx: &ChainCtx<'_>,
    construct_stmt_idx: usize,
    construct_dest: SlotId,
) -> Result<MoveChain, PairRejectReason> {
    let block = ctx.block;
    let mut cur = construct_dest;
    let mut cur_def_idx = construct_stmt_idx;
    let mut seen = FxHashSet::default();
    seen.insert(cur);
    let mut move_stmts = Vec::new();
    let mut move_value_defs = Vec::new();

    loop {
        if block.statements[..cur_def_idx]
            .iter()
            .any(|s| stmt_mention_count(s, cur) != 0)
        {
            return Err(PairRejectReason::UnknownUse);
        }
        if !cur.is_temp() {
            break;
        }
        let mut later_mentions: Vec<(usize, usize)> = Vec::new();
        for (idx, stmt) in block.statements.iter().enumerate().skip(cur_def_idx + 1) {
            let count = stmt_mention_count(stmt, cur);
            if count != 0 {
                later_mentions.push((idx, count));
            }
        }
        let term_count = term_mention_count(&block.terminator, cur);
        if later_mentions.len() != 1 || later_mentions[0].1 != 1 || term_count != 0 {
            break;
        }
        let move_idx = later_mentions[0].0;
        let MirStatementKind::Assign { place, value } = &block.statements[move_idx].kind else {
            break;
        };
        let MirValueKind::Operand(operand) = &value.kind else {
            break;
        };
        if unprojected_operand_slot(operand) != Some(cur) {
            break;
        }
        if !place.projections.is_empty() {
            return Err(PairRejectReason::Aliasing);
        }
        let next = SlotId::from_base(&place.base);
        if seen.contains(&next) {
            return Err(PairRejectReason::Aliasing);
        }
        if block.statements[..move_idx]
            .iter()
            .any(|s| stmt_mention_count(s, next) != 0)
        {
            return Err(PairRejectReason::UnknownUse);
        }
        validate_single_def_slot(
            next,
            ctx.struct_def,
            ctx.types,
            ctx.params,
            ctx.slot_types,
            ctx.fn_stats,
        )?;
        seen.insert(next);
        move_stmts.push(move_idx);
        move_value_defs.push((move_idx, value.id));
        cur = next;
        cur_def_idx = move_idx;
    }

    Ok(MoveChain {
        carrier: cur,
        carrier_def_idx: cur_def_idx,
        move_stmts,
        move_value_defs,
    })
}

#[derive(Default)]
struct ValueMentionCheck {
    target: Option<MirValueId>,
    found: bool,
}

impl MirVisitor for ValueMentionCheck {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Value(id) = operand
            && self.target == Some(*id)
        {
            self.found = true;
        }
        walk_operand(self, operand);
    }
}

fn stmt_mentions_value(stmt: &MirStatement, target: MirValueId) -> bool {
    let mut check = ValueMentionCheck {
        target: Some(target),
        found: false,
    };
    check.visit_stmt(stmt);
    check.found
}

fn term_mentions_value(term: &MirTerminator, target: MirValueId) -> bool {
    let mut check = ValueMentionCheck {
        target: Some(target),
        found: false,
    };
    check.visit_terminator(term);
    check.found
}

fn check_move_values_unused(
    block: &MirBlock,
    move_value_defs: &[(usize, MirValueId)],
) -> Result<(), PairRejectReason> {
    for &(def_idx, val_id) in move_value_defs {
        let mut redefined = false;
        for stmt in block.statements.iter().skip(def_idx + 1) {
            if let MirStatementKind::Assign { value, .. } = &stmt.kind
                && value.id == val_id
            {
                if stmt_mentions_value(stmt, val_id) {
                    let mut visited = FxHashSet::default();
                    return Err(classify_stmt_value_use(block, stmt, val_id, &mut visited));
                }
                redefined = true;
                break;
            }
            if stmt_mentions_value(stmt, val_id) {
                let mut visited = FxHashSet::default();
                return Err(classify_stmt_value_use(block, stmt, val_id, &mut visited));
            }
        }
        if !redefined && term_mentions_value(&block.terminator, val_id) {
            return Err(classify_term_value_use(&block.terminator, val_id));
        }
    }
    Ok(())
}

fn operand_is_direct_field_read(
    operand: &MirOperand,
    carrier: SlotId,
    field_syms: [Symbol; 2],
) -> Option<(usize, Symbol)> {
    let MirOperand::Place(place) = operand else {
        return None;
    };
    if SlotId::from_base(&place.base) != carrier {
        return None;
    }
    let [radix_mir_core::MirProjection::Field(sym)] = place.projections.as_slice() else {
        return None;
    };
    if *sym == field_syms[0] {
        Some((0, *sym))
    } else if *sym == field_syms[1] {
        Some((1, *sym))
    } else {
        None
    }
}

fn validate_carrier_uses(
    block: &MirBlock,
    carrier: SlotId,
    carrier_def_idx: usize,
    field_syms: [Symbol; 2],
) -> Result<(Vec<PairFieldRead>, Option<usize>, bool), PairRejectReason> {
    let mut reads = Vec::new();
    let mut last_use_stmt_idx = None;
    let mut visited = FxHashSet::default();
    visited.insert(carrier);

    for (stmt_idx, stmt) in block
        .statements
        .iter()
        .enumerate()
        .skip(carrier_def_idx + 1)
    {
        let total = stmt_mention_count(stmt, carrier);
        if total == 0 {
            continue;
        }
        let allowed_reads = match_allowed_stmt_field_reads(stmt, stmt_idx, carrier, field_syms);
        if let Some(stmt_reads) = allowed_reads
            && stmt_reads.len() == total
        {
            reads.extend(stmt_reads);
            last_use_stmt_idx = Some(stmt_idx);
            continue;
        }
        return Err(classify_stmt_slot_use(
            block,
            stmt_idx,
            stmt,
            carrier,
            &mut visited,
        ));
    }

    let term_total = term_mention_count(&block.terminator, carrier);
    let mut read_in_return = false;
    if term_total != 0 {
        if let MirTerminatorKind::Return(Some(operand)) = &block.terminator.kind
            && term_total == 1
            && let Some((slot_index, field)) =
                operand_is_direct_field_read(operand, carrier, field_syms)
        {
            reads.push(PairFieldRead {
                stmt_idx: None,
                slot_index,
                field,
            });
            read_in_return = true;
        } else {
            return Err(classify_term_slot_use(&block.terminator, carrier));
        }
    }

    Ok((reads, last_use_stmt_idx, read_in_return))
}

fn match_allowed_stmt_field_reads(
    stmt: &MirStatement,
    stmt_idx: usize,
    carrier: SlotId,
    field_syms: [Symbol; 2],
) -> Option<Vec<PairFieldRead>> {
    match &stmt.kind {
        MirStatementKind::Assign { value, .. } => match &value.kind {
            MirValueKind::Operand(op) | MirValueKind::Unary { operand: op, .. } => {
                let (slot_index, field) = operand_is_direct_field_read(op, carrier, field_syms)?;
                Some(vec![PairFieldRead {
                    stmt_idx: Some(stmt_idx),
                    slot_index,
                    field,
                }])
            }
            MirValueKind::Binary { lhs, rhs, .. } => {
                let mut found = Vec::with_capacity(2);
                if let Some((slot_index, field)) =
                    operand_is_direct_field_read(lhs, carrier, field_syms)
                {
                    found.push(PairFieldRead {
                        stmt_idx: Some(stmt_idx),
                        slot_index,
                        field,
                    });
                }
                if let Some((slot_index, field)) =
                    operand_is_direct_field_read(rhs, carrier, field_syms)
                {
                    found.push(PairFieldRead {
                        stmt_idx: Some(stmt_idx),
                        slot_index,
                        field,
                    });
                }
                (!found.is_empty()).then_some(found)
            }
            MirValueKind::Closure(_)
            | MirValueKind::Option(_)
            | MirValueKind::TensorExtent { .. } => None,
        },
        MirStatementKind::RuntimeCall { call, .. } => {
            let MirIntrinsic::Convert(conv) = &call.intrinsic else {
                return None;
            };
            if conv.recovery.is_some()
                || conv.recovery_block.is_some()
                || !conv.struct_defaults.is_empty()
            {
                return None;
            }
            let mut found = Vec::new();
            for arg in &call.args {
                if let Some((slot_index, field)) =
                    operand_is_direct_field_read(arg, carrier, field_syms)
                {
                    found.push(PairFieldRead {
                        stmt_idx: Some(stmt_idx),
                        slot_index,
                        field,
                    });
                }
            }
            (!found.is_empty()).then_some(found)
        }
        MirStatementKind::Call { .. } | MirStatementKind::Construct { .. } => None,
    }
}

fn check_no_recovery_ambiguity(
    block: &MirBlock,
    start_stmt_idx: usize,
    end_stmt_idx: usize,
) -> Result<(), PairRejectReason> {
    if block.statements.is_empty() {
        return Ok(());
    }
    let last = end_stmt_idx.min(block.statements.len() - 1);
    for stmt in &block.statements[start_stmt_idx..=last] {
        if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
            match &call.intrinsic {
                MirIntrinsic::Convert(conv)
                    if conv.recovery.is_some() || conv.recovery_block.is_some() =>
                {
                    return Err(PairRejectReason::RecoveryAmbiguity);
                }
                MirIntrinsic::DeviceBlock(_)
                | MirIntrinsic::Suspend
                | MirIntrinsic::EligibilityScope(_) => {
                    return Err(PairRejectReason::RecoveryAmbiguity);
                }
                _ => {}
            }
        }
    }
    Ok(())
}

fn operand_mentions_slot(op: &MirOperand, target: SlotId) -> bool {
    let mut check = SlotMentionCheck { target, count: 0 };
    check.visit_operand(op);
    check.count != 0
}

fn operand_mentions_value(op: &MirOperand, target: MirValueId) -> bool {
    let mut check = ValueMentionCheck {
        target: Some(target),
        found: false,
    };
    check.visit_operand(op);
    check.found
}

fn classify_stmt_slot_use(
    block: &MirBlock,
    stmt_idx: usize,
    stmt: &MirStatement,
    target: SlotId,
    visited: &mut FxHashSet<SlotId>,
) -> PairRejectReason {
    match &stmt.kind {
        MirStatementKind::Assign { place, value } => {
            if SlotId::from_base(&place.base) == target {
                return if place.projections.is_empty() {
                    PairRejectReason::ReassignedOrParameterSlot
                } else {
                    PairRejectReason::Mutation
                };
            }
            if place.projections.iter().any(|p| {
                p.index_operand()
                    .is_some_and(|op| operand_mentions_slot(op, target))
            }) {
                return PairRejectReason::UnknownUse;
            }
            match &value.kind {
                MirValueKind::Operand(op) if unprojected_operand_slot(op) == Some(target) => {
                    if !place.projections.is_empty() {
                        return PairRejectReason::Aliasing;
                    }
                    let dst = SlotId::from_base(&place.base);
                    if dst.is_temp() && visited.insert(dst) {
                        let reason = peek_copy_escape_reason(block, stmt_idx, dst, visited);
                        if reason != PairRejectReason::UnknownUse {
                            return reason;
                        }
                    }
                    PairRejectReason::Aliasing
                }
                MirValueKind::Closure(_) => PairRejectReason::ClosureCapture,
                MirValueKind::Unary { .. }
                | MirValueKind::Binary { .. }
                | MirValueKind::Option(_) => {
                    if value_uses_whole_slot(&value.kind, target) {
                        PairRejectReason::IdentityObservation
                    } else {
                        PairRejectReason::UnknownUse
                    }
                }
                MirValueKind::Operand(_) | MirValueKind::TensorExtent { .. } => {
                    PairRejectReason::UnknownUse
                }
            }
        }
        MirStatementKind::Call {
            destination,
            callee,
            args,
        } => {
            if let Some(dest) = destination
                && SlotId::from_base(&dest.base) == target
            {
                return if dest.projections.is_empty() {
                    PairRejectReason::ReassignedOrParameterSlot
                } else {
                    PairRejectReason::Mutation
                };
            }
            if matches!(callee, MirCallee::Closure(closure) if operand_mentions_slot(&closure.environment, target))
            {
                return PairRejectReason::ClosureCapture;
            }
            if matches!(callee, MirCallee::Value(op) if operand_mentions_slot(op, target))
                || args.iter().any(|op| operand_mentions_slot(op, target))
            {
                return PairRejectReason::CallWithRecord;
            }
            PairRejectReason::UnknownUse
        }
        MirStatementKind::RuntimeCall { destination, call } => {
            if let Some(dest) = destination
                && SlotId::from_base(&dest.base) == target
            {
                return if dest.projections.is_empty() {
                    PairRejectReason::ReassignedOrParameterSlot
                } else {
                    PairRejectReason::Mutation
                };
            }
            classify_intrinsic_use(&call.intrinsic)
        }
        MirStatementKind::Construct {
            destination,
            aggregate,
        } => {
            if SlotId::from_base(&destination.base) == target {
                return if destination.projections.is_empty() {
                    PairRejectReason::ReassignedOrParameterSlot
                } else {
                    PairRejectReason::Mutation
                };
            }
            match aggregate.kind {
                MirAggregateKind::ClosureEnvironment(_) => PairRejectReason::ClosureCapture,
                _ => PairRejectReason::Aliasing,
            }
        }
    }
}

fn classify_stmt_value_use(
    block: &MirBlock,
    stmt: &MirStatement,
    target: MirValueId,
    visited: &mut FxHashSet<SlotId>,
) -> PairRejectReason {
    match &stmt.kind {
        MirStatementKind::Assign { place, value } => match &value.kind {
            MirValueKind::Operand(MirOperand::Value(id)) if *id == target => {
                if !place.projections.is_empty() {
                    return PairRejectReason::Aliasing;
                }
                let dst = SlotId::from_base(&place.base);
                if dst.is_temp()
                    && visited.insert(dst)
                    && let Some(pos) = block.statements.iter().position(|s| std::ptr::eq(s, stmt))
                {
                    let reason = peek_copy_escape_reason(block, pos, dst, visited);
                    if reason != PairRejectReason::UnknownUse {
                        return reason;
                    }
                }
                PairRejectReason::Aliasing
            }
            MirValueKind::Closure(_) => PairRejectReason::ClosureCapture,
            MirValueKind::Unary { .. } | MirValueKind::Binary { .. } | MirValueKind::Option(_) => {
                PairRejectReason::IdentityObservation
            }
            MirValueKind::Operand(_) | MirValueKind::TensorExtent { .. } => {
                PairRejectReason::UnknownUse
            }
        },
        MirStatementKind::Call { callee, args, .. } => {
            if matches!(callee, MirCallee::Closure(closure) if operand_mentions_value(&closure.environment, target))
            {
                return PairRejectReason::ClosureCapture;
            }
            if matches!(callee, MirCallee::Value(op) if operand_mentions_value(op, target))
                || args.iter().any(|op| operand_mentions_value(op, target))
            {
                return PairRejectReason::CallWithRecord;
            }
            PairRejectReason::UnknownUse
        }
        MirStatementKind::RuntimeCall { call, .. } => classify_intrinsic_use(&call.intrinsic),
        MirStatementKind::Construct { aggregate, .. } => match aggregate.kind {
            MirAggregateKind::ClosureEnvironment(_) => PairRejectReason::ClosureCapture,
            _ => PairRejectReason::Aliasing,
        },
    }
}

fn classify_term_slot_use(term: &MirTerminator, target: SlotId) -> PairRejectReason {
    match &term.kind {
        MirTerminatorKind::Return(_) | MirTerminatorKind::ReturnError(_) => {
            PairRejectReason::ReturnOfRecord
        }
        MirTerminatorKind::TryCall {
            destination,
            callee,
            args,
            error_place,
            ..
        } => {
            if SlotId::from_base(&error_place.base) == target
                || destination
                    .as_ref()
                    .is_some_and(|d| SlotId::from_base(&d.base) == target)
            {
                return PairRejectReason::Mutation;
            }
            if matches!(callee, MirCallee::Closure(closure) if operand_mentions_slot(&closure.environment, target))
            {
                return PairRejectReason::ClosureCapture;
            }
            if matches!(callee, MirCallee::Value(op) if operand_mentions_slot(op, target))
                || args.iter().any(|op| operand_mentions_slot(op, target))
            {
                return PairRejectReason::CallWithRecord;
            }
            PairRejectReason::UnknownUse
        }
        MirTerminatorKind::Branch { .. }
        | MirTerminatorKind::Switch { .. }
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => PairRejectReason::NonStraightLineCfg,
    }
}

fn classify_term_value_use(term: &MirTerminator, target: MirValueId) -> PairRejectReason {
    match &term.kind {
        MirTerminatorKind::Return(_) | MirTerminatorKind::ReturnError(_) => {
            PairRejectReason::ReturnOfRecord
        }
        MirTerminatorKind::TryCall { callee, args, .. } => {
            if matches!(callee, MirCallee::Closure(closure) if operand_mentions_value(&closure.environment, target))
            {
                return PairRejectReason::ClosureCapture;
            }
            if matches!(callee, MirCallee::Value(op) if operand_mentions_value(op, target))
                || args.iter().any(|op| operand_mentions_value(op, target))
            {
                return PairRejectReason::CallWithRecord;
            }
            PairRejectReason::UnknownUse
        }
        MirTerminatorKind::Branch { .. }
        | MirTerminatorKind::Switch { .. }
        | MirTerminatorKind::Goto(_)
        | MirTerminatorKind::Unreachable => PairRejectReason::NonStraightLineCfg,
    }
}

fn classify_intrinsic_use(intrinsic: &MirIntrinsic) -> PairRejectReason {
    match intrinsic {
        MirIntrinsic::FormatString { .. }
        | MirIntrinsic::FormatValue { .. }
        | MirIntrinsic::Convert(_)
        | MirIntrinsic::TextBytesView => PairRejectReason::DisplayOrConversion,
        MirIntrinsic::TypeCheck(_) | MirIntrinsic::Duplicate => {
            PairRejectReason::IdentityObservation
        }
        MirIntrinsic::HostLaneLaunch(_) => PairRejectReason::ClosureCapture,
        MirIntrinsic::Collection(_)
        | MirIntrinsic::Assert
        | MirIntrinsic::Panic
        | MirIntrinsic::Abort
        | MirIntrinsic::Provider(_)
        | MirIntrinsic::ChannelOpen
        | MirIntrinsic::ChannelSetOpener
        | MirIntrinsic::Channel(_)
        | MirIntrinsic::ReadAll
        | MirIntrinsic::Suspend
        | MirIntrinsic::CursorStream(_)
        | MirIntrinsic::Gradient(_)
        | MirIntrinsic::TensorShapeCheck(_)
        | MirIntrinsic::TensorShapeSize(_)
        | MirIntrinsic::ThreadReduce(_)
        | MirIntrinsic::Scan(_)
        | MirIntrinsic::TensorLift(_)
        | MirIntrinsic::Pow
        | MirIntrinsic::TensorEdgePolicy(_)
        | MirIntrinsic::VectorOp(_)
        | MirIntrinsic::EligibilityScope(_)
        | MirIntrinsic::Complex(_)
        | MirIntrinsic::ShapedCompare(_)
        | MirIntrinsic::TensorPermute(_)
        | MirIntrinsic::ScaledContraction(_)
        | MirIntrinsic::RoutedContraction(_)
        | MirIntrinsic::Atomic(_)
        | MirIntrinsic::CharClassification(_)
        | MirIntrinsic::GpuBuiltin(_)
        | MirIntrinsic::DeviceBlock(_)
        | MirIntrinsic::WordBit(_) => PairRejectReason::CallWithRecord,
    }
}

fn value_uses_whole_slot(kind: &MirValueKind, target: SlotId) -> bool {
    match kind {
        MirValueKind::Unary { operand, .. } => unprojected_operand_slot(operand) == Some(target),
        MirValueKind::Binary { lhs, rhs, .. } => {
            unprojected_operand_slot(lhs) == Some(target)
                || unprojected_operand_slot(rhs) == Some(target)
        }
        MirValueKind::Option(op) => {
            let mut found = false;
            let mut check = WholeSlotInOption {
                target,
                found: &mut found,
            };
            check.visit_option_op(op);
            found
        }
        MirValueKind::Operand(_) | MirValueKind::Closure(_) | MirValueKind::TensorExtent { .. } => {
            false
        }
    }
}

struct WholeSlotInOption<'a> {
    target: SlotId,
    found: &'a mut bool,
}

impl MirVisitor for WholeSlotInOption<'_> {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if unprojected_operand_slot(operand) == Some(self.target) {
            *self.found = true;
        }
        walk_operand(self, operand);
    }
}

/// Peek forward through a copied temp to report the concrete escape reason (e.g., `CallWithRecord`
/// or `ReturnOfRecord`) rather than a generic `Aliasing`, while still falling back to `Aliasing`.
fn peek_copy_escape_reason(
    block: &MirBlock,
    copy_stmt_idx: usize,
    copied: SlotId,
    visited: &mut FxHashSet<SlotId>,
) -> PairRejectReason {
    for (idx, stmt) in block.statements.iter().enumerate().skip(copy_stmt_idx + 1) {
        if stmt_mention_count(stmt, copied) != 0 {
            return classify_stmt_slot_use(block, idx, stmt, copied, visited);
        }
    }
    if term_mention_count(&block.terminator, copied) != 0 {
        return classify_term_slot_use(&block.terminator, copied);
    }
    PairRejectReason::Aliasing
}
