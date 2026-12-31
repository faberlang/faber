//! Eligibility analysis for scalar replacement of nonescaping `MirAggregateKind::Point` values.
//!
//! WHY: Space traversal builds one `MirAggregateKind::Point` per iteration and assigns it to the
//! binder local. Lowering that aggregate through `construct_point` allocates a runtime list via
//! `LIST_NEW` on every iteration even when the body only reads `.axis` fields. This CLIF-local
//! analysis proves when a `Point` construct (in any reachable block, including loops) and its
//! carrier are strictly field-read-only and dominated by the construct site, allowing each axis
//! operand to be snapshotted into a predeclared Cranelift variable at construct time and forwarded
//! directly in `read_projected`.
//!
//! Ineligible constructs keep the existing `construct_point` path unchanged — there is no lazy
//! materialization and no `Rep::Point`.

use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Symbol;
use radix_mir_core::visit::{MirVisitor, terminator_successors, walk_operand, walk_place};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirCallee, MirFunction, MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirPlaceBase,
    MirProjection, MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
    MirValue, MirValueId, MirValueKind,
};
use radix_types::{Type, TypeTable};

use super::pair_scalar::SlotId;
use super::{Rep, rep_of, resolve, wide_limbs};

fn slot_id(base: &MirPlaceBase) -> SlotId {
    match base {
        MirPlaceBase::Local(id) => SlotId::Local(*id),
        MirPlaceBase::Temp(id) => SlotId::Temp(*id),
    }
}

fn is_temp_slot(slot: SlotId) -> bool {
    matches!(slot, SlotId::Temp(_))
}

/// Why a `Construct` statement is ineligible for scalar replacement of a `Point` value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PointRejectReason {
    /// Function is async or a generator (frames may suspend or retain locals).
    AsyncOrGeneratorFunction,
    /// Function declares an alternate-exit error type.
    FailableFunction,
    /// Statement is not a `Construct` with `MirAggregateKind::Point` and `Ordered` fields.
    NotPointAggregate,
    /// Space domain metadata for the point type is missing.
    MissingDomain,
    /// Point type, slot type, axis schema, or axis representation is unsupported.
    UnsupportedSchema,
    /// Aggregate contains a spread item.
    SpreadItem,
    /// Aggregate item count does not match the space domain's axis count.
    ArityMismatch,
    /// An axis uses a wide numeric representation.
    WideAxis,
    /// Construct block is not reachable from function entry.
    UnreachableBlock,
    /// Constructor destination is projected rather than a whole slot.
    InvalidDestination,
    /// Construct temp or carrier is a function parameter or has more than one static whole write.
    ReassignedOrParameterSlot,
    /// Construct aggregate operands mention the construct destination or carrier.
    SelfReferentialConstruct,
    /// Carrier or construct temp receives a projected write (e.g. `p.x ← ...`) or `TryCall` output.
    Mutation,
    /// A `MirOperand::Value` references the temp-to-carrier move statement's value ID.
    MoveValueUsed,
    /// Carrier or construct temp is referenced as a whole place outside the construct/move pair.
    WholePlaceUse,
    /// Carrier is accessed with a projection other than a single `[Field(axis)]`.
    ChainedProjection,
    /// Field projection names an axis absent from the point's space domain.
    UnknownAxis,
    /// Carrier is mentioned inside a closure value, closure environment, or host lane launch.
    ClosureCapture,
    /// A field read occurs in a block not dominated by the construct block, or before the move
    /// statement in the construct block.
    NonDominatedRead,
}

/// One proven axis operand of an eligible scalar-replaced `Point`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EligiblePointAxis {
    /// Interned declared axis name.
    pub(crate) name: Symbol,
    /// Axis semantic type (`MirType::semantic(axis.ty)`).
    pub(crate) ty: MirType,
    /// Cranelift lowering representation for the axis (guaranteed non-wide, non-`ByteRef`, `cl_type().is_some()`).
    pub(crate) rep: Rep,
    /// Operand evaluated at `construct_stmt_idx` in domain declaration order.
    pub(crate) operand: MirOperand,
}

/// Proof that one `MirAggregateKind::Point` construct produces a field-read-only value whose
/// reads are all dominated by the construct site.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EligiblePoint {
    /// Reachable block containing the construct (and optional temp-to-carrier move).
    pub(crate) construct_block: MirBlockId,
    /// Statement index of the `Construct` inside `construct_block`.
    pub(crate) construct_stmt_idx: usize,
    /// Destination slot of the `Construct`.
    pub(crate) construct_dest: SlotId,
    /// Optional single whole `Assign` statement in `construct_block` moving `construct_dest`
    /// into `carrier`.
    pub(crate) move_stmt: Option<usize>,
    /// Canonical slot on which all direct `[Field(axis)]` reads occur.
    pub(crate) carrier: SlotId,
    /// Axis operands in domain declaration order.
    pub(crate) axes: Vec<EligiblePointAxis>,
}

/// Per-function lowering plan for eligible scalar-replaced `Point` constructions.
#[derive(Default)]
pub(crate) struct PointScalarPlan {
    /// Eligible constructs keyed by `(block_id, construct_stmt_idx)`.
    constructs: FxHashMap<(MirBlockId, usize), EligiblePoint>,
    /// Temp-to-carrier move statements skipped during lowering.
    move_stmts: FxHashSet<(MirBlockId, usize)>,
    /// All temp and carrier slots claimed by accepted constructs (disjointness invariant).
    claimed_slots: FxHashSet<SlotId>,
}

impl PointScalarPlan {
    /// Build a disjoint lowering plan for all eligible `Point` constructs in `function`.
    pub(crate) fn for_function(function: &MirFunction, types: &TypeTable) -> Self {
        let mut plan = Self::default();
        if function.is_async || function.is_generator || function.error_ty.is_some() {
            return plan;
        }
        let cfg = ReachableDom::compute(function);
        for (block_idx, block) in function.blocks.iter().enumerate() {
            if !cfg.is_reachable(block_idx) {
                continue;
            }
            for (stmt_idx, stmt) in block.statements.iter().enumerate() {
                if !matches!(
                    &stmt.kind,
                    MirStatementKind::Construct { aggregate, .. }
                        if matches!(aggregate.kind, MirAggregateKind::Point)
                ) {
                    continue;
                }
                let Ok(point) =
                    analyze_construct_with_cfg(function, types, &cfg, block_idx, stmt_idx)
                else {
                    continue;
                };
                if plan.claimed_slots.contains(&point.construct_dest)
                    || plan.claimed_slots.contains(&point.carrier)
                {
                    continue;
                }
                let construct_key = (point.construct_block, point.construct_stmt_idx);
                if plan.constructs.contains_key(&construct_key)
                    || plan.move_stmts.contains(&construct_key)
                {
                    continue;
                }
                if let Some(move_idx) = point.move_stmt {
                    let move_key = (point.construct_block, move_idx);
                    if plan.constructs.contains_key(&move_key)
                        || plan.move_stmts.contains(&move_key)
                    {
                        continue;
                    }
                    plan.move_stmts.insert(move_key);
                }
                plan.claimed_slots.insert(point.construct_dest);
                plan.claimed_slots.insert(point.carrier);
                plan.constructs.insert(construct_key, point);
            }
        }
        plan
    }

    /// Iterate over all accepted constructs in deterministic order for variable predeclaration.
    pub(crate) fn constructs(&self) -> impl Iterator<Item = &EligiblePoint> {
        self.constructs.values()
    }

    /// Return the eligible point whose `Construct` sits at `(block, stmt_idx)`.
    pub(crate) fn construct_at(
        &self,
        block: MirBlockId,
        stmt_idx: usize,
    ) -> Option<&EligiblePoint> {
        self.constructs.get(&(block, stmt_idx))
    }

    /// Whether `(block, stmt_idx)` is a temp-to-carrier move eliminated by this plan.
    pub(crate) fn is_move_stmt(&self, block: MirBlockId, stmt_idx: usize) -> bool {
        self.move_stmts.contains(&(block, stmt_idx))
    }
}

/// Analyze one `Construct` statement inside `function` for `Point` scalar-replacement eligibility.
#[cfg(test)]
pub(crate) fn analyze_construct(
    function: &MirFunction,
    types: &TypeTable,
    block_idx: usize,
    construct_stmt_idx: usize,
) -> Result<EligiblePoint, PointRejectReason> {
    if function.is_async || function.is_generator {
        return Err(PointRejectReason::AsyncOrGeneratorFunction);
    }
    if function.error_ty.is_some() {
        return Err(PointRejectReason::FailableFunction);
    }
    let cfg = ReachableDom::compute(function);
    analyze_construct_with_cfg(function, types, &cfg, block_idx, construct_stmt_idx)
}

fn analyze_construct_with_cfg(
    function: &MirFunction,
    types: &TypeTable,
    cfg: &ReachableDom,
    block_idx: usize,
    construct_stmt_idx: usize,
) -> Result<EligiblePoint, PointRejectReason> {
    if function.is_async || function.is_generator {
        return Err(PointRejectReason::AsyncOrGeneratorFunction);
    }
    if function.error_ty.is_some() {
        return Err(PointRejectReason::FailableFunction);
    }
    let Some(block) = function.blocks.get(block_idx) else {
        return Err(PointRejectReason::UnreachableBlock);
    };
    if !cfg.is_reachable(block_idx) {
        return Err(PointRejectReason::UnreachableBlock);
    }
    let Some(stmt) = block.statements.get(construct_stmt_idx) else {
        return Err(PointRejectReason::NotPointAggregate);
    };
    let MirStatementKind::Construct {
        destination,
        aggregate,
    } = &stmt.kind
    else {
        return Err(PointRejectReason::NotPointAggregate);
    };
    if !matches!(aggregate.kind, MirAggregateKind::Point) {
        return Err(PointRejectReason::NotPointAggregate);
    }
    let axes = validate_point_aggregate(types, aggregate)?;
    if !destination.projections.is_empty() {
        return Err(PointRejectReason::InvalidDestination);
    }

    let construct_dest = slot_id(&destination.base);
    let params: FxHashSet<MirLocalId> = function.params.iter().map(|p| p.local).collect();
    let slot_types = collect_slot_types(function);
    let writes = WriteStats::collect(function);

    validate_single_write_slot(
        construct_dest,
        aggregate.ty,
        types,
        &params,
        &slot_types,
        &writes,
    )?;

    if aggregate_mentions_slot(aggregate, construct_dest) {
        return Err(PointRejectReason::SelfReferentialConstruct);
    }

    // Follow at most one whole `Assign` move from a construct temp into the carrier slot.
    let (carrier, move_stmt) = if is_temp_slot(construct_dest) {
        match find_single_move_from_temp(block, construct_stmt_idx, construct_dest) {
            Some((move_idx, next_slot, val_id)) => {
                validate_single_write_slot(
                    next_slot,
                    aggregate.ty,
                    types,
                    &params,
                    &slot_types,
                    &writes,
                )?;
                if aggregate_mentions_slot(aggregate, next_slot) {
                    return Err(PointRejectReason::SelfReferentialConstruct);
                }
                if !temp_only_used_at_construct_and_move(
                    function,
                    block_idx,
                    construct_stmt_idx,
                    move_idx,
                    construct_dest,
                ) {
                    return Err(PointRejectReason::WholePlaceUse);
                }
                if function_references_value(function, val_id) {
                    return Err(PointRejectReason::MoveValueUsed);
                }
                (next_slot, Some(move_idx))
            }
            None => (construct_dest, None),
        }
    } else {
        (construct_dest, None)
    };

    let axis_names: FxHashSet<Symbol> = axes.iter().map(|axis| axis.name).collect();
    let def_stmt_idx = move_stmt.unwrap_or(construct_stmt_idx);

    validate_carrier_uses(
        function,
        cfg,
        block_idx,
        construct_stmt_idx,
        move_stmt,
        def_stmt_idx,
        carrier,
        &axis_names,
    )?;

    Ok(EligiblePoint {
        construct_block: block.id,
        construct_stmt_idx,
        construct_dest,
        move_stmt,
        carrier,
        axes,
    })
}

fn validate_point_aggregate(
    types: &TypeTable,
    aggregate: &MirAggregate,
) -> Result<Vec<EligiblePointAxis>, PointRejectReason> {
    let Type::Point(space_ref) = resolve(types, aggregate.ty.semantic_id()) else {
        return Err(PointRejectReason::UnsupportedSchema);
    };
    let Some(domain) = types.space_ref_base_domain(space_ref) else {
        return Err(PointRejectReason::MissingDomain);
    };
    let MirAggregateFields::Ordered(items) = &aggregate.fields else {
        return Err(PointRejectReason::NotPointAggregate);
    };
    if items.len() != domain.axes.len() {
        return Err(PointRejectReason::ArityMismatch);
    }
    let mut seen_names = FxHashSet::default();
    let mut axes = Vec::with_capacity(domain.axes.len());
    for (item, axis) in items.iter().zip(&domain.axes) {
        let MirAggregateItem::Operand(operand) = item else {
            return Err(PointRejectReason::SpreadItem);
        };
        if !seen_names.insert(axis.name) {
            return Err(PointRejectReason::UnsupportedSchema);
        }
        let element_ty = MirType::semantic(axis.ty);
        let rep = rep_of(types, element_ty).map_err(|_| PointRejectReason::UnsupportedSchema)?;
        if wide_limbs::is_wide_rep(rep) {
            return Err(PointRejectReason::WideAxis);
        }
        // `Rep::ByteRef` uses a two-variable slot representation rather than one scalar variable.
        if rep.cl_type().is_none() || rep == Rep::ByteRef {
            return Err(PointRejectReason::UnsupportedSchema);
        }
        axes.push(EligiblePointAxis {
            name: axis.name,
            ty: element_ty,
            rep,
            operand: operand.clone(),
        });
    }
    Ok(axes)
}

fn collect_slot_types(function: &MirFunction) -> FxHashMap<SlotId, MirType> {
    let mut map = FxHashMap::default();
    for param in &function.params {
        map.insert(SlotId::Local(param.local), param.ty);
    }
    for local in &function.locals {
        map.insert(SlotId::Local(local.id), local.ty);
    }
    for temp in &function.temps {
        map.insert(SlotId::Temp(temp.id), temp.ty);
    }
    map
}

#[derive(Default)]
struct WriteStats {
    whole_writes: FxHashMap<SlotId, usize>,
    projected_writes: FxHashSet<SlotId>,
}

impl WriteStats {
    fn collect(function: &MirFunction) -> Self {
        let mut stats = Self::default();
        for block in &function.blocks {
            for stmt in &block.statements {
                let dest = match &stmt.kind {
                    MirStatementKind::Assign { place, .. }
                    | MirStatementKind::Construct {
                        destination: place, ..
                    } => Some(place),
                    MirStatementKind::Call { destination, .. }
                    | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
                };
                if let Some(place) = dest {
                    stats.record(place);
                }
            }
            if let MirTerminatorKind::TryCall {
                destination,
                error_place,
                ..
            } = &block.terminator.kind
            {
                if let Some(dest) = destination {
                    stats.record(dest);
                }
                stats.record(error_place);
            }
        }
        stats
    }

    fn record(&mut self, place: &MirPlace) {
        let slot = slot_id(&place.base);
        if place.projections.is_empty() {
            *self.whole_writes.entry(slot).or_insert(0) += 1;
        } else {
            self.projected_writes.insert(slot);
        }
    }
}

fn validate_single_write_slot(
    slot: SlotId,
    expected_ty: MirType,
    types: &TypeTable,
    params: &FxHashSet<MirLocalId>,
    slot_types: &FxHashMap<SlotId, MirType>,
    writes: &WriteStats,
) -> Result<(), PointRejectReason> {
    if let SlotId::Local(id) = slot
        && params.contains(&id)
    {
        return Err(PointRejectReason::ReassignedOrParameterSlot);
    }
    let Some(&slot_ty) = slot_types.get(&slot) else {
        return Err(PointRejectReason::UnsupportedSchema);
    };
    let expected = resolve(types, expected_ty.semantic_id());
    let actual = resolve(types, slot_ty.semantic_id());
    if !matches!(expected, Type::Point(_)) || actual != expected {
        return Err(PointRejectReason::UnsupportedSchema);
    }
    if writes.projected_writes.contains(&slot) {
        return Err(PointRejectReason::Mutation);
    }
    if writes.whole_writes.get(&slot).copied().unwrap_or(0) != 1 {
        return Err(PointRejectReason::ReassignedOrParameterSlot);
    }
    Ok(())
}

fn unprojected_operand_slot(operand: &MirOperand) -> Option<SlotId> {
    match operand {
        MirOperand::Temp(id) => Some(SlotId::Temp(*id)),
        MirOperand::Place(place) if place.projections.is_empty() => Some(slot_id(&place.base)),
        MirOperand::Place(_) | MirOperand::Value(_) | MirOperand::Constant(_) => None,
    }
}

/// If `temp` is moved by exactly one whole `Assign` statement strictly after
/// `construct_stmt_idx` in `block`, return `(move_stmt_idx, target_slot, move_value_id)`.
fn find_single_move_from_temp(
    block: &MirBlock,
    construct_stmt_idx: usize,
    temp: SlotId,
) -> Option<(usize, SlotId, MirValueId)> {
    let mut found = None;
    for (idx, stmt) in block
        .statements
        .iter()
        .enumerate()
        .skip(construct_stmt_idx + 1)
    {
        if stmt_mention_count(stmt, temp) == 0 {
            continue;
        }
        if found.is_some() {
            return None;
        }
        let MirStatementKind::Assign { place, value } = &stmt.kind else {
            return None;
        };
        if !place.projections.is_empty() {
            return None;
        }
        let MirValueKind::Operand(operand) = &value.kind else {
            return None;
        };
        if unprojected_operand_slot(operand) != Some(temp) {
            return None;
        }
        let target = slot_id(&place.base);
        if target == temp {
            return None;
        }
        found = Some((idx, target, value.id));
    }
    found
}

fn temp_only_used_at_construct_and_move(
    function: &MirFunction,
    construct_block_idx: usize,
    construct_stmt_idx: usize,
    move_stmt_idx: usize,
    temp: SlotId,
) -> bool {
    for (block_idx, block) in function.blocks.iter().enumerate() {
        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            let count = stmt_mention_count(stmt, temp);
            if count == 0 {
                continue;
            }
            if block_idx == construct_block_idx
                && (stmt_idx == construct_stmt_idx || stmt_idx == move_stmt_idx)
                && count == 1
            {
                continue;
            }
            return false;
        }
        if term_mention_count(&block.terminator, temp) != 0 {
            return false;
        }
    }
    true
}

#[expect(clippy::too_many_arguments)]
fn validate_carrier_uses(
    function: &MirFunction,
    cfg: &ReachableDom,
    construct_block_idx: usize,
    construct_stmt_idx: usize,
    move_stmt: Option<usize>,
    def_stmt_idx: usize,
    carrier: SlotId,
    axis_names: &FxHashSet<Symbol>,
) -> Result<(), PointRejectReason> {
    for (block_idx, block) in function.blocks.iter().enumerate() {
        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            let is_def_site = block_idx == construct_block_idx
                && ((move_stmt.is_none() && stmt_idx == construct_stmt_idx)
                    || move_stmt == Some(stmt_idx));
            if is_def_site {
                continue;
            }
            let total = stmt_mention_count(stmt, carrier);
            if total == 0 {
                continue;
            }
            if !cfg.is_reachable(block_idx) {
                return Err(PointRejectReason::NonDominatedRead);
            }
            if !cfg.dominates(construct_block_idx, block_idx) {
                return Err(PointRejectReason::NonDominatedRead);
            }
            if block_idx == construct_block_idx && stmt_idx <= def_stmt_idx {
                return Err(PointRejectReason::NonDominatedRead);
            }
            let mut validator = CarrierUseValidator {
                carrier,
                axis_names,
                error: None,
            };
            validator.visit_stmt(stmt);
            if let Some(reason) = validator.error {
                return Err(reason);
            }
        }
        let term_total = term_mention_count(&block.terminator, carrier);
        if term_total == 0 {
            continue;
        }
        if !cfg.is_reachable(block_idx) || !cfg.dominates(construct_block_idx, block_idx) {
            return Err(PointRejectReason::NonDominatedRead);
        }
        // Terminator reads in the construct block are strictly after the move/construct statement.
        let mut validator = CarrierUseValidator {
            carrier,
            axis_names,
            error: None,
        };
        validator.visit_terminator(&block.terminator);
        if let Some(reason) = validator.error {
            return Err(reason);
        }
    }
    Ok(())
}

struct CarrierUseValidator<'a> {
    carrier: SlotId,
    axis_names: &'a FxHashSet<Symbol>,
    error: Option<PointRejectReason>,
}

impl CarrierUseValidator<'_> {
    fn fail(&mut self, reason: PointRejectReason) {
        if self.error.is_none() {
            self.error = Some(reason);
        }
    }
}

impl MirVisitor for CarrierUseValidator<'_> {
    fn visit_stmt(&mut self, stmt: &MirStatement) {
        if self.error.is_some() {
            return;
        }
        if let MirStatementKind::Construct { aggregate, .. } = &stmt.kind
            && matches!(aggregate.kind, MirAggregateKind::ClosureEnvironment(_))
            && aggregate_mentions_slot(aggregate, self.carrier)
        {
            self.fail(PointRejectReason::ClosureCapture);
            return;
        }
        radix_mir_core::visit::walk_stmt(self, stmt);
    }

    fn visit_runtime_call(&mut self, call: &radix_mir_core::MirRuntimeCall) {
        if self.error.is_some() {
            return;
        }
        if matches!(call.intrinsic, MirIntrinsic::HostLaneLaunch(_)) {
            let mut check = SlotMentionCheck {
                target: self.carrier,
                count: 0,
            };
            check.visit_runtime_call(call);
            if check.count != 0 {
                self.fail(PointRejectReason::ClosureCapture);
                return;
            }
        }
        radix_mir_core::visit::walk_runtime_call(self, call);
    }

    fn visit_value(&mut self, value: &MirValue) {
        if self.error.is_some() {
            return;
        }
        if matches!(value.kind, MirValueKind::Closure(_)) {
            let mut check = SlotMentionCheck {
                target: self.carrier,
                count: 0,
            };
            check.visit_value(value);
            if check.count != 0 {
                self.fail(PointRejectReason::ClosureCapture);
                return;
            }
        }
        radix_mir_core::visit::walk_value(self, value);
    }

    fn visit_callee(&mut self, callee: &MirCallee) {
        if self.error.is_some() {
            return;
        }
        if matches!(callee, MirCallee::Closure(_)) {
            let mut check = SlotMentionCheck {
                target: self.carrier,
                count: 0,
            };
            check.visit_callee(callee);
            if check.count != 0 {
                self.fail(PointRejectReason::ClosureCapture);
                return;
            }
        }
        radix_mir_core::visit::walk_callee(self, callee);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        // Reached only for write destinations (`visit_operand` intercepts operand places).
        if self.error.is_some() {
            return;
        }
        if slot_id(&place.base) == self.carrier {
            let reason = if place.projections.is_empty() {
                PointRejectReason::ReassignedOrParameterSlot
            } else {
                PointRejectReason::Mutation
            };
            self.fail(reason);
            return;
        }
        walk_place(self, place);
    }

    fn visit_operand(&mut self, operand: &MirOperand) {
        if self.error.is_some() {
            return;
        }
        match operand {
            MirOperand::Temp(id) if SlotId::Temp(*id) == self.carrier => {
                self.fail(PointRejectReason::WholePlaceUse);
            }
            MirOperand::Place(place) if slot_id(&place.base) == self.carrier => {
                match place.projections.as_slice() {
                    [] => self.fail(PointRejectReason::WholePlaceUse),
                    [MirProjection::Field(name)] => {
                        if !self.axis_names.contains(name) {
                            self.fail(PointRejectReason::UnknownAxis);
                        }
                    }
                    _ => self.fail(PointRejectReason::ChainedProjection),
                }
            }
            _ => walk_operand(self, operand),
        }
    }
}

struct SlotMentionCheck {
    target: SlotId,
    count: usize,
}

impl MirVisitor for SlotMentionCheck {
    fn visit_place(&mut self, place: &MirPlace) {
        if slot_id(&place.base) == self.target {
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

fn aggregate_mentions_slot(aggregate: &MirAggregate, target: SlotId) -> bool {
    let mut check = SlotMentionCheck { target, count: 0 };
    check.visit_aggregate(aggregate);
    check.count != 0
}

struct ValueMentionCheck {
    target: MirValueId,
    found: bool,
}

impl MirVisitor for ValueMentionCheck {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Value(id) = operand
            && *id == self.target
        {
            self.found = true;
        }
        walk_operand(self, operand);
    }
}

fn function_references_value(function: &MirFunction, target: MirValueId) -> bool {
    let mut check = ValueMentionCheck {
        target,
        found: false,
    };
    check.visit_function(function);
    check.found
}

/// Reachability and immediate dominators over reachable blocks (Cooper–Harvey–Kennedy).
struct ReachableDom {
    /// Maps MIR block index -> RPO position (`usize::MAX` if unreachable).
    rpo_of: Vec<usize>,
    /// Immediate dominator indexed by RPO position (`idom[0] == 0`).
    idom: Vec<usize>,
}

impl ReachableDom {
    fn compute(function: &MirFunction) -> Self {
        let count = function.blocks.len();
        let rpo_of = vec![usize::MAX; count];
        if count == 0 {
            return Self {
                rpo_of,
                idom: Vec::new(),
            };
        }
        let mut id_to_idx: FxHashMap<MirBlockId, usize> = FxHashMap::default();
        for (idx, block) in function.blocks.iter().enumerate() {
            id_to_idx.insert(block.id, idx);
        }

        // Compute postorder over reachable blocks from entry block 0.
        let mut visited = vec![false; count];
        let mut postorder = Vec::with_capacity(count);
        let mut stack: Vec<(usize, bool)> = vec![(0, false)];
        while let Some((idx, expanded)) = stack.pop() {
            if expanded {
                postorder.push(idx);
                continue;
            }
            if visited[idx] {
                continue;
            }
            visited[idx] = true;
            stack.push((idx, true));
            for succ_id in terminator_successors(&function.blocks[idx].terminator.kind) {
                if let Some(&succ_idx) = id_to_idx.get(&succ_id)
                    && !visited[succ_idx]
                {
                    stack.push((succ_idx, false));
                }
            }
        }
        postorder.reverse();

        let n = postorder.len();
        let mut rpo_of = vec![usize::MAX; count];
        for (rpo_pos, &block_idx) in postorder.iter().enumerate() {
            rpo_of[block_idx] = rpo_pos;
        }

        // Build predecessor lists in RPO coordinates for reachable blocks only.
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (rpo_pos, &block_idx) in postorder.iter().enumerate() {
            for succ_id in terminator_successors(&function.blocks[block_idx].terminator.kind) {
                if let Some(&succ_idx) = id_to_idx.get(&succ_id) {
                    let succ_rpo = rpo_of[succ_idx];
                    if succ_rpo != usize::MAX {
                        preds[succ_rpo].push(rpo_pos);
                    }
                }
            }
        }

        let mut idom = vec![usize::MAX; n];
        idom[0] = 0;
        let mut changed = true;
        while changed {
            changed = false;
            for b in 1..n {
                let mut new_idom = usize::MAX;
                for &p in &preds[b] {
                    if idom[p] == usize::MAX {
                        continue;
                    }
                    new_idom = if new_idom == usize::MAX {
                        p
                    } else {
                        intersect(&idom, new_idom, p)
                    };
                }
                if new_idom != usize::MAX && idom[b] != new_idom {
                    idom[b] = new_idom;
                    changed = true;
                }
            }
        }

        Self { rpo_of, idom }
    }

    fn is_reachable(&self, block_idx: usize) -> bool {
        self.rpo_of.get(block_idx).copied().unwrap_or(usize::MAX) != usize::MAX
    }

    fn dominates(&self, dom_idx: usize, node_idx: usize) -> bool {
        let a = self.rpo_of.get(dom_idx).copied().unwrap_or(usize::MAX);
        let mut cur = self.rpo_of.get(node_idx).copied().unwrap_or(usize::MAX);
        if a == usize::MAX || cur == usize::MAX {
            return false;
        }
        while cur != a {
            let next = self.idom[cur];
            if next == cur {
                return false;
            }
            cur = next;
        }
        true
    }
}

fn intersect(idom: &[usize], mut a: usize, mut b: usize) -> usize {
    while a != b {
        while a > b {
            a = idom[a];
        }
        while b > a {
            b = idom[b];
        }
    }
    a
}
