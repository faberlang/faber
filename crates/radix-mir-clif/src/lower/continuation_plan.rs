//! Conservative, deterministic frame and program-counter plan for stackless generators.
//!
//! Every declared slot is retained at every suspension. This deliberately trades space for
//! correctness until liveness and resource ownership can be proven more precisely.
use std::collections::{BTreeMap, BTreeSet};

use super::{Decline, Lowered, Rep, Slot, rep_of, wide_limbs};
use radix_mir_core::visit::{MirVisitor, walk_operand, walk_place};
use radix_mir_core::{
    MirAggregateKind, MirBlockId, MirFunction, MirIntrinsic, MirOperand, MirParamMode, MirPlace,
    MirProjection, MirStatement, MirStatementKind, MirTerminatorKind, MirType, MirValueId,
};
use radix_types::TypeTable;

#[path = "continuation_children.rs"]
pub(super) mod children;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ResumePoint {
    pub pc: u32,
    pub block: MirBlockId,
    /// Index of the suspend statement. Resume executes immediately after it.
    pub statement: usize,
}

#[derive(Debug, Clone)]
pub(super) struct FrameSlot {
    pub slot: Slot,
    pub rep: Rep,
    pub ty: MirType,
    pub offset: i32,
}

#[derive(Debug, Clone)]
pub(super) struct ContinuationPlan {
    pub points: Vec<ResumePoint>,
    pub slots: Vec<FrameSlot>,
    pub pc_offset: i32,
    pub size: u32,
    pub children: Vec<FrameChild>,
}

#[derive(Debug, Clone)]
pub(super) struct FrameChild {
    pub open: Slot,
    pub offset: i32,
}

fn next_cell(offset: u32) -> Lowered<u32> {
    offset
        .checked_add(16)
        .filter(|x| i32::try_from(*x).is_ok())
        .ok_or_else(|| Decline::new("continuation frame size overflow"))
}

/// `prefix_size` reserves the existing arena, arguments, and error channel.
pub(super) fn plan(
    function: &MirFunction,
    types: &TypeTable,
    prefix_size: u32,
) -> Lowered<ContinuationPlan> {
    if !function.is_generator || function.is_async || function.is_arena {
        return Err(Decline::new("unsupported continuation function state"));
    }
    // The ordinary CLIF lowering starts at the first presented block, while MIR's
    // canonical entry is bb0. Do not plan a different entry from the emitter.
    if function
        .blocks
        .first()
        .is_none_or(|block| block.id != MirBlockId(0))
    {
        return Err(Decline::new("continuation entry block ordering"));
    }
    if let Some(error_ty) = function.error_ty {
        let rep = rep_of(types, error_ty)?;
        if !scalar_rep(rep) || rep == Rep::Unit {
            return Err(Decline::new(
                "continuation unsupported error representation",
            ));
        }
    }
    if function
        .params
        .iter()
        .any(|p| !matches!(p.mode, MirParamMode::Owned | MirParamMode::Move))
    {
        return Err(Decline::new("continuation borrowed parameter"));
    }
    let mut locals = BTreeMap::new();
    for param in &function.params {
        if locals.insert(param.local.0, param.ty).is_some() {
            return Err(Decline::new("duplicate continuation parameter"));
        }
    }
    for local in &function.locals {
        if let Some(old) = locals.insert(local.id.0, local.ty)
            && old != local.ty
        {
            return Err(Decline::new("conflicting continuation local type"));
        }
    }
    let mut temps = BTreeMap::new();
    for temp in &function.temps {
        if temps.insert(temp.id.0, temp.ty).is_some() {
            return Err(Decline::new("duplicate continuation temp"));
        }
    }
    let aligned = prefix_size
        .checked_add(15)
        .map(|n| n & !15)
        .ok_or_else(|| Decline::new("continuation frame size overflow"))?;
    let pc_offset =
        i32::try_from(aligned).map_err(|_| Decline::new("continuation frame size overflow"))?;
    let mut size = next_cell(aligned)?;
    let ownership = children::analyze(function)?;
    let mut children = Vec::new();
    for open in &ownership.opens {
        children.push(FrameChild {
            open: *open,
            offset: i32::try_from(size)
                .map_err(|_| Decline::new("continuation frame size overflow"))?,
        });
        size = next_cell(size)?;
    }
    let mut slots = Vec::new();
    let mut unspilled = Vec::new();
    for (slot, ty) in locals
        .into_iter()
        .map(|(id, ty)| (Slot::Local(radix_mir_core::MirLocalId(id)), ty))
        .chain(
            temps
                .into_iter()
                .map(|(id, ty)| (Slot::Temp(radix_mir_core::MirTempId(id)), ty)),
        )
    {
        let rep = rep_of(types, ty)?;
        if !scalar_rep(rep) && !(rep == Rep::Record && ownership.aliases.contains(&slot)) {
            unspilled.push((slot, rep));
            continue;
        }
        let offset =
            i32::try_from(size).map_err(|_| Decline::new("continuation frame size overflow"))?;
        slots.push(FrameSlot {
            slot,
            rep,
            ty,
            offset,
        });
        size = next_cell(size)?;
    }
    let mut blocks = BTreeMap::new();
    for block in &function.blocks {
        // The CLIF prologue scans even dead blocks for omnia device scopes and
        // can create hidden state not represented in the continuation frame.
        if block.statements.iter().any(|statement| {
            matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(call.intrinsic, MirIntrinsic::DeviceBlock(_))
            )
        }) {
            return Err(Decline::new("continuation unsupported dynamic scope"));
        }
        if blocks.insert(block.id.0, block).is_some() {
            return Err(Decline::new("duplicate continuation block"));
        }
    }
    let mut pending = vec![0];
    let mut reachable = BTreeSet::new();
    while let Some(id) = pending.pop() {
        if !reachable.insert(id) {
            continue;
        }
        let block = blocks
            .get(&id)
            .ok_or_else(|| Decline::new("missing continuation block"))?;
        match &block.terminator.kind {
            MirTerminatorKind::Goto(target) => pending.push(target.0),
            MirTerminatorKind::Branch {
                then_block,
                else_block,
                ..
            } => pending.extend([then_block.0, else_block.0]),
            MirTerminatorKind::Switch { cases, default, .. } => {
                pending.push(default.0);
                pending.extend(cases.iter().map(|c| c.target.0));
            }
            MirTerminatorKind::TryCall {
                ok_block,
                error_block,
                ..
            } => {
                pending.extend([ok_block.0, error_block.0]);
            }
            MirTerminatorKind::Return(_)
            | MirTerminatorKind::ReturnError(_)
            | MirTerminatorKind::Unreachable => {}
        }
    }
    let mut points = Vec::new();
    for id in reachable {
        let block = blocks[&id];
        let mut before_suspend = BTreeSet::new();
        let mut suspended = BTreeSet::new();
        for (index, statement) in block.statements.iter().enumerate() {
            let mut checker = ValueUse {
                forbidden: &suspended,
                defined: &before_suspend,
                found: false,
                shared: false,
            };
            checker.visit_stmt(statement);
            if checker.shared
                || matches!(&statement.kind, MirStatementKind::Construct { aggregate, .. } if matches!(aggregate.kind, MirAggregateKind::SharedCell | MirAggregateKind::ClosureEnvironment(_)))
            {
                return Err(Decline::new("continuation shared cell or capture"));
            }
            if checker.found {
                return Err(Decline::new("continuation value crosses suspension"));
            }
            if let MirStatementKind::RuntimeCall { destination, call } = &statement.kind {
                // CLIF discovers detached recovery regions through a temp as well as
                // the explicit recovery edge. Neither is represented by the
                // terminator-only reachability above.
                if matches!(&call.intrinsic, MirIntrinsic::Convert(conversion)
                    if conversion.recovery_block.is_some() || matches!(conversion.recovery, Some(MirOperand::Temp(_))))
                {
                    return Err(Decline::new("continuation deferred conversion recovery"));
                }
                if matches!(&call.intrinsic, MirIntrinsic::CursorStream(stream) if stream.stepped)
                    || matches!(
                        call.intrinsic,
                        MirIntrinsic::DeviceBlock(_) | MirIntrinsic::EligibilityScope(_)
                    )
                {
                    return Err(Decline::new("continuation unsupported dynamic scope"));
                }
                if matches!(call.intrinsic, MirIntrinsic::Suspend) {
                    if destination
                        .as_ref()
                        .is_none_or(|place| !place.projections.is_empty())
                        || call.args.len() != 1
                        || !scalar_rep(rep_of(types, call.return_ty)?)
                        || rep_of(types, call.return_ty)? == Rep::Unit
                    {
                        return Err(Decline::new("continuation suspend shape"));
                    }
                    let pc = u32::try_from(points.len())
                        .ok()
                        .and_then(|n| n.checked_add(1))
                        .ok_or_else(|| Decline::new("continuation pc overflow"))?;
                    points.push(ResumePoint {
                        pc,
                        block: MirBlockId(id),
                        statement: index,
                    });
                    suspended.extend(before_suspend.iter().copied());
                }
            }
            if let MirStatementKind::Assign { value, .. } = &statement.kind {
                before_suspend.insert(value.id.0);
            }
        }
        let mut checker = ValueUse {
            forbidden: &suspended,
            defined: &before_suspend,
            found: false,
            shared: false,
        };
        checker.visit_terminator(&block.terminator);
        if checker.shared {
            return Err(Decline::new("continuation shared cell or capture"));
        }
        if checker.found {
            return Err(Decline::new("continuation value crosses suspension"));
        }
    }
    if points.is_empty() {
        return Err(Decline::new("continuation without yields"));
    }
    for (slot, rep) in unspilled {
        if points
            .iter()
            .any(|point| slot_live_after_yield(&blocks, point, slot))
        {
            return Err(Decline::new(
                if matches!(slot, Slot::Temp(_)) && wide_limbs::is_wide_rep(rep) {
                    "continuation live wide temporary"
                } else {
                    "continuation unsupported slot representation"
                },
            ));
        }
    }
    Ok(ContinuationPlan {
        points,
        slots,
        pc_offset,
        size,
        children,
    })
}

/// A temp is live if any path can read it before a definite whole-temp write.
/// Treat projected destinations and all terminator destinations as reads: this
/// can decline extra shapes, but cannot hide a value needed after resumption.
pub(super) fn slot_live_after_yield(
    blocks: &BTreeMap<u32, &radix_mir_core::MirBlock>,
    point: &ResumePoint,
    slot: Slot,
) -> bool {
    let mut pending = vec![(point.block.0, point.statement + 1)];
    let mut seen = BTreeSet::new();
    while let Some((id, start)) = pending.pop() {
        if !seen.insert((id, start)) {
            continue;
        }
        let Some(block) = blocks.get(&id) else {
            return true;
        };
        let mut overwritten = false;
        for statement in &block.statements[start..] {
            // CLIF treats this lexical storage marker as a no-op; it does not
            // require the handle's value to survive suspension.
            if matches!(&statement.kind, MirStatementKind::RuntimeCall { destination: None, call }
                if matches!(call.intrinsic, MirIntrinsic::Channel(radix_mir_core::MirSermoOp::ReleaseStorage)) && call.args.len() == 1)
            {
                continue;
            }
            let mut reads = SlotRead { slot, found: false };
            let destination = statement_destination(statement);
            match &statement.kind {
                MirStatementKind::Assign { value, .. } => reads.visit_value(value),
                MirStatementKind::Call { callee, args, .. } => {
                    reads.visit_callee(callee);
                    for arg in args {
                        reads.visit_operand(arg);
                    }
                }
                MirStatementKind::RuntimeCall { call, .. } => reads.visit_runtime_call(call),
                MirStatementKind::Construct { aggregate, .. } => reads.visit_aggregate(aggregate),
            }
            if let Some(place) = destination
                && !place.projections.is_empty()
            {
                reads.visit_place(place);
            }
            if reads.found {
                return true;
            }
            if destination
                .is_some_and(|place| place.projections.is_empty() && place_slot(place) == slot)
            {
                overwritten = true;
                break;
            }
        }
        if overwritten {
            continue;
        }
        let mut reads = SlotRead { slot, found: false };
        reads.visit_terminator(&block.terminator);
        if reads.found {
            return true;
        }
        pending.extend(
            radix_mir_core::visit::terminator_successors(&block.terminator.kind)
                .into_iter()
                .map(|next| (next.0, 0)),
        );
    }
    false
}

fn statement_destination(statement: &MirStatement) -> Option<&MirPlace> {
    match &statement.kind {
        MirStatementKind::Assign { place, .. } => Some(place),
        MirStatementKind::Call { destination, .. }
        | MirStatementKind::RuntimeCall { destination, .. } => destination.as_ref(),
        MirStatementKind::Construct { destination, .. } => Some(destination),
    }
}

fn place_slot(place: &MirPlace) -> Slot {
    match place.base {
        radix_mir_core::MirPlaceBase::Temp(id) => Slot::Temp(id),
        radix_mir_core::MirPlaceBase::Local(id) => Slot::Local(id),
    }
}

struct SlotRead {
    slot: Slot,
    found: bool,
}
impl MirVisitor for SlotRead {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if matches!(operand, MirOperand::Temp(id) if Slot::Temp(*id) == self.slot) {
            self.found = true;
        }
        walk_operand(self, operand);
    }
    fn visit_place(&mut self, place: &MirPlace) {
        if place_slot(place) == self.slot {
            self.found = true;
        }
        walk_place(self, place);
    }
}

fn scalar_rep(rep: Rep) -> bool {
    matches!(
        rep,
        Rep::Int | Rep::Float | Rep::Bool | Rep::Bits(_) | Rep::Unit
    ) && wide_limbs::wide_rep_bits(rep).is_none()
}

struct ValueUse<'a> {
    forbidden: &'a BTreeSet<u32>,
    defined: &'a BTreeSet<u32>,
    found: bool,
    shared: bool,
}
impl MirVisitor for ValueUse<'_> {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let MirOperand::Value(MirValueId(id)) = operand
            && (self.forbidden.contains(id) || !self.defined.contains(id))
        {
            self.found = true;
        }
        walk_operand(self, operand);
    }

    fn visit_place(&mut self, place: &MirPlace) {
        if place.projections.iter().any(|p| {
            matches!(
                p,
                MirProjection::SharedCell | MirProjection::ClosureCapture { .. }
            )
        }) {
            self.shared = true;
        }
        walk_place(self, place);
    }
}
