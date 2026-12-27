//! Local `@answer` / `@ad` route resolution, direct handler dispatch, `sermo` fault crossing,
//! checked integer channel materialization, and shared failable error-return lowering.

use crate::aggregate::{LoweredValue, PhysicalOrigin};
use crate::layout::{AggregateLayoutKind, HandleKind, ValueRepr, peel_aliases};
use crate::{
    BlockCursor, FnLowerer, FnSigInfo, LowerError, ScalarInfo, ScalarPolicy, lower_call_args,
    refuse, zero_constant,
};
use radix_abi::TRAP_KIND_PROGRAM_LOGIC;
use radix_hir::DefId;
use radix_lexer::{Interner, string_literal::decode_textus_literal};
use radix_lir::{
    Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, Op, Term, TrapKind, Ty, ValId,
};
use radix_mir::visit::{MirVisitor, walk_aggregate, walk_value};
use radix_mir::{
    MirBlockId, MirConstant, MirFunction, MirFunctionId, MirIntrinsic, MirLocalId, MirOperand,
    MirPlace, MirPlaceBase, MirProgram, MirStatementKind, MirTempId, MirTerminatorKind,
    MirValidationContext, MirValue, MirValueKind,
};
use radix_types::TypeId;
use std::collections::{HashMap, HashSet, VecDeque};

/// Dataflow origin state for a local or temp slot holding a conversation channel handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChannelOrigin {
    /// No channel has been opened into this slot along any incoming path.
    Uninit,
    /// Opened on a unique local `@answer` / `@ad` 1-arg handler, awaiting its opener.
    /// `open_site` identifies the originating `ChannelOpen` statement when unique across
    /// incoming paths so dispatching via any alias invalidates every other alias of that open.
    Pending {
        handler: MirFunctionId,
        open_site: Option<(MirBlockId, usize)>,
    },
    /// Local `@answer` / `@ad` handler already invoked (0-arg open or post-`ChannelSetOpener`).
    Dispatched,
    /// Opened on a non-`@answer` constant route.
    External,
    /// Incoming `Channel`-typed parameter; guaranteed non-pending because callers refuse
    /// `Pending`/`Ambiguous` escapes, so materialization/forwarding is sound while
    /// `ChannelSetOpener` stays refused.
    Param,
    /// Conflicting origins across CFG paths or opaque assignment.
    Ambiguous,
}

impl ChannelOrigin {
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Uninit, x) | (x, Self::Uninit) => x,
            (
                Self::Pending {
                    handler: h1,
                    open_site: s1,
                },
                Self::Pending {
                    handler: h2,
                    open_site: s2,
                },
            ) if h1 == h2 => Self::Pending {
                handler: h1,
                open_site: if s1 == s2 { s1 } else { None },
            },
            (a, b) if a == b => a,
            (Self::Param, Self::Dispatched | Self::External)
            | (Self::Dispatched | Self::External, Self::Param) => Self::Param,
            _ => Self::Ambiguous,
        }
    }
}

fn mark_pending_dispatched(
    state: &mut HashMap<ChannelSlot, ChannelOrigin>,
    dispatched_slot: ChannelSlot,
    handler: MirFunctionId,
    open_site: Option<(MirBlockId, usize)>,
) {
    state.insert(dispatched_slot, ChannelOrigin::Dispatched);
    for (slot, origin) in state.iter_mut() {
        if *slot == dispatched_slot {
            continue;
        }
        if let ChannelOrigin::Pending {
            handler: other_handler,
            open_site: other_site,
        } = *origin
        {
            match (open_site, other_site) {
                // Never mark another slot `Dispatched`: a loop re-executing the same open site
                // leaves earlier-iteration copies pending even after a later iteration dispatches.
                (Some(site), Some(other)) if site == other => {
                    *origin = ChannelOrigin::Ambiguous;
                }
                (None, _) | (_, None) if other_handler == handler => {
                    *origin = ChannelOrigin::Ambiguous;
                }
                _ => {}
            }
        }
    }
}

struct OperandCollector {
    ops: Vec<ChannelSlot>,
}

impl MirVisitor for OperandCollector {
    fn visit_operand(&mut self, operand: &MirOperand) {
        if let Some(slot) = ChannelSlot::from_operand(operand) {
            self.ops.push(slot);
        }
    }
}

fn is_channel_type(
    ctx: &MirValidationContext<'_>,
    channel_handles: &HashSet<TypeId>,
    ty: radix_mir::MirType,
) -> bool {
    peel_aliases(ctx, ty.semantic_id()).is_some_and(|id| {
        channel_handles.contains(&id) || crate::sermo_ops::is_sermo_struct_type(ctx, id)
    })
}

fn join_state_into(
    target: &mut HashMap<ChannelSlot, ChannelOrigin>,
    incoming: &HashMap<ChannelSlot, ChannelOrigin>,
) -> bool {
    let mut changed = false;
    for (&slot, &origin) in incoming {
        let entry = target.entry(slot).or_insert(ChannelOrigin::Uninit);
        let merged = entry.join(origin);
        if merged != *entry {
            *entry = merged;
            changed = true;
        }
    }
    changed
}

fn ensure_no_pending_escape(
    slots: impl IntoIterator<Item = ChannelSlot>,
    state: &HashMap<ChannelSlot, ChannelOrigin>,
    fn_name: &str,
) -> Result<(), LowerError> {
    for slot in slots {
        if matches!(
            state.get(&slot),
            Some(ChannelOrigin::Pending { .. } | ChannelOrigin::Ambiguous)
        ) {
            return Err(refuse("ad-handler-ambiguous", fn_name));
        }
    }
    Ok(())
}

/// Sound CFG-wide fixed-point dataflow analysis tracking `@answer` / `@ad` channel origins.
///
/// Only invoked when the program declares at least one local `@answer` / `@ad` route.
#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_channel_handlers(
    func: &MirFunction,
    handler_targets: &HashMap<String, MirFunctionId>,
    handler_routes: &HashSet<String>,
    fn_map: &HashMap<MirFunctionId, FnSigInfo>,
    channel_handles: &HashSet<TypeId>,
    mir_ctx: &MirValidationContext<'_>,
    interner: Option<&Interner>,
    fn_name: &str,
) -> Result<HashMap<MirBlockId, HashMap<ChannelSlot, ChannelOrigin>>, LowerError> {
    let Some(entry_bb) = func.blocks.first().map(|b| b.id) else {
        return Ok(HashMap::new());
    };
    let mut channel_slots: HashSet<ChannelSlot> = HashSet::new();
    let mut entry_state: HashMap<ChannelSlot, ChannelOrigin> = HashMap::new();
    for param in &func.params {
        if is_channel_type(mir_ctx, channel_handles, param.ty) {
            let slot = ChannelSlot::Local(param.local);
            channel_slots.insert(slot);
            entry_state.insert(slot, ChannelOrigin::Param);
        }
    }
    for local in &func.locals {
        if is_channel_type(mir_ctx, channel_handles, local.ty) {
            channel_slots.insert(ChannelSlot::Local(local.id));
        }
    }
    for temp in &func.temps {
        if is_channel_type(mir_ctx, channel_handles, temp.ty) {
            channel_slots.insert(ChannelSlot::Temp(temp.id));
        }
    }

    let block_by_id: HashMap<MirBlockId, _> = func.blocks.iter().map(|b| (b.id, b)).collect();
    let mut entry_states: HashMap<MirBlockId, HashMap<ChannelSlot, ChannelOrigin>> = HashMap::new();
    entry_states.insert(entry_bb, entry_state);
    let mut worklist = VecDeque::from([entry_bb]);
    let mut in_queue: HashSet<MirBlockId> = HashSet::from([entry_bb]);

    let mut visited: HashSet<MirBlockId> = HashSet::new();

    while let Some(bb_id) = worklist.pop_front() {
        in_queue.remove(&bb_id);
        visited.insert(bb_id);
        let Some(block) = block_by_id.get(&bb_id).copied() else {
            continue;
        };
        let mut state = entry_states.get(&bb_id).cloned().unwrap_or_default();
        let mut push_edge = |succ: MirBlockId, out_state: &HashMap<ChannelSlot, ChannelOrigin>| {
            let first_visit = !visited.contains(&succ);
            let changed = join_state_into(entry_states.entry(succ).or_default(), out_state);
            if (first_visit || changed) && in_queue.insert(succ) {
                worklist.push_back(succ);
            }
        };

        for (stmt_idx, stmt) in block.statements.iter().enumerate() {
            match &stmt.kind {
                MirStatementKind::Assign { place, value } => {
                    if let MirValueKind::Operand(op) = &value.kind {
                        if let Some(dst) = ChannelSlot::from_place(place) {
                            let origin = ChannelSlot::from_operand(op)
                                .and_then(|src| state.get(&src).copied());
                            if let Some(origin) = origin {
                                state.insert(dst, origin);
                            } else if channel_slots.contains(&dst) {
                                state.insert(dst, ChannelOrigin::Ambiguous);
                            } else {
                                state.remove(&dst);
                            }
                        } else {
                            ensure_no_pending_escape(
                                ChannelSlot::from_operand(op),
                                &state,
                                fn_name,
                            )?;
                        }
                    } else {
                        let mut collector = OperandCollector { ops: Vec::new() };
                        walk_value(&mut collector, value);
                        ensure_no_pending_escape(collector.ops, &state, fn_name)?;
                        if let Some(dst) = ChannelSlot::from_place(place)
                            && channel_slots.contains(&dst)
                        {
                            state.insert(dst, ChannelOrigin::Ambiguous);
                        }
                    }
                }
                MirStatementKind::Call {
                    destination, args, ..
                } => {
                    ensure_no_pending_escape(
                        args.iter().filter_map(ChannelSlot::from_operand),
                        &state,
                        fn_name,
                    )?;
                    if let Some(dst_place) = destination
                        && let Some(dst) = ChannelSlot::from_place(dst_place)
                        && channel_slots.contains(&dst)
                    {
                        state.insert(dst, ChannelOrigin::Ambiguous);
                    }
                }
                MirStatementKind::Construct {
                    destination,
                    aggregate,
                } => {
                    let mut collector = OperandCollector { ops: Vec::new() };
                    walk_aggregate(&mut collector, aggregate);
                    ensure_no_pending_escape(collector.ops, &state, fn_name)?;
                    if let Some(dst) = ChannelSlot::from_place(destination)
                        && channel_slots.contains(&dst)
                    {
                        state.insert(dst, ChannelOrigin::Ambiguous);
                    }
                }
                MirStatementKind::RuntimeCall { destination, call } => match &call.intrinsic {
                    MirIntrinsic::ChannelOpen => {
                        let origin = match (call.args.as_slice(), interner) {
                            ([MirOperand::Constant(MirConstant::String(sym))], Some(interner)) => {
                                let text = decode_textus_literal(interner.resolve(*sym));
                                if let Some(&handler_id) = handler_targets.get(&text) {
                                    let param_count = fn_map
                                        .get(&handler_id)
                                        .map_or(1, |sig| sig.param_reprs.len());
                                    if param_count == 0 {
                                        ChannelOrigin::Dispatched
                                    } else {
                                        ChannelOrigin::Pending {
                                            handler: handler_id,
                                            open_site: Some((bb_id, stmt_idx)),
                                        }
                                    }
                                } else if handler_routes.contains(&text) {
                                    ChannelOrigin::Ambiguous
                                } else {
                                    ChannelOrigin::External
                                }
                            }
                            _ => ChannelOrigin::Ambiguous,
                        };
                        if let Some(dst_place) = destination
                            && let Some(dst) = ChannelSlot::from_place(dst_place)
                        {
                            state.insert(dst, origin);
                        }
                    }
                    MirIntrinsic::ChannelSetOpener => {
                        if let [channel_op, payload_op] = call.args.as_slice() {
                            ensure_no_pending_escape(
                                ChannelSlot::from_operand(payload_op),
                                &state,
                                fn_name,
                            )?;
                            if let Some(slot) = ChannelSlot::from_operand(channel_op)
                                && let Some(ChannelOrigin::Pending { handler, open_site }) =
                                    state.get(&slot).copied()
                            {
                                mark_pending_dispatched(&mut state, slot, handler, open_site);
                            }
                        }
                    }
                    MirIntrinsic::Channel(op) => {
                        if let Some(dst_place) = destination
                            && let Some(dst) = ChannelSlot::from_place(dst_place)
                        {
                            match op {
                                radix_mir::MirSermoOp::SendView
                                | radix_mir::MirSermoOp::ReceiveView => {
                                    let origin = call
                                        .args
                                        .first()
                                        .and_then(ChannelSlot::from_operand)
                                        .and_then(|s| state.get(&s).copied());
                                    state.insert(dst, origin.unwrap_or(ChannelOrigin::Ambiguous));
                                }
                                _ => {}
                            }
                        }
                    }
                    MirIntrinsic::Convert(conv) => {
                        if let Some(rec_bb) = conv.recovery_block {
                            push_edge(rec_bb, &state);
                        }
                        let src_is_ch = is_channel_type(mir_ctx, channel_handles, conv.source_ty);
                        let dst_is_ch = is_channel_type(mir_ctx, channel_handles, conv.target_ty);
                        if src_is_ch && dst_is_ch && conv.recovery.is_none() {
                            if let (Some(dst_place), Some(src_op)) =
                                (destination, call.args.first())
                                && let Some(dst) = ChannelSlot::from_place(dst_place)
                            {
                                let origin = ChannelSlot::from_operand(src_op)
                                    .and_then(|s| state.get(&s).copied());
                                if let Some(origin) = origin {
                                    state.insert(dst, origin);
                                } else {
                                    state.insert(dst, ChannelOrigin::Ambiguous);
                                }
                            }
                        } else if !src_is_ch {
                            ensure_no_pending_escape(
                                call.args.iter().filter_map(ChannelSlot::from_operand),
                                &state,
                                fn_name,
                            )?;
                            if let Some(dst_place) = destination
                                && dst_is_ch
                                && let Some(dst) = ChannelSlot::from_place(dst_place)
                            {
                                state.insert(dst, ChannelOrigin::Ambiguous);
                            }
                        } else if !dst_is_ch {
                            // Materializing a `Pending` or `Ambiguous` local channel could
                            // read an undispatched handler's empty reply.
                            ensure_no_pending_escape(
                                call.args.iter().filter_map(ChannelSlot::from_operand),
                                &state,
                                fn_name,
                            )?;
                        }
                    }
                    _ => {
                        ensure_no_pending_escape(
                            call.args.iter().filter_map(ChannelSlot::from_operand),
                            &state,
                            fn_name,
                        )?;
                        if let Some(dst_place) = destination
                            && let Some(dst) = ChannelSlot::from_place(dst_place)
                            && channel_slots.contains(&dst)
                        {
                            state.insert(dst, ChannelOrigin::Ambiguous);
                        }
                    }
                },
            }
        }

        match &block.terminator.kind {
            MirTerminatorKind::Return(Some(op)) | MirTerminatorKind::ReturnError(op) => {
                ensure_no_pending_escape(ChannelSlot::from_operand(op), &state, fn_name)?;
            }
            MirTerminatorKind::Return(None) | MirTerminatorKind::Unreachable => {}
            MirTerminatorKind::Goto(target) => push_edge(*target, &state),
            MirTerminatorKind::Branch {
                then_block,
                else_block,
                ..
            } => {
                push_edge(*then_block, &state);
                push_edge(*else_block, &state);
            }
            MirTerminatorKind::Switch { cases, default, .. } => {
                for case in cases {
                    push_edge(case.target, &state);
                }
                push_edge(*default, &state);
            }
            MirTerminatorKind::TryCall {
                destination,
                args,
                ok_block,
                error_place,
                error_block,
                ..
            } => {
                ensure_no_pending_escape(
                    args.iter().filter_map(ChannelSlot::from_operand),
                    &state,
                    fn_name,
                )?;
                let mut ok_state = state.clone();
                if let Some(dst_place) = destination
                    && let Some(dst) = ChannelSlot::from_place(dst_place)
                    && channel_slots.contains(&dst)
                {
                    ok_state.insert(dst, ChannelOrigin::Ambiguous);
                }
                push_edge(*ok_block, &ok_state);
                let mut err_state = state;
                if let Some(err_slot) = ChannelSlot::from_place(error_place)
                    && channel_slots.contains(&err_slot)
                {
                    err_state.insert(err_slot, ChannelOrigin::Ambiguous);
                }
                push_edge(*error_block, &err_state);
            }
        }
    }

    Ok(entry_states)
}

/// Direct (unprojected) local or temp slot that can hold a local `@answer` channel handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum ChannelSlot {
    Local(MirLocalId),
    Temp(MirTempId),
}

impl ChannelSlot {
    pub(crate) fn from_place(place: &MirPlace) -> Option<Self> {
        if !place.projections.is_empty() {
            return None;
        }
        match place.base {
            MirPlaceBase::Local(id) => Some(Self::Local(id)),
            MirPlaceBase::Temp(id) => Some(Self::Temp(id)),
        }
    }

    pub(crate) fn from_operand(op: &MirOperand) -> Option<Self> {
        match op {
            MirOperand::Place(place) => Self::from_place(place),
            MirOperand::Temp(id) => Some(Self::Temp(*id)),
            _ => None,
        }
    }
}

/// Collect all peeled `TypeId`s representing `sermo` / directional-view handles in `program`.
pub(crate) fn collect_channel_handle_types(
    program: &MirProgram,
    ctx: &MirValidationContext<'_>,
) -> HashSet<TypeId> {
    crate::sermo_ops::collect_channel_handle_types_impl(program, ctx)
}

/// Resolve declared `@answer` / `@ad` route strings to unique local `MirFunctionId`s.
pub(crate) fn resolve_ad_handler_targets<S: std::hash::BuildHasher>(
    ad_routes: &HashMap<String, DefId, S>,
    def_index: &HashMap<DefId, Vec<MirFunctionId>>,
) -> (HashMap<String, MirFunctionId>, HashSet<String>) {
    let handler_targets = ad_routes
        .iter()
        .filter_map(|(route, source)| {
            let ids = def_index.get(source)?;
            if ids.len() == 1 {
                Some((route.clone(), ids[0]))
            } else {
                None
            }
        })
        .collect();
    let handler_routes = ad_routes.keys().cloned().collect();
    (handler_targets, handler_routes)
}

impl FnLowerer<'_> {
    /// Propagate (or clear) tracked `@answer` handler ownership across a direct `Assign`.
    pub(crate) fn propagate_channel_handler_assign(&mut self, place: &MirPlace, value: &MirValue) {
        if self.handler_routes.is_empty() {
            return;
        }
        if let Some(dst_slot) = ChannelSlot::from_place(place) {
            let copied = match &value.kind {
                MirValueKind::Operand(op) => ChannelSlot::from_operand(op)
                    .and_then(|src_slot| self.channel_handlers.get(&src_slot).copied()),
                _ => None,
            };
            if let Some(origin) = copied {
                self.channel_handlers.insert(dst_slot, origin);
            } else {
                self.channel_handlers
                    .insert(dst_slot, ChannelOrigin::Ambiguous);
            }
        }
    }

    /// Propagate (or clear) tracked `@answer` handler ownership across a channel copy/cast.
    pub(crate) fn propagate_channel_handler_copy(
        &mut self,
        dst_place: &MirPlace,
        src_op: &MirOperand,
    ) {
        if self.handler_routes.is_empty() {
            return;
        }
        if let Some(dst_slot) = ChannelSlot::from_place(dst_place) {
            if let Some(origin) = ChannelSlot::from_operand(src_op)
                .and_then(|src_slot| self.channel_handlers.get(&src_slot).copied())
            {
                self.channel_handlers.insert(dst_slot, origin);
            } else {
                self.channel_handlers
                    .insert(dst_slot, ChannelOrigin::Ambiguous);
            }
        }
    }

    /// Lower `MirTerminatorKind::ReturnError(err_op)` via the shared error-return path.
    pub(crate) fn lower_return_error(
        &mut self,
        err_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let Some(err_repr) = self.err_repr.clone() else {
            return Err(refuse("return-error-without-error-ty", &self.name));
        };
        let err_val = match &err_repr {
            ValueRepr::Scalar(err_info) => {
                let (ev, ev_info) =
                    self.lower_scalar_operand(err_op, cursor, completed, Some(*err_info))?;
                LoweredValue::Scalar(ev, ev_info)
            }
            _ => self.lower_typed_operand(err_op, cursor, completed, Some(&err_repr))?,
        };
        self.emit_failable_error_return(err_val, cursor, completed)
    }

    /// Emit the early error-return sequence for a failable function using an already-materialized
    /// error value (mirroring `MirTerminatorKind::ReturnError`).
    pub(crate) fn emit_failable_error_return(
        &mut self,
        err_val: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        let mut vals = Vec::new();
        let Some(err_repr) = self.err_repr.clone() else {
            return Err(refuse("return-error-without-error-ty", &self.name));
        };
        if !self.is_generator {
            match &self.ret_repr {
                ValueRepr::Scalar(ret_info) => {
                    let dummy = self.emit_const(&mut cursor.insts, zero_constant(ret_info.ty));
                    vals.push(dummy);
                }
                ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                    let dummy = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                    vals.push(dummy);
                }
                ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Physical(_) => {}
            }
        }
        let mut err_child = None;
        match &err_repr {
            ValueRepr::Scalar(err_info) => {
                let LoweredValue::Scalar(ev, ev_info) = err_val else {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                };
                let ev = self.widen_scalar(&mut cursor.insts, ev, ev_info, err_info.ty);
                if self.err_out {
                    if let Some(ptr) = self.err_ptr {
                        self.store_through(&mut cursor.insts, ptr, ev);
                    }
                } else {
                    vals.push(ev);
                }
            }
            ValueRepr::RuntimeArray(_) => {
                let coerced = self.coerce_to_repr(err_val, &err_repr, cursor, completed)?;
                let LoweredValue::RuntimeArray { handle } = coerced else {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                };
                err_child = self.emit_arena_detach(&mut cursor.insts)?;
                let handle = match err_child {
                    Some(c) => self.emit_arena_promote_value(
                        c,
                        handle,
                        &err_repr,
                        self.err_ty,
                        cursor,
                        completed,
                    )?,
                    None => handle,
                };
                if self.err_out {
                    if let Some(ptr) = self.err_ptr {
                        self.store_through(&mut cursor.insts, ptr, handle);
                    }
                } else {
                    vals.push(handle);
                }
            }
            ValueRepr::Handle(kind) => {
                let coerced = self.coerce_to_repr(err_val, &err_repr, cursor, completed)?;
                let LoweredValue::Handle {
                    ptr: handle,
                    kind: val_kind,
                } = coerced
                else {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                };
                if val_kind != *kind {
                    return Err(refuse("return-error-repr-mismatch", &self.name));
                }
                err_child = self.emit_arena_detach(&mut cursor.insts)?;
                let handle = match err_child {
                    Some(c) => self.emit_arena_promote_value(
                        c,
                        handle,
                        &err_repr,
                        self.err_ty,
                        cursor,
                        completed,
                    )?,
                    None => handle,
                };
                if self.err_out {
                    if let Some(ptr) = self.err_ptr {
                        self.store_through(&mut cursor.insts, ptr, handle);
                    }
                } else {
                    vals.push(handle);
                }
            }
            ValueRepr::Physical(layout) => {
                if let Some(err_ptr) = self.err_ptr {
                    if matches!(layout.kind, AggregateLayoutKind::Option { .. }) {
                        self.write_option_into_addr(
                            err_ptr,
                            PhysicalOrigin::OutParam,
                            layout,
                            err_val,
                            cursor,
                            completed,
                        )?;
                    } else if matches!(layout.kind, AggregateLayoutKind::Union { .. }) {
                        self.write_union_into_addr(
                            err_ptr,
                            PhysicalOrigin::OutParam,
                            layout,
                            err_val,
                            cursor,
                            completed,
                        )?;
                    } else {
                        let coerced = self.coerce_to_repr(err_val, &err_repr, cursor, completed)?;
                        let LoweredValue::Physical { addr: src_addr, .. } = coerced else {
                            return Err(refuse("return-error-repr-mismatch", &self.name));
                        };
                        self.emit_mem_copy(&mut cursor.insts, err_ptr, src_addr, layout.size);
                    }
                    err_child = self.emit_arena_detach(&mut cursor.insts)?;
                    if let Some(c) = err_child {
                        self.emit_arena_promote_physical_with_ty(
                            c,
                            err_ptr,
                            layout,
                            self.err_ty,
                            cursor,
                            completed,
                        )?;
                    }
                }
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => {
                return Err(refuse("return-error-repr-mismatch", &self.name));
            }
        }
        let tag = self.emit_const(&mut cursor.insts, Constant::I8(1));
        vals.push(tag);
        if err_child.is_none() {
            err_child = self.emit_arena_detach(&mut cursor.insts)?;
        }
        self.emit_mut_ref_writebacks(err_child, cursor, completed)?;
        self.emit_lifecycle_epilogue_finish(&mut cursor.insts, err_child)?;
        Ok(Term::Return { vals })
    }

    /// Lower `MirIntrinsic::ChannelOpen` (`ad 'route'`).
    pub(crate) fn lower_channel_open(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [route_op] = args else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let route_text = match (route_op, self.interner) {
            (MirOperand::Constant(radix_mir::MirConstant::String(sym)), Some(interner)) => {
                Some(decode_textus_literal(interner.resolve(*sym)))
            }
            _ => None,
        };
        if route_text.is_none() && !self.handler_routes.is_empty() {
            return Err(refuse("ad-route-dynamic", &self.name));
        }
        let handler = route_text
            .as_deref()
            .and_then(|text| self.handler_targets.get(text).copied());
        if let Some(text) = route_text.as_deref()
            && self.handler_routes.contains(text)
            && handler.is_none()
        {
            return Err(refuse("ad-handler-unresolved", &self.name));
        }
        let LoweredValue::Handle {
            ptr: route_ptr,
            kind: HandleKind::Text,
        } = self.lower_typed_operand(
            route_op,
            cursor,
            completed,
            Some(&ValueRepr::Handle(HandleKind::Text)),
        )?
        else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let import = if handler.is_some() {
            self.imports.channel_open_handler()
        } else {
            self.imports.channel_open()
        };
        let handle = self.call_rt_import_val(&mut cursor.insts, import, &[route_ptr], Ty::Ptr);
        if let Some(text) = route_text.as_deref() {
            let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
            let unavailable = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, handle, null_ptr);
            let msg = radix_runtime_contract::trap::text::sermo_route_before_provider(text);
            self.emit_message_trap_branch(
                cursor,
                completed,
                unavailable,
                &msg,
                TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::ProgramLogic,
            );
        }
        let param_count = match handler {
            Some(handler_id) => Some(
                self.fn_map
                    .get(&handler_id)
                    .ok_or(LowerError::UnknownFunction(handler_id))?
                    .param_reprs
                    .len(),
            ),
            None => None,
        };
        if let Some(dst_place) = destination {
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(
                dst,
                LoweredValue::Handle {
                    ptr: handle,
                    kind: HandleKind::Channel,
                },
                cursor,
                completed,
            )?;
            if !self.handler_routes.is_empty()
                && let Some(dst_slot) = ChannelSlot::from_place(dst_place)
            {
                let origin = match (handler, param_count) {
                    (Some(_), Some(0)) => ChannelOrigin::Dispatched,
                    (Some(handler_id), Some(_)) => ChannelOrigin::Pending {
                        handler: handler_id,
                        open_site: self.cur_channel_site,
                    },
                    _ => ChannelOrigin::External,
                };
                self.channel_handlers.insert(dst_slot, origin);
            }
        }
        if let (Some(handler_id), Some(0)) = (handler, param_count) {
            self.invoke_ad_handler(handler_id, handle, None, cursor, completed)?;
        }
        Ok(())
    }

    /// Lower `MirIntrinsic::ChannelSetOpener`.
    pub(crate) fn lower_channel_set_opener(
        &mut self,
        args: &[MirOperand],
        previous: Option<&radix_mir::MirStatement>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [channel_op, payload_op] = args else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let origin = if self.handler_routes.is_empty() {
            Some(ChannelOrigin::External)
        } else {
            ChannelSlot::from_operand(channel_op)
                .and_then(|slot| self.channel_handlers.get(&slot).copied())
        };
        let pending = match origin {
            Some(ChannelOrigin::Pending { handler, open_site }) => Some((handler, open_site)),
            Some(ChannelOrigin::External) => None,
            Some(
                ChannelOrigin::Dispatched
                | ChannelOrigin::Param
                | ChannelOrigin::Ambiguous
                | ChannelOrigin::Uninit,
            )
            | None => return Err(refuse("ad-handler-ambiguous", &self.name)),
        };
        let LoweredValue::Handle {
            ptr: channel_ptr,
            kind: HandleKind::Channel,
        } = self.lower_typed_operand(channel_op, cursor, completed, None)?
        else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        if let Some((handler_id, open_site)) = pending {
            if let Some(slot) = ChannelSlot::from_operand(channel_op) {
                mark_pending_dispatched(&mut self.channel_handlers, slot, handler_id, open_site);
            }
            // MIR boxes route openers for dynamic dispatch. A local by-value text
            // handler can use the original text when the immediately preceding
            // statement boxed it into this exact payload slot.
            let text_source = previous.and_then(|statement| {
                let sig = self.fn_map.get(&handler_id)?;
                let payload = ChannelSlot::from_operand(payload_op)?;
                let MirStatementKind::RuntimeCall {
                    destination: Some(dest),
                    call,
                } = &statement.kind
                else {
                    return None;
                };
                let MirIntrinsic::Convert(conv) = &call.intrinsic else {
                    return None;
                };
                let [source] = call.args.as_slice() else {
                    return None;
                };
                let repr = |ty| {
                    crate::classify_repr_with_channels(
                        self.mir_ctx,
                        ty,
                        &self.name,
                        self.channel_handles,
                    )
                };
                (ChannelSlot::from_place(dest)? == payload
                    && matches!(
                        sig.param_reprs.as_slice(),
                        [ValueRepr::Handle(HandleKind::Text)]
                    )
                    && !sig.param_by_ref.first().copied().unwrap_or(false)
                    && conv.flavor == radix_mir::MirConversionFlavor::Runtime
                    && matches!(
                        repr(conv.source_ty),
                        Ok(ValueRepr::Handle(HandleKind::Text))
                    )
                    && matches!(
                        repr(conv.target_ty),
                        Ok(ValueRepr::Handle(HandleKind::Value))
                    ))
                .then_some(source)
            });
            return self.invoke_ad_handler(
                handler_id,
                channel_ptr,
                Some(text_source.unwrap_or(payload_op)),
                cursor,
                completed,
            );
        }
        let payload = self.lower_typed_operand(payload_op, cursor, completed, None)?;
        let value_ptr = self.box_to_value(payload, &mut cursor.insts)?;
        let import = self.imports.channel_set_opener();
        self.call_rt_import_void(&mut cursor.insts, import, &[channel_ptr, value_ptr]);
        Ok(())
    }

    pub(super) fn check_channel_materialize_origin(
        &self,
        arg: &MirOperand,
    ) -> Result<(), LowerError> {
        if !self.handler_routes.is_empty() {
            let origin = ChannelSlot::from_operand(arg)
                .and_then(|slot| self.channel_handlers.get(&slot).copied());
            match origin {
                Some(
                    ChannelOrigin::Dispatched | ChannelOrigin::External | ChannelOrigin::Param,
                ) => {}
                Some(
                    ChannelOrigin::Pending { .. }
                    | ChannelOrigin::Ambiguous
                    | ChannelOrigin::Uninit,
                )
                | None => return Err(refuse("ad-handler-ambiguous", &self.name)),
            }
        }
        Ok(())
    }

    /// Lower `Handle(Channel)` materialization (`channel ↦ void | text | value | scalar`).
    pub(crate) fn lower_channel_materialize(
        &mut self,
        destination: &Option<MirPlace>,
        arg: &MirOperand,
        src_repr: &ValueRepr,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        self.check_channel_materialize_origin(arg)?;
        let LoweredValue::Handle {
            ptr: channel_ptr,
            kind: HandleKind::Channel,
        } = self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
        else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let result = match dst_repr {
            ValueRepr::Void => {
                let imp = self.imports.channel_materialize_value();
                self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                LoweredValue::Void
            }
            ValueRepr::Handle(HandleKind::Text) => {
                let imp = self.imports.channel_materialize_text();
                let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                }
            }
            ValueRepr::Handle(HandleKind::Value) => {
                let imp = self.imports.channel_materialize_value();
                let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Value,
                }
            }
            ValueRepr::Scalar(info) => match info.policy {
                ScalarPolicy::Bool => {
                    let mat = self.imports.channel_materialize_value();
                    let val_ptr =
                        self.call_rt_import_val(&mut cursor.insts, mat, &[channel_ptr], Ty::Ptr);
                    self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                    let fb = self.emit_const(&mut cursor.insts, Constant::I8(0));
                    let get = self.imports.value_get_i1_or();
                    let v = self.call_rt_import_val(&mut cursor.insts, get, &[val_ptr, fb], Ty::I8);
                    LoweredValue::Scalar(v, *info)
                }
                ScalarPolicy::Float => {
                    let mat = self.imports.channel_materialize_value();
                    let val_ptr =
                        self.call_rt_import_val(&mut cursor.insts, mat, &[channel_ptr], Ty::Ptr);
                    self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
                    let fb = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                    let get = self.imports.value_get_f64_or();
                    let v64 =
                        self.call_rt_import_val(&mut cursor.insts, get, &[val_ptr, fb], Ty::F64);
                    let f64_info = ScalarInfo {
                        ty: Ty::F64,
                        policy: ScalarPolicy::Float,
                        bit_width: 64,
                    };
                    let v = self.finish_scalar_to_dst(cursor, completed, v64, f64_info, *info);
                    LoweredValue::Scalar(v, *info)
                }
                _ => {
                    let v =
                        self.materialize_channel_integer(channel_ptr, *info, cursor, completed)?;
                    LoweredValue::Scalar(v, *info)
                }
            },
            ValueRepr::Handle(HandleKind::Bytes) => {
                self.lower_channel_materialize_bytes(channel_ptr, cursor, completed)?
            }
            ValueRepr::RuntimeArray(info)
                if matches!(info.elem.as_ref(), ValueRepr::Handle(HandleKind::Text)) =>
            {
                self.lower_channel_materialize_strs(channel_ptr, cursor, completed)?
            }
            _ => return Err(refuse("runtime-call-convert", &self.name)),
        };
        if let Some(dst_place) = destination {
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(dst, result, cursor, completed)?;
        }
        Ok(())
    }

    fn materialize_channel_integer(
        &mut self,
        channel_ptr: ValId,
        info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if info.ty == Ty::I128 || (info.is_unsigned() && info.bit_width >= 64) {
            return Err(refuse("runtime-call-convert", &self.name));
        }
        let (low, high) = if info.is_unsigned() {
            let max = match info.bit_width {
                8 => i64::from(u8::MAX),
                16 => i64::from(u16::MAX),
                32 => i64::from(u32::MAX),
                _ => return Err(refuse("runtime-call-convert", &self.name)),
            };
            (0i64, max)
        } else {
            match info.bit_width {
                8 => (i64::from(i8::MIN), i64::from(i8::MAX)),
                16 => (i64::from(i16::MIN), i64::from(i16::MAX)),
                32 => (i64::from(i32::MIN), i64::from(i32::MAX)),
                64 => (i64::MIN, i64::MAX),
                _ => return Err(refuse("runtime-call-convert", &self.name)),
            }
        };
        let fb = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let lo_val = self.emit_const(&mut cursor.insts, Constant::I64(low));
        let hi_val = self.emit_const(&mut cursor.insts, Constant::I64(high));
        let mat = self.imports.channel_materialize_integer();
        let v64 = self.call_rt_import_val(
            &mut cursor.insts,
            mat,
            &[channel_ptr, fb, lo_val, hi_val],
            Ty::I64,
        );
        self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
        let status_imp = self.imports.channel_integer_status();
        let status =
            self.call_rt_import_val(&mut cursor.insts, status_imp, &[channel_ptr], Ty::I32);
        let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let bad = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status, zero);
        self.emit_conversion_status_trap_branch(cursor, completed, bad, status);
        if info.ty == Ty::I64 {
            Ok(v64)
        } else {
            let trunc = self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, v64, info.ty);
            Ok(self.canonicalize(&mut cursor.insts, trunc, info))
        }
    }

    /// Invoke a statically resolved local `@answer` / `@ad` handler and cache its reply
    /// or textual alternate exit on `channel_ptr`.
    fn invoke_ad_handler(
        &mut self,
        handler_id: MirFunctionId,
        channel_ptr: ValId,
        opener: Option<&MirOperand>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let callee_sig = self
            .fn_map
            .get(&handler_id)
            .ok_or(LowerError::UnknownFunction(handler_id))?
            .clone();
        if callee_sig.is_generator || callee_sig.has_closure_env {
            return Err(refuse("ad-handler-generator", &self.name));
        }
        let args: Vec<MirOperand> = opener.into_iter().cloned().collect();
        if callee_sig.param_reprs.len() > 1 || callee_sig.param_reprs.len() != args.len() {
            return Err(refuse("ad-handler-arity", &self.name));
        }
        let (mut lir_args, writebacks) = lower_call_args(
            self,
            &args,
            &callee_sig.param_reprs,
            &callee_sig.param_by_ref,
            cursor,
            completed,
        )?;
        // Deep-copy mutable collection openers passed by value so handler mutations
        // never alias the caller's list or map.
        if let Some(first_repr) = callee_sig.param_reprs.first()
            && !callee_sig.param_by_ref.first().copied().unwrap_or(false)
        {
            let arg_idx = usize::from(self.arena_val.is_some());
            match first_repr {
                ValueRepr::RuntimeArray(_) => {
                    let dup_imp = self.imports.array_duplicate();
                    let dup = self.call_rt_import_val(
                        &mut cursor.insts,
                        dup_imp,
                        &[lir_args[arg_idx]],
                        Ty::Ptr,
                    );
                    lir_args[arg_idx] = dup;
                }
                ValueRepr::Handle(HandleKind::Map) => {
                    let dup_imp = self.imports.map_duplicate();
                    let dup = self.call_rt_import_val(
                        &mut cursor.insts,
                        dup_imp,
                        &[lir_args[arg_idx]],
                        Ty::Ptr,
                    );
                    lir_args[arg_idx] = dup;
                }
                _ => {}
            }
        }
        let mut results = Vec::new();
        let mut ret_out_addr = None;
        let payload_val = match &callee_sig.ret_repr {
            ValueRepr::Scalar(r) => {
                let v = self.alloc_val();
                results.push((v, r.ty));
                Some(v)
            }
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                let v = self.alloc_val();
                results.push((v, Ty::Ptr));
                Some(v)
            }
            ValueRepr::Physical(layout) if callee_sig.ret_out => {
                let slot = self.alloc_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                lir_args.push(addr);
                ret_out_addr = Some(addr);
                None
            }
            ValueRepr::Void | ValueRepr::Nil => None,
            ValueRepr::Never | ValueRepr::Physical(_) => {
                return Err(refuse("ad-handler-reply-repr", &self.name));
            }
        };
        let (err_slot, err_payload, err_tag) = if let Some(err_repr) = &callee_sig.err_repr {
            if !matches!(err_repr, ValueRepr::Handle(HandleKind::Text)) {
                return Err(refuse("ad-handler-error-repr", &self.name));
            }
            let err_slot = if callee_sig.err_out {
                let slot = self.alloc_out_slot(Ty::Ptr);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                lir_args.push(addr);
                Some(slot)
            } else {
                None
            };
            let err_payload = if callee_sig.err_out {
                None
            } else {
                let v = self.alloc_val();
                results.push((v, Ty::Ptr));
                Some(v)
            };
            let tag = self.alloc_val();
            results.push((tag, Ty::I8));
            (err_slot, err_payload, Some(tag))
        } else {
            (None, None, None)
        };

        cursor.insts.push(Inst {
            results,
            op: Op::Call {
                func: callee_sig.lir_id,
                args: lir_args,
            },
        });
        self.apply_mut_ref_writebacks(&writebacks, cursor, completed)?;

        if let Some(status_val) = err_tag {
            let zero_tag = self.emit_const(&mut cursor.insts, Constant::I8(0));
            let is_err = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, status_val, zero_tag);
            let failed_bb = self.alloc_block();
            let ok_bb = self.alloc_block();
            let join_bb = self.alloc_block();
            let old_id = cursor.cur_bb_id;
            let old_params = std::mem::take(&mut cursor.cur_bb_params);
            let old_insts = std::mem::take(&mut cursor.insts);
            let old_vals = std::mem::take(&mut cursor.block_vals);
            completed.push(Block {
                id: old_id,
                hint: BlockHint::Normal,
                params: old_params,
                insts: old_insts,
                term: Term::Branch {
                    cond: is_err,
                    then_bb: failed_bb,
                    then_args: vec![],
                    else_bb: ok_bb,
                    else_args: vec![],
                },
            });

            let mut ok_cursor = BlockCursor {
                cur_bb_id: ok_bb,
                cur_bb_params: Vec::new(),
                insts: Vec::new(),
                block_vals: old_vals.clone(),
            };
            self.emit_store_ad_handler_reply(
                channel_ptr,
                &callee_sig.ret_repr,
                payload_val,
                ret_out_addr,
                &mut ok_cursor,
                completed,
            )?;
            completed.push(Block {
                id: ok_cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: ok_cursor.cur_bb_params,
                insts: ok_cursor.insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
            });

            let mut fail_insts = Vec::new();
            let err_ptr = if let Some(slot) = err_slot {
                self.load_slot(&mut fail_insts, slot, Ty::Ptr)
            } else {
                err_payload.ok_or_else(|| refuse("ad-handler-error-repr", &self.name))?
            };
            let err_imp = self.imports.channel_set_handler_error();
            self.call_rt_import_void(&mut fail_insts, err_imp, &[channel_ptr, err_ptr]);
            completed.push(Block {
                id: failed_bb,
                hint: BlockHint::Cold,
                params: vec![],
                insts: fail_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
            });

            cursor.cur_bb_id = join_bb;
            cursor.cur_bb_params = Vec::new();
            cursor.insts = Vec::new();
            cursor.block_vals = old_vals;
        } else {
            self.emit_store_ad_handler_reply(
                channel_ptr,
                &callee_sig.ret_repr,
                payload_val,
                ret_out_addr,
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    fn emit_store_ad_handler_reply(
        &mut self,
        channel_ptr: ValId,
        ret_repr: &ValueRepr,
        payload_val: Option<ValId>,
        ret_out_addr: Option<ValId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let boxed_ptr = match (ret_repr, payload_val, ret_out_addr) {
            (ValueRepr::Void | ValueRepr::Nil, _, _) => {
                self.emit_const(&mut cursor.insts, Constant::NullPtr)
            }
            (ValueRepr::Scalar(info), Some(v), _) => {
                self.box_to_value(LoweredValue::Scalar(v, *info), &mut cursor.insts)?
            }
            (ValueRepr::Handle(kind), Some(ptr), _) => {
                self.box_to_value(LoweredValue::Handle { ptr, kind: *kind }, &mut cursor.insts)?
            }
            (ValueRepr::RuntimeArray(_), Some(handle), _) => {
                self.box_to_value(LoweredValue::RuntimeArray { handle }, &mut cursor.insts)?
            }
            (ValueRepr::Physical(layout), _, Some(addr)) => self.box_to_value_typed(
                LoweredValue::Physical {
                    addr,
                    layout: layout.clone(),
                    base_place: PhysicalOrigin::Unknown,
                },
                None,
                cursor,
                completed,
                0,
            )?,
            _ => return Err(refuse("ad-handler-reply-repr", &self.name)),
        };
        let reply_imp = self.imports.channel_set_handler_reply();
        self.call_rt_import_void(&mut cursor.insts, reply_imp, &[channel_ptr, boxed_ptr]);
        Ok(())
    }

    /// Return `{kind, path}` open-data or message-text faults from a conversation;
    /// plain functions trap with `TRAP_KIND_PROGRAM_LOGIC`.
    pub(crate) fn emit_sermo_fault_crossing(
        &mut self,
        channel_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let failed_imp = self.imports.channel_failed();
        let failed = self.call_rt_import_val(&mut cursor.insts, failed_imp, &[channel_ptr], Ty::I8);
        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let is_failed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, failed, zero);
        let fault_bb = self.alloc_block();
        let ok_bb = self.alloc_block();
        let old_id = cursor.cur_bb_id;
        let old_params = std::mem::take(&mut cursor.cur_bb_params);
        let old_insts = std::mem::take(&mut cursor.insts);
        let old_vals = std::mem::take(&mut cursor.block_vals);
        completed.push(Block {
            id: old_id,
            hint: BlockHint::Normal,
            params: old_params,
            insts: old_insts,
            term: Term::Branch {
                cond: is_failed,
                then_bb: fault_bb,
                then_args: vec![],
                else_bb: ok_bb,
                else_args: vec![],
            },
        });

        let mut fault_cursor = BlockCursor {
            cur_bb_id: fault_bb,
            cur_bb_params: Vec::new(),
            insts: Vec::new(),
            block_vals: HashMap::new(),
        };
        let term = match self.err_repr.clone() {
            Some(ValueRepr::Handle(HandleKind::Value)) => {
                let rec_imp = self.imports.channel_fault_record();
                let rec = self.call_rt_import_val(
                    &mut fault_cursor.insts,
                    rec_imp,
                    &[channel_ptr],
                    Ty::Ptr,
                );
                self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: rec,
                        kind: HandleKind::Value,
                    },
                    &mut fault_cursor,
                    completed,
                )?
            }
            Some(ValueRepr::Handle(HandleKind::Text)) => {
                let msg_imp = self.imports.channel_fault_message();
                let msg = self.call_rt_import_val(
                    &mut fault_cursor.insts,
                    msg_imp,
                    &[channel_ptr],
                    Ty::Ptr,
                );
                self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: msg,
                        kind: HandleKind::Text,
                    },
                    &mut fault_cursor,
                    completed,
                )?
            }
            None => {
                let msg_imp = self.imports.channel_fault_message();
                let msg = self.call_rt_import_val(
                    &mut fault_cursor.insts,
                    msg_imp,
                    &[channel_ptr],
                    Ty::Ptr,
                );
                let kind_val = self.emit_const(
                    &mut fault_cursor.insts,
                    Constant::I32(TRAP_KIND_PROGRAM_LOGIC),
                );
                let trap_imp = self.imports.trap();
                self.call_rt_import_void(&mut fault_cursor.insts, trap_imp, &[msg, kind_val]);
                Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                }
            }
            Some(_) => return Err(refuse("sermo-fault-channel", &self.name)),
        };
        completed.push(Block {
            id: fault_cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: fault_cursor.cur_bb_params,
            insts: fault_cursor.insts,
            term,
        });

        cursor.cur_bb_id = ok_bb;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        cursor.block_vals = old_vals;
        Ok(())
    }
    /// Materialize a `sermo` channel reply as `Handle(Bytes)` (`[len: i64][bytes...]`).
    pub(crate) fn lower_channel_materialize_bytes(
        &mut self,
        channel_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let imp = self.imports.channel_materialize_bytes();
        let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
        self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
        Ok(LoweredValue::Handle {
            ptr,
            kind: HandleKind::Bytes,
        })
    }

    /// Materialize a `sermo` channel reply as `RuntimeArray(Text)` (`list<string>`).
    pub(crate) fn lower_channel_materialize_strs(
        &mut self,
        channel_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let imp = self.imports.channel_materialize_strs();
        let handle = self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
        self.emit_sermo_fault_crossing(channel_ptr, cursor, completed)?;
        Ok(LoweredValue::RuntimeArray { handle })
    }

    pub(crate) fn lower_channel_handle_arg(
        &mut self,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let [recv_op] = args else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        match self.lower_typed_operand(recv_op, cursor, completed, None)? {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Channel,
            } => Ok(ptr),
            _ => Err(refuse("runtime-call-channel", &self.name)),
        }
    }

    /// Lower `MirIntrinsic::Channel(op)` including directional views, send/flush/finish,
    /// close mailbox queries, cursor/drain, and receive frame construction.
    pub(crate) fn lower_channel_op_dest(
        &mut self,
        destination: &Option<MirPlace>,
        op: &radix_mir::MirSermoOp,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        self.lower_channel_op_impl(destination, op, args, cursor, completed)
    }

    /// Lower a `switch` over 128-bit integer scrutinees (`i128`/`u128` and wide signed/unsigned).
    /// Out-of-range case constants (including `MirConstant::Magnus` outside the scrutinee range)
    /// are statically skipped, matching CLIF semantics.
    pub(crate) fn lower_wide_int_switch(
        &mut self,
        scrut: ValId,
        info: ScalarInfo,
        cases: &[radix_mir::MirSwitchCase],
        default_bb: radix_lir::BlockId,
        cursor: &mut BlockCursor,
    ) -> Result<Term, LowerError> {
        let _ = cursor;
        let is_unsigned = info.is_unsigned() || info.is_raw_bits();
        let range = info.int_range();
        let mut next = default_bb;
        for case in cases.iter().rev() {
            let bits: Option<i128> = match &case.value {
                MirConstant::Int(n) => {
                    let v = i128::from(*n);
                    if (is_unsigned && v < 0) || range.is_some_and(|(lo, hi)| v < lo || v > hi) {
                        None
                    } else {
                        Some(v)
                    }
                }
                MirConstant::UInt(n) => {
                    let v = i128::from(*n);
                    if range.is_some_and(|(lo, hi)| v < lo || v > hi) {
                        None
                    } else {
                        Some(v)
                    }
                }
                MirConstant::Bool(b) => Some(i128::from(*b)),
                MirConstant::Magnus(digits) => {
                    if is_unsigned {
                        digits.parse::<u128>().ok().and_then(|u| {
                            if let Some((lo, hi)) = range
                                && (u < u128::try_from(lo.max(0)).unwrap_or(0)
                                    || !i128::try_from(u).is_ok_and(|v| v <= hi))
                            {
                                None
                            } else {
                                Some(u.cast_signed())
                            }
                        })
                    } else {
                        digits
                            .parse::<i128>()
                            .ok()
                            .filter(|&v| !range.is_some_and(|(lo, hi)| v < lo || v > hi))
                    }
                }
                MirConstant::Float(_) => return Err(refuse("non-int-switch-case", &self.name)),
                other => return Err(refuse(crate::emit::switch_constant_kind(other), &self.name)),
            };
            let bb = self.alloc_block();
            let mut insts = Vec::new();
            // Keep out-of-range case targets connected via a constant-false branch so
            // dominance validation stays sound without pruning function-level CFG blocks.
            let eq = if let Some(bits) = bits {
                let case_val = self.emit_const(&mut insts, Constant::I128(bits));
                self.emit_cmp(&mut insts, CmpOp::Eq, scrut, case_val)
            } else {
                self.emit_const(&mut insts, Constant::I8(0))
            };
            let target = self.resolve_block(case.target)?;
            self.extra_blocks.push(Block {
                id: bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts,
                term: Term::Branch {
                    cond: eq,
                    then_bb: target,
                    then_args: vec![],
                    else_bb: next,
                    else_args: vec![],
                },
            });
            next = bb;
        }
        Ok(Term::Jump {
            target: next,
            args: vec![],
        })
    }

    /// Lower `MirConstant::Magnus` in scalar context, widening to `Ty::I128` when the hint
    /// is narrower than 128 bits so store/comparison checks evaluate the full value.
    pub(crate) fn lower_magnus_scalar_fallback(
        &mut self,
        digits: &str,
        expected: Option<ScalarInfo>,
        insts: &mut Vec<Inst>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        if let Some(info) = expected
            && let Some(constant) = crate::wide::parse_magnus_for_i128(digits, info)
        {
            return Ok((self.emit_const(insts, constant), info));
        }
        if let Ok(v) = digits.parse::<i128>() {
            let info = ScalarInfo {
                ty: Ty::I128,
                policy: ScalarPolicy::TrappingSigned,
                bit_width: 128,
            };
            return Ok((self.emit_const(insts, Constant::I128(v)), info));
        }
        if let Ok(u) = digits.parse::<u128>() {
            let info = ScalarInfo {
                ty: Ty::I128,
                policy: ScalarPolicy::TrappingUnsigned,
                bit_width: 128,
            };
            return Ok((
                self.emit_const(insts, Constant::I128(u.cast_signed())),
                info,
            ));
        }
        Err(refuse("constant-magnus", &self.name))
    }

    /// Lower `MirCollectionOp::Append` on a `HandleKind::Bytes` receiver (including
    /// `Type::BoundedBytes { capacity }`, trapping with `BOUNDED_COLLECTION_PUSH_AT_CAPACITY`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_bytes_append(
        &mut self,
        destination: &Option<MirPlace>,
        recv_op: &MirOperand,
        bytes_ptr: ValId,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [_, item_op] = args else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let len = self.load_i64(&mut cursor.insts, bytes_ptr);
        if let Some(raw_ty) = self.operand_type_id(recv_op) {
            let mut cur = raw_ty;
            for _ in 0..64 {
                let Some(next) = peel_aliases(self.mir_ctx, cur) else {
                    break;
                };
                match self.types.get(next) {
                    radix_types::Type::Ref(_, inner) => cur = *inner,
                    radix_types::Type::BoundedBytes { capacity } => {
                        if let radix_types::IndexExpr::Literal(raw_cap) =
                            self.types.get_index(*capacity)
                            && let Ok(bound) = i64::try_from(*raw_cap)
                        {
                            let limit = self.emit_const(&mut cursor.insts, Constant::I64(bound));
                            let full = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, len, limit);
                            self.emit_message_trap_branch(
                                cursor,
                                completed,
                                full,
                                radix_runtime_contract::trap::text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
                                TRAP_KIND_PROGRAM_LOGIC,
                                TrapKind::ProgramLogic,
                            );
                        }
                        break;
                    }
                    _ => break,
                }
            }
        }
        let byte_hint = ScalarInfo {
            ty: Ty::I8,
            policy: ScalarPolicy::Bits,
            bit_width: 8,
        };
        let (raw_byte, raw_info) =
            self.lower_scalar_operand(item_op, cursor, completed, Some(byte_hint))?;
        let byte_val = if raw_info.ty == Ty::I8 {
            raw_byte
        } else {
            self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, raw_byte, Ty::I8)
        };
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let new_len = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: radix_lir::IntBinOp::Add,
                lhs: len,
                rhs: one,
            },
        );
        let hdr = self.emit_const(&mut cursor.insts, Constant::I64(8));
        let alloc_bytes = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: radix_lir::IntBinOp::Add,
                lhs: new_len,
                rhs: hdr,
            },
        );
        let align_v = self.emit_const(&mut cursor.insts, Constant::I64(8));
        let alloc_imp = self.imports.arena_alloc();
        let new_ptr = self.call_rt_import_val(
            &mut cursor.insts,
            alloc_imp,
            &[alloc_bytes, align_v],
            Ty::Ptr,
        );
        self.store_i64(&mut cursor.insts, new_ptr, new_len);
        let src_data = self.emit_ptr_offset(&mut cursor.insts, bytes_ptr, 8);
        let dst_data = self.emit_ptr_offset(&mut cursor.insts, new_ptr, 8);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::MemCopy {
                dst: dst_data,
                src: src_data,
                len,
            },
        });
        let tail_addr = self.emit_tagged(
            &mut cursor.insts,
            Ty::Ptr,
            Op::PtrAdd {
                base: dst_data,
                offset: len,
            },
        );
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: tail_addr,
                offset: 0,
                val: byte_val,
                flags: radix_lir::MemFlags::natural(),
            },
        });
        if let MirOperand::Place(place) = recv_op {
            let dst = self.resolve_place_typed(place, cursor, completed)?;
            self.write_resolved_place(
                dst,
                LoweredValue::Handle {
                    ptr: new_ptr,
                    kind: HandleKind::Bytes,
                },
                cursor,
                completed,
            )?;
        }
        self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
    }

    pub(crate) fn container_key_info(
        &self,
        recv_op: &MirOperand,
    ) -> Result<Option<(TypeId, ValueRepr)>, LowerError> {
        let Some(mut cur) = self.operand_type_id(recv_op) else {
            return Ok(None);
        };
        for _ in 0..64 {
            let Some(next) = peel_aliases(self.mir_ctx, cur) else {
                return Ok(None);
            };
            match self.types.get(next) {
                radix_types::Type::Ref(_, inner) => cur = *inner,
                radix_types::Type::Map(k, _)
                | radix_types::Type::Ledger(k, _)
                | radix_types::Type::Set(k) => {
                    let kr = crate::layout::classify_repr_with_channels(
                        self.mir_ctx,
                        radix_mir::MirType::semantic(*k),
                        &self.name,
                        self.channel_handles,
                    )?;
                    return Ok(Some((*k, kr)));
                }
                _ => return Ok(None),
            }
        }
        Ok(None)
    }

    pub(crate) fn maybe_attach_key_desc(
        &mut self,
        handle: ValId,
        key_ty: Option<TypeId>,
        key_repr: &ValueRepr,
        cursor: &mut BlockCursor,
    ) -> ValId {
        let mut buf = Vec::<u8>::new();
        let ok = match key_repr {
            ValueRepr::Handle(HandleKind::Inf) => {
                buf.extend_from_slice(&5u32.to_le_bytes()); // KEY_DESC_ROOT_MAGNUS
                true
            }
            ValueRepr::Handle(HandleKind::BoxedStruct(def)) => {
                let layout = crate::deep_copy::unbox_nominal_for_ty(
                    self.mir_ctx,
                    HandleKind::BoxedStruct(*def),
                    key_ty,
                    &self.name,
                    self.channel_handles,
                );
                layout.is_ok_and(|layout| {
                    encode_key_desc_node(self, &ValueRepr::Physical(layout), &mut buf, 0)
                })
            }
            ValueRepr::Physical(l)
                if matches!(
                    l.kind,
                    AggregateLayoutKind::Struct { .. } | AggregateLayoutKind::Option { .. }
                ) =>
            {
                encode_key_desc_node(self, key_repr, &mut buf, 0)
            }
            _ => return handle,
        };
        let desc_ptr = if ok {
            let data_id = self.data.intern_bytes(&buf);
            let base_ptr = self.emit_data_addr(&mut cursor.insts, data_id);
            self.emit_ptr_offset(&mut cursor.insts, base_ptr, 8)
        } else {
            self.emit_const(&mut cursor.insts, radix_lir::Constant::NullPtr)
        };
        let imp = self.imports.map_set_key_desc();
        self.call_rt_import_val(&mut cursor.insts, imp, &[handle, desc_ptr], Ty::Ptr)
    }

    pub(crate) fn prepare_container_key(
        &mut self,
        handle: ValId,
        key_op: &MirOperand,
        key_info: Option<&(TypeId, ValueRepr)>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let Some((key_ty, key_repr)) = key_info else {
            let key = self.lower_typed_operand(key_op, cursor, completed, None)?;
            return Ok((
                self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?,
                handle,
            ));
        };
        let ptr = self.maybe_attach_key_desc(handle, Some(*key_ty), key_repr, cursor);
        let key = self.lower_typed_operand(key_op, cursor, completed, Some(key_repr))?;
        let encoded = match key_repr {
            ValueRepr::Handle(HandleKind::Inf) => {
                let ptr = self.coerce_to_inf(key, &mut cursor.insts)?;
                let inf_val = LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Inf,
                };
                self.encode_array_elem_value(inf_val, key_repr, cursor, completed)?
            }
            ValueRepr::Physical(l)
                if matches!(
                    l.kind,
                    AggregateLayoutKind::Option { .. } | AggregateLayoutKind::Struct { .. }
                ) =>
            {
                self.encode_array_elem_value(key, key_repr, cursor, completed)?
            }
            _ => self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?,
        };
        Ok((encoded, ptr))
    }
}

impl crate::layout::ImportTable {
    pub(crate) fn map_set_key_desc(&mut self) -> radix_lir::ImportId {
        self.intern(
            radix_abi::SYMBOL_MAP_SET_KEY_DESC,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn channel_materialize_strs(&mut self) -> radix_lir::ImportId {
        self.intern(
            radix_abi::SYMBOL_SERMO_MATERIALIZE_STRS,
            vec![Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn channel_materialize_bytes(&mut self) -> radix_lir::ImportId {
        self.intern(
            radix_abi::SYMBOL_SERMO_MATERIALIZE_BYTES,
            vec![Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn channel_send(&mut self) -> radix_lir::ImportId {
        self.intern(
            radix_abi::SYMBOL_SERMO_SEND,
            vec![Ty::Ptr, Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn channel_flush(&mut self) -> radix_lir::ImportId {
        self.intern(radix_abi::SYMBOL_SERMO_FLUSH, vec![Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn channel_finish(&mut self) -> radix_lir::ImportId {
        self.intern(radix_abi::SYMBOL_SERMO_FINISH, vec![Ty::Ptr], vec![Ty::I32])
    }

    pub(crate) fn channel_close(&mut self) -> radix_lir::ImportId {
        self.intern(radix_abi::SYMBOL_SERMO_CLOSE, vec![Ty::Ptr], vec![Ty::I8])
    }

    pub(crate) fn channel_close_failed(&mut self) -> radix_lir::ImportId {
        self.intern(
            radix_abi::SYMBOL_SERMO_CLOSE_FAILED,
            vec![Ty::Ptr],
            vec![Ty::I8],
        )
    }

    pub(crate) fn channel_close_error(&mut self) -> radix_lir::ImportId {
        self.intern(
            radix_abi::SYMBOL_SERMO_CLOSE_ERROR,
            vec![Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn channel_receive(&mut self) -> radix_lir::ImportId {
        self.intern(
            radix_abi::SYMBOL_SERMO_RECEIVE,
            vec![Ty::Ptr],
            vec![Ty::Ptr],
        )
    }

    pub(crate) fn channel_route(&mut self) -> radix_lir::ImportId {
        self.intern(radix_abi::SYMBOL_SERMO_ROUTE, vec![Ty::Ptr], vec![Ty::Ptr])
    }

    pub(crate) fn channel_id(&mut self) -> radix_lir::ImportId {
        self.intern(radix_abi::SYMBOL_SERMO_ID, vec![Ty::Ptr], vec![Ty::Ptr])
    }
}

pub(crate) fn container_abi_value_kind(repr: &ValueRepr) -> u32 {
    if matches!(repr, ValueRepr::Handle(HandleKind::Inf)) {
        radix_abi::VALUE_KIND_MAGNUS
    } else {
        crate::layout::repr_abi_value_kind(repr)
    }
}

fn encode_key_desc_node(
    lowerer: &FnLowerer<'_>,
    repr: &ValueRepr,
    out: &mut Vec<u8>,
    depth: u32,
) -> bool {
    if depth > 16 {
        return false;
    }
    match repr {
        ValueRepr::Physical(layout) => match &layout.kind {
            AggregateLayoutKind::Struct { fields, .. } => {
                out.extend_from_slice(&2u32.to_le_bytes()); // KEY_DESC_STRUCT
                let Ok(count) = u32::try_from(fields.len()) else {
                    return false;
                };
                out.extend_from_slice(&count.to_le_bytes());
                for f in fields {
                    out.extend_from_slice(&f.offset.to_le_bytes());
                    if !encode_key_desc_node(lowerer, &f.repr, out, depth + 1) {
                        return false;
                    }
                }
                true
            }
            AggregateLayoutKind::Option {
                payload_offset,
                payload,
                ..
            } => {
                out.extend_from_slice(&3u32.to_le_bytes()); // KEY_DESC_OPTION
                out.extend_from_slice(&0u32.to_le_bytes()); // tag_offset
                out.extend_from_slice(&payload_offset.to_le_bytes());
                encode_key_desc_node(lowerer, payload, out, depth + 1)
            }
            _ => false,
        },
        ValueRepr::Handle(HandleKind::BoxedStruct(def)) => {
            let Ok(layout) = crate::deep_copy::unbox_nominal_for_ty(
                lowerer.mir_ctx,
                HandleKind::BoxedStruct(*def),
                None,
                &lowerer.name,
                lowerer.channel_handles,
            ) else {
                return false;
            };
            out.extend_from_slice(&4u32.to_le_bytes()); // KEY_DESC_DEREF_PTR
            encode_key_desc_node(lowerer, &ValueRepr::Physical(layout), out, depth + 1)
        }
        ValueRepr::Scalar(_)
        | ValueRepr::Handle(
            HandleKind::Text | HandleKind::Ascii | HandleKind::Inf | HandleKind::Instant,
        ) => {
            let kind = container_abi_value_kind(repr);
            out.extend_from_slice(&1u32.to_le_bytes()); // KEY_DESC_LEAF
            out.extend_from_slice(&kind.to_le_bytes());
            true
        }
        _ => false,
    }
}

#[cfg(test)]
#[path = "ad_routes_test.rs"]
mod tests;
