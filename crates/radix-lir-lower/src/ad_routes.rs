//! Local `@answer` / `@ad` route resolution, direct handler dispatch, `sermo` fault crossing,
//! checked integer channel materialization, and shared failable error-return lowering.

use crate::aggregate::LoweredValue;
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
    peel_aliases(ctx, ty.semantic_id()).is_some_and(|id| channel_handles.contains(&id))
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
                    MirIntrinsic::Channel(_) => {}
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

/// Collect all peeled `TypeId`s produced by `MirIntrinsic::ChannelOpen` in `program`.
pub(crate) fn collect_channel_handle_types(
    program: &MirProgram,
    ctx: &MirValidationContext<'_>,
) -> HashSet<TypeId> {
    let mut handles = HashSet::new();
    for func in &program.functions {
        for block in &func.blocks {
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind
                    && matches!(call.intrinsic, MirIntrinsic::ChannelOpen)
                    && let Some(peeled) = peel_aliases(ctx, call.return_ty.semantic_id())
                {
                    handles.insert(peeled);
                }
            }
        }
    }
    handles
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
                            err_ptr, None, layout, err_val, cursor, completed,
                        )?;
                    } else if matches!(layout.kind, AggregateLayoutKind::Union { .. }) {
                        self.write_union_into_addr(
                            err_ptr, None, layout, err_val, cursor, completed,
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
            return self.invoke_ad_handler(
                handler_id,
                channel_ptr,
                Some(payload_op),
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
        if matches!(&callee_sig.ret_repr, ValueRepr::Physical(_)) {
            return Err(refuse("ad-handler-reply-repr", &self.name));
        }
        let mut results = Vec::new();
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

            let mut ok_insts = Vec::new();
            self.emit_store_ad_handler_reply(
                channel_ptr,
                &callee_sig.ret_repr,
                payload_val,
                &mut ok_insts,
            )?;
            completed.push(Block {
                id: ok_bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts: ok_insts,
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
                &mut cursor.insts,
            )?;
        }
        Ok(())
    }

    fn emit_store_ad_handler_reply(
        &mut self,
        channel_ptr: ValId,
        ret_repr: &ValueRepr,
        payload_val: Option<ValId>,
        insts: &mut Vec<Inst>,
    ) -> Result<(), LowerError> {
        let boxed_ptr = match (ret_repr, payload_val) {
            (ValueRepr::Void | ValueRepr::Nil, _) => self.emit_const(insts, Constant::NullPtr),
            (ValueRepr::Scalar(info), Some(v)) => {
                self.box_to_value(LoweredValue::Scalar(v, *info), insts)?
            }
            (ValueRepr::Handle(kind), Some(ptr)) => {
                self.box_to_value(LoweredValue::Handle { ptr, kind: *kind }, insts)?
            }
            (ValueRepr::RuntimeArray(_), Some(handle)) => {
                self.box_to_value(LoweredValue::RuntimeArray { handle }, insts)?
            }
            _ => return Err(refuse("ad-handler-reply-repr", &self.name)),
        };
        let reply_imp = self.imports.channel_set_handler_reply();
        self.call_rt_import_void(insts, reply_imp, &[channel_ptr, boxed_ptr]);
        Ok(())
    }

    /// Return `{kind, path}` open-data or message-text faults from a conversation;
    /// plain functions trap with `TRAP_KIND_PROGRAM_LOGIC`.
    fn emit_sermo_fault_crossing(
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
}

#[cfg(test)]
#[path = "ad_routes_test.rs"]
mod tests;
