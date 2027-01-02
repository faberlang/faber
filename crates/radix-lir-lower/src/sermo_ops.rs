//! Sermo / channel operation lowering over `faber-rt-v1`:
//! directional views (`SendView`, `ReceiveView`), `Cursor`/`DrainCursor`,
//! `Send`, `Flush`, `Finish`, `Close`/`CloseFailed`/`CloseError`, and `Receive`.

use crate::aggregate::LoweredValue;
use crate::collections::i64_info;
use crate::extra_converts::{fresh, seal_br, seal_jmp};
use crate::layout::{AggregateLayoutKind, HandleKind, ValueRepr, peel_aliases};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_abi::{TRAP_KIND_PROGRAM_LOGIC, VALOR_CLASS_NIHIL, VALUE_KIND_TEXT, VALUE_KIND_VALOR};
use radix_lir::{
    Block, BlockHint, BlockId, CmpOp, Constant, ConvertOp, Inst, IntBinOp, MemFlags, Op, Term,
    TrapKind, Ty, ValId,
};
use radix_mir_core::{
    MirCallee, MirConversion, MirIntrinsic, MirLocalId, MirOperand, MirPlace, MirProgram,
    MirSermoOp, MirStatementKind, MirTempId, MirTerminatorKind, MirValidationContext, MirValueKind,
};
use radix_types::{Type, TypeId};
use std::collections::{HashMap, HashSet};

/// True when `ty_id` (after peeling aliases) names a built-in conversation or
/// directional-view struct (`sermo`, `meus`, `tuus`, or any opaque struct).
pub(crate) fn is_sermo_struct_type(ctx: &MirValidationContext<'_>, ty_id: TypeId) -> bool {
    let Some(peeled) = peel_aliases(ctx, ty_id) else {
        return false;
    };
    let types = ctx.types.as_table();
    let def = match types.get(peeled) {
        Type::Struct(def) => *def,
        Type::Applied(base, _) => {
            let Some(base_id) = peel_aliases(ctx, *base) else {
                return false;
            };
            let Type::Struct(def) = types.get(base_id) else {
                return false;
            };
            *def
        }
        _ => return false,
    };
    ctx.opaque_structs.contains(&def)
        || ctx.sermo_def == Some(def)
        || ctx.meus_def == Some(def)
        || ctx.tuus_def == Some(def)
}

fn is_channel_candidate_struct(ctx: &MirValidationContext<'_>, ty_id: TypeId) -> bool {
    let Some(peeled) = peel_aliases(ctx, ty_id) else {
        return false;
    };
    if is_sermo_struct_type(ctx, peeled) {
        return true;
    }
    let types = ctx.types.as_table();
    let def = match types.get(peeled) {
        Type::Struct(def) => *def,
        Type::Applied(base, _) => {
            let Some(base_id) = peel_aliases(ctx, *base) else {
                return false;
            };
            let Type::Struct(def) = types.get(base_id) else {
                return false;
            };
            *def
        }
        _ => return false,
    };
    !ctx.struct_field_order.contains_key(&def)
}

fn operand_ty_from_maps(
    op: &MirOperand,
    local_tys: &HashMap<MirLocalId, TypeId>,
    temp_tys: &HashMap<MirTempId, TypeId>,
) -> Option<TypeId> {
    match op {
        MirOperand::Place(place) if place.projections.is_empty() => match place.base {
            radix_mir_core::MirPlaceBase::Local(id) => local_tys.get(&id).copied(),
            radix_mir_core::MirPlaceBase::Temp(id) => temp_tys.get(&id).copied(),
        },
        MirOperand::Temp(id) => temp_tys.get(id).copied(),
        _ => None,
    }
}

/// Collect all peeled `TypeId`s representing `sermo` / `meus` / `tuus` handles in `program`.
///
/// Seeds from `ctx.sermo_def` / `ctx.meus_def` / `ctx.tuus_def` / `ctx.opaque_structs`,
/// `ChannelOpen` / `SendView` / `ReceiveView` return types, and `Channel(op)` /
/// `ChannelSetOpener` receiver types, then propagates through local calls, assigns, and
/// channel-to-channel conversions (e.g. passing typed `sermo<In, Out>` to bare `sermo`).
pub(crate) fn collect_channel_handle_types_impl(
    program: &MirProgram,
    ctx: &MirValidationContext<'_>,
) -> HashSet<TypeId> {
    let mut handles = HashSet::new();
    let mut fn_param_tys: HashMap<radix_mir_core::MirFunctionId, Vec<TypeId>> = HashMap::new();
    let mut fn_maps = Vec::with_capacity(program.functions.len());

    let maybe_insert = |handles: &mut HashSet<TypeId>, ty: TypeId| {
        if let Some(peeled) = peel_aliases(ctx, ty) {
            handles.insert(peeled);
        }
    };
    let maybe_insert_sermo = |handles: &mut HashSet<TypeId>, ty: TypeId| {
        if is_sermo_struct_type(ctx, ty)
            && let Some(peeled) = peel_aliases(ctx, ty)
        {
            handles.insert(peeled);
        }
    };

    for func in &program.functions {
        let mut local_tys = HashMap::new();
        let mut temp_tys = HashMap::new();
        let mut param_tys = Vec::with_capacity(func.params.len());
        for param in &func.params {
            let sid = param.ty.semantic_id();
            local_tys.insert(param.local, sid);
            param_tys.push(sid);
            maybe_insert_sermo(&mut handles, sid);
        }
        fn_param_tys.insert(func.id, param_tys);
        for local in &func.locals {
            let sid = local.ty.semantic_id();
            local_tys.insert(local.id, sid);
            maybe_insert_sermo(&mut handles, sid);
        }
        for temp in &func.temps {
            let sid = temp.ty.semantic_id();
            temp_tys.insert(temp.id, sid);
            maybe_insert_sermo(&mut handles, sid);
        }
        for block in &func.blocks {
            for stmt in &block.statements {
                if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                    maybe_insert_sermo(&mut handles, call.return_ty.semantic_id());
                    match &call.intrinsic {
                        MirIntrinsic::ChannelOpen => {
                            maybe_insert(&mut handles, call.return_ty.semantic_id());
                        }
                        MirIntrinsic::Channel(op) => {
                            if matches!(op, MirSermoOp::SendView | MirSermoOp::ReceiveView) {
                                maybe_insert(&mut handles, call.return_ty.semantic_id());
                            }
                            if !matches!(op, MirSermoOp::DrainCursor | MirSermoOp::ReleaseStorage)
                                && let Some(recv) = call.args.first()
                                && let Some(ty) = operand_ty_from_maps(recv, &local_tys, &temp_tys)
                            {
                                maybe_insert(&mut handles, ty);
                            }
                        }
                        MirIntrinsic::ChannelSetOpener => {
                            if let Some(recv) = call.args.first()
                                && let Some(ty) = operand_ty_from_maps(recv, &local_tys, &temp_tys)
                            {
                                maybe_insert(&mut handles, ty);
                            }
                        }
                        MirIntrinsic::Convert(conv) => {
                            maybe_insert_sermo(&mut handles, conv.source_ty.semantic_id());
                            maybe_insert_sermo(&mut handles, conv.target_ty.semantic_id());
                        }
                        _ => {}
                    }
                }
            }
        }
        fn_maps.push((func, local_tys, temp_tys));
    }

    // Fixed-point propagate across call args -> param types, direct assigns, and conversions
    // targeting opaque or fieldless conversation structs (never user structs with fields).
    let mut changed = true;
    while changed {
        changed = false;
        let mut to_add = Vec::new();
        let mut add_if_candidate = |ty: TypeId| {
            if let Some(peeled) = peel_aliases(ctx, ty)
                && is_channel_candidate_struct(ctx, peeled)
                && !handles.contains(&peeled)
            {
                to_add.push(peeled);
            }
        };
        for &(func, ref local_tys, ref temp_tys) in &fn_maps {
            for block in &func.blocks {
                for stmt in &block.statements {
                    match &stmt.kind {
                        MirStatementKind::Call { callee, args, .. } => {
                            if let MirCallee::Function(fid) = callee
                                && let Some(ptys) = fn_param_tys.get(fid)
                            {
                                for (arg, &pty) in args.iter().zip(ptys.iter()) {
                                    if let Some(aty) =
                                        operand_ty_from_maps(arg, local_tys, temp_tys)
                                        && let Some(ap) = peel_aliases(ctx, aty)
                                        && handles.contains(&ap)
                                    {
                                        add_if_candidate(pty);
                                    }
                                }
                            }
                        }
                        MirStatementKind::Assign { place, value } => {
                            if let MirValueKind::Operand(op) = &value.kind
                                && place.projections.is_empty()
                                && let Some(src_ty) = operand_ty_from_maps(op, local_tys, temp_tys)
                                && let Some(sp) = peel_aliases(ctx, src_ty)
                                && handles.contains(&sp)
                            {
                                let dst_ty = match place.base {
                                    radix_mir_core::MirPlaceBase::Local(id) => local_tys.get(&id),
                                    radix_mir_core::MirPlaceBase::Temp(id) => temp_tys.get(&id),
                                };
                                if let Some(&dt) = dst_ty {
                                    add_if_candidate(dt);
                                }
                            }
                        }
                        MirStatementKind::RuntimeCall {
                            call:
                                radix_mir_core::MirRuntimeCall {
                                    intrinsic: MirIntrinsic::Convert(conv),
                                    ..
                                },
                            ..
                        } => {
                            if let Some(sp) = peel_aliases(ctx, conv.source_ty.semantic_id())
                                && handles.contains(&sp)
                            {
                                add_if_candidate(conv.target_ty.semantic_id());
                            }
                        }
                        _ => {}
                    }
                }
                if let MirTerminatorKind::TryCall { callee, args, .. } = &block.terminator.kind
                    && let MirCallee::Function(fid) = callee
                    && let Some(ptys) = fn_param_tys.get(fid)
                {
                    for (arg, &pty) in args.iter().zip(ptys.iter()) {
                        if let Some(aty) = operand_ty_from_maps(arg, local_tys, temp_tys)
                            && let Some(ap) = peel_aliases(ctx, aty)
                            && handles.contains(&ap)
                        {
                            add_if_candidate(pty);
                        }
                    }
                }
            }
        }
        for ty in to_add {
            if handles.insert(ty) {
                changed = true;
            }
        }
    }
    handles
}

pub(super) fn sermo_int_bounds(info: ScalarInfo) -> Option<(i64, i64)> {
    if info.ty == Ty::I128 || (info.is_unsigned() && info.bit_width >= 64) {
        return None;
    }
    if info.is_unsigned() {
        let max = match info.bit_width {
            8 => i64::from(u8::MAX),
            16 => i64::from(u16::MAX),
            32 => i64::from(u32::MAX),
            _ => return None,
        };
        Some((0, max))
    } else {
        match info.bit_width {
            8 => Some((i64::from(i8::MIN), i64::from(i8::MAX))),
            16 => Some((i64::from(i16::MIN), i64::from(i16::MAX))),
            32 => Some((i64::from(i32::MIN), i64::from(i32::MAX))),
            64 => Some((i64::MIN, i64::MAX)),
            _ => None,
        }
    }
}

fn is_b8_scalar_repr(repr: &ValueRepr) -> bool {
    matches!(
        repr,
        ValueRepr::Scalar(info) if info.is_raw_bits() && info.bit_width == 8
    )
}

impl FnLowerer<'_> {
    /// Lower all `MirIntrinsic::Channel(op)` operations over `faber-rt-v1`.
    pub(crate) fn lower_channel_op_impl(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirSermoOp,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        use radix_runtime_contract::trap::text as trap_text;

        match op {
            MirSermoOp::ReleaseStorage => self.lower_channel_op(op, args, cursor, completed),
            MirSermoOp::DrainCursor => {
                let [cursor_op] = args else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let LoweredValue::RuntimeArray { handle, info } =
                    self.lower_typed_operand(cursor_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let start = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let end = self.emit_const(&mut cursor.insts, Constant::I64(i64::MAX));
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(crate::layout::RT_ARRAY_RANGE_SLICE as i32),
                );
                let imp = self.imports.array_range();
                let copied = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[handle, mode, start, end],
                    Ty::Ptr,
                );
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray {
                        handle: copied,
                        info,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::SendView => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: channel_ptr,
                        kind: HandleKind::Channel,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::ReceiveView => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let id =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, channel_ptr, Ty::I64);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let neg = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: zero,
                        rhs: id,
                    },
                );
                let view_ptr =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, neg, Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: view_ptr,
                        kind: HandleKind::Channel,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::Cursor { .. } => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                // Preserve the directional channel handle as the cursor carrier (CLIF parity).
                if destination.is_some() {
                    let info = self.runtime_array_info_for_dest(destination, &cursor.block_vals)?;
                    self.write_opt_dest(
                        destination,
                        LoweredValue::RuntimeArray {
                            handle: channel_ptr,
                            info,
                        },
                        cursor,
                        completed,
                    )?;
                }
                Ok(())
            }
            MirSermoOp::Send => {
                let [recv_op, item_op] = args else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let LoweredValue::Handle {
                    ptr: channel_ptr,
                    kind: HandleKind::Channel,
                } = self.lower_typed_operand(recv_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let item = self.lower_typed_operand(item_op, cursor, completed, None)?;
                let boxed = match item {
                    LoweredValue::Void => self.emit_const(&mut cursor.insts, Constant::NullPtr),
                    other => self.box_to_value_typed(other, None, cursor, completed, 0)?,
                };
                let imp = self.imports.channel_send();
                let sent =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr, boxed], Ty::I8);
                let open = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let closed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, sent, open);
                self.emit_message_trap_branch(
                    cursor,
                    completed,
                    closed,
                    trap_text::SERMO_SEND_HALF_CLOSED,
                    TRAP_KIND_PROGRAM_LOGIC,
                    TrapKind::ProgramLogic,
                );
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirSermoOp::Flush => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_flush();
                let flushed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I8);
                let open = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let closed = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, flushed, open);
                self.emit_message_trap_branch(
                    cursor,
                    completed,
                    closed,
                    trap_text::SERMO_FLUSH_AFTER_CLOSED_SEND_HALF,
                    TRAP_KIND_PROGRAM_LOGIC,
                    TrapKind::ProgramLogic,
                );
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirSermoOp::Finish => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_finish();
                let terminal =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I32);
                let Some(dst_place) = destination else {
                    return Ok(());
                };
                let Some(dst_ty) = self.operand_type_id(&MirOperand::Place(dst_place.clone()))
                else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let dst_repr = crate::layout::classify_repr_with_channels(
                    self.mir_ctx,
                    radix_mir_core::MirType::semantic(dst_ty),
                    &self.name,
                    self.channel_handles,
                )?;
                let ValueRepr::Physical(layout) = dst_repr else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                let AggregateLayoutKind::Enum { variants, .. } = &layout.kind else {
                    return Err(refuse("runtime-call-channel", &self.name));
                };
                if variants.len() < 7 {
                    return Err(refuse("runtime-call-channel", &self.name));
                }
                let done_tag = self.emit_const(&mut cursor.insts, Constant::I32(variants[4].tag));
                let err_tag = self.emit_const(&mut cursor.insts, Constant::I32(variants[5].tag));
                let cancel_tag = self.emit_const(&mut cursor.insts, Constant::I32(variants[6].tag));
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let one = self.emit_const(&mut cursor.insts, Constant::I32(1));
                let is_done = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, terminal, zero);
                let is_err = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, terminal, one);
                let err_or_cancel =
                    self.emit_select(&mut cursor.insts, Ty::I32, is_err, err_tag, cancel_tag);
                let tag_val =
                    self.emit_select(&mut cursor.insts, Ty::I32, is_done, done_tag, err_or_cancel);
                let slot = self.alloc_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.store_through(&mut cursor.insts, addr, tag_val);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Physical {
                        addr,
                        layout,
                        base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::Close => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_close();
                let closed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I8);
                let info = crate::collections::bool_info();
                let val = self.canonicalize(&mut cursor.insts, closed, info);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(val, info),
                    cursor,
                    completed,
                )
            }
            MirSermoOp::CloseFailed => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_close_failed();
                let failed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::I8);
                let info = crate::collections::bool_info();
                let val = self.canonicalize(&mut cursor.insts, failed, info);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(val, info),
                    cursor,
                    completed,
                )
            }
            MirSermoOp::CloseError => {
                let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
                let imp = self.imports.channel_close_error();
                let ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[channel_ptr], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )
            }
            MirSermoOp::Receive { .. } => {
                self.lower_channel_receive(destination, args, cursor, completed)
            }
            _ => Err(refuse("runtime-call-channel", &self.name)),
        }
    }

    /// Lower `Handle(Channel)` materializations that `runtime.rs::try_lower_handle_convert`
    /// leaves unhandled:
    /// - Any materialization carrying `conv.recovery` or `conv.recovery_block` (`⊥`)
    /// - `RuntimeArray(b8)` (`list<b8>` unpacked from `sermo_materialize_bytes`)
    /// - `RuntimeArray(T)` (non-text, non-b8), `Handle(Ascii | Map | Ledger | BoxedStruct)`,
    ///   `Physical(Struct)`, and `Physical(Option)` (decoded via `channel_materialize_value`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_lower_channel_materialize_extra(
        &mut self,
        dest: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_ty: TypeId,
        dst_ty: TypeId,
        src_r: &ValueRepr,
        dst_r: &ValueRepr,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        if !matches!(src_r, ValueRepr::Handle(HandleKind::Channel))
            || matches!(dst_r, ValueRepr::Handle(HandleKind::Channel))
        {
            return Ok(false);
        }
        let has_recovery = conv.recovery.is_some() || conv.recovery_block.is_some();
        let handled_by_base = match dst_r {
            ValueRepr::Void
            | ValueRepr::Handle(HandleKind::Text | HandleKind::Value | HandleKind::Bytes) => true,
            ValueRepr::Scalar(info) => match info.policy {
                ScalarPolicy::Bool | ScalarPolicy::Float => true,
                _ => sermo_int_bounds(*info).is_some(),
            },
            ValueRepr::RuntimeArray(info) => {
                matches!(info.elem.as_ref(), ValueRepr::Handle(HandleKind::Text))
            }
            _ => false,
        };
        if !has_recovery && handled_by_base {
            return Ok(false);
        }

        // Only handle destinations we can actually materialize cleanly; otherwise leave
        // the caller to return the standard refusal.
        let supported = match dst_r {
            ValueRepr::Void
            | ValueRepr::Handle(
                HandleKind::Text
                | HandleKind::Value
                | HandleKind::Bytes
                | HandleKind::Ascii
                | HandleKind::Map
                | HandleKind::Ledger
                | HandleKind::BoxedStruct(_),
            )
            | ValueRepr::RuntimeArray(_) => true,
            ValueRepr::Scalar(info) => match info.policy {
                ScalarPolicy::Bool | ScalarPolicy::Float => true,
                _ => sermo_int_bounds(*info).is_some(),
            },
            ValueRepr::Physical(layout) => matches!(
                layout.kind,
                AggregateLayoutKind::Option { .. } | AggregateLayoutKind::Struct { .. }
            ),
            _ => false,
        };
        if !supported {
            return Ok(false);
        }

        self.check_channel_materialize_origin(arg)?;
        let LoweredValue::Handle {
            ptr: channel_ptr,
            kind: HandleKind::Channel,
        } = self.lower_typed_operand(arg, cur, comp, Some(src_r))?
        else {
            return Err(refuse("runtime-call-convert", &self.name));
        };

        let saved_vals = cur.block_vals.clone();
        // Materialize raw leaf output first so the runtime fault mailbox is populated.
        enum RawReply {
            Void,
            Text(ValId),
            Bytes(ValId),
            Strs(ValId),
            Int(ValId, ScalarInfo),
            Valor(ValId),
        }
        let raw = match dst_r {
            ValueRepr::Void => {
                let imp = self.imports.channel_materialize_value();
                self.call_rt_import_val(&mut cur.insts, imp, &[channel_ptr], Ty::Ptr);
                RawReply::Void
            }
            ValueRepr::Handle(HandleKind::Text) => {
                let imp = self.imports.channel_materialize_text();
                let ptr = self.call_rt_import_val(&mut cur.insts, imp, &[channel_ptr], Ty::Ptr);
                RawReply::Text(ptr)
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let imp = self.imports.channel_materialize_bytes();
                let ptr = self.call_rt_import_val(&mut cur.insts, imp, &[channel_ptr], Ty::Ptr);
                RawReply::Bytes(ptr)
            }
            ValueRepr::RuntimeArray(info)
                if matches!(info.elem.as_ref(), ValueRepr::Handle(HandleKind::Text)) =>
            {
                let imp = self.imports.channel_materialize_strs();
                let ptr = self.call_rt_import_val(&mut cur.insts, imp, &[channel_ptr], Ty::Ptr);
                RawReply::Strs(ptr)
            }
            ValueRepr::RuntimeArray(info) if is_b8_scalar_repr(&info.elem) => {
                let imp = self.imports.channel_materialize_bytes();
                let ptr = self.call_rt_import_val(&mut cur.insts, imp, &[channel_ptr], Ty::Ptr);
                RawReply::Bytes(ptr)
            }
            ValueRepr::Scalar(info)
                if !matches!(info.policy, ScalarPolicy::Bool | ScalarPolicy::Float) =>
            {
                let Some((low, high)) = sermo_int_bounds(*info) else {
                    return Ok(false);
                };
                let fb = self.emit_const(&mut cur.insts, Constant::I64(0));
                let lo_val = self.emit_const(&mut cur.insts, Constant::I64(low));
                let hi_val = self.emit_const(&mut cur.insts, Constant::I64(high));
                let mat = self.imports.channel_materialize_integer();
                let v64 = self.call_rt_import_val(
                    &mut cur.insts,
                    mat,
                    &[channel_ptr, fb, lo_val, hi_val],
                    Ty::I64,
                );
                RawReply::Int(v64, *info)
            }
            _ => {
                let mat = self.imports.channel_materialize_value();
                let vp = self.call_rt_import_val(&mut cur.insts, mat, &[channel_ptr], Ty::Ptr);
                RawReply::Valor(vp)
            }
        };

        // Branch on `channel_failed` when recovery is present; otherwise cross faults normally.
        let mut recovery_join: Option<(BlockId, BlockId)> = None;
        if has_recovery {
            let failed_imp = self.imports.channel_failed();
            let failed =
                self.call_rt_import_val(&mut cur.insts, failed_imp, &[channel_ptr], Ty::I8);
            let zero = self.emit_const(&mut cur.insts, Constant::I8(0));
            let is_failed = self.emit_cmp(&mut cur.insts, CmpOp::Ne, failed, zero);
            if let Some(rec_bb) = conv.recovery_block {
                let ok_bb = self.alloc_block();
                let tgt = self.resolve_block(rec_bb)?;
                seal_br(cur, comp, is_failed, tgt, ok_bb, ok_bb, saved_vals.clone());
            } else {
                let fail_bb = self.alloc_block();
                let ok_bb = self.alloc_block();
                let done_bb = self.alloc_block();
                seal_br(
                    cur,
                    comp,
                    is_failed,
                    fail_bb,
                    ok_bb,
                    fail_bb,
                    saved_vals.clone(),
                );
                let fail_term =
                    self.emit_recovery_fail_term(dest, conv, dst_r, done_bb, cur, comp)?;
                let fail_done = std::mem::replace(cur, fresh(ok_bb, saved_vals.clone()));
                comp.push(Block {
                    id: fail_done.cur_bb_id,
                    hint: BlockHint::Cold,
                    params: fail_done.cur_bb_params,
                    insts: fail_done.insts,
                    term: fail_term,
                });
                recovery_join = Some((fail_bb, done_bb));
            }
        } else {
            self.emit_sermo_fault_crossing(channel_ptr, cur, comp)?;
        }

        // Convert the materialized raw value into `dst_r`.
        let wrote_dest = match (raw, dst_r) {
            (RawReply::Void, ValueRepr::Void) => {
                self.write_opt_dest(dest, LoweredValue::Void, cur, comp)?;
                true
            }
            (RawReply::Text(ptr), ValueRepr::Handle(HandleKind::Text)) => {
                self.write_opt_dest(
                    dest,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Text,
                    },
                    cur,
                    comp,
                )?;
                true
            }
            (RawReply::Bytes(ptr), ValueRepr::Handle(HandleKind::Bytes)) => {
                self.write_opt_dest(
                    dest,
                    LoweredValue::Handle {
                        ptr,
                        kind: HandleKind::Bytes,
                    },
                    cur,
                    comp,
                )?;
                true
            }
            (RawReply::Strs(handle), ValueRepr::RuntimeArray(info)) => {
                self.write_opt_dest(
                    dest,
                    LoweredValue::RuntimeArray {
                        handle,
                        info: info.clone(),
                    },
                    cur,
                    comp,
                )?;
                true
            }
            (RawReply::Bytes(bytes_ptr), ValueRepr::RuntimeArray(info)) => {
                let handle = self.unpack_bytes_to_b8_array(bytes_ptr, info.value_kind, cur, comp);
                self.write_opt_dest(
                    dest,
                    LoweredValue::RuntimeArray {
                        handle,
                        info: info.clone(),
                    },
                    cur,
                    comp,
                )?;
                true
            }
            (RawReply::Int(v64, info), ValueRepr::Scalar(_)) => {
                let status_imp = self.imports.channel_integer_status();
                let status =
                    self.call_rt_import_val(&mut cur.insts, status_imp, &[channel_ptr], Ty::I32);
                let zero = self.emit_const(&mut cur.insts, Constant::I32(0));
                let bad = self.emit_cmp(&mut cur.insts, CmpOp::Ne, status, zero);
                if let Some(rec_bb) = conv.recovery_block {
                    let ok_bb = self.alloc_block();
                    let tgt = self.resolve_block(rec_bb)?;
                    seal_br(cur, comp, bad, tgt, ok_bb, ok_bb, saved_vals.clone());
                } else if let Some((fail_bb, _done_bb)) = recovery_join {
                    let ok_bb = self.alloc_block();
                    seal_br(cur, comp, bad, fail_bb, ok_bb, ok_bb, saved_vals.clone());
                } else {
                    self.emit_conversion_status_trap_branch(cur, comp, bad, status);
                }
                let val = if info.ty == Ty::I64 {
                    v64
                } else {
                    let trunc = self.emit_convert(&mut cur.insts, ConvertOp::Trunc, v64, info.ty);
                    self.canonicalize(&mut cur.insts, trunc, info)
                };
                self.write_opt_dest(dest, LoweredValue::Scalar(val, info), cur, comp)?;
                true
            }
            (RawReply::Valor(vp), ValueRepr::Handle(HandleKind::Value)) => {
                self.write_opt_dest(
                    dest,
                    LoweredValue::Handle {
                        ptr: vp,
                        kind: HandleKind::Value,
                    },
                    cur,
                    comp,
                )?;
                true
            }
            (RawReply::Valor(vp), ValueRepr::Physical(opt_layout))
                if matches!(opt_layout.kind, AggregateLayoutKind::Option { .. }) =>
            {
                let opt_val = self.decode_valor_option(vp, opt_layout, cur, comp)?;
                self.write_opt_dest(dest, opt_val, cur, comp)?;
                true
            }
            (RawReply::Valor(vp), other) => {
                // Delegate `Bool`, `Float`, `RuntimeArray`, `Ascii`, `Map`, `Ledger`,
                // `BoxedStruct`, and `Physical(Struct)` to the existing strict `valor` decoder.
                self.xconv_valor_ptr(vp, dest, conv, src_ty, dst_ty, other, cur, comp)?
            }
            _ => false,
        };
        if !wrote_dest {
            return Err(refuse("runtime-call-convert", &self.name));
        }

        if let Some((_fail_bb, done_bb)) = recovery_join {
            seal_jmp(cur, comp, done_bb, done_bb, saved_vals);
        }
        Ok(true)
    }

    fn unpack_bytes_to_b8_array(
        &mut self,
        bytes_ptr: ValId,
        elem_kind: u32,
        cur: &mut BlockCursor,
        comp: &mut Vec<Block>,
    ) -> ValId {
        let len = self.emit_tagged(
            &mut cur.insts,
            Ty::I64,
            Op::Load {
                addr: bytes_ptr,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        );
        let arr = self.emit_array_new(&mut cur.insts, elem_kind);
        let idx_slot = self.i64_slot(&mut cur.insts, 0);
        let [hdr_bb, body_bb, done_bb] = self.ab();
        let saved = cur.block_vals.clone();
        seal_jmp(cur, comp, hdr_bb, hdr_bb, saved.clone());
        let i = self.emit_tagged(
            &mut cur.insts,
            Ty::I64,
            Op::Load {
                addr: idx_slot,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        );
        let cond = self.emit_cmp(&mut cur.insts, CmpOp::SLt, i, len);
        seal_br(cur, comp, cond, body_bb, done_bb, body_bb, saved.clone());
        let elem_ptr = self.ptr_add(&mut cur.insts, bytes_ptr, i);
        let byte = self.ld_u8_z(&mut cur.insts, elem_ptr, 8);
        let push_imp = self.imports.array_push();
        self.call_rt_import_val(&mut cur.insts, push_imp, &[arr, byte], Ty::Ptr);
        let next_i = self.i64_add(&mut cur.insts, i, 1);
        self.store_through(&mut cur.insts, idx_slot, next_i);
        seal_jmp(cur, comp, hdr_bb, done_bb, saved);
        arr
    }

    fn decode_valor_option(
        &mut self,
        present_ptr: ValId,
        opt_layout: &crate::layout::PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let AggregateLayoutKind::Option {
            payload_offset,
            payload,
            ..
        } = &opt_layout.kind
        else {
            return Err(refuse("runtime-call-sermo", &self.name));
        };
        let class = self.emit_const(&mut cursor.insts, Constant::I32(VALOR_CLASS_NIHIL as i32));
        let zero_origin = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let is_imp = self.imports.value_is();
        let is_nil = self.call_rt_import_val(
            &mut cursor.insts,
            is_imp,
            &[present_ptr, class, zero_origin],
            Ty::I8,
        );
        let slot = self.alloc_layout_slot(opt_layout.size, opt_layout.align);
        let addr = self.emit_stack_addr(&mut cursor.insts, slot);
        let zero_i8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let nil_cond = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, is_nil, zero_i8);
        let [nil_bb, some_bb, join_bb] = self.ab();
        let old_vals = cursor.block_vals.clone();
        seal_br(
            cursor,
            completed,
            nil_cond,
            nil_bb,
            some_bb,
            nil_bb,
            old_vals.clone(),
        );
        let tag0 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        self.store_through(&mut cursor.insts, addr, tag0);
        seal_jmp(cursor, completed, join_bb, some_bb, old_vals.clone());
        let tag1 = self.emit_const(&mut cursor.insts, Constant::I8(1));
        self.store_through(&mut cursor.insts, addr, tag1);
        let inner_val = self.extract_received_present(present_ptr, payload, cursor, completed)?;
        let pay_addr = self.emit_ptr_offset(&mut cursor.insts, addr, *payload_offset);
        self.store_received_field(pay_addr, inner_val, &mut cursor.insts);
        seal_jmp(cursor, completed, join_bb, join_bb, old_vals);
        Ok(LoweredValue::Physical {
            addr,
            layout: opt_layout.clone(),
            base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
        })
    }

    fn lower_channel_receive(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let channel_ptr = self.lower_channel_handle_arg(args, cursor, completed)?;
        let Some(dst_place) = destination else {
            let recv_imp = self.imports.channel_receive();
            self.call_rt_import_val(&mut cursor.insts, recv_imp, &[channel_ptr], Ty::Ptr);
            return Ok(());
        };
        let Some(dst_ty) = self.operand_type_id(&MirOperand::Place(dst_place.clone())) else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let dst_repr = crate::layout::classify_repr_with_channels(
            self.mir_ctx,
            radix_mir_core::MirType::semantic(dst_ty),
            &self.name,
            self.channel_handles,
        )?;
        let ValueRepr::Physical(opt_layout) = dst_repr else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let AggregateLayoutKind::Option {
            payload_ty,
            payload_offset,
            payload,
        } = &opt_layout.kind
        else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let (frame_layout, boxed_frame) = match payload.as_ref() {
            ValueRepr::Physical(l) => (l.clone(), false),
            ValueRepr::Handle(HandleKind::BoxedStruct(def)) => (
                crate::deep_copy::unbox_nominal_for_ty(
                    self.mir_ctx,
                    HandleKind::BoxedStruct(*def),
                    Some(*payload_ty),
                    &self.name,
                    self.channel_handles,
                )?,
                true,
            ),
            _ => return Err(refuse("runtime-call-channel", &self.name)),
        };
        let AggregateLayoutKind::Struct { fields, .. } = &frame_layout.kind else {
            return Err(refuse("runtime-call-channel", &self.name));
        };
        let Some(interner) = self.interner else {
            return Err(refuse("runtime-call-channel", &self.name));
        };

        let recv_imp = self.imports.channel_receive();
        let received =
            self.call_rt_import_val(&mut cursor.insts, recv_imp, &[channel_ptr], Ty::Ptr);
        let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        let has_frame = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, received, null_ptr);

        let opt_slot = self.alloc_layout_slot(opt_layout.size, opt_layout.align);
        let opt_addr = self.emit_stack_addr(&mut cursor.insts, opt_slot);
        let present_bb = self.alloc_block();
        let absent_bb = self.alloc_block();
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
                cond: has_frame,
                then_bb: present_bb,
                then_args: vec![],
                else_bb: absent_bb,
                else_args: vec![],
            },
        });

        let mut absent_insts = Vec::new();
        let zero_tag = self.emit_const(&mut absent_insts, Constant::I8(0));
        self.store_through(&mut absent_insts, opt_addr, zero_tag);
        completed.push(Block {
            id: absent_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: absent_insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![],
            },
        });

        let mut present_cursor = BlockCursor {
            cur_bb_id: present_bb,
            cur_bb_params: Vec::new(),
            insts: Vec::new(),
            block_vals: old_vals.clone(),
        };
        let one_tag = self.emit_const(&mut present_cursor.insts, Constant::I8(1));
        self.store_through(&mut present_cursor.insts, opt_addr, one_tag);
        let pay_slot = self.emit_ptr_offset(&mut present_cursor.insts, opt_addr, *payload_offset);
        let frame_addr = if boxed_frame {
            let sz = self.emit_const(
                &mut present_cursor.insts,
                Constant::I64(frame_layout.size.into()),
            );
            let al = self.emit_const(
                &mut present_cursor.insts,
                Constant::I64(frame_layout.align.max(1).into()),
            );
            let alloc = self.imports.arena_alloc();
            let p = self.call_rt_import_val(&mut present_cursor.insts, alloc, &[sz, al], Ty::Ptr);
            self.store_through(&mut present_cursor.insts, pay_slot, p);
            p
        } else {
            pay_slot
        };
        for field in fields {
            let field_name = interner.resolve(field.name).to_owned();
            let field_addr =
                self.emit_ptr_offset(&mut present_cursor.insts, frame_addr, field.offset);
            match field_name.as_str() {
                "data" => {
                    let val = self.extract_received_present(
                        received,
                        &field.repr,
                        &mut present_cursor,
                        completed,
                    )?;
                    self.store_received_field(field_addr, val, &mut present_cursor.insts);
                }
                "call" => {
                    let imp = self.imports.channel_route();
                    let route_ptr = self.call_rt_import_val(
                        &mut present_cursor.insts,
                        imp,
                        &[channel_ptr],
                        Ty::Ptr,
                    );
                    self.store_through(&mut present_cursor.insts, field_addr, route_ptr);
                }
                "parent_id" => {
                    let imp = self.imports.channel_id();
                    let id_ptr = self.call_rt_import_val(
                        &mut present_cursor.insts,
                        imp,
                        &[channel_ptr],
                        Ty::Ptr,
                    );
                    self.store_through(&mut present_cursor.insts, field_addr, id_ptr);
                }
                "status" => {
                    if let ValueRepr::Physical(status_layout) = &field.repr
                        && let AggregateLayoutKind::Enum { variants, .. } = &status_layout.kind
                        && let Some(item_var) = variants.get(1)
                    {
                        self.store_i32_tag(&mut present_cursor.insts, field_addr, item_var.tag);
                    } else {
                        return Err(refuse("runtime-call-channel", &self.name));
                    }
                }
                _ => {
                    if let ValueRepr::Physical(l) = &field.repr
                        && matches!(l.kind, AggregateLayoutKind::Option { .. })
                    {
                        let zero = self.emit_const(&mut present_cursor.insts, Constant::I8(0));
                        self.store_through(&mut present_cursor.insts, field_addr, zero);
                    } else {
                        return Err(refuse("runtime-call-channel", &self.name));
                    }
                }
            }
        }
        completed.push(Block {
            id: present_cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: present_cursor.cur_bb_params,
            insts: present_cursor.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![],
            },
        });

        cursor.cur_bb_id = join_bb;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        cursor.block_vals = old_vals;
        self.write_opt_dest(
            destination,
            LoweredValue::Physical {
                addr: opt_addr,
                layout: opt_layout,
                base_place: crate::aggregate::PhysicalOrigin::FreshSlot(opt_slot),
            },
            cursor,
            completed,
        )
    }

    fn store_received_field(&mut self, addr: ValId, val: LoweredValue, insts: &mut Vec<Inst>) {
        match val {
            LoweredValue::Void | LoweredValue::Nil => {}
            LoweredValue::Scalar(v, _) => self.store_through(insts, addr, v),
            LoweredValue::Handle { ptr, .. } => self.store_through(insts, addr, ptr),
            LoweredValue::RuntimeArray { handle, .. } => self.store_through(insts, addr, handle),
            LoweredValue::Physical {
                addr: src, layout, ..
            } => self.emit_mem_copy(insts, addr, src, layout.size),
        }
    }

    fn extract_received_present(
        &mut self,
        present_ptr: ValId,
        target_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match target_repr {
            ValueRepr::Void => Ok(LoweredValue::Void),
            ValueRepr::Nil => Ok(LoweredValue::Nil),
            ValueRepr::Handle(HandleKind::Value) => Ok(LoweredValue::Handle {
                ptr: present_ptr,
                kind: HandleKind::Value,
            }),
            ValueRepr::Handle(HandleKind::Text) => {
                let empty_id = self.data.intern_text("");
                let empty = self.emit_data_addr(&mut cursor.insts, empty_id);
                let imp = self.imports.value_get_text_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, empty], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Text,
                })
            }
            ValueRepr::Handle(HandleKind::Ascii) => {
                let empty_id = self.data.intern_ascii("");
                let empty = self.emit_data_addr(&mut cursor.insts, empty_id);
                let imp = self.imports.value_get_ascii_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, empty], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Ascii,
                })
            }
            ValueRepr::Handle(HandleKind::Bytes) => {
                let empty_id = self.data.intern_bytes(&[]);
                let empty = self.emit_data_addr(&mut cursor.insts, empty_id);
                let imp = self.imports.value_get_octeti_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, empty], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Bytes,
                })
            }
            ValueRepr::Handle(HandleKind::Map) => {
                let k = self.emit_const(&mut cursor.insts, Constant::I32(VALUE_KIND_TEXT as i32));
                let v = self.emit_const(&mut cursor.insts, Constant::I32(VALUE_KIND_VALOR as i32));
                let m = self.imports.map_new();
                let fb = self.call_rt_import_val(&mut cursor.insts, m, &[k, v], Ty::Ptr);
                let imp = self.imports.value_get_map_or();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, fb], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Map,
                })
            }
            ValueRepr::RuntimeArray(info) => {
                let fb = self.emit_array_new(&mut cursor.insts, info.value_kind);
                let imp = self.imports.value_get_array_or();
                let handle =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, fb], Ty::Ptr);
                Ok(LoweredValue::RuntimeArray {
                    handle,
                    info: info.clone(),
                })
            }
            ValueRepr::Scalar(info) => match info.policy {
                ScalarPolicy::Bool => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::I8(0));
                    let imp = self.imports.value_get_i1_or();
                    let v =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[present_ptr, fb], Ty::I8);
                    Ok(LoweredValue::Scalar(
                        self.canonicalize(&mut cursor.insts, v, *info),
                        *info,
                    ))
                }
                ScalarPolicy::Float => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::F64(0.0));
                    let imp = self.imports.value_get_f64_or();
                    let v64 = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[present_ptr, fb],
                        Ty::F64,
                    );
                    let f64_info = ScalarInfo {
                        ty: Ty::F64,
                        policy: ScalarPolicy::Float,
                        bit_width: 64,
                    };
                    let v = self.finish_scalar_to_dst(cursor, completed, v64, f64_info, *info);
                    Ok(LoweredValue::Scalar(v, *info))
                }
                _ => {
                    let fb = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let imp = self.imports.value_get_i64_or();
                    let v64 = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[present_ptr, fb],
                        Ty::I64,
                    );
                    let v = if info.ty == Ty::I64 {
                        v64
                    } else if info.ty == Ty::I128 {
                        self.fit_extend(&mut cursor.insts, v64, i64_info(), Ty::I128)
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, v64, info.ty)
                    };
                    Ok(LoweredValue::Scalar(
                        self.canonicalize(&mut cursor.insts, v, *info),
                        *info,
                    ))
                }
            },
            ValueRepr::Physical(opt_layout)
                if matches!(opt_layout.kind, AggregateLayoutKind::Option { .. }) =>
            {
                self.decode_valor_option(present_ptr, opt_layout, cursor, completed)
            }
            _ => Err(refuse("runtime-call-channel", &self.name)),
        }
    }
}
