//! Elementwise array lifts (`MirCollectionOp::ArrayAdd..ArrayNot`) and `text_chars` /
//! `float_rem` runtime import helpers.
//!
//! Matches the `radix-mir-clif` oracle (`crates/radix-mir-clif/src/lower/lift.rs`) while
//! keeping `collections.rs` and `layout.rs` below their file-hygiene ceilings.

use crate::aggregate::LoweredValue;
use crate::collections::{bool_info, i64_info};
use crate::layout::{
    AggregateLayoutKind, HandleKind, ImportTable, PhysicalLayout, ValueRepr,
    classify_repr_with_channels, repr_abi_value_kind,
};
use crate::{
    BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarOverflowTrap, ScalarPolicy,
    StoreTrapInfo, refuse,
};
use radix_abi::{SYMBOL_TEXT_CHARS, TRAP_KIND_PROGRAM_LOGIC};
use radix_hir::{HirStoreKind, HirStoreSite};
use radix_lir::{
    BitOp, Block, CmpOp, Constant, ConvertOp, FloatBinOp, ImportId, Inst, IntBinOp, IntOvfOp,
    MemFlags, Op, TrapKind, Ty, ValId,
};
use radix_mir::{MirBinOp, MirCollectionOp, MirOperand, MirPlace, MirType};
use radix_runtime_contract::trap::text as trap_text;
use radix_types::{Type, TypeId};

impl ImportTable {
    /// `__faber_rt_v1_text_chars(arena, text_ptr: *const u8) -> *mut RtArray`.
    pub(crate) fn text_chars(&mut self) -> ImportId {
        self.intern(SYMBOL_TEXT_CHARS, vec![Ty::Ptr], vec![Ty::Ptr])
    }
}

/// Scalar operation selected by an elementwise array-lift intrinsic.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lift {
    Binary(MirBinOp),
    TrueDiv,
    Negate,
    Not,
}

/// Classify an array-lift intrinsic without emitting code.
pub(crate) fn classify_array_lift(op: &MirCollectionOp) -> Option<Lift> {
    Some(match op {
        MirCollectionOp::ArrayAdd => Lift::Binary(MirBinOp::Add),
        MirCollectionOp::ArraySub => Lift::Binary(MirBinOp::Sub),
        MirCollectionOp::ArrayMul => Lift::Binary(MirBinOp::Mul),
        MirCollectionOp::ArrayDiv => Lift::Binary(MirBinOp::Div),
        MirCollectionOp::ArrayMod => Lift::Binary(MirBinOp::Mod),
        MirCollectionOp::ArrayTrueDiv => Lift::TrueDiv,
        MirCollectionOp::ArrayNeg => Lift::Negate,
        MirCollectionOp::ArrayNot => Lift::Not,
        MirCollectionOp::ArrayAnd => Lift::Binary(MirBinOp::And),
        MirCollectionOp::ArrayOr => Lift::Binary(MirBinOp::Or),
        MirCollectionOp::ArrayLt => Lift::Binary(MirBinOp::Lt),
        MirCollectionOp::ArrayGt => Lift::Binary(MirBinOp::Gt),
        MirCollectionOp::ArrayLtEq => Lift::Binary(MirBinOp::LtEq),
        MirCollectionOp::ArrayGtEq => Lift::Binary(MirBinOp::GtEq),
        MirCollectionOp::ArrayValueEq => Lift::Binary(MirBinOp::Eq),
        MirCollectionOp::ArrayValueNotEq => Lift::Binary(MirBinOp::NotEq),
        _ => return None,
    })
}

fn mismatch_operation(lift: Lift) -> &'static str {
    match lift {
        Lift::Binary(MirBinOp::Add) => "add",
        Lift::Binary(MirBinOp::Sub) => "sub",
        Lift::Binary(MirBinOp::Mul) => "mul",
        Lift::Binary(MirBinOp::Div) => "div",
        Lift::Binary(MirBinOp::Mod) => "mod",
        Lift::TrueDiv => "true div",
        Lift::Binary(MirBinOp::Lt) => "lt",
        Lift::Binary(MirBinOp::Gt) => "gt",
        Lift::Binary(MirBinOp::LtEq) => "lt-eq",
        Lift::Binary(MirBinOp::GtEq) => "gt-eq",
        Lift::Binary(MirBinOp::Eq) => "value-eq",
        Lift::Binary(MirBinOp::NotEq) => "value-not-eq",
        Lift::Binary(MirBinOp::And) => "and",
        Lift::Binary(MirBinOp::Or) => "or",
        Lift::Not => "not",
        _ => "neg",
    }
}

fn dec_lift_bin_code(op: MirBinOp) -> Option<i32> {
    match op {
        MirBinOp::Add => Some(0),
        MirBinOp::Sub => Some(1),
        MirBinOp::Mul => Some(2),
        MirBinOp::Div => Some(3),
        MirBinOp::Mod => Some(4),
        _ => None,
    }
}

enum LiftOperandSource {
    RuntimeArray {
        handle: ValId,
        elem_repr: ValueRepr,
    },
    BoundedArray {
        addr: ValId,
        elem_repr: ValueRepr,
        elem_stride: u32,
        data_offset: u32,
    },
    Scalar {
        val: ValId,
        info: ScalarInfo,
    },
    Decimal {
        ptr: ValId,
    },
}

enum LiftElem {
    Scalar(ValId, ScalarInfo),
    Decimal(ValId),
}

enum LiftDest {
    RuntimeArray {
        handle: ValId,
        elem_repr: ValueRepr,
    },
    BoundedArray {
        slot: radix_lir::SlotId,
        addr: ValId,
        layout: PhysicalLayout,
        elem_repr: ValueRepr,
        elem_stride: u32,
        data_offset: u32,
    },
}

fn is_supported_elem_repr(repr: &ValueRepr) -> bool {
    matches!(
        repr,
        ValueRepr::Scalar(_) | ValueRepr::Handle(HandleKind::Decimal)
    )
}

fn is_modular_or_saturating(repr: &ValueRepr) -> bool {
    matches!(
        repr,
        ValueRepr::Scalar(info)
            if matches!(
                info.policy,
                ScalarPolicy::WrappingSigned
                    | ScalarPolicy::WrappingUnsigned
                    | ScalarPolicy::SaturatingSigned
                    | ScalarPolicy::SaturatingUnsigned
            )
    )
}

impl FnLowerer<'_> {
    /// Emit an elementwise array lift if `op` is `ArrayAdd..ArrayNot`.
    pub(crate) fn try_lower_array_lift(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(lift) = classify_array_lift(op) else {
            return Ok(false);
        };
        let Some(dst_place) = destination.as_ref() else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let arity = if matches!(lift, Lift::Negate | Lift::Not) {
            1
        } else {
            2
        };
        if args.len() != arity {
            return Err(refuse("runtime-call-collection", &self.name));
        }

        let dst_elem_ty = self.array_lift_elem_type(return_ty);
        let dst_repr =
            classify_repr_with_channels(self.mir_ctx, return_ty, &self.name, self.channel_handles)?;
        let (dst_elem_repr, dst_is_bounded) = match &dst_repr {
            ValueRepr::RuntimeArray(info) => ((*info.elem).clone(), None),
            ValueRepr::Physical(layout) => match &layout.kind {
                AggregateLayoutKind::BoundedArray {
                    capacity,
                    elem,
                    elem_stride,
                    data_offset,
                } => (
                    (**elem).clone(),
                    Some((layout.clone(), *capacity, *elem_stride, *data_offset)),
                ),
                _ => return Err(refuse("runtime-call-collection", &self.name)),
            },
            _ => return Err(refuse("runtime-call-collection", &self.name)),
        };
        if is_modular_or_saturating(&dst_elem_repr) || !is_supported_elem_repr(&dst_elem_repr) {
            return Err(refuse("runtime-call-collection", &self.name));
        }

        // Evaluate every operand once, in argument order, before length checks.
        let mut sources = Vec::with_capacity(arity);
        let mut length: Option<ValId> = None;
        for arg in args {
            let peek = self.peek_operand_repr(arg, &cursor.block_vals);
            let lowered = self.lower_typed_operand(arg, cursor, completed, peek.as_ref())?;
            let (src, list_len) = match lowered {
                LoweredValue::RuntimeArray { handle } => {
                    let Some(ValueRepr::RuntimeArray(info)) = peek else {
                        return Err(refuse("runtime-call-collection", &self.name));
                    };
                    let elem_repr = (*info.elem).clone();
                    if !is_supported_elem_repr(&elem_repr) {
                        return Err(refuse("runtime-call-collection", &self.name));
                    }
                    let len_imp = self.imports.array_length();
                    let len =
                        self.call_rt_import_val(&mut cursor.insts, len_imp, &[handle], Ty::I64);
                    (
                        LiftOperandSource::RuntimeArray { handle, elem_repr },
                        Some(len),
                    )
                }
                LoweredValue::Physical { addr, layout, .. }
                    if matches!(layout.kind, AggregateLayoutKind::BoundedArray { .. }) =>
                {
                    let AggregateLayoutKind::BoundedArray {
                        elem,
                        elem_stride,
                        data_offset,
                        ..
                    } = layout.kind
                    else {
                        unreachable!()
                    };
                    let elem_repr = *elem;
                    if !is_supported_elem_repr(&elem_repr) {
                        return Err(refuse("runtime-call-collection", &self.name));
                    }
                    let len = self.load_i64(&mut cursor.insts, addr);
                    (
                        LiftOperandSource::BoundedArray {
                            addr,
                            elem_repr,
                            elem_stride,
                            data_offset,
                        },
                        Some(len),
                    )
                }
                LoweredValue::Scalar(val, info) => (LiftOperandSource::Scalar { val, info }, None),
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Decimal,
                } => (LiftOperandSource::Decimal { ptr }, None),
                _ => return Err(refuse("runtime-call-collection", &self.name)),
            };
            if let Some(live) = list_len {
                match length {
                    None => length = Some(live),
                    Some(first) => {
                        let differ = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, first, live);
                        let msg = trap_text::list_lift_length_mismatch(mismatch_operation(lift));
                        self.emit_message_trap_branch(
                            cursor,
                            completed,
                            differ,
                            &msg,
                            TRAP_KIND_PROGRAM_LOGIC,
                            TrapKind::ProgramLogic,
                        );
                    }
                }
            }
            sources.push(src);
        }

        let Some(len_val) = length else {
            return Err(refuse("runtime-call-collection", &self.name));
        };

        // Allocate fresh result container before entering the loop.
        let dst = match dst_is_bounded {
            None => {
                let kind = i32::try_from(repr_abi_value_kind(&dst_elem_repr)).unwrap_or(0);
                let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(kind));
                let new_imp = self.imports.array_new();
                let handle =
                    self.call_rt_import_val(&mut cursor.insts, new_imp, &[kind_val], Ty::Ptr);
                LiftDest::RuntimeArray {
                    handle,
                    elem_repr: dst_elem_repr,
                }
            }
            Some((layout, capacity, elem_stride, data_offset)) => {
                let cap_val = self.emit_const(
                    &mut cursor.insts,
                    Constant::I64(i64::try_from(capacity).unwrap_or(i64::MAX)),
                );
                let over = self.emit_cmp(&mut cursor.insts, CmpOp::UGt, len_val, cap_val);
                self.emit_trap_branch(cursor, completed, over, TrapKind::IndexOutOfBounds);
                let slot = self.alloc_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.store_i64(&mut cursor.insts, addr, len_val);
                LiftDest::BoundedArray {
                    slot,
                    addr,
                    layout,
                    elem_repr: dst_elem_repr,
                    elem_stride,
                    data_offset,
                }
            }
        };

        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        self.store_i64(&mut cursor.insts, idx_addr, zero);

        self.emit_spread_loop(
            cursor,
            completed,
            idx_addr,
            len_val,
            |this, idx, bc, comp| {
                let mut picked = Vec::with_capacity(sources.len());
                for src in &sources {
                    let elem = match src {
                        LiftOperandSource::RuntimeArray { handle, elem_repr } => {
                            let get_imp = this.imports.array_get();
                            let raw = this.call_rt_import_val(
                                &mut bc.insts,
                                get_imp,
                                &[*handle, idx],
                                Ty::I64,
                            );
                            let val = this.decode_array_elem_value(&mut bc.insts, raw, elem_repr);
                            this.lowered_to_lift_elem(val)?
                        }
                        LiftOperandSource::BoundedArray {
                            addr,
                            elem_repr,
                            elem_stride,
                            data_offset,
                        } => {
                            let sv = this
                                .emit_const(&mut bc.insts, Constant::I64(i64::from(*elem_stride)));
                            let dv = this
                                .emit_const(&mut bc.insts, Constant::I64(i64::from(*data_offset)));
                            let eaddr =
                                this.emit_array_slot_addr(&mut bc.insts, *addr, idx, sv, dv);
                            let val = this.load_from_addr(&mut bc.insts, eaddr, elem_repr);
                            this.lowered_to_lift_elem(val)?
                        }
                        LiftOperandSource::Scalar { val, info } => LiftElem::Scalar(*val, *info),
                        LiftOperandSource::Decimal { ptr } => LiftElem::Decimal(*ptr),
                    };
                    picked.push(elem);
                }

                let computed = this.emit_lift_element(lift, &picked, bc, comp)?;
                match &dst {
                    LiftDest::RuntimeArray { handle, elem_repr } => {
                        let encoded = this.encode_lift_elem_value(
                            computed,
                            elem_repr,
                            dst_elem_ty,
                            bc,
                            comp,
                        )?;
                        let push_imp = this.imports.array_push();
                        let _next = this.call_rt_import_val(
                            &mut bc.insts,
                            push_imp,
                            &[*handle, encoded],
                            Ty::Ptr,
                        );
                    }
                    LiftDest::BoundedArray {
                        addr,
                        elem_repr,
                        elem_stride,
                        data_offset,
                        ..
                    } => {
                        let sv =
                            this.emit_const(&mut bc.insts, Constant::I64(i64::from(*elem_stride)));
                        let dv =
                            this.emit_const(&mut bc.insts, Constant::I64(i64::from(*data_offset)));
                        let eaddr = this.emit_array_slot_addr(&mut bc.insts, *addr, idx, sv, dv);
                        this.store_lift_elem_into_addr(
                            eaddr,
                            elem_repr,
                            dst_elem_ty,
                            computed,
                            bc,
                            comp,
                        )?;
                    }
                }
                Ok(())
            },
        )?;

        let out_val = match dst {
            LiftDest::RuntimeArray { handle, .. } => LoweredValue::RuntimeArray { handle },
            LiftDest::BoundedArray {
                slot, addr, layout, ..
            } => LoweredValue::Physical {
                addr,
                layout,
                base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
            },
        };
        let resolved = self.resolve_place_typed(dst_place, cursor, completed)?;
        self.write_resolved_place(resolved, out_val, cursor, completed)?;
        Ok(true)
    }

    fn array_lift_elem_type(&self, return_ty: MirType) -> Option<TypeId> {
        let resolved = crate::layout::peel_aliases(self.mir_ctx, return_ty.semantic_id())
            .unwrap_or(return_ty.semantic_id());
        match *self.types.get(resolved) {
            Type::Array(elem) | Type::BoundedArray { element: elem, .. } => Some(elem),
            _ => None,
        }
    }

    fn lift_elem_store_trap_info(
        &self,
        dst_elem_ty: Option<TypeId>,
        dst_info: ScalarInfo,
    ) -> Option<StoreTrapInfo> {
        let elem_ty = dst_elem_ty?;
        let site = HirStoreSite {
            kind: HirStoreKind::Element,
            slot: None,
            inferred_from: None,
            inferred_text: None,
        };
        let integer_overflow = dst_info.ty.is_int();
        Some(StoreTrapInfo {
            suffix: self.store_trap_suffix(&site, elem_ty, dst_info, integer_overflow),
            unsigned_slot: dst_info.is_unsigned(),
        })
    }

    fn encode_lift_elem_value(
        &mut self,
        val: LoweredValue,
        elem_repr: &ValueRepr,
        dst_elem_ty: Option<TypeId>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if let (ValueRepr::Scalar(dst_info), LoweredValue::Scalar(v, v_info)) = (elem_repr, &val) {
            let store_info = self.lift_elem_store_trap_info(dst_elem_ty, *dst_info);
            let trap = store_info
                .as_ref()
                .map_or(ScalarOverflowTrap::Bare, ScalarOverflowTrap::Store);
            let converted = self
                .finish_scalar_to_dst_with_store(cursor, completed, *v, *v_info, *dst_info, trap);
            if dst_info.ty == Ty::I128 {
                let slot = self.emit_arena_alloc(&mut cursor.insts, 16, 16);
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: slot,
                        offset: 0,
                        val: converted,
                        flags: MemFlags::natural(),
                    },
                });
                return Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, slot, Ty::I64));
            }
            return Ok(self.encode_runtime_elem(&mut cursor.insts, converted, *dst_info));
        }
        self.encode_array_elem_value(val, elem_repr, cursor, completed)
    }

    fn store_lift_elem_into_addr(
        &mut self,
        eaddr: ValId,
        elem_repr: &ValueRepr,
        dst_elem_ty: Option<TypeId>,
        val: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if let (ValueRepr::Scalar(dst_info), LoweredValue::Scalar(v, v_info)) = (elem_repr, &val) {
            let store_info = self.lift_elem_store_trap_info(dst_elem_ty, *dst_info);
            let trap = store_info
                .as_ref()
                .map_or(ScalarOverflowTrap::Bare, ScalarOverflowTrap::Store);
            let converted = self
                .finish_scalar_to_dst_with_store(cursor, completed, *v, *v_info, *dst_info, trap);
            cursor.insts.push(Inst {
                results: vec![],
                op: Op::Store {
                    addr: eaddr,
                    offset: 0,
                    val: converted,
                    flags: MemFlags::natural(),
                },
            });
            return Ok(());
        }
        self.store_into_offset(eaddr, 0, elem_repr, val, cursor, completed)
    }

    fn lowered_to_lift_elem(&self, val: LoweredValue) -> Result<LiftElem, LowerError> {
        match val {
            LoweredValue::Scalar(v, info) => Ok(LiftElem::Scalar(v, info)),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Decimal,
            } => Ok(LiftElem::Decimal(ptr)),
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    fn emit_lift_element(
        &mut self,
        lift: Lift,
        picked: &[LiftElem],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match (lift, picked) {
            (Lift::Negate, [LiftElem::Decimal(ptr)]) => {
                let imp = self.imports.dec_neg();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[*ptr], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Decimal,
                })
            }
            (Lift::Binary(op), [LiftElem::Decimal(a), LiftElem::Decimal(b)]) => {
                if let Some(code) = dec_lift_bin_code(op) {
                    let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                    let imp = self.imports.dec_binary();
                    let out = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[*a, *b, code_val],
                        Ty::Ptr,
                    );
                    Ok(LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Decimal,
                    })
                } else {
                    let imp = self.imports.dec_compare();
                    let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[*a, *b], Ty::I32);
                    let res = self.cmp_order_result_unordered_insts(op, ord, &mut cursor.insts)?;
                    Ok(LoweredValue::Scalar(res, bool_info()))
                }
            }
            (Lift::Negate, [LiftElem::Scalar(v, info)]) if info.ty.is_float() => {
                let neg = self.emit_float_neg(&mut cursor.insts, *v, info.ty);
                Ok(LoweredValue::Scalar(neg, *info))
            }
            (Lift::Negate, [LiftElem::Scalar(v, info)]) => {
                let v64 = self.fit_extend(&mut cursor.insts, *v, *info, Ty::I64);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let res =
                    self.emit_checked_i64_ovf(IntOvfOp::SSubOvf, zero, v64, cursor, completed);
                Ok(LoweredValue::Scalar(res, i64_info()))
            }
            (Lift::Not, [LiftElem::Scalar(v, info)]) if info.policy == ScalarPolicy::Bool => {
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let res = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, *v, one);
                Ok(LoweredValue::Scalar(res, bool_info()))
            }
            (Lift::TrueDiv, [LiftElem::Scalar(a, ai), LiftElem::Scalar(b, bi)]) => {
                if !ai.ty.is_float() && !bi.ty.is_float() {
                    let b64 = self.fit_extend(&mut cursor.insts, *b, *bi, Ty::I64);
                    let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let is_zero = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, b64, zero);
                    self.emit_message_trap_branch(
                        cursor,
                        completed,
                        is_zero,
                        trap_text::NUMERUS_DIVISION_FAILED,
                        TRAP_KIND_PROGRAM_LOGIC,
                        TrapKind::ProgramLogic,
                    );
                }
                let af = self.emit_lift_to_f64(&mut cursor.insts, *a, *ai);
                let bf = self.emit_lift_to_f64(&mut cursor.insts, *b, *bi);
                let out = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::F64,
                    Op::FloatBin {
                        op: FloatBinOp::Div,
                        lhs: af,
                        rhs: bf,
                    },
                );
                Ok(LoweredValue::Scalar(
                    out,
                    ScalarInfo {
                        ty: Ty::F64,
                        policy: ScalarPolicy::Float,
                        bit_width: 64,
                    },
                ))
            }
            (Lift::Binary(MirBinOp::And), [LiftElem::Scalar(a, ai), LiftElem::Scalar(b, bi)])
                if ai.policy == ScalarPolicy::Bool && bi.policy == ScalarPolicy::Bool =>
            {
                let out = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, *a, *b);
                Ok(LoweredValue::Scalar(out, bool_info()))
            }
            (Lift::Binary(MirBinOp::Or), [LiftElem::Scalar(a, ai), LiftElem::Scalar(b, bi)])
                if ai.policy == ScalarPolicy::Bool && bi.policy == ScalarPolicy::Bool =>
            {
                let out = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, *a, *b);
                Ok(LoweredValue::Scalar(out, bool_info()))
            }
            (
                Lift::Binary(op @ (MirBinOp::Eq | MirBinOp::NotEq)),
                [LiftElem::Scalar(a, ai), LiftElem::Scalar(b, bi)],
            ) if ai.policy == ScalarPolicy::Bool && bi.policy == ScalarPolicy::Bool => {
                let cmp = if op == MirBinOp::Eq {
                    CmpOp::Eq
                } else {
                    CmpOp::Ne
                };
                let out = self.emit_cmp(&mut cursor.insts, cmp, *a, *b);
                Ok(LoweredValue::Scalar(out, bool_info()))
            }
            (Lift::Binary(op), [LiftElem::Scalar(a, ai), LiftElem::Scalar(b, bi)])
                if !ai.ty.is_float() && !bi.ty.is_float() =>
            {
                if matches!(
                    op,
                    MirBinOp::Eq
                        | MirBinOp::NotEq
                        | MirBinOp::Lt
                        | MirBinOp::Gt
                        | MirBinOp::LtEq
                        | MirBinOp::GtEq
                ) {
                    let res = self.lower_cmp(op, *a, *b, *ai, *bi, &mut cursor.insts)?;
                    return Ok(LoweredValue::Scalar(res, bool_info()));
                }
                let a64 = self.fit_extend(&mut cursor.insts, *a, *ai, Ty::I64);
                let b64 = self.fit_extend(&mut cursor.insts, *b, *bi, Ty::I64);
                let res = match op {
                    MirBinOp::Add => {
                        self.emit_checked_i64_ovf(IntOvfOp::SAddOvf, a64, b64, cursor, completed)
                    }
                    MirBinOp::Sub => {
                        self.emit_checked_i64_ovf(IntOvfOp::SSubOvf, a64, b64, cursor, completed)
                    }
                    MirBinOp::Mul => {
                        self.emit_checked_i64_ovf(IntOvfOp::SMulOvf, a64, b64, cursor, completed)
                    }
                    MirBinOp::Div | MirBinOp::Mod => {
                        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                        let is_zero = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, b64, zero);
                        self.emit_message_trap_branch(
                            cursor,
                            completed,
                            is_zero,
                            trap_text::NUMERUS_DIVISION_FAILED,
                            TRAP_KIND_PROGRAM_LOGIC,
                            TrapKind::ProgramLogic,
                        );
                        if op == MirBinOp::Div {
                            let min_i64 =
                                self.emit_const(&mut cursor.insts, Constant::I64(i64::MIN));
                            let neg_one = self.emit_const(&mut cursor.insts, Constant::I64(-1));
                            let is_min = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, a64, min_i64);
                            let is_m1 = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, b64, neg_one);
                            let ovf =
                                self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, is_min, is_m1);
                            self.emit_trap_branch(cursor, completed, ovf, TrapKind::StoreOverflow);
                            self.emit_tagged(
                                &mut cursor.insts,
                                Ty::I64,
                                Op::IntBin {
                                    op: IntBinOp::SDivFloor,
                                    lhs: a64,
                                    rhs: b64,
                                },
                            )
                        } else {
                            self.emit_tagged(
                                &mut cursor.insts,
                                Ty::I64,
                                Op::IntBin {
                                    op: IntBinOp::SRemFloor,
                                    lhs: a64,
                                    rhs: b64,
                                },
                            )
                        }
                    }
                    _ => return Err(refuse("runtime-call-collection", &self.name)),
                };
                Ok(LoweredValue::Scalar(res, i64_info()))
            }
            (Lift::Binary(op), [LiftElem::Scalar(a, ai), LiftElem::Scalar(b, bi)])
                if ai.ty.is_float() || bi.ty.is_float() =>
            {
                let af = self.emit_lift_to_f64(&mut cursor.insts, *a, *ai);
                let bf = self.emit_lift_to_f64(&mut cursor.insts, *b, *bi);
                let f64_info = ScalarInfo {
                    ty: Ty::F64,
                    policy: ScalarPolicy::Float,
                    bit_width: 64,
                };
                match op {
                    MirBinOp::Add | MirBinOp::Sub | MirBinOp::Mul | MirBinOp::Div => {
                        let fop = match op {
                            MirBinOp::Add => FloatBinOp::Add,
                            MirBinOp::Sub => FloatBinOp::Sub,
                            MirBinOp::Mul => FloatBinOp::Mul,
                            _ => FloatBinOp::Div,
                        };
                        let out = self.emit_tagged(
                            &mut cursor.insts,
                            Ty::F64,
                            Op::FloatBin {
                                op: fop,
                                lhs: af,
                                rhs: bf,
                            },
                        );
                        Ok(LoweredValue::Scalar(out, f64_info))
                    }
                    MirBinOp::Mod => {
                        let out = self.emit_float_floor_rem(&mut cursor.insts, af, bf);
                        Ok(LoweredValue::Scalar(out, f64_info))
                    }
                    MirBinOp::Eq
                    | MirBinOp::NotEq
                    | MirBinOp::Lt
                    | MirBinOp::Gt
                    | MirBinOp::LtEq
                    | MirBinOp::GtEq => {
                        let res =
                            self.lower_cmp(op, af, bf, f64_info, f64_info, &mut cursor.insts)?;
                        Ok(LoweredValue::Scalar(res, bool_info()))
                    }
                    _ => Err(refuse("runtime-call-collection", &self.name)),
                }
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    fn emit_checked_i64_ovf(
        &mut self,
        op: IntOvfOp,
        lhs: ValId,
        rhs: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let res = self.alloc_val();
        let ovf = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(res, Ty::I64), (ovf, Ty::I8)],
            op: Op::IntBinOvf { op, lhs, rhs },
        });
        self.emit_trap_branch(cursor, completed, ovf, TrapKind::StoreOverflow);
        res
    }

    pub(crate) fn emit_lift_to_f64(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        info: ScalarInfo,
    ) -> ValId {
        match info.ty {
            Ty::F64 => val,
            Ty::F32 => self.emit_convert(insts, ConvertOp::FloatPromote, val, Ty::F64),
            _ if info.is_signed_int() => {
                self.emit_convert(insts, ConvertOp::SIntToFloat, val, Ty::F64)
            }
            _ => self.emit_convert(insts, ConvertOp::UIntToFloat, val, Ty::F64),
        }
    }

    /// Correct `fmod` to divisor-sign remainder, including signed zero.
    fn emit_float_floor_rem(&mut self, insts: &mut Vec<Inst>, a: ValId, b: ValId) -> ValId {
        let imp = self.imports.float_rem();
        let rest = self.call_rt_import_val(insts, imp, &[a, b], Ty::F64);
        let zero = self.emit_const(insts, Constant::F64(0.0));
        let exact = self.emit_cmp(insts, CmpOp::FEq, rest, zero);
        // `copysign(0.0, b)` keeps only `b`'s sign bit.
        let b_bits = self.emit_convert(insts, ConvertOp::Bitcast, b, Ty::I64);
        let sign_mask = self.emit_const(insts, Constant::I64(i64::MIN));
        let s_bits = self.emit_bit(insts, BitOp::And, Ty::I64, b_bits, sign_mask);
        let signed_zero = self.emit_convert(insts, ConvertOp::Bitcast, s_bits, Ty::F64);
        let rest_neg = self.emit_cmp(insts, CmpOp::FLt, rest, zero);
        let div_neg = self.emit_cmp(insts, CmpOp::FLt, b, zero);
        let differ = self.emit_bit(insts, BitOp::Xor, Ty::I8, rest_neg, div_neg);
        let shifted = self.emit_tagged(
            insts,
            Ty::F64,
            Op::FloatBin {
                op: FloatBinOp::Add,
                lhs: rest,
                rhs: b,
            },
        );
        let adjusted = self.emit_select(insts, Ty::F64, differ, shifted, rest);
        self.emit_select(insts, Ty::F64, exact, signed_zero, adjusted)
    }
}

#[cfg(test)]
#[path = "array_lifts_test.rs"]
mod array_lifts_test;
