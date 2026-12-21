//! `Text`/`Ascii` scalar indexing and `Text`/`Ascii`/`RuntimeArray` interval windowing.
//!
//! All `HandleKind::Ascii` handles are NUL-terminated while `faber-rt-v1` text helpers
//! require length-prefixed `HandleKind::Text` handles; every `Ascii` receiver is
//! converted through `text_from_ascii()` before calling `text_index`, `text_index_opt`,
//! or `text_range`, and converted back via `ascii_from_text()` when the result is `Ascii`.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, RT_ARRAY_OPT_INDEX, RuntimeArrayInfo,
    ValueRepr, classify_repr_with_channels,
};
use crate::{BlockCursor, FnLowerer, LowerError, refuse};
use radix_abi::TRAP_KIND_PROGRAM_LOGIC;
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, MemFlags, Op, Term, TrapKind, Ty,
    ValId,
};
use radix_mir::{MirOperand, MirPlace, MirType};
use radix_runtime_contract::trap::text::INTEGER_INDEX_OUT_OF_RANGE;

/// Continuation returned when a projection either terminates as a [`ResolvedPlace`]
/// or materializes a chained pointer slot for subsequent projections.
pub(crate) enum ProjectedStep {
    Done(ResolvedPlace),
    Next { addr: ValId, repr: ValueRepr },
}

impl<'a> FnLowerer<'a> {
    /// Load a pointer handle from `addr + static_offset`, widening the address if needed.
    fn load_ptr_at_offset(
        &mut self,
        addr: ValId,
        static_offset: u32,
        insts: &mut Vec<Inst>,
    ) -> ValId {
        let (base, load_off) = match i32::try_from(static_offset) {
            Ok(off) => (addr, off),
            Err(_) => (self.emit_ptr_offset(insts, addr, static_offset), 0),
        };
        let ptr = self.alloc_val();
        insts.push(Inst {
            results: vec![(ptr, Ty::Ptr)],
            op: Op::Load {
                addr: base,
                offset: load_off,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        ptr
    }

    /// Spill a pointer handle into a temporary 8-byte stack slot for chained projections.
    fn spill_ptr_slot(&mut self, ptr: ValId, insts: &mut Vec<Inst>) -> ValId {
        let slot = self.alloc_layout_slot(8, 8);
        let slot_addr = self.emit_stack_addr(insts, slot);
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: slot_addr,
                offset: 0,
                val: ptr,
                flags: MemFlags::natural(),
            },
        });
        slot_addr
    }

    /// Resolve a `MirProjection::Index` / `ProvenIndex` on `ValueRepr::RuntimeArray`.
    ///
    /// Interval indices call `SYMBOL_ARRAY_WINDOW`; scalar integer indices perform
    /// checked indexing and produce `ResolvedPlace::RuntimeArrayElem` (or follow a
    /// chained projection).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_runtime_array_index(
        &mut self,
        addr: ValId,
        static_offset: u32,
        info: RuntimeArrayInfo,
        idx_op: &MirOperand,
        is_last: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ProjectedStep, LowerError> {
        let handle = self.load_ptr_at_offset(addr, static_offset, &mut cursor.insts);
        let idx_val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
        if let LoweredValue::Handle {
            ptr: iv_ptr,
            kind: HandleKind::Interval,
        } = idx_val
        {
            let imp = self.imports.array_window();
            let windowed =
                self.call_rt_import_val(&mut cursor.insts, imp, &[handle, iv_ptr], Ty::Ptr);
            if is_last {
                return Ok(ProjectedStep::Done(ResolvedPlace::Computed(
                    LoweredValue::RuntimeArray { handle: windowed },
                )));
            }
            let slot_addr = self.spill_ptr_slot(windowed, &mut cursor.insts);
            return Ok(ProjectedStep::Next {
                addr: slot_addr,
                repr: ValueRepr::RuntimeArray(info),
            });
        }
        let idx_i64 = match idx_val {
            LoweredValue::Scalar(scalar_val, idx_info) if idx_info.ty.is_int() => {
                self.emit_runtime_index_check(handle, scalar_val, idx_info, cursor, completed)
            }
            LoweredValue::Physical {
                addr: waddr,
                layout,
                ..
            } if crate::wide::wide_spec(&layout).is_some() => {
                let narrowed = self.narrow_wide_index_to_i64(waddr, cursor, completed);
                let import = self.imports.array_length();
                let live_len =
                    self.call_rt_import_val(&mut cursor.insts, import, &[handle], Ty::I64);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, narrowed, zero);
                let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, narrowed, live_len);
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
                self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                narrowed
            }
            _ => return Err(refuse("non-int-array-index", &self.name)),
        };
        if is_last {
            return Ok(ProjectedStep::Done(ResolvedPlace::RuntimeArrayElem {
                handle,
                index: idx_i64,
                info,
            }));
        }
        let raw = self.emit_array_get(&mut cursor.insts, handle, idx_i64);
        match *info.elem {
            ValueRepr::Physical(layout) => {
                let next_addr =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
                Ok(ProjectedStep::Next {
                    addr: next_addr,
                    repr: ValueRepr::Physical(layout),
                })
            }
            ValueRepr::RuntimeArray(inner_info) => {
                let ptr = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
                let slot_addr = self.spill_ptr_slot(ptr, &mut cursor.insts);
                Ok(ProjectedStep::Next {
                    addr: slot_addr,
                    repr: ValueRepr::RuntimeArray(inner_info),
                })
            }
            ValueRepr::Handle(
                kind @ (HandleKind::Text
                | HandleKind::Ascii
                | HandleKind::BoxedStruct(_)
                | HandleKind::BoxedEnum(_)),
            ) => {
                let ptr = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
                let slot_addr = self.spill_ptr_slot(ptr, &mut cursor.insts);
                Ok(ProjectedStep::Next {
                    addr: slot_addr,
                    repr: ValueRepr::Handle(kind),
                })
            }
            _ => Err(refuse("place-projection-runtime-array-nested", &self.name)),
        }
    }

    fn emit_runtime_index_check(
        &mut self,
        handle: ValId,
        idx_val: ValId,
        idx_info: crate::ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> ValId {
        let import = self.imports.array_length();
        let live_len = self.call_rt_import_val(&mut cursor.insts, import, &[handle], Ty::I64);
        let (oob, idx_i64) = if idx_info.ty == Ty::I128 {
            // Match CLIF `operand.rs`: reject wide indices outside signed `i64` carrier first
            // with `integer index out of range` before checking live array length.
            let max_i64 = self.emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MAX)));
            let out_of_i64 = if idx_info.is_signed_int() {
                let min_i64 =
                    self.emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MIN)));
                let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx_val, min_i64);
                let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, idx_val, max_i64);
                self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above)
            } else {
                self.emit_cmp(&mut cursor.insts, CmpOp::UGt, idx_val, max_i64)
            };
            self.emit_message_trap_branch(
                cursor,
                completed,
                out_of_i64,
                INTEGER_INDEX_OUT_OF_RANGE,
                TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::ProgramLogic,
            );
            let idx_i64 = self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, idx_val, Ty::I64);
            let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
            let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx_i64, zero);
            let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx_i64, live_len);
            let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
            (oob, idx_i64)
        } else {
            let idx_i64 = self.fit_extend(&mut cursor.insts, idx_val, idx_info, Ty::I64);
            let oob = if idx_info.is_signed_int() {
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx_i64, zero);
                let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx_i64, live_len);
                self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi)
            } else {
                self.emit_cmp(&mut cursor.insts, CmpOp::UGe, idx_i64, live_len)
            };
            (oob, idx_i64)
        };
        self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
        idx_i64
    }

    /// Resolve a `MirProjection::Index` / `ProvenIndex` on `Text` or `Ascii`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn resolve_text_index(
        &mut self,
        addr: ValId,
        static_offset: u32,
        kind: HandleKind,
        idx_op: &MirOperand,
        is_last: bool,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ProjectedStep, LowerError> {
        let raw_ptr = self.load_ptr_at_offset(addr, static_offset, &mut cursor.insts);
        let text_ptr = if kind == HandleKind::Ascii {
            let imp = self.imports.text_from_ascii();
            self.call_rt_import_val(&mut cursor.insts, imp, &[raw_ptr], Ty::Ptr)
        } else {
            raw_ptr
        };
        let idx_val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
        let res_text = match idx_val {
            LoweredValue::Handle {
                ptr: iv_ptr,
                kind: HandleKind::Interval,
            } => {
                let imp = self.imports.text_range();
                self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, iv_ptr], Ty::Ptr)
            }
            LoweredValue::Scalar(scalar_val, idx_info)
                if idx_info.ty.is_int() && idx_info.ty != Ty::I128 =>
            {
                let idx_i64 = self.fit_extend(&mut cursor.insts, scalar_val, idx_info, Ty::I64);
                let imp = self.imports.text_index();
                self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, idx_i64], Ty::Ptr)
            }
            _ => return Err(refuse("non-int-text-index", &self.name)),
        };
        let out_ptr = if kind == HandleKind::Ascii {
            let imp = self.imports.ascii_from_text();
            self.call_rt_import_val(&mut cursor.insts, imp, &[res_text], Ty::Ptr)
        } else {
            res_text
        };
        if is_last {
            Ok(ProjectedStep::Done(ResolvedPlace::Computed(
                LoweredValue::Handle { ptr: out_ptr, kind },
            )))
        } else {
            let slot_addr = self.spill_ptr_slot(out_ptr, &mut cursor.insts);
            Ok(ProjectedStep::Next {
                addr: slot_addr,
                repr: ValueRepr::Handle(kind),
            })
        }
    }

    /// Lower `MirCollectionOp::Index` on a `RuntimeArray` (scalar index or interval window).
    pub(crate) fn lower_runtime_array_collection_index(
        &mut self,
        destination: &Option<MirPlace>,
        handle: ValId,
        idx_op: &MirOperand,
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let idx_val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
        if let LoweredValue::Handle {
            ptr: iv_ptr,
            kind: HandleKind::Interval,
        } = idx_val
        {
            let imp = self.imports.array_window();
            let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, iv_ptr], Ty::Ptr);
            return self.write_opt_dest(
                destination,
                LoweredValue::RuntimeArray { handle: out },
                cursor,
                completed,
            );
        }
        let dst_repr =
            classify_repr_with_channels(self.mir_ctx, return_ty, &self.name, self.channel_handles)?;
        let is_opt = matches!(
            dst_repr,
            ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Option { .. },
                ..
            })
        );
        if is_opt {
            let idx = match idx_val {
                LoweredValue::Scalar(scalar_val, idx_info) if idx_info.ty.is_int() => {
                    if idx_info.ty == Ty::I128 {
                        let max_i64 = self
                            .emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MAX)));
                        let fits = if idx_info.is_signed_int() {
                            let zero = self.emit_const(&mut cursor.insts, Constant::I128(0));
                            let ge_zero =
                                self.emit_cmp(&mut cursor.insts, CmpOp::SGe, scalar_val, zero);
                            let le_max =
                                self.emit_cmp(&mut cursor.insts, CmpOp::SLe, scalar_val, max_i64);
                            self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, ge_zero, le_max)
                        } else {
                            self.emit_cmp(&mut cursor.insts, CmpOp::ULe, scalar_val, max_i64)
                        };
                        let trunc = self.emit_convert(
                            &mut cursor.insts,
                            ConvertOp::Trunc,
                            scalar_val,
                            Ty::I64,
                        );
                        let neg_one = self.emit_const(&mut cursor.insts, Constant::I64(-1));
                        let sel = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(sel, Ty::I64)],
                            op: Op::Select {
                                cond: fits,
                                when_true: trunc,
                                when_false: neg_one,
                            },
                        });
                        sel
                    } else {
                        self.fit_extend(&mut cursor.insts, scalar_val, idx_info, Ty::I64)
                    }
                }
                LoweredValue::Physical {
                    addr: waddr,
                    layout,
                    ..
                } if crate::wide::wide_spec(&layout).is_some() => {
                    self.narrow_wide_index_fits_i64_opt(waddr, cursor)
                }
                _ => return Err(refuse("runtime-call-collection", &self.name)),
            };
            self.emit_array_opt_result(
                destination,
                handle,
                RT_ARRAY_OPT_INDEX,
                idx,
                &dst_repr,
                cursor,
                completed,
            )
        } else {
            let idx = match idx_val {
                LoweredValue::Scalar(scalar_val, idx_info) if idx_info.ty.is_int() => {
                    self.emit_runtime_index_check(handle, scalar_val, idx_info, cursor, completed)
                }
                LoweredValue::Physical {
                    addr: waddr,
                    layout,
                    ..
                } if crate::wide::wide_spec(&layout).is_some() => {
                    let narrowed = self.narrow_wide_index_to_i64(waddr, cursor, completed);
                    let import = self.imports.array_length();
                    let live_len =
                        self.call_rt_import_val(&mut cursor.insts, import, &[handle], Ty::I64);
                    let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, narrowed, zero);
                    let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, narrowed, live_len);
                    let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
                    self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                    narrowed
                }
                _ => return Err(refuse("runtime-call-collection", &self.name)),
            };
            let raw = self.emit_array_get(&mut cursor.insts, handle, idx);
            let decoded = self.decode_array_elem_value(&mut cursor.insts, raw, &dst_repr);
            self.write_opt_dest(destination, decoded, cursor, completed)
        }
    }

    /// Lower `MirCollectionOp::Index` on a length-prefixed `Text` handle (scalar index or interval window).
    pub(crate) fn lower_text_collection_index(
        &mut self,
        destination: &Option<MirPlace>,
        text_ptr: ValId,
        idx_op: &MirOperand,
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let dst_repr =
            classify_repr_with_channels(self.mir_ctx, return_ty, &self.name, self.channel_handles)?;
        let idx_val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
        if let LoweredValue::Handle {
            ptr: iv_ptr,
            kind: HandleKind::Interval,
        } = idx_val
        {
            let imp = self.imports.text_range();
            let res_text =
                self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, iv_ptr], Ty::Ptr);
            let (out, kind) = if matches!(dst_repr, ValueRepr::Handle(HandleKind::Ascii)) {
                let imp = self.imports.ascii_from_text();
                (
                    self.call_rt_import_val(&mut cursor.insts, imp, &[res_text], Ty::Ptr),
                    HandleKind::Ascii,
                )
            } else {
                (res_text, HandleKind::Text)
            };
            return self.write_opt_dest(
                destination,
                LoweredValue::Handle { ptr: out, kind },
                cursor,
                completed,
            );
        }
        let LoweredValue::Scalar(scalar_val, idx_info) = idx_val else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        if !idx_info.ty.is_int() || idx_info.ty == Ty::I128 {
            return Err(refuse("runtime-call-collection", &self.name));
        }
        let idx = self.fit_extend(&mut cursor.insts, scalar_val, idx_info, Ty::I64);
        if let ValueRepr::Physical(layout) = &dst_repr
            && let AggregateLayoutKind::Option {
                payload,
                payload_offset,
                ..
            } = &layout.kind
        {
            let imp = self.imports.text_index_opt();
            let ch_ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, idx], Ty::Ptr);
            let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
            let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, ch_ptr, null);
            let slot_addr = self.spill_ptr_slot(ch_ptr, &mut cursor.insts);
            if matches!(payload.as_ref(), ValueRepr::Handle(HandleKind::Ascii)) {
                self.convert_non_null_text_slot_to_ascii(
                    present, ch_ptr, slot_addr, cursor, completed,
                );
            }
            let Some(dst_place) = destination else {
                return Ok(());
            };
            let ResolvedPlace::Physical {
                addr: dst_addr,
                layout: dst_layout,
                ..
            } = self.resolve_place_typed(dst_place, cursor, completed)?
            else {
                return Err(refuse("runtime-call-collection", &self.name));
            };
            self.write_opt_from_flag(
                dst_addr,
                dst_layout.size,
                present,
                slot_addr,
                payload,
                *payload_offset,
                cursor,
                completed,
            )
        } else {
            let imp = self.imports.text_index();
            let res_text =
                self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, idx], Ty::Ptr);
            let (out, kind) = if matches!(dst_repr, ValueRepr::Handle(HandleKind::Ascii)) {
                let imp = self.imports.ascii_from_text();
                (
                    self.call_rt_import_val(&mut cursor.insts, imp, &[res_text], Ty::Ptr),
                    HandleKind::Ascii,
                )
            } else {
                (res_text, HandleKind::Text)
            };
            self.write_opt_dest(
                destination,
                LoweredValue::Handle { ptr: out, kind },
                cursor,
                completed,
            )
        }
    }

    fn convert_non_null_text_slot_to_ascii(
        &mut self,
        present: ValId,
        ch_ptr: ValId,
        slot_addr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) {
        let then_bb = self.alloc_block();
        let join_bb = self.alloc_block();
        let head = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: then_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        let saved_vals = head.block_vals.clone();
        completed.push(Block {
            id: head.cur_bb_id,
            hint: BlockHint::Normal,
            params: head.cur_bb_params,
            insts: head.insts,
            term: Term::Branch {
                cond: present,
                then_bb,
                then_args: vec![],
                else_bb: join_bb,
                else_args: vec![],
            },
        });
        let imp = self.imports.ascii_from_text();
        let ascii_ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[ch_ptr], Ty::Ptr);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: slot_addr,
                offset: 0,
                val: ascii_ptr,
                flags: MemFlags::natural(),
            },
        });
        let then_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: join_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals,
            },
        );
        completed.push(Block {
            id: then_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: then_done.cur_bb_params,
            insts: then_done.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![],
            },
        });
    }
}
