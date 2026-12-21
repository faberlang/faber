//! Full P0 `MirCollectionOp` catalog, non-scalar `RuntimeArray` boxing/unboxing,
//! aggregate spreads, `FormatValue` specs, `Convert` recovery/defaults/shaped,
//! and text/char/word-bit/pow/read-all/duplicate intrinsics.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, RT_ARRAY_OPT_ARG_MAX, RT_ARRAY_OPT_ARG_MIN,
    RT_ARRAY_OPT_FIRST, RT_ARRAY_OPT_INDEX, RT_ARRAY_OPT_LAST, RT_ARRAY_OPT_REMOVE_FIRST,
    RT_ARRAY_OPT_REMOVE_LAST, RT_ARRAY_RANGE_DROP_FIRST, RT_ARRAY_RANGE_SLICE, RT_ARRAY_RANGE_TAKE,
    RT_ARRAY_RANGE_TAKE_LAST, RuntimeArrayInfo, ValueRepr, classify_repr_with_channels,
};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, FloatBinOp, Inst, IntBinOp, MemFlags, Op,
    RoundingMode, Term, TrapKind, Ty, ValId,
};
use radix_mir::{
    MirAggregateItem, MirCollectionOp, MirConstant, MirConversion, MirConversionFlavor, MirOperand,
    MirPlace, MirShapedCompare, MirType,
};
use radix_types::{CharClassification, FloatFormat, MirMathFunction, WordBitOp};

pub(crate) fn i64_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I64,
        policy: ScalarPolicy::TrappingSigned,
        bit_width: 64,
    }
}

pub(crate) fn bool_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::I8,
        policy: ScalarPolicy::Bool,
        bit_width: 1,
    }
}

fn f64_info() -> ScalarInfo {
    ScalarInfo {
        ty: Ty::F64,
        policy: ScalarPolicy::Float,
        bit_width: 64,
    }
}

impl FnLowerer<'_> {
    // -----------------------------------------------------------------------
    // Non-scalar `RuntimeArray` element boxing / unboxing
    // -----------------------------------------------------------------------

    /// Allocate `size` bytes aligned to `align` inside the runtime arena.
    pub(crate) fn emit_arena_alloc(
        &mut self,
        insts: &mut Vec<Inst>,
        size: u32,
        align: u32,
    ) -> ValId {
        let sz = self.emit_const(insts, Constant::I64(i64::from(size.max(1))));
        let al = self.emit_const(insts, Constant::I64(i64::from(align.max(1))));
        let imp = self.imports.arena_alloc();
        self.call_rt_import_val(insts, imp, &[sz, al], Ty::Ptr)
    }

    /// Encode any [`LoweredValue`] into a 64-bit word stored inside a `RuntimeArray` cell.
    ///
    /// Physical aggregates and 128-bit scalars are copied into arena-owned slots; handles
    /// and nested `RuntimeArray` pointers are bitcast directly.
    pub(crate) fn encode_array_elem_value(
        &mut self,
        val: LoweredValue,
        elem_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        match (elem_repr, val) {
            (ValueRepr::Void, LoweredValue::Void) | (ValueRepr::Nil, LoweredValue::Nil) => {
                Ok(self.emit_const(&mut cursor.insts, Constant::I64(0)))
            }
            (ValueRepr::Scalar(dst_info), LoweredValue::Scalar(v, v_info)) => {
                let converted = self.finish_scalar_to_dst(cursor, completed, v, v_info, *dst_info);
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
                    Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, slot, Ty::I64))
                } else {
                    Ok(self.encode_runtime_elem(&mut cursor.insts, converted, *dst_info))
                }
            }
            (
                ValueRepr::Handle(dst_kind),
                LoweredValue::Handle {
                    ptr,
                    kind: val_kind,
                },
            ) if *dst_kind == val_kind => {
                Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, ptr, Ty::I64))
            }
            (ValueRepr::Handle(dst_kind), other)
                if crate::numerics::is_numeric_handle(*dst_kind) =>
            {
                if let Some(ptr) =
                    self.try_coerce_to_numeric_handle(&other, *dst_kind, &mut cursor.insts)?
                {
                    Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, ptr, Ty::I64))
                } else {
                    Err(refuse("runtime-array-element-repr-mismatch", &self.name))
                }
            }
            (ValueRepr::Handle(HandleKind::Value), other) => {
                let boxed = self.box_to_value(other, &mut cursor.insts)?;
                Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, boxed, Ty::I64))
            }
            (ValueRepr::RuntimeArray(_), LoweredValue::RuntimeArray { handle }) => {
                Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, handle, Ty::I64))
            }
            (ValueRepr::Physical(dst_layout), other)
                if matches!(dst_layout.kind, AggregateLayoutKind::Option { .. }) =>
            {
                let slot =
                    self.emit_arena_alloc(&mut cursor.insts, dst_layout.size, dst_layout.align);
                self.write_option_into_addr(slot, None, dst_layout, other, cursor, completed)?;
                Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, slot, Ty::I64))
            }
            (ValueRepr::Physical(dst_layout), other)
                if matches!(dst_layout.kind, AggregateLayoutKind::Union { .. }) =>
            {
                let slot =
                    self.emit_arena_alloc(&mut cursor.insts, dst_layout.size, dst_layout.align);
                self.write_union_into_addr(slot, None, dst_layout, other, cursor, completed)?;
                Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, slot, Ty::I64))
            }
            (ValueRepr::Physical(dst_layout), LoweredValue::Physical { addr: src_addr, .. }) => {
                let slot =
                    self.emit_arena_alloc(&mut cursor.insts, dst_layout.size, dst_layout.align);
                self.emit_mem_copy(&mut cursor.insts, slot, src_addr, dst_layout.size);
                Ok(self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, slot, Ty::I64))
            }
            _ => Err(refuse("runtime-array-element-repr-mismatch", &self.name)),
        }
    }

    /// Decode a 64-bit `RuntimeArray` cell word back into its typed [`LoweredValue`].
    pub(crate) fn decode_array_elem_value(
        &mut self,
        insts: &mut Vec<Inst>,
        raw_i64: ValId,
        elem_repr: &ValueRepr,
    ) -> LoweredValue {
        match elem_repr {
            ValueRepr::Void => LoweredValue::Void,
            ValueRepr::Nil => LoweredValue::Nil,
            ValueRepr::Never => LoweredValue::Void,
            ValueRepr::Scalar(info) => {
                if info.ty == Ty::I128 {
                    let ptr = self.emit_convert(insts, ConvertOp::Bitcast, raw_i64, Ty::Ptr);
                    let val = self.alloc_val();
                    insts.push(Inst {
                        results: vec![(val, Ty::I128)],
                        op: Op::Load {
                            addr: ptr,
                            offset: 0,
                            ty: Ty::I128,
                            flags: MemFlags::natural(),
                        },
                    });
                    LoweredValue::Scalar(val, *info)
                } else {
                    let v = self.decode_runtime_elem(insts, raw_i64, *info);
                    LoweredValue::Scalar(v, *info)
                }
            }
            ValueRepr::Handle(kind) => {
                let ptr = self.emit_convert(insts, ConvertOp::Bitcast, raw_i64, Ty::Ptr);
                LoweredValue::Handle { ptr, kind: *kind }
            }
            ValueRepr::RuntimeArray(_) => {
                let handle = self.emit_convert(insts, ConvertOp::Bitcast, raw_i64, Ty::Ptr);
                LoweredValue::RuntimeArray { handle }
            }
            ValueRepr::Physical(layout) => {
                let addr = self.emit_convert(insts, ConvertOp::Bitcast, raw_i64, Ty::Ptr);
                LoweredValue::Physical {
                    addr,
                    layout: layout.clone(),
                    base_place: None,
                }
            }
        }
    }

    /// Load a [`LoweredValue`] directly from an in-memory address given its [`ValueRepr`].
    pub(crate) fn load_from_addr(
        &mut self,
        insts: &mut Vec<Inst>,
        addr: ValId,
        repr: &ValueRepr,
    ) -> LoweredValue {
        match repr {
            ValueRepr::Void => LoweredValue::Void,
            ValueRepr::Nil => LoweredValue::Nil,
            ValueRepr::Never => LoweredValue::Void,
            ValueRepr::Scalar(info) => {
                let v = self.alloc_val();
                insts.push(Inst {
                    results: vec![(v, info.ty)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: info.ty,
                        flags: MemFlags::natural(),
                    },
                });
                LoweredValue::Scalar(v, *info)
            }
            ValueRepr::Handle(kind) => {
                let ptr = self.alloc_val();
                insts.push(Inst {
                    results: vec![(ptr, Ty::Ptr)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                LoweredValue::Handle { ptr, kind: *kind }
            }
            ValueRepr::RuntimeArray(_) => {
                let handle = self.alloc_val();
                insts.push(Inst {
                    results: vec![(handle, Ty::Ptr)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                LoweredValue::RuntimeArray { handle }
            }
            ValueRepr::Physical(layout) => LoweredValue::Physical {
                addr,
                layout: layout.clone(),
                base_place: None,
            },
        }
    }

    // -----------------------------------------------------------------------
    // Array spreads (bounded & runtime)
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_bounded_array_with_spread(
        &mut self,
        target_addr: ValId,
        items: &[MirAggregateItem],
        elem: &ValueRepr,
        capacity: u32,
        elem_stride: u32,
        data_offset: u32,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let len_slot = self.alloc_layout_slot(8, 8);
        let len_addr = self.emit_stack_addr(&mut cursor.insts, len_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let cap_val = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(capacity)));
        let stride_val = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(elem_stride)));
        let data_off_val =
            self.emit_const(&mut cursor.insts, Constant::I64(i64::from(data_offset)));
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: len_addr,
                offset: 0,
                val: zero,
                flags: MemFlags::natural(),
            },
        });
        for item in items {
            match item {
                MirAggregateItem::Operand(op) => {
                    let cur_len = self.load_i64(&mut cursor.insts, len_addr);
                    let full = self.emit_cmp(&mut cursor.insts, CmpOp::UGe, cur_len, cap_val);
                    self.emit_trap_branch(cursor, completed, full, TrapKind::IndexOutOfBounds);
                    let dst_elem = self.emit_array_slot_addr(
                        &mut cursor.insts,
                        target_addr,
                        cur_len,
                        stride_val,
                        data_off_val,
                    );
                    let val = self.lower_typed_operand(op, cursor, completed, Some(elem))?;
                    self.store_into_offset(dst_elem, 0, elem, val, cursor, completed)?;
                    let next_len = self.emit_i64_add(&mut cursor.insts, cur_len, 1);
                    self.store_i64(&mut cursor.insts, len_addr, next_len);
                }
                MirAggregateItem::Spread(op) => {
                    let spread = self.lower_typed_operand(op, cursor, completed, None)?;
                    match spread {
                        LoweredValue::Physical {
                            addr: src_addr,
                            layout: src_layout,
                            ..
                        } => {
                            let AggregateLayoutKind::BoundedArray {
                                elem: src_elem,
                                elem_stride: src_stride,
                                data_offset: src_data_off,
                                ..
                            } = src_layout.kind
                            else {
                                return Err(refuse("bounded-array-spread", &self.name));
                            };
                            let src_len = self.load_i64(&mut cursor.insts, src_addr);
                            let idx_slot = self.alloc_layout_slot(8, 8);
                            let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
                            self.store_i64(&mut cursor.insts, idx_addr, zero);
                            let src_stride_v = self.emit_const(
                                &mut cursor.insts,
                                Constant::I64(i64::from(src_stride)),
                            );
                            let src_doff_v = self.emit_const(
                                &mut cursor.insts,
                                Constant::I64(i64::from(src_data_off)),
                            );
                            self.emit_spread_loop(
                                cursor,
                                completed,
                                idx_addr,
                                src_len,
                                |this, cur_i, body_cursor, body_completed| {
                                    let cur_len = this.load_i64(&mut body_cursor.insts, len_addr);
                                    let full = this.emit_cmp(
                                        &mut body_cursor.insts,
                                        CmpOp::UGe,
                                        cur_len,
                                        cap_val,
                                    );
                                    this.emit_trap_branch(
                                        body_cursor,
                                        body_completed,
                                        full,
                                        TrapKind::IndexOutOfBounds,
                                    );
                                    let src_e = this.emit_array_slot_addr(
                                        &mut body_cursor.insts,
                                        src_addr,
                                        cur_i,
                                        src_stride_v,
                                        src_doff_v,
                                    );
                                    let val = this.load_from_addr(
                                        &mut body_cursor.insts,
                                        src_e,
                                        &src_elem,
                                    );
                                    let dst_e = this.emit_array_slot_addr(
                                        &mut body_cursor.insts,
                                        target_addr,
                                        cur_len,
                                        stride_val,
                                        data_off_val,
                                    );
                                    this.store_into_offset(
                                        dst_e,
                                        0,
                                        elem,
                                        val,
                                        body_cursor,
                                        body_completed,
                                    )?;
                                    let next_len =
                                        this.emit_i64_add(&mut body_cursor.insts, cur_len, 1);
                                    this.store_i64(&mut body_cursor.insts, len_addr, next_len);
                                    Ok(())
                                },
                            )?;
                        }
                        LoweredValue::RuntimeArray { handle: src_handle } => {
                            let len_imp = self.imports.array_length();
                            let src_len = self.call_rt_import_val(
                                &mut cursor.insts,
                                len_imp,
                                &[src_handle],
                                Ty::I64,
                            );
                            let idx_slot = self.alloc_layout_slot(8, 8);
                            let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
                            self.store_i64(&mut cursor.insts, idx_addr, zero);
                            let elem_clone = elem.clone();
                            self.emit_spread_loop(
                                cursor,
                                completed,
                                idx_addr,
                                src_len,
                                |this, cur_i, body_cursor, body_completed| {
                                    let cur_len = this.load_i64(&mut body_cursor.insts, len_addr);
                                    let full = this.emit_cmp(
                                        &mut body_cursor.insts,
                                        CmpOp::UGe,
                                        cur_len,
                                        cap_val,
                                    );
                                    this.emit_trap_branch(
                                        body_cursor,
                                        body_completed,
                                        full,
                                        TrapKind::IndexOutOfBounds,
                                    );
                                    let raw = this.emit_array_get(
                                        &mut body_cursor.insts,
                                        src_handle,
                                        cur_i,
                                    );
                                    let val = this.decode_array_elem_value(
                                        &mut body_cursor.insts,
                                        raw,
                                        &elem_clone,
                                    );
                                    let dst_e = this.emit_array_slot_addr(
                                        &mut body_cursor.insts,
                                        target_addr,
                                        cur_len,
                                        stride_val,
                                        data_off_val,
                                    );
                                    this.store_into_offset(
                                        dst_e,
                                        0,
                                        &elem_clone,
                                        val,
                                        body_cursor,
                                        body_completed,
                                    )?;
                                    let next_len =
                                        this.emit_i64_add(&mut body_cursor.insts, cur_len, 1);
                                    this.store_i64(&mut body_cursor.insts, len_addr, next_len);
                                    Ok(())
                                },
                            )?;
                        }
                        _ => return Err(refuse("bounded-array-spread", &self.name)),
                    }
                }
            }
        }
        let final_len = self.load_i64(&mut cursor.insts, len_addr);
        self.store_i64(&mut cursor.insts, target_addr, final_len);
        Ok(())
    }

    pub(crate) fn lower_runtime_array_spread(
        &mut self,
        handle: ValId,
        op: &MirOperand,
        info: &RuntimeArrayInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let spread = self.lower_typed_operand(op, cursor, completed, None)?;
        match spread {
            LoweredValue::RuntimeArray { handle: src_handle } => {
                let imp = self.imports.array_extend();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[handle, src_handle], Ty::Ptr))
            }
            LoweredValue::Physical {
                addr: src_addr,
                layout: src_layout,
                ..
            } => {
                let AggregateLayoutKind::BoundedArray {
                    elem: src_elem,
                    elem_stride: src_stride,
                    data_offset: src_data_off,
                    ..
                } = src_layout.kind
                else {
                    return Err(refuse("runtime-array-spread", &self.name));
                };
                let src_len = self.load_i64(&mut cursor.insts, src_addr);
                let idx_slot = self.alloc_layout_slot(8, 8);
                let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                self.store_i64(&mut cursor.insts, idx_addr, zero);
                let src_stride_v =
                    self.emit_const(&mut cursor.insts, Constant::I64(i64::from(src_stride)));
                let src_doff_v =
                    self.emit_const(&mut cursor.insts, Constant::I64(i64::from(src_data_off)));
                let elem_clone = (*info.elem).clone();
                let handle_slot = self.alloc_layout_slot(8, 8);
                let handle_addr = self.emit_stack_addr(&mut cursor.insts, handle_slot);
                cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: handle_addr,
                        offset: 0,
                        val: handle,
                        flags: MemFlags::natural(),
                    },
                });
                self.emit_spread_loop(
                    cursor,
                    completed,
                    idx_addr,
                    src_len,
                    |this, cur_i, body_cursor, body_completed| {
                        let src_e = this.emit_array_slot_addr(
                            &mut body_cursor.insts,
                            src_addr,
                            cur_i,
                            src_stride_v,
                            src_doff_v,
                        );
                        let val = this.load_from_addr(&mut body_cursor.insts, src_e, &src_elem);
                        let encoded = this.encode_array_elem_value(
                            val,
                            &elem_clone,
                            body_cursor,
                            body_completed,
                        )?;
                        let cur_h = this.alloc_val();
                        body_cursor.insts.push(Inst {
                            results: vec![(cur_h, Ty::Ptr)],
                            op: Op::Load {
                                addr: handle_addr,
                                offset: 0,
                                ty: Ty::Ptr,
                                flags: MemFlags::natural(),
                            },
                        });
                        let next_h = this.emit_array_push(&mut body_cursor.insts, cur_h, encoded);
                        body_cursor.insts.push(Inst {
                            results: vec![],
                            op: Op::Store {
                                addr: handle_addr,
                                offset: 0,
                                val: next_h,
                                flags: MemFlags::natural(),
                            },
                        });
                        Ok(())
                    },
                )?;
                let out_h = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(out_h, Ty::Ptr)],
                    op: Op::Load {
                        addr: handle_addr,
                        offset: 0,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(out_h)
            }
            _ => Err(refuse("runtime-array-spread", &self.name)),
        }
    }

    fn emit_spread_loop(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        idx_addr: ValId,
        len_val: ValId,
        mut body_fn: impl FnMut(
            &mut Self,
            ValId,
            &mut BlockCursor,
            &mut Vec<Block>,
        ) -> Result<(), LowerError>,
    ) -> Result<(), LowerError> {
        let head_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let exit_bb = self.alloc_block();
        let cur_block = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: head_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        completed.push(Block {
            id: cur_block.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_block.cur_bb_params,
            insts: cur_block.insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![],
            },
        });
        let cur_i = self.load_i64(&mut cursor.insts, idx_addr);
        let cont = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, cur_i, len_val);
        let head_block = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: body_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: cur_block.block_vals,
            },
        );
        completed.push(Block {
            id: head_block.cur_bb_id,
            hint: BlockHint::Normal,
            params: head_block.cur_bb_params,
            insts: head_block.insts,
            term: Term::Branch {
                cond: cont,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });
        let body_i = self.load_i64(&mut cursor.insts, idx_addr);
        body_fn(self, body_i, cursor, completed)?;
        let next_i = self.emit_i64_add(&mut cursor.insts, body_i, 1);
        self.store_i64(&mut cursor.insts, idx_addr, next_i);
        let body_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: exit_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = body_done.block_vals;
        completed.push(Block {
            id: body_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: body_done.cur_bb_params,
            insts: body_done.insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![],
            },
        });
        Ok(())
    }

    fn load_i64(&mut self, insts: &mut Vec<Inst>, addr: ValId) -> ValId {
        let v = self.alloc_val();
        insts.push(Inst {
            results: vec![(v, Ty::I64)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        v
    }

    fn store_i64(&mut self, insts: &mut Vec<Inst>, addr: ValId, val: ValId) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: 0,
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    fn emit_i64_add(&mut self, insts: &mut Vec<Inst>, lhs: ValId, rhs_imm: i64) -> ValId {
        let rhs = self.emit_const(insts, Constant::I64(rhs_imm));
        self.emit_tagged(
            insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs,
                rhs,
            },
        )
    }

    fn emit_array_slot_addr(
        &mut self,
        insts: &mut Vec<Inst>,
        base: ValId,
        idx_i64: ValId,
        stride_val: ValId,
        data_off_val: ValId,
    ) -> ValId {
        let scaled = self.emit_tagged(
            insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Mul,
                lhs: idx_i64,
                rhs: stride_val,
            },
        );
        let total = self.emit_tagged(
            insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: scaled,
                rhs: data_off_val,
            },
        );
        self.emit_tagged(
            insts,
            Ty::Ptr,
            Op::PtrAdd {
                base,
                offset: total,
            },
        )
    }

    // -----------------------------------------------------------------------
    // Full `MirCollectionOp` dispatcher
    // -----------------------------------------------------------------------

    pub(crate) fn lower_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if self.try_lower_numeric_collection_op(
            destination,
            op,
            args,
            return_ty,
            cursor,
            completed,
        )? {
            return Ok(());
        }
        if matches!(op, MirCollectionOp::Length)
            && self.try_lower_stepped_length(destination, args, cursor, completed)?
        {
            return Ok(());
        }
        let Some(recv_op) = args.first() else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let recv_repr = self.peek_operand_repr(recv_op, &cursor.block_vals);
        let recv = self.lower_typed_operand(recv_op, cursor, completed, recv_repr.as_ref())?;
        match recv {
            LoweredValue::RuntimeArray { handle } => self.lower_array_collection_op(
                destination,
                op,
                recv_op,
                handle,
                recv_repr,
                args,
                return_ty,
                cursor,
                completed,
            ),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Map | HandleKind::Ledger,
            } => self.lower_map_collection_op(
                destination,
                op,
                ptr,
                args,
                return_ty,
                cursor,
                completed,
            ),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Set,
            } => self.lower_set_collection_op(
                destination,
                op,
                ptr,
                args,
                return_ty,
                cursor,
                completed,
            ),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Regex,
            } => self.lower_regex_collection_op(
                destination,
                op,
                ptr,
                args,
                return_ty,
                cursor,
                completed,
            ),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Match,
            } => self.lower_match_collection_op(
                destination,
                op,
                ptr,
                args,
                return_ty,
                cursor,
                completed,
            ),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text | HandleKind::Ascii,
            } => {
                let text_ptr = if matches!(
                    recv,
                    LoweredValue::Handle {
                        kind: HandleKind::Ascii,
                        ..
                    }
                ) {
                    let imp = self.imports.text_from_ascii();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr)
                } else {
                    ptr
                };
                self.lower_text_collection_op(
                    destination,
                    op,
                    text_ptr,
                    args,
                    return_ty,
                    cursor,
                    completed,
                )
            }
            LoweredValue::Physical { addr, layout, .. }
                if matches!(layout.kind, AggregateLayoutKind::BoundedArray { .. }) =>
            {
                self.lower_bounded_collection_op(
                    destination,
                    op,
                    addr,
                    &layout,
                    args,
                    return_ty,
                    cursor,
                    completed,
                )
            }
            LoweredValue::Scalar(v, info) => self.lower_scalar_collection_op(
                destination,
                op,
                v,
                info,
                args,
                return_ty,
                cursor,
                completed,
            ),
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_array_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        _recv_op: &MirOperand,
        handle: ValId,
        recv_repr: Option<ValueRepr>,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let elem_repr = match recv_repr {
            Some(ValueRepr::RuntimeArray(info)) => Some(*info.elem),
            _ => None,
        };
        match op {
            MirCollectionOp::Length => {
                let imp = self.imports.array_length();
                let len = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::IsEmpty => {
                let imp = self.imports.array_is_empty();
                let empty = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(empty, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Append => {
                let [_, item_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let er = self.infer_elem_repr_for_array(elem_repr, item_op, cursor)?;
                let item = self.lower_typed_operand(item_op, cursor, completed, Some(&er))?;
                let enc = self.encode_array_elem_value(item, &er, cursor, completed)?;
                let imp = self.imports.array_push();
                let _next =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[handle, enc], Ty::Ptr);
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirCollectionOp::AppendImmutable => {
                let [_, item_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let er = self.infer_elem_repr_for_array(elem_repr, item_op, cursor)?;
                let item = self.lower_typed_operand(item_op, cursor, completed, Some(&er))?;
                let enc = self.encode_array_elem_value(item, &er, cursor, completed)?;
                let imp = self.imports.array_append_imm();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, enc], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Join => {
                let [_, sep_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let sep = self.lower_text_arg(sep_op, cursor, completed)?;
                let imp = self.imports.text_join_list();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, sep], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Reverse => {
                let imp = self.imports.array_reverse();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::ReverseInPlace => {
                let imp = self.imports.array_reverse_in_place();
                self.call_rt_import_void(&mut cursor.insts, imp, &[handle]);
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirCollectionOp::Sort => {
                if elem_repr.as_ref().is_some_and(Self::is_opaque_ptr_elem) {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let imp = self.imports.array_sort();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::SortByKeys => {
                let [_, keys_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                if let Some(ValueRepr::RuntimeArray(info)) =
                    self.peek_operand_repr(keys_op, &cursor.block_vals)
                    && Self::is_opaque_ptr_elem(&info.elem)
                {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let LoweredValue::RuntimeArray { handle: keys } =
                    self.lower_typed_operand(keys_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let imp = self.imports.array_sort_by_keys();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, keys], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Contains => {
                let [_, item_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let er = self.infer_elem_repr_for_array(elem_repr, item_op, cursor)?;
                if Self::is_opaque_ptr_elem(&er) {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let item = self.lower_typed_operand(item_op, cursor, completed, Some(&er))?;
                let enc = self.encode_array_elem_value(item, &er, cursor, completed)?;
                let imp = self.imports.array_contains();
                let found = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, enc], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(found, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Slice => {
                let [_, start_op, end_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let s = self.lower_i64_arg(start_op, cursor, completed)?;
                let e = self.lower_i64_arg(end_op, cursor, completed)?;
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(RT_ARRAY_RANGE_SLICE as i32),
                );
                let imp = self.imports.array_range();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[handle, mode, s, e], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Take | MirCollectionOp::TakeLast | MirCollectionOp::DropFirst => {
                let [_, count_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let count = self.lower_i64_arg(count_op, cursor, completed)?;
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let mode_code = match op {
                    MirCollectionOp::Take => RT_ARRAY_RANGE_TAKE,
                    MirCollectionOp::TakeLast => RT_ARRAY_RANGE_TAKE_LAST,
                    _ => RT_ARRAY_RANGE_DROP_FIRST,
                };
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(mode_code as i32));
                let imp = self.imports.array_range();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[handle, mode, count, zero],
                    Ty::Ptr,
                );
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Sum => {
                if elem_repr.as_ref().is_some_and(Self::is_opaque_ptr_elem) {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let is_float = matches!(elem_repr, Some(ValueRepr::Scalar(s)) if s.ty.is_float());
                if is_float {
                    let imp = self.imports.array_sum_f64();
                    let sum = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::F64);
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(sum, f64_info()),
                        cursor,
                        completed,
                    )
                } else {
                    let imp = self.imports.array_sum();
                    let sum = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::I64);
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(sum, i64_info()),
                        cursor,
                        completed,
                    )
                }
            }
            MirCollectionOp::Compare => {
                if elem_repr.as_ref().is_some_and(Self::is_opaque_ptr_elem) {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let [_, rhs_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                if let Some(ValueRepr::RuntimeArray(info)) =
                    self.peek_operand_repr(rhs_op, &cursor.block_vals)
                    && Self::is_opaque_ptr_elem(&info.elem)
                {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let LoweredValue::RuntimeArray { handle: rhs } =
                    self.lower_typed_operand(rhs_op, cursor, completed, None)?
                else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let imp = self.imports.array_compare();
                let res = self.call_rt_import_val(&mut cursor.insts, imp, &[handle, rhs], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(res, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Index => {
                let [_, idx_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let idx = self.lower_i64_arg(idx_op, cursor, completed)?;
                let dst_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    return_ty,
                    &self.name,
                    self.channel_handles,
                )?;
                if matches!(
                    dst_repr,
                    ValueRepr::Physical(PhysicalLayout {
                        kind: AggregateLayoutKind::Option { .. },
                        ..
                    })
                ) {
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
                    let len_imp = self.imports.array_length();
                    let len =
                        self.call_rt_import_val(&mut cursor.insts, len_imp, &[handle], Ty::I64);
                    let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx, zero);
                    let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx, len);
                    let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
                    self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                    let raw = self.emit_array_get(&mut cursor.insts, handle, idx);
                    let decoded = self.decode_array_elem_value(&mut cursor.insts, raw, &dst_repr);
                    self.write_opt_dest(destination, decoded, cursor, completed)
                }
            }
            MirCollectionOp::First
            | MirCollectionOp::Last
            | MirCollectionOp::RemoveFirst
            | MirCollectionOp::RemoveLast
            | MirCollectionOp::ArgMax
            | MirCollectionOp::ArgMin => {
                if matches!(op, MirCollectionOp::ArgMax | MirCollectionOp::ArgMin)
                    && elem_repr.as_ref().is_some_and(Self::is_opaque_ptr_elem)
                {
                    return Err(refuse("runtime-call-collection", &self.name));
                }
                let mode = match op {
                    MirCollectionOp::First => RT_ARRAY_OPT_FIRST,
                    MirCollectionOp::Last => RT_ARRAY_OPT_LAST,
                    MirCollectionOp::RemoveFirst => RT_ARRAY_OPT_REMOVE_FIRST,
                    MirCollectionOp::RemoveLast => RT_ARRAY_OPT_REMOVE_LAST,
                    MirCollectionOp::ArgMax => RT_ARRAY_OPT_ARG_MAX,
                    _ => RT_ARRAY_OPT_ARG_MIN,
                };
                let dst_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    return_ty,
                    &self.name,
                    self.channel_handles,
                )?;
                // Non-empty `list<T, [min .. max]>` (`min > 0`) returns `T` directly for `first`/`last`.
                if matches!(op, MirCollectionOp::First | MirCollectionOp::Last)
                    && !matches!(
                        &dst_repr,
                        ValueRepr::Physical(PhysicalLayout {
                            kind: AggregateLayoutKind::Option { .. },
                            ..
                        })
                    )
                {
                    let idx = if matches!(op, MirCollectionOp::First) {
                        self.emit_const(&mut cursor.insts, Constant::I64(0))
                    } else {
                        let len_imp = self.imports.array_length();
                        let len =
                            self.call_rt_import_val(&mut cursor.insts, len_imp, &[handle], Ty::I64);
                        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                        let last = self.alloc_val();
                        cursor.insts.push(Inst {
                            results: vec![(last, Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Sub,
                                lhs: len,
                                rhs: one,
                            },
                        });
                        last
                    };
                    let raw = self.emit_array_get(&mut cursor.insts, handle, idx);
                    let decoded = self.decode_array_elem_value(&mut cursor.insts, raw, &dst_repr);
                    return self.write_opt_dest(destination, decoded, cursor, completed);
                }
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                self.emit_array_opt_result(
                    destination,
                    handle,
                    mode,
                    zero,
                    &dst_repr,
                    cursor,
                    completed,
                )
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_array_opt_result(
        &mut self,
        destination: &Option<MirPlace>,
        handle: ValId,
        mode: u32,
        idx: ValId,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let out_slot = self.alloc_layout_slot(8, 8);
        let out_addr = self.emit_stack_addr(&mut cursor.insts, out_slot);
        let mode_val = self.emit_const(&mut cursor.insts, Constant::I32(mode as i32));
        let imp = self.imports.array_opt_out();
        let present = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[handle, mode_val, idx, out_addr],
            Ty::I8,
        );
        let Some(dst_place) = destination else {
            return Ok(());
        };
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        let (
            ResolvedPlace::Physical {
                addr: dst_addr,
                layout,
                ..
            },
            AggregateLayoutKind::Option {
                payload,
                payload_offset,
                ..
            },
        ) = (
            &dst,
            match dst_repr {
                ValueRepr::Physical(l) => &l.kind,
                _ => return Err(refuse("runtime-call-collection", &self.name)),
            },
        )
        else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let dst_addr = *dst_addr;
        let layout_size = layout.size;
        let payload = (**payload).clone();
        let payload_offset = *payload_offset;
        self.write_opt_from_flag(
            dst_addr,
            layout_size,
            present,
            out_addr,
            &payload,
            payload_offset,
            cursor,
            completed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn write_opt_from_flag(
        &mut self,
        dst_addr: ValId,
        layout_size: u32,
        present: ValId,
        raw_slot_addr: ValId,
        payload_repr: &ValueRepr,
        payload_offset: u32,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        self.emit_mem_zero(&mut cursor.insts, dst_addr, layout_size);
        let some_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: some_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = cur.block_vals;
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond: present,
                then_bb: some_bb,
                then_args: vec![],
                else_bb: done_bb,
                else_args: vec![],
            },
        });
        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: dst_addr,
                offset: 0,
                val: one,
                flags: MemFlags::natural(),
            },
        });
        let raw_i64 = self.load_i64(&mut cursor.insts, raw_slot_addr);
        let decoded = self.decode_array_elem_value(&mut cursor.insts, raw_i64, payload_repr);
        self.store_into_offset(
            dst_addr,
            payload_offset,
            payload_repr,
            decoded,
            cursor,
            completed,
        )?;
        let some_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: done_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = some_done.block_vals;
        completed.push(Block {
            id: some_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: some_done.cur_bb_params,
            insts: some_done.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_map_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        map_ptr: ValId,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::Length => {
                let imp = self.imports.map_length();
                let len = self.call_rt_import_val(&mut cursor.insts, imp, &[map_ptr], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::IsEmpty => {
                let imp = self.imports.map_is_empty();
                let empty = self.call_rt_import_val(&mut cursor.insts, imp, &[map_ptr], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(empty, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Contains => {
                let [_, key_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let key = self.lower_typed_operand(key_op, cursor, completed, None)?;
                let key_i64 = self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?;
                let imp = self.imports.map_contains();
                let found =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[map_ptr, key_i64], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(found, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Delete => {
                let [_, key_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let key = self.lower_typed_operand(key_op, cursor, completed, None)?;
                let key_i64 = self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?;
                let imp = self.imports.map_delete();
                let removed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[map_ptr, key_i64], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(removed, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Put => {
                let [_, key_op, val_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let key = self.lower_typed_operand(key_op, cursor, completed, None)?;
                let val = self.lower_typed_operand(val_op, cursor, completed, None)?;
                let key_i64 = self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?;
                let val_repr = match &val {
                    LoweredValue::Physical { layout, .. } => ValueRepr::Physical(layout.clone()),
                    LoweredValue::Handle { kind, .. } => ValueRepr::Handle(*kind),
                    LoweredValue::Scalar(_, info) => ValueRepr::Scalar(*info),
                    LoweredValue::RuntimeArray { .. } => {
                        return self.put_map_runtime_array(
                            map_ptr,
                            key_i64,
                            val,
                            destination,
                            cursor,
                            completed,
                        );
                    }
                    LoweredValue::Nil => ValueRepr::Nil,
                    LoweredValue::Void => ValueRepr::Void,
                };
                let val_i64 = self.encode_array_elem_value(val, &val_repr, cursor, completed)?;
                let imp = self.imports.map_put();
                self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[map_ptr, key_i64, val_i64],
                    Ty::Ptr,
                );
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirCollectionOp::Keys => {
                let imp = self.imports.map_keys();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[map_ptr], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Values => {
                let imp = self.imports.map_values();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[map_ptr], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Index => {
                let [_, key_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let key = self.lower_typed_operand(key_op, cursor, completed, None)?;
                let key_i64 = self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?;
                let Some(dst_place) = destination else {
                    return Ok(());
                };
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                let dst_repr = match &dst {
                    ResolvedPlace::Scalar { info, .. } => ValueRepr::Scalar(*info),
                    ResolvedPlace::HandleSlot { kind, .. } => ValueRepr::Handle(*kind),
                    ResolvedPlace::RuntimeArraySlot { info, .. } => {
                        ValueRepr::RuntimeArray(info.clone())
                    }
                    ResolvedPlace::Physical { layout, .. } => ValueRepr::Physical(layout.clone()),
                    _ => classify_repr_with_channels(
                        self.mir_ctx,
                        return_ty,
                        &self.name,
                        self.channel_handles,
                    )?,
                };
                let opt_info = match &dst_repr {
                    ValueRepr::Physical(PhysicalLayout {
                        kind:
                            AggregateLayoutKind::Option {
                                payload,
                                payload_offset,
                                ..
                            },
                        size,
                        ..
                    }) => Some(((**payload).clone(), *payload_offset, *size)),
                    _ => None,
                };
                if let (
                    ResolvedPlace::Physical { addr: dst_addr, .. },
                    Some((payload, payload_offset, layout_size)),
                ) = (&dst, opt_info)
                {
                    let out_slot = self.alloc_layout_slot(8, 8);
                    let out_addr = self.emit_stack_addr(&mut cursor.insts, out_slot);
                    let imp = self.imports.map_get_opt_out();
                    let present = self.call_rt_import_val(
                        &mut cursor.insts,
                        imp,
                        &[map_ptr, key_i64, out_addr],
                        Ty::I8,
                    );
                    let dst_addr = *dst_addr;
                    self.write_opt_from_flag(
                        dst_addr,
                        layout_size,
                        present,
                        out_addr,
                        &payload,
                        payload_offset,
                        cursor,
                        completed,
                    )
                } else {
                    let get_imp = self.imports.map_get();
                    let raw_val = self.call_rt_import_val(
                        &mut cursor.insts,
                        get_imp,
                        &[map_ptr, key_i64],
                        Ty::I64,
                    );
                    let decoded =
                        self.decode_array_elem_value(&mut cursor.insts, raw_val, &dst_repr);
                    self.write_resolved_place(dst, decoded, cursor, completed)
                }
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    fn put_map_runtime_array(
        &mut self,
        map_ptr: ValId,
        key_i64: ValId,
        val: LoweredValue,
        destination: &Option<MirPlace>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let LoweredValue::RuntimeArray { handle } = val else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let val_i64 = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, handle, Ty::I64);
        let imp = self.imports.map_put();
        let _next = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[map_ptr, key_i64, val_i64],
            Ty::Ptr,
        );
        self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_text_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        text_ptr: ValId,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::Length => {
                let imp = self.imports.text_length();
                let len = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::TextByteLen => {
                let imp = self.imports.text_byte_len();
                let len = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::IsEmpty => {
                let imp = self.imports.text_is_empty();
                let empty = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(empty, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Uppercase | MirCollectionOp::Lowercase | MirCollectionOp::Trim => {
                let imp = match op {
                    MirCollectionOp::Uppercase => self.imports.text_uppercase(),
                    MirCollectionOp::Lowercase => self.imports.text_lowercase(),
                    _ => self.imports.text_trim(),
                };
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::Ptr);
                self.write_text_or_ascii_dest(destination, out, cursor, completed)
            }
            MirCollectionOp::Contains | MirCollectionOp::StartsWith | MirCollectionOp::EndsWith => {
                let [_, needle_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let needle = self.lower_text_arg(needle_op, cursor, completed)?;
                let imp = match op {
                    MirCollectionOp::StartsWith => self.imports.text_starts_with(),
                    MirCollectionOp::EndsWith => self.imports.text_ends_with(),
                    _ => self.imports.text_contains(),
                };
                let res =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, needle], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(res, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Slice | MirCollectionOp::TextSliceBytes => {
                let [_, start_op, end_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let s = self.lower_i64_arg(start_op, cursor, completed)?;
                let e = self.lower_i64_arg(end_op, cursor, completed)?;
                let imp = if matches!(op, MirCollectionOp::TextSliceBytes) {
                    self.imports.text_slice_bytes()
                } else {
                    self.imports.text_slice()
                };
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, s, e], Ty::Ptr);
                self.write_text_or_ascii_dest(destination, out, cursor, completed)
            }
            MirCollectionOp::SliceFrom => {
                let [_, start_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let s = self.lower_i64_arg(start_op, cursor, completed)?;
                let imp = self.imports.text_slice_from();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, s], Ty::Ptr);
                self.write_text_or_ascii_dest(destination, out, cursor, completed)
            }
            MirCollectionOp::Split => {
                let [_, delim_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let delim = self.lower_text_arg(delim_op, cursor, completed)?;
                let imp = self.imports.text_split();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, delim], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Replace => {
                let [_, from_op, to_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let from = self.lower_text_arg(from_op, cursor, completed)?;
                let to = self.lower_text_arg(to_op, cursor, completed)?;
                let imp = self.imports.text_replace();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, from, to], Ty::Ptr);
                self.write_text_or_ascii_dest(destination, out, cursor, completed)
            }
            MirCollectionOp::Compare => {
                let [_, rhs_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let rhs = self.lower_text_arg(rhs_op, cursor, completed)?;
                let imp = self.imports.text_cmp();
                let res =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, rhs], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(res, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Index => {
                let [_, idx_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let idx = self.lower_i64_arg(idx_op, cursor, completed)?;
                let dst_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    return_ty,
                    &self.name,
                    self.channel_handles,
                )?;
                if let ValueRepr::Physical(layout) = &dst_repr
                    && let AggregateLayoutKind::Option {
                        payload,
                        payload_offset,
                        ..
                    } = &layout.kind
                {
                    let imp = self.imports.text_index_opt();
                    let ch_ptr =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, idx], Ty::Ptr);
                    let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                    let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, ch_ptr, null);
                    let slot = self.alloc_layout_slot(8, 8);
                    let slot_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                    let bits =
                        self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, ch_ptr, Ty::I64);
                    self.store_i64(&mut cursor.insts, slot_addr, bits);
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
                    let out =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, idx], Ty::Ptr);
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Handle {
                            ptr: out,
                            kind: HandleKind::Text,
                        },
                        cursor,
                        completed,
                    )
                }
            }
            MirCollectionOp::Find => {
                let [_, needle_op, offset_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let needle = self.lower_text_arg(needle_op, cursor, completed)?;
                let offset = self.lower_i64_arg(offset_op, cursor, completed)?;
                let out_slot = self.alloc_layout_slot(8, 8);
                let out_addr = self.emit_stack_addr(&mut cursor.insts, out_slot);
                let imp = self.imports.text_find();
                let found = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[text_ptr, needle, offset, out_addr],
                    Ty::I8,
                );
                let dst_repr = classify_repr_with_channels(
                    self.mir_ctx,
                    return_ty,
                    &self.name,
                    self.channel_handles,
                )?;
                let Some(dst_place) = destination else {
                    return Ok(());
                };
                let ResolvedPlace::Physical {
                    addr: dst_addr,
                    layout,
                    ..
                } = self.resolve_place_typed(dst_place, cursor, completed)?
                else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let ValueRepr::Physical(PhysicalLayout {
                    kind:
                        AggregateLayoutKind::Option {
                            payload,
                            payload_offset,
                            ..
                        },
                    ..
                }) = dst_repr
                else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                self.write_opt_from_flag(
                    dst_addr,
                    layout.size,
                    found,
                    out_addr,
                    &payload,
                    payload_offset,
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::TextEscape => {
                self.lower_text_escape_op(destination, text_ptr, cursor, completed)
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_bounded_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        addr: ValId,
        layout: &PhysicalLayout,
        args: &[MirOperand],
        _return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let AggregateLayoutKind::BoundedArray {
            elem,
            elem_stride,
            data_offset,
            ..
        } = &layout.kind
        else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        match op {
            MirCollectionOp::Length => {
                let len = self.load_i64(&mut cursor.insts, addr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::IsEmpty => {
                let len = self.load_i64(&mut cursor.insts, addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let empty = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, len, zero);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(empty, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Index => {
                let [_, idx_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let idx = self.lower_i64_arg(idx_op, cursor, completed)?;
                let len = self.load_i64(&mut cursor.insts, addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, idx, zero);
                let hi = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, idx, len);
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, hi);
                self.emit_trap_branch(cursor, completed, oob, TrapKind::IndexOutOfBounds);
                let stride_v =
                    self.emit_const(&mut cursor.insts, Constant::I64(i64::from(*elem_stride)));
                let doff_v =
                    self.emit_const(&mut cursor.insts, Constant::I64(i64::from(*data_offset)));
                let elem_addr =
                    self.emit_array_slot_addr(&mut cursor.insts, addr, idx, stride_v, doff_v);
                let val = self.load_from_addr(&mut cursor.insts, elem_addr, elem);
                self.write_opt_dest(destination, val, cursor, completed)
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    fn emit_float_abs(&mut self, insts: &mut Vec<Inst>, val: ValId, ty: Ty) -> ValId {
        if ty == Ty::F32 {
            let bits = self.emit_convert(insts, ConvertOp::Bitcast, val, Ty::I32);
            let mask = self.emit_const(insts, Constant::I32(i32::MAX));
            let cleared = self.emit_bit(insts, BitOp::And, Ty::I32, bits, mask);
            self.emit_convert(insts, ConvertOp::Bitcast, cleared, Ty::F32)
        } else {
            self.emit_fabs(insts, val)
        }
    }

    fn scalar_to_f64(&mut self, insts: &mut Vec<Inst>, val: ValId, info: ScalarInfo) -> ValId {
        if info.ty.is_float() {
            self.widen_scalar(insts, val, info, Ty::F64)
        } else if info.is_unsigned() {
            self.emit_convert(insts, ConvertOp::UIntToFloat, val, Ty::F64)
        } else {
            self.emit_convert(insts, ConvertOp::SIntToFloat, val, Ty::F64)
        }
    }

    fn scalar_dst_type_id(
        &self,
        destination: &Option<MirPlace>,
        return_ty: MirType,
    ) -> radix_types::TypeId {
        destination
            .as_ref()
            .filter(|place| place.projections.is_empty())
            .and_then(|place| match place.base {
                radix_mir::MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
                radix_mir::MirPlaceBase::Temp(_) => None,
            })
            .unwrap_or_else(|| return_ty.semantic_id())
    }

    fn round_f64_to_target(
        &mut self,
        val_f64: ValId,
        dst_ty_id: radix_types::TypeId,
        insts: &mut Vec<Inst>,
    ) -> (ValId, ScalarInfo) {
        let dst_fmt = crate::numerics::any_float_format(self.types, dst_ty_id);
        if let Some(fmt) = dst_fmt
            && fmt != FloatFormat::F32
            && fmt != FloatFormat::F64
        {
            let pf = self.emit_const(
                insts,
                Constant::I32(crate::numerics::pack_float_format(fmt)),
            );
            let imp = self.imports.param_float_round();
            let rounded = self.call_rt_import_val(insts, imp, &[val_f64, pf], Ty::F64);
            return (rounded, f64_info());
        }
        let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
            .ok()
            .filter(|s| s.ty.is_float())
            .unwrap_or_else(f64_info);
        let out = if dst_info.ty == Ty::F32 {
            self.emit_convert(insts, ConvertOp::FloatDemote, val_f64, Ty::F32)
        } else {
            val_f64
        };
        (out, dst_info)
    }

    fn store_scalar_into_addr(
        &mut self,
        insts: &mut Vec<Inst>,
        addr: ValId,
        offset: u32,
        val: ValId,
    ) {
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: i32::try_from(offset).unwrap_or(0),
                val,
                flags: MemFlags::natural(),
            },
        });
    }

    fn scalar_math_opcode(func: MirMathFunction) -> Option<i32> {
        match func {
            MirMathFunction::Abs => None,
            MirMathFunction::Exp => Some(0),
            MirMathFunction::Ln => Some(1),
            MirMathFunction::Log10 => Some(2),
            MirMathFunction::Sin => Some(3),
            MirMathFunction::Cos => Some(4),
            MirMathFunction::Tan => Some(5),
            MirMathFunction::Cbrt => Some(6),
            MirMathFunction::Asin => Some(7),
            MirMathFunction::Acos => Some(8),
            MirMathFunction::Atan => Some(9),
            MirMathFunction::Sinh => Some(10),
            MirMathFunction::Cosh => Some(11),
            MirMathFunction::Tanh => Some(12),
            MirMathFunction::Asinh => Some(13),
            MirMathFunction::Acosh => Some(14),
            MirMathFunction::Atanh => Some(15),
            MirMathFunction::Exp2 => Some(16),
            MirMathFunction::Log2 => Some(17),
            MirMathFunction::Expm1 => Some(18),
            MirMathFunction::Log1p => Some(19),
            MirMathFunction::Sqrt => Some(20),
            MirMathFunction::Rsqrt => Some(21),
            MirMathFunction::Sign => Some(22),
            MirMathFunction::Floor => Some(23),
            MirMathFunction::Ceiling => Some(24),
            MirMathFunction::Round => Some(25),
            MirMathFunction::Truncate => Some(26),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_scalar_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        val: ValId,
        info: ScalarInfo,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::Absolute if info.ty.is_float() => {
                let out = self.emit_float_abs(&mut cursor.insts, val, info.ty);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Absolute if !info.ty.is_float() => {
                if info.is_signed_int() {
                    let src_bits = info.ty.int_bits().unwrap_or(64);
                    let dst_bits = destination
                        .as_ref()
                        .and_then(|place| match place.base {
                            radix_mir::MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
                            radix_mir::MirPlaceBase::Temp(_) => None,
                        })
                        .and_then(|ty| crate::classify_scalar_type(self.types, ty, &self.name).ok())
                        .and_then(|s| s.ty.int_bits())
                        .unwrap_or(src_bits);
                    let work_ty = if dst_bits > src_bits {
                        if dst_bits > 64 { Ty::I128 } else { Ty::I64 }
                    } else if src_bits < 64 {
                        Ty::I64
                    } else {
                        Ty::I128
                    };
                    let work_val = if info.ty == work_ty {
                        val
                    } else {
                        self.emit_convert(&mut cursor.insts, ConvertOp::SExt, val, work_ty)
                    };
                    let work_info = ScalarInfo {
                        ty: work_ty,
                        policy: ScalarPolicy::TrappingSigned,
                        bit_width: if work_ty == Ty::I128 { 128 } else { 64 },
                    };
                    if info.ty == Ty::I128 {
                        // Narrower signed values widen into a larger carrier above, so only
                        // `i128::MIN` can overflow negation when taking its absolute value.
                        let min_val = self.emit_const(&mut cursor.insts, Constant::I128(i128::MIN));
                        let is_min = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, work_val, min_val);
                        self.emit_trap_branch(cursor, completed, is_min, TrapKind::StoreOverflow);
                    }
                    let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(work_ty));
                    let is_neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, work_val, zero);
                    let negated = self.emit_tagged(
                        &mut cursor.insts,
                        work_ty,
                        Op::IntBin {
                            op: IntBinOp::Sub,
                            lhs: zero,
                            rhs: work_val,
                        },
                    );
                    let out =
                        self.emit_select(&mut cursor.insts, work_ty, is_neg, negated, work_val);
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(out, work_info),
                        cursor,
                        completed,
                    )
                } else {
                    self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(val, info),
                        cursor,
                        completed,
                    )
                }
            }
            MirCollectionOp::Minimum | MirCollectionOp::Maximum => {
                let [_, rhs_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let (rhs, _) = self.lower_scalar_operand(rhs_op, cursor, completed, Some(info))?;
                let cmp_op = match (op, info.ty.is_float(), info.is_signed_int()) {
                    (MirCollectionOp::Minimum, true, _) => CmpOp::FLt,
                    (MirCollectionOp::Maximum, true, _) => CmpOp::FGt,
                    (MirCollectionOp::Minimum, false, true) => CmpOp::SLt,
                    (MirCollectionOp::Maximum, false, true) => CmpOp::SGt,
                    (MirCollectionOp::Minimum, false, false) => CmpOp::ULt,
                    _ => CmpOp::UGt,
                };
                let take_lhs = self.emit_cmp(&mut cursor.insts, cmp_op, val, rhs);
                let out = self.emit_select(&mut cursor.insts, info.ty, take_lhs, val, rhs);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Signum if info.ty.is_float() => {
                let v64 = self.widen_scalar(&mut cursor.insts, val, info, Ty::F64);
                let code = self.emit_const(&mut cursor.insts, Constant::I32(22));
                let imp = self.imports.math_f64();
                let res64 = self.call_rt_import_val(&mut cursor.insts, imp, &[code, v64], Ty::F64);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let (out, dst_info) = self.round_f64_to_target(res64, dst_ty_id, &mut cursor.insts);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Signum if !info.ty.is_float() => {
                let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(info.ty));
                let one = self.emit_const(&mut cursor.insts, crate::int_constant(info.ty, 1));
                let pos = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, val, zero);
                let pos_or_zero = self.emit_select(&mut cursor.insts, info.ty, pos, one, zero);
                let out = if info.is_signed_int() {
                    let neg_one =
                        self.emit_const(&mut cursor.insts, crate::int_constant(info.ty, -1));
                    let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, val, zero);
                    self.emit_select(&mut cursor.insts, info.ty, neg, neg_one, pos_or_zero)
                } else {
                    pos_or_zero
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::ScalarMath(func) => {
                let v64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let res64 = if let Some(opcode) = Self::scalar_math_opcode(*func) {
                    let code = self.emit_const(&mut cursor.insts, Constant::I32(opcode));
                    let imp = self.imports.math_f64();
                    self.call_rt_import_val(&mut cursor.insts, imp, &[code, v64], Ty::F64)
                } else {
                    self.emit_fabs(&mut cursor.insts, v64)
                };
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let (out, dst_info) = self.round_f64_to_target(res64, dst_ty_id, &mut cursor.insts);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Floor
            | MirCollectionOp::Ceiling
            | MirCollectionOp::Round
            | MirCollectionOp::Truncate
                if info.ty.is_float() =>
            {
                let opcode = match op {
                    MirCollectionOp::Floor => 23,
                    MirCollectionOp::Ceiling => 24,
                    MirCollectionOp::Round => 25,
                    _ => 26,
                };
                let v64 = self.widen_scalar(&mut cursor.insts, val, info, Ty::F64);
                let code = self.emit_const(&mut cursor.insts, Constant::I32(opcode));
                let imp = self.imports.math_f64();
                let rounded =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[code, v64], Ty::F64);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let is_float_dst = crate::numerics::any_float_format(self.types, dst_ty_id)
                    .is_some()
                    || crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                        .is_ok_and(|s| s.ty.is_float());
                if is_float_dst {
                    let (out, dst_info) =
                        self.round_f64_to_target(rounded, dst_ty_id, &mut cursor.insts);
                    return self.write_opt_dest(
                        destination,
                        LoweredValue::Scalar(out, dst_info),
                        cursor,
                        completed,
                    );
                }
                let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                    .ok()
                    .filter(|s| !s.ty.is_float())
                    .unwrap_or_else(i64_info);
                let (lo_f, hi_excl_f) = if dst_info.bit_width == 128 {
                    if dst_info.is_unsigned() {
                        (
                            0.0_f64,
                            340_282_366_920_938_463_463_374_607_431_768_211_456.0_f64,
                        )
                    } else {
                        (
                            -170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64,
                            170_141_183_460_469_231_731_687_303_715_884_105_728.0_f64,
                        )
                    }
                } else if let Some((lo, hi)) = dst_info.int_range() {
                    if dst_info.bit_width == 64 && dst_info.is_unsigned() {
                        (0.0_f64, 18_446_744_073_709_551_616.0_f64)
                    } else if dst_info.bit_width == 64 {
                        (
                            -9_223_372_036_854_775_808.0_f64,
                            9_223_372_036_854_775_808.0_f64,
                        )
                    } else {
                        #[allow(clippy::cast_precision_loss)]
                        (lo as f64, (hi + 1) as f64)
                    }
                } else if dst_info.is_unsigned() {
                    (0.0_f64, 18_446_744_073_709_551_616.0_f64)
                } else {
                    (
                        -9_223_372_036_854_775_808.0_f64,
                        9_223_372_036_854_775_808.0_f64,
                    )
                };
                let lo_c = self.emit_const(&mut cursor.insts, Constant::F64(lo_f));
                let hi_excl_c = self.emit_const(&mut cursor.insts, Constant::F64(hi_excl_f));
                // Ordered comparisons reject NaN and both infinities in addition to out-of-range values.
                let ge_lo = self.emit_cmp(&mut cursor.insts, CmpOp::FGe, rounded, lo_c);
                let lt_hi = self.emit_cmp(&mut cursor.insts, CmpOp::FLt, rounded, hi_excl_c);
                let in_bounds = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, ge_lo, lt_hi);
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                let oob = self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, in_bounds, one);
                self.emit_trap_branch(cursor, completed, oob, TrapKind::ConversionFailed);
                let mid_ty = if dst_info.bit_width == 128 {
                    Ty::I128
                } else {
                    Ty::I64
                };
                let mid_bits = if dst_info.bit_width == 128 { 128 } else { 64 };
                let (cvt_op, mid_info) = if dst_info.is_unsigned() {
                    (
                        ConvertOp::FloatToUInt(RoundingMode::Trunc),
                        ScalarInfo {
                            ty: mid_ty,
                            policy: ScalarPolicy::TrappingUnsigned,
                            bit_width: mid_bits,
                        },
                    )
                } else {
                    (
                        ConvertOp::FloatToSInt(RoundingMode::Trunc),
                        ScalarInfo {
                            ty: mid_ty,
                            policy: ScalarPolicy::TrappingSigned,
                            bit_width: mid_bits,
                        },
                    )
                };
                let int_val = self.emit_convert(&mut cursor.insts, cvt_op, rounded, mid_ty);
                let out = self.finish_scalar_to_dst(cursor, completed, int_val, mid_info, dst_info);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Atan2 | MirCollectionOp::Hypot => {
                let [_, x_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let y64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let (x_val, x_info) = self.lower_scalar_operand(x_op, cursor, completed, None)?;
                let x64 = self.scalar_to_f64(&mut cursor.insts, x_val, x_info);
                let imp = if matches!(op, MirCollectionOp::Atan2) {
                    self.imports.float_atan2()
                } else {
                    self.imports.float_hypot()
                };
                let res64 = self.call_rt_import_val(&mut cursor.insts, imp, &[y64, x64], Ty::F64);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let (out, dst_info) = self.round_f64_to_target(res64, dst_ty_id, &mut cursor.insts);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Ldexp => {
                let [_, k_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let x64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let (k_val, k_info) = self.lower_scalar_operand(k_op, cursor, completed, None)?;
                let k64 = self.widen_scalar(&mut cursor.insts, k_val, k_info, Ty::I64);
                let unsigned_exp = self.emit_const(
                    &mut cursor.insts,
                    Constant::I8(i8::from(k_info.is_unsigned())),
                );
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let fmt = crate::numerics::any_float_format(self.types, dst_ty_id)
                    .unwrap_or(FloatFormat::F64);
                let packed = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(crate::numerics::pack_float_format(fmt)),
                );
                let imp = self.imports.float_ldexp();
                let res64 = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[x64, k64, unsigned_exp, packed],
                    Ty::F64,
                );
                let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                    .ok()
                    .filter(|s| s.ty.is_float())
                    .unwrap_or_else(f64_info);
                let out = if dst_info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, res64, Ty::F32)
                } else {
                    res64
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Fma => {
                let [_, b_op, c_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let a64 = self.scalar_to_f64(&mut cursor.insts, val, info);
                let (b_val, b_info) = self.lower_scalar_operand(b_op, cursor, completed, None)?;
                let b64 = self.scalar_to_f64(&mut cursor.insts, b_val, b_info);
                let (c_val, c_info) = self.lower_scalar_operand(c_op, cursor, completed, None)?;
                let c64 = self.scalar_to_f64(&mut cursor.insts, c_val, c_info);
                let dst_ty_id = self.scalar_dst_type_id(destination, return_ty);
                let fmt = crate::numerics::any_float_format(self.types, dst_ty_id)
                    .unwrap_or(FloatFormat::F64);
                let packed = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(crate::numerics::pack_float_format(fmt)),
                );
                let imp = self.imports.float_fma();
                let res64 = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[a64, b64, c64, packed],
                    Ty::F64,
                );
                let dst_info = crate::classify_scalar_type(self.types, dst_ty_id, &self.name)
                    .ok()
                    .filter(|s| s.ty.is_float())
                    .unwrap_or_else(f64_info);
                let out = if dst_info.ty == Ty::F32 {
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, res64, Ty::F32)
                } else {
                    res64
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, dst_info),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::SinCos if info.ty.is_float() => {
                let x64 = self.widen_scalar(&mut cursor.insts, val, info, Ty::F64);
                let cos_slot = self.alloc_layout_slot(8, 8);
                let cos_addr = self.emit_stack_addr(&mut cursor.insts, cos_slot);
                let imp = self.imports.float_sincos();
                let sin_v =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[x64, cos_addr], Ty::F64);
                let cos_v = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(cos_v, Ty::F64)],
                    op: Op::Load {
                        addr: cos_addr,
                        offset: 0,
                        ty: Ty::F64,
                        flags: MemFlags::natural(),
                    },
                });
                let Some(dst_place) = destination else {
                    return Ok(());
                };
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                let ResolvedPlace::Physical { addr, layout, .. } = dst else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let AggregateLayoutKind::Tuple(members) = &layout.kind else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let [m_sin, m_cos] = members.as_slice() else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let (sin_ty, cos_ty) = match self.types.get(return_ty.semantic_id()) {
                    radix_types::Type::Tuple(tys) => match tys.as_slice() {
                        [a, b] => (*a, *b),
                        _ => (return_ty.semantic_id(), return_ty.semantic_id()),
                    },
                    _ => (return_ty.semantic_id(), return_ty.semantic_id()),
                };
                let (sin_out, _) = self.round_f64_to_target(sin_v, sin_ty, &mut cursor.insts);
                let (cos_out, _) = self.round_f64_to_target(cos_v, cos_ty, &mut cursor.insts);
                self.store_scalar_into_addr(&mut cursor.insts, addr, m_sin.offset, sin_out);
                self.store_scalar_into_addr(&mut cursor.insts, addr, m_cos.offset, cos_out);
                Ok(())
            }
            MirCollectionOp::Approximate => {
                let eq = match args {
                    [_, right, tolerance] => {
                        let (r_val, r_info) =
                            self.lower_scalar_operand(right, cursor, completed, None)?;
                        let (t_val, t_info) =
                            self.lower_scalar_operand(tolerance, cursor, completed, None)?;
                        let a = self.scalar_to_f64(&mut cursor.insts, val, info);
                        let b = self.scalar_to_f64(&mut cursor.insts, r_val, r_info);
                        let t = self.scalar_to_f64(&mut cursor.insts, t_val, t_info);
                        let diff = self.emit_float_bin(&mut cursor.insts, FloatBinOp::Sub, a, b);
                        let dist = self.emit_fabs(&mut cursor.insts, diff);
                        self.emit_cmp(&mut cursor.insts, CmpOp::FLe, dist, t)
                    }
                    [_, right, relative, absolute, negated] => {
                        let (neg_val, neg_info) = self.lower_scalar_operand(
                            negated,
                            cursor,
                            completed,
                            Some(bool_info()),
                        )?;
                        let default_tolerance = matches!(
                            (relative, absolute),
                            (
                                MirOperand::Constant(MirConstant::Float(rel)),
                                MirOperand::Constant(MirConstant::Float(abs)),
                            ) if (*rel - 1e-9).abs() == 0.0 && *abs == 0.0
                        );
                        let (r_val, r_info) =
                            self.lower_scalar_operand(right, cursor, completed, None)?;
                        let equal = if default_tolerance
                            && !info.ty.is_float()
                            && !r_info.ty.is_float()
                        {
                            let needs_wide = info.ty == Ty::I128
                                || r_info.ty == Ty::I128
                                || (info.bit_width == 64 && info.is_unsigned())
                                || (r_info.bit_width == 64 && r_info.is_unsigned());
                            if needs_wide {
                                let a = self.widen_scalar(&mut cursor.insts, val, info, Ty::I128);
                                let b =
                                    self.widen_scalar(&mut cursor.insts, r_val, r_info, Ty::I128);
                                let a_u128 = info.ty == Ty::I128 && info.is_unsigned();
                                let b_u128 = r_info.ty == Ty::I128 && r_info.is_unsigned();
                                let zero = self.emit_const(&mut cursor.insts, Constant::I128(0));
                                let scale = self
                                    .emit_const(&mut cursor.insts, Constant::I128(1_000_000_000));
                                // Exact overflow-free integer check:
                                // `10^9 * |a - b| <= max(|a|, |b|)` iff `|a - b| <= max(|a|, |b|) / 10^9`.
                                let (dist, larger, sign_mismatch) = if a_u128 || b_u128 {
                                    let opp_sign = if a_u128 && b_u128 {
                                        self.emit_const(&mut cursor.insts, Constant::I8(0))
                                    } else if a_u128 {
                                        self.emit_cmp(&mut cursor.insts, CmpOp::SLt, b, zero)
                                    } else {
                                        self.emit_cmp(&mut cursor.insts, CmpOp::SLt, a, zero)
                                    };
                                    let a_lt_b = self.emit_cmp(&mut cursor.insts, CmpOp::ULt, a, b);
                                    let hi =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, b, a);
                                    let lo =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, a, b);
                                    let dist = self.emit_tagged(
                                        &mut cursor.insts,
                                        Ty::I128,
                                        Op::IntBin {
                                            op: IntBinOp::Sub,
                                            lhs: hi,
                                            rhs: lo,
                                        },
                                    );
                                    (dist, hi, opp_sign)
                                } else {
                                    let a_lt_b = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, a, b);
                                    let hi =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, b, a);
                                    let lo =
                                        self.emit_select(&mut cursor.insts, Ty::I128, a_lt_b, a, b);
                                    // `hi >= lo` in signed i128 => `hi - lo` is exact unsigned u128 distance.
                                    let dist = self.emit_tagged(
                                        &mut cursor.insts,
                                        Ty::I128,
                                        Op::IntBin {
                                            op: IntBinOp::Sub,
                                            lhs: hi,
                                            rhs: lo,
                                        },
                                    );
                                    let abs_u128 =
                                        |this: &mut Self, insts: &mut Vec<Inst>, x: ValId| {
                                            let is_neg = this.emit_cmp(insts, CmpOp::SLt, x, zero);
                                            let nx = this.emit_tagged(
                                                insts,
                                                Ty::I128,
                                                Op::IntBin {
                                                    op: IntBinOp::Sub,
                                                    lhs: zero,
                                                    rhs: x,
                                                },
                                            );
                                            this.emit_select(insts, Ty::I128, is_neg, nx, x)
                                        };
                                    let abs_a = abs_u128(self, &mut cursor.insts, a);
                                    let abs_b = abs_u128(self, &mut cursor.insts, b);
                                    let abs_lt =
                                        self.emit_cmp(&mut cursor.insts, CmpOp::ULt, abs_a, abs_b);
                                    let larger = self.emit_select(
                                        &mut cursor.insts,
                                        Ty::I128,
                                        abs_lt,
                                        abs_b,
                                        abs_a,
                                    );
                                    let no_mismatch =
                                        self.emit_const(&mut cursor.insts, Constant::I8(0));
                                    (dist, larger, no_mismatch)
                                };
                                let limit = self.emit_tagged(
                                    &mut cursor.insts,
                                    Ty::I128,
                                    Op::IntBin {
                                        op: IntBinOp::UDiv,
                                        lhs: larger,
                                        rhs: scale,
                                    },
                                );
                                let within =
                                    self.emit_cmp(&mut cursor.insts, CmpOp::ULe, dist, limit);
                                let zero_i8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
                                self.emit_select(
                                    &mut cursor.insts,
                                    Ty::I8,
                                    sign_mismatch,
                                    zero_i8,
                                    within,
                                )
                            } else {
                                let a = self.widen_scalar(&mut cursor.insts, val, info, Ty::I64);
                                let b =
                                    self.widen_scalar(&mut cursor.insts, r_val, r_info, Ty::I64);
                                let imp = self.imports.approx_int();
                                self.call_rt_import_val(&mut cursor.insts, imp, &[a, b], Ty::I8)
                            }
                        } else {
                            let (rel_val, rel_info) =
                                self.lower_scalar_operand(relative, cursor, completed, None)?;
                            let (abs_val, abs_info) =
                                self.lower_scalar_operand(absolute, cursor, completed, None)?;
                            let mut a = self.scalar_to_f64(&mut cursor.insts, val, info);
                            let mut b = self.scalar_to_f64(&mut cursor.insts, r_val, r_info);
                            let mut rel = self.scalar_to_f64(&mut cursor.insts, rel_val, rel_info);
                            let mut abs = self.scalar_to_f64(&mut cursor.insts, abs_val, abs_info);
                            if info.ty == Ty::F32 && r_info.ty == Ty::F32 {
                                for v in [&mut a, &mut b, &mut rel, &mut abs] {
                                    let reduced = self.emit_convert(
                                        &mut cursor.insts,
                                        ConvertOp::FloatDemote,
                                        *v,
                                        Ty::F32,
                                    );
                                    *v = self.emit_convert(
                                        &mut cursor.insts,
                                        ConvertOp::FloatPromote,
                                        reduced,
                                        Ty::F64,
                                    );
                                }
                            }
                            let mag_a = self.emit_fabs(&mut cursor.insts, a);
                            let mag_b = self.emit_fabs(&mut cursor.insts, b);
                            let larger = self.emit_rust_fmax(&mut cursor.insts, mag_a, mag_b);
                            let scaled = self.emit_float_bin(
                                &mut cursor.insts,
                                FloatBinOp::Mul,
                                rel,
                                larger,
                            );
                            let limit = self.emit_rust_fmax(&mut cursor.insts, scaled, abs);
                            let diff =
                                self.emit_float_bin(&mut cursor.insts, FloatBinOp::Sub, a, b);
                            let dist = self.emit_fabs(&mut cursor.insts, diff);
                            self.emit_cmp(&mut cursor.insts, CmpOp::FLe, dist, limit)
                        };
                        let neg_i8 =
                            self.widen_scalar(&mut cursor.insts, neg_val, neg_info, Ty::I8);
                        self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, equal, neg_i8)
                    }
                    _ => return Err(refuse("runtime-call-collection", &self.name)),
                };
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(eq, bool_info()),
                    cursor,
                    completed,
                )
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    fn is_opaque_ptr_elem(repr: &ValueRepr) -> bool {
        matches!(
            repr,
            ValueRepr::Physical(_)
                | ValueRepr::RuntimeArray(_)
                | ValueRepr::Handle(
                    HandleKind::Ascii
                        | HandleKind::Bytes
                        | HandleKind::Map
                        | HandleKind::Ledger
                        | HandleKind::Set
                        | HandleKind::Value
                        | HandleKind::Channel
                        | HandleKind::Regex
                        | HandleKind::Match
                        | HandleKind::BoxedStruct(_)
                        | HandleKind::BoxedEnum(_)
                        | HandleKind::Closure
                        | HandleKind::ClosureEnv
                        | HandleKind::SharedCell
                        | HandleKind::Inf
                        | HandleKind::Decimal
                        | HandleKind::Rational
                        | HandleKind::Complex
                        | HandleKind::Interval
                        | HandleKind::AtomicCell
                )
        ) || matches!(repr, ValueRepr::Scalar(s) if s.ty == Ty::I128)
    }

    fn infer_elem_repr_for_array(
        &self,
        elem_repr: Option<ValueRepr>,
        item_op: &MirOperand,
        cursor: &BlockCursor,
    ) -> Result<ValueRepr, LowerError> {
        if let Some(er) = elem_repr {
            return Ok(er);
        }
        self.peek_operand_repr(item_op, &cursor.block_vals)
            .ok_or_else(|| refuse("runtime-call-collection", &self.name))
    }

    pub(crate) fn lower_text_arg(
        &mut self,
        op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let val = self.lower_typed_operand(
            op,
            cursor,
            completed,
            Some(&ValueRepr::Handle(HandleKind::Text)),
        )?;
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => Ok(ptr),
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Ascii,
            } => {
                let imp = self.imports.text_from_ascii();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr))
            }
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    pub(crate) fn lower_i64_arg(
        &mut self,
        op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let (v, info) = self.lower_scalar_operand(op, cursor, completed, None)?;
        Ok(self.fit_extend(&mut cursor.insts, v, info, Ty::I64))
    }

    pub(crate) fn write_opt_dest(
        &mut self,
        destination: &Option<MirPlace>,
        val: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if let Some(dst_place) = destination {
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(dst, val, cursor, completed)?;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Wide formatting & `¶ "spec"`
    // -----------------------------------------------------------------------

    pub(crate) fn split_wide_to_i64_pair(
        &mut self,
        insts: &mut Vec<Inst>,
        val: ValId,
        info: ScalarInfo,
    ) -> (ValId, ValId) {
        if info.ty == Ty::I128 {
            let lo = self.emit_convert(insts, ConvertOp::Trunc, val, Ty::I64);
            let k = self.emit_const(insts, Constant::I128(64));
            let shifted = self.emit_bit(insts, BitOp::LShr, Ty::I128, val, k);
            let hi = self.emit_convert(insts, ConvertOp::Trunc, shifted, Ty::I64);
            (lo, hi)
        } else {
            let lo = self.fit_extend(insts, val, info, Ty::I64);
            let hi = if info.is_signed_int() {
                let k = self.emit_const(insts, Constant::I64(63));
                self.emit_bit(insts, BitOp::AShr, Ty::I64, lo, k)
            } else {
                self.emit_const(insts, Constant::I64(0))
            };
            (lo, hi)
        }
    }

    pub(crate) fn render_operand_with_spec(
        &mut self,
        arg: &MirOperand,
        spec: &str,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let spec_id = self.data.intern_text(spec);
        let spec_ptr = self.emit_data_addr(&mut cursor.insts, spec_id);
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        if let Some(txt) = self.try_render_wide_with_spec(&val, spec_ptr, cursor) {
            return Ok(txt);
        }
        match val {
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => {
                let imp = self.imports.format_text_spec();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, spec_ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Ascii,
            } => {
                let to_txt = self.imports.text_from_ascii();
                let txt = self.call_rt_import_val(&mut cursor.insts, to_txt, &[ptr], Ty::Ptr);
                let imp = self.imports.format_text_spec();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[txt, spec_ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Decimal,
            } => {
                let imp = self.imports.format_dec_spec();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, spec_ptr], Ty::Ptr))
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Inf,
            } => {
                let imp = self.imports.format_inf_spec();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, spec_ptr], Ty::Ptr))
            }
            LoweredValue::Scalar(v, info) if info.policy == ScalarPolicy::Float => {
                let narrow = i32::from(info.ty == Ty::F32 || info.bit_width < 64);
                let v64 = self.widen_scalar(&mut cursor.insts, v, info, Ty::F64);
                let narrow_v = self.emit_const(&mut cursor.insts, Constant::I32(narrow));
                let imp = self.imports.format_float_spec();
                Ok(self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[v64, narrow_v, spec_ptr],
                    Ty::Ptr,
                ))
            }
            LoweredValue::Scalar(v, info) if info.policy != ScalarPolicy::Bool => {
                let (lo, hi) = self.split_wide_to_i64_pair(&mut cursor.insts, v, info);
                let unsigned = self.emit_const(
                    &mut cursor.insts,
                    Constant::I8(i8::from(info.is_unsigned() || info.is_raw_bits())),
                );
                let imp = self.imports.format_int_spec();
                Ok(self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[lo, hi, unsigned, spec_ptr],
                    Ty::Ptr,
                ))
            }
            _ => Err(refuse("runtime-call-format", &self.name)),
        }
    }

    // -----------------------------------------------------------------------
    // Extended `Convert` (`string ↦ T`, `T ↦ string`, recovery, `recovery_block`,
    // `struct_defaults`, `MirConversionFlavor::Shaped`)
    // -----------------------------------------------------------------------

    pub(crate) fn try_lower_extended_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(arg) = args.first() else {
            return Ok(false);
        };
        let src_repr = classify_repr_with_channels(
            self.mir_ctx,
            conv.source_ty,
            &self.name,
            self.channel_handles,
        )?;
        let dst_repr = classify_repr_with_channels(
            self.mir_ctx,
            conv.target_ty,
            &self.name,
            self.channel_handles,
        )?;

        // 1. `MirConversionFlavor::Shaped`: elementwise conversion over `RuntimeArray`.
        if matches!(conv.flavor, MirConversionFlavor::Shaped) {
            return self.lower_shaped_convert(
                destination,
                conv,
                arg,
                &src_repr,
                &dst_repr,
                cursor,
                completed,
            );
        }

        // 1b. Container / regex / bounded-text / ranged-array conversions.
        if self.lower_container_convert(
            destination,
            conv,
            arg,
            &src_repr,
            &dst_repr,
            cursor,
            completed,
        )? {
            return Ok(true);
        }

        // 2. `string`/`ascii` -> scalar (`int`, `u64`, `f32`, `f64`, etc.) with optional recovery / recovery_block.
        if matches!(
            src_repr,
            ValueRepr::Handle(HandleKind::Text | HandleKind::Ascii)
        ) && let ValueRepr::Scalar(dst_info) = dst_repr
            && !matches!(dst_info.policy, ScalarPolicy::Bool)
            && dst_info.ty != Ty::I128
        {
            return self.lower_text_to_scalar_convert(
                destination,
                conv,
                arg,
                dst_info,
                cursor,
                completed,
            );
        }

        // 3. Scalar -> `string` (including `u64` / `i128` / `bool` / `f64`).
        if matches!(src_repr, ValueRepr::Scalar(_))
            && matches!(dst_repr, ValueRepr::Handle(HandleKind::Text))
            && conv.recovery.is_none()
            && conv.recovery_block.is_none()
        {
            let text_ptr = self.render_operand_to_text_ext(arg, cursor, completed)?;
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: text_ptr,
                    kind: HandleKind::Text,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // 4. `string <-> bytes` and `string <-> ascii`.
        match (&src_repr, &dst_repr) {
            (ValueRepr::Handle(HandleKind::Text), ValueRepr::Handle(HandleKind::Bytes))
                if conv.recovery.is_none() && conv.recovery_block.is_none() =>
            {
                let p = self.lower_text_arg(arg, cursor, completed)?;
                let imp = self.imports.bytes_from_text();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[p], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Bytes,
                    },
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            (ValueRepr::Handle(HandleKind::Bytes), ValueRepr::Handle(HandleKind::Text))
                if conv.recovery.is_none() && conv.recovery_block.is_none() =>
            {
                let LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Bytes,
                } = self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
                else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                let imp = self.imports.text_from_bytes();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            (ValueRepr::Handle(HandleKind::Ascii), ValueRepr::Handle(HandleKind::Text))
                if conv.recovery.is_none() && conv.recovery_block.is_none() =>
            {
                let LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Ascii,
                } = self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
                else {
                    return Err(refuse("runtime-call-convert", &self.name));
                };
                let imp = self.imports.text_from_ascii();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Text,
                    },
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            (ValueRepr::Handle(HandleKind::Text), ValueRepr::Handle(HandleKind::Ascii))
                if conv.recovery.is_none() && conv.recovery_block.is_none() =>
            {
                let p = self.lower_text_arg(arg, cursor, completed)?;
                let imp = self.imports.ascii_from_text();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[p], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Ascii,
                    },
                    cursor,
                    completed,
                )?;
                return Ok(true);
            }
            _ => {}
        }

        // 5. `string -> list<b8>` (`let lb8 raw ↤ s`).
        if matches!(
            src_repr,
            ValueRepr::Handle(HandleKind::Text | HandleKind::Ascii)
        ) && matches!(dst_repr, ValueRepr::RuntimeArray(ref info) if matches!(info.elem.as_ref(), ValueRepr::Scalar(s) if s.bit_width == 8))
            && conv.recovery.is_none()
            && conv.recovery_block.is_none()
        {
            let p = self.lower_text_arg(arg, cursor, completed)?;
            let imp = self.imports.text_bytes_list();
            let out = self.call_rt_import_val(&mut cursor.insts, imp, &[p], Ty::Ptr);
            self.write_opt_dest(
                destination,
                LoweredValue::RuntimeArray { handle: out },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // 6. Scalar conversion with inline `recovery` or deferred `recovery_block`
        // (e.g. `let int v ↤ u ⊥ 0` or `u8 ↤ n ⊥ 255`).
        if let (ValueRepr::Scalar(src_info), ValueRepr::Scalar(dst_info)) = (&src_repr, &dst_repr)
            && (conv.recovery.is_some() || conv.recovery_block.is_some())
        {
            return self.lower_scalar_convert_with_recovery(
                destination,
                conv,
                arg,
                *src_info,
                *dst_info,
                cursor,
                completed,
            );
        }

        // 7. `Option<T>` extraction with `recovery` or `recovery_block`.
        if let ValueRepr::Physical(PhysicalLayout {
            kind:
                AggregateLayoutKind::Option {
                    payload,
                    payload_offset,
                    ..
                },
            ..
        }) = &src_repr
            && (conv.recovery.is_some()
                || conv.recovery_block.is_some()
                || *payload.as_ref() == dst_repr)
        {
            let LoweredValue::Physical { addr: opt_addr, .. } =
                self.lower_typed_operand(arg, cursor, completed, Some(&src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let tag = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(tag, Ty::I8)],
                op: Op::Load {
                    addr: opt_addr,
                    offset: 0,
                    ty: Ty::I8,
                    flags: MemFlags::natural(),
                },
            });
            let ok_bb = self.alloc_block();
            let fail_bb = self.alloc_block();
            let done_bb = self.alloc_block();
            let cur = std::mem::replace(
                cursor,
                BlockCursor {
                    cur_bb_id: ok_bb,
                    cur_bb_params: vec![],
                    insts: Vec::new(),
                    block_vals: Default::default(),
                },
            );
            let saved_vals = cur.block_vals;
            cursor.block_vals = saved_vals.clone();
            completed.push(Block {
                id: cur.cur_bb_id,
                hint: BlockHint::Normal,
                params: cur.cur_bb_params,
                insts: cur.insts,
                term: Term::Branch {
                    cond: tag,
                    then_bb: ok_bb,
                    then_args: vec![],
                    else_bb: fail_bb,
                    else_args: vec![],
                },
            });
            let pay_addr = self.emit_ptr_offset(&mut cursor.insts, opt_addr, *payload_offset);
            let val = self.load_from_addr(&mut cursor.insts, pay_addr, payload);
            self.write_opt_dest(destination, val, cursor, completed)?;
            let ok_done = std::mem::replace(
                cursor,
                BlockCursor {
                    cur_bb_id: fail_bb,
                    cur_bb_params: vec![],
                    insts: Vec::new(),
                    block_vals: saved_vals.clone(),
                },
            );
            completed.push(Block {
                id: ok_done.cur_bb_id,
                hint: BlockHint::Normal,
                params: ok_done.cur_bb_params,
                insts: ok_done.insts,
                term: Term::Jump {
                    target: done_bb,
                    args: vec![],
                },
            });
            let fail_term = if let Some(rec_bb) = conv.recovery_block {
                Term::Jump {
                    target: self.resolve_block(rec_bb)?,
                    args: vec![],
                }
            } else if let Some(rec_op) = &conv.recovery {
                let fb = self.lower_typed_operand(rec_op, cursor, completed, Some(&dst_repr))?;
                self.write_opt_dest(destination, fb, cursor, completed)?;
                Term::Jump {
                    target: done_bb,
                    args: vec![],
                }
            } else {
                let always = self.emit_const(&mut cursor.insts, Constant::I8(1));
                self.emit_trap_branch(cursor, completed, always, TrapKind::ConversionFailed);
                Term::Jump {
                    target: done_bb,
                    args: vec![],
                }
            };
            let fail_done = std::mem::replace(
                cursor,
                BlockCursor {
                    cur_bb_id: done_bb,
                    cur_bb_params: vec![],
                    insts: Vec::new(),
                    block_vals: saved_vals,
                },
            );
            completed.push(Block {
                id: fail_done.cur_bb_id,
                hint: BlockHint::Normal,
                params: fail_done.cur_bb_params,
                insts: fail_done.insts,
                term: fail_term,
            });
            return Ok(true);
        }

        // 8. Struct extraction with `struct_defaults` (default-seeded fields from `Handle(Value)`).
        if !conv.struct_defaults.is_empty()
            && matches!(src_repr, ValueRepr::Handle(HandleKind::Value))
            && let ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Struct { def, fields },
                size,
                ..
            }) = &dst_repr
        {
            let Some(dst_place) = destination else {
                return Ok(true);
            };
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            let ResolvedPlace::Physical { addr: dst_addr, .. } = dst else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            self.emit_mem_zero(&mut cursor.insts, dst_addr, *size);
            if let Some(defaults) = conv.struct_defaults.iter().find(|d| d.def_id == *def) {
                for named in &defaults.fields {
                    if let Some(field) = fields.iter().find(|f| f.name == named.name) {
                        let dv = self.lower_typed_operand(
                            &named.value,
                            cursor,
                            completed,
                            Some(&field.repr),
                        )?;
                        self.store_into_offset(
                            dst_addr,
                            field.offset,
                            &field.repr,
                            dv,
                            cursor,
                            completed,
                        )?;
                    }
                }
            }
            return Ok(true);
        }

        Ok(false)
    }

    fn render_operand_to_text_ext(
        &mut self,
        arg: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let opt_ty = self.operand_type_id(arg);
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        let dynamic = opt_ty.is_some_and(|t| crate::runtime::holds_dynamic_data(self.types, t, 0));
        let ctx = crate::runtime::DisplayCtx {
            in_collection: false,
            dynamic,
        };
        self.render_lowered_value_to_text_ctx(val, opt_ty, ctx, cursor, completed)
            .map_err(|err| {
                if matches!(
                    err,
                    LowerError::Unsupported {
                        feature: "runtime-call-format",
                        ..
                    }
                ) {
                    refuse("runtime-call-convert", &self.name)
                } else {
                    err
                }
            })
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_text_to_scalar_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let text_ptr = self.lower_text_arg(arg, cursor, completed)?;
        let out_slot = self.alloc_layout_slot(8, 8);
        let out_addr = self.emit_stack_addr(&mut cursor.insts, out_slot);
        let ok = if dst_info.ty.is_float() {
            let imp = self.imports.text_parse_f64_status();
            self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, out_addr], Ty::I8)
        } else if dst_info.is_unsigned() || dst_info.is_raw_bits() {
            let radix = self.emit_const(&mut cursor.insts, Constant::I32(10));
            let imp = self.imports.text_parse_u64_status();
            self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, radix, out_addr], Ty::I8)
        } else {
            let radix = self.emit_const(&mut cursor.insts, Constant::I32(10));
            let imp = self.imports.text_parse_i64_status();
            self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, radix, out_addr], Ty::I8)
        };
        let raw_ty = if dst_info.ty.is_float() {
            Ty::F64
        } else {
            Ty::I64
        };
        let parsed_info = if dst_info.ty.is_float() {
            f64_info()
        } else if dst_info.is_unsigned() || dst_info.is_raw_bits() {
            ScalarInfo {
                ty: Ty::I64,
                policy: ScalarPolicy::TrappingUnsigned,
                bit_width: 64,
            }
        } else {
            i64_info()
        };
        let ok_bb = self.alloc_block();
        let range_bb = self.alloc_block();
        let parse_fail_bb = self.alloc_block();
        let range_fail_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: range_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = cur.block_vals.clone();
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond: ok,
                then_bb: range_bb,
                then_args: vec![],
                else_bb: parse_fail_bb,
                else_args: vec![],
            },
        });
        let parsed = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(parsed, raw_ty)],
            op: Op::Load {
                addr: out_addr,
                offset: 0,
                ty: raw_ty,
                flags: MemFlags::natural(),
            },
        });
        let has_recovery = conv.recovery.is_some() || conv.recovery_block.is_some();
        let target_ty = conv.target_ty.semantic_id();
        let rounded_float = if dst_info.ty.is_float() {
            let dst_fmt = crate::numerics::any_float_format(self.types, target_ty);
            let is_non_native = dst_fmt.is_some_and(|f| {
                f != radix_types::FloatFormat::F32 && f != radix_types::FloatFormat::F64
            });
            let f64_val = if is_non_native {
                let fmt = dst_fmt.unwrap_or(radix_types::FloatFormat::F64);
                let pf = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(crate::numerics::pack_float_format(fmt)),
                );
                let policy = crate::numerics::float_policy_of_type(self.types, target_ty);
                let imp = if matches!(policy, Some(radix_types::FloatPolicy::Saturating)) {
                    self.imports.param_float_saturating_round()
                } else {
                    self.imports.param_float_round()
                };
                self.call_rt_import_val(&mut cursor.insts, imp, &[parsed, pf], Ty::F64)
            } else if dst_info.ty == Ty::F32 {
                let narrowed =
                    self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, parsed, Ty::F32);
                self.emit_convert(
                    &mut cursor.insts,
                    ConvertOp::FloatPromote,
                    narrowed,
                    Ty::F64,
                )
            } else {
                parsed
            };
            Some(f64_val)
        } else {
            None
        };
        // Check target integer (or recovery float policy/range) bounds inside `range_bb` before
        // entering `ok_bb` so out-of-range parses take the recovery edge instead of trapping.
        let in_range = if let Some(f64_val) = rounded_float {
            if has_recovery
                && let Some(failed) =
                    self.float_policy_or_range_failure(&mut cursor.insts, f64_val, target_ty)
            {
                let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, failed, one)
            } else {
                self.emit_const(&mut cursor.insts, Constant::I8(1))
            }
        } else if dst_info.bit_width < 64
            && let Some((lo, hi)) = dst_info.int_range()
        {
            if parsed_info.is_unsigned() {
                let hi_c =
                    self.emit_const(&mut cursor.insts, crate::emit::encode_constant(Ty::I64, hi));
                self.emit_cmp(&mut cursor.insts, CmpOp::ULe, parsed, hi_c)
            } else {
                let lo_c =
                    self.emit_const(&mut cursor.insts, crate::emit::encode_constant(Ty::I64, lo));
                let hi_c =
                    self.emit_const(&mut cursor.insts, crate::emit::encode_constant(Ty::I64, hi));
                let ge_lo = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, parsed, lo_c);
                let le_hi = self.emit_cmp(&mut cursor.insts, CmpOp::SLe, parsed, hi_c);
                self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, ge_lo, le_hi)
            }
        } else {
            self.emit_const(&mut cursor.insts, Constant::I8(1))
        };
        let range_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: ok_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: cur.block_vals.clone(),
            },
        );
        completed.push(Block {
            id: range_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: range_done.cur_bb_params,
            insts: range_done.insts,
            term: Term::Branch {
                cond: in_range,
                then_bb: ok_bb,
                then_args: vec![],
                else_bb: range_fail_bb,
                else_args: vec![],
            },
        });
        let val = if let Some(f64_val) = rounded_float {
            let checked = if has_recovery {
                self.emit_float_policy_clamp(&mut cursor.insts, f64_val, target_ty)
            } else {
                self.apply_float_policy_or_range(
                    cursor,
                    completed,
                    f64_val,
                    f64_info(),
                    f64_val,
                    f64_info(),
                    target_ty,
                    conv,
                )?
            };
            if dst_info.ty == Ty::F32 {
                self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, checked, Ty::F32)
            } else {
                checked
            }
        } else {
            let narrowed = if dst_info.ty == Ty::I64 {
                parsed
            } else {
                self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, parsed, dst_info.ty)
            };
            self.canonicalize(&mut cursor.insts, narrowed, dst_info)
        };
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(val, dst_info),
            cursor,
            completed,
        )?;
        let ok_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: parse_fail_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: cur.block_vals.clone(),
            },
        );
        completed.push(Block {
            id: ok_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: ok_done.cur_bb_params,
            insts: ok_done.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });
        let parse_fail_term = if has_recovery {
            self.emit_text_parse_recovery(destination, conv, dst_info, done_bb, cursor, completed)?
        } else {
            let status_imp = self.imports.parse_status();
            let status = self.call_rt_import_val(&mut cursor.insts, status_imp, &[], Ty::I32);
            let always = self.emit_const(&mut cursor.insts, Constant::I8(1));
            self.emit_conversion_status_trap_branch(cursor, completed, always, status);
            Term::Jump {
                target: done_bb,
                args: vec![],
            }
        };
        let parse_fail_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: range_fail_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: cur.block_vals.clone(),
            },
        );
        completed.push(Block {
            id: parse_fail_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: parse_fail_done.cur_bb_params,
            insts: parse_fail_done.insts,
            term: parse_fail_term,
        });
        let range_fail_term = if has_recovery {
            self.emit_text_parse_recovery(destination, conv, dst_info, done_bb, cursor, completed)?
        } else {
            let status = self.emit_const(&mut cursor.insts, Constant::I32(2));
            let always = self.emit_const(&mut cursor.insts, Constant::I8(1));
            self.emit_conversion_status_trap_branch(cursor, completed, always, status);
            Term::Jump {
                target: done_bb,
                args: vec![],
            }
        };
        let range_fail_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: done_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: cur.block_vals,
            },
        );
        completed.push(Block {
            id: range_fail_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: range_fail_done.cur_bb_params,
            insts: range_fail_done.insts,
            term: range_fail_term,
        });
        Ok(true)
    }

    fn emit_text_parse_recovery(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        dst_info: ScalarInfo,
        done_bb: radix_lir::BlockId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Term, LowerError> {
        if let Some(rec_bb) = conv.recovery_block {
            Ok(Term::Jump {
                target: self.resolve_block(rec_bb)?,
                args: vec![],
            })
        } else if let Some(rec_op) = &conv.recovery {
            let fb = self.lower_typed_operand(
                rec_op,
                cursor,
                completed,
                Some(&ValueRepr::Scalar(dst_info)),
            )?;
            self.write_opt_dest(destination, fb, cursor, completed)?;
            Ok(Term::Jump {
                target: done_bb,
                args: vec![],
            })
        } else {
            Ok(Term::Trap {
                kind: TrapKind::ConversionFailed,
                site: 0,
            })
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_scalar_convert_with_recovery(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_info: ScalarInfo,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let (src, _) = self.lower_scalar_operand(arg, cursor, completed, Some(src_info))?;
        // For same-width or widening lossless conversions, recovery is unreachable.
        let mut oob_opt = None;
        if !src_info.ty.is_float()
            && !dst_info.ty.is_float()
            && let Some((lo, hi)) = dst_info.int_range()
        {
            if src_info.is_signed_int() && dst_info.is_unsigned() {
                let zero = self.emit_const(&mut cursor.insts, crate::zero_constant(src_info.ty));
                let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, src, zero);
                let hi_c = self.emit_const(
                    &mut cursor.insts,
                    crate::emit::encode_constant(src_info.ty, hi),
                );
                let above = if src_info.bit_width > dst_info.bit_width {
                    self.emit_cmp(&mut cursor.insts, CmpOp::SGt, src, hi_c)
                } else {
                    self.emit_const(&mut cursor.insts, Constant::I8(0))
                };
                oob_opt = Some(self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, neg, above));
            } else if src_info.bit_width > dst_info.bit_width
                || (src_info.is_unsigned()
                    && dst_info.is_signed_int()
                    && src_info.bit_width >= dst_info.bit_width)
            {
                let hi_c = self.emit_const(
                    &mut cursor.insts,
                    crate::emit::encode_constant(src_info.ty, hi),
                );
                if src_info.is_unsigned() || src_info.is_raw_bits() {
                    oob_opt = Some(self.emit_cmp(&mut cursor.insts, CmpOp::UGt, src, hi_c));
                } else {
                    let lo_c = self.emit_const(
                        &mut cursor.insts,
                        crate::emit::encode_constant(src_info.ty, lo),
                    );
                    let below = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, src, lo_c);
                    let above = self.emit_cmp(&mut cursor.insts, CmpOp::SGt, src, hi_c);
                    oob_opt =
                        Some(self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, below, above));
                }
            }
        }
        let Some(oob) = oob_opt else {
            let val = if !src_info.ty.is_float() && !dst_info.ty.is_float() {
                self.finish_scalar_to_dst(cursor, completed, src, src_info, dst_info)
            } else if src_info.ty == Ty::F32 && dst_info.ty == Ty::F64 {
                self.emit_convert(&mut cursor.insts, ConvertOp::FloatPromote, src, Ty::F64)
            } else if src_info.ty == Ty::F64 && dst_info.ty == Ty::F32 {
                self.emit_convert(&mut cursor.insts, ConvertOp::FloatDemote, src, Ty::F32)
            } else {
                src
            };
            self.write_opt_dest(
                destination,
                LoweredValue::Scalar(val, dst_info),
                cursor,
                completed,
            )?;
            return Ok(true);
        };
        let ok_bb = self.alloc_block();
        let fail_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let cur = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: ok_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        let saved_vals = cur.block_vals;
        cursor.block_vals = saved_vals.clone();
        completed.push(Block {
            id: cur.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur.cur_bb_params,
            insts: cur.insts,
            term: Term::Branch {
                cond: oob,
                then_bb: fail_bb,
                then_args: vec![],
                else_bb: ok_bb,
                else_args: vec![],
            },
        });
        let val = self.fit_extend(&mut cursor.insts, src, src_info, dst_info.ty);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(val, dst_info),
            cursor,
            completed,
        )?;
        let ok_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: fail_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals.clone(),
            },
        );
        completed.push(Block {
            id: ok_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: ok_done.cur_bb_params,
            insts: ok_done.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });
        let fail_term = if let Some(rec_bb) = conv.recovery_block {
            Term::Jump {
                target: self.resolve_block(rec_bb)?,
                args: vec![],
            }
        } else if let Some(rec_op) = &conv.recovery {
            let fb = self.lower_typed_operand(
                rec_op,
                cursor,
                completed,
                Some(&ValueRepr::Scalar(dst_info)),
            )?;
            self.write_opt_dest(destination, fb, cursor, completed)?;
            Term::Jump {
                target: done_bb,
                args: vec![],
            }
        } else {
            Term::Jump {
                target: done_bb,
                args: vec![],
            }
        };
        let fail_done = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: done_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: saved_vals,
            },
        );
        completed.push(Block {
            id: fail_done.cur_bb_id,
            hint: BlockHint::Normal,
            params: fail_done.cur_bb_params,
            insts: fail_done.insts,
            term: fail_term,
        });
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_shaped_convert(
        &mut self,
        destination: &Option<MirPlace>,
        _conv: &MirConversion,
        arg: &MirOperand,
        src_repr: &ValueRepr,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let (ValueRepr::RuntimeArray(src_info), ValueRepr::RuntimeArray(dst_info)) =
            (src_repr, dst_repr)
        else {
            return Ok(false);
        };
        let LoweredValue::RuntimeArray { handle: src_handle } =
            self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
        else {
            return Err(refuse("runtime-call-convert", &self.name));
        };
        let out_init = self.emit_array_new(&mut cursor.insts, dst_info.value_kind);
        let len_imp = self.imports.array_length();
        let len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[src_handle], Ty::I64);
        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        self.store_i64(&mut cursor.insts, idx_addr, zero);
        let h_slot = self.alloc_layout_slot(8, 8);
        let h_addr = self.emit_stack_addr(&mut cursor.insts, h_slot);
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: h_addr,
                offset: 0,
                val: out_init,
                flags: MemFlags::natural(),
            },
        });
        let src_elem = (*src_info.elem).clone();
        let dst_elem = (*dst_info.elem).clone();
        self.emit_spread_loop(
            cursor,
            completed,
            idx_addr,
            len,
            |this, cur_i, body_cursor, body_completed| {
                let raw = this.emit_array_get(&mut body_cursor.insts, src_handle, cur_i);
                let src_val = this.decode_array_elem_value(&mut body_cursor.insts, raw, &src_elem);
                let enc =
                    this.encode_array_elem_value(src_val, &dst_elem, body_cursor, body_completed)?;
                let cur_h = this.alloc_val();
                body_cursor.insts.push(Inst {
                    results: vec![(cur_h, Ty::Ptr)],
                    op: Op::Load {
                        addr: h_addr,
                        offset: 0,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                let next_h = this.emit_array_push(&mut body_cursor.insts, cur_h, enc);
                body_cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: h_addr,
                        offset: 0,
                        val: next_h,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(())
            },
        )?;
        let out_h = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(out_h, Ty::Ptr)],
            op: Op::Load {
                addr: h_addr,
                offset: 0,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        self.write_opt_dest(
            destination,
            LoweredValue::RuntimeArray { handle: out_h },
            cursor,
            completed,
        )?;
        Ok(true)
    }

    // -----------------------------------------------------------------------
    // `ReadAll`, `CharClassification`, `TextBytesView`, `Duplicate`,
    // `Pow`, `WordBit`, `ShapedCompare`
    // -----------------------------------------------------------------------

    pub(crate) fn lower_read_all(
        &mut self,
        destination: &Option<MirPlace>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let imp = self.imports.read_all();
        let text_ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[], Ty::Ptr);
        let Some(dst_place) = destination else {
            return Ok(());
        };
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        match dst {
            ResolvedPlace::Physical {
                addr: dst_addr,
                layout,
                ..
            } if matches!(layout.kind, AggregateLayoutKind::Option { .. }) => {
                let AggregateLayoutKind::Option {
                    payload,
                    payload_offset,
                    ..
                } = layout.kind
                else {
                    return Err(refuse("runtime-call-read", &self.name));
                };
                let null = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, text_ptr, null);
                let slot = self.alloc_layout_slot(8, 8);
                let slot_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                let bits =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, text_ptr, Ty::I64);
                self.store_i64(&mut cursor.insts, slot_addr, bits);
                self.write_opt_from_flag(
                    dst_addr,
                    layout.size,
                    present,
                    slot_addr,
                    &payload,
                    payload_offset,
                    cursor,
                    completed,
                )
            }
            other => self.write_resolved_place(
                other,
                LoweredValue::Handle {
                    ptr: text_ptr,
                    kind: HandleKind::Text,
                },
                cursor,
                completed,
            ),
        }
    }

    pub(crate) fn lower_char_classification(
        &mut self,
        destination: &Option<MirPlace>,
        kind: CharClassification,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(refuse("runtime-call-char", &self.name));
        };
        let text_ptr = self.lower_text_arg(arg, cursor, completed)?;
        let code = match kind {
            CharClassification::Digit => 0,
            CharClassification::Letter => 1,
            CharClassification::Space => 2,
            CharClassification::Upper => 3,
            CharClassification::Lower => 4,
            CharClassification::Control => 5,
            CharClassification::Ascii => 6,
        };
        let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
        let imp = self.imports.char_class();
        let res = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr, code_val], Ty::I8);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(res, bool_info()),
            cursor,
            completed,
        )
    }

    pub(crate) fn lower_text_bytes_view(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(refuse("runtime-call-text", &self.name));
        };
        let text_ptr = self.lower_text_arg(arg, cursor, completed)?;
        let imp = self.imports.text_bytes_list();
        let list = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::Ptr);
        self.write_opt_dest(
            destination,
            LoweredValue::RuntimeArray { handle: list },
            cursor,
            completed,
        )
    }

    pub(crate) fn lower_duplicate(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [arg] = args else {
            return Err(refuse("runtime-call-duplicate", &self.name));
        };
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        let cloned = match val {
            LoweredValue::Void | LoweredValue::Nil | LoweredValue::Scalar(_, _) => val,
            LoweredValue::Physical { addr, layout, .. } => {
                let snap = self.snapshot_physical(&mut cursor.insts, addr, &layout);
                LoweredValue::Physical {
                    addr: snap,
                    layout,
                    base_place: None,
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Text,
            } => {
                let imp = self.imports.text_duplicate();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Text,
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: kind @ (HandleKind::Map | HandleKind::Ledger),
            } => {
                let imp = self.imports.map_duplicate();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle { ptr: out, kind }
            }
            LoweredValue::Handle {
                ptr,
                kind: HandleKind::Set,
            } => {
                let imp = self.imports.set_duplicate();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Set,
                }
            }
            LoweredValue::Handle { ptr, kind } => LoweredValue::Handle { ptr, kind },
            LoweredValue::RuntimeArray { handle } => {
                let imp = self.imports.array_duplicate();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::Ptr);
                LoweredValue::RuntimeArray { handle: out }
            }
        };
        self.write_opt_dest(destination, cloned, cursor, completed)
    }

    pub(crate) fn lower_pow(
        &mut self,
        destination: &Option<MirPlace>,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [base_op, exp_op] = args else {
            return Err(refuse("runtime-call-pow", &self.name));
        };
        let (b, b_info) = self.lower_scalar_operand(base_op, cursor, completed, None)?;
        let (e, e_info) = self.lower_scalar_operand(exp_op, cursor, completed, None)?;
        let b64 = self.widen_scalar(&mut cursor.insts, b, b_info, Ty::F64);
        let e64 = self.widen_scalar(&mut cursor.insts, e, e_info, Ty::F64);
        let imp = self.imports.pow_f64();
        let out = self.call_rt_import_val(&mut cursor.insts, imp, &[b64, e64], Ty::F64);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(out, f64_info()),
            cursor,
            completed,
        )
    }

    pub(crate) fn lower_word_bit(
        &mut self,
        destination: &Option<MirPlace>,
        op: WordBitOp,
        return_ty: MirType,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(recv_op) = args.first() else {
            return Err(refuse("runtime-call-word-bit", &self.name));
        };
        let (raw, recv_info) = self.lower_scalar_operand(recv_op, cursor, completed, None)?;
        let width = recv_info.bit_width.clamp(1, 64);
        let x0 = self.fit_extend(&mut cursor.insts, raw, recv_info, Ty::I64);
        let mask = if width >= 64 {
            -1i64
        } else {
            ((1u64 << width) - 1) as i64
        };
        let x = if width < 64 {
            let m = self.emit_const(&mut cursor.insts, Constant::I64(mask));
            self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, x0, m)
        } else {
            x0
        };
        let dst_repr =
            classify_repr_with_channels(self.mir_ctx, return_ty, &self.name, self.channel_handles)?;
        let dst_info = match dst_repr {
            ValueRepr::Scalar(s) => s,
            _ => i64_info(),
        };
        let res64 = match op {
            WordBitOp::Rotl | WordBitOp::Rotr => {
                let Some(amt_op) = args.get(1) else {
                    return Err(refuse("runtime-call-word-bit", &self.name));
                };
                let (amt_raw, amt_info) =
                    self.lower_scalar_operand(amt_op, cursor, completed, None)?;
                let amt64 = self.fit_extend(&mut cursor.insts, amt_raw, amt_info, Ty::I64);
                if amt_info.is_signed_int() {
                    let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                    let neg = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, amt64, zero);
                    self.emit_trap_branch(cursor, completed, neg, TrapKind::ProgramLogic);
                }
                let w_val = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(width)));
                let r = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::URem,
                        lhs: amt64,
                        rhs: w_val,
                    },
                );
                let inv_r = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: w_val,
                        rhs: r,
                    },
                );
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let is_zero = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, r, zero);
                let (a, b) = if op == WordBitOp::Rotl {
                    (
                        self.emit_bit(&mut cursor.insts, BitOp::Shl, Ty::I64, x, r),
                        self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, x, inv_r),
                    )
                } else {
                    (
                        self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, x, r),
                        self.emit_bit(&mut cursor.insts, BitOp::Shl, Ty::I64, x, inv_r),
                    )
                };
                let comb = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I64, a, b);
                let masked = if width < 64 {
                    let m = self.emit_const(&mut cursor.insts, Constant::I64(mask));
                    self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, comb, m)
                } else {
                    comb
                };
                self.emit_select(&mut cursor.insts, Ty::I64, is_zero, x, masked)
            }
            WordBitOp::Ones => {
                // Parallel SWAR popcount64 in pure LIR.
                let m1 = self.emit_const(
                    &mut cursor.insts,
                    Constant::I64(0x5555_5555_5555_5555u64 as i64),
                );
                let m2 = self.emit_const(
                    &mut cursor.insts,
                    Constant::I64(0x3333_3333_3333_3333u64 as i64),
                );
                let m4 = self.emit_const(
                    &mut cursor.insts,
                    Constant::I64(0x0F0F_0F0F_0F0F_0F0Fu64 as i64),
                );
                let h01 = self.emit_const(
                    &mut cursor.insts,
                    Constant::I64(0x0101_0101_0101_0101u64 as i64),
                );
                let c1 = self.emit_const(&mut cursor.insts, Constant::I64(1));
                let c2 = self.emit_const(&mut cursor.insts, Constant::I64(2));
                let c4 = self.emit_const(&mut cursor.insts, Constant::I64(4));
                let c56 = self.emit_const(&mut cursor.insts, Constant::I64(56));
                let s1 = self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, x, c1);
                let a1 = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, s1, m1);
                let v1 = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Sub,
                        lhs: x,
                        rhs: a1,
                    },
                );
                let lo2 = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, v1, m2);
                let hi2 = self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, v1, c2);
                let hi2m = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, hi2, m2);
                let v2 = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: lo2,
                        rhs: hi2m,
                    },
                );
                let s4 = self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, v2, c4);
                let sum4 = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: v2,
                        rhs: s4,
                    },
                );
                let v4 = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, sum4, m4);
                let prod = self.emit_tagged(
                    &mut cursor.insts,
                    Ty::I64,
                    Op::IntBin {
                        op: IntBinOp::Mul,
                        lhs: v4,
                        rhs: h01,
                    },
                );
                self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, prod, c56)
            }
            WordBitOp::Clz | WordBitOp::Ctz => {
                // Count leading/trailing zeros using a small loop in schema-1 LIR.
                let cnt_slot = self.alloc_layout_slot(8, 8);
                let cnt_addr = self.emit_stack_addr(&mut cursor.insts, cnt_slot);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                self.store_i64(&mut cursor.insts, cnt_addr, zero);
                let cur_slot = self.alloc_layout_slot(8, 8);
                let cur_addr = self.emit_stack_addr(&mut cursor.insts, cur_slot);
                self.store_i64(&mut cursor.insts, cur_addr, x);
                let head_bb = self.alloc_block();
                let body_bb = self.alloc_block();
                let done_bb = self.alloc_block();
                let entry = std::mem::replace(
                    cursor,
                    BlockCursor {
                        cur_bb_id: head_bb,
                        cur_bb_params: vec![],
                        insts: Vec::new(),
                        block_vals: Default::default(),
                    },
                );
                cursor.block_vals = entry.block_vals;
                completed.push(Block {
                    id: entry.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: entry.cur_bb_params,
                    insts: entry.insts,
                    term: Term::Jump {
                        target: head_bb,
                        args: vec![],
                    },
                });
                let cnt = self.load_i64(&mut cursor.insts, cnt_addr);
                let w_val = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(width)));
                let more = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, cnt, w_val);
                let cur_v = self.load_i64(&mut cursor.insts, cur_addr);
                let bit_val = if op == WordBitOp::Clz {
                    let sh =
                        self.emit_const(&mut cursor.insts, Constant::I64(i64::from(width - 1)));
                    let top = self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, cur_v, sh);
                    let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                    self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, top, one)
                } else {
                    let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                    self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, cur_v, one)
                };
                let is_zero_bit = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, bit_val, zero);
                let cont = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, more, is_zero_bit);
                let head_done = std::mem::replace(
                    cursor,
                    BlockCursor {
                        cur_bb_id: body_bb,
                        cur_bb_params: vec![],
                        insts: Vec::new(),
                        block_vals: Default::default(),
                    },
                );
                cursor.block_vals = head_done.block_vals;
                completed.push(Block {
                    id: head_done.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: head_done.cur_bb_params,
                    insts: head_done.insts,
                    term: Term::Branch {
                        cond: cont,
                        then_bb: body_bb,
                        then_args: vec![],
                        else_bb: done_bb,
                        else_args: vec![],
                    },
                });
                let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                let cur_b = self.load_i64(&mut cursor.insts, cur_addr);
                let shifted = if op == WordBitOp::Clz {
                    self.emit_bit(&mut cursor.insts, BitOp::Shl, Ty::I64, cur_b, one)
                } else {
                    self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, cur_b, one)
                };
                self.store_i64(&mut cursor.insts, cur_addr, shifted);
                let cur_cnt = self.load_i64(&mut cursor.insts, cnt_addr);
                let next_cnt = self.emit_i64_add(&mut cursor.insts, cur_cnt, 1);
                self.store_i64(&mut cursor.insts, cnt_addr, next_cnt);
                let body_done = std::mem::replace(
                    cursor,
                    BlockCursor {
                        cur_bb_id: done_bb,
                        cur_bb_params: vec![],
                        insts: Vec::new(),
                        block_vals: Default::default(),
                    },
                );
                cursor.block_vals = body_done.block_vals;
                completed.push(Block {
                    id: body_done.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: body_done.cur_bb_params,
                    insts: body_done.insts,
                    term: Term::Jump {
                        target: head_bb,
                        args: vec![],
                    },
                });
                self.load_i64(&mut cursor.insts, cnt_addr)
            }
            WordBitOp::Bswap => {
                let bytes = (width / 8).max(1);
                let acc_slot = self.alloc_layout_slot(8, 8);
                let acc_addr = self.emit_stack_addr(&mut cursor.insts, acc_slot);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                self.store_i64(&mut cursor.insts, acc_addr, zero);
                let ff = self.emit_const(&mut cursor.insts, Constant::I64(0xFF));
                for i in 0..bytes {
                    let src_sh =
                        self.emit_const(&mut cursor.insts, Constant::I64(i64::from(i * 8)));
                    let dst_sh = self.emit_const(
                        &mut cursor.insts,
                        Constant::I64(i64::from((bytes - 1 - i) * 8)),
                    );
                    let s = self.emit_bit(&mut cursor.insts, BitOp::LShr, Ty::I64, x, src_sh);
                    let b = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I64, s, ff);
                    let placed = self.emit_bit(&mut cursor.insts, BitOp::Shl, Ty::I64, b, dst_sh);
                    let cur = self.load_i64(&mut cursor.insts, acc_addr);
                    let next = self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I64, cur, placed);
                    self.store_i64(&mut cursor.insts, acc_addr, next);
                }
                self.load_i64(&mut cursor.insts, acc_addr)
            }
            WordBitOp::Reverse => {
                let acc_slot = self.alloc_layout_slot(8, 8);
                let acc_addr = self.emit_stack_addr(&mut cursor.insts, acc_slot);
                let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
                self.store_i64(&mut cursor.insts, acc_addr, zero);
                let idx_slot = self.alloc_layout_slot(8, 8);
                let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
                self.store_i64(&mut cursor.insts, idx_addr, zero);
                let w_val = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(width)));
                let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                self.emit_spread_loop(
                    cursor,
                    completed,
                    idx_addr,
                    w_val,
                    |this, cur_i, body_cursor, _| {
                        let s =
                            this.emit_bit(&mut body_cursor.insts, BitOp::LShr, Ty::I64, x, cur_i);
                        let b = this.emit_bit(&mut body_cursor.insts, BitOp::And, Ty::I64, s, one);
                        let acc = this.load_i64(&mut body_cursor.insts, acc_addr);
                        let sh =
                            this.emit_bit(&mut body_cursor.insts, BitOp::Shl, Ty::I64, acc, one);
                        let next = this.emit_bit(&mut body_cursor.insts, BitOp::Or, Ty::I64, sh, b);
                        this.store_i64(&mut body_cursor.insts, acc_addr, next);
                        Ok(())
                    },
                )?;
                self.load_i64(&mut cursor.insts, acc_addr)
            }
        };
        let out_val = self.finish_scalar_to_dst(cursor, completed, res64, i64_info(), dst_info);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(out_val, dst_info),
            cursor,
            completed,
        )
    }

    pub(crate) fn lower_shaped_compare(
        &mut self,
        destination: &Option<MirPlace>,
        cmp: &MirShapedCompare,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [lhs_op, rhs_op] = args else {
            return Err(refuse("runtime-call-shaped", &self.name));
        };
        if let Some(ValueRepr::RuntimeArray(info)) =
            self.peek_operand_repr(lhs_op, &cursor.block_vals)
            && Self::is_opaque_ptr_elem(&info.elem)
        {
            return Err(refuse("runtime-call-shaped", &self.name));
        }
        if let Some(ValueRepr::RuntimeArray(info)) =
            self.peek_operand_repr(rhs_op, &cursor.block_vals)
            && Self::is_opaque_ptr_elem(&info.elem)
        {
            return Err(refuse("runtime-call-shaped", &self.name));
        }
        let lhs = self.lower_typed_operand(lhs_op, cursor, completed, None)?;
        let rhs = self.lower_typed_operand(rhs_op, cursor, completed, None)?;
        let (LoweredValue::RuntimeArray { handle: lh }, LoweredValue::RuntimeArray { handle: rh }) =
            (lhs, rhs)
        else {
            return Err(refuse("runtime-call-shaped", &self.name));
        };
        let imp = self.imports.array_compare();
        let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lh, rh], Ty::I64);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let pred = match cmp.op {
            radix_types::shaped_compare::ShapedCompareOp::Below => CmpOp::SLt,
            radix_types::shaped_compare::ShapedCompareOp::BelowEq => CmpOp::SLe,
            radix_types::shaped_compare::ShapedCompareOp::Above => CmpOp::SGt,
            radix_types::shaped_compare::ShapedCompareOp::AboveEq => CmpOp::SGe,
        };
        let res = self.emit_cmp(&mut cursor.insts, pred, ord, zero);
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(res, bool_info()),
            cursor,
            completed,
        )
    }
}

#[cfg(test)]
#[path = "collections_test.rs"]
mod tests;
