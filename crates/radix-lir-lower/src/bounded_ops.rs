//! `BoundedArray` collection operations (`Append`, `Contains`, `Sort`, `DropFirst`),
//! scalar `Compare` (including IEEE 754 `totalOrder`), and IEEE 754-2019 float
//! `Minimum`/`Maximum`.

use crate::aggregate::LoweredValue;
use crate::collections::{bool_info, i64_info};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, RT_ARRAY_RANGE_DROP_FIRST, ValueRepr,
    classify_repr_with_channels,
};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, refuse};
use radix_abi::TRAP_KIND_PROGRAM_LOGIC;
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, IntBinOp, MemFlags, Op, Term,
    TrapKind, Ty, ValId,
};
use radix_mir::{MirBinOp, MirCollectionOp, MirOperand, MirPlace, MirType};
use radix_runtime_contract::trap::text::BOUNDED_COLLECTION_PUSH_AT_CAPACITY;

fn is_unit_enum(layout: &PhysicalLayout) -> bool {
    matches!(
        &layout.kind,
        AggregateLayoutKind::Enum { variants, .. }
            if variants.iter().all(|v| v.fields.is_empty())
    )
}

impl FnLowerer<'_> {
    pub(crate) fn emit_array_slot_addr(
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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_bounded_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        addr: ValId,
        layout: &PhysicalLayout,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let AggregateLayoutKind::BoundedArray {
            capacity,
            elem,
            elem_stride,
            data_offset,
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
            MirCollectionOp::Append => self.lower_bounded_append(
                destination,
                addr,
                *capacity,
                elem,
                *elem_stride,
                *data_offset,
                args,
                cursor,
                completed,
            ),
            MirCollectionOp::Contains => self.lower_bounded_contains(
                destination,
                addr,
                elem,
                *elem_stride,
                *data_offset,
                args,
                cursor,
                completed,
            ),
            MirCollectionOp::Sort
            | MirCollectionOp::DropFirst
            | MirCollectionOp::Slice
            | MirCollectionOp::Take
            | MirCollectionOp::TakeLast => self.lower_bounded_via_runtime_array(
                destination,
                op,
                addr,
                elem,
                *elem_stride,
                *data_offset,
                args,
                return_ty,
                cursor,
                completed,
            ),
            _ => Err(refuse("runtime-call-collection", &self.name)),
        }
    }

    /// Emit `Append` on an inline `BoundedArray`, trapping with
    /// `BOUNDED_COLLECTION_PUSH_AT_CAPACITY` when already full.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_bounded_append(
        &mut self,
        destination: &Option<MirPlace>,
        addr: ValId,
        capacity: u32,
        elem: &ValueRepr,
        elem_stride: u32,
        data_offset: u32,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [_, item_op] = args else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let len = self.load_i64(&mut cursor.insts, addr);
        let cap = self.emit_const(
            &mut cursor.insts,
            Constant::I64(i64::try_from(capacity).unwrap_or(i64::MAX)),
        );
        let full = self.emit_cmp(&mut cursor.insts, CmpOp::UGe, len, cap);
        self.emit_message_trap_branch(
            cursor,
            completed,
            full,
            BOUNDED_COLLECTION_PUSH_AT_CAPACITY,
            TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::ProgramLogic,
        );

        let item = self.lower_typed_operand(item_op, cursor, completed, Some(elem))?;
        let stride_v = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(elem_stride)));
        let doff_v = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(data_offset)));
        let elem_addr = self.emit_array_slot_addr(&mut cursor.insts, addr, len, stride_v, doff_v);
        self.store_into_offset(elem_addr, 0, elem, item, cursor, completed)?;

        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let next_len = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: len,
                rhs: one,
            },
        );
        self.store_i64(&mut cursor.insts, addr, next_len);
        self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
    }

    /// Emit `Contains` on an inline `BoundedArray` with early-exit loop over `0..len`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_bounded_contains(
        &mut self,
        destination: &Option<MirPlace>,
        addr: ValId,
        elem: &ValueRepr,
        elem_stride: u32,
        data_offset: u32,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [_, needle_op] = args else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let supported = matches!(
            elem,
            ValueRepr::Scalar(_) | ValueRepr::Handle(HandleKind::Text | HandleKind::Ascii)
        ) || matches!(elem, ValueRepr::Physical(l) if is_unit_enum(l));
        if !supported {
            return Err(refuse("runtime-call-collection", &self.name));
        }

        let needle = self.lower_typed_operand(needle_op, cursor, completed, Some(elem))?;
        let len = self.load_i64(&mut cursor.insts, addr);

        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        self.store_i64(&mut cursor.insts, idx_addr, zero);

        let found_slot = self.alloc_layout_slot(1, 1);
        let found_addr = self.emit_stack_addr(&mut cursor.insts, found_slot);
        let false_v = self.emit_const(&mut cursor.insts, Constant::I8(0));
        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: found_addr,
                offset: 0,
                val: false_v,
                flags: MemFlags::natural(),
            },
        });

        let head_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let exit_bb = self.alloc_block();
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

        let cur_i = self.load_i64(&mut cursor.insts, idx_addr);
        let in_bounds = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, cur_i, len);
        let cur_found = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(cur_found, Ty::I8)],
            op: Op::Load {
                addr: found_addr,
                offset: 0,
                ty: Ty::I8,
                flags: MemFlags::natural(),
            },
        });
        let not_found = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, cur_found, false_v);
        let cont = self.emit_bit(&mut cursor.insts, BitOp::And, Ty::I8, in_bounds, not_found);
        let head = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: body_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = head.block_vals;
        completed.push(Block {
            id: head.cur_bb_id,
            hint: BlockHint::Normal,
            params: head.cur_bb_params,
            insts: head.insts,
            term: Term::Branch {
                cond: cont,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: exit_bb,
                else_args: vec![],
            },
        });

        let body_i = self.load_i64(&mut cursor.insts, idx_addr);
        let stride_v = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(elem_stride)));
        let doff_v = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(data_offset)));
        let elem_addr =
            self.emit_array_slot_addr(&mut cursor.insts, addr, body_i, stride_v, doff_v);
        let elem_val = self.load_from_addr(&mut cursor.insts, elem_addr, elem);
        let eq = match (elem_val, &needle) {
            (LoweredValue::Scalar(a, ai), LoweredValue::Scalar(b, bi)) => {
                self.lower_cmp(MirBinOp::Eq, a, *b, ai, *bi, &mut cursor.insts)?
            }
            (
                LoweredValue::Handle {
                    ptr: a,
                    kind: HandleKind::Text,
                },
                LoweredValue::Handle {
                    ptr: b,
                    kind: HandleKind::Text,
                },
            ) => {
                let imp = self.imports.text_eq();
                self.call_rt_import_val(&mut cursor.insts, imp, &[a, *b], Ty::I8)
            }
            (
                LoweredValue::Handle {
                    ptr: a,
                    kind: HandleKind::Ascii,
                },
                LoweredValue::Handle {
                    ptr: b,
                    kind: HandleKind::Ascii,
                },
            ) => {
                let imp = self.imports.ascii_eq();
                self.call_rt_import_val(&mut cursor.insts, imp, &[a, *b], Ty::I8)
            }
            (
                LoweredValue::Handle {
                    ptr: a,
                    kind: HandleKind::Text,
                },
                LoweredValue::Handle {
                    ptr: b,
                    kind: HandleKind::Ascii,
                },
            ) => {
                let conv = self.imports.text_from_ascii();
                let bt = self.call_rt_import_val(&mut cursor.insts, conv, &[*b], Ty::Ptr);
                let imp = self.imports.text_eq();
                self.call_rt_import_val(&mut cursor.insts, imp, &[a, bt], Ty::I8)
            }
            (
                LoweredValue::Handle {
                    ptr: a,
                    kind: HandleKind::Ascii,
                },
                LoweredValue::Handle {
                    ptr: b,
                    kind: HandleKind::Text,
                },
            ) => {
                let conv = self.imports.text_from_ascii();
                let at = self.call_rt_import_val(&mut cursor.insts, conv, &[a], Ty::Ptr);
                let imp = self.imports.text_eq();
                self.call_rt_import_val(&mut cursor.insts, imp, &[at, *b], Ty::I8)
            }
            (
                LoweredValue::Physical { addr: a_addr, .. },
                LoweredValue::Physical { addr: b_addr, .. },
            ) => {
                let ta = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(ta, Ty::I32)],
                    op: Op::Load {
                        addr: a_addr,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                });
                let tb = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(tb, Ty::I32)],
                    op: Op::Load {
                        addr: *b_addr,
                        offset: 0,
                        ty: Ty::I32,
                        flags: MemFlags::natural(),
                    },
                });
                self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ta, tb)
            }
            _ => return Err(refuse("runtime-call-collection", &self.name)),
        };

        cursor.insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: found_addr,
                offset: 0,
                val: eq,
                flags: MemFlags::natural(),
            },
        });
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let next_i = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Add,
                lhs: body_i,
                rhs: one,
            },
        );
        self.store_i64(&mut cursor.insts, idx_addr, next_i);
        let body = std::mem::replace(
            cursor,
            BlockCursor {
                cur_bb_id: exit_bb,
                cur_bb_params: vec![],
                insts: Vec::new(),
                block_vals: Default::default(),
            },
        );
        cursor.block_vals = body.block_vals;
        completed.push(Block {
            id: body.cur_bb_id,
            hint: BlockHint::Normal,
            params: body.cur_bb_params,
            insts: body.insts,
            term: Term::Jump {
                target: head_bb,
                args: vec![],
            },
        });

        let result = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(result, Ty::I8)],
            op: Op::Load {
                addr: found_addr,
                offset: 0,
                ty: Ty::I8,
                flags: MemFlags::natural(),
            },
        });
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(result, bool_info()),
            cursor,
            completed,
        )
    }

    /// Lower `Sort` or `DropFirst` on a `BoundedArray` by materializing a temporary
    /// `RuntimeArray`, invoking the runtime helper, and storing into either a `RuntimeArray`
    /// or `BoundedArray` destination.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_bounded_via_runtime_array(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        addr: ValId,
        elem: &ValueRepr,
        elem_stride: u32,
        data_offset: u32,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let len = self.load_i64(&mut cursor.insts, addr);
        let kind = i32::try_from(crate::ad_routes::container_abi_value_kind(elem)).unwrap_or(0);
        let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(kind));
        let new_imp = self.imports.array_new();
        let tmp = self.call_rt_import_val(&mut cursor.insts, new_imp, &[kind_val], Ty::Ptr);

        let idx_slot = self.alloc_layout_slot(8, 8);
        let idx_addr = self.emit_stack_addr(&mut cursor.insts, idx_slot);
        let zero = self.emit_const(&mut cursor.insts, Constant::I64(0));
        self.store_i64(&mut cursor.insts, idx_addr, zero);

        self.emit_spread_loop(cursor, completed, idx_addr, len, |this, idx, bc, comp| {
            let sv = this.emit_const(&mut bc.insts, Constant::I64(i64::from(elem_stride)));
            let dv = this.emit_const(&mut bc.insts, Constant::I64(i64::from(data_offset)));
            let eaddr = this.emit_array_slot_addr(&mut bc.insts, addr, idx, sv, dv);
            let val = this.load_from_addr(&mut bc.insts, eaddr, elem);
            let enc = this.encode_array_elem_value(val, elem, bc, comp)?;
            let push_imp = this.imports.array_push();
            let _next = this.call_rt_import_val(&mut bc.insts, push_imp, &[tmp, enc], Ty::Ptr);
            Ok(())
        })?;

        let out_arr = match op {
            MirCollectionOp::Sort => {
                let imp = self.imports.array_sort();
                self.call_rt_import_val(&mut cursor.insts, imp, &[tmp], Ty::Ptr)
            }
            MirCollectionOp::DropFirst | MirCollectionOp::Take | MirCollectionOp::TakeLast => {
                let [_, count_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let count = self.lower_i64_arg(count_op, cursor, completed)?;
                let mode_code = match op {
                    MirCollectionOp::Take => crate::layout::RT_ARRAY_RANGE_TAKE,
                    MirCollectionOp::TakeLast => crate::layout::RT_ARRAY_RANGE_TAKE_LAST,
                    _ => RT_ARRAY_RANGE_DROP_FIRST,
                };
                let mode = self.emit_const(&mut cursor.insts, Constant::I32(mode_code as i32));
                let imp = self.imports.array_range();
                self.call_rt_import_val(&mut cursor.insts, imp, &[tmp, mode, count, zero], Ty::Ptr)
            }
            MirCollectionOp::Slice => {
                let [_, start_op, end_op] = args else {
                    return Err(refuse("runtime-call-collection", &self.name));
                };
                let start = self.lower_i64_arg(start_op, cursor, completed)?;
                let end = self.lower_i64_arg(end_op, cursor, completed)?;
                let mode = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(crate::layout::RT_ARRAY_RANGE_SLICE as i32),
                );
                let imp = self.imports.array_range();
                self.call_rt_import_val(&mut cursor.insts, imp, &[tmp, mode, start, end], Ty::Ptr)
            }
            _ => return Err(refuse("runtime-call-collection", &self.name)),
        };

        let dst_repr =
            classify_repr_with_channels(self.mir_ctx, return_ty, &self.name, self.channel_handles)?;
        if let ValueRepr::Physical(dst_layout) = &dst_repr
            && let AggregateLayoutKind::BoundedArray {
                capacity,
                elem: dst_elem,
                elem_stride: dst_stride,
                data_offset: dst_off,
            } = &dst_layout.kind
        {
            let out_len_imp = self.imports.array_length();
            let out_len =
                self.call_rt_import_val(&mut cursor.insts, out_len_imp, &[out_arr], Ty::I64);
            let cap_val = self.emit_const(
                &mut cursor.insts,
                Constant::I64(i64::try_from(*capacity).unwrap_or(i64::MAX)),
            );
            let over = self.emit_cmp(&mut cursor.insts, CmpOp::UGt, out_len, cap_val);
            self.emit_trap_branch(cursor, completed, over, TrapKind::IndexOutOfBounds);

            let slot = self.alloc_layout_slot(dst_layout.size, dst_layout.align);
            let dst_addr = self.emit_stack_addr(&mut cursor.insts, slot);
            self.store_i64(&mut cursor.insts, dst_addr, out_len);
            let cidx_slot = self.alloc_layout_slot(8, 8);
            let cidx_addr = self.emit_stack_addr(&mut cursor.insts, cidx_slot);
            self.store_i64(&mut cursor.insts, cidx_addr, zero);
            self.emit_spread_loop(
                cursor,
                completed,
                cidx_addr,
                out_len,
                |this, idx, bc, comp| {
                    let get_imp = this.imports.array_get();
                    let raw =
                        this.call_rt_import_val(&mut bc.insts, get_imp, &[out_arr, idx], Ty::I64);
                    let val = this.decode_array_elem_value(&mut bc.insts, raw, dst_elem);
                    let sv = this.emit_const(&mut bc.insts, Constant::I64(i64::from(*dst_stride)));
                    let dv = this.emit_const(&mut bc.insts, Constant::I64(i64::from(*dst_off)));
                    let eaddr = this.emit_array_slot_addr(&mut bc.insts, dst_addr, idx, sv, dv);
                    this.store_into_offset(eaddr, 0, dst_elem, val, bc, comp)
                },
            )?;
            return self.write_opt_dest(
                destination,
                LoweredValue::Physical {
                    addr: dst_addr,
                    layout: dst_layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                },
                cursor,
                completed,
            );
        }

        self.write_opt_dest(
            destination,
            LoweredValue::RuntimeArray { handle: out_arr },
            cursor,
            completed,
        )
    }

    /// Lower scalar `MirCollectionOp::Compare`, using IEEE 754 `totalOrder` for floats.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_scalar_compare(
        &mut self,
        destination: &Option<MirPlace>,
        val: ValId,
        info: ScalarInfo,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let [_, rhs_op] = args else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        let (rhs, rhs_info) = self.lower_scalar_operand(rhs_op, cursor, completed, Some(info))?;
        let (less, more) = if info.ty.is_float() || rhs_info.ty.is_float() {
            let (lhs_f, rhs_f, int_ty, shift_bits) = if info.ty == Ty::F32 && rhs_info.ty == Ty::F32
            {
                (val, rhs, Ty::I32, 31_i64)
            } else {
                (
                    self.emit_lift_to_f64(&mut cursor.insts, val, info),
                    self.emit_lift_to_f64(&mut cursor.insts, rhs, rhs_info),
                    Ty::I64,
                    63_i64,
                )
            };
            let lhs_bits = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, lhs_f, int_ty);
            let rhs_bits = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, rhs_f, int_ty);
            let sh_sign = if int_ty == Ty::I32 {
                self.emit_const(&mut cursor.insts, Constant::I32(shift_bits as i32))
            } else {
                self.emit_const(&mut cursor.insts, Constant::I64(shift_bits))
            };
            let sh_one = if int_ty == Ty::I32 {
                self.emit_const(&mut cursor.insts, Constant::I32(1))
            } else {
                self.emit_const(&mut cursor.insts, Constant::I64(1))
            };
            let l_sign = self.emit_bit(&mut cursor.insts, BitOp::AShr, int_ty, lhs_bits, sh_sign);
            let r_sign = self.emit_bit(&mut cursor.insts, BitOp::AShr, int_ty, rhs_bits, sh_sign);
            let l_mask = self.emit_bit(&mut cursor.insts, BitOp::LShr, int_ty, l_sign, sh_one);
            let r_mask = self.emit_bit(&mut cursor.insts, BitOp::LShr, int_ty, r_sign, sh_one);
            let l_ord = self.emit_bit(&mut cursor.insts, BitOp::Xor, int_ty, lhs_bits, l_mask);
            let r_ord = self.emit_bit(&mut cursor.insts, BitOp::Xor, int_ty, rhs_bits, r_mask);
            (
                self.emit_cmp(&mut cursor.insts, CmpOp::SLt, l_ord, r_ord),
                self.emit_cmp(&mut cursor.insts, CmpOp::SGt, l_ord, r_ord),
            )
        } else {
            (
                self.lower_cmp(MirBinOp::Lt, val, rhs, info, rhs_info, &mut cursor.insts)?,
                self.lower_cmp(MirBinOp::Gt, val, rhs, info, rhs_info, &mut cursor.insts)?,
            )
        };
        let less64 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, less, Ty::I64);
        let more64 = self.emit_convert(&mut cursor.insts, ConvertOp::ZExt, more, Ty::I64);
        let ord = self.emit_tagged(
            &mut cursor.insts,
            Ty::I64,
            Op::IntBin {
                op: IntBinOp::Sub,
                lhs: more64,
                rhs: less64,
            },
        );
        self.write_opt_dest(
            destination,
            LoweredValue::Scalar(ord, i64_info()),
            cursor,
            completed,
        )
    }

    /// IEEE 754-2019 `minimum` / `maximum` for `f32` / `f64`: propagates NaNs and orders `-0.0 < +0.0`.
    pub(crate) fn lower_scalar_float_minmax(
        &mut self,
        insts: &mut Vec<Inst>,
        is_min: bool,
        a: ValId,
        b: ValId,
        info: ScalarInfo,
    ) -> ValId {
        let a_nan = self.emit_cmp(insts, CmpOp::FNe, a, a);
        let b_nan = self.emit_cmp(insts, CmpOp::FNe, b, b);
        let eq = self.emit_cmp(insts, CmpOp::FEq, a, b);
        let int_ty = if info.ty == Ty::F32 { Ty::I32 } else { Ty::I64 };
        let a_bits = self.emit_convert(insts, ConvertOp::Bitcast, a, int_ty);
        let b_bits = self.emit_convert(insts, ConvertOp::Bitcast, b, int_ty);
        let tie_op = if is_min { BitOp::Or } else { BitOp::And };
        let tie_bits = self.emit_bit(insts, tie_op, int_ty, a_bits, b_bits);
        let tie = self.emit_convert(insts, ConvertOp::Bitcast, tie_bits, info.ty);
        let ord_cmp = if is_min { CmpOp::FLt } else { CmpOp::FGt };
        let take_a = self.emit_cmp(insts, ord_cmp, a, b);
        let non_tie = self.emit_select(insts, info.ty, take_a, a, b);
        let ordered = self.emit_select(insts, info.ty, eq, tie, non_tie);
        let with_b_nan = self.emit_select(insts, info.ty, b_nan, b, ordered);
        self.emit_select(insts, info.ty, a_nan, a, with_b_nan)
    }
}
