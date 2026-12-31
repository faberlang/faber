//! Nullable (`T ∪ none`) physical layout operations, `nil` tests, unwrap traps,
//! and short-circuiting coalesce lowering.

use crate::aggregate::{LocalStorage, LoweredValue};
use crate::layout::{AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, refuse, zero_constant};
use radix_lir::{
    Block, BlockHint, BlockId, CmpOp, Constant, Inst, MemFlags, Op, Term, TrapKind, Ty, ValId,
};
use radix_mir_core::{MirConstant, MirOperand, MirOptionOp, MirValueId};
use std::collections::HashMap;

impl FnLowerer<'_> {
    /// Return `true` when `operand` is statically known to have a nullable (`Option`) or `Nil`
    /// representation, used to dispatch `MirBinOp::Coalesce` while preserving refusal on bare scalars.
    pub(crate) fn operand_is_nullable(
        &self,
        operand: &MirOperand,
        block_vals: &HashMap<MirValueId, LoweredValue>,
    ) -> bool {
        match operand {
            MirOperand::Constant(MirConstant::Nil) => true,
            MirOperand::Constant(_) => false,
            MirOperand::Value(id) => {
                matches!(
                    block_vals.get(id),
                    Some(LoweredValue::Nil)
                        | Some(LoweredValue::Physical {
                            layout: PhysicalLayout {
                                kind: AggregateLayoutKind::Option { .. },
                                ..
                            },
                            ..
                        })
                ) || matches!(
                    block_vals.get(id),
                    Some(LoweredValue::Physical { layout, .. }) if Self::union_nil_tag(layout).is_some()
                )
            }
            MirOperand::Temp(id) => {
                matches!(
                    self.temp_storage.get(id),
                    Some(LocalStorage::Nil)
                        | Some(LocalStorage::Physical {
                            layout: PhysicalLayout {
                                kind: AggregateLayoutKind::Option { .. },
                                ..
                            },
                            ..
                        })
                ) || matches!(
                    self.temp_storage.get(id),
                    Some(LocalStorage::Physical { layout, .. }) if Self::union_nil_tag(layout).is_some()
                )
            }
            MirOperand::Place(_) => {
                matches!(
                    self.peek_operand_repr(operand, block_vals),
                    Some(ValueRepr::Nil)
                        | Some(ValueRepr::Physical(PhysicalLayout {
                            kind: AggregateLayoutKind::Option { .. },
                            ..
                        }))
                ) || matches!(
                    self.peek_operand_repr(operand, block_vals),
                    Some(ValueRepr::Physical(ref layout)) if Self::union_nil_tag(layout).is_some()
                )
            }
        }
    }

    pub(crate) fn emit_mem_zero(&mut self, insts: &mut Vec<Inst>, dst: ValId, size: u32) {
        if size == 0 {
            return;
        }
        let len = self.emit_const(insts, Constant::I64(i64::from(size)));
        insts.push(Inst {
            results: vec![],
            op: Op::MemZero { dst, len },
        });
    }

    /// Write an `Option`, `Nil`, or bare payload `T` value into an `Option<T>` address.
    pub(crate) fn write_option_into_addr(
        &mut self,
        dst_addr: ValId,
        dst_base: crate::aggregate::PhysicalOrigin,
        layout: &PhysicalLayout,
        value: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let AggregateLayoutKind::Option {
            payload,
            payload_offset,
            ..
        } = &layout.kind
        else {
            return Err(refuse("option-dest-mismatch", &self.name));
        };
        let payload = payload.clone();
        let payload_offset = *payload_offset;

        match value {
            LoweredValue::Physical {
                addr: src_addr,
                layout: src_layout,
                base_place: src_base,
            } if src_layout == *layout => {
                self.copy_physical(
                    &mut cursor.insts,
                    dst_addr,
                    &dst_base,
                    src_addr,
                    &src_base,
                    layout,
                );
                Ok(())
            }
            LoweredValue::Physical {
                addr: src_addr,
                layout:
                    PhysicalLayout {
                        kind:
                            AggregateLayoutKind::Option {
                                payload: src_payload,
                                payload_offset: src_off,
                                ..
                            },
                        ..
                    },
                base_place: src_base,
            } if !matches!(
                *payload,
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::Option { .. },
                    ..
                })
            ) =>
            {
                let tag = self.load_option_tag(&mut cursor.insts, src_addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);

                let present_bb = self.alloc_block();
                let absent_bb = self.alloc_block();
                let done_bb = self.alloc_block();
                let saved_vals = cursor.block_vals.clone();

                let cur_bb = cursor.cur_bb_id;
                let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                let cur_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: cur_bb,
                    hint: BlockHint::Normal,
                    params: cur_params,
                    insts: cur_insts,
                    term: Term::Branch {
                        cond: present,
                        then_bb: present_bb,
                        then_args: vec![],
                        else_bb: absent_bb,
                        else_args: vec![],
                    },
                });

                let mut present_cursor = BlockCursor {
                    cur_bb_id: present_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: saved_vals.clone(),
                };
                let inner = self.read_option_payload(
                    src_addr,
                    src_base,
                    &src_payload,
                    src_off,
                    &mut present_cursor,
                )?;
                self.write_option_into_addr(
                    dst_addr,
                    dst_base,
                    layout,
                    inner,
                    &mut present_cursor,
                    completed,
                )?;
                completed.push(Block {
                    id: present_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: present_cursor.cur_bb_params,
                    insts: present_cursor.insts,
                    term: Term::Jump {
                        target: done_bb,
                        args: vec![],
                    },
                });

                let mut absent_insts = Vec::new();
                self.emit_mem_zero(&mut absent_insts, dst_addr, layout.size);
                completed.push(Block {
                    id: absent_bb,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: absent_insts,
                    term: Term::Jump {
                        target: done_bb,
                        args: vec![],
                    },
                });

                cursor.cur_bb_id = done_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                cursor.block_vals = saved_vals;
                Ok(())
            }
            LoweredValue::Physical {
                addr: src_addr,
                layout: src_layout,
                base_place: src_base,
            } if matches!(src_layout.kind, AggregateLayoutKind::Union { .. })
                && Self::union_nil_tag(&src_layout).is_some() =>
            {
                let nil_tag = Self::union_nil_tag(&src_layout).unwrap_or(0);
                let tag = self.load_i32_tag(&mut cursor.insts, src_addr, 0);
                let expected = self.emit_const(&mut cursor.insts, Constant::I32(nil_tag));
                let is_nil = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected);

                let absent_bb = self.alloc_block();
                let present_bb = self.alloc_block();
                let done_bb = self.alloc_block();
                let saved_vals = cursor.block_vals.clone();

                let cur_bb = cursor.cur_bb_id;
                let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                let cur_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: cur_bb,
                    hint: BlockHint::Normal,
                    params: cur_params,
                    insts: cur_insts,
                    term: Term::Branch {
                        cond: is_nil,
                        then_bb: absent_bb,
                        then_args: vec![],
                        else_bb: present_bb,
                        else_args: vec![],
                    },
                });

                let mut absent_insts = Vec::new();
                self.emit_mem_zero(&mut absent_insts, dst_addr, layout.size);
                completed.push(Block {
                    id: absent_bb,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: absent_insts,
                    term: Term::Jump {
                        target: done_bb,
                        args: vec![],
                    },
                });

                let mut present_cursor = BlockCursor {
                    cur_bb_id: present_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: saved_vals.clone(),
                };
                let src_val = LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    base_place: src_base,
                };
                let coerced =
                    self.coerce_to_repr(src_val, &payload, &mut present_cursor, completed)?;
                let staged = match coerced {
                    LoweredValue::Physical {
                        addr: s_addr,
                        layout: s_layout,
                        base_place: s_base,
                    } if !dst_base.is_disjoint_from(&s_base) => {
                        let (snap, origin) = self.snapshot_physical_val(
                            &mut present_cursor.insts,
                            s_addr,
                            &s_layout,
                        );
                        LoweredValue::Physical {
                            addr: snap,
                            layout: s_layout,
                            base_place: origin,
                        }
                    }
                    val => val,
                };
                self.store_into_offset(
                    dst_addr,
                    payload_offset,
                    &payload,
                    staged,
                    &mut present_cursor,
                    completed,
                )?;
                let one = self.emit_const(&mut present_cursor.insts, Constant::I8(1));
                present_cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::Store {
                        addr: dst_addr,
                        offset: 0,
                        val: one,
                        flags: MemFlags::natural(),
                    },
                });
                completed.push(Block {
                    id: present_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: present_cursor.cur_bb_params,
                    insts: present_cursor.insts,
                    term: Term::Jump {
                        target: done_bb,
                        args: vec![],
                    },
                });

                cursor.cur_bb_id = done_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                cursor.block_vals = saved_vals;
                Ok(())
            }
            LoweredValue::Nil => {
                self.emit_mem_zero(&mut cursor.insts, dst_addr, layout.size);
                Ok(())
            }
            other => {
                // Coerce mismatched payloads (e.g., ASCII -> Text, scalar width widening,
                // boxed <-> unboxed struct/enum, union widening, or value boxing) before
                // storing into the `Option<T>` payload slot.
                let coerced = if Self::value_matches_repr(&other, &payload) {
                    other
                } else {
                    self.coerce_to_repr(other, &payload, cursor, completed)?
                };
                // Stage payload before writing tag if source and destination may share a base slot.
                let staged = match coerced {
                    LoweredValue::Physical {
                        addr: src_addr,
                        layout: src_layout,
                        base_place: src_base,
                    } if !dst_base.is_disjoint_from(&src_base) => {
                        let (snap, origin) =
                            self.snapshot_physical_val(&mut cursor.insts, src_addr, &src_layout);
                        LoweredValue::Physical {
                            addr: snap,
                            layout: src_layout,
                            base_place: origin,
                        }
                    }
                    val => val,
                };
                self.store_into_offset(
                    dst_addr,
                    payload_offset,
                    &payload,
                    staged,
                    cursor,
                    completed,
                )?;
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
                Ok(())
            }
        }
    }

    /// Coerce a lowered value to match `dst_repr`, promoting `Nil` or bare `T` into
    /// an inline `Option<T>` slot when `dst_repr` is an `Option`.
    pub(crate) fn coerce_to_repr(
        &mut self,
        value: LoweredValue,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match (dst_repr, value) {
            (ValueRepr::Void, LoweredValue::Void) => Ok(LoweredValue::Void),
            (ValueRepr::Nil, LoweredValue::Nil) => Ok(LoweredValue::Nil),
            (ValueRepr::Scalar(dst_info), LoweredValue::Scalar(val, src_info)) => {
                let val = self.finish_scalar_to_dst(cursor, completed, val, src_info, *dst_info);
                Ok(LoweredValue::Scalar(val, *dst_info))
            }
            (
                ValueRepr::Scalar(dst_info),
                LoweredValue::Physical {
                    addr: src_ptr,
                    layout,
                    ..
                },
            ) if crate::wide::wide_spec(&layout).is_some() && !dst_info.ty.is_float() => {
                let val =
                    self.narrow_wide_to_scalar(src_ptr, *dst_info, None, cursor, completed)?;
                Ok(LoweredValue::Scalar(val, *dst_info))
            }
            (ValueRepr::RuntimeArray(dst_info), LoweredValue::RuntimeArray { handle, .. }) => {
                Ok(LoweredValue::RuntimeArray {
                    handle,
                    info: dst_info.clone(),
                })
            }
            (ValueRepr::Handle(dst_kind), LoweredValue::Handle { ptr, kind })
                if *dst_kind == kind =>
            {
                Ok(LoweredValue::Handle { ptr, kind })
            }
            (
                ValueRepr::Handle(HandleKind::Text),
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Ascii,
                },
            ) => {
                // `HandleKind::Ascii` is NUL-terminated while `HandleKind::Text` is
                // length-prefixed; convert through the runtime helper rather than aliasing.
                let imp = self.imports.text_from_ascii();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
                Ok(LoweredValue::Handle {
                    ptr: out,
                    kind: HandleKind::Text,
                })
            }
            (ValueRepr::Handle(dst_kind), LoweredValue::Physical { addr, layout, .. })
                if Self::boxed_kind_matches_layout(*dst_kind, &layout) =>
            {
                let box_ptr = self.box_physical_to_arena(addr, &layout, &mut cursor.insts);
                Ok(LoweredValue::Handle {
                    ptr: box_ptr,
                    kind: *dst_kind,
                })
            }
            (ValueRepr::Physical(dst_layout), LoweredValue::Handle { ptr, kind })
                if Self::boxed_kind_matches_layout(kind, dst_layout) =>
            {
                let slot = self.alloc_layout_slot(dst_layout.size, dst_layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.unbox_to_physical(ptr, addr, dst_layout, &mut cursor.insts);
                Ok(LoweredValue::Physical {
                    addr,
                    layout: dst_layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                })
            }
            (ValueRepr::Physical(dst_layout), val)
                if matches!(dst_layout.kind, AggregateLayoutKind::Option { .. }) =>
            {
                if let LoweredValue::Physical {
                    addr,
                    layout,
                    base_place,
                } = &val
                    && layout == dst_layout
                {
                    return Ok(LoweredValue::Physical {
                        addr: *addr,
                        layout: layout.clone(),
                        base_place: base_place.clone(),
                    });
                }
                let slot = self.alloc_layout_slot(dst_layout.size, dst_layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.write_option_into_addr(
                    addr,
                    crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                    dst_layout,
                    val,
                    cursor,
                    completed,
                )?;
                Ok(LoweredValue::Physical {
                    addr,
                    layout: dst_layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                })
            }
            (ValueRepr::Physical(dst_layout), val)
                if matches!(dst_layout.kind, AggregateLayoutKind::Union { .. }) =>
            {
                if let LoweredValue::Physical {
                    addr,
                    layout,
                    base_place,
                } = &val
                    && layout == dst_layout
                {
                    return Ok(LoweredValue::Physical {
                        addr: *addr,
                        layout: layout.clone(),
                        base_place: base_place.clone(),
                    });
                }
                let slot = self.alloc_layout_slot(dst_layout.size, dst_layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.write_union_into_addr(
                    addr,
                    crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                    dst_layout,
                    val,
                    cursor,
                    completed,
                )?;
                Ok(LoweredValue::Physical {
                    addr,
                    layout: dst_layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                })
            }
            (ValueRepr::Handle(HandleKind::Value), other) => {
                let ptr = self.box_any_to_value(other, cursor, completed)?;
                Ok(LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Value,
                })
            }
            (
                dst_repr,
                LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    base_place: src_base,
                },
            ) if matches!(src_layout.kind, AggregateLayoutKind::Union { .. }) => {
                let narrowed = self.extract_union_member(
                    src_addr,
                    src_base,
                    &src_layout,
                    dst_repr,
                    cursor,
                    completed,
                )?;
                self.coerce_to_repr(narrowed, dst_repr, cursor, completed)
            }
            (
                dst_repr,
                LoweredValue::Physical {
                    addr: src_addr,
                    layout:
                        PhysicalLayout {
                            kind:
                                AggregateLayoutKind::Option {
                                    payload,
                                    payload_offset,
                                    ..
                                },
                            ..
                        },
                    base_place: src_base,
                },
            ) => {
                let tag = self.load_option_tag(&mut cursor.insts, src_addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let is_nil = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, zero);
                self.emit_message_trap_branch(
                    cursor,
                    completed,
                    is_nil,
                    radix_runtime_contract::trap::text::UNWRAP_OF_NIHIL,
                    radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                    TrapKind::ProgramLogic,
                );
                let inner =
                    self.read_option_payload(src_addr, src_base, &payload, payload_offset, cursor)?;
                self.coerce_to_repr(inner, dst_repr, cursor, completed)
            }
            (ValueRepr::Handle(dst_kind), other)
                if crate::numerics::is_numeric_handle(*dst_kind) =>
            {
                if let Some(ptr) =
                    self.try_coerce_to_numeric_handle(&other, *dst_kind, &mut cursor.insts)?
                {
                    Ok(LoweredValue::Handle {
                        ptr,
                        kind: *dst_kind,
                    })
                } else {
                    Err(refuse("value-repr-mismatch", &self.name))
                }
            }
            (
                ValueRepr::Physical(dst_layout),
                LoweredValue::Physical {
                    addr,
                    layout,
                    base_place,
                },
            ) if layout == *dst_layout => Ok(LoweredValue::Physical {
                addr,
                layout,
                base_place,
            }),
            (ValueRepr::Physical(dst_layout), val)
                if crate::wide::wide_spec(dst_layout).is_some() =>
            {
                let Some(spec) = crate::wide::wide_spec(dst_layout) else {
                    return Err(refuse("value-repr-mismatch", &self.name));
                };
                self.coerce_to_wide(val, spec, cursor, completed)
            }
            _ => Err(refuse("value-repr-mismatch", &self.name)),
        }
    }

    pub(crate) fn load_option_tag(&mut self, insts: &mut Vec<Inst>, addr: ValId) -> ValId {
        let tag = self.alloc_val();
        insts.push(Inst {
            results: vec![(tag, Ty::I8)],
            op: Op::Load {
                addr,
                offset: 0,
                ty: Ty::I8,
                flags: MemFlags::natural(),
            },
        });
        tag
    }

    pub(crate) fn read_option_payload(
        &mut self,
        opt_addr: ValId,
        opt_base: crate::aggregate::PhysicalOrigin,
        payload: &ValueRepr,
        payload_offset: u32,
        cursor: &mut BlockCursor,
    ) -> Result<LoweredValue, LowerError> {
        match payload {
            ValueRepr::Void => Ok(LoweredValue::Void),
            ValueRepr::Nil => Ok(LoweredValue::Nil),
            ValueRepr::Never => Err(refuse("never-option", &self.name)),
            ValueRepr::Scalar(info) => {
                let (addr, off) = match i32::try_from(payload_offset) {
                    Ok(o) => (opt_addr, o),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, opt_addr, payload_offset),
                        0,
                    ),
                };
                let val = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(val, info.ty)],
                    op: Op::Load {
                        addr,
                        offset: off,
                        ty: info.ty,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(LoweredValue::Scalar(val, *info))
            }
            ValueRepr::RuntimeArray(info) => {
                let (addr, off) = match i32::try_from(payload_offset) {
                    Ok(o) => (opt_addr, o),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, opt_addr, payload_offset),
                        0,
                    ),
                };
                let handle = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(handle, Ty::Ptr)],
                    op: Op::Load {
                        addr,
                        offset: off,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(LoweredValue::RuntimeArray {
                    handle,
                    info: info.clone(),
                })
            }
            ValueRepr::Handle(kind) => {
                let (addr, off) = match i32::try_from(payload_offset) {
                    Ok(o) => (opt_addr, o),
                    Err(_) => (
                        self.emit_ptr_offset(&mut cursor.insts, opt_addr, payload_offset),
                        0,
                    ),
                };
                let ptr = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(ptr, Ty::Ptr)],
                    op: Op::Load {
                        addr,
                        offset: off,
                        ty: Ty::Ptr,
                        flags: MemFlags::natural(),
                    },
                });
                Ok(LoweredValue::Handle { ptr, kind: *kind })
            }
            ValueRepr::Physical(inner) => {
                let addr = self.emit_ptr_offset(&mut cursor.insts, opt_addr, payload_offset);
                Ok(LoweredValue::Physical {
                    addr,
                    layout: inner.clone(),
                    base_place: opt_base,
                })
            }
        }
    }

    /// Lower `MirOptionOp::IsNil`/`IsNotNil` and `MirUnOp::IsNil`/`IsNotNil`.
    pub(crate) fn lower_is_nil(
        &mut self,
        operand: &MirOperand,
        is_nil: bool,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, ScalarInfo), LowerError> {
        let val = self.lower_typed_operand(operand, cursor, completed, None)?;
        let out = match val {
            LoweredValue::Physical {
                addr,
                layout:
                    PhysicalLayout {
                        kind: AggregateLayoutKind::Option { .. },
                        ..
                    },
                ..
            } => {
                let tag = self.load_option_tag(&mut cursor.insts, addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let cmp = if is_nil { CmpOp::Eq } else { CmpOp::Ne };
                self.emit_cmp(&mut cursor.insts, cmp, tag, zero)
            }
            LoweredValue::Physical { addr, layout, .. }
                if matches!(layout.kind, AggregateLayoutKind::Union { .. }) =>
            {
                if let Some(nil_tag) = Self::union_nil_tag(&layout) {
                    let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
                    let expected = self.emit_const(&mut cursor.insts, Constant::I32(nil_tag));
                    let cmp = if is_nil { CmpOp::Eq } else { CmpOp::Ne };
                    self.emit_cmp(&mut cursor.insts, cmp, tag, expected)
                } else {
                    self.emit_const(&mut cursor.insts, Constant::I8(i8::from(!is_nil)))
                }
            }
            LoweredValue::Handle {
                ptr,
                kind: crate::layout::HandleKind::Value,
            } => {
                let cls = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(i32::try_from(radix_abi::VALOR_CLASS_NIHIL).unwrap_or(1)),
                );
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let imp = self.imports.value_is();
                let hit =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, cls, zero], Ty::I8);
                if is_nil {
                    hit
                } else {
                    let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
                    self.emit_bit(&mut cursor.insts, radix_lir::BitOp::Xor, Ty::I8, hit, one)
                }
            }
            LoweredValue::Nil => self.emit_const(&mut cursor.insts, Constant::I8(i8::from(is_nil))),
            _ => self.emit_const(&mut cursor.insts, Constant::I8(i8::from(!is_nil))),
        };
        Ok((out, dst_info))
    }

    /// Lower any `MirValueKind::Option` operation.
    pub(crate) fn lower_option_op(
        &mut self,
        op: &MirOptionOp,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match op {
            MirOptionOp::None => {
                let ValueRepr::Physical(layout) = dst_repr else {
                    return Err(refuse("option-none-dest-mismatch", &self.name));
                };
                if !matches!(layout.kind, AggregateLayoutKind::Option { .. }) {
                    return Err(refuse("option-none-dest-mismatch", &self.name));
                }
                let slot = self.alloc_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.emit_mem_zero(&mut cursor.insts, addr, layout.size);
                Ok(LoweredValue::Physical {
                    addr,
                    layout: layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                })
            }
            MirOptionOp::Some(operand) => {
                let ValueRepr::Physical(layout) = dst_repr else {
                    return Err(refuse("option-some-dest-mismatch", &self.name));
                };
                let AggregateLayoutKind::Option { payload, .. } = &layout.kind else {
                    return Err(refuse("option-some-dest-mismatch", &self.name));
                };
                let val = self.lower_typed_operand(operand, cursor, completed, Some(payload))?;
                let slot = self.alloc_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                self.write_option_into_addr(
                    addr,
                    crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                    layout,
                    val,
                    cursor,
                    completed,
                )?;
                Ok(LoweredValue::Physical {
                    addr,
                    layout: layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                })
            }
            MirOptionOp::IsNil(operand) => {
                let ValueRepr::Scalar(dst_info) = dst_repr else {
                    return Err(refuse("option-test-dest-mismatch", &self.name));
                };
                let (v, info) = self.lower_is_nil(operand, true, *dst_info, cursor, completed)?;
                Ok(LoweredValue::Scalar(v, info))
            }
            MirOptionOp::IsNotNil(operand) => {
                let ValueRepr::Scalar(dst_info) = dst_repr else {
                    return Err(refuse("option-test-dest-mismatch", &self.name));
                };
                let (v, info) = self.lower_is_nil(operand, false, *dst_info, cursor, completed)?;
                Ok(LoweredValue::Scalar(v, info))
            }
            MirOptionOp::Unwrap { value, mode: _ } => {
                let val = self.lower_typed_operand(value, cursor, completed, None)?;
                match val {
                    LoweredValue::Nil => {
                        self.emit_unconditional_message_trap(
                            cursor,
                            completed,
                            radix_runtime_contract::trap::text::UNWRAP_OF_NIHIL,
                            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                            TrapKind::ProgramLogic,
                        );
                        cursor.cur_bb_id = self.alloc_block();
                        self.dummy_value_for_repr(dst_repr, &mut cursor.insts)
                    }
                    LoweredValue::Physical {
                        addr,
                        layout:
                            PhysicalLayout {
                                kind:
                                    AggregateLayoutKind::Option {
                                        payload,
                                        payload_offset,
                                        ..
                                    },
                                ..
                            },
                        base_place,
                    } => {
                        let tag = self.load_option_tag(&mut cursor.insts, addr);
                        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                        let is_nil = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, zero);
                        self.emit_message_trap_branch(
                            cursor,
                            completed,
                            is_nil,
                            radix_runtime_contract::trap::text::UNWRAP_OF_NIHIL,
                            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                            TrapKind::ProgramLogic,
                        );
                        let inner = self.read_option_payload(
                            addr,
                            base_place,
                            &payload,
                            payload_offset,
                            cursor,
                        )?;
                        self.coerce_to_repr(inner, dst_repr, cursor, completed)
                    }
                    _ => Err(refuse("option-unwrap-non-nullable", &self.name)),
                }
            }
            MirOptionOp::Coalesce { value, fallback } => {
                self.lower_option_coalesce(value, fallback, dst_repr, cursor, completed)
            }
            MirOptionOp::Chain { base, link } => {
                self.lower_option_chain(base, link, dst_repr, cursor, completed)
            }
        }
    }

    /// Lower short-circuiting coalesce: evaluate `fallback` only when `value` is absent.
    pub(crate) fn lower_option_coalesce(
        &mut self,
        value: &MirOperand,
        fallback: &MirOperand,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let evaluated = self.lower_typed_operand(value, cursor, completed, None)?;
        match evaluated {
            LoweredValue::Nil => {
                let fb = self.lower_typed_operand(fallback, cursor, completed, Some(dst_repr))?;
                self.coerce_to_repr(fb, dst_repr, cursor, completed)
            }
            LoweredValue::Physical {
                addr,
                layout:
                    PhysicalLayout {
                        kind:
                            AggregateLayoutKind::Option {
                                payload,
                                payload_offset,
                                ..
                            },
                        ..
                    },
                base_place,
            } => {
                let tag = self.load_option_tag(&mut cursor.insts, addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let has_val = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);

                // For physical destinations, allocate one shared destination slot before branching.
                let phys_out = match dst_repr {
                    ValueRepr::Physical(dst_layout) => {
                        let slot = self.alloc_layout_slot(dst_layout.size, dst_layout.align);
                        let out_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                        Some((slot, out_addr, dst_layout.clone()))
                    }
                    _ => None,
                };

                let then_bb = self.alloc_block();
                let else_bb = self.alloc_block();
                let join_bb = self.alloc_block();

                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: std::mem::take(&mut cursor.cur_bb_params),
                    insts: std::mem::take(&mut cursor.insts),
                    term: Term::Branch {
                        cond: has_val,
                        then_bb,
                        then_args: vec![],
                        else_bb,
                        else_args: vec![],
                    },
                });

                // Present arm: extract payload without evaluating `fallback`.
                let mut then_cursor = BlockCursor {
                    cur_bb_id: then_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                let inner = self.read_option_payload(
                    addr,
                    base_place,
                    &payload,
                    payload_offset,
                    &mut then_cursor,
                )?;
                let then_args = self.finish_coalesce_arm(
                    inner,
                    dst_repr,
                    phys_out.as_ref(),
                    &mut then_cursor,
                    completed,
                )?;
                completed.push(Block {
                    id: then_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: then_cursor.cur_bb_params,
                    insts: then_cursor.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: then_args,
                    },
                });

                // Absent arm: evaluate `fallback`.
                let mut else_cursor = BlockCursor {
                    cur_bb_id: else_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                let fb = self.lower_typed_operand(
                    fallback,
                    &mut else_cursor,
                    completed,
                    Some(dst_repr),
                )?;
                let else_args = self.finish_coalesce_arm(
                    fb,
                    dst_repr,
                    phys_out.as_ref(),
                    &mut else_cursor,
                    completed,
                )?;
                completed.push(Block {
                    id: else_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: else_cursor.cur_bb_params,
                    insts: else_cursor.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: else_args,
                    },
                });

                cursor.cur_bb_id = join_bb;
                match dst_repr {
                    ValueRepr::Void => {
                        cursor.cur_bb_params = vec![];
                        Ok(LoweredValue::Void)
                    }
                    ValueRepr::Nil => {
                        cursor.cur_bb_params = vec![];
                        Ok(LoweredValue::Nil)
                    }
                    ValueRepr::Never => Err(refuse("never-value", &self.name)),
                    ValueRepr::Scalar(info) => {
                        let joined = self.alloc_val();
                        cursor.cur_bb_params = vec![(joined, info.ty)];
                        Ok(LoweredValue::Scalar(joined, *info))
                    }
                    ValueRepr::RuntimeArray(info) => {
                        let joined = self.alloc_val();
                        cursor.cur_bb_params = vec![(joined, Ty::Ptr)];
                        Ok(LoweredValue::RuntimeArray {
                            handle: joined,
                            info: info.clone(),
                        })
                    }
                    ValueRepr::Handle(kind) => {
                        let joined = self.alloc_val();
                        cursor.cur_bb_params = vec![(joined, Ty::Ptr)];
                        Ok(LoweredValue::Handle {
                            ptr: joined,
                            kind: *kind,
                        })
                    }
                    ValueRepr::Physical(_) => {
                        cursor.cur_bb_params = vec![];
                        let Some((out_slot, out_addr, dst_layout)) = phys_out else {
                            return Err(refuse("option-coalesce-dest-mismatch", &self.name));
                        };
                        Ok(LoweredValue::Physical {
                            addr: out_addr,
                            layout: dst_layout,
                            base_place: crate::aggregate::PhysicalOrigin::FreshSlot(out_slot),
                        })
                    }
                }
            }
            LoweredValue::Physical {
                addr,
                layout,
                base_place,
            } if Self::union_nil_tag(&layout).is_some() => {
                let nil_tag = Self::union_nil_tag(&layout).unwrap_or(0);
                let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
                let nil_const = self.emit_const(&mut cursor.insts, Constant::I32(nil_tag));
                let has_val = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, nil_const);

                let phys_out = match dst_repr {
                    ValueRepr::Physical(dst_layout) => {
                        let slot = self.alloc_layout_slot(dst_layout.size, dst_layout.align);
                        let out_addr = self.emit_stack_addr(&mut cursor.insts, slot);
                        Some((slot, out_addr, dst_layout.clone()))
                    }
                    _ => None,
                };

                let then_bb = self.alloc_block();
                let else_bb = self.alloc_block();
                let join_bb = self.alloc_block();

                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: std::mem::take(&mut cursor.cur_bb_params),
                    insts: std::mem::take(&mut cursor.insts),
                    term: Term::Branch {
                        cond: has_val,
                        then_bb,
                        then_args: vec![],
                        else_bb,
                        else_args: vec![],
                    },
                });

                let mut then_cursor = BlockCursor {
                    cur_bb_id: then_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                let present_val = LoweredValue::Physical {
                    addr,
                    layout,
                    base_place,
                };
                let coerced_then =
                    self.coerce_to_repr(present_val, dst_repr, &mut then_cursor, completed)?;
                let then_args = self.finish_coalesce_arm(
                    coerced_then,
                    dst_repr,
                    phys_out.as_ref(),
                    &mut then_cursor,
                    completed,
                )?;
                completed.push(Block {
                    id: then_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: then_cursor.cur_bb_params,
                    insts: then_cursor.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: then_args,
                    },
                });

                let mut else_cursor = BlockCursor {
                    cur_bb_id: else_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                let fb = self.lower_typed_operand(
                    fallback,
                    &mut else_cursor,
                    completed,
                    Some(dst_repr),
                )?;
                let coerced_else =
                    self.coerce_to_repr(fb, dst_repr, &mut else_cursor, completed)?;
                let else_args = self.finish_coalesce_arm(
                    coerced_else,
                    dst_repr,
                    phys_out.as_ref(),
                    &mut else_cursor,
                    completed,
                )?;
                completed.push(Block {
                    id: else_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: else_cursor.cur_bb_params,
                    insts: else_cursor.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: else_args,
                    },
                });

                cursor.cur_bb_id = join_bb;
                match dst_repr {
                    ValueRepr::Void => {
                        cursor.cur_bb_params = vec![];
                        Ok(LoweredValue::Void)
                    }
                    ValueRepr::Nil => {
                        cursor.cur_bb_params = vec![];
                        Ok(LoweredValue::Nil)
                    }
                    ValueRepr::Never => Err(refuse("never-value", &self.name)),
                    ValueRepr::Scalar(info) => {
                        let joined = self.alloc_val();
                        cursor.cur_bb_params = vec![(joined, info.ty)];
                        Ok(LoweredValue::Scalar(joined, *info))
                    }
                    ValueRepr::RuntimeArray(info) => {
                        let joined = self.alloc_val();
                        cursor.cur_bb_params = vec![(joined, Ty::Ptr)];
                        Ok(LoweredValue::RuntimeArray {
                            handle: joined,
                            info: info.clone(),
                        })
                    }
                    ValueRepr::Handle(kind) => {
                        let joined = self.alloc_val();
                        cursor.cur_bb_params = vec![(joined, Ty::Ptr)];
                        Ok(LoweredValue::Handle {
                            ptr: joined,
                            kind: *kind,
                        })
                    }
                    ValueRepr::Physical(_) => {
                        cursor.cur_bb_params = vec![];
                        let Some((out_slot, out_addr, dst_layout)) = phys_out else {
                            return Err(refuse("option-coalesce-dest-mismatch", &self.name));
                        };
                        Ok(LoweredValue::Physical {
                            addr: out_addr,
                            layout: dst_layout,
                            base_place: crate::aggregate::PhysicalOrigin::FreshSlot(out_slot),
                        })
                    }
                }
            }
            other => self.coerce_to_repr(other, dst_repr, cursor, completed),
        }
    }

    fn finish_coalesce_arm(
        &mut self,
        arm_val: LoweredValue,
        dst_repr: &ValueRepr,
        phys_out: Option<&(radix_lir::SlotId, ValId, PhysicalLayout)>,
        arm_cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Vec<ValId>, LowerError> {
        if let Some((out_slot, out_addr, dst_layout)) = phys_out {
            let dst_origin = crate::aggregate::PhysicalOrigin::FreshSlot(*out_slot);
            if matches!(dst_layout.kind, AggregateLayoutKind::Option { .. }) {
                self.write_option_into_addr(
                    *out_addr, dst_origin, dst_layout, arm_val, arm_cursor, completed,
                )?;
            } else if matches!(dst_layout.kind, AggregateLayoutKind::Union { .. }) {
                self.write_union_into_addr(
                    *out_addr, dst_origin, dst_layout, arm_val, arm_cursor, completed,
                )?;
            } else {
                let coerced = self.coerce_to_repr(arm_val, dst_repr, arm_cursor, completed)?;
                let LoweredValue::Physical {
                    addr: src_addr,
                    layout: src_layout,
                    base_place: src_base,
                } = coerced
                else {
                    return Err(refuse("option-coalesce-dest-mismatch", &self.name));
                };
                if src_layout != *dst_layout {
                    return Err(refuse("option-coalesce-dest-mismatch", &self.name));
                }
                self.copy_physical(
                    &mut arm_cursor.insts,
                    *out_addr,
                    &dst_origin,
                    src_addr,
                    &src_base,
                    dst_layout,
                );
            }
            return Ok(vec![]);
        }

        let coerced = self.coerce_to_repr(arm_val, dst_repr, arm_cursor, completed)?;
        match coerced {
            LoweredValue::Void | LoweredValue::Nil => Ok(vec![]),
            LoweredValue::Scalar(v, _)
            | LoweredValue::RuntimeArray { handle: v, .. }
            | LoweredValue::Handle { ptr: v, .. } => Ok(vec![v]),
            LoweredValue::Physical { .. } => {
                Err(refuse("option-coalesce-dest-mismatch", &self.name))
            }
        }
    }

    fn value_matches_repr(val: &LoweredValue, repr: &ValueRepr) -> bool {
        match (val, repr) {
            (LoweredValue::Void, ValueRepr::Void)
            | (LoweredValue::Nil, ValueRepr::Nil)
            | (LoweredValue::RuntimeArray { .. }, ValueRepr::RuntimeArray(_)) => true,
            (LoweredValue::Scalar(_, s), ValueRepr::Scalar(d)) => *s == *d,
            (LoweredValue::Handle { kind: s, .. }, ValueRepr::Handle(d)) => s == d,
            (LoweredValue::Physical { layout: s, .. }, ValueRepr::Physical(d)) => s == d,
            _ => false,
        }
    }

    fn box_any_to_value(
        &mut self,
        other: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if let LoweredValue::Physical {
            addr,
            ref layout,
            ref base_place,
        } = other
            && let AggregateLayoutKind::Union {
                payload_offset,
                ref members,
            } = layout.kind
        {
            let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
            let done_bb = self.alloc_block();
            let join_val = self.alloc_val();
            let saved_vals = cursor.block_vals.clone();
            let members = members.clone();
            for member in &members {
                cursor.block_vals = saved_vals.clone();
                let expected = self.emit_const(&mut cursor.insts, Constant::I32(member.tag));
                let is_hit = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected);
                let hit_bb = self.alloc_block();
                let next_bb = self.alloc_block();
                let cur_bb = cursor.cur_bb_id;
                let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                let cur_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: cur_bb,
                    hint: BlockHint::Normal,
                    params: cur_params,
                    insts: cur_insts,
                    term: Term::Branch {
                        cond: is_hit,
                        then_bb: hit_bb,
                        then_args: vec![],
                        else_bb: next_bb,
                        else_args: vec![],
                    },
                });
                let mut hit_cursor = BlockCursor {
                    cur_bb_id: hit_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: saved_vals.clone(),
                };
                let inner = self.read_option_payload(
                    addr,
                    base_place.clone(),
                    &member.repr,
                    payload_offset,
                    &mut hit_cursor,
                )?;
                let boxed = self
                    .box_to_value_typed(inner, member.ty, &mut hit_cursor, completed, 0)
                    .map_err(|_| refuse("value-repr-mismatch", &self.name))?;
                completed.push(Block {
                    id: hit_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: hit_cursor.cur_bb_params,
                    insts: hit_cursor.insts,
                    term: Term::Jump {
                        target: done_bb,
                        args: vec![boxed],
                    },
                });
                cursor.cur_bb_id = next_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
            }
            self.emit_unconditional_message_trap(
                cursor,
                completed,
                radix_runtime_contract::trap::text::MUT_UNION_MEMBER_CHANGED,
                radix_abi::TRAP_KIND_PROGRAM_LOGIC,
                TrapKind::ProgramLogic,
            );
            cursor.cur_bb_id = done_bb;
            cursor.cur_bb_params = vec![(join_val, Ty::Ptr)];
            cursor.insts = vec![];
            cursor.block_vals = saved_vals;
            return Ok(join_val);
        }
        self.box_to_value_typed(other, None, cursor, completed, 0)
            .map_err(|_| refuse("value-repr-mismatch", &self.name))
    }

    /// Emit `__faber_rt_v1_trap([arena: ptr], message: ptr, rt_kind)` directly
    /// into `cursor.insts` and finalize the current block in `completed` with
    /// `Term::Trap { kind: lir_kind, site: 0 }`.
    pub(crate) fn emit_unconditional_message_trap(
        &mut self,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        msg: &str,
        rt_kind: i32,
        lir_kind: TrapKind,
    ) {
        let msg_id = self.data.intern_text(msg);
        let msg_ptr = self.emit_data_addr(&mut cursor.insts, msg_id);
        let kind_val = self.emit_const(&mut cursor.insts, Constant::I32(rt_kind));
        let import = self.imports.trap();
        self.call_rt_import_void(&mut cursor.insts, import, &[msg_ptr, kind_val]);
        let id = cursor.cur_bb_id;
        let hint = if id == BlockId(0) {
            BlockHint::Normal
        } else {
            BlockHint::Cold
        };
        completed.push(Block {
            id,
            hint,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Trap {
                kind: lir_kind,
                site: 0,
            },
        });
    }

    fn dummy_value_for_repr(
        &mut self,
        repr: &ValueRepr,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        match repr {
            ValueRepr::Void => Ok(LoweredValue::Void),
            ValueRepr::Nil => Ok(LoweredValue::Nil),
            ValueRepr::Never => Err(refuse("never-value", &self.name)),
            ValueRepr::Scalar(info) => {
                let v = self.emit_const(insts, zero_constant(info.ty));
                Ok(LoweredValue::Scalar(v, *info))
            }
            ValueRepr::RuntimeArray(info) => {
                let v = self.emit_const(insts, Constant::NullPtr);
                Ok(LoweredValue::RuntimeArray {
                    handle: v,
                    info: info.clone(),
                })
            }
            ValueRepr::Handle(kind) => {
                let v = self.emit_const(insts, Constant::NullPtr);
                Ok(LoweredValue::Handle {
                    ptr: v,
                    kind: *kind,
                })
            }
            ValueRepr::Physical(layout) => {
                let slot = self.alloc_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(insts, slot);
                Ok(LoweredValue::Physical {
                    addr,
                    layout: layout.clone(),
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                })
            }
        }
    }
}

#[cfg(test)]
#[path = "option_test.rs"]
mod tests;
