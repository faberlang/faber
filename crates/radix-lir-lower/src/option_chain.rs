//! Short-circuiting optional-chain (`MirOptionOp::Chain`) lowering.
//!
//! When the base operand is `nil` or has option tag `0`, the destination `Option`
//! slot is zeroed and the link (including any index or call arguments) is skipped.
//! Otherwise the payload is unwrapped, the link is applied, and optional results
//! are flattened into the destination `Option` layout.

use crate::aggregate::LoweredValue;
use crate::closures::{self, CallSig, CallTarget};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, classify_enum_unboxed,
    classify_enum_unboxed_applied, classify_repr_with_channels, classify_struct_unboxed,
    classify_struct_unboxed_applied, peel_aliases,
};
use crate::{BlockCursor, FnLowerer, LowerError, refuse};
use radix_lexer::Symbol;
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, IntBinOp, MemFlags, Op, Term, Ty,
    ValId,
};
use radix_mir::{MirCallee, MirOperand, MirOptionChainLink, MirType};
use radix_types::{Type, TypeId};

impl FnLowerer<'_> {
    /// Lower `MirOptionOp::Chain { base, link }` into an `Option` destination slot.
    pub(crate) fn lower_option_chain(
        &mut self,
        base: &MirOperand,
        link: &MirOptionChainLink,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let ValueRepr::Physical(dst_layout) = dst_repr else {
            return Err(refuse("option-chain", &self.name));
        };
        if !matches!(dst_layout.kind, AggregateLayoutKind::Option { .. }) {
            return Err(refuse("option-chain", &self.name));
        }

        let base_ty = self.operand_type_id(base);
        let base_repr = self.peek_operand_repr(base, &cursor.block_vals);
        let base_val = self.lower_typed_operand(base, cursor, completed, None)?;

        let out_slot = self.alloc_layout_slot(dst_layout.size, dst_layout.align);
        let out_addr = self.emit_stack_addr(&mut cursor.insts, out_slot);

        match base_val {
            LoweredValue::Nil => {
                self.emit_mem_zero(&mut cursor.insts, out_addr, dst_layout.size);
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
                let inner_ty = self.peel_option_inner_ty(base_ty);
                let tag = self.load_option_tag(&mut cursor.insts, addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let has_val = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);

                let present_bb = self.alloc_block();
                let absent_bb = self.alloc_block();
                let done_bb = self.alloc_block();

                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: std::mem::take(&mut cursor.cur_bb_params),
                    insts: std::mem::take(&mut cursor.insts),
                    term: Term::Branch {
                        cond: has_val,
                        then_bb: present_bb,
                        then_args: vec![],
                        else_bb: absent_bb,
                        else_args: vec![],
                    },
                });

                // Absent arm: zero output without evaluating link or arguments.
                let mut absent_cursor = BlockCursor {
                    cur_bb_id: absent_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                self.emit_mem_zero(&mut absent_cursor.insts, out_addr, dst_layout.size);
                completed.push(Block {
                    id: absent_cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: absent_cursor.cur_bb_params,
                    insts: absent_cursor.insts,
                    term: Term::Jump {
                        target: done_bb,
                        args: vec![],
                    },
                });

                // Present arm: unwrap payload and apply link.
                let mut present_cursor = BlockCursor {
                    cur_bb_id: present_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                let inner = self.read_option_payload(
                    addr,
                    base_place,
                    &payload,
                    payload_offset,
                    &mut present_cursor,
                )?;
                self.apply_option_chain_link_into(
                    inner,
                    &payload,
                    inner_ty,
                    link,
                    out_addr,
                    dst_layout,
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

                // Keep `cursor.block_vals` strictly from the dominating pre-branch block.
                cursor.cur_bb_id = done_bb;
                cursor.cur_bb_params = vec![];
            }
            other => {
                let inner_ty = self.peel_option_inner_ty(base_ty);
                let inner_repr = base_repr
                    .as_ref()
                    .unwrap_or_else(|| repr_placeholder_for_value(&other));
                self.apply_option_chain_link_into(
                    other, inner_repr, inner_ty, link, out_addr, dst_layout, cursor, completed,
                )?;
            }
        }

        Ok(LoweredValue::Physical {
            addr: out_addr,
            layout: dst_layout.clone(),
            base_place: None,
        })
    }

    fn peel_option_inner_ty(&self, ty_id: Option<TypeId>) -> Option<TypeId> {
        let raw = ty_id?;
        let peeled = peel_aliases(self.mir_ctx, raw)?;
        match self.types.get(peeled) {
            Type::Option(inner) => peel_aliases(self.mir_ctx, *inner),
            _ => Some(peeled),
        }
    }

    /// Write a chain-link result into `out_addr`, flattening nested/mismatched `Option` values.
    fn write_option_chain_result(
        &mut self,
        out_addr: ValId,
        dst_layout: &PhysicalLayout,
        value: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let AggregateLayoutKind::Option {
            payload: dst_payload,
            ..
        } = &dst_layout.kind
        else {
            return Err(refuse("option-dest-mismatch", &self.name));
        };
        let dst_holds_option = matches!(
            dst_payload.as_ref(),
            ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Option { .. },
                ..
            })
        );
        if !dst_holds_option
            && let LoweredValue::Physical {
                addr: src_addr,
                layout: ref src_layout,
                base_place: ref src_base,
            } = value
            && *src_layout != *dst_layout
            && let AggregateLayoutKind::Option {
                payload: src_payload,
                payload_offset: src_off,
                ..
            } = &src_layout.kind
        {
            let src_payload = src_payload.clone();
            let src_off = *src_off;
            let tag = self.load_option_tag(&mut cursor.insts, src_addr);
            let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
            let has_val = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);

            let some_bb = self.alloc_block();
            let none_bb = self.alloc_block();
            let done_bb = self.alloc_block();

            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Branch {
                    cond: has_val,
                    then_bb: some_bb,
                    then_args: vec![],
                    else_bb: none_bb,
                    else_args: vec![],
                },
            });

            let mut none_cursor = BlockCursor {
                cur_bb_id: none_bb,
                cur_bb_params: vec![],
                insts: vec![],
                block_vals: cursor.block_vals.clone(),
            };
            self.emit_mem_zero(&mut none_cursor.insts, out_addr, dst_layout.size);
            completed.push(Block {
                id: none_cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: none_cursor.cur_bb_params,
                insts: none_cursor.insts,
                term: Term::Jump {
                    target: done_bb,
                    args: vec![],
                },
            });

            let mut some_cursor = BlockCursor {
                cur_bb_id: some_bb,
                cur_bb_params: vec![],
                insts: vec![],
                block_vals: cursor.block_vals.clone(),
            };
            let inner = self.read_option_payload(
                src_addr,
                src_base.clone(),
                &src_payload,
                src_off,
                &mut some_cursor,
            )?;
            self.write_option_into_addr(
                out_addr,
                None,
                dst_layout,
                inner,
                &mut some_cursor,
                completed,
            )?;
            completed.push(Block {
                id: some_cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: some_cursor.cur_bb_params,
                insts: some_cursor.insts,
                term: Term::Jump {
                    target: done_bb,
                    args: vec![],
                },
            });

            cursor.cur_bb_id = done_bb;
            cursor.cur_bb_params = vec![];
            return Ok(());
        }
        self.write_option_into_addr(out_addr, None, dst_layout, value, cursor, completed)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_option_chain_link_into(
        &mut self,
        inner: LoweredValue,
        inner_repr: &ValueRepr,
        inner_ty: Option<TypeId>,
        link: &MirOptionChainLink,
        out_addr: ValId,
        dst_layout: &PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match link {
            MirOptionChainLink::Field(sym) => {
                let val = self.chain_field(inner, inner_ty, *sym, cursor)?;
                self.write_option_chain_result(out_addr, dst_layout, val, cursor, completed)
            }
            MirOptionChainLink::VariantField { variant, field } => {
                let val =
                    self.chain_variant_field(inner, inner_ty, *variant, *field, cursor, completed)?;
                self.write_option_chain_result(out_addr, dst_layout, val, cursor, completed)
            }
            MirOptionChainLink::Index(idx_op) => self.chain_index_into(
                inner, inner_repr, inner_ty, idx_op, out_addr, dst_layout, cursor, completed,
            ),
            MirOptionChainLink::Call { callee, args } => {
                let val = self.chain_call(inner, inner_ty, callee, args, cursor, completed)?;
                self.write_option_chain_result(out_addr, dst_layout, val, cursor, completed)
            }
        }
    }

    fn unbox_chain_layout(
        &self,
        kind: HandleKind,
        inner_ty: Option<TypeId>,
    ) -> Result<PhysicalLayout, LowerError> {
        let applied = inner_ty
            .and_then(|ty| peel_aliases(self.mir_ctx, ty))
            .and_then(|peeled| match self.types.get(peeled) {
                Type::Applied(_, args) => Some((peeled, args)),
                _ => None,
            });
        let repr = match (kind, applied) {
            (HandleKind::BoxedStruct(def), Some((peeled, args))) => {
                classify_struct_unboxed_applied(
                    self.mir_ctx,
                    peeled,
                    def,
                    args,
                    &self.name,
                    self.channel_handles,
                )?
            }
            (HandleKind::BoxedStruct(def), None) => {
                classify_struct_unboxed(self.mir_ctx, def, &self.name, self.channel_handles)?
            }
            (HandleKind::BoxedEnum(def), Some((peeled, args))) => classify_enum_unboxed_applied(
                self.mir_ctx,
                peeled,
                def,
                args,
                &self.name,
                self.channel_handles,
            )?,
            (HandleKind::BoxedEnum(def), None) => {
                classify_enum_unboxed(self.mir_ctx, def, &self.name, self.channel_handles)?
            }
            _ => return Err(refuse("option-chain-field", &self.name)),
        };
        match repr {
            ValueRepr::Physical(layout) => Ok(layout),
            _ => Err(refuse("option-chain-field", &self.name)),
        }
    }

    fn chain_field(
        &mut self,
        inner: LoweredValue,
        inner_ty: Option<TypeId>,
        sym: Symbol,
        cursor: &mut BlockCursor,
    ) -> Result<LoweredValue, LowerError> {
        let (addr, layout) = match inner {
            LoweredValue::Handle {
                ptr,
                kind: kind @ (HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)),
            } => (ptr, self.unbox_chain_layout(kind, inner_ty)?),
            LoweredValue::Physical { addr, layout, .. } => (addr, layout),
            _ => return Err(refuse("option-chain-field", &self.name)),
        };
        let (field_offset, field_repr) = match layout.kind {
            AggregateLayoutKind::Struct { fields, .. } | AggregateLayoutKind::Record(fields) => {
                let Some(field) = fields.into_iter().find(|f| f.name == sym) else {
                    return Err(refuse("place-projection-unknown-field", &self.name));
                };
                (field.offset, field.repr)
            }
            AggregateLayoutKind::Enum { variants, .. } => {
                self.resolve_enum_shared_field(&variants, sym)?
            }
            _ => return Err(refuse("option-chain-field", &self.name)),
        };
        let field_addr = self.emit_ptr_offset(&mut cursor.insts, addr, field_offset);
        Ok(self.load_from_addr(&mut cursor.insts, field_addr, &field_repr))
    }

    fn chain_variant_field(
        &mut self,
        inner: LoweredValue,
        inner_ty: Option<TypeId>,
        variant: radix_hir::DefId,
        field: Symbol,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let (addr, layout) = match inner {
            LoweredValue::Handle {
                ptr,
                kind: kind @ HandleKind::BoxedEnum(_),
            } => (ptr, self.unbox_chain_layout(kind, inner_ty)?),
            LoweredValue::Physical { addr, layout, .. } => (addr, layout),
            _ => return Err(refuse("option-chain-variant-field", &self.name)),
        };
        let AggregateLayoutKind::Enum { variants, .. } = layout.kind else {
            return Err(refuse("option-chain-variant-field", &self.name));
        };
        let (field_offset, field_repr) =
            self.project_enum_variant_field(addr, 0, &variants, variant, field, cursor, completed)?;
        let field_addr = self.emit_ptr_offset(&mut cursor.insts, addr, field_offset);
        Ok(self.load_from_addr(&mut cursor.insts, field_addr, &field_repr))
    }

    #[allow(clippy::too_many_arguments)]
    fn chain_index_into(
        &mut self,
        inner: LoweredValue,
        inner_repr: &ValueRepr,
        inner_ty: Option<TypeId>,
        idx_op: &MirOperand,
        out_addr: ValId,
        dst_layout: &PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match inner {
            LoweredValue::RuntimeArray { handle } => {
                let elem_repr = match inner_repr {
                    ValueRepr::RuntimeArray(info) => (*info.elem).clone(),
                    _ => return Err(refuse("option-chain-index", &self.name)),
                };
                let (idx_val, idx_info) =
                    self.lower_scalar_operand(idx_op, cursor, completed, None)?;
                if !idx_info.ty.is_int() {
                    return Err(refuse("non-int-array-index", &self.name));
                }
                let len_imp = self.imports.array_length();
                let live_len =
                    self.call_rt_import_val(&mut cursor.insts, len_imp, &[handle], Ty::I64);
                let in_bounds = self.emit_in_bounds(&mut cursor.insts, idx_val, idx_info, live_len);
                self.branch_chain_index(
                    in_bounds,
                    out_addr,
                    dst_layout,
                    cursor,
                    completed,
                    |this, ok_cursor, completed| {
                        let idx_i64 =
                            this.fit_extend(&mut ok_cursor.insts, idx_val, idx_info, Ty::I64);
                        let raw = this.emit_array_get(&mut ok_cursor.insts, handle, idx_i64);
                        let elem =
                            this.decode_array_elem_value(&mut ok_cursor.insts, raw, &elem_repr);
                        this.write_option_chain_result(
                            out_addr, dst_layout, elem, ok_cursor, completed,
                        )
                    },
                )
            }
            LoweredValue::Physical {
                addr,
                layout:
                    PhysicalLayout {
                        kind:
                            AggregateLayoutKind::BoundedArray {
                                elem,
                                elem_stride,
                                data_offset,
                                ..
                            },
                        ..
                    },
                ..
            } => {
                let (idx_val, idx_info) =
                    self.lower_scalar_operand(idx_op, cursor, completed, None)?;
                if !idx_info.ty.is_int() {
                    return Err(refuse("non-int-array-index", &self.name));
                }
                let live_len = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(live_len, Ty::I64)],
                    op: Op::Load {
                        addr,
                        offset: 0,
                        ty: Ty::I64,
                        flags: MemFlags::natural(),
                    },
                });
                let in_bounds = self.emit_in_bounds(&mut cursor.insts, idx_val, idx_info, live_len);
                self.branch_chain_index(
                    in_bounds,
                    out_addr,
                    dst_layout,
                    cursor,
                    completed,
                    |this, ok_cursor, completed| {
                        let idx_i64 =
                            this.fit_extend(&mut ok_cursor.insts, idx_val, idx_info, Ty::I64);
                        let stride_val = this.emit_const(
                            &mut ok_cursor.insts,
                            Constant::I64(i64::from(elem_stride)),
                        );
                        let scaled = this.alloc_val();
                        ok_cursor.insts.push(Inst {
                            results: vec![(scaled, Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Mul,
                                lhs: idx_i64,
                                rhs: stride_val,
                            },
                        });
                        let base_off = this.emit_const(
                            &mut ok_cursor.insts,
                            Constant::I64(i64::from(data_offset)),
                        );
                        let total_off = this.alloc_val();
                        ok_cursor.insts.push(Inst {
                            results: vec![(total_off, Ty::I64)],
                            op: Op::IntBin {
                                op: IntBinOp::Add,
                                lhs: scaled,
                                rhs: base_off,
                            },
                        });
                        let elem_addr = this.alloc_val();
                        ok_cursor.insts.push(Inst {
                            results: vec![(elem_addr, Ty::Ptr)],
                            op: Op::PtrAdd {
                                base: addr,
                                offset: total_off,
                            },
                        });
                        let val = this.load_from_addr(&mut ok_cursor.insts, elem_addr, &elem);
                        this.write_option_chain_result(
                            out_addr, dst_layout, val, ok_cursor, completed,
                        )
                    },
                )
            }
            LoweredValue::Handle {
                ptr: map_ptr,
                kind: HandleKind::Map | HandleKind::Ledger,
            } => {
                let (key_repr, val_repr) = self.chain_map_key_value_reprs(inner_ty)?;
                let raw_key =
                    self.lower_typed_operand(idx_op, cursor, completed, Some(&key_repr))?;
                let key = self.coerce_to_repr(raw_key, &key_repr, cursor, completed)?;
                let key_i64 = self.encode_handle_or_scalar_i64(key, &mut cursor.insts)?;
                let contains_imp = self.imports.map_contains();
                let found = self.call_rt_import_val(
                    &mut cursor.insts,
                    contains_imp,
                    &[map_ptr, key_i64],
                    Ty::I8,
                );
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, found, zero);
                self.branch_chain_index(
                    present,
                    out_addr,
                    dst_layout,
                    cursor,
                    completed,
                    |this, ok_cursor, completed| {
                        let get_imp = this.imports.map_get();
                        let raw = this.call_rt_import_val(
                            &mut ok_cursor.insts,
                            get_imp,
                            &[map_ptr, key_i64],
                            Ty::I64,
                        );
                        let val =
                            this.decode_array_elem_value(&mut ok_cursor.insts, raw, &val_repr);
                        this.write_option_chain_result(
                            out_addr, dst_layout, val, ok_cursor, completed,
                        )
                    },
                )
            }
            _ => Err(refuse("option-chain-index", &self.name)),
        }
    }

    fn emit_in_bounds(
        &mut self,
        insts: &mut Vec<Inst>,
        idx_val: ValId,
        idx_info: crate::ScalarInfo,
        live_len: ValId,
    ) -> ValId {
        if idx_info.ty == Ty::I128 {
            let len128 = self.emit_convert(insts, ConvertOp::ZExt, live_len, Ty::I128);
            if idx_info.is_signed_int() {
                let zero = self.emit_const(insts, Constant::I128(0));
                let non_neg = self.emit_cmp(insts, CmpOp::SGe, idx_val, zero);
                let lt_len = self.emit_cmp(insts, CmpOp::SLt, idx_val, len128);
                self.emit_bit(insts, BitOp::And, Ty::I8, non_neg, lt_len)
            } else {
                self.emit_cmp(insts, CmpOp::ULt, idx_val, len128)
            }
        } else {
            let idx_i64 = self.fit_extend(insts, idx_val, idx_info, Ty::I64);
            if idx_info.is_signed_int() {
                let zero = self.emit_const(insts, Constant::I64(0));
                let non_neg = self.emit_cmp(insts, CmpOp::SGe, idx_i64, zero);
                let lt_len = self.emit_cmp(insts, CmpOp::SLt, idx_i64, live_len);
                self.emit_bit(insts, BitOp::And, Ty::I8, non_neg, lt_len)
            } else {
                self.emit_cmp(insts, CmpOp::ULt, idx_i64, live_len)
            }
        }
    }

    fn chain_map_key_value_reprs(
        &self,
        inner_ty: Option<TypeId>,
    ) -> Result<(ValueRepr, ValueRepr), LowerError> {
        let Some(ty_id) = inner_ty.and_then(|t| peel_aliases(self.mir_ctx, t)) else {
            return Err(refuse("option-chain-map-value", &self.name));
        };
        let (key_ty, val_ty) = match self.types.get(ty_id) {
            Type::Map(k, v) | Type::Ledger(k, v) => (*k, *v),
            _ => return Err(refuse("option-chain-map-value", &self.name)),
        };
        let key_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(key_ty),
            &self.name,
            self.channel_handles,
        )?;
        let val_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(val_ty),
            &self.name,
            self.channel_handles,
        )?;
        Ok((key_repr, val_repr))
    }

    fn branch_chain_index<F>(
        &mut self,
        cond: ValId,
        out_addr: ValId,
        dst_layout: &PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        emit_hit: F,
    ) -> Result<(), LowerError>
    where
        F: FnOnce(&mut Self, &mut BlockCursor, &mut Vec<Block>) -> Result<(), LowerError>,
    {
        let ok_bb = self.alloc_block();
        let oob_bb = self.alloc_block();
        let done_bb = self.alloc_block();

        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond,
                then_bb: ok_bb,
                then_args: vec![],
                else_bb: oob_bb,
                else_args: vec![],
            },
        });

        let mut oob_cursor = BlockCursor {
            cur_bb_id: oob_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        self.emit_mem_zero(&mut oob_cursor.insts, out_addr, dst_layout.size);
        completed.push(Block {
            id: oob_cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: oob_cursor.cur_bb_params,
            insts: oob_cursor.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });

        let mut ok_cursor = BlockCursor {
            cur_bb_id: ok_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: cursor.block_vals.clone(),
        };
        emit_hit(self, &mut ok_cursor, completed)?;
        completed.push(Block {
            id: ok_cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: ok_cursor.cur_bb_params,
            insts: ok_cursor.insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![],
            },
        });

        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![];
        Ok(())
    }

    fn chain_call(
        &mut self,
        inner: LoweredValue,
        inner_ty: Option<TypeId>,
        callee: &MirCallee,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        match callee {
            MirCallee::Value(callee_op) => {
                let LoweredValue::Handle {
                    ptr: obj_ptr,
                    kind: HandleKind::Closure,
                } = inner
                else {
                    return Err(refuse("option-chain-call-non-closure", &self.name));
                };
                let func_ty = inner_ty
                    .or_else(|| self.peel_option_inner_ty(self.operand_type_id(callee_op)))
                    .ok_or_else(|| refuse("indirect-call-unknown-type", &self.name))?;
                let peeled = peel_aliases(self.mir_ctx, func_ty)
                    .ok_or_else(|| refuse("recursive-type-alias", &self.name))?;
                let peeled = match self.types.get(peeled) {
                    Type::Ref(_, t) => peel_aliases(self.mir_ctx, *t).unwrap_or(*t),
                    _ => peeled,
                };
                let Type::Func(func_sig) = self.types.get(peeled).clone() else {
                    return Err(refuse("indirect-call-non-function", &self.name));
                };
                let call_sig = CallSig::from_func_sig(
                    &func_sig,
                    self.mir_ctx,
                    self.channel_handles,
                    self.thread_arena,
                    &self.name,
                )?;
                if call_sig.err_repr.is_some() {
                    return Err(refuse("indirect-call-to-fallible-fn", &self.name));
                }
                let code_ptr = self.emit_load_ptr(&mut cursor.insts, obj_ptr, 0);
                let env_ptr = self.emit_load_ptr(&mut cursor.insts, obj_ptr, 8);
                self.invoke_option_chain_call(
                    CallTarget::Indirect {
                        code: code_ptr,
                        sig: call_sig.sig.clone(),
                    },
                    Some(env_ptr),
                    &call_sig.param_reprs,
                    &call_sig.param_by_ref,
                    &call_sig.ret_repr,
                    args,
                    cursor,
                    completed,
                )
            }
            MirCallee::Closure(closure) => {
                let (target, call_sig, env_ptr) =
                    self.resolve_closure_target(closure, cursor, completed)?;
                if call_sig.err_repr.is_some() {
                    return Err(refuse("indirect-call-to-fallible-fn", &self.name));
                }
                self.invoke_option_chain_call(
                    target,
                    Some(env_ptr),
                    &call_sig.param_reprs,
                    &call_sig.param_by_ref,
                    &call_sig.ret_repr,
                    args,
                    cursor,
                    completed,
                )
            }
            MirCallee::Function(fn_id) => {
                self.invoke_direct_chain_call(*fn_id, args, cursor, completed)
            }
            MirCallee::Definition { source, type_args } => {
                let fn_id = closures::resolve_definition_callee(
                    *source,
                    type_args,
                    args,
                    self.def_index,
                    self.fn_map,
                    self,
                )?;
                self.invoke_direct_chain_call(fn_id, args, cursor, completed)
            }
        }
    }

    fn invoke_direct_chain_call(
        &mut self,
        fn_id: radix_mir::MirFunctionId,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let callee_sig = self
            .fn_map
            .get(&fn_id)
            .ok_or(LowerError::UnknownFunction(fn_id))?
            .clone();
        if callee_sig.err_repr.is_some() {
            return Err(refuse("direct-call-to-fallible-fn", &self.name));
        }
        self.invoke_option_chain_call(
            CallTarget::Direct {
                func: callee_sig.lir_id,
            },
            None,
            &callee_sig.param_reprs,
            &callee_sig.param_by_ref,
            &callee_sig.ret_repr,
            args,
            cursor,
            completed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn invoke_option_chain_call(
        &mut self,
        target: CallTarget,
        env_ptr: Option<ValId>,
        param_reprs: &[ValueRepr],
        param_by_ref: &[bool],
        ret_repr: &ValueRepr,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let (mut lir_args, writebacks) = match env_ptr {
            Some(env) => {
                self.build_env_call_args(env, args, param_reprs, param_by_ref, cursor, completed)?
            }
            None => {
                crate::lower_call_args(self, args, param_reprs, param_by_ref, cursor, completed)?
            }
        };
        let out_slot = match ret_repr {
            ValueRepr::Physical(layout) => {
                let slot = self.alloc_out_layout_slot(layout.size, layout.align);
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                lir_args.push(addr);
                Some((slot, layout.clone()))
            }
            _ => None,
        };
        let mut results = Vec::new();
        match ret_repr {
            ValueRepr::Scalar(r) => results.push((self.alloc_val(), r.ty)),
            ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => {
                results.push((self.alloc_val(), Ty::Ptr));
            }
            ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Physical(_) => {}
        }
        let ret_val = results.first().map(|(v, _)| *v);
        self.emit_call_inst(cursor, target, results, lir_args);
        self.apply_mut_ref_writebacks(&writebacks, cursor, completed)?;
        match (ret_repr, ret_val, out_slot) {
            (ValueRepr::Void | ValueRepr::Never, _, _) => Ok(LoweredValue::Void),
            (ValueRepr::Nil, _, _) => Ok(LoweredValue::Nil),
            (ValueRepr::Scalar(info), Some(rv), _) => Ok(LoweredValue::Scalar(rv, *info)),
            (ValueRepr::RuntimeArray(_), Some(rv), _) => {
                Ok(LoweredValue::RuntimeArray { handle: rv })
            }
            (ValueRepr::Handle(kind), Some(rv), _) => Ok(LoweredValue::Handle {
                ptr: rv,
                kind: *kind,
            }),
            (ValueRepr::Physical(_), _, Some((slot, layout))) => {
                let addr = self.emit_stack_addr(&mut cursor.insts, slot);
                Ok(LoweredValue::Physical {
                    addr,
                    layout,
                    base_place: None,
                })
            }
            _ => Err(refuse("option-chain-call-result", &self.name)),
        }
    }
}

fn repr_placeholder_for_value(val: &LoweredValue) -> &'static ValueRepr {
    match val {
        LoweredValue::Void => &ValueRepr::Void,
        LoweredValue::Nil => &ValueRepr::Nil,
        _ => &ValueRepr::Never,
    }
}

#[cfg(test)]
#[path = "option_chain_test.rs"]
mod tests;
