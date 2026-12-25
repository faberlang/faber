//! Short-circuiting optional-chain (`MirOptionOp::Chain`) lowering.
//!
//! When the base operand is `nil` or has option tag `0`, the destination `Option`
//! slot is zeroed and the link (including any index or call arguments) is skipped.
//! Otherwise the payload is unwrapped, the link is applied, and optional results
//! are flattened into the destination `Option` layout.

use crate::aggregate::LoweredValue;
use crate::closures::{self, CallSig, CallTarget};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, VariantLayout,
    classify_enum_unboxed, classify_enum_unboxed_applied, classify_repr_with_channels,
    classify_struct_unboxed, classify_struct_unboxed_applied, peel_aliases, peel_applied_nominal,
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
            base_place: crate::aggregate::PhysicalOrigin::FreshSlot(out_slot),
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
                crate::aggregate::PhysicalOrigin::Unknown,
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
        self.write_option_into_addr(
            out_addr,
            crate::aggregate::PhysicalOrigin::Unknown,
            dst_layout,
            value,
            cursor,
            completed,
        )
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
                let val = self.chain_field(inner, inner_ty, *sym, cursor, completed)?;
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
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        if self.is_message_sym(sym) {
            match &inner {
                LoweredValue::Handle {
                    kind: HandleKind::Text,
                    ..
                } => return Ok(inner),
                LoweredValue::Handle {
                    ptr,
                    kind: HandleKind::Ascii,
                } => {
                    let imp = self.imports.text_from_ascii();
                    let text_ptr =
                        self.call_rt_import_val(&mut cursor.insts, imp, &[*ptr], Ty::Ptr);
                    return Ok(LoweredValue::Handle {
                        ptr: text_ptr,
                        kind: HandleKind::Text,
                    });
                }
                _ => {}
            }
        }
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
            AggregateLayoutKind::Enum { def, variants, .. } => {
                match self.resolve_enum_shared_field(&variants, sym) {
                    Ok(found) => found,
                    Err(_) if self.is_fault_enum_message_sym(&variants, sym) => {
                        return self
                            .emit_fault_enum_message(addr, def, &variants, cursor, completed);
                    }
                    Err(err) => return Err(err),
                }
            }
            AggregateLayoutKind::Union {
                payload_offset,
                members,
            } if self.is_message_sym(sym) => {
                return self.emit_fault_union_message(
                    addr,
                    payload_offset,
                    &members,
                    cursor,
                    completed,
                );
            }
            _ => return Err(refuse("option-chain-field", &self.name)),
        };
        let field_addr = self.emit_ptr_offset(&mut cursor.insts, addr, field_offset);
        Ok(self.load_from_addr(&mut cursor.insts, field_addr, &field_repr))
    }

    fn emit_fault_union_message(
        &mut self,
        addr: ValId,
        payload_offset: u32,
        members: &[crate::layout::UnionMemberLayout],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
        let done_bb = self.alloc_block();
        let join_val = self.alloc_val();
        let saved_vals = cursor.block_vals.clone();
        let mut matched_any = false;
        for m in members {
            let member_msg_kind = match &m.repr {
                ValueRepr::Handle(HandleKind::Text) => Some(0u8),
                ValueRepr::Handle(HandleKind::Ascii) => Some(1u8),
                ValueRepr::Physical(PhysicalLayout {
                    kind: AggregateLayoutKind::Enum { def, variants, .. },
                    ..
                }) if self.is_fault_enum_variants(variants) => {
                    let _ = def;
                    Some(2u8)
                }
                _ => None,
            };
            let Some(kind) = member_msg_kind else {
                continue;
            };
            matched_any = true;
            cursor.block_vals = saved_vals.clone();
            let expected = self.emit_const(&mut cursor.insts, Constant::I32(m.tag));
            let is_hit = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected);
            let hit_bb = self.alloc_block();
            let next_bb = self.alloc_block();
            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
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
            let payload = self.read_option_payload(
                addr,
                crate::aggregate::PhysicalOrigin::Unknown,
                &m.repr,
                payload_offset,
                &mut hit_cursor,
            )?;
            let text_ptr = match (kind, payload) {
                (0, LoweredValue::Handle { ptr, .. }) => ptr,
                (1, LoweredValue::Handle { ptr, .. }) => {
                    let imp = self.imports.text_from_ascii();
                    self.call_rt_import_val(&mut hit_cursor.insts, imp, &[ptr], Ty::Ptr)
                }
                (
                    2,
                    LoweredValue::Physical {
                        addr: e_addr,
                        layout:
                            PhysicalLayout {
                                kind: AggregateLayoutKind::Enum { def, variants, .. },
                                ..
                            },
                        ..
                    },
                ) => {
                    let LoweredValue::Handle { ptr, .. } = self.emit_fault_enum_message(
                        e_addr,
                        def,
                        &variants,
                        &mut hit_cursor,
                        completed,
                    )?
                    else {
                        return Err(refuse("option-chain-field", &self.name));
                    };
                    ptr
                }
                _ => return Err(refuse("option-chain-field", &self.name)),
            };
            completed.push(Block {
                id: hit_cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: hit_cursor.cur_bb_params,
                insts: hit_cursor.insts,
                term: Term::Jump {
                    target: done_bb,
                    args: vec![text_ptr],
                },
            });
            cursor.cur_bb_id = next_bb;
            cursor.cur_bb_params = vec![];
            cursor.insts = vec![];
        }
        if !matched_any {
            return Err(refuse("place-projection-unknown-field", &self.name));
        }
        let always = self.emit_const(&mut cursor.insts, Constant::I8(1));
        self.emit_message_trap_branch(
            cursor,
            completed,
            always,
            "unknown fault carrier",
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
            radix_lir::TrapKind::ProgramLogic,
        );
        let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Jump {
                target: done_bb,
                args: vec![null_ptr],
            },
        });
        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![(join_val, Ty::Ptr)];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals;
        Ok(LoweredValue::Handle {
            ptr: join_val,
            kind: HandleKind::Text,
        })
    }

    /// Return `true` when `sym` is a fault message projection (`nuntius` or `message`).
    pub(crate) fn is_message_sym(&self, sym: Symbol) -> bool {
        self.interner
            .is_some_and(|i| matches!(i.resolve(sym), "nuntius" | "message"))
    }

    /// Return `true` when any variant in `variants` is a registered built-in fault carrier.
    pub(crate) fn is_fault_enum_variants(&self, variants: &[VariantLayout]) -> bool {
        variants.iter().any(|v| {
            self.mir_ctx
                .display_names
                .get(&v.def)
                .and_then(|qname| qname.split_once('.'))
                .is_some_and(|(family, variant)| {
                    radix_runtime_contract::trap::Trap::carrier_text(family, variant, "", "")
                        .is_some()
                })
        })
    }

    /// Return `true` when `sym` projects a synthetic `.nuntius`/`.message` on a fault enum.
    pub(crate) fn is_fault_enum_message_sym(
        &self,
        variants: &[VariantLayout],
        sym: Symbol,
    ) -> bool {
        self.is_message_sym(sym) && self.is_fault_enum_variants(variants)
    }

    /// Emit a tag-dispatch yielding the bare trap sentence (`HandleKind::Text`) for a fault enum.
    pub(crate) fn emit_fault_enum_message(
        &mut self,
        addr: ValId,
        def: radix_hir::DefId,
        variants: &[VariantLayout],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
        let done_bb = self.alloc_block();
        let join_val = self.alloc_val();
        let saved_vals = cursor.block_vals.clone();
        for v in variants {
            let Some((family, variant)) = self
                .mir_ctx
                .display_names
                .get(&v.def)
                .and_then(|qname| qname.split_once('.'))
            else {
                continue;
            };
            let (from, to) = if family == "ConversioFault" {
                ("textus", "numerus")
            } else {
                ("", "")
            };
            let Some(msg) =
                radix_runtime_contract::trap::Trap::carrier_text(family, variant, from, to)
            else {
                continue;
            };
            cursor.block_vals = saved_vals.clone();
            let expected = self.emit_const(&mut cursor.insts, Constant::I32(v.tag));
            let is_hit = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected);
            let hit_bb = self.alloc_block();
            let next_bb = self.alloc_block();
            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Branch {
                    cond: is_hit,
                    then_bb: hit_bb,
                    then_args: vec![],
                    else_bb: next_bb,
                    else_args: vec![],
                },
            });
            let mut hit_insts = Vec::new();
            let data_id = self.data.intern_text(&msg);
            let ptr = self.emit_data_addr(&mut hit_insts, data_id);
            completed.push(Block {
                id: hit_bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts: hit_insts,
                term: Term::Jump {
                    target: done_bb,
                    args: vec![ptr],
                },
            });
            cursor.cur_bb_id = next_bb;
            cursor.cur_bb_params = vec![];
            cursor.insts = vec![];
        }
        let _ = def;
        let always = self.emit_const(&mut cursor.insts, Constant::I8(1));
        self.emit_message_trap_branch(
            cursor,
            completed,
            always,
            "unknown fault carrier",
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
            radix_lir::TrapKind::ProgramLogic,
        );
        let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Jump {
                target: done_bb,
                args: vec![null_ptr],
            },
        });
        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![(join_val, Ty::Ptr)];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals;
        Ok(LoweredValue::Handle {
            ptr: join_val,
            kind: HandleKind::Text,
        })
    }

    /// Check `valor ⊨ target_ty`, matching both `TAG_STRUCT` (`VALOR_CLASS_GENUS`) and
    /// declaration-ordered `TAG_LEDGER`/`TAG_MAP` boxed structs produced by `box_struct_fields_to_valor`.
    pub(crate) fn emit_value_type_check_structural(
        &mut self,
        val_ptr: ValId,
        target_ty: TypeId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        depth: u8,
    ) -> Result<ValId, LowerError> {
        let Some(peeled) = peel_aliases(self.mir_ctx, target_ty) else {
            return Err(refuse("runtime-call-type-check", &self.name));
        };
        let struct_def = match self.types.get(peeled) {
            Type::Struct(def) => Some(*def),
            Type::Applied(..) => match self.types.get(peel_applied_nominal(self.mir_ctx, peeled)) {
                Type::Struct(def) => Some(*def),
                _ => None,
            },
            _ => None,
        };
        let (Some(def), Some(interner), Some(field_map)) = (
            struct_def,
            self.interner,
            struct_def.and_then(|d| self.mir_ctx.struct_fields.get(&d).cloned()),
        ) else {
            return self.emit_value_type_check(val_ptr, target_ty, &mut cursor.insts);
        };
        if depth >= 8 || field_map.is_empty() {
            return self.emit_value_type_check(val_ptr, target_ty, &mut cursor.insts);
        }
        let field_order = self
            .mir_ctx
            .struct_field_order
            .get(&def)
            .cloned()
            .unwrap_or_else(|| field_map.keys().copied().collect());
        let json_keys = self.mir_ctx.json_struct_field_keys.get(&def).cloned();
        let fields_info: Vec<(String, TypeId)> = field_order
            .into_iter()
            .filter_map(|sym| {
                let fty = field_map.get(&sym)?.semantic_id();
                let key = json_keys
                    .as_ref()
                    .and_then(|jk| jk.get(&sym))
                    .cloned()
                    .unwrap_or_else(|| interner.resolve(sym).to_owned());
                Some((key, fty))
            })
            .collect();

        // Fall back to `VALOR_CLASS_GENUS` when any field type is uninstantiated or has no
        // dynamic `valor` class check (e.g. generic `Box<T>` whose field table still holds `T`).
        let all_checkable = fields_info.iter().all(|(_, fty)| {
            let check_ty = peel_aliases(self.mir_ctx, *fty)
                .and_then(|p| match self.types.get(p) {
                    Type::Option(inner) => Some(*inner),
                    _ => Some(p),
                })
                .unwrap_or(*fty);
            self.value_class_for_type(check_ty).is_some()
        });
        if !all_checkable {
            return self.emit_value_type_check(val_ptr, target_ty, &mut cursor.insts);
        }

        let is_genus = self.emit_value_type_check(val_ptr, target_ty, &mut cursor.insts)?;
        let done_bb = self.alloc_block();
        let check_tab_bb = self.alloc_block();
        let check_fields_bb = self.alloc_block();
        let join_val = self.alloc_val();
        let saved = cursor.block_vals.clone();
        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: is_genus,
                then_bb: done_bb,
                then_args: vec![one],
                else_bb: check_tab_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = check_tab_bb;
        cursor.block_vals = saved.clone();
        let tab_cls = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(radix_abi::VALOR_CLASS_TABULA).unwrap_or(8)),
        );
        let zero32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let is_imp = self.imports.value_is();
        let is_tab = self.call_rt_import_val(
            &mut cursor.insts,
            is_imp,
            &[val_ptr, tab_cls, zero32],
            Ty::I8,
        );
        let zero8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: vec![],
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Branch {
                cond: is_tab,
                then_bb: check_fields_bb,
                then_args: vec![],
                else_bb: done_bb,
                else_args: vec![zero8],
            },
        });

        cursor.cur_bb_id = check_fields_bb;
        cursor.block_vals = saved.clone();
        let tk = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(radix_abi::VALUE_KIND_TEXT).unwrap_or(14)),
        );
        let vk = self.emit_const(
            &mut cursor.insts,
            Constant::I32(i32::try_from(radix_abi::VALUE_KIND_VALOR).unwrap_or(0)),
        );
        let new_imp = self.imports.map_new();
        let fb = self.call_rt_import_val(&mut cursor.insts, new_imp, &[tk, vk], Ty::Ptr);
        let gmap_imp = self.imports.value_get_map_or();
        let mp = self.call_rt_import_val(&mut cursor.insts, gmap_imp, &[val_ptr, fb], Ty::Ptr);
        let mut matched_cnt = self.emit_const(&mut cursor.insts, Constant::I64(0));
        let one64 = self.emit_const(&mut cursor.insts, Constant::I64(1));
        for (key, fty) in fields_info {
            let opt_inner = peel_aliases(self.mir_ctx, fty).and_then(|p| match self.types.get(p) {
                Type::Option(inner) => Some(*inner),
                _ => None,
            });
            let key_id = self.data.intern_text(&key);
            let key_ptr = self.emit_data_addr(&mut cursor.insts, key_id);
            let key_w = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, key_ptr, Ty::I64);
            let has_imp = self.imports.map_contains();
            let has = self.call_rt_import_val(&mut cursor.insts, has_imp, &[mp, key_w], Ty::I8);
            let present_bb = self.alloc_block();
            let absent_bb = self.alloc_block();
            let next_bb = self.alloc_block();
            let f_saved = cursor.block_vals.clone();
            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Branch {
                    cond: has,
                    then_bb: present_bb,
                    then_args: vec![],
                    else_bb: absent_bb,
                    else_args: vec![],
                },
            });
            cursor.cur_bb_id = absent_bb;
            cursor.block_vals = f_saved.clone();
            if opt_inner.is_some() {
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: vec![],
                    term: Term::Jump {
                        target: next_bb,
                        args: vec![matched_cnt],
                    },
                });
            } else {
                let z = self.emit_const(&mut cursor.insts, Constant::I8(0));
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: vec![],
                    insts: std::mem::take(&mut cursor.insts),
                    term: Term::Jump {
                        target: done_bb,
                        args: vec![z],
                    },
                });
            }
            cursor.cur_bb_id = present_bb;
            cursor.block_vals = f_saved.clone();
            let mget = self.imports.map_get();
            let raw = self.call_rt_import_val(&mut cursor.insts, mget, &[mp, key_w], Ty::I64);
            let fvp = self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, raw, Ty::Ptr);
            let f_ok = if let Some(inner_ty) = opt_inner {
                let nil_cls = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(i32::try_from(radix_abi::VALOR_CLASS_NIHIL).unwrap_or(1)),
                );
                let z32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let is_imp = self.imports.value_is();
                let is_nil = self.call_rt_import_val(
                    &mut cursor.insts,
                    is_imp,
                    &[fvp, nil_cls, z32],
                    Ty::I8,
                );
                let inner_ok = self.emit_value_type_check_structural(
                    fvp,
                    inner_ty,
                    cursor,
                    completed,
                    depth + 1,
                )?;
                self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, is_nil, inner_ok)
            } else {
                self.emit_value_type_check_structural(fvp, fty, cursor, completed, depth + 1)?
            };
            let inc = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(inc, Ty::I64)],
                op: Op::IntBin {
                    op: IntBinOp::Add,
                    lhs: matched_cnt,
                    rhs: one64,
                },
            });
            let z = self.emit_const(&mut cursor.insts, Constant::I8(0));
            completed.push(Block {
                id: cursor.cur_bb_id,
                hint: BlockHint::Normal,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Branch {
                    cond: f_ok,
                    then_bb: next_bb,
                    then_args: vec![inc],
                    else_bb: done_bb,
                    else_args: vec![z],
                },
            });
            matched_cnt = self.alloc_val();
            cursor.cur_bb_id = next_bb;
            cursor.cur_bb_params = vec![(matched_cnt, Ty::I64)];
            cursor.insts = vec![];
            cursor.block_vals = f_saved;
        }
        let len_imp = self.imports.map_length();
        let actual_len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[mp], Ty::I64);
        let exact = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, actual_len, matched_cnt);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: std::mem::take(&mut cursor.cur_bb_params),
            insts: std::mem::take(&mut cursor.insts),
            term: Term::Jump {
                target: done_bb,
                args: vec![exact],
            },
        });
        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![(join_val, Ty::I8)];
        cursor.insts = vec![];
        cursor.block_vals = saved;
        Ok(join_val)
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
                    self.lower_chain_array_index(idx_op, cursor, completed)?;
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
                    self.lower_chain_array_index(idx_op, cursor, completed)?;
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

    fn lower_chain_array_index(
        &mut self,
        idx_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, crate::ScalarInfo), LowerError> {
        let val = self.lower_typed_operand(idx_op, cursor, completed, None)?;
        let i64_info = crate::ScalarInfo {
            ty: Ty::I64,
            policy: crate::ScalarPolicy::TrappingSigned,
            bit_width: 64,
        };
        match val {
            LoweredValue::Scalar(v, info) if info.ty.is_int() => Ok((v, info)),
            LoweredValue::Physical { addr, layout, .. }
                if crate::wide::wide_spec(&layout).is_some() =>
            {
                let v = self.narrow_wide_to_scalar(addr, i64_info, None, cursor, completed)?;
                Ok((v, i64_info))
            }
            _ => Err(refuse("non-int-array-index", &self.name)),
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
                    base_place: crate::aggregate::PhysicalOrigin::FreshSlot(slot),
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
