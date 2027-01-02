//! Lowering for `regex`, `match`, `set<T>`, `ledger<K, V>`, `ranged-array`, bounded text
//! checks, and arena-boxed recursive nominal `struct`/`enum` values.
//!
//! Kept in a dedicated module beside `collections.rs` and `runtime.rs` so core lowering
//! files stay modular and conflict-free.

use crate::aggregate::{LoweredValue, ResolvedPlace};
use crate::collections::{bool_info, i64_info};
use crate::layout::{
    AggregateLayoutKind, HandleKind, PhysicalLayout, ValueRepr, classify_enum_unboxed,
    classify_repr_with_channels, classify_struct_unboxed, peel_aliases,
};
use crate::runtime::{DisplayCtx, holds_dynamic_data};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarPolicy, refuse};
use radix_lexer::Symbol;
use radix_lir::{
    Block, BlockHint, CmpOp, Constant, ConvertOp, Inst, IntBinOp, MemFlags, Op, Term, TrapKind, Ty,
    ValId,
};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBinOp, MirCollectionOp, MirConversion,
    MirOperand, MirPlace, MirType,
};
use radix_types::{IndexExpr, Primitive, Type, TypeId};

impl FnLowerer<'_> {
    // -----------------------------------------------------------------------
    // Regex & Match
    // -----------------------------------------------------------------------

    /// Materialize a `MirConstant::Regex { pattern, flags }` into a compiled `HandleKind::Regex`.
    pub(crate) fn lower_regex_constant(
        &mut self,
        pattern: Symbol,
        flags: Option<Symbol>,
        insts: &mut Vec<Inst>,
    ) -> Result<LoweredValue, LowerError> {
        let Some(interner) = self.mir_ctx.interner.as_interner() else {
            return Err(refuse("constant-regex-needs-interner", &self.name));
        };
        let pat = interner.resolve(pattern);
        let mapped: String = flags
            .map(|f| interner.resolve(f))
            .into_iter()
            .flat_map(str::chars)
            .filter(|ch| matches!(ch, 'i' | 'm' | 's' | 'u' | 'U' | 'x'))
            .collect();
        let full = if mapped.is_empty() {
            pat.to_owned()
        } else {
            format!("(?{mapped}){pat}")
        };
        let data_id = self.data.intern_text(&full);
        let pat_ptr = self.emit_data_addr(insts, data_id);
        let imp = self.imports.regex_literal();
        let compiled = self.call_rt_import_val(insts, imp, &[pat_ptr], Ty::Ptr);
        Ok(LoweredValue::Handle {
            ptr: compiled,
            kind: HandleKind::Regex,
        })
    }

    /// Lower `MirCollectionOp` on a `HandleKind::Regex` receiver.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_regex_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        regex_ptr: ValId,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::RegexMatches => {
                let [_, text_op] = args else {
                    return Err(refuse("runtime-call-regex", &self.name));
                };
                let text = self.lower_text_arg(text_op, cursor, completed)?;
                let imp = self.imports.regex_matches();
                let matched =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[regex_ptr, text], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(matched, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::RegexFind => {
                let [_, text_op] = args else {
                    return Err(refuse("runtime-call-regex", &self.name));
                };
                let text = self.lower_text_arg(text_op, cursor, completed)?;
                let imp = self.imports.regex_find();
                let found =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[regex_ptr, text], Ty::Ptr);
                self.write_opt_from_nullable_handle(
                    destination,
                    found,
                    HandleKind::Match,
                    return_ty,
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::RegexFindAll => {
                let [_, text_op] = args else {
                    return Err(refuse("runtime-call-regex", &self.name));
                };
                let text = self.lower_text_arg(text_op, cursor, completed)?;
                let imp = self.imports.regex_find_all();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[regex_ptr, text], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray {
                        handle: out,
                        info: crate::layout::RuntimeArrayInfo::from_elem(ValueRepr::Handle(
                            HandleKind::Match,
                        )),
                    },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::RegexSplit => {
                let [_, text_op] = args else {
                    return Err(refuse("runtime-call-regex", &self.name));
                };
                let text = self.lower_text_arg(text_op, cursor, completed)?;
                let imp = self.imports.regex_split();
                let out =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[regex_ptr, text], Ty::Ptr);
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray {
                        handle: out,
                        info: crate::layout::RuntimeArrayInfo::from_elem(ValueRepr::Handle(
                            HandleKind::Text,
                        )),
                    },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::RegexReplace => {
                let [_, text_op, repl_op] = args else {
                    return Err(refuse("runtime-call-regex", &self.name));
                };
                let text = self.lower_text_arg(text_op, cursor, completed)?;
                let repl = self.lower_text_arg(repl_op, cursor, completed)?;
                let imp = self.imports.regex_replace();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[regex_ptr, text, repl],
                    Ty::Ptr,
                );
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
            MirCollectionOp::RegexReplaceEach => {
                let [_, text_op, repls_op] = args else {
                    return Err(refuse("runtime-call-regex", &self.name));
                };
                let text = self.lower_text_arg(text_op, cursor, completed)?;
                let repls = self.lower_typed_operand(repls_op, cursor, completed, None)?;
                let LoweredValue::RuntimeArray {
                    handle: repls_ptr, ..
                } = repls
                else {
                    return Err(refuse("runtime-call-regex", &self.name));
                };
                let imp = self.imports.regex_replace_each();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[regex_ptr, text, repls_ptr],
                    Ty::Ptr,
                );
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
            _ => Err(refuse("runtime-call-regex", &self.name)),
        }
    }

    /// Lower `MirCollectionOp` on a `HandleKind::Match` receiver.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_match_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        match_ptr: ValId,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        match op {
            MirCollectionOp::MatchText => {
                let imp = self.imports.match_text();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[match_ptr], Ty::Ptr);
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
            MirCollectionOp::MatchStart => {
                let imp = self.imports.match_start();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[match_ptr], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::MatchEnd => {
                let imp = self.imports.match_end();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[match_ptr], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(out, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::MatchGroup => {
                let [_, idx_op] = args else {
                    return Err(refuse("runtime-call-match", &self.name));
                };
                let idx = self.lower_i64_arg(idx_op, cursor, completed)?;
                let imp = self.imports.match_group();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[match_ptr, idx], Ty::Ptr);
                self.write_opt_from_nullable_handle(
                    destination,
                    ptr,
                    HandleKind::Text,
                    return_ty,
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::MatchNamed => {
                let [_, name_op] = args else {
                    return Err(refuse("runtime-call-match", &self.name));
                };
                let name = self.lower_text_arg(name_op, cursor, completed)?;
                let imp = self.imports.match_named();
                let ptr =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[match_ptr, name], Ty::Ptr);
                self.write_opt_from_nullable_handle(
                    destination,
                    ptr,
                    HandleKind::Text,
                    return_ty,
                    cursor,
                    completed,
                )
            }
            _ => Err(refuse("runtime-call-match", &self.name)),
        }
    }

    /// Lower `MirCollectionOp::TextEscape` on a text receiver.
    pub(crate) fn lower_text_escape_op(
        &mut self,
        destination: &Option<MirPlace>,
        text_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let imp = self.imports.text_escape();
        let out = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::Ptr);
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

    fn write_opt_from_nullable_handle(
        &mut self,
        destination: &Option<MirPlace>,
        ptr: ValId,
        kind: HandleKind,
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(dst_place) = destination else {
            return Ok(());
        };
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        let dst_repr = match &dst {
            ResolvedPlace::Physical { layout, .. } => ValueRepr::Physical(layout.clone()),
            ResolvedPlace::HandleSlot { kind: k, .. } => ValueRepr::Handle(*k),
            _ => classify_repr_with_channels(
                self.mir_ctx,
                return_ty,
                &self.name,
                self.channel_handles,
            )?,
        };
        let ValueRepr::Physical(PhysicalLayout {
            kind: AggregateLayoutKind::Option { payload_offset, .. },
            size,
            ..
        }) = dst_repr
        else {
            return self.write_resolved_place(
                dst,
                LoweredValue::Handle { ptr, kind },
                cursor,
                completed,
            );
        };
        let ResolvedPlace::Physical { addr: dst_addr, .. } = dst else {
            return Err(refuse("runtime-call-regex", &self.name));
        };
        let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
        let is_some = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, ptr, null_ptr);
        self.emit_mem_zero(&mut cursor.insts, dst_addr, size);
        let some_blk = self.alloc_block();
        let done_blk = self.alloc_block();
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
                cond: is_some,
                then_bb: some_blk,
                then_args: vec![],
                else_bb: done_blk,
                else_args: vec![],
            },
        });
        let mut some_insts = Vec::new();
        let one = self.emit_const(&mut some_insts, Constant::I8(1));
        some_insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: dst_addr,
                offset: 0,
                val: one,
                flags: MemFlags::natural(),
            },
        });
        let off_i32 = i32::try_from(payload_offset).unwrap_or(0);
        let (store_addr, store_off) = if i32::try_from(payload_offset).is_ok() {
            (dst_addr, off_i32)
        } else {
            (
                self.emit_ptr_offset(&mut some_insts, dst_addr, payload_offset),
                0,
            )
        };
        some_insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr: store_addr,
                offset: store_off,
                val: ptr,
                flags: MemFlags::natural(),
            },
        });
        completed.push(Block {
            id: some_blk,
            hint: BlockHint::Normal,
            params: vec![],
            insts: some_insts,
            term: Term::Jump {
                target: done_blk,
                args: vec![],
            },
        });
        cursor.cur_bb_id = done_blk;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        cursor.block_vals = old_vals;
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Set<T> and Ledger<K, V>
    // -----------------------------------------------------------------------

    /// Lower `MirAggregateKind::Set` into a `HandleKind::Set` via `SYMBOL_SET_NEW` / `SYMBOL_SET_ADD`.
    pub(crate) fn lower_set_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(peeled) = peel_aliases(self.mir_ctx, aggregate.ty.semantic_id()) else {
            return Err(refuse("recursive-type-alias", &self.name));
        };
        let Type::Set(elem_ty) = self.types.get(peeled) else {
            return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
        };
        let elem_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(*elem_ty),
            &self.name,
            self.channel_handles,
        )?;
        let e_kind = self.emit_const(
            &mut cursor.insts,
            Constant::I32(
                i32::try_from(crate::ad_routes::container_abi_value_kind(&elem_repr)).unwrap_or(0),
            ),
        );
        let new_imp = self.imports.set_new();
        let mut handle = self.call_rt_import_val(&mut cursor.insts, new_imp, &[e_kind], Ty::Ptr);
        handle = self.maybe_attach_key_desc_ext(handle, Some(*elem_ty), &elem_repr, cursor);

        match &aggregate.fields {
            MirAggregateFields::Ordered(items) => {
                for item in items {
                    let MirAggregateItem::Operand(op) = item else {
                        return Err(refuse("set-spread", &self.name));
                    };
                    let val = self.lower_typed_operand(op, cursor, completed, Some(&elem_repr))?;
                    let encoded =
                        self.encode_array_elem_value(val, &elem_repr, cursor, completed)?;
                    let add_imp = self.imports.set_add();
                    handle = self.call_rt_import_val(
                        &mut cursor.insts,
                        add_imp,
                        &[handle, encoded],
                        Ty::Ptr,
                    );
                }
            }
            MirAggregateFields::Named(items) if items.is_empty() => {}
            _ => return Err(refuse("aggregate-construct-kind-mismatch", &self.name)),
        }

        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        self.write_resolved_place(
            dest,
            LoweredValue::Handle {
                ptr: handle,
                kind: HandleKind::Set,
            },
            cursor,
            completed,
        )
    }

    fn prepare_set_key(
        &mut self,
        handle: ValId,
        item: &MirOperand,
        key_info: Option<&(radix_types::TypeId, ValueRepr)>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(ValId, ValId), LowerError> {
        let Some((ty, repr)) = key_info else {
            let value = self.lower_typed_operand(item, cursor, completed, None)?;
            return Ok((
                self.encode_handle_or_scalar_i64(value, &mut cursor.insts)?,
                handle,
            ));
        };
        let handle = self.maybe_attach_key_desc_ext(handle, Some(*ty), repr, cursor);
        let value = self.lower_typed_operand(item, cursor, completed, Some(repr))?;
        let encoded = self.encode_array_elem_value(value, repr, cursor, completed)?;
        Ok((encoded, handle))
    }

    /// Lower `MirCollectionOp` on a `HandleKind::Set` receiver.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_set_collection_op(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirCollectionOp,
        recv_op: &MirOperand,
        set_ptr: ValId,
        args: &[MirOperand],
        return_ty: MirType,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let key_info = self.container_key_info(recv_op)?;
        match op {
            MirCollectionOp::Length => {
                let imp = self.imports.map_length();
                let len = self.call_rt_import_val(&mut cursor.insts, imp, &[set_ptr], Ty::I64);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(len, i64_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::IsEmpty => {
                let imp = self.imports.map_is_empty();
                let empty = self.call_rt_import_val(&mut cursor.insts, imp, &[set_ptr], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(empty, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Append => {
                let [_, item_op] = args else {
                    return Err(refuse("runtime-call-set", &self.name));
                };
                let (encoded, ptr) =
                    self.prepare_set_key(set_ptr, item_op, key_info.as_ref(), cursor, completed)?;
                let imp = self.imports.set_add();
                self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, encoded], Ty::Ptr);
                self.write_opt_dest(destination, LoweredValue::Void, cursor, completed)
            }
            MirCollectionOp::Contains => {
                let [_, item_op] = args else {
                    return Err(refuse("runtime-call-set", &self.name));
                };
                let (encoded, ptr) =
                    self.prepare_set_key(set_ptr, item_op, key_info.as_ref(), cursor, completed)?;
                let imp = self.imports.set_contains();
                let found =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, encoded], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(found, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Delete => {
                let [_, item_op] = args else {
                    return Err(refuse("runtime-call-set", &self.name));
                };
                let (encoded, ptr) =
                    self.prepare_set_key(set_ptr, item_op, key_info.as_ref(), cursor, completed)?;
                let imp = self.imports.set_delete();
                let removed =
                    self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, encoded], Ty::I8);
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(removed, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Union
            | MirCollectionOp::Intersection
            | MirCollectionOp::Difference
            | MirCollectionOp::SymmetricDifference => {
                let [_, other_op] = args else {
                    return Err(refuse("runtime-call-set", &self.name));
                };
                let other = self.lower_typed_operand(other_op, cursor, completed, None)?;
                let LoweredValue::Handle {
                    ptr: other_ptr,
                    kind: HandleKind::Set,
                } = other
                else {
                    return Err(refuse("runtime-call-set", &self.name));
                };
                let code = match op {
                    MirCollectionOp::Union => 0,
                    MirCollectionOp::Intersection => 1,
                    MirCollectionOp::Difference => 2,
                    _ => 3,
                };
                let code_val = self.emit_const(&mut cursor.insts, Constant::I32(code));
                let imp = self.imports.set_algebra();
                let out = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[set_ptr, other_ptr, code_val],
                    Ty::Ptr,
                );
                self.write_opt_dest(
                    destination,
                    LoweredValue::Handle {
                        ptr: out,
                        kind: HandleKind::Set,
                    },
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::IsSubset
            | MirCollectionOp::IsSuperset
            | MirCollectionOp::IsStrictSubset
            | MirCollectionOp::IsStrictSuperset => {
                let [_, other_op] = args else {
                    return Err(refuse("runtime-call-set", &self.name));
                };
                let other = self.lower_typed_operand(other_op, cursor, completed, None)?;
                let LoweredValue::Handle {
                    ptr: other_ptr,
                    kind: HandleKind::Set,
                } = other
                else {
                    return Err(refuse("runtime-call-set", &self.name));
                };
                let mode = match op {
                    MirCollectionOp::IsSubset => 0,
                    MirCollectionOp::IsSuperset => 1,
                    MirCollectionOp::IsStrictSubset => 2,
                    _ => 3,
                };
                let mode_val = self.emit_const(&mut cursor.insts, Constant::I32(mode));
                let imp = self.imports.set_subset();
                let res = self.call_rt_import_val(
                    &mut cursor.insts,
                    imp,
                    &[set_ptr, other_ptr, mode_val],
                    Ty::I8,
                );
                self.write_opt_dest(
                    destination,
                    LoweredValue::Scalar(res, bool_info()),
                    cursor,
                    completed,
                )
            }
            MirCollectionOp::Keys | MirCollectionOp::Values => {
                let imp = self.imports.map_keys();
                let out = self.call_rt_import_val(&mut cursor.insts, imp, &[set_ptr], Ty::Ptr);
                let info = self.runtime_array_info_for_ty(return_ty)?;
                self.write_opt_dest(
                    destination,
                    LoweredValue::RuntimeArray { handle: out, info },
                    cursor,
                    completed,
                )
            }
            _ => Err(refuse("runtime-call-set", &self.name)),
        }
    }

    /// Lower equality / inequality on `Map`, `Ledger`, or `Set` handles.
    pub(crate) fn lower_container_eq(
        &mut self,
        op: MirBinOp,
        kind: HandleKind,
        lhs_ptr: ValId,
        rhs_ptr: ValId,
        insts: &mut Vec<Inst>,
    ) -> Option<ValId> {
        if !matches!(op, MirBinOp::Eq | MirBinOp::NotEq) {
            return None;
        }
        let imp = match kind {
            HandleKind::Ledger => self.imports.ledger_eq(),
            HandleKind::Map | HandleKind::Set => self.imports.map_eq(),
            _ => return None,
        };
        let eq = self.call_rt_import_val(insts, imp, &[lhs_ptr, rhs_ptr], Ty::I8);
        if matches!(op, MirBinOp::Eq) {
            Some(eq)
        } else {
            let zero = self.emit_const(insts, Constant::I8(0));
            Some(self.emit_cmp(insts, CmpOp::Eq, eq, zero))
        }
    }

    /// Format a `Map`, `Ledger`, `Set`, `Regex`, or `Match` handle into a text handle.
    pub(crate) fn format_container_handle(
        &mut self,
        ptr: ValId,
        kind: HandleKind,
        insts: &mut Vec<Inst>,
    ) -> Option<ValId> {
        match kind {
            HandleKind::Map | HandleKind::Ledger | HandleKind::Set => {
                let dynamic = self.emit_const(insts, Constant::I32(0));
                let imp = self.imports.map_text();
                Some(self.call_rt_import_val(insts, imp, &[ptr, dynamic], Ty::Ptr))
            }
            HandleKind::Regex => {
                let imp = self.imports.regex_text();
                Some(self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr))
            }
            HandleKind::Match => {
                let imp = self.imports.match_text();
                Some(self.call_rt_import_val(insts, imp, &[ptr], Ty::Ptr))
            }
            _ => None,
        }
    }

    fn is_native_map_repr(repr: &ValueRepr) -> bool {
        match repr {
            ValueRepr::Scalar(info) => {
                info.policy != ScalarPolicy::Bits
                    && info.ty != Ty::I128
                    && info.ty != Ty::F32
                    && !(info.policy == ScalarPolicy::Float && info.bit_width < 64)
            }
            ValueRepr::Handle(HandleKind::Text | HandleKind::Value) => true,
            _ => false,
        }
    }

    /// Format a `Map`, `Ledger`, or `Set` handle using the active [`DisplayCtx`].
    /// Delegates to `map_text` when keys and values use native `RtMap` carriers;
    /// otherwise iterates `map_keys` / `map_values` in LIR and formats each element
    /// through `render_lowered_value_to_text_ctx`.
    pub(crate) fn format_container_handle_ctx(
        &mut self,
        ptr: ValId,
        kind: HandleKind,
        opt_ty: Option<TypeId>,
        ctx: DisplayCtx,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let dynamic = ctx.dynamic || opt_ty.is_some_and(|t| holds_dynamic_data(self.types, t, 0));
        let Some(ty_id) = opt_ty.and_then(|t| peel_aliases(self.mir_ctx, t)) else {
            let dyn_v = self.emit_const(&mut cursor.insts, Constant::I32(i32::from(dynamic)));
            let imp = self.imports.map_text();
            return Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, dyn_v], Ty::Ptr));
        };
        let (key_ty, val_ty) = match self.types.get(ty_id) {
            Type::Map(k, v) | Type::Ledger(k, v) => (Some(*k), Some(*v)),
            Type::Set(k) => (Some(*k), None),
            _ => (None, None),
        };
        let Some(key_ty_id) = key_ty else {
            let dyn_v = self.emit_const(&mut cursor.insts, Constant::I32(i32::from(dynamic)));
            let imp = self.imports.map_text();
            return Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, dyn_v], Ty::Ptr));
        };
        let key_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(key_ty_id),
            &self.name,
            self.channel_handles,
        )?;
        let val_repr = match val_ty {
            Some(vt) => Some(classify_repr_with_channels(
                self.mir_ctx,
                MirType::semantic(vt),
                &self.name,
                self.channel_handles,
            )?),
            None => None,
        };
        if Self::is_native_map_repr(&key_repr)
            && val_repr.as_ref().is_none_or(Self::is_native_map_repr)
        {
            let dyn_v = self.emit_const(&mut cursor.insts, Constant::I32(i32::from(dynamic)));
            let imp = self.imports.map_text();
            return Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[ptr, dyn_v], Ty::Ptr));
        }

        let keys_imp = self.imports.map_keys();
        let raw_keys_arr = self.call_rt_import_val(&mut cursor.insts, keys_imp, &[ptr], Ty::Ptr);
        let raw_vals_arr = if kind == HandleKind::Set {
            None
        } else {
            let vals_imp = self.imports.map_values();
            Some(self.call_rt_import_val(&mut cursor.insts, vals_imp, &[ptr], Ty::Ptr))
        };
        let len = self.emit_array_length(&mut cursor.insts, raw_keys_arr);
        let elem_ctx = DisplayCtx {
            in_collection: true,
            dynamic,
        };
        // Non-ledger maps in dynamic display sort rows by bare rendered key bytes,
        // matching `runtime/clif/src/map.rs::map_text_with`.
        let (keys, vals) = if dynamic && kind == HandleKind::Map {
            if let Some(vals_ptr) = raw_vals_arr {
                let text_kind = self.emit_const(
                    &mut cursor.insts,
                    Constant::I32(i32::try_from(radix_abi::VALUE_KIND_TEXT).unwrap_or(14)),
                );
                let array_new_imp = self.imports.array_new();
                let sort_keys = self.call_rt_import_val(
                    &mut cursor.insts,
                    array_new_imp,
                    &[text_kind],
                    Ty::Ptr,
                );
                let sk_i0 = self.emit_const(&mut cursor.insts, Constant::I64(0));
                let sk_hdr_bb = self.alloc_block();
                let sk_body_bb = self.alloc_block();
                let sk_done_bb = self.alloc_block();
                let cur_insts = std::mem::take(&mut cursor.insts);
                let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: cur_params,
                    insts: cur_insts,
                    term: Term::Jump {
                        target: sk_hdr_bb,
                        args: vec![sk_i0],
                    },
                });
                let sk_i = self.alloc_val();
                cursor.cur_bb_id = sk_hdr_bb;
                cursor.cur_bb_params = vec![(sk_i, Ty::I64)];
                cursor.insts = vec![];
                let sk_cond = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, sk_i, len);
                let sk_hdr_insts = std::mem::take(&mut cursor.insts);
                let sk_hdr_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: sk_hdr_params,
                    insts: sk_hdr_insts,
                    term: Term::Branch {
                        cond: sk_cond,
                        then_bb: sk_body_bb,
                        then_args: vec![],
                        else_bb: sk_done_bb,
                        else_args: vec![],
                    },
                });
                cursor.cur_bb_id = sk_body_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                let raw_k = self.emit_array_get(&mut cursor.insts, raw_keys_arr, sk_i);
                let k_val = self.decode_array_elem_value(&mut cursor.insts, raw_k, &key_repr);
                let bare_k_txt = self.render_lowered_value_to_text_ctx(
                    k_val,
                    Some(key_ty_id),
                    elem_ctx,
                    cursor,
                    completed,
                )?;
                let k_txt_word =
                    self.emit_convert(&mut cursor.insts, ConvertOp::Bitcast, bare_k_txt, Ty::I64);
                let push_imp = self.imports.array_push();
                self.call_rt_import_val(
                    &mut cursor.insts,
                    push_imp,
                    &[sort_keys, k_txt_word],
                    Ty::Ptr,
                );
                let sk_one = self.emit_const(&mut cursor.insts, Constant::I64(1));
                let sk_next = self.alloc_val();
                cursor.insts.push(Inst {
                    results: vec![(sk_next, Ty::I64)],
                    op: Op::IntBin {
                        op: IntBinOp::Add,
                        lhs: sk_i,
                        rhs: sk_one,
                    },
                });
                let sk_body_insts = std::mem::take(&mut cursor.insts);
                let sk_body_params = std::mem::take(&mut cursor.cur_bb_params);
                completed.push(Block {
                    id: cursor.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: sk_body_params,
                    insts: sk_body_insts,
                    term: Term::Jump {
                        target: sk_hdr_bb,
                        args: vec![sk_next],
                    },
                });
                cursor.cur_bb_id = sk_done_bb;
                cursor.cur_bb_params = vec![];
                cursor.insts = vec![];
                let sort_imp = self.imports.array_sort_by_keys();
                let sorted_keys = self.call_rt_import_val(
                    &mut cursor.insts,
                    sort_imp,
                    &[raw_keys_arr, sort_keys],
                    Ty::Ptr,
                );
                let sorted_vals = self.call_rt_import_val(
                    &mut cursor.insts,
                    sort_imp,
                    &[vals_ptr, sort_keys],
                    Ty::Ptr,
                );
                (sorted_keys, Some(sorted_vals))
            } else {
                (raw_keys_arr, None)
            }
        } else {
            (raw_keys_arr, raw_vals_arr)
        };
        let (open_s, close_s) = if kind == HandleKind::Set {
            ("[", "]")
        } else {
            ("{", "}")
        };
        let open_id = self.data.intern_text(open_s);
        let acc0 = self.emit_data_addr(&mut cursor.insts, open_id);
        let i0 = self.emit_const(&mut cursor.insts, Constant::I64(0));

        let hdr_bb = self.alloc_block();
        let body_bb = self.alloc_block();
        let done_bb = self.alloc_block();
        let cur_insts = std::mem::take(&mut cursor.insts);
        let cur_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: cur_params,
            insts: cur_insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![i0, acc0],
            },
        });

        let i_param = self.alloc_val();
        let acc_param = self.alloc_val();
        cursor.cur_bb_id = hdr_bb;
        cursor.cur_bb_params = vec![(i_param, Ty::I64), (acc_param, Ty::Ptr)];
        cursor.insts = vec![];
        let cond = self.emit_cmp(&mut cursor.insts, CmpOp::SLt, i_param, len);
        let hdr_insts = std::mem::take(&mut cursor.insts);
        let hdr_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: hdr_params,
            insts: hdr_insts,
            term: Term::Branch {
                cond,
                then_bb: body_bb,
                then_args: vec![],
                else_bb: done_bb,
                else_args: vec![],
            },
        });

        cursor.cur_bb_id = body_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let acc_sep = self.emit_comma_if_nonzero(acc_param, i_param, cursor, completed);
        let raw_k = self.emit_array_get(&mut cursor.insts, keys, i_param);
        let k_val = self.decode_array_elem_value(&mut cursor.insts, raw_k, &key_repr);
        let acc_next = if let (Some(vals_ptr), Some(v_repr)) = (vals, val_repr.as_ref()) {
            let k_txt = if matches!(key_repr, ValueRepr::Handle(HandleKind::Text)) {
                let LoweredValue::Handle { ptr: kp, .. } = k_val else {
                    return Err(refuse("runtime-call-format", &self.name));
                };
                let q_id = self.data.intern_text("\"");
                let q1 = self.emit_data_addr(&mut cursor.insts, q_id);
                let with_open = self.text_concat_val(&mut cursor.insts, q1, kp);
                let q2 = self.emit_data_addr(&mut cursor.insts, q_id);
                self.text_concat_val(&mut cursor.insts, with_open, q2)
            } else {
                self.render_lowered_value_to_text_ctx(
                    k_val,
                    Some(key_ty_id),
                    elem_ctx,
                    cursor,
                    completed,
                )?
            };
            let with_k = self.text_concat_val(&mut cursor.insts, acc_sep, k_txt);
            let colon_id = self.data.intern_text(": ");
            let colon_ptr = self.emit_data_addr(&mut cursor.insts, colon_id);
            let with_colon = self.text_concat_val(&mut cursor.insts, with_k, colon_ptr);
            let raw_v = self.emit_array_get(&mut cursor.insts, vals_ptr, i_param);
            let v_val = self.decode_array_elem_value(&mut cursor.insts, raw_v, v_repr);
            let v_txt =
                self.render_lowered_value_to_text_ctx(v_val, val_ty, elem_ctx, cursor, completed)?;
            self.text_concat_val(&mut cursor.insts, with_colon, v_txt)
        } else {
            let k_txt = self.render_lowered_value_to_text_ctx(
                k_val,
                Some(key_ty_id),
                elem_ctx,
                cursor,
                completed,
            )?;
            self.text_concat_val(&mut cursor.insts, acc_sep, k_txt)
        };
        let one = self.emit_const(&mut cursor.insts, Constant::I64(1));
        let i_next = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(i_next, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Add,
                lhs: i_param,
                rhs: one,
            },
        });
        let body_insts = std::mem::take(&mut cursor.insts);
        let body_params = std::mem::take(&mut cursor.cur_bb_params);
        completed.push(Block {
            id: cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: body_params,
            insts: body_insts,
            term: Term::Jump {
                target: hdr_bb,
                args: vec![i_next, acc_next],
            },
        });

        cursor.cur_bb_id = done_bb;
        cursor.cur_bb_params = vec![];
        cursor.insts = vec![];
        let close_id = self.data.intern_text(close_s);
        let close_ptr = self.emit_data_addr(&mut cursor.insts, close_id);
        Ok(self.text_concat_val(&mut cursor.insts, acc_param, close_ptr))
    }

    // -----------------------------------------------------------------------
    // Container & bounded-text conversions
    // -----------------------------------------------------------------------

    /// Handle conversions involving `Set`, `Regex`, `RangedArray`, `BoundedString`,
    /// `BoundedAscii`, and `Map`/`Ledger` projections.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn lower_container_convert(
        &mut self,
        destination: &Option<MirPlace>,
        conv: &MirConversion,
        arg: &MirOperand,
        src_repr: &ValueRepr,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<bool, LowerError> {
        let Some(src_ty) = peel_aliases(self.mir_ctx, conv.source_ty.semantic_id()) else {
            return Ok(false);
        };
        let Some(dst_ty) = peel_aliases(self.mir_ctx, conv.target_ty.semantic_id()) else {
            return Ok(false);
        };

        // `Text`/`Ascii` -> `Regex`
        if matches!(dst_repr, ValueRepr::Handle(HandleKind::Regex))
            && matches!(
                src_repr,
                ValueRepr::Handle(HandleKind::Text | HandleKind::Ascii)
            )
        {
            let text_ptr = self.lower_text_arg(arg, cursor, completed)?;
            let imp = self.imports.regex_compile();
            let compiled = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::Ptr);
            if conv.recovery.is_some() {
                let Some(dst_place) = destination else {
                    return Ok(true);
                };
                let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
                if let Some(rec_op) = conv.recovery.as_ref() {
                    let rec_val =
                        self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))?;
                    let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
                    let is_null = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, compiled, null_ptr);
                    let fallback = match rec_val {
                        LoweredValue::Handle { ptr, .. } => ptr,
                        _ => null_ptr,
                    };
                    let selected = self.alloc_val();
                    cursor.insts.push(Inst {
                        results: vec![(selected, Ty::Ptr)],
                        op: Op::Select {
                            cond: is_null,
                            when_true: fallback,
                            when_false: compiled,
                        },
                    });
                    self.write_resolved_place(
                        dst,
                        LoweredValue::Handle {
                            ptr: selected,
                            kind: HandleKind::Regex,
                        },
                        cursor,
                        completed,
                    )?;
                }
                return Ok(true);
            }
            let null_ptr = self.emit_const(&mut cursor.insts, Constant::NullPtr);
            let is_null = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, compiled, null_ptr);
            self.emit_regex_null_failure(is_null, cursor, completed)?;
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: compiled,
                    kind: HandleKind::Regex,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // `Regex` -> `Text`
        if matches!(src_repr, ValueRepr::Handle(HandleKind::Regex))
            && matches!(dst_repr, ValueRepr::Handle(HandleKind::Text))
        {
            let LoweredValue::Handle { ptr, .. } =
                self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let imp = self.imports.regex_text();
            let text = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: text,
                    kind: HandleKind::Text,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // `Array` / `RangedArray` -> `Set`
        if matches!(dst_repr, ValueRepr::Handle(HandleKind::Set))
            && matches!(src_repr, ValueRepr::RuntimeArray(_))
        {
            let LoweredValue::RuntimeArray { handle, .. } =
                self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let imp = self.imports.list_to_set();
            let set = self.call_rt_import_val(&mut cursor.insts, imp, &[handle], Ty::Ptr);
            let elem_ty = match self.types.get(dst_ty) {
                Type::Set(elem) => Some(*elem),
                _ => None,
            };
            let set = match elem_ty {
                Some(elem_ty) => {
                    let elem_repr = classify_repr_with_channels(
                        self.mir_ctx,
                        MirType::semantic(elem_ty),
                        &self.name,
                        self.channel_handles,
                    )?;
                    self.maybe_attach_key_desc_ext(set, Some(elem_ty), &elem_repr, cursor)
                }
                None => set,
            };
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: set,
                    kind: HandleKind::Set,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // `Set` -> `Array`
        if matches!(src_repr, ValueRepr::Handle(HandleKind::Set))
            && let ValueRepr::RuntimeArray(info) = dst_repr
        {
            let LoweredValue::Handle { ptr, .. } =
                self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let imp = self.imports.map_keys();
            let list = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
            self.write_opt_dest(
                destination,
                LoweredValue::RuntimeArray {
                    handle: list,
                    info: info.clone(),
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // `Map` / `Ledger` -> `Array` (keys or values)
        if matches!(
            src_repr,
            ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger)
        ) && let ValueRepr::RuntimeArray(info) = dst_repr
        {
            let (Type::Map(k_ty, v_ty) | Type::Ledger(k_ty, v_ty), Type::Array(to_ty)) =
                (self.types.get(src_ty), self.types.get(dst_ty))
            else {
                return Ok(false);
            };
            let k_peeled = peel_aliases(self.mir_ctx, *k_ty);
            let v_peeled = peel_aliases(self.mir_ctx, *v_ty);
            let to_peeled = peel_aliases(self.mir_ctx, *to_ty);
            let imp = if to_peeled == k_peeled {
                self.imports.map_keys()
            } else if to_peeled == v_peeled {
                self.imports.map_values()
            } else {
                return Ok(false);
            };
            let LoweredValue::Handle { ptr, .. } =
                self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let list = self.call_rt_import_val(&mut cursor.insts, imp, &[ptr], Ty::Ptr);
            self.write_opt_dest(
                destination,
                LoweredValue::RuntimeArray {
                    handle: list,
                    info: info.clone(),
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // `String` / `BoundedString` -> `String` (release bound; accepts inline recovery).
        if matches!(self.types.get(dst_ty), Type::Primitive(Primitive::String))
            && matches!(self.types.get(src_ty), Type::BoundedString { .. })
        {
            let text_ptr = self.lower_text_arg(arg, cursor, completed)?;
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

        // `String` / `BoundedString` -> `BoundedString { capacity }` exact-length check
        if let Type::BoundedString { capacity } = self.types.get(dst_ty).clone()
            && matches!(
                self.types.get(src_ty),
                Type::Primitive(Primitive::String) | Type::BoundedString { .. }
            )
            && let IndexExpr::Literal(cap) = self.types.get_index(capacity).clone()
        {
            let text_ptr = self.lower_text_arg(arg, cursor, completed)?;
            let len_imp = self.imports.text_length();
            let len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[text_ptr], Ty::I64);
            let cap_i64 = i64::try_from(cap).unwrap_or(i64::MAX);
            let cap_val = self.emit_const(&mut cursor.insts, Constant::I64(cap_i64));
            // `string[N]` (`Type::BoundedString`) is an exact-length fixed-width type per
            // `radix-mir-clif::lower::convert::sequence_bound_text` (`IntCC::NotEqual`), commit
            // `4b222a4e`, and `corpus/behavior/bounded-textus/exact-length-widening-and-constant-slice/main.fab`.
            // Shorter strings must fail/recover rather than silently passing.
            let bad_len = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, len, cap_val);
            let out_ptr = self.emit_bounded_conv_check(
                bad_len,
                text_ptr,
                conv,
                &dst_repr,
                HandleKind::Text,
                radix_runtime_contract::trap::text::TEXTUS_TO_BOUNDED_TEXTUS_FAILED,
                cursor,
                completed,
            )?;
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: out_ptr,
                    kind: HandleKind::Text,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // `Ascii` / `BoundedAscii` -> `BoundedAscii { capacity }` exact-length check
        if let Type::BoundedAscii { capacity } = self.types.get(dst_ty).clone()
            && matches!(
                self.types.get(src_ty),
                Type::Primitive(Primitive::Ascii) | Type::BoundedAscii { .. }
            )
            && let IndexExpr::Literal(cap) = self.types.get_index(capacity).clone()
        {
            let LoweredValue::Handle { ptr: ascii_ptr, .. } =
                self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let to_text = self.imports.text_from_ascii();
            let text_ptr =
                self.call_rt_import_val(&mut cursor.insts, to_text, &[ascii_ptr], Ty::Ptr);
            let len_imp = self.imports.text_byte_len();
            let len = self.call_rt_import_val(&mut cursor.insts, len_imp, &[text_ptr], Ty::I64);
            let cap_i64 = i64::try_from(cap).unwrap_or(i64::MAX);
            let cap_val = self.emit_const(&mut cursor.insts, Constant::I64(cap_i64));
            // `ascii[N]` (`Type::BoundedAscii`) is an exact-length fixed-width type per
            // `radix-mir-clif::lower::convert::sequence_bound_text` (`IntCC::NotEqual`), commit
            // `4b222a4e`, and `corpus/behavior/bounded-textus/exact-length-widening-and-constant-slice/main.fab`.
            // Shorter ASCII values must fail/recover rather than silently passing.
            let bad_len = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, len, cap_val);
            let out_ptr = self.emit_bounded_conv_check(
                bad_len,
                ascii_ptr,
                conv,
                &dst_repr,
                HandleKind::Ascii,
                "ascii to bounded ascii conversion failed",
                cursor,
                completed,
            )?;
            self.write_opt_dest(
                destination,
                LoweredValue::Handle {
                    ptr: out_ptr,
                    kind: HandleKind::Ascii,
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        // `Array` / `RangedArray` -> `RangedArray { min, max }` length bounds check (same element repr;
        // mismatched element reprs fall through to `try_lower_extra_convert` for elementwise conversion).
        if let Type::RangedArray { min, max, .. } = self.types.get(dst_ty).clone()
            && let (ValueRepr::RuntimeArray(si), ValueRepr::RuntimeArray(di)) = (src_repr, dst_repr)
            && si.elem == di.elem
        {
            let LoweredValue::RuntimeArray { handle, .. } =
                self.lower_typed_operand(arg, cursor, completed, Some(src_repr))?
            else {
                return Err(refuse("runtime-call-convert", &self.name));
            };
            let out_handle = if conv.recovery_block.is_some()
                || conv.recovery.is_some()
                || (self.err_repr.is_some() && conv.store.is_none())
            {
                if min == 0 && max.is_none() {
                    handle
                } else {
                    let len = self.emit_array_length(&mut cursor.insts, handle);
                    let mut oob: Option<ValId> = None;
                    if min > 0 {
                        let min_v = self.emit_const(
                            &mut cursor.insts,
                            Constant::I64(i64::try_from(min).unwrap_or(i64::MAX)),
                        );
                        oob = Some(self.emit_cmp(&mut cursor.insts, CmpOp::ULt, len, min_v));
                    }
                    if let Some(max_cap) = max {
                        let max_v = self.emit_const(
                            &mut cursor.insts,
                            Constant::I64(i64::try_from(max_cap).unwrap_or(i64::MAX)),
                        );
                        let too_long = self.emit_cmp(&mut cursor.insts, CmpOp::UGt, len, max_v);
                        oob = Some(match oob {
                            Some(prev) => self.emit_bit(
                                &mut cursor.insts,
                                radix_lir::BitOp::Or,
                                Ty::I8,
                                prev,
                                too_long,
                            ),
                            None => too_long,
                        });
                    }
                    let Some(oob) = oob else {
                        return Err(refuse("runtime-call-convert", &self.name));
                    };
                    self.emit_bounded_conv_check(
                        oob,
                        handle,
                        conv,
                        &dst_repr,
                        HandleKind::Text,
                        "list length outside range bounds",
                        cursor,
                        completed,
                    )?
                }
            } else {
                self.emit_ranged_length_guard(handle, min, max, cursor, completed);
                handle
            };
            self.write_opt_dest(
                destination,
                LoweredValue::RuntimeArray {
                    handle: out_handle,
                    info: di.clone(),
                },
                cursor,
                completed,
            )?;
            return Ok(true);
        }

        self.try_lower_extra_convert(
            destination,
            conv,
            arg,
            src_repr,
            dst_repr,
            cursor,
            completed,
        )
    }

    /// Emit a runtime length check for `list<T, [min .. max]>`, trapping via
    /// `__faber_rt_v1_bounded_range_trap` when outside `[min, max]`.
    pub(crate) fn emit_ranged_length_guard(
        &mut self,
        handle: ValId,
        min: u64,
        max: Option<u64>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) {
        if min == 0 && max.is_none() {
            return;
        }
        let len = self.emit_array_length(&mut cursor.insts, handle);
        if min > 0 {
            let min_i64 = i64::try_from(min).unwrap_or(i64::MAX);
            let min_val = self.emit_const(&mut cursor.insts, Constant::I64(min_i64));
            let too_short = self.emit_cmp(&mut cursor.insts, CmpOp::ULt, len, min_val);
            self.emit_bounded_trap_if(
                too_short,
                "list length below range minimum",
                cursor,
                completed,
            );
        }
        if let Some(max_cap) = max {
            let max_i64 = i64::try_from(max_cap).unwrap_or(i64::MAX);
            let max_val = self.emit_const(&mut cursor.insts, Constant::I64(max_i64));
            let too_long = self.emit_cmp(&mut cursor.insts, CmpOp::UGt, len, max_val);
            self.emit_bounded_trap_if(
                too_long,
                "list length exceeds range maximum",
                cursor,
                completed,
            );
        }
    }

    fn emit_regex_null_failure(
        &mut self,
        is_null: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let fail_blk = self.alloc_block();
        let ok_blk = self.alloc_block();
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
                cond: is_null,
                then_bb: fail_blk,
                then_args: vec![],
                else_bb: ok_blk,
                else_args: vec![],
            },
        });
        let mut fail_cursor = BlockCursor {
            cur_bb_id: fail_blk,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: std::collections::HashMap::new(),
        };
        let err_imp = self.imports.regex_error();
        let err_msg = self.call_rt_import_val(&mut fail_cursor.insts, err_imp, &[], Ty::Ptr);
        let term = match self.err_repr.clone() {
            Some(ValueRepr::Handle(HandleKind::Text)) => self.emit_failable_error_return(
                LoweredValue::Handle {
                    ptr: err_msg,
                    kind: HandleKind::Text,
                },
                &mut fail_cursor,
                completed,
            )?,
            Some(ValueRepr::Handle(HandleKind::Value)) => {
                let box_imp = self.imports.value_text();
                let boxed =
                    self.call_rt_import_val(&mut fail_cursor.insts, box_imp, &[err_msg], Ty::Ptr);
                self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: boxed,
                        kind: HandleKind::Value,
                    },
                    &mut fail_cursor,
                    completed,
                )?
            }
            None => {
                let trap_imp = self.imports.bounded_range_trap();
                let mut args = Vec::with_capacity(2);
                if let Some(arena) = self.arena_val {
                    args.push(arena);
                }
                args.push(err_msg);
                fail_cursor.insts.push(Inst {
                    results: vec![],
                    op: Op::CallImport {
                        import: trap_imp,
                        args,
                    },
                });
                Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                }
            }
            Some(_) => return Err(refuse("regex-error-channel", &self.name)),
        };
        completed.push(Block {
            id: fail_cursor.cur_bb_id,
            hint: BlockHint::Cold,
            params: fail_cursor.cur_bb_params,
            insts: fail_cursor.insts,
            term,
        });
        cursor.cur_bb_id = ok_blk;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        cursor.block_vals = old_vals;
        Ok(())
    }

    /// Handle a bounded conversion failure via `recovery_block` (highest priority),
    /// inline `recovery` operand, failable error channel (when `conv.store.is_none()`),
    /// or a cold `bounded_range_trap`.
    #[allow(clippy::too_many_arguments)]
    fn emit_bounded_conv_check(
        &mut self,
        bad: ValId,
        ok_ptr: ValId,
        conv: &radix_mir_core::MirConversion,
        dst_repr: &ValueRepr,
        kind: HandleKind,
        msg: &str,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if let Some(rec_bb) = conv.recovery_block {
            let target = self.resolve_block(rec_bb)?;
            let ok_blk = self.alloc_block();
            let old_id = cursor.cur_bb_id;
            let old_params = std::mem::take(&mut cursor.cur_bb_params);
            let old_insts = std::mem::take(&mut cursor.insts);
            let old_vals = cursor.block_vals.clone();
            completed.push(Block {
                id: old_id,
                hint: BlockHint::Normal,
                params: old_params,
                insts: old_insts,
                term: Term::Branch {
                    cond: bad,
                    then_bb: target,
                    then_args: vec![],
                    else_bb: ok_blk,
                    else_args: vec![],
                },
            });
            cursor.cur_bb_id = ok_blk;
            cursor.block_vals = old_vals;
            return Ok(ok_ptr);
        }
        if let Some(rec_op) = conv.recovery.as_ref() {
            let rec_ptr = if matches!(dst_repr, ValueRepr::RuntimeArray(_)) {
                match self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))? {
                    LoweredValue::RuntimeArray { handle, .. } => handle,
                    _ => ok_ptr,
                }
            } else if kind == HandleKind::Text {
                self.lower_text_arg(rec_op, cursor, completed)?
            } else {
                match self.lower_typed_operand(rec_op, cursor, completed, Some(dst_repr))? {
                    LoweredValue::Handle { ptr, .. } => ptr,
                    _ => ok_ptr,
                }
            };
            let sel = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(sel, Ty::Ptr)],
                op: Op::Select {
                    cond: bad,
                    when_true: rec_ptr,
                    when_false: ok_ptr,
                },
            });
            return Ok(sel);
        }
        if conv.store.is_none()
            && matches!(
                self.err_repr,
                Some(ValueRepr::Handle(HandleKind::Text | HandleKind::Value))
            )
        {
            let fail_blk = self.alloc_block();
            let ok_blk = self.alloc_block();
            let old_id = cursor.cur_bb_id;
            let old_params = std::mem::take(&mut cursor.cur_bb_params);
            let old_insts = std::mem::take(&mut cursor.insts);
            let old_vals = cursor.block_vals.clone();
            completed.push(Block {
                id: old_id,
                hint: BlockHint::Normal,
                params: old_params,
                insts: old_insts,
                term: Term::Branch {
                    cond: bad,
                    then_bb: fail_blk,
                    then_args: vec![],
                    else_bb: ok_blk,
                    else_args: vec![],
                },
            });
            let mut fail_cursor = BlockCursor {
                cur_bb_id: fail_blk,
                cur_bb_params: vec![],
                insts: vec![],
                block_vals: std::collections::HashMap::new(),
            };
            let msg_id = self.data.intern_text(msg);
            let msg_ptr = self.emit_data_addr(&mut fail_cursor.insts, msg_id);
            let term = match self.err_repr.clone() {
                Some(ValueRepr::Handle(HandleKind::Text)) => self.emit_failable_error_return(
                    LoweredValue::Handle {
                        ptr: msg_ptr,
                        kind: HandleKind::Text,
                    },
                    &mut fail_cursor,
                    completed,
                )?,
                Some(ValueRepr::Handle(HandleKind::Value)) => {
                    let box_imp = self.imports.value_text();
                    let boxed = self.call_rt_import_val(
                        &mut fail_cursor.insts,
                        box_imp,
                        &[msg_ptr],
                        Ty::Ptr,
                    );
                    self.emit_failable_error_return(
                        LoweredValue::Handle {
                            ptr: boxed,
                            kind: HandleKind::Value,
                        },
                        &mut fail_cursor,
                        completed,
                    )?
                }
                _ => return Err(refuse("runtime-call-convert", &self.name)),
            };
            completed.push(Block {
                id: fail_cursor.cur_bb_id,
                hint: BlockHint::Cold,
                params: fail_cursor.cur_bb_params,
                insts: fail_cursor.insts,
                term,
            });
            cursor.cur_bb_id = ok_blk;
            cursor.block_vals = old_vals;
            return Ok(ok_ptr);
        }
        self.emit_bounded_trap_if(bad, msg, cursor, completed);
        Ok(ok_ptr)
    }

    pub(crate) fn emit_bounded_trap_if(
        &mut self,
        cond: ValId,
        msg: &str,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) {
        let trap_blk = self.alloc_block();
        let ok_blk = self.alloc_block();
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
                cond,
                then_bb: trap_blk,
                then_args: vec![],
                else_bb: ok_blk,
                else_args: vec![],
            },
        });
        let mut trap_insts = Vec::new();
        let msg_id = self.data.intern_text(msg);
        let msg_ptr = self.emit_data_addr(&mut trap_insts, msg_id);
        let trap_imp = self.imports.bounded_range_trap();
        let mut args = Vec::with_capacity(2);
        if let Some(arena) = self.arena_val {
            args.push(arena);
        }
        args.push(msg_ptr);
        trap_insts.push(Inst {
            results: vec![],
            op: Op::CallImport {
                import: trap_imp,
                args,
            },
        });
        completed.push(Block {
            id: trap_blk,
            hint: BlockHint::Cold,
            params: vec![],
            insts: trap_insts,
            term: Term::Trap {
                kind: TrapKind::ProgramLogic,
                site: 0,
            },
        });
        cursor.cur_bb_id = ok_blk;
        cursor.cur_bb_params = Vec::new();
        cursor.insts = Vec::new();
        cursor.block_vals = old_vals;
    }

    // -----------------------------------------------------------------------
    // Arena boxing / unboxing for recursive structs and enums
    // -----------------------------------------------------------------------

    /// Allocate an arena box of `layout.size` / `layout.align` and copy `src_addr` into it.
    pub(crate) fn box_physical_to_arena(
        &mut self,
        src_addr: ValId,
        layout: &PhysicalLayout,
        insts: &mut Vec<Inst>,
    ) -> ValId {
        let size = i64::from(layout.size.max(1));
        let align = i64::from(layout.align.max(1));
        let size_val = self.emit_const(insts, Constant::I64(size));
        let align_val = self.emit_const(insts, Constant::I64(align));
        let alloc_imp = self.imports.arena_alloc();
        let box_ptr = self.call_rt_import_val(insts, alloc_imp, &[size_val, align_val], Ty::Ptr);
        if layout.size > 0 {
            self.emit_mem_copy(insts, box_ptr, src_addr, layout.size);
        }
        box_ptr
    }

    /// Copy an arena-boxed nominal value into a stack physical layout slot.
    pub(crate) fn unbox_to_physical(
        &mut self,
        box_ptr: ValId,
        dst_addr: ValId,
        layout: &PhysicalLayout,
        insts: &mut Vec<Inst>,
    ) {
        if layout.size > 0 {
            self.emit_mem_copy(insts, dst_addr, box_ptr, layout.size);
        }
    }

    /// Dereference a `BoxedStruct(def)` or `BoxedEnum(def)` pointer slot into its unboxed
    /// [`PhysicalLayout`] for continued place projection.
    pub(crate) fn deref_boxed_nominal(
        &mut self,
        addr: ValId,
        static_offset: u32,
        kind: HandleKind,
        insts: &mut Vec<Inst>,
    ) -> Result<(ValId, ValueRepr), LowerError> {
        let (ptr_addr, load_off) = match i32::try_from(static_offset) {
            Ok(off) => (addr, off),
            Err(_) => (self.emit_ptr_offset(insts, addr, static_offset), 0),
        };
        let box_ptr = self.alloc_val();
        insts.push(Inst {
            results: vec![(box_ptr, Ty::Ptr)],
            op: Op::Load {
                addr: ptr_addr,
                offset: load_off,
                ty: Ty::Ptr,
                flags: MemFlags::natural(),
            },
        });
        let unboxed = match kind {
            HandleKind::BoxedStruct(def) => {
                classify_struct_unboxed(self.mir_ctx, def, &self.name, self.channel_handles)?
            }
            HandleKind::BoxedEnum(def) => {
                classify_enum_unboxed(self.mir_ctx, def, &self.name, self.channel_handles)?
            }
            _ => return Err(refuse("place-projection-non-boxed", &self.name)),
        };
        Ok((box_ptr, unboxed))
    }

    /// Write a produced `HandleKind::Text` value into `destination`, narrowing back to
    /// `HandleKind::Ascii` when the destination slot has an ASCII / bounded-ASCII carrier.
    pub(crate) fn write_text_or_ascii_dest(
        &mut self,
        destination: &Option<MirPlace>,
        text_ptr: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let Some(dst_place) = destination else {
            return Ok(());
        };
        let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
        if matches!(
            dst,
            ResolvedPlace::HandleSlot {
                kind: HandleKind::Ascii,
                ..
            }
        ) {
            let imp = self.imports.ascii_from_text();
            let ascii_ptr = self.call_rt_import_val(&mut cursor.insts, imp, &[text_ptr], Ty::Ptr);
            return self.write_resolved_place(
                dst,
                LoweredValue::Handle {
                    ptr: ascii_ptr,
                    kind: HandleKind::Ascii,
                },
                cursor,
                completed,
            );
        }
        self.write_resolved_place(
            dst,
            LoweredValue::Handle {
                ptr: text_ptr,
                kind: HandleKind::Text,
            },
            cursor,
            completed,
        )
    }

    /// Lower `list<value|json>.get(i)` returning `value|json` directly (`null` on OOB/negative/empty).
    pub(crate) fn lower_array_value_index(
        &mut self,
        destination: &Option<MirPlace>,
        handle: ValId,
        idx_op: &MirOperand,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let LoweredValue::Scalar(sv, idx_info) =
            self.lower_typed_operand(idx_op, cursor, completed, None)?
        else {
            return Err(refuse("runtime-call-collection", &self.name));
        };
        if !idx_info.ty.is_int() {
            return Err(refuse("runtime-call-collection", &self.name));
        }
        let idx = if idx_info.ty == Ty::I128 {
            let max_i64 = self.emit_const(&mut cursor.insts, Constant::I128(i128::from(i64::MAX)));
            let fits = if idx_info.is_signed_int() {
                let z = self.emit_const(&mut cursor.insts, Constant::I128(0));
                let ge = self.emit_cmp(&mut cursor.insts, CmpOp::SGe, sv, z);
                let le = self.emit_cmp(&mut cursor.insts, CmpOp::SLe, sv, max_i64);
                self.emit_bit(&mut cursor.insts, radix_lir::BitOp::And, Ty::I8, ge, le)
            } else {
                self.emit_cmp(&mut cursor.insts, CmpOp::ULe, sv, max_i64)
            };
            let trunc = self.emit_convert(&mut cursor.insts, ConvertOp::Trunc, sv, Ty::I64);
            let neg = self.emit_const(&mut cursor.insts, Constant::I64(-1));
            let sel = self.alloc_val();
            cursor.insts.push(Inst {
                results: vec![(sel, Ty::I64)],
                op: Op::Select {
                    cond: fits,
                    when_true: trunc,
                    when_false: neg,
                },
            });
            sel
        } else {
            self.fit_extend(&mut cursor.insts, sv, idx_info, Ty::I64)
        };
        let out_addr = self.slot_addr(&mut cursor.insts, 8, 8);
        let mode_v = self.emit_const(
            &mut cursor.insts,
            Constant::I32(crate::layout::RT_ARRAY_OPT_INDEX as i32),
        );
        let imp = self.imports.array_opt_out();
        let present = self.call_rt_import_val(
            &mut cursor.insts,
            imp,
            &[handle, mode_v, idx, out_addr],
            Ty::I8,
        );
        let z8 = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let is_ok = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, present, z8);
        let saved = cursor.block_vals.clone();
        let [ok_bb, nil_bb, done_bb] = self.ab();
        let res = self.alloc_val();
        crate::extra_converts::seal_br(
            cursor,
            completed,
            is_ok,
            ok_bb,
            nil_bb,
            ok_bb,
            saved.clone(),
        );
        let got = self.emit_load_ptr(&mut cursor.insts, out_addr, 0);
        let ok_b = std::mem::take(&mut cursor.insts);
        completed.push(Block {
            id: ok_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: ok_b,
            term: Term::Jump {
                target: done_bb,
                args: vec![got],
            },
        });
        let mut nil_insts = Vec::new();
        let nil_imp = self.imports.value_nil();
        let nil_ptr = self.call_rt_import_val(&mut nil_insts, nil_imp, &[], Ty::Ptr);
        completed.push(Block {
            id: nil_bb,
            hint: BlockHint::Normal,
            params: vec![],
            insts: nil_insts,
            term: Term::Jump {
                target: done_bb,
                args: vec![nil_ptr],
            },
        });
        *cursor = BlockCursor {
            cur_bb_id: done_bb,
            cur_bb_params: vec![(res, Ty::Ptr)],
            insts: Vec::new(),
            block_vals: saved,
        };
        let lv = LoweredValue::Handle {
            ptr: res,
            kind: HandleKind::Value,
        };
        self.write_opt_dest(destination, lv, cursor, completed)
    }

    /// Return `true` when `kind` is an arena-boxed nominal struct/enum matching `layout`.
    pub(crate) fn boxed_kind_matches_layout(kind: HandleKind, layout: &PhysicalLayout) -> bool {
        matches!(
            (kind, &layout.kind),
            (
                HandleKind::BoxedStruct(def),
                AggregateLayoutKind::Struct { def: ldef, .. }
            ) if def == *ldef
        ) || matches!(
            (kind, &layout.kind),
            (
                HandleKind::BoxedEnum(def),
                AggregateLayoutKind::Enum { def: ldef, .. }
            ) if def == *ldef
        )
    }

    /// Compute the `Option` tag when `present != 0`, flattening `valor_nihil()` to `0` (`None`).
    pub(crate) fn opt_valor_tag(
        &mut self,
        payload_repr: &ValueRepr,
        raw_slot_addr: ValId,
        cursor: &mut BlockCursor,
    ) -> ValId {
        let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
        if !matches!(payload_repr, ValueRepr::Handle(HandleKind::Value)) {
            return one;
        }
        let ptr = self.emit_load_ptr(&mut cursor.insts, raw_slot_addr, 0);
        let cls = self.emit_const(
            &mut cursor.insts,
            Constant::I32(radix_abi::VALOR_CLASS_NIHIL as i32),
        );
        let z32 = self.emit_const(&mut cursor.insts, Constant::I32(0));
        let is_imp = self.imports.value_is();
        let is_nil = self.call_rt_import_val(&mut cursor.insts, is_imp, &[ptr, cls, z32], Ty::I8);
        self.emit_bit(
            &mut cursor.insts,
            radix_lir::BitOp::Xor,
            Ty::I8,
            is_nil,
            one,
        )
    }
}

#[cfg(test)]
#[path = "containers_test.rs"]
mod tests;
