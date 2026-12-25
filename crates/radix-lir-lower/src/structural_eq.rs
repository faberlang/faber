//! Whole-value structural equality (`≡` / `≢` / `==` / `!=`) lowering for physical
//! aggregates, `RuntimeArray`, and arena-boxed nominal structs/enums.
//!
//! Layout invariant: `HandleKind::Ascii` is NUL-terminated (`[bytes..., 0]`), while
//! `HandleKind::Text` is length-prefixed (`[len: i64, bytes...]`). Never pass an ASCII
//! pointer directly to `text_eq`; convert via `text_from_ascii` for mixed comparisons.

use crate::aggregate::LoweredValue;
use crate::layout::{
    AggregateLayoutKind, FieldLayout, HandleKind, ImportTable, PhysicalLayout, RuntimeArrayInfo,
    TupleMemberLayout, UnionMemberLayout, ValueRepr, VariantLayout, classify_enum_unboxed,
    classify_enum_unboxed_applied, classify_repr_with_channels, classify_struct_unboxed,
    classify_struct_unboxed_applied, peel_aliases, resolve_nominal_field_ty,
    resolve_variant_field_ty,
};
use crate::structural_eq_helper::{BoxedEqHelperKey, PendingBoxedEqHelper};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, refuse};
use radix_abi::SYMBOL_ARRAY_EQ;
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, ConvertOp, FuncId, ImportId, Inst, IntBinOp,
    MemFlags, Op, SwitchCase, Term, Ty, ValId,
};
use radix_mir::{MirBinOp, MirConstant, MirOperand, MirType};
use radix_types::{Type, TypeId};
use std::collections::HashSet;

/// Guard against runaway recursion when lowering nested non-cyclic aggregates.
const MAX_STRUCTURAL_EQ_DEPTH: usize = 32;

impl ImportTable {
    /// `__faber_rt_v1_array_eq([arena: ptr], lhs: ptr, rhs: ptr) -> i8`
    pub(crate) fn array_eq(&mut self) -> ImportId {
        self.intern(SYMBOL_ARRAY_EQ, vec![Ty::Ptr, Ty::Ptr], vec![Ty::I8])
    }
}

/// Return `true` when `repr` triggers structural equality lowering (excluding `WideLimbs`,
/// which is already handled by `try_lower_wide_cmp`).
fn repr_triggers_structural_eq(repr: &ValueRepr) -> bool {
    match repr {
        ValueRepr::Physical(layout) => crate::wide::wide_spec(layout).is_none(),
        ValueRepr::RuntimeArray(_) => true,
        ValueRepr::Handle(HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)) => true,
        ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never | ValueRepr::Scalar(_) => false,
        ValueRepr::Handle(_) => false,
    }
}

/// Return `true` when `runtime/clif`'s `__faber_rt_v1_array_eq` computes exact Faber equality
/// for elements of `repr`.
///
/// `VALUE_KIND_PTR` cells carry raw pointer addresses inside `TAG_INT`, and `f32` cells are
/// zero-extended 32-bit bits compared as `f64` inside `element_equal`, so those element kinds
/// must take the inline elementwise loop instead.
fn repr_can_use_array_eq(repr: &ValueRepr) -> bool {
    match repr {
        ValueRepr::Scalar(info) => info.ty != Ty::F32 && info.ty != Ty::I128,
        ValueRepr::Handle(HandleKind::Text) => true,
        ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never => true,
        ValueRepr::Physical(_) | ValueRepr::RuntimeArray(_) | ValueRepr::Handle(_) => false,
    }
}

fn is_nil_constant(op: &MirOperand) -> bool {
    matches!(op, MirOperand::Constant(MirConstant::Nil))
}

impl FnLowerer<'_> {
    /// Lower `==` / `!=` when either operand is a physical aggregate (excluding `WideLimbs`),
    /// `RuntimeArray`, or arena-boxed nominal struct/enum.
    pub(crate) fn try_lower_structural_eq(
        &mut self,
        op: MirBinOp,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        dst_info: ScalarInfo,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<Option<(ValId, ScalarInfo)>, LowerError> {
        if !matches!(op, MirBinOp::Eq | MirBinOp::NotEq) {
            return Ok(None);
        }
        let lhs_repr = self.peek_operand_repr(lhs_op, &cursor.block_vals);
        let rhs_repr = self.peek_operand_repr(rhs_op, &cursor.block_vals);
        let lhs_ty = self.operand_type_id(lhs_op);
        let rhs_ty = self.operand_type_id(rhs_op);
        let triggers = lhs_repr.as_ref().is_some_and(repr_triggers_structural_eq)
            || rhs_repr.as_ref().is_some_and(repr_triggers_structural_eq)
            || (matches!(
                lhs_repr,
                Some(ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger))
            ) && self.map_needs_structural_value_eq(lhs_ty, 0))
            || (matches!(
                rhs_repr,
                Some(ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger))
            ) && self.map_needs_structural_value_eq(rhs_ty, 0));
        if !triggers {
            return Ok(None);
        }

        let (lhs_hint, rhs_hint) = self.structural_eq_hints(lhs_op, rhs_op, &lhs_repr, &rhs_repr);

        let lhs = self.lower_typed_operand(lhs_op, cursor, completed, lhs_hint.as_ref())?;
        let rhs = self.lower_typed_operand(rhs_op, cursor, completed, rhs_hint.as_ref())?;

        // Track RuntimeArray element info from peeked representations so the inline loop
        // knows how to decode each element word.
        let lhs_arr_info = match lhs_repr {
            Some(ValueRepr::RuntimeArray(info)) => Some(info),
            _ => None,
        };
        let rhs_arr_info = match rhs_repr {
            Some(ValueRepr::RuntimeArray(info)) => Some(info),
            _ => None,
        };

        let mut visiting = HashSet::new();
        let eq = self.emit_values_equal(
            lhs,
            rhs,
            lhs_ty,
            rhs_ty,
            lhs_arr_info.as_ref(),
            rhs_arr_info.as_ref(),
            &mut visiting,
            0,
            cursor,
            completed,
        )?;
        let out = if matches!(op, MirBinOp::NotEq) {
            let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
            self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, eq, one)
        } else {
            eq
        };
        Ok(Some((out, dst_info)))
    }

    fn structural_eq_hints(
        &self,
        lhs_op: &MirOperand,
        rhs_op: &MirOperand,
        lhs_repr: &Option<ValueRepr>,
        rhs_repr: &Option<ValueRepr>,
    ) -> (Option<ValueRepr>, Option<ValueRepr>) {
        let mut lhs_hint = None;
        let mut rhs_hint = None;
        if let Some(ValueRepr::Physical(PhysicalLayout {
            kind: AggregateLayoutKind::Option { payload, .. },
            ..
        })) = lhs_repr
            && !is_nil_constant(rhs_op)
            && rhs_repr.is_none()
        {
            rhs_hint = Some((**payload).clone());
        }
        if let Some(ValueRepr::Physical(PhysicalLayout {
            kind: AggregateLayoutKind::Option { payload, .. },
            ..
        })) = rhs_repr
            && !is_nil_constant(lhs_op)
            && lhs_repr.is_none()
        {
            lhs_hint = Some((**payload).clone());
        }
        (lhs_hint, rhs_hint)
    }

    /// Emit a short-circuiting conditional evaluating `then_fn` only when `cond != 0`,
    /// returning an `I8` (`0` or `1`) result in a dominating join block.
    fn emit_if_i8_else_false(
        &mut self,
        cond: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        then_fn: impl FnOnce(&mut Self, &mut BlockCursor, &mut Vec<Block>) -> Result<ValId, LowerError>,
    ) -> Result<ValId, LowerError> {
        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let then_bb = self.alloc_block();
        let join_bb = self.alloc_block();
        let res_val = self.alloc_val();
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
                cond,
                then_bb,
                then_args: vec![],
                else_bb: join_bb,
                else_args: vec![zero],
            },
        });

        let mut then_cursor = BlockCursor {
            cur_bb_id: then_bb,
            cur_bb_params: vec![],
            insts: vec![],
            block_vals: saved_vals.clone(),
        };
        let then_res = then_fn(self, &mut then_cursor, completed)?;
        completed.push(Block {
            id: then_cursor.cur_bb_id,
            hint: BlockHint::Normal,
            params: then_cursor.cur_bb_params,
            insts: then_cursor.insts,
            term: Term::Jump {
                target: join_bb,
                args: vec![then_res],
            },
        });

        cursor.cur_bb_id = join_bb;
        cursor.cur_bb_params = vec![(res_val, Ty::I8)];
        cursor.insts = vec![];
        cursor.block_vals = saved_vals;
        Ok(res_val)
    }

    fn child_field_type_id(&self, parent_ty: Option<TypeId>, sym: Symbol) -> Option<TypeId> {
        let peeled = peel_aliases(self.mir_ctx, parent_ty?)?;
        match self.types.get(peeled) {
            Type::Record(fields) => fields.get(&sym).copied(),
            Type::Struct(_) | Type::Enum(_) | Type::Applied(_, _) => {
                resolve_nominal_field_ty(self.mir_ctx, peeled, sym, &self.name)
                    .ok()
                    .flatten()
            }
            _ => None,
        }
    }

    fn child_variant_field_type_id(
        &self,
        parent_ty: Option<TypeId>,
        variant_def: DefId,
        sym: Symbol,
    ) -> Option<TypeId> {
        let peeled = peel_aliases(self.mir_ctx, parent_ty?)?;
        resolve_variant_field_ty(self.mir_ctx, peeled, variant_def, sym, &self.name)
            .ok()
            .flatten()
    }

    fn child_tuple_member_type_id(&self, parent_ty: Option<TypeId>, idx: usize) -> Option<TypeId> {
        let peeled = peel_aliases(self.mir_ctx, parent_ty?)?;
        match self.types.get(peeled) {
            Type::Tuple(members) => members.get(idx).copied(),
            _ => None,
        }
    }

    fn child_array_elem_type_id(&self, parent_ty: Option<TypeId>) -> Option<TypeId> {
        let peeled = peel_aliases(self.mir_ctx, parent_ty?)?;
        match self.types.get(peeled) {
            Type::Array(elem)
            | Type::BoundedArray { element: elem, .. }
            | Type::RangedArray { element: elem, .. } => Some(*elem),
            _ => None,
        }
    }

    fn emit_eq_const_i8(&mut self, cursor: &mut BlockCursor, val: bool) -> ValId {
        self.emit_const(&mut cursor.insts, Constant::I8(i8::from(val)))
    }

    fn emit_load_at_offset(
        &mut self,
        cursor: &mut BlockCursor,
        base: ValId,
        offset: u32,
        repr: &ValueRepr,
    ) -> LoweredValue {
        let addr = self.emit_ptr_offset(&mut cursor.insts, base, offset);
        self.load_from_addr(&mut cursor.insts, addr, repr)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_values_equal(
        &mut self,
        lhs: LoweredValue,
        rhs: LoweredValue,
        lhs_ty: Option<TypeId>,
        rhs_ty: Option<TypeId>,
        lhs_arr_info: Option<&RuntimeArrayInfo>,
        rhs_arr_info: Option<&RuntimeArrayInfo>,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if depth >= MAX_STRUCTURAL_EQ_DEPTH {
            return Err(refuse("structural-eq-recursive", &self.name));
        }
        match (lhs, rhs) {
            (LoweredValue::Nil, LoweredValue::Nil) | (LoweredValue::Void, LoweredValue::Void) => {
                Ok(self.emit_eq_const_i8(cursor, true))
            }
            (LoweredValue::Scalar(lv, l_info), LoweredValue::Scalar(rv, r_info)) => {
                self.lower_cmp(MirBinOp::Eq, lv, rv, l_info, r_info, &mut cursor.insts)
            }
            (
                LoweredValue::Handle {
                    ptr: lp,
                    kind: lk @ (HandleKind::Map | HandleKind::Ledger),
                },
                LoweredValue::Handle {
                    ptr: rp,
                    kind: rk @ (HandleKind::Map | HandleKind::Ledger),
                },
            ) if lk == rk
                && (self.map_needs_structural_value_eq(lhs_ty, 0)
                    || self.map_needs_structural_value_eq(rhs_ty, 0)) =>
            {
                self.emit_map_structural_eq(
                    lk, lp, lhs_ty, rp, rhs_ty, visiting, depth, cursor, completed,
                )
            }
            (
                LoweredValue::Handle { ptr: lp, kind: lk },
                LoweredValue::Handle { ptr: rp, kind: rk },
            ) if !matches!(lk, HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_))
                && !matches!(rk, HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)) =>
            {
                self.emit_handle_values_equal(lk, lp, rk, rp, cursor)
            }
            // BoxedStruct / BoxedEnum vs Boxed or Physical
            (
                LoweredValue::Handle {
                    ptr: lp,
                    kind: lk @ (HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)),
                },
                LoweredValue::Handle {
                    ptr: rp,
                    kind: rk @ (HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)),
                },
            ) => self.emit_boxed_eq(
                lp, lk, lhs_ty, rp, rk, rhs_ty, visiting, depth, cursor, completed,
            ),
            (
                LoweredValue::Handle {
                    ptr: lp,
                    kind: lk @ (HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)),
                },
                rhs @ LoweredValue::Physical { .. },
            ) => {
                let (def, unboxed) = self.unbox_nominal_layout(lk, lhs_ty)?;
                if !visiting.insert(def) {
                    return Err(refuse("structural-eq-recursive", &self.name));
                }
                let res = self.emit_values_equal(
                    LoweredValue::Physical {
                        addr: lp,
                        layout: unboxed,
                        base_place: crate::aggregate::PhysicalOrigin::Unknown,
                    },
                    rhs,
                    lhs_ty,
                    rhs_ty,
                    None,
                    None,
                    visiting,
                    depth + 1,
                    cursor,
                    completed,
                );
                visiting.remove(&def);
                res
            }
            (
                lhs @ LoweredValue::Physical { .. },
                LoweredValue::Handle {
                    ptr: rp,
                    kind: rk @ (HandleKind::BoxedStruct(_) | HandleKind::BoxedEnum(_)),
                },
            ) => {
                let (def, unboxed) = self.unbox_nominal_layout(rk, rhs_ty)?;
                if !visiting.insert(def) {
                    return Err(refuse("structural-eq-recursive", &self.name));
                }
                let res = self.emit_values_equal(
                    lhs,
                    LoweredValue::Physical {
                        addr: rp,
                        layout: unboxed,
                        base_place: crate::aggregate::PhysicalOrigin::Unknown,
                    },
                    lhs_ty,
                    rhs_ty,
                    None,
                    None,
                    visiting,
                    depth + 1,
                    cursor,
                    completed,
                );
                visiting.remove(&def);
                res
            }
            // RuntimeArray vs RuntimeArray
            (
                LoweredValue::RuntimeArray { handle: lh },
                LoweredValue::RuntimeArray { handle: rh },
            ) => {
                let (Some(li), Some(ri)) = (lhs_arr_info, rhs_arr_info) else {
                    return Err(refuse("structural-eq-runtime-array-info", &self.name));
                };
                self.emit_runtime_array_eq(
                    lh, rh, lhs_ty, rhs_ty, li, ri, visiting, depth, cursor, completed,
                )
            }
            // Option vs Nil / Nil vs Option
            (
                LoweredValue::Physical {
                    addr,
                    layout:
                        PhysicalLayout {
                            kind: AggregateLayoutKind::Option { .. },
                            ..
                        },
                    ..
                },
                LoweredValue::Nil,
            )
            | (
                LoweredValue::Nil,
                LoweredValue::Physical {
                    addr,
                    layout:
                        PhysicalLayout {
                            kind: AggregateLayoutKind::Option { .. },
                            ..
                        },
                    ..
                },
            ) => {
                let tag = self.load_option_tag(&mut cursor.insts, addr);
                let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
                Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, zero))
            }
            // Option vs Option
            (
                LoweredValue::Physical {
                    addr: l_addr,
                    layout:
                        PhysicalLayout {
                            kind:
                                AggregateLayoutKind::Option {
                                    payload_ty: l_pty,
                                    payload: l_payload,
                                    payload_offset: l_off,
                                },
                            ..
                        },
                    base_place: l_base,
                },
                LoweredValue::Physical {
                    addr: r_addr,
                    layout:
                        PhysicalLayout {
                            kind:
                                AggregateLayoutKind::Option {
                                    payload_ty: r_pty,
                                    payload: r_payload,
                                    payload_offset: r_off,
                                },
                            ..
                        },
                    base_place: r_base,
                },
            ) => self.emit_option_eq(
                l_addr, l_base, &l_payload, l_pty, l_off, r_addr, r_base, &r_payload, r_pty, r_off,
                visiting, depth, cursor, completed,
            ),
            // Option vs bare value
            (
                LoweredValue::Physical {
                    addr: l_addr,
                    layout:
                        PhysicalLayout {
                            kind:
                                AggregateLayoutKind::Option {
                                    payload_ty,
                                    payload,
                                    payload_offset,
                                },
                            ..
                        },
                    base_place: l_base,
                },
                other,
            ) => self.emit_option_vs_value_eq(
                l_addr,
                l_base,
                &payload,
                payload_ty,
                payload_offset,
                other,
                rhs_ty,
                rhs_arr_info,
                visiting,
                depth,
                cursor,
                completed,
            ),
            (
                other,
                LoweredValue::Physical {
                    addr: r_addr,
                    layout:
                        PhysicalLayout {
                            kind:
                                AggregateLayoutKind::Option {
                                    payload_ty,
                                    payload,
                                    payload_offset,
                                },
                            ..
                        },
                    base_place: r_base,
                },
            ) => self.emit_option_vs_value_eq(
                r_addr,
                r_base,
                &payload,
                payload_ty,
                payload_offset,
                other,
                lhs_ty,
                lhs_arr_info,
                visiting,
                depth,
                cursor,
                completed,
            ),
            // Union vs Nil / Nil vs Union
            (LoweredValue::Physical { addr, layout, .. }, LoweredValue::Nil)
            | (LoweredValue::Nil, LoweredValue::Physical { addr, layout, .. })
                if matches!(layout.kind, AggregateLayoutKind::Union { .. }) =>
            {
                if let Some(nil_tag) = Self::union_nil_tag(&layout) {
                    let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
                    let expected = self.emit_const(&mut cursor.insts, Constant::I32(nil_tag));
                    Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected))
                } else {
                    Ok(self.emit_eq_const_i8(cursor, false))
                }
            }
            // Physical vs Physical
            (
                LoweredValue::Physical {
                    addr: l_addr,
                    layout: l_layout,
                    ..
                },
                LoweredValue::Physical {
                    addr: r_addr,
                    layout: r_layout,
                    ..
                },
            ) => self.emit_physical_eq(
                l_addr, &l_layout, lhs_ty, r_addr, &r_layout, rhs_ty, visiting, depth, cursor,
                completed,
            ),
            _ => Err(refuse("structural-eq-operand-mismatch", &self.name)),
        }
    }

    fn map_key_val_types(&self, ty: Option<TypeId>) -> Option<(TypeId, TypeId)> {
        let peeled = peel_aliases(self.mir_ctx, ty?)?;
        match self.types.get(peeled) {
            Type::Map(k, v) | Type::Ledger(k, v) => Some((*k, *v)),
            _ => None,
        }
    }

    fn map_needs_structural_value_eq(&self, ty: Option<TypeId>, depth: usize) -> bool {
        if depth >= MAX_STRUCTURAL_EQ_DEPTH {
            return false;
        }
        let Some((_, val_ty)) = self.map_key_val_types(ty) else {
            return false;
        };
        let Ok(val_repr) = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(val_ty),
            &self.name,
            self.channel_handles,
        ) else {
            return false;
        };
        if repr_triggers_structural_eq(&val_repr) {
            return true;
        }
        matches!(
            val_repr,
            ValueRepr::Handle(HandleKind::Map | HandleKind::Ledger)
        ) && self.map_needs_structural_value_eq(Some(val_ty), depth + 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_map_structural_eq(
        &mut self,
        kind: HandleKind,
        lp: ValId,
        lhs_ty: Option<TypeId>,
        rp: ValId,
        rhs_ty: Option<TypeId>,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let (Some((l_key_ty, l_val_ty)), Some((r_key_ty, r_val_ty))) = (
            self.map_key_val_types(lhs_ty),
            self.map_key_val_types(rhs_ty),
        ) else {
            return self
                .lower_container_eq(MirBinOp::Eq, kind, lp, rp, &mut cursor.insts)
                .ok_or_else(|| refuse("structural-eq-unsupported-handle", &self.name));
        };
        let l_key_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(l_key_ty),
            &self.name,
            self.channel_handles,
        )?;
        let r_key_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(r_key_ty),
            &self.name,
            self.channel_handles,
        )?;
        let l_val_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(l_val_ty),
            &self.name,
            self.channel_handles,
        )?;
        let r_val_repr = classify_repr_with_channels(
            self.mir_ctx,
            MirType::semantic(r_val_ty),
            &self.name,
            self.channel_handles,
        )?;
        let len_imp = self.imports.map_length();
        let len_l = self.call_rt_import_val(&mut cursor.insts, len_imp, &[lp], Ty::I64);
        let len_r = self.call_rt_import_val(&mut cursor.insts, len_imp, &[rp], Ty::I64);
        let keys_imp = self.imports.map_keys();
        let keys_l = self.call_rt_import_val(&mut cursor.insts, keys_imp, &[lp], Ty::Ptr);
        let keys_r = if kind == HandleKind::Ledger {
            Some(self.call_rt_import_val(&mut cursor.insts, keys_imp, &[rp], Ty::Ptr))
        } else {
            None
        };
        let get_arr_imp = self.imports.array_get();
        let contains_imp = self.imports.map_contains();
        let get_map_imp = self.imports.map_get();
        self.emit_indexed_eq_loop(len_l, len_r, cursor, completed, |this, idx, cur, comp| {
            let kl_word =
                this.call_rt_import_val(&mut cur.insts, get_arr_imp, &[keys_l, idx], Ty::I64);
            let compare_values = |this: &mut Self,
                                  visiting: &mut HashSet<DefId>,
                                  cur: &mut BlockCursor,
                                  comp: &mut Vec<Block>| {
                let lv_word =
                    this.call_rt_import_val(&mut cur.insts, get_map_imp, &[lp, kl_word], Ty::I64);
                let rv_word =
                    this.call_rt_import_val(&mut cur.insts, get_map_imp, &[rp, kl_word], Ty::I64);
                let lv = this.decode_array_elem_value(&mut cur.insts, lv_word, &l_val_repr);
                let rv = this.decode_array_elem_value(&mut cur.insts, rv_word, &r_val_repr);
                let l_arr = match &l_val_repr {
                    ValueRepr::RuntimeArray(info) => Some(info),
                    _ => None,
                };
                let r_arr = match &r_val_repr {
                    ValueRepr::RuntimeArray(info) => Some(info),
                    _ => None,
                };
                this.emit_values_equal(
                    lv,
                    rv,
                    Some(l_val_ty),
                    Some(r_val_ty),
                    l_arr,
                    r_arr,
                    visiting,
                    depth + 1,
                    cur,
                    comp,
                )
            };
            if let Some(keys_r_ptr) = keys_r {
                let kr_word = this.call_rt_import_val(
                    &mut cur.insts,
                    get_arr_imp,
                    &[keys_r_ptr, idx],
                    Ty::I64,
                );
                let kl = this.decode_array_elem_value(&mut cur.insts, kl_word, &l_key_repr);
                let kr = this.decode_array_elem_value(&mut cur.insts, kr_word, &r_key_repr);
                let keys_eq = this.emit_values_equal(
                    kl,
                    kr,
                    Some(l_key_ty),
                    Some(r_key_ty),
                    None,
                    None,
                    visiting,
                    depth + 1,
                    cur,
                    comp,
                )?;
                this.emit_if_i8_else_false(keys_eq, cur, comp, |this, cur, comp| {
                    compare_values(this, visiting, cur, comp)
                })
            } else {
                let has_key =
                    this.call_rt_import_val(&mut cur.insts, contains_imp, &[rp, kl_word], Ty::I8);
                this.emit_if_i8_else_false(has_key, cur, comp, |this, cur, comp| {
                    compare_values(this, visiting, cur, comp)
                })
            }
        })
    }

    fn emit_handle_values_equal(
        &mut self,
        lk: HandleKind,
        lp: ValId,
        rk: HandleKind,
        rp: ValId,
        cursor: &mut BlockCursor,
    ) -> Result<ValId, LowerError> {
        match (lk, rk) {
            (HandleKind::Text, HandleKind::Text) => {
                let imp = self.imports.text_eq();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I8))
            }
            (HandleKind::Ascii, HandleKind::Ascii) => {
                let imp = self.imports.ascii_eq();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I8))
            }
            (HandleKind::Ascii, HandleKind::Text) => {
                // Convert NUL-terminated ASCII to length-prefixed Text before `text_eq`.
                let conv = self.imports.text_from_ascii();
                let lt = self.call_rt_import_val(&mut cursor.insts, conv, &[lp], Ty::Ptr);
                let imp = self.imports.text_eq();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[lt, rp], Ty::I8))
            }
            (HandleKind::Text, HandleKind::Ascii) => {
                let conv = self.imports.text_from_ascii();
                let rt = self.call_rt_import_val(&mut cursor.insts, conv, &[rp], Ty::Ptr);
                let imp = self.imports.text_eq();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rt], Ty::I8))
            }
            (HandleKind::Bytes, HandleKind::Bytes) => {
                // `HandleKind::Bytes` shares the `[len: i64 (LE), bytes...]` layout with Text.
                let imp = self.imports.text_eq();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I8))
            }
            (HandleKind::Map, HandleKind::Map)
            | (HandleKind::Set, HandleKind::Set)
            | (HandleKind::Ledger, HandleKind::Ledger) => self
                .lower_container_eq(MirBinOp::Eq, lk, lp, rp, &mut cursor.insts)
                .ok_or_else(|| refuse("structural-eq-unsupported-handle", &self.name)),
            (HandleKind::Complex, HandleKind::Complex) => {
                let code = self.emit_const(&mut cursor.insts, Constant::I32(0));
                let imp = self.imports.complex_cmp();
                Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[code, lp, rp], Ty::I8))
            }
            (HandleKind::Inf, HandleKind::Inf) => {
                let imp = self.imports.inf_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, zero))
            }
            (HandleKind::Decimal, HandleKind::Decimal) => {
                let imp = self.imports.dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, zero))
            }
            (HandleKind::Rational, HandleKind::Rational) => {
                let imp = self.imports.rational_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, zero))
            }
            (HandleKind::Instant, HandleKind::Instant) => {
                let imp = self.imports.instans_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, zero))
            }
            (HandleKind::Tensor, HandleKind::Tensor) => {
                Ok(self.emit_tensor_whole_eq(&mut cursor.insts, lp, rp))
            }
            (HandleKind::Inf, HandleKind::Decimal) => {
                let imp = self.imports.inf_dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[lp, rp], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, zero))
            }
            (HandleKind::Decimal, HandleKind::Inf) => {
                let imp = self.imports.inf_dec_compare();
                let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[rp, lp], Ty::I32);
                let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
                Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, zero))
            }
            _ => Err(refuse("structural-eq-unsupported-handle", &self.name)),
        }
    }

    pub(crate) fn unbox_nominal_layout(
        &self,
        kind: HandleKind,
        ty: Option<TypeId>,
    ) -> Result<(DefId, PhysicalLayout), LowerError> {
        let applied = ty.and_then(|t| {
            let peeled = peel_aliases(self.mir_ctx, t)?;
            match self.types.get(peeled) {
                Type::Applied(_, args) => Some((peeled, args.as_slice())),
                _ => None,
            }
        });
        let (def, repr) = match kind {
            HandleKind::BoxedStruct(def) => {
                let repr = if let Some((peeled, args)) = applied {
                    classify_struct_unboxed_applied(
                        self.mir_ctx,
                        peeled,
                        def,
                        args,
                        &self.name,
                        self.channel_handles,
                    )?
                } else {
                    classify_struct_unboxed(self.mir_ctx, def, &self.name, self.channel_handles)?
                };
                (def, repr)
            }
            HandleKind::BoxedEnum(def) => {
                let repr = if let Some((peeled, args)) = applied {
                    classify_enum_unboxed_applied(
                        self.mir_ctx,
                        peeled,
                        def,
                        args,
                        &self.name,
                        self.channel_handles,
                    )?
                } else {
                    classify_enum_unboxed(self.mir_ctx, def, &self.name, self.channel_handles)?
                };
                (def, repr)
            }
            _ => return Err(refuse("structural-eq-operand-mismatch", &self.name)),
        };
        let ValueRepr::Physical(layout) = repr else {
            return Err(refuse("structural-eq-operand-mismatch", &self.name));
        };
        Ok((def, layout))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_boxed_eq(
        &mut self,
        lp: ValId,
        lk: HandleKind,
        lhs_ty: Option<TypeId>,
        rp: ValId,
        rk: HandleKind,
        rhs_ty: Option<TypeId>,
        _visiting: &mut HashSet<DefId>,
        _depth: usize,
        cursor: &mut BlockCursor,
        _completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let (l_def, _) = self.unbox_nominal_layout(lk, lhs_ty)?;
        let (r_def, _) = self.unbox_nominal_layout(rk, rhs_ty)?;
        if l_def != r_def {
            return Err(refuse("structural-eq-type-mismatch", &self.name));
        }
        let key = BoxedEqHelperKey {
            def: l_def,
            lhs_kind: lk,
            rhs_kind: rk,
            lhs_ty,
            rhs_ty,
        };
        let helper_id = if let Some(&id) = self.aux.eq_helper_map.get(&key) {
            id
        } else {
            let id = FuncId(self.aux.next_func_id);
            self.aux.next_func_id += 1;
            self.aux.eq_helper_map.insert(key.clone(), id);
            self.aux
                .pending_eq_helpers
                .push(PendingBoxedEqHelper { id, key });
            id
        };
        let mut args = Vec::with_capacity(3);
        if let Some(arena) = self.arena_val {
            args.push(arena);
        }
        args.push(lp);
        args.push(rp);
        let out = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(out, Ty::I8)],
            op: Op::Call {
                func: helper_id,
                args,
            },
        });
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_physical_eq(
        &mut self,
        l_addr: ValId,
        l_layout: &PhysicalLayout,
        l_parent_ty: Option<TypeId>,
        r_addr: ValId,
        r_layout: &PhysicalLayout,
        r_parent_ty: Option<TypeId>,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if let (Some(_), Some(_)) = (
            crate::wide::wide_spec(l_layout),
            crate::wide::wide_spec(r_layout),
        ) {
            let imp = self.imports.wide_limbs_cmp();
            let ord = self.call_rt_import_val(&mut cursor.insts, imp, &[l_addr, r_addr], Ty::I32);
            let zero = self.emit_const(&mut cursor.insts, Constant::I32(0));
            return Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, ord, zero));
        }
        match (&l_layout.kind, &r_layout.kind) {
            (
                AggregateLayoutKind::Struct {
                    def: l_def,
                    fields: lf,
                },
                AggregateLayoutKind::Struct {
                    def: r_def,
                    fields: rf,
                },
            ) => {
                if l_def != r_def || lf.len() != rf.len() {
                    return Err(refuse("structural-eq-type-mismatch", &self.name));
                }
                self.emit_fields_eq(
                    l_addr,
                    lf,
                    l_parent_ty,
                    None,
                    r_addr,
                    rf,
                    r_parent_ty,
                    None,
                    visiting,
                    depth,
                    cursor,
                    completed,
                )
            }
            (AggregateLayoutKind::Record(lf), AggregateLayoutKind::Record(rf)) => {
                if lf.len() != rf.len() {
                    return Ok(self.emit_eq_const_i8(cursor, false));
                }
                self.emit_record_fields_eq(
                    l_addr,
                    lf,
                    l_parent_ty,
                    r_addr,
                    rf,
                    r_parent_ty,
                    visiting,
                    depth,
                    cursor,
                    completed,
                )
            }
            (AggregateLayoutKind::Tuple(lm), AggregateLayoutKind::Tuple(rm)) => {
                if lm.len() != rm.len() {
                    return Ok(self.emit_eq_const_i8(cursor, false));
                }
                self.emit_tuple_members_eq(
                    l_addr,
                    lm,
                    l_parent_ty,
                    r_addr,
                    rm,
                    r_parent_ty,
                    0,
                    visiting,
                    depth,
                    cursor,
                    completed,
                )
            }
            (
                AggregateLayoutKind::BoundedArray {
                    elem: l_elem,
                    elem_stride: l_stride,
                    data_offset: l_data_off,
                    ..
                },
                AggregateLayoutKind::BoundedArray {
                    elem: r_elem,
                    elem_stride: r_stride,
                    data_offset: r_data_off,
                    ..
                },
            ) => self.emit_bounded_array_eq(
                l_addr,
                l_parent_ty,
                l_elem,
                *l_stride,
                *l_data_off,
                r_addr,
                r_parent_ty,
                r_elem,
                *r_stride,
                *r_data_off,
                visiting,
                depth,
                cursor,
                completed,
            ),
            (
                AggregateLayoutKind::Enum {
                    def: l_def,
                    variants: lv,
                    ..
                },
                AggregateLayoutKind::Enum {
                    def: r_def,
                    variants: rv,
                    ..
                },
            ) => {
                if l_def != r_def {
                    return Err(refuse("structural-eq-type-mismatch", &self.name));
                }
                self.emit_enum_eq(
                    l_addr,
                    l_parent_ty,
                    r_addr,
                    r_parent_ty,
                    lv,
                    rv,
                    visiting,
                    depth,
                    cursor,
                    completed,
                )
            }
            (
                AggregateLayoutKind::Union {
                    payload_offset: l_off,
                    members: lm,
                },
                AggregateLayoutKind::Union {
                    payload_offset: r_off,
                    members: rm,
                },
            ) => {
                if l_layout != r_layout {
                    return Err(refuse("structural-eq-union-mismatch", &self.name));
                }
                self.emit_union_eq(
                    l_addr, *l_off, lm, r_addr, *r_off, rm, visiting, depth, cursor, completed,
                )
            }
            _ => Err(refuse("structural-eq-type-mismatch", &self.name)),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fields_eq(
        &mut self,
        l_addr: ValId,
        lf: &[FieldLayout],
        l_parent_ty: Option<TypeId>,
        l_variant: Option<DefId>,
        r_addr: ValId,
        rf: &[FieldLayout],
        r_parent_ty: Option<TypeId>,
        r_variant: Option<DefId>,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let Some((first_l, rest_l)) = lf.split_first() else {
            return Ok(self.emit_eq_const_i8(cursor, true));
        };
        let Some((first_r, rest_r)) = rf.split_first() else {
            return Ok(self.emit_eq_const_i8(cursor, true));
        };
        let lv = self.emit_load_at_offset(cursor, l_addr, first_l.offset, &first_l.repr);
        let rv = self.emit_load_at_offset(cursor, r_addr, first_r.offset, &first_r.repr);
        let l_field_ty = match l_variant {
            Some(vdef) => self.child_variant_field_type_id(l_parent_ty, vdef, first_l.name),
            None => self.child_field_type_id(l_parent_ty, first_l.name),
        };
        let r_field_ty = match r_variant {
            Some(vdef) => self.child_variant_field_type_id(r_parent_ty, vdef, first_r.name),
            None => self.child_field_type_id(r_parent_ty, first_r.name),
        };
        let l_arr = match &first_l.repr {
            ValueRepr::RuntimeArray(info) => Some(info),
            _ => None,
        };
        let r_arr = match &first_r.repr {
            ValueRepr::RuntimeArray(info) => Some(info),
            _ => None,
        };
        let head_eq = self.emit_values_equal(
            lv,
            rv,
            l_field_ty,
            r_field_ty,
            l_arr,
            r_arr,
            visiting,
            depth + 1,
            cursor,
            completed,
        )?;
        if rest_l.is_empty() {
            return Ok(head_eq);
        }
        self.emit_if_i8_else_false(head_eq, cursor, completed, |this, cur, comp| {
            this.emit_fields_eq(
                l_addr,
                rest_l,
                l_parent_ty,
                l_variant,
                r_addr,
                rest_r,
                r_parent_ty,
                r_variant,
                visiting,
                depth,
                cur,
                comp,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_record_fields_eq(
        &mut self,
        l_addr: ValId,
        lf: &[FieldLayout],
        l_parent_ty: Option<TypeId>,
        r_addr: ValId,
        rf: &[FieldLayout],
        r_parent_ty: Option<TypeId>,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        for (a, b) in lf.iter().zip(rf.iter()) {
            if a.name != b.name {
                return Ok(self.emit_eq_const_i8(cursor, false));
            }
        }
        self.emit_fields_eq(
            l_addr,
            lf,
            l_parent_ty,
            None,
            r_addr,
            rf,
            r_parent_ty,
            None,
            visiting,
            depth,
            cursor,
            completed,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_tuple_members_eq(
        &mut self,
        l_addr: ValId,
        lm: &[TupleMemberLayout],
        l_parent_ty: Option<TypeId>,
        r_addr: ValId,
        rm: &[TupleMemberLayout],
        r_parent_ty: Option<TypeId>,
        idx: usize,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let Some((first_l, rest_l)) = lm.split_first() else {
            return Ok(self.emit_eq_const_i8(cursor, true));
        };
        let Some((first_r, rest_r)) = rm.split_first() else {
            return Ok(self.emit_eq_const_i8(cursor, true));
        };
        let lv = self.emit_load_at_offset(cursor, l_addr, first_l.offset, &first_l.repr);
        let rv = self.emit_load_at_offset(cursor, r_addr, first_r.offset, &first_r.repr);
        let l_member_ty = self.child_tuple_member_type_id(l_parent_ty, idx);
        let r_member_ty = self.child_tuple_member_type_id(r_parent_ty, idx);
        let l_arr = match &first_l.repr {
            ValueRepr::RuntimeArray(info) => Some(info),
            _ => None,
        };
        let r_arr = match &first_r.repr {
            ValueRepr::RuntimeArray(info) => Some(info),
            _ => None,
        };
        let head_eq = self.emit_values_equal(
            lv,
            rv,
            l_member_ty,
            r_member_ty,
            l_arr,
            r_arr,
            visiting,
            depth + 1,
            cursor,
            completed,
        )?;
        if rest_l.is_empty() {
            return Ok(head_eq);
        }
        self.emit_if_i8_else_false(head_eq, cursor, completed, |this, cur, comp| {
            this.emit_tuple_members_eq(
                l_addr,
                rest_l,
                l_parent_ty,
                r_addr,
                rest_r,
                r_parent_ty,
                idx + 1,
                visiting,
                depth,
                cur,
                comp,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_option_eq(
        &mut self,
        l_addr: ValId,
        l_base: crate::aggregate::PhysicalOrigin,
        l_payload: &ValueRepr,
        l_pty: TypeId,
        l_off: u32,
        r_addr: ValId,
        r_base: crate::aggregate::PhysicalOrigin,
        r_payload: &ValueRepr,
        r_pty: TypeId,
        r_off: u32,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let l_tag = self.load_option_tag(&mut cursor.insts, l_addr);
        let r_tag = self.load_option_tag(&mut cursor.insts, r_addr);
        let tags_eq = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, l_tag, r_tag);
        self.emit_if_i8_else_false(tags_eq, cursor, completed, |this, cur, comp| {
            let zero = this.emit_const(&mut cur.insts, Constant::I8(0));
            let both_present = this.emit_cmp(&mut cur.insts, CmpOp::Ne, l_tag, zero);
            let one = this.emit_const(&mut cur.insts, Constant::I8(1));
            let present_bb = this.alloc_block();
            let join_bb = this.alloc_block();
            let res_val = this.alloc_val();
            let saved_vals = cur.block_vals.clone();

            let cur_bb = cur.cur_bb_id;
            let cur_params = std::mem::take(&mut cur.cur_bb_params);
            let cur_insts = std::mem::take(&mut cur.insts);
            comp.push(Block {
                id: cur_bb,
                hint: BlockHint::Normal,
                params: cur_params,
                insts: cur_insts,
                term: Term::Branch {
                    cond: both_present,
                    then_bb: present_bb,
                    then_args: vec![],
                    else_bb: join_bb,
                    else_args: vec![one],
                },
            });

            let mut p_cur = BlockCursor {
                cur_bb_id: present_bb,
                cur_bb_params: vec![],
                insts: vec![],
                block_vals: saved_vals.clone(),
            };
            let lv = this.read_option_payload(l_addr, l_base, l_payload, l_off, &mut p_cur)?;
            let rv = this.read_option_payload(r_addr, r_base, r_payload, r_off, &mut p_cur)?;
            let l_arr = match l_payload {
                ValueRepr::RuntimeArray(info) => Some(info),
                _ => None,
            };
            let r_arr = match r_payload {
                ValueRepr::RuntimeArray(info) => Some(info),
                _ => None,
            };
            let payload_eq = this.emit_values_equal(
                lv,
                rv,
                Some(l_pty),
                Some(r_pty),
                l_arr,
                r_arr,
                visiting,
                depth + 1,
                &mut p_cur,
                comp,
            )?;
            comp.push(Block {
                id: p_cur.cur_bb_id,
                hint: BlockHint::Normal,
                params: p_cur.cur_bb_params,
                insts: p_cur.insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![payload_eq],
                },
            });

            cur.cur_bb_id = join_bb;
            cur.cur_bb_params = vec![(res_val, Ty::I8)];
            cur.insts = vec![];
            cur.block_vals = saved_vals;
            Ok(res_val)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_option_vs_value_eq(
        &mut self,
        opt_addr: ValId,
        opt_base: crate::aggregate::PhysicalOrigin,
        payload: &ValueRepr,
        payload_ty: TypeId,
        payload_offset: u32,
        other: LoweredValue,
        other_ty: Option<TypeId>,
        other_arr_info: Option<&RuntimeArrayInfo>,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let tag = self.load_option_tag(&mut cursor.insts, opt_addr);
        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
        let present = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);
        self.emit_if_i8_else_false(present, cursor, completed, |this, cur, comp| {
            let inner =
                this.read_option_payload(opt_addr, opt_base, payload, payload_offset, cur)?;
            let inner_arr = match payload {
                ValueRepr::RuntimeArray(info) => Some(info),
                _ => None,
            };
            this.emit_values_equal(
                inner,
                other,
                Some(payload_ty),
                other_ty,
                inner_arr,
                other_arr_info,
                visiting,
                depth + 1,
                cur,
                comp,
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_enum_eq(
        &mut self,
        l_addr: ValId,
        l_parent_ty: Option<TypeId>,
        r_addr: ValId,
        r_parent_ty: Option<TypeId>,
        lv: &[VariantLayout],
        rv: &[VariantLayout],
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let l_tag = self.load_i32_tag(&mut cursor.insts, l_addr, 0);
        let r_tag = self.load_i32_tag(&mut cursor.insts, r_addr, 0);
        let tags_eq = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, l_tag, r_tag);
        if lv.iter().all(|v| v.fields.is_empty()) {
            return Ok(tags_eq);
        }
        self.emit_if_i8_else_false(tags_eq, cursor, completed, |this, cur, comp| {
            let tag_i64 = this.emit_convert(&mut cur.insts, ConvertOp::ZExt, l_tag, Ty::I64);
            let join_bb = this.alloc_block();
            let one_bb = this.alloc_block();
            let res_val = this.alloc_val();
            let saved_vals = cur.block_vals.clone();

            let mut cases = Vec::new();
            let mut arms = Vec::new();
            for (va, vb) in lv.iter().zip(rv.iter()) {
                if va.fields.is_empty() {
                    continue;
                }
                let arm_bb = this.alloc_block();
                cases.push(SwitchCase {
                    value: i64::from(va.tag),
                    target: arm_bb,
                    args: vec![],
                });
                arms.push((arm_bb, va, vb));
            }

            let cur_bb = cur.cur_bb_id;
            let cur_params = std::mem::take(&mut cur.cur_bb_params);
            let cur_insts = std::mem::take(&mut cur.insts);
            comp.push(Block {
                id: cur_bb,
                hint: BlockHint::Normal,
                params: cur_params,
                insts: cur_insts,
                term: Term::Switch {
                    val: tag_i64,
                    cases,
                    default_bb: one_bb,
                    default_args: vec![],
                },
            });

            let mut one_insts = Vec::new();
            let one = this.emit_const(&mut one_insts, Constant::I8(1));
            comp.push(Block {
                id: one_bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts: one_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![one],
                },
            });

            for (arm_bb, va, vb) in arms {
                let mut arm_cur = BlockCursor {
                    cur_bb_id: arm_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: saved_vals.clone(),
                };
                let arm_eq = this.emit_fields_eq(
                    l_addr,
                    &va.fields,
                    l_parent_ty,
                    Some(va.def),
                    r_addr,
                    &vb.fields,
                    r_parent_ty,
                    Some(vb.def),
                    visiting,
                    depth,
                    &mut arm_cur,
                    comp,
                )?;
                comp.push(Block {
                    id: arm_cur.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: arm_cur.cur_bb_params,
                    insts: arm_cur.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![arm_eq],
                    },
                });
            }

            cur.cur_bb_id = join_bb;
            cur.cur_bb_params = vec![(res_val, Ty::I8)];
            cur.insts = vec![];
            cur.block_vals = saved_vals;
            Ok(res_val)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_union_eq(
        &mut self,
        l_addr: ValId,
        l_off: u32,
        lm: &[UnionMemberLayout],
        r_addr: ValId,
        r_off: u32,
        rm: &[UnionMemberLayout],
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let l_tag = self.load_i32_tag(&mut cursor.insts, l_addr, 0);
        let r_tag = self.load_i32_tag(&mut cursor.insts, r_addr, 0);
        let tags_eq = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, l_tag, r_tag);
        if lm
            .iter()
            .all(|m| matches!(m.repr, ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never))
        {
            return Ok(tags_eq);
        }
        self.emit_if_i8_else_false(tags_eq, cursor, completed, |this, cur, comp| {
            let tag_i64 = this.emit_convert(&mut cur.insts, ConvertOp::ZExt, l_tag, Ty::I64);
            let join_bb = this.alloc_block();
            let one_bb = this.alloc_block();
            let res_val = this.alloc_val();
            let saved_vals = cur.block_vals.clone();

            let mut cases = Vec::new();
            let mut arms = Vec::new();
            for (ma, mb) in lm.iter().zip(rm.iter()) {
                if matches!(ma.repr, ValueRepr::Void | ValueRepr::Nil | ValueRepr::Never) {
                    continue;
                }
                let arm_bb = this.alloc_block();
                cases.push(SwitchCase {
                    value: i64::from(ma.tag),
                    target: arm_bb,
                    args: vec![],
                });
                arms.push((arm_bb, ma, mb));
            }

            let cur_bb = cur.cur_bb_id;
            let cur_params = std::mem::take(&mut cur.cur_bb_params);
            let cur_insts = std::mem::take(&mut cur.insts);
            comp.push(Block {
                id: cur_bb,
                hint: BlockHint::Normal,
                params: cur_params,
                insts: cur_insts,
                term: Term::Switch {
                    val: tag_i64,
                    cases,
                    default_bb: one_bb,
                    default_args: vec![],
                },
            });

            let mut one_insts = Vec::new();
            let one = this.emit_const(&mut one_insts, Constant::I8(1));
            comp.push(Block {
                id: one_bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts: one_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![one],
                },
            });

            for (arm_bb, ma, mb) in arms {
                let mut arm_cur = BlockCursor {
                    cur_bb_id: arm_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: saved_vals.clone(),
                };
                let lv = this.emit_load_at_offset(&mut arm_cur, l_addr, l_off, &ma.repr);
                let rv = this.emit_load_at_offset(&mut arm_cur, r_addr, r_off, &mb.repr);
                let l_arr = match &ma.repr {
                    ValueRepr::RuntimeArray(info) => Some(info),
                    _ => None,
                };
                let r_arr = match &mb.repr {
                    ValueRepr::RuntimeArray(info) => Some(info),
                    _ => None,
                };
                let arm_eq = this.emit_values_equal(
                    lv,
                    rv,
                    ma.ty,
                    mb.ty,
                    l_arr,
                    r_arr,
                    visiting,
                    depth + 1,
                    &mut arm_cur,
                    comp,
                )?;
                comp.push(Block {
                    id: arm_cur.cur_bb_id,
                    hint: BlockHint::Normal,
                    params: arm_cur.cur_bb_params,
                    insts: arm_cur.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![arm_eq],
                    },
                });
            }

            cur.cur_bb_id = join_bb;
            cur.cur_bb_params = vec![(res_val, Ty::I8)];
            cur.insts = vec![];
            cur.block_vals = saved_vals;
            Ok(res_val)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_indexed_eq_loop(
        &mut self,
        len_l: ValId,
        len_r: ValId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
        mut load_and_cmp: impl FnMut(
            &mut Self,
            ValId,
            &mut BlockCursor,
            &mut Vec<Block>,
        ) -> Result<ValId, LowerError>,
    ) -> Result<ValId, LowerError> {
        let len_eq = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, len_l, len_r);
        self.emit_if_i8_else_false(len_eq, cursor, completed, |this, cur, comp| {
            let i0 = this.emit_const(&mut cur.insts, Constant::I64(0));
            let hdr_bb = this.alloc_block();
            let body_bb = this.alloc_block();
            let next_bb = this.alloc_block();
            let join_bb = this.alloc_block();
            let i_val = this.alloc_val();
            let res_val = this.alloc_val();
            let saved_vals = cur.block_vals.clone();

            let cur_bb = cur.cur_bb_id;
            let cur_params = std::mem::take(&mut cur.cur_bb_params);
            let cur_insts = std::mem::take(&mut cur.insts);
            comp.push(Block {
                id: cur_bb,
                hint: BlockHint::Normal,
                params: cur_params,
                insts: cur_insts,
                term: Term::Jump {
                    target: hdr_bb,
                    args: vec![i0],
                },
            });

            let mut hdr_insts = Vec::new();
            let cont = this.emit_cmp(&mut hdr_insts, CmpOp::SLt, i_val, len_l);
            let one = this.emit_const(&mut hdr_insts, Constant::I8(1));
            comp.push(Block {
                id: hdr_bb,
                hint: BlockHint::Normal,
                params: vec![(i_val, Ty::I64)],
                insts: hdr_insts,
                term: Term::Branch {
                    cond: cont,
                    then_bb: body_bb,
                    then_args: vec![],
                    else_bb: join_bb,
                    else_args: vec![one],
                },
            });

            let mut body_cur = BlockCursor {
                cur_bb_id: body_bb,
                cur_bb_params: vec![],
                insts: vec![],
                block_vals: saved_vals.clone(),
            };
            let elem_eq = load_and_cmp(this, i_val, &mut body_cur, comp)?;
            let zero = this.emit_const(&mut body_cur.insts, Constant::I8(0));
            comp.push(Block {
                id: body_cur.cur_bb_id,
                hint: BlockHint::Normal,
                params: body_cur.cur_bb_params,
                insts: body_cur.insts,
                term: Term::Branch {
                    cond: elem_eq,
                    then_bb: next_bb,
                    then_args: vec![],
                    else_bb: join_bb,
                    else_args: vec![zero],
                },
            });

            let mut next_insts = Vec::new();
            let one_i64 = this.emit_const(&mut next_insts, Constant::I64(1));
            let i_next = this.alloc_val();
            next_insts.push(Inst {
                results: vec![(i_next, Ty::I64)],
                op: Op::IntBin {
                    op: IntBinOp::Add,
                    lhs: i_val,
                    rhs: one_i64,
                },
            });
            comp.push(Block {
                id: next_bb,
                hint: BlockHint::Normal,
                params: vec![],
                insts: next_insts,
                term: Term::Jump {
                    target: hdr_bb,
                    args: vec![i_next],
                },
            });

            cur.cur_bb_id = join_bb;
            cur.cur_bb_params = vec![(res_val, Ty::I8)];
            cur.insts = vec![];
            cur.block_vals = saved_vals;
            Ok(res_val)
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_bounded_array_eq(
        &mut self,
        l_addr: ValId,
        l_parent_ty: Option<TypeId>,
        l_elem: &ValueRepr,
        l_stride: u32,
        l_data_off: u32,
        r_addr: ValId,
        r_parent_ty: Option<TypeId>,
        r_elem: &ValueRepr,
        r_stride: u32,
        r_data_off: u32,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let l_elem_ty = self.child_array_elem_type_id(l_parent_ty);
        let r_elem_ty = self.child_array_elem_type_id(r_parent_ty);
        let len_l = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(len_l, Ty::I64)],
            op: Op::Load {
                addr: l_addr,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        let len_r = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(len_r, Ty::I64)],
            op: Op::Load {
                addr: r_addr,
                offset: 0,
                ty: Ty::I64,
                flags: MemFlags::natural(),
            },
        });
        self.emit_indexed_eq_loop(len_l, len_r, cursor, completed, |this, idx, cur, comp| {
            let lv = this.load_bounded_elem(cur, l_addr, idx, l_stride, l_data_off, l_elem);
            let rv = this.load_bounded_elem(cur, r_addr, idx, r_stride, r_data_off, r_elem);
            let l_arr = match l_elem {
                ValueRepr::RuntimeArray(info) => Some(info),
                _ => None,
            };
            let r_arr = match r_elem {
                ValueRepr::RuntimeArray(info) => Some(info),
                _ => None,
            };
            this.emit_values_equal(
                lv,
                rv,
                l_elem_ty,
                r_elem_ty,
                l_arr,
                r_arr,
                visiting,
                depth + 1,
                cur,
                comp,
            )
        })
    }

    fn load_bounded_elem(
        &mut self,
        cursor: &mut BlockCursor,
        base: ValId,
        idx: ValId,
        stride: u32,
        data_offset: u32,
        elem_repr: &ValueRepr,
    ) -> LoweredValue {
        let stride_val = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(stride)));
        let scaled = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(scaled, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Mul,
                lhs: idx,
                rhs: stride_val,
            },
        });
        let base_off = self.emit_const(&mut cursor.insts, Constant::I64(i64::from(data_offset)));
        let total_off = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(total_off, Ty::I64)],
            op: Op::IntBin {
                op: IntBinOp::Add,
                lhs: scaled,
                rhs: base_off,
            },
        });
        let elem_addr = self.alloc_val();
        cursor.insts.push(Inst {
            results: vec![(elem_addr, Ty::Ptr)],
            op: Op::PtrAdd {
                base,
                offset: total_off,
            },
        });
        self.load_from_addr(&mut cursor.insts, elem_addr, elem_repr)
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_runtime_array_eq(
        &mut self,
        lh: ValId,
        rh: ValId,
        lhs_ty: Option<TypeId>,
        rhs_ty: Option<TypeId>,
        li: &RuntimeArrayInfo,
        ri: &RuntimeArrayInfo,
        visiting: &mut HashSet<DefId>,
        depth: usize,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        if li.elem == ri.elem && repr_can_use_array_eq(&li.elem) {
            let imp = self.imports.array_eq();
            return Ok(self.call_rt_import_val(&mut cursor.insts, imp, &[lh, rh], Ty::I8));
        }
        let l_elem_ty = self.child_array_elem_type_id(lhs_ty);
        let r_elem_ty = self.child_array_elem_type_id(rhs_ty);
        let len_imp = self.imports.array_length();
        let len_l = self.call_rt_import_val(&mut cursor.insts, len_imp, &[lh], Ty::I64);
        let len_r = self.call_rt_import_val(&mut cursor.insts, len_imp, &[rh], Ty::I64);
        let get_imp = self.imports.array_get();
        self.emit_indexed_eq_loop(len_l, len_r, cursor, completed, |this, idx, cur, comp| {
            let raw_l = this.call_rt_import_val(&mut cur.insts, get_imp, &[lh, idx], Ty::I64);
            let raw_r = this.call_rt_import_val(&mut cur.insts, get_imp, &[rh, idx], Ty::I64);
            let lv = this.decode_array_elem_value(&mut cur.insts, raw_l, &li.elem);
            let rv = this.decode_array_elem_value(&mut cur.insts, raw_r, &ri.elem);
            let l_arr = match li.elem.as_ref() {
                ValueRepr::RuntimeArray(info) => Some(info),
                _ => None,
            };
            let r_arr = match ri.elem.as_ref() {
                ValueRepr::RuntimeArray(info) => Some(info),
                _ => None,
            };
            this.emit_values_equal(
                lv,
                rv,
                l_elem_ty,
                r_elem_ty,
                l_arr,
                r_arr,
                visiting,
                depth + 1,
                cur,
                comp,
            )
        })
    }
}

#[cfg(test)]
#[path = "structural_eq_test.rs"]
mod tests;
