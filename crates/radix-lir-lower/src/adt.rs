//! Nominal tagged `enum`/`discretio` lowering, general tagged `union` (`A ∪ B ...`)
//! widening/narrowing, variant/shared projections, unit-enum equality, and `TypeCheck`.

use crate::aggregate::{LocalStorage, LoweredValue, ResolvedPlace, fields_use_base};
use crate::layout::{
    AggregateLayoutKind, PhysicalLayout, UnionMemberLayout, ValueRepr, VariantLayout, peel_aliases,
    resolve_nominal_field_ty, resolve_variant_field_ty,
};
use crate::{BlockCursor, FnLowerer, LowerError, ScalarInfo, ScalarPolicy, refuse};
use radix_hir::DefId;
use radix_lexer::Symbol;
use radix_lir::{
    BitOp, Block, BlockHint, CmpOp, Constant, Inst, MemFlags, Op, SwitchCase, Term, TrapKind, Ty,
    ValId,
};
use radix_mir_core::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirBinOp, MirConstant, MirOperand,
    MirPlace, MirPlaceBase, MirProjection, MirTypeCheckOp,
};
use radix_types::{AppliedArg, Primitive, Type, TypeId};

impl FnLowerer<'_> {
    pub(crate) fn load_i32_tag(
        &mut self,
        insts: &mut Vec<Inst>,
        addr: ValId,
        offset: i32,
    ) -> ValId {
        let tag = self.alloc_val();
        insts.push(Inst {
            results: vec![(tag, Ty::I32)],
            op: Op::Load {
                addr,
                offset,
                ty: Ty::I32,
                flags: MemFlags::natural(),
            },
        });
        tag
    }

    pub(crate) fn store_i32_tag(&mut self, insts: &mut Vec<Inst>, addr: ValId, tag: i32) {
        let tag_val = self.emit_const(insts, Constant::I32(tag));
        insts.push(Inst {
            results: vec![],
            op: Op::Store {
                addr,
                offset: 0,
                val: tag_val,
                flags: MemFlags::natural(),
            },
        });
    }

    /// Return the tag of a `ValueRepr::Nil` member inside a general `Union`, if present.
    pub(crate) fn union_nil_tag(layout: &PhysicalLayout) -> Option<i32> {
        let AggregateLayoutKind::Union { members, .. } = &layout.kind else {
            return None;
        };
        members
            .iter()
            .find(|m| matches!(m.repr, ValueRepr::Nil))
            .map(|m| m.tag)
    }

    /// Pick a scalar hint when lowering a `MirConstant` into a general `Union` destination.
    pub(crate) fn scalar_hint_for_union(
        c: &MirConstant,
        members: &[UnionMemberLayout],
    ) -> Option<ScalarInfo> {
        let mut matched: Option<ScalarInfo> = None;
        for m in members {
            let ValueRepr::Scalar(info) = m.repr else {
                continue;
            };
            let ok = match c {
                MirConstant::Bool(_) => matches!(info.policy, ScalarPolicy::Bool),
                MirConstant::Float(_) => matches!(info.policy, ScalarPolicy::Float),
                MirConstant::Int(_) => {
                    !matches!(info.policy, ScalarPolicy::Bool | ScalarPolicy::Float)
                }
                _ => false,
            };
            if ok {
                if matched.is_some() {
                    return None;
                }
                matched = Some(info);
            }
        }
        matched
    }

    /// Lower `MirAggregateKind::EnumVariant(variant_def)` into `destination`.
    pub(crate) fn lower_enum_variant_construct(
        &mut self,
        destination: &MirPlace,
        aggregate: &MirAggregate,
        variant_def: DefId,
        enum_layout: PhysicalLayout,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let AggregateLayoutKind::Enum { variants, .. } = &enum_layout.kind else {
            return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
        };
        let Some(variant) = variants.iter().find(|v| v.def == variant_def).cloned() else {
            return Err(refuse("aggregate-construct-unknown-variant", &self.name));
        };

        let dest = self.resolve_place_typed(destination, cursor, completed)?;
        let ResolvedPlace::Physical {
            addr: dst_addr,
            layout: dst_layout,
            base: dst_base,
        } = dest
        else {
            return Err(refuse("aggregate-construct-dest-mismatch", &self.name));
        };

        let direct_enum = dst_layout == enum_layout;
        let needs_staging = !direct_enum || fields_use_base(&aggregate.fields, &dst_base);
        let target_slot = if needs_staging && enum_layout.size > 0 {
            Some(self.alloc_layout_slot(enum_layout.size, enum_layout.align))
        } else {
            None
        };
        let target_addr = match target_slot {
            Some(slot) => self.emit_stack_addr(&mut cursor.insts, slot),
            None => dst_addr,
        };

        match enum_variant_gap_zero_stores(&enum_layout, &variant, &aggregate.fields) {
            Some(gaps) => {
                for (offset, zero) in gaps {
                    let zero_val = self.emit_const(&mut cursor.insts, zero);
                    self.emit_store_at(&mut cursor.insts, target_addr, offset, zero_val);
                }
            }
            None => self.emit_mem_zero(&mut cursor.insts, target_addr, enum_layout.size),
        }
        self.store_i32_tag(&mut cursor.insts, target_addr, variant.tag);

        match &aggregate.fields {
            MirAggregateFields::Named(named) => {
                for item in named {
                    let Some(field) = variant.fields.iter().find(|f| f.name == item.name) else {
                        return Err(refuse("aggregate-construct-unknown-field", &self.name));
                    };
                    let val = self.lower_typed_operand(
                        &item.value,
                        cursor,
                        completed,
                        Some(&field.repr),
                    )?;
                    self.store_into_offset(
                        target_addr,
                        field.offset,
                        &field.repr,
                        val,
                        cursor,
                        completed,
                    )?;
                }
            }
            MirAggregateFields::Ordered(items) => {
                let mut field_idx = 0usize;
                for item in items {
                    match item {
                        MirAggregateItem::Operand(op) => {
                            let Some(field) = variant.fields.get(field_idx) else {
                                return Err(refuse(
                                    "aggregate-construct-variant-arity",
                                    &self.name,
                                ));
                            };
                            let val =
                                self.lower_typed_operand(op, cursor, completed, Some(&field.repr))?;
                            self.store_into_offset(
                                target_addr,
                                field.offset,
                                &field.repr,
                                val,
                                cursor,
                                completed,
                            )?;
                            field_idx += 1;
                        }
                        MirAggregateItem::Spread(op) => {
                            let spread_ty = self.operand_type_id(op);
                            let spread = self.lower_typed_operand(op, cursor, completed, None)?;
                            let (src_addr, src_layout) = match spread {
                                LoweredValue::Physical { addr, layout, .. } => (addr, layout),
                                LoweredValue::Handle {
                                    ptr,
                                    kind: kind @ crate::layout::HandleKind::BoxedStruct(_),
                                } => {
                                    let layout = crate::deep_copy::unbox_nominal_for_ty(
                                        self.mir_ctx,
                                        kind,
                                        spread_ty,
                                        &self.name,
                                        self.channel_handles,
                                    )?;
                                    (ptr, layout)
                                }
                                _ => return Err(refuse("variant-spread", &self.name)),
                            };
                            match src_layout.kind {
                                AggregateLayoutKind::Tuple(members) => {
                                    for member in members {
                                        let Some(field) = variant.fields.get(field_idx) else {
                                            return Err(refuse(
                                                "aggregate-construct-variant-arity",
                                                &self.name,
                                            ));
                                        };
                                        let m_addr = self.emit_ptr_offset(
                                            &mut cursor.insts,
                                            src_addr,
                                            member.offset,
                                        );
                                        let val = self.load_from_addr(
                                            &mut cursor.insts,
                                            m_addr,
                                            &member.repr,
                                        );
                                        self.store_into_offset(
                                            target_addr,
                                            field.offset,
                                            &field.repr,
                                            val,
                                            cursor,
                                            completed,
                                        )?;
                                        field_idx += 1;
                                    }
                                }
                                AggregateLayoutKind::Struct { fields, .. }
                                | AggregateLayoutKind::Record(fields) => {
                                    for sf in fields {
                                        let Some(field) = variant.fields.get(field_idx) else {
                                            return Err(refuse(
                                                "aggregate-construct-variant-arity",
                                                &self.name,
                                            ));
                                        };
                                        let f_addr = self.emit_ptr_offset(
                                            &mut cursor.insts,
                                            src_addr,
                                            sf.offset,
                                        );
                                        let val = self.load_from_addr(
                                            &mut cursor.insts,
                                            f_addr,
                                            &sf.repr,
                                        );
                                        self.store_into_offset(
                                            target_addr,
                                            field.offset,
                                            &field.repr,
                                            val,
                                            cursor,
                                            completed,
                                        )?;
                                        field_idx += 1;
                                    }
                                }
                                _ => return Err(refuse("variant-spread", &self.name)),
                            }
                        }
                    }
                }
                if field_idx != variant.fields.len() {
                    return Err(refuse("aggregate-construct-variant-arity", &self.name));
                }
            }
            MirAggregateFields::Keyed(_) => {
                return Err(refuse("aggregate-construct-kind-mismatch", &self.name));
            }
        }

        if direct_enum {
            if needs_staging && enum_layout.size > 0 {
                self.emit_mem_copy(&mut cursor.insts, dst_addr, target_addr, enum_layout.size);
            }
            return Ok(());
        }

        let built = LoweredValue::Physical {
            addr: target_addr,
            layout: enum_layout,
            base_place: match target_slot {
                Some(slot) => crate::aggregate::PhysicalOrigin::FreshSlot(slot),
                None => crate::aggregate::PhysicalOrigin::Place(dst_base.clone()),
            },
        };
        match &dst_layout.kind {
            AggregateLayoutKind::Option { .. } => self.write_option_into_addr(
                dst_addr,
                crate::aggregate::PhysicalOrigin::Place(dst_base),
                &dst_layout,
                built,
                cursor,
                completed,
            ),
            AggregateLayoutKind::Union { .. } => self.write_union_into_addr(
                dst_addr,
                crate::aggregate::PhysicalOrigin::Place(dst_base),
                &dst_layout,
                built,
                cursor,
                completed,
            ),
            _ => Err(refuse("aggregate-construct-dest-mismatch", &self.name)),
        }
    }

    /// Resolve a `@ shared` (`@ commune`) field across all variants of an `Enum`.
    pub(crate) fn resolve_enum_shared_field(
        &self,
        variants: &[VariantLayout],
        sym: Symbol,
    ) -> Result<(u32, ValueRepr), LowerError> {
        let mut found: Option<(u32, ValueRepr)> = None;
        for variant in variants {
            let Some(field) = variant.fields.iter().find(|f| f.name == sym) else {
                return Err(refuse("place-projection-unknown-field", &self.name));
            };
            match &found {
                None => found = Some((field.offset, field.repr.clone())),
                Some((off, repr)) if *off == field.offset && *repr == field.repr => {}
                Some(_) => return Err(refuse("enum-shared-field-mismatch", &self.name)),
            }
        }
        found.ok_or_else(|| refuse("place-projection-unknown-field", &self.name))
    }

    /// Project `MirProjection::VariantField { variant, field }` with a runtime tag guard,
    /// eliding the guard when `direct_key` already proves `variant_def`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn project_enum_variant_field(
        &mut self,
        addr: ValId,
        static_offset: u32,
        variants: &[VariantLayout],
        variant_def: DefId,
        field_sym: Symbol,
        direct_key: Option<(crate::variant_tag::PlaceKey, u32)>,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(u32, ValueRepr), LowerError> {
        let Some(variant) = variants.iter().find(|v| v.def == variant_def) else {
            return Err(refuse("place-projection-unknown-variant", &self.name));
        };
        let Some(field) = variant.fields.iter().find(|f| f.name == field_sym) else {
            return Err(refuse("place-projection-unknown-field", &self.name));
        };

        if direct_key.is_some_and(|key| self.known_variants.get(&key) == Some(&variant_def)) {
            return Ok((field.offset, field.repr.clone()));
        }

        let (tag_addr, tag_off) = match i32::try_from(static_offset) {
            Ok(off) => (addr, off),
            Err(_) => (
                self.emit_ptr_offset(&mut cursor.insts, addr, static_offset),
                0,
            ),
        };
        let tag = self.load_i32_tag(&mut cursor.insts, tag_addr, tag_off);
        let expected = self.emit_const(&mut cursor.insts, Constant::I32(variant.tag));
        let wrong = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, expected);
        self.emit_trap_branch(cursor, completed, wrong, TrapKind::ProgramLogic);
        if let Some(key) = direct_key {
            self.known_variants.insert(key, variant_def);
        }

        Ok((field.offset, field.repr.clone()))
    }

    /// Return `true` if `layout` is a unit-only `Enum` (all variants have zero payload fields).
    fn is_unit_enum(layout: &PhysicalLayout) -> bool {
        let AggregateLayoutKind::Enum { variants, .. } = &layout.kind else {
            return false;
        };
        variants
            .iter()
            .all(|v| v.fields.iter().all(|f| f.repr.storage_size() == 0))
    }

    /// Lower `==` / `!=` when both operands are the same unit-only `Enum`.
    pub(crate) fn try_lower_unit_enum_eq(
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
        let Some(lhs_repr) = self.peek_operand_repr(lhs_op, &cursor.block_vals) else {
            return Ok(None);
        };
        let Some(rhs_repr) = self.peek_operand_repr(rhs_op, &cursor.block_vals) else {
            return Ok(None);
        };
        let (ValueRepr::Physical(l_layout), ValueRepr::Physical(r_layout)) = (lhs_repr, rhs_repr)
        else {
            return Ok(None);
        };
        let (
            AggregateLayoutKind::Enum { def: l_def, .. },
            AggregateLayoutKind::Enum { def: r_def, .. },
        ) = (&l_layout.kind, &r_layout.kind)
        else {
            return Ok(None);
        };
        if l_def != r_def || !Self::is_unit_enum(&l_layout) {
            return Ok(None);
        }
        let LoweredValue::Physical { addr: l_addr, .. } =
            self.lower_typed_operand(lhs_op, cursor, completed, None)?
        else {
            return Ok(None);
        };
        let LoweredValue::Physical { addr: r_addr, .. } =
            self.lower_typed_operand(rhs_op, cursor, completed, None)?
        else {
            return Ok(None);
        };
        let l_tag = self.load_i32_tag(&mut cursor.insts, l_addr, 0);
        let r_tag = self.load_i32_tag(&mut cursor.insts, r_addr, 0);
        let cmp = if matches!(op, MirBinOp::Eq) {
            CmpOp::Eq
        } else {
            CmpOp::Ne
        };
        let res = self.emit_cmp(&mut cursor.insts, cmp, l_tag, r_tag);
        Ok(Some((res, dst_info)))
    }

    /// Peek the `ValueRepr` of an operand without emitting instructions.
    pub(crate) fn peek_operand_repr(
        &self,
        op: &MirOperand,
        block_vals: &std::collections::HashMap<radix_mir_core::MirValueId, LoweredValue>,
    ) -> Option<ValueRepr> {
        match op {
            MirOperand::Constant(MirConstant::Nil) => Some(ValueRepr::Nil),
            MirOperand::Constant(MirConstant::Unit) => Some(ValueRepr::Void),
            MirOperand::Constant(MirConstant::Magnus(_)) => {
                Some(ValueRepr::Handle(crate::layout::HandleKind::Inf))
            }
            MirOperand::Constant(MirConstant::Decimal { .. }) => {
                Some(ValueRepr::Handle(crate::layout::HandleKind::Decimal))
            }
            MirOperand::Constant(MirConstant::Rational { .. }) => {
                Some(ValueRepr::Handle(crate::layout::HandleKind::Rational))
            }
            MirOperand::Constant(_) => None,
            MirOperand::Value(id) => block_vals
                .get(id)
                .and_then(Self::peek_value_repr)
                .or_else(|| {
                    let ty = *self.block_val_tys.get(id)?;
                    match crate::layout::classify_repr_with_channels(
                        self.mir_ctx,
                        radix_mir_core::MirType::semantic(ty),
                        &self.name,
                        self.channel_handles,
                    )
                    .ok()?
                    {
                        repr @ ValueRepr::RuntimeArray(_) => Some(repr),
                        _ => None,
                    }
                })
                .or_else(|| {
                    self.val_reprs
                        .get(id)
                        .filter(|repr| !matches!(repr, ValueRepr::RuntimeArray(_)))
                        .cloned()
                }),
            MirOperand::Temp(id) => self.temp_storage.get(id).map(Self::repr_of_storage),
            MirOperand::Place(place) => {
                let storage = self.base_storage(&place.base).ok()?;
                let mut repr = Self::repr_of_storage(storage);
                let mut sem_ty = match place.base {
                    MirPlaceBase::Local(id) => self.local_tys.get(&id).copied(),
                    MirPlaceBase::Temp(id) => self.temp_tys.get(&id).copied(),
                };
                for proj in &place.projections {
                    if let ValueRepr::Handle(
                        kind @ (crate::layout::HandleKind::BoxedStruct(_)
                        | crate::layout::HandleKind::BoxedEnum(_)),
                    ) = repr
                    {
                        let layout = crate::deep_copy::unbox_nominal_for_ty(
                            self.mir_ctx,
                            kind,
                            sem_ty,
                            &self.name,
                            self.channel_handles,
                        )
                        .ok()?;
                        repr = ValueRepr::Physical(layout);
                    }
                    let next_ty =
                        sem_ty
                            .and_then(|t| peel_aliases(self.mir_ctx, t))
                            .and_then(|p| match (proj, self.types.get(p)) {
                                (MirProjection::Field(sym), Type::Record(fields)) => {
                                    fields.get(sym).copied()
                                }
                                (MirProjection::Field(sym), Type::Struct(_) | Type::Enum(_))
                                | (MirProjection::Field(sym), Type::Applied(_, _)) => {
                                    crate::layout::resolve_nominal_field_ty(
                                        self.mir_ctx,
                                        p,
                                        *sym,
                                        &self.name,
                                    )
                                    .ok()
                                    .flatten()
                                }
                                (
                                    MirProjection::VariantField { variant, field },
                                    Type::Enum(_) | Type::Applied(_, _),
                                ) => crate::layout::resolve_variant_field_ty(
                                    self.mir_ctx,
                                    p,
                                    *variant,
                                    *field,
                                    &self.name,
                                )
                                .ok()
                                .flatten(),
                                (
                                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                                    Type::Map(_, v) | Type::Ledger(_, v),
                                ) => Some(*v),
                                (
                                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                                    Type::Array(e)
                                    | Type::RangedArray { element: e, .. }
                                    | Type::BoundedArray { element: e, .. }
                                    | Type::Cursor(e)
                                    | Type::AsyncCursor(e, _),
                                ) => Some(*e),
                                _ => None,
                            });
                    repr = match (proj, repr) {
                        (
                            MirProjection::Field(sym),
                            ValueRepr::Physical(PhysicalLayout {
                                kind:
                                    AggregateLayoutKind::Record(fields)
                                    | AggregateLayoutKind::Struct { fields, .. },
                                ..
                            }),
                        ) => fields.into_iter().find(|f| f.name == *sym)?.repr,
                        (
                            MirProjection::Field(sym),
                            ValueRepr::Physical(PhysicalLayout {
                                kind: AggregateLayoutKind::Enum { variants, .. },
                                ..
                            }),
                        ) => self
                            .resolve_enum_shared_field(&variants, *sym)
                            .ok()
                            .map(|(_, r)| r)
                            .or_else(|| {
                                self.is_fault_enum_message_sym(&variants, *sym)
                                    .then_some(ValueRepr::Handle(crate::layout::HandleKind::Text))
                            })?,
                        (
                            MirProjection::VariantField { variant, field },
                            ValueRepr::Physical(PhysicalLayout {
                                kind: AggregateLayoutKind::Enum { variants, .. },
                                ..
                            }),
                        ) => {
                            variants
                                .into_iter()
                                .find(|v| v.def == *variant)?
                                .fields
                                .into_iter()
                                .find(|f| f.name == *field)?
                                .repr
                        }
                        (
                            MirProjection::Index(MirOperand::Constant(MirConstant::Int(i)))
                            | MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(i))),
                            ValueRepr::Physical(PhysicalLayout {
                                kind: AggregateLayoutKind::Tuple(members),
                                ..
                            }),
                        ) => {
                            usize::try_from(*i)
                                .ok()
                                .and_then(|idx| members.into_iter().nth(idx))?
                                .repr
                        }
                        (
                            MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                            ValueRepr::Physical(PhysicalLayout {
                                kind: AggregateLayoutKind::BoundedArray { elem, .. },
                                ..
                            }),
                        ) => *elem,
                        (
                            MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                            ValueRepr::RuntimeArray(info),
                        ) => *info.elem,
                        (
                            MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                            ValueRepr::Handle(
                                crate::layout::HandleKind::Map | crate::layout::HandleKind::Ledger,
                            ),
                        ) => {
                            let val_ty = next_ty?;
                            crate::layout::classify_repr_with_channels(
                                self.mir_ctx,
                                radix_mir_core::MirType::semantic(val_ty),
                                &self.name,
                                self.channel_handles,
                            )
                            .ok()?
                        }
                        _ => return None,
                    };
                    sem_ty = next_ty;
                }
                Some(repr)
            }
        }
    }

    pub(crate) fn repr_of_storage(storage: &LocalStorage) -> ValueRepr {
        match storage {
            LocalStorage::Void => ValueRepr::Void,
            LocalStorage::Nil => ValueRepr::Nil,
            LocalStorage::Scalar { info, .. } => ValueRepr::Scalar(*info),
            LocalStorage::Physical { layout, .. } => ValueRepr::Physical(layout.clone()),
            LocalStorage::RuntimeArray { info, .. } => ValueRepr::RuntimeArray(info.clone()),
            LocalStorage::Handle { kind, .. } => ValueRepr::Handle(*kind),
        }
    }

    fn peek_value_repr(val: &LoweredValue) -> Option<ValueRepr> {
        match val {
            LoweredValue::Void => Some(ValueRepr::Void),
            LoweredValue::Nil => Some(ValueRepr::Nil),
            LoweredValue::Scalar(_, info) => Some(ValueRepr::Scalar(*info)),
            LoweredValue::Physical { layout, .. } => Some(ValueRepr::Physical(layout.clone())),
            LoweredValue::RuntimeArray { info, .. } => Some(ValueRepr::RuntimeArray(info.clone())),
            LoweredValue::Handle { kind, .. } => Some(ValueRepr::Handle(*kind)),
        }
    }

    /// Find the unique union member matching a [`ValueRepr`].
    fn find_union_member<'m>(
        &self,
        members: &'m [UnionMemberLayout],
        repr: &ValueRepr,
    ) -> Result<&'m UnionMemberLayout, LowerError> {
        let mut found: Option<&'m UnionMemberLayout> = None;
        for m in members {
            let matches = match (&m.repr, repr) {
                (ValueRepr::Scalar(a), ValueRepr::Scalar(b)) => {
                    a.policy == b.policy && a.bit_width == b.bit_width && a.ty == b.ty
                }
                (a, b) => a == b,
            };
            if matches {
                if found.is_some() {
                    return Err(refuse("ambiguous-union-member", &self.name));
                }
                found = Some(m);
            }
        }
        found.ok_or_else(|| refuse("union-member-mismatch", &self.name))
    }

    /// Find the unique union member matching a [`LoweredValue`].
    fn find_union_member_for_value<'m>(
        &self,
        members: &'m [UnionMemberLayout],
        val: &LoweredValue,
    ) -> Result<&'m UnionMemberLayout, LowerError> {
        let mut found: Option<&'m UnionMemberLayout> = None;
        for m in members {
            let matches = match (&m.repr, val) {
                (ValueRepr::Void, LoweredValue::Void) => true,
                (ValueRepr::Nil, LoweredValue::Nil) => true,
                (ValueRepr::Scalar(a), LoweredValue::Scalar(_, b)) => {
                    a.policy == b.policy && a.bit_width == b.bit_width && a.ty == b.ty
                }
                (ValueRepr::Physical(a), LoweredValue::Physical { layout: b, .. }) => a == b,
                (ValueRepr::RuntimeArray(a), LoweredValue::RuntimeArray { info: b, .. }) => a == b,
                (ValueRepr::Handle(a), LoweredValue::Handle { kind: b, .. }) => a == b,
                _ => false,
            };
            if matches {
                if found.is_some() {
                    return Err(refuse("ambiguous-union-member", &self.name));
                }
                found = Some(m);
            }
        }
        found.ok_or_else(|| refuse("union-member-mismatch", &self.name))
    }

    /// Write a value (identical `Union`, subset `Union`, `Option`, `Nil`, or concrete member)
    /// into a `Union` destination address.
    pub(crate) fn write_union_into_addr(
        &mut self,
        dst_addr: ValId,
        dst_base: crate::aggregate::PhysicalOrigin,
        layout: &PhysicalLayout,
        value: LoweredValue,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        let AggregateLayoutKind::Union {
            payload_offset,
            members,
        } = &layout.kind
        else {
            return Err(refuse("union-dest-mismatch", &self.name));
        };
        let payload_offset = *payload_offset;
        let members = members.clone();

        // 1. Identical Union layout: copy directly.
        if let LoweredValue::Physical {
            addr: src_addr,
            layout: src_layout,
            base_place: src_base,
        } = &value
            && src_layout == layout
        {
            self.copy_physical(
                &mut cursor.insts,
                dst_addr,
                &dst_base,
                *src_addr,
                src_base,
                layout,
            );
            return Ok(());
        }

        // 2. Subset Union -> Superset Union: switch on source tag and re-tag into destination.
        if let LoweredValue::Physical {
            addr: src_addr,
            layout: src_layout,
            base_place: src_base,
        } = &value
            && let AggregateLayoutKind::Union {
                payload_offset: src_payload_offset,
                members: src_members,
            } = &src_layout.kind
        {
            let src_addr = *src_addr;
            let src_payload_offset = *src_payload_offset;
            let src_members = src_members.clone();
            let src_layout = src_layout.clone();
            let needs_staging = !dst_base.is_disjoint_from(src_base);
            let safe_src = if needs_staging {
                self.snapshot_physical(&mut cursor.insts, src_addr, &src_layout)
            } else {
                src_addr
            };

            let src_tag = self.load_i32_tag(&mut cursor.insts, safe_src, 0);
            let join_bb = self.alloc_block();
            let trap_bb = self.alloc_block();
            let mut cases = Vec::with_capacity(src_members.len());
            let mut arm_blocks = Vec::with_capacity(src_members.len());
            for sm in &src_members {
                let Ok(target_m) = self.find_union_member(&members, &sm.repr) else {
                    continue;
                };
                let arm_bb = self.alloc_block();
                cases.push(SwitchCase {
                    value: i64::from(sm.tag),
                    target: arm_bb,
                    args: vec![],
                });
                arm_blocks.push((arm_bb, sm.clone(), target_m.clone()));
            }
            if arm_blocks.is_empty() {
                return Err(refuse("union-member-mismatch", &self.name));
            }

            let cur_bb = cursor.cur_bb_id;
            let cur_params = std::mem::take(&mut cursor.cur_bb_params);
            let cur_insts = std::mem::take(&mut cursor.insts);
            completed.push(Block {
                id: cur_bb,
                params: cur_params,
                insts: cur_insts,
                term: Term::Switch {
                    val: src_tag,
                    cases,
                    default_bb: trap_bb,
                    default_args: vec![],
                },
                hint: BlockHint::Normal,
            });

            let mut trap_insts = Vec::new();
            let msg_id = self
                .data
                .intern_text(radix_runtime_contract::trap::text::MUT_UNION_MEMBER_CHANGED);
            let msg_ptr = self.emit_data_addr(&mut trap_insts, msg_id);
            let kind_val = self.emit_const(
                &mut trap_insts,
                Constant::I32(radix_abi::TRAP_KIND_PROGRAM_LOGIC),
            );
            let trap_imp = self.imports.trap();
            self.call_rt_import_void(&mut trap_insts, trap_imp, &[msg_ptr, kind_val]);
            self.extra_blocks.push(Block {
                id: trap_bb,
                params: vec![],
                insts: trap_insts,
                term: Term::Trap {
                    kind: TrapKind::ProgramLogic,
                    site: 0,
                },
                hint: BlockHint::Cold,
            });

            for (arm_bb, sm, target_m) in arm_blocks {
                let mut arm_cursor = BlockCursor {
                    cur_bb_id: arm_bb,
                    cur_bb_params: vec![],
                    insts: vec![],
                    block_vals: cursor.block_vals.clone(),
                };
                self.emit_mem_zero(&mut arm_cursor.insts, dst_addr, layout.size);
                self.store_i32_tag(&mut arm_cursor.insts, dst_addr, target_m.tag);
                let payload_val = self.read_option_payload(
                    safe_src,
                    crate::aggregate::PhysicalOrigin::Unknown,
                    &sm.repr,
                    src_payload_offset,
                    &mut arm_cursor,
                )?;
                self.store_into_offset(
                    dst_addr,
                    payload_offset,
                    &target_m.repr,
                    payload_val,
                    &mut arm_cursor,
                    completed,
                )?;
                completed.push(Block {
                    id: arm_cursor.cur_bb_id,
                    params: arm_cursor.cur_bb_params,
                    insts: arm_cursor.insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![],
                    },
                    hint: BlockHint::Normal,
                });
            }

            cursor.cur_bb_id = join_bb;
            return Ok(());
        }

        // 3. Option<T> -> nullable Union([..., T, ..., None]): branch on presence tag.
        if let LoweredValue::Physical {
            addr: src_addr,
            layout: src_layout,
            base_place: src_base,
        } = &value
            && let AggregateLayoutKind::Option {
                payload: opt_payload,
                payload_offset: opt_payload_offset,
                ..
            } = &src_layout.kind
        {
            let Some(nil_tag) = Self::union_nil_tag(layout) else {
                return Err(refuse("union-member-mismatch", &self.name));
            };
            let target_m = self.find_union_member(&members, opt_payload)?.clone();
            let opt_payload = (**opt_payload).clone();
            let opt_payload_offset = *opt_payload_offset;
            let needs_staging = !dst_base.is_disjoint_from(src_base);
            let safe_src = if needs_staging {
                self.snapshot_physical(&mut cursor.insts, *src_addr, src_layout)
            } else {
                *src_addr
            };

            let opt_tag = self.load_option_tag(&mut cursor.insts, safe_src);
            let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));
            let is_some = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, opt_tag, zero);
            let some_bb = self.alloc_block();
            let none_bb = self.alloc_block();
            let join_bb = self.alloc_block();

            let cur_bb = cursor.cur_bb_id;
            let cur_params = std::mem::take(&mut cursor.cur_bb_params);
            let cur_insts = std::mem::take(&mut cursor.insts);
            completed.push(Block {
                id: cur_bb,
                params: cur_params,
                insts: cur_insts,
                term: Term::Branch {
                    cond: is_some,
                    then_bb: some_bb,
                    then_args: vec![],
                    else_bb: none_bb,
                    else_args: vec![],
                },
                hint: BlockHint::Normal,
            });

            // Some branch
            let mut some_cursor = BlockCursor {
                cur_bb_id: some_bb,
                cur_bb_params: vec![],
                insts: vec![],
                block_vals: cursor.block_vals.clone(),
            };
            self.emit_mem_zero(&mut some_cursor.insts, dst_addr, layout.size);
            self.store_i32_tag(&mut some_cursor.insts, dst_addr, target_m.tag);
            let payload_val = self.read_option_payload(
                safe_src,
                crate::aggregate::PhysicalOrigin::Unknown,
                &opt_payload,
                opt_payload_offset,
                &mut some_cursor,
            )?;
            self.store_into_offset(
                dst_addr,
                payload_offset,
                &target_m.repr,
                payload_val,
                &mut some_cursor,
                completed,
            )?;
            completed.push(Block {
                id: some_cursor.cur_bb_id,
                params: some_cursor.cur_bb_params,
                insts: some_cursor.insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
                hint: BlockHint::Normal,
            });

            // None branch
            let mut none_insts = Vec::new();
            self.emit_mem_zero(&mut none_insts, dst_addr, layout.size);
            self.store_i32_tag(&mut none_insts, dst_addr, nil_tag);
            completed.push(Block {
                id: none_bb,
                params: vec![],
                insts: none_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![],
                },
                hint: BlockHint::Normal,
            });

            cursor.cur_bb_id = join_bb;
            return Ok(());
        }

        // 4. Concrete member value (Scalar, Handle, RuntimeArray, Physical, Nil, Void).
        let member = self.find_union_member_for_value(&members, &value)?.clone();

        let staged_value = match value {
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
            other => other,
        };

        self.emit_mem_zero(&mut cursor.insts, dst_addr, layout.size);
        self.store_i32_tag(&mut cursor.insts, dst_addr, member.tag);
        self.store_into_offset(
            dst_addr,
            payload_offset,
            &member.repr,
            staged_value,
            cursor,
            completed,
        )
    }

    /// Narrow a general `Union` value down to a concrete member `dst_repr` with a runtime tag check.
    pub(crate) fn extract_union_member(
        &mut self,
        src_addr: ValId,
        src_base: crate::aggregate::PhysicalOrigin,
        src_layout: &PhysicalLayout,
        dst_repr: &ValueRepr,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<LoweredValue, LowerError> {
        let AggregateLayoutKind::Union {
            payload_offset,
            members,
        } = &src_layout.kind
        else {
            return Err(refuse("union-extract-non-union", &self.name));
        };
        let member = self.find_union_member(members, dst_repr)?.clone();
        let tag = self.load_i32_tag(&mut cursor.insts, src_addr, 0);
        let expected = self.emit_const(&mut cursor.insts, Constant::I32(member.tag));
        let wrong = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, expected);
        self.emit_message_trap_branch(
            cursor,
            completed,
            wrong,
            radix_runtime_contract::trap::text::MUT_UNION_MEMBER_CHANGED,
            radix_abi::TRAP_KIND_PROGRAM_LOGIC,
            TrapKind::ProgramLogic,
        );
        self.read_option_payload(src_addr, src_base, &member.repr, *payload_offset, cursor)
    }

    /// Lower `MirIntrinsic::TypeCheck(op)` into an `i8` boolean stored at `destination`.
    pub(crate) fn lower_type_check(
        &mut self,
        destination: &Option<MirPlace>,
        op: &MirTypeCheckOp,
        args: &[MirOperand],
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<(), LowerError> {
        if args.len() != 1 {
            return Err(refuse("runtime-call-type-check", &self.name));
        }
        let arg = &args[0];
        let val = self.lower_typed_operand(arg, cursor, completed, None)?;
        let source_ty = match arg {
            MirOperand::Place(place) => self
                .resolve_place_semantic_ty(place)
                .ok()
                .or_else(|| self.operand_type_id(arg)),
            _ => self.operand_type_id(arg),
        }
        .and_then(|t| peel_aliases(self.mir_ctx, t));
        let raw_hit = match &val {
            LoweredValue::Physical {
                addr,
                layout:
                    PhysicalLayout {
                        kind: AggregateLayoutKind::Enum { def, variants, .. },
                        ..
                    },
                ..
            } => self.emit_enum_type_check(
                *addr,
                *def,
                source_ty,
                variants,
                op.ty.semantic_id(),
                &mut cursor.insts,
            )?,

            LoweredValue::Physical {
                addr,
                layout:
                    PhysicalLayout {
                        kind:
                            AggregateLayoutKind::Union {
                                payload_offset,
                                members,
                            },
                        ..
                    },
                ..
            } => self.emit_union_type_check(
                *addr,
                *payload_offset,
                members,
                op.ty.semantic_id(),
                cursor,
                completed,
            )?,

            LoweredValue::Physical {
                addr,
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
                ..
            } => self.emit_option_type_check(
                *addr,
                *payload_ty,
                payload,
                *payload_offset,
                op.ty.semantic_id(),
                cursor,
                completed,
            )?,

            LoweredValue::Handle {
                ptr,
                kind: crate::layout::HandleKind::Value,
            } => self.emit_value_type_check_structural(
                *ptr,
                op.ty.semantic_id(),
                cursor,
                completed,
                0,
            )?,

            _ => {
                let operand_atom = self.resolve_operand_atom(arg, &val)?;
                let matched = self.atom_matches_target(operand_atom, op.ty.semantic_id())?;
                self.emit_const(&mut cursor.insts, Constant::I8(i8::from(matched)))
            }
        };

        let result = if op.positive {
            raw_hit
        } else {
            let one = self.emit_const(&mut cursor.insts, Constant::I8(1));
            self.emit_bit(&mut cursor.insts, BitOp::Xor, Ty::I8, raw_hit, one)
        };

        if let Some(dst_place) = destination {
            let bool_info = ScalarInfo {
                ty: Ty::I8,
                policy: ScalarPolicy::Bool,
                bit_width: 1,
            };
            let dst = self.resolve_place_typed(dst_place, cursor, completed)?;
            self.write_resolved_place(
                dst,
                LoweredValue::Scalar(result, bool_info),
                cursor,
                completed,
            )?;
        }
        Ok(())
    }

    fn collect_target_atoms(&self, raw_target: TypeId) -> Result<Vec<TargetAtom>, LowerError> {
        let mut out = Vec::new();
        self.collect_target_atoms_rec(raw_target, &mut out)?;
        Ok(out)
    }

    fn collect_target_atoms_rec(
        &self,
        raw_target: TypeId,
        out: &mut Vec<TargetAtom>,
    ) -> Result<(), LowerError> {
        let Some(peeled) = peel_aliases(self.mir_ctx, raw_target) else {
            return Err(refuse("recursive-type-alias", &self.name));
        };
        if let Some(res) = crate::extra_types::interface::expand_interface_target_defs(
            self.mir_ctx,
            peeled,
            &self.name,
        ) {
            for def in res? {
                let atom = TargetAtom::StructDef(def);
                if !out.contains(&atom) {
                    out.push(atom);
                }
            }
            return Ok(());
        }
        match self.types.get(peeled) {
            Type::Union(members) => {
                for &m in members {
                    self.collect_target_atoms_rec(m, out)?;
                }
            }
            Type::Option(inner) => {
                self.collect_target_atoms_rec(*inner, out)?;
                let none_atom = TargetAtom::Primitive(Primitive::None);
                if !out.contains(&none_atom) {
                    out.push(none_atom);
                }
            }
            Type::Primitive(p) => {
                let atom = TargetAtom::Primitive(*p);
                if !out.contains(&atom) {
                    out.push(atom);
                }
            }
            _ => {
                let atom = TargetAtom::Ty(peeled);
                if !out.contains(&atom) {
                    out.push(atom);
                }
            }
        }
        Ok(())
    }

    fn enum_source_applied_args(
        &self,
        source_ty: Option<TypeId>,
        enum_def: DefId,
    ) -> Option<&[AppliedArg]> {
        let peeled = peel_aliases(self.mir_ctx, source_ty?)?;
        let Type::Applied(base, args) = self.types.get(peeled) else {
            return None;
        };
        let base_id = peel_aliases(self.mir_ctx, *base).unwrap_or(*base);
        matches!(self.types.get(base_id), Type::Enum(d) if *d == enum_def)
            .then_some(args.as_slice())
    }

    pub(crate) fn applied_args_match(&self, aa: &[AppliedArg], ab: &[AppliedArg]) -> bool {
        aa.len() == ab.len()
            && aa.iter().zip(ab.iter()).all(|(xa, xb)| match (xa, xb) {
                (AppliedArg::Type(ta), AppliedArg::Type(tb)) => self.types_match_erased(
                    peel_aliases(self.mir_ctx, *ta).unwrap_or(*ta),
                    peel_aliases(self.mir_ctx, *tb).unwrap_or(*tb),
                ),
                (AppliedArg::Size(sa), AppliedArg::Size(sb)) => sa == sb,
                (AppliedArg::Policy(pa), AppliedArg::Policy(pb)) => pa == pb,
                _ => false,
            })
    }

    fn match_enum_target_atom(
        &self,
        source_ty: Option<TypeId>,
        enum_def: DefId,
        variants: &[VariantLayout],
        target: TypeId,
    ) -> EnumAtomMatch {
        let (t_base, t_args) = match self.types.get(target) {
            Type::Applied(base, args) => (
                peel_aliases(self.mir_ctx, *base).unwrap_or(*base),
                Some(args.as_slice()),
            ),
            _ => (target, None),
        };
        let s_args = self.enum_source_applied_args(source_ty, enum_def);
        match self.types.get(t_base) {
            Type::Enum(target_enum) if *target_enum == enum_def => match (s_args, t_args) {
                (Some(sa), Some(ta)) if self.applied_args_match(sa, ta) => EnumAtomMatch::Full,
                (None, None) => EnumAtomMatch::Full,
                _ => EnumAtomMatch::None,
            },
            Type::Struct(variant_def) => {
                let Some(v) = variants.iter().find(|v| v.def == *variant_def) else {
                    return EnumAtomMatch::None;
                };
                match (s_args, t_args) {
                    (Some(sa), Some(ta)) if self.applied_args_match(sa, ta) => {
                        EnumAtomMatch::VariantTag(v.tag)
                    }
                    // Bare variant target (e.g. `case Some` / `is Some`) carries no applied args.
                    (_, None) => EnumAtomMatch::VariantTag(v.tag),
                    _ => EnumAtomMatch::None,
                }
            }
            _ => EnumAtomMatch::None,
        }
    }

    fn enum_has_matching_variant(
        &self,
        source_ty: Option<TypeId>,
        enum_def: DefId,
        variants: &[VariantLayout],
        targets: &[TargetAtom],
    ) -> bool {
        targets.iter().any(|atom| {
            matches!(
                atom,
                TargetAtom::Ty(t)
                    if matches!(
                        self.match_enum_target_atom(source_ty, enum_def, variants, *t),
                        EnumAtomMatch::VariantTag(_)
                    )
            )
        })
    }

    fn emit_enum_type_check(
        &mut self,
        addr: ValId,
        enum_def: DefId,
        source_ty: Option<TypeId>,
        variants: &[VariantLayout],
        target_ty: TypeId,
        insts: &mut Vec<Inst>,
    ) -> Result<ValId, LowerError> {
        let targets = self.collect_target_atoms(target_ty)?;
        let mut matched_tags: Vec<i32> = Vec::new();
        for atom in targets {
            let TargetAtom::Ty(t) = atom else {
                continue;
            };
            match self.match_enum_target_atom(source_ty, enum_def, variants, t) {
                EnumAtomMatch::Full => {
                    return Ok(self.emit_const(insts, Constant::I8(1)));
                }
                EnumAtomMatch::VariantTag(tag) => {
                    if !matched_tags.contains(&tag) {
                        matched_tags.push(tag);
                    }
                }
                EnumAtomMatch::None => {}
            }
        }
        if matched_tags.is_empty() {
            return Ok(self.emit_const(insts, Constant::I8(0)));
        }
        if matched_tags.len() == variants.len() {
            return Ok(self.emit_const(insts, Constant::I8(1)));
        }
        let tag = self.load_i32_tag(insts, addr, 0);
        let mut acc: Option<ValId> = None;
        for m_tag in matched_tags {
            let expected = self.emit_const(insts, Constant::I32(m_tag));
            let eq = self.emit_cmp(insts, CmpOp::Eq, tag, expected);
            acc = Some(match acc {
                None => eq,
                Some(prev) => self.emit_bit(insts, BitOp::Or, Ty::I8, prev, eq),
            });
        }
        Ok(acc.unwrap_or_else(|| self.emit_const(insts, Constant::I8(0))))
    }

    fn emit_union_type_check(
        &mut self,
        addr: ValId,
        payload_offset: u32,
        members: &[UnionMemberLayout],
        target_ty: TypeId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let targets = self.collect_target_atoms(target_ty)?;
        let tag = self.load_i32_tag(&mut cursor.insts, addr, 0);
        let mut acc: Option<ValId> = None;

        for m in members {
            let member_atom = match m.ty {
                None => TargetAtom::Primitive(Primitive::None),
                Some(id) => self.type_id_to_atom(id)?,
            };
            let full_match = self.atom_matches_atoms(member_atom, &targets);
            let hit = if full_match {
                let expected = self.emit_const(&mut cursor.insts, Constant::I32(m.tag));
                Some(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected))
            } else if let ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Enum { def, variants, .. },
                ..
            }) = &m.repr
            {
                let has_variant_match =
                    self.enum_has_matching_variant(m.ty, *def, variants, &targets);
                if has_variant_match {
                    let expected = self.emit_const(&mut cursor.insts, Constant::I32(m.tag));
                    let is_member = self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, expected);
                    let inner_bb = self.alloc_block();
                    let miss_bb = self.alloc_block();
                    let join_bb = self.alloc_block();
                    let join_val = self.alloc_val();

                    let cur_bb = cursor.cur_bb_id;
                    let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                    let cur_insts = std::mem::take(&mut cursor.insts);
                    completed.push(Block {
                        id: cur_bb,
                        params: cur_params,
                        insts: cur_insts,
                        term: Term::Branch {
                            cond: is_member,
                            then_bb: inner_bb,
                            then_args: vec![],
                            else_bb: miss_bb,
                            else_args: vec![],
                        },
                        hint: BlockHint::Normal,
                    });

                    let mut inner_insts = Vec::new();
                    let payload_addr = self.emit_ptr_offset(&mut inner_insts, addr, payload_offset);
                    let inner_hit = self.emit_enum_type_check(
                        payload_addr,
                        *def,
                        m.ty,
                        variants,
                        target_ty,
                        &mut inner_insts,
                    )?;
                    completed.push(Block {
                        id: inner_bb,
                        params: vec![],
                        insts: inner_insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![inner_hit],
                        },
                        hint: BlockHint::Normal,
                    });

                    let mut miss_insts = Vec::new();
                    let zero = self.emit_const(&mut miss_insts, Constant::I8(0));
                    completed.push(Block {
                        id: miss_bb,
                        params: vec![],
                        insts: miss_insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![zero],
                        },
                        hint: BlockHint::Normal,
                    });

                    cursor.cur_bb_id = join_bb;
                    cursor.cur_bb_params = vec![(join_val, Ty::I8)];
                    Some(join_val)
                } else {
                    None
                }
            } else {
                None
            };

            if let Some(h) = hit {
                acc = Some(match acc {
                    None => h,
                    Some(prev) => self.emit_bit(&mut cursor.insts, BitOp::Or, Ty::I8, prev, h),
                });
            }
        }

        Ok(acc.unwrap_or_else(|| self.emit_const(&mut cursor.insts, Constant::I8(0))))
    }

    fn emit_option_type_check(
        &mut self,
        addr: ValId,
        payload_ty: TypeId,
        payload: &ValueRepr,
        payload_offset: u32,
        target_ty: TypeId,
        cursor: &mut BlockCursor,
        completed: &mut Vec<Block>,
    ) -> Result<ValId, LowerError> {
        let targets = self.collect_target_atoms(target_ty)?;
        let matches_none = targets.contains(&TargetAtom::Primitive(Primitive::None));
        let payload_atom = self.type_id_to_atom(payload_ty)?;
        let matches_payload_full = self.atom_matches_atoms(payload_atom, &targets);

        if matches_none && matches_payload_full {
            return Ok(self.emit_const(&mut cursor.insts, Constant::I8(1)));
        }

        let tag = self.load_option_tag(&mut cursor.insts, addr);
        let zero = self.emit_const(&mut cursor.insts, Constant::I8(0));

        if let ValueRepr::Physical(PhysicalLayout {
            kind:
                AggregateLayoutKind::Option {
                    payload_ty: inner_pty,
                    payload: inner_payload,
                    payload_offset: inner_off,
                },
            ..
        }) = payload
        {
            let is_some = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);
            let some_bb = self.alloc_block();
            let none_bb = self.alloc_block();
            let join_bb = self.alloc_block();
            let join_val = self.alloc_val();
            let saved = cursor.block_vals.clone();
            completed.push(Block {
                id: cursor.cur_bb_id,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Branch {
                    cond: is_some,
                    then_bb: some_bb,
                    then_args: vec![],
                    else_bb: none_bb,
                    else_args: vec![],
                },
                hint: BlockHint::Normal,
            });
            cursor.cur_bb_id = some_bb;
            cursor.block_vals = saved.clone();
            let p_addr = self.emit_ptr_offset(&mut cursor.insts, addr, payload_offset);
            let inner_hit = self.emit_option_type_check(
                p_addr,
                *inner_pty,
                inner_payload,
                *inner_off,
                target_ty,
                cursor,
                completed,
            )?;
            completed.push(Block {
                id: cursor.cur_bb_id,
                params: std::mem::take(&mut cursor.cur_bb_params),
                insts: std::mem::take(&mut cursor.insts),
                term: Term::Jump {
                    target: join_bb,
                    args: vec![inner_hit],
                },
                hint: BlockHint::Normal,
            });
            let mut none_insts = Vec::new();
            let none_hit = self.emit_const(&mut none_insts, Constant::I8(i8::from(matches_none)));
            completed.push(Block {
                id: none_bb,
                params: vec![],
                insts: none_insts,
                term: Term::Jump {
                    target: join_bb,
                    args: vec![none_hit],
                },
                hint: BlockHint::Normal,
            });
            cursor.cur_bb_id = join_bb;
            cursor.cur_bb_params = vec![(join_val, Ty::I8)];
            cursor.insts = vec![];
            cursor.block_vals = saved;
            return Ok(join_val);
        }

        if matches_none && !matches_payload_full {
            if let ValueRepr::Physical(PhysicalLayout {
                kind: AggregateLayoutKind::Enum { def, variants, .. },
                ..
            }) = payload
            {
                let has_variant_match =
                    self.enum_has_matching_variant(Some(payload_ty), *def, variants, &targets);
                if has_variant_match {
                    let is_some = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);
                    let some_bb = self.alloc_block();
                    let none_bb = self.alloc_block();
                    let join_bb = self.alloc_block();
                    let join_val = self.alloc_val();
                    let cur_bb = cursor.cur_bb_id;
                    let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                    let cur_insts = std::mem::take(&mut cursor.insts);
                    completed.push(Block {
                        id: cur_bb,
                        params: cur_params,
                        insts: cur_insts,
                        term: Term::Branch {
                            cond: is_some,
                            then_bb: some_bb,
                            then_args: vec![],
                            else_bb: none_bb,
                            else_args: vec![],
                        },
                        hint: BlockHint::Normal,
                    });
                    let mut some_insts = Vec::new();
                    let payload_addr = self.emit_ptr_offset(&mut some_insts, addr, payload_offset);
                    let inner_hit = self.emit_enum_type_check(
                        payload_addr,
                        *def,
                        Some(payload_ty),
                        variants,
                        target_ty,
                        &mut some_insts,
                    )?;
                    completed.push(Block {
                        id: some_bb,
                        params: vec![],
                        insts: some_insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![inner_hit],
                        },
                        hint: BlockHint::Normal,
                    });
                    let mut none_insts = Vec::new();
                    let one = self.emit_const(&mut none_insts, Constant::I8(1));
                    completed.push(Block {
                        id: none_bb,
                        params: vec![],
                        insts: none_insts,
                        term: Term::Jump {
                            target: join_bb,
                            args: vec![one],
                        },
                        hint: BlockHint::Normal,
                    });
                    cursor.cur_bb_id = join_bb;
                    cursor.cur_bb_params = vec![(join_val, Ty::I8)];
                    return Ok(join_val);
                }
            }
            return Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Eq, tag, zero));
        }

        if matches_payload_full {
            return Ok(self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero));
        }

        if let ValueRepr::Physical(PhysicalLayout {
            kind: AggregateLayoutKind::Enum { def, variants, .. },
            ..
        }) = payload
        {
            let has_variant_match =
                self.enum_has_matching_variant(Some(payload_ty), *def, variants, &targets);
            if has_variant_match {
                let is_some = self.emit_cmp(&mut cursor.insts, CmpOp::Ne, tag, zero);
                let some_bb = self.alloc_block();
                let none_bb = self.alloc_block();
                let join_bb = self.alloc_block();
                let join_val = self.alloc_val();
                let cur_bb = cursor.cur_bb_id;
                let cur_params = std::mem::take(&mut cursor.cur_bb_params);
                let cur_insts = std::mem::take(&mut cursor.insts);
                completed.push(Block {
                    id: cur_bb,
                    params: cur_params,
                    insts: cur_insts,
                    term: Term::Branch {
                        cond: is_some,
                        then_bb: some_bb,
                        then_args: vec![],
                        else_bb: none_bb,
                        else_args: vec![],
                    },
                    hint: BlockHint::Normal,
                });
                let mut some_insts = Vec::new();
                let payload_addr = self.emit_ptr_offset(&mut some_insts, addr, payload_offset);
                let inner_hit = self.emit_enum_type_check(
                    payload_addr,
                    *def,
                    Some(payload_ty),
                    variants,
                    target_ty,
                    &mut some_insts,
                )?;
                completed.push(Block {
                    id: some_bb,
                    params: vec![],
                    insts: some_insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![inner_hit],
                    },
                    hint: BlockHint::Normal,
                });
                let mut none_insts = Vec::new();
                let z = self.emit_const(&mut none_insts, Constant::I8(0));
                completed.push(Block {
                    id: none_bb,
                    params: vec![],
                    insts: none_insts,
                    term: Term::Jump {
                        target: join_bb,
                        args: vec![z],
                    },
                    hint: BlockHint::Normal,
                });
                cursor.cur_bb_id = join_bb;
                cursor.cur_bb_params = vec![(join_val, Ty::I8)];
                return Ok(join_val);
            }
        }

        Ok(self.emit_const(&mut cursor.insts, Constant::I8(0)))
    }

    fn type_id_to_atom(&self, raw: TypeId) -> Result<TargetAtom, LowerError> {
        let Some(peeled) = peel_aliases(self.mir_ctx, raw) else {
            return Err(refuse("recursive-type-alias", &self.name));
        };
        Ok(match self.types.get(peeled) {
            Type::Primitive(p) => TargetAtom::Primitive(*p),
            _ => TargetAtom::Ty(peeled),
        })
    }

    fn atom_matches_atoms(&self, atom: TargetAtom, targets: &[TargetAtom]) -> bool {
        targets.iter().any(|&t| match (atom, t) {
            (TargetAtom::Primitive(pa), TargetAtom::Primitive(pb)) => pa == pb,
            (TargetAtom::Ty(a), TargetAtom::Ty(b)) => a == b || self.types_match_erased(a, b),
            (TargetAtom::StructDef(da), TargetAtom::Ty(b)) => {
                matches!(self.types.get(b), Type::Struct(db) if da == *db)
            }
            (TargetAtom::Ty(a), TargetAtom::StructDef(db)) => {
                match self.types.get(a) {
                    Type::Struct(da) => *da == db,
                    Type::Applied(..) => matches!(crate::extra_types::interface::expand_interface_target_defs(self.mir_ctx, a, &self.name), Some(Ok(defs)) if defs.contains(&db)),
                    _ => false,
                }
            }
            (TargetAtom::StructDef(da), TargetAtom::StructDef(db)) => da == db,
            _ => false,
        })
    }

    fn types_match_erased(&self, a: TypeId, b: TypeId) -> bool {
        if a == b {
            return true;
        }
        match (self.types.get(a), self.types.get(b)) {
            (Type::Struct(da), Type::Struct(db)) => da == db,
            (Type::Enum(da), Type::Enum(db)) => da == db,
            (Type::Applied(ba, aa), Type::Applied(bb, ab)) => {
                self.types_match_erased(
                    peel_aliases(self.mir_ctx, *ba).unwrap_or(*ba),
                    peel_aliases(self.mir_ctx, *bb).unwrap_or(*bb),
                ) && self.applied_args_match(aa, ab)
            }
            (Type::Record(_), Type::Record(_)) => a == b,
            (Type::Primitive(pa), Type::Primitive(pb)) => pa == pb,
            (Type::SizedNumeric(ka, wa), Type::SizedNumeric(kb, wb)) => ka == kb && wa == wb,
            (Type::ModularWord(wa), Type::ModularWord(wb)) => wa == wb,
            (Type::SaturatingWord(wa), Type::SaturatingWord(wb)) => wa == wb,
            (Type::Bits(wa), Type::Bits(wb)) => wa == wb,
            _ => false,
        }
    }

    fn atom_matches_target(&self, atom: TargetAtom, target_ty: TypeId) -> Result<bool, LowerError> {
        let targets = self.collect_target_atoms(target_ty)?;
        Ok(self.atom_matches_atoms(atom, &targets))
    }

    fn resolve_operand_atom(
        &self,
        op: &MirOperand,
        val: &LoweredValue,
    ) -> Result<TargetAtom, LowerError> {
        match op {
            MirOperand::Place(place) => {
                let ty = self.resolve_place_semantic_ty(place)?;
                self.type_id_to_atom(ty)
            }
            MirOperand::Temp(id) => {
                let ty = self
                    .temp_tys
                    .get(id)
                    .copied()
                    .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?;
                self.type_id_to_atom(ty)
            }
            MirOperand::Value(id) => {
                let ty = self
                    .block_val_tys
                    .get(id)
                    .copied()
                    .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?;
                self.type_id_to_atom(ty)
            }
            MirOperand::Constant(MirConstant::Nil) => Ok(TargetAtom::Primitive(Primitive::None)),
            MirOperand::Constant(MirConstant::Bool(_)) => {
                Ok(TargetAtom::Primitive(Primitive::Bool))
            }
            MirOperand::Constant(MirConstant::Int(_)) => Ok(TargetAtom::Primitive(Primitive::Int)),
            MirOperand::Constant(MirConstant::Float(_)) => {
                Ok(TargetAtom::Primitive(Primitive::Float))
            }
            MirOperand::Constant(MirConstant::String(_)) => {
                Ok(TargetAtom::Primitive(Primitive::String))
            }
            MirOperand::Constant(MirConstant::Ascii(_)) => {
                Ok(TargetAtom::Primitive(Primitive::Ascii))
            }
            MirOperand::Constant(MirConstant::Bytes(_)) => {
                Ok(TargetAtom::Primitive(Primitive::Bytes))
            }
            MirOperand::Constant(MirConstant::Unit) => Ok(TargetAtom::Primitive(Primitive::Void)),
            _ => match val {
                LoweredValue::Physical {
                    layout:
                        PhysicalLayout {
                            kind: AggregateLayoutKind::Struct { def, .. },
                            ..
                        },
                    ..
                }
                | LoweredValue::Handle {
                    kind: crate::layout::HandleKind::BoxedStruct(def),
                    ..
                } => Ok(TargetAtom::StructDef(*def)),
                _ => Err(refuse("runtime-call-type-check", &self.name)),
            },
        }
    }

    fn resolve_place_semantic_ty(&self, place: &MirPlace) -> Result<TypeId, LowerError> {
        let mut ty = match place.base {
            MirPlaceBase::Local(id) => self
                .local_tys
                .get(&id)
                .copied()
                .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?,
            MirPlaceBase::Temp(id) => self
                .temp_tys
                .get(&id)
                .copied()
                .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?,
        };
        for proj in &place.projections {
            let Some(peeled) = peel_aliases(self.mir_ctx, ty) else {
                return Err(refuse("recursive-type-alias", &self.name));
            };
            ty = match (proj, self.types.get(peeled)) {
                (MirProjection::Field(sym), Type::Record(fields)) => *fields
                    .get(sym)
                    .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?,
                (
                    MirProjection::Field(sym),
                    Type::Struct(_) | Type::Enum(_) | Type::Applied(..),
                ) => resolve_nominal_field_ty(self.mir_ctx, peeled, *sym, &self.name)?
                    .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?,
                (
                    MirProjection::VariantField { variant, field },
                    Type::Enum(_) | Type::Applied(..),
                ) => resolve_variant_field_ty(self.mir_ctx, peeled, *variant, *field, &self.name)?
                    .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?,
                (
                    MirProjection::Index(MirOperand::Constant(MirConstant::Int(i)))
                    | MirProjection::ProvenIndex(MirOperand::Constant(MirConstant::Int(i))),
                    Type::Tuple(elems),
                ) => usize::try_from(*i)
                    .ok()
                    .and_then(|idx| elems.get(idx).copied())
                    .ok_or_else(|| refuse("runtime-call-type-check", &self.name))?,
                (
                    MirProjection::Index(_) | MirProjection::ProvenIndex(_),
                    Type::BoundedArray { element, .. } | Type::Array(element),
                ) => *element,
                _ => return Err(refuse("runtime-call-type-check", &self.name)),
            };
        }
        Ok(ty)
    }
}

enum EnumAtomMatch {
    None,
    VariantTag(i32),
    Full,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TargetAtom {
    Ty(TypeId),
    Primitive(Primitive),
    StructDef(DefId),
}

const MAX_ENUM_GAP_ZERO_STORES: usize = 2;

/// Compute up to `MAX_ENUM_GAP_ZERO_STORES` aligned zero stores for bytes of
/// `[0, enum_layout.size)` not covered by the `i32` tag at `[0, 4)` or `variant`'s
/// initialized fields. Returns `None` when full `memzero` is required.
fn enum_variant_gap_zero_stores(
    enum_layout: &PhysicalLayout,
    variant: &VariantLayout,
    fields: &MirAggregateFields,
) -> Option<Vec<(u32, Constant)>> {
    if enum_layout.size < 4 || !enum_layout.align.is_power_of_two() {
        return None;
    }
    let mut covered: Vec<(u32, u32)> = Vec::with_capacity(variant.fields.len() + 1);
    covered.push((0, 4));
    match fields {
        MirAggregateFields::Named(named) => {
            if named.len() != variant.fields.len() {
                return None;
            }
            let mut seen = std::collections::HashSet::with_capacity(named.len());
            for item in named {
                if !seen.insert(item.name) {
                    return None;
                }
                let field = variant.fields.iter().find(|f| f.name == item.name)?;
                push_covered_field(&mut covered, field)?;
            }
        }
        MirAggregateFields::Ordered(items) => {
            if items.len() != variant.fields.len() {
                return None;
            }
            for (item, field) in items.iter().zip(&variant.fields) {
                if !matches!(item, MirAggregateItem::Operand(_)) {
                    return None;
                }
                push_covered_field(&mut covered, field)?;
            }
        }
        MirAggregateFields::Keyed(_) => return None,
    }
    covered.sort_unstable();
    let mut stores = Vec::with_capacity(MAX_ENUM_GAP_ZERO_STORES);
    let mut cursor: u32 = 0;
    for (start, end) in covered {
        if start < cursor || end > enum_layout.size {
            return None;
        }
        if start > cursor
            && !push_aligned_zero_stores(&mut stores, cursor, start, enum_layout.align)
        {
            return None;
        }
        cursor = end;
    }
    if cursor < enum_layout.size
        && !push_aligned_zero_stores(&mut stores, cursor, enum_layout.size, enum_layout.align)
    {
        return None;
    }
    Some(stores)
}

fn push_covered_field(
    covered: &mut Vec<(u32, u32)>,
    field: &crate::layout::FieldLayout,
) -> Option<()> {
    if !crate::deep_copy::repr_fully_covers_bytes(&field.repr) {
        return None;
    }
    let end = field.offset.checked_add(field.repr.storage_size())?;
    if end > field.offset {
        covered.push((field.offset, end));
    }
    Some(())
}

fn push_aligned_zero_stores(
    stores: &mut Vec<(u32, Constant)>,
    mut offset: u32,
    end: u32,
    slot_align: u32,
) -> bool {
    while offset < end {
        if stores.len() >= MAX_ENUM_GAP_ZERO_STORES {
            return false;
        }
        let rem = end - offset;
        let (width, val) = if slot_align >= 8 && rem >= 8 && offset % 8 == 0 {
            (8, Constant::I64(0))
        } else if slot_align >= 4 && rem >= 4 && offset % 4 == 0 {
            (4, Constant::I32(0))
        } else if slot_align >= 2 && rem >= 2 && offset % 2 == 0 {
            (2, Constant::I16(0))
        } else {
            (1, Constant::I8(0))
        };
        stores.push((offset, val));
        offset += width;
    }
    true
}

#[cfg(test)]
#[path = "enum_memzero_test.rs"]
mod enum_memzero_test;

#[cfg(test)]
#[path = "adt_test.rs"]
mod tests;
